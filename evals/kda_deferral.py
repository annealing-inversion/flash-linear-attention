# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from __future__ import annotations

import argparse
import math
from functools import partial
from typing import Any

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

import fla  # noqa: F401
from evals.ppl import PerplexityEvaluator
from fla.layers.kda import KimiDeltaAttention


def set_kda_deferral_mode(model, mode: str, layers: list[int] | None = None):
    selected_layers = tuple(layers) if layers is not None else None
    for module in model.modules():
        if isinstance(module, KimiDeltaAttention):
            module.deferral_mode = mode
            module.deferral_layers = selected_layers


def preprocess(examples: dict[str, list[Any]], tokenizer, column_name: str):
    tokenized = tokenizer(examples[column_name])
    return {
        "input_ids": tokenized["input_ids"],
        "length": [len(ids) for ids in tokenized["input_ids"]],
    }


def load_eval_dataset(path: str, split: str, tokenizer, column_name: str):
    dataset = load_dataset(path, split=split)
    dataset = dataset.map(
        partial(preprocess, tokenizer=tokenizer, column_name=column_name),
        batched=True,
        num_proc=8,
    )
    return dataset


@torch.inference_mode()
def compare_ppl(model, tokenizer, dataset, device: str, block_size: int, bucket_size: int, batch_size: int):
    evaluator = PerplexityEvaluator(
        model=model,
        tokenizer=tokenizer,
        device=device,
        block_size=block_size,
        bucket_size=bucket_size,
        batch_size=batch_size,
    )

    set_kda_deferral_mode(model, "baseline")
    baseline = evaluator.evaluate(dataset)

    set_kda_deferral_mode(model, "defer_seq")
    deferred = evaluator.evaluate(dataset)

    rel = (deferred["perplexity"] - baseline["perplexity"]) / baseline["perplexity"]
    return baseline, deferred, rel


@torch.inference_mode()
def compare_logit_drift(
    model,
    tokenizer,
    dataset,
    device: str,
    num_prompts: int,
    prompt_len: int,
    max_new_tokens: int,
):
    prompts = []
    for sample in dataset:
        ids = sample["input_ids"]
        if len(ids) > prompt_len + 1:
            prompts.append(torch.tensor(ids[:prompt_len], dtype=torch.long, device=device).unsqueeze(0))
        if len(prompts) >= num_prompts:
            break

    if not prompts:
        raise ValueError("No prompts were long enough for logit drift evaluation.")

    total_kl = 0.0
    max_kl = 0.0
    total_steps = 0
    total_agreement = 0.0
    first_divergence_steps = []

    for prompt in prompts:
        current_ids = prompt
        first_divergence = None
        for step in range(max_new_tokens):
            set_kda_deferral_mode(model, "baseline")
            baseline_logits = model(current_ids).logits[:, -1, :]
            set_kda_deferral_mode(model, "defer_seq")
            deferred_logits = model(current_ids).logits[:, -1, :]

            log_p_base = F.log_softmax(baseline_logits.float(), dim=-1)
            log_p_defer = F.log_softmax(deferred_logits.float(), dim=-1)
            p_base = log_p_base.exp()
            kl = F.kl_div(log_p_defer, p_base, reduction="batchmean", log_target=False).item()

            total_kl += kl
            max_kl = max(max_kl, kl)
            total_steps += 1

            same_top1 = baseline_logits.argmax(dim=-1).eq(deferred_logits.argmax(dim=-1)).float().item()
            total_agreement += same_top1
            if not same_top1 and first_divergence is None:
                first_divergence = step

            next_token = baseline_logits.argmax(dim=-1, keepdim=True)
            current_ids = torch.cat([current_ids, next_token], dim=-1)

        first_divergence_steps.append(first_divergence if first_divergence is not None else max_new_tokens)

    return {
        "mean_kl": total_kl / max(total_steps, 1),
        "max_kl": max_kl,
        "top1_agreement": total_agreement / max(total_steps, 1),
        "mean_first_divergence_step": sum(first_divergence_steps) / len(first_divergence_steps),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate KDA sequential deferral quality drift.")
    parser.add_argument("--path", type=str, required=True)
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--split", type=str, default="validation")
    parser.add_argument("--column_name", type=str, default="text")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--block_size", type=int, default=8192)
    parser.add_argument("--bucket_size", type=int, default=2048)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_prompts", type=int, default=64)
    parser.add_argument("--prompt_len", type=int, default=128)
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--skip_ppl", action="store_true")
    parser.add_argument("--skip_logit_drift", action="store_true")
    args = parser.parse_args()

    if args.device is None:
        from fla.utils import device
    else:
        device = args.device

    tokenizer = AutoTokenizer.from_pretrained(args.path)
    model = AutoModelForCausalLM.from_pretrained(
        args.path,
        device_map={"": device},
    ).bfloat16().eval()

    dataset = load_eval_dataset(args.data, args.split, tokenizer, args.column_name)

    if not args.skip_ppl:
        baseline_ppl, deferred_ppl, rel = compare_ppl(
            model=model,
            tokenizer=tokenizer,
            dataset=dataset,
            device=device,
            block_size=args.block_size,
            bucket_size=args.bucket_size,
            batch_size=args.batch_size,
        )
        print("PPL baseline:", f"{baseline_ppl['perplexity']:.4f}")
        print("PPL defer_seq:", f"{deferred_ppl['perplexity']:.4f}")
        print("PPL relative increase:", f"{rel * 100:.2f}%")

    if not args.skip_logit_drift:
        drift = compare_logit_drift(
            model=model,
            tokenizer=tokenizer,
            dataset=dataset,
            device=device,
            num_prompts=args.num_prompts,
            prompt_len=args.prompt_len,
            max_new_tokens=args.max_new_tokens,
        )
        print("Mean KL:", f"{drift['mean_kl']:.6f}")
        print("Max KL:", f"{drift['max_kl']:.6f}")
        print("Top-1 agreement:", f"{drift['top1_agreement'] * 100:.2f}%")
        print("Mean first divergence step:", f"{drift['mean_first_divergence_step']:.2f}")


if __name__ == "__main__":
    main()
