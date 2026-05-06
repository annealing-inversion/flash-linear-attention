# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch

from fla.layers.kda import KimiDeltaAttention
from fla.models import KDAConfig
from fla.models.kda.modeling_kda import KDABlock
from fla.models.utils import Cache
from fla.utils import assert_close, device


def _make_attention(deferral_mode: str, layer_idx: int = 0) -> KimiDeltaAttention:
    return KimiDeltaAttention(
        hidden_size=32,
        head_dim=8,
        num_heads=2,
        num_v_heads=2,
        mode="chunk",
        use_short_conv=False,
        layer_idx=layer_idx,
        deferral_mode=deferral_mode,
    ).to(device).eval()


def _make_block(deferral_mode: str) -> KDABlock:
    config = KDAConfig(
        hidden_size=32,
        head_dim=8,
        num_heads=2,
        num_hidden_layers=1,
        use_short_conv=False,
        fuse_norm=False,
        intermediate_size=64,
        kda_deferral_mode=deferral_mode,
    )
    return KDABlock(config, layer_idx=0).to(device).eval()


@torch.inference_mode()
def test_kda_deferral_split_reconstructs_full_output():
    torch.manual_seed(0)
    baseline = _make_attention("baseline")
    deferred = _make_attention("defer_seq")
    deferred.load_state_dict(baseline.state_dict())

    hidden_states = torch.randn(2, 8, 32, device=device)

    baseline_out, _, _ = baseline(hidden_states=hidden_states, use_cache=False)
    fast_out, aux, _ = deferred(hidden_states=hidden_states, use_cache=False)

    assert aux is not None
    correction = aux["kda_deferred_correction"]
    assert correction.shape == baseline_out.shape
    assert_close("kda_full_reconstruction", baseline_out, fast_out + correction, 0.005)


@torch.inference_mode()
def test_kda_deferral_preserves_recurrent_state_update():
    torch.manual_seed(0)
    baseline = _make_attention("baseline")
    deferred = _make_attention("defer_seq")
    deferred.load_state_dict(baseline.state_dict())

    hidden_states = torch.randn(2, 8, 32, device=device)
    baseline_cache = Cache()
    deferred_cache = Cache()

    baseline(hidden_states=hidden_states, past_key_values=baseline_cache, use_cache=True)
    deferred(hidden_states=hidden_states, past_key_values=deferred_cache, use_cache=True)

    baseline_state = baseline_cache[0]["recurrent_state"]
    deferred_state = deferred_cache[0]["recurrent_state"]
    assert baseline_state is not None
    assert deferred_state is not None
    assert_close("kda_recurrent_state", baseline_state, deferred_state, 0.005)


@torch.inference_mode()
def test_kda_block_post_mlp_injection_matches_baseline_when_mlp_is_zero():
    torch.manual_seed(0)
    baseline = _make_block("baseline")
    deferred = _make_block("defer_seq")
    deferred.load_state_dict(baseline.state_dict())

    for block in (baseline, deferred):
        for parameter in block.mlp.parameters():
            parameter.zero_()

    hidden_states = torch.randn(2, 8, 32, device=device)

    baseline_out, _, _ = baseline(hidden_states=hidden_states, use_cache=False)
    deferred_out, _, _ = deferred(hidden_states=hidden_states, use_cache=False)
    assert_close("kda_block_zero_mlp_equivalence", baseline_out, deferred_out, 0.005)
