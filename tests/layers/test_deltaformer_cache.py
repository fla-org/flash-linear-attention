# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch

from fla.layers.deltaformer import DeltaFormerAttention
from fla.models.cache_utils import Cache
from fla.utils import assert_close, device, find_spec_cached

# Mark (not importorskip): a fully skipped module reports "no tests collected" and exits
# with code 5, which CI per-file loops treat as a failure.
pytestmark = pytest.mark.skipif(find_spec_cached(
    "flash_attn") is None, reason="DeltaFormer attention requires flash-attn (`pip install flash-attn --no-build-isolation`).")


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cache_request_rejected(dtype: torch.dtype):
    B, T, H, D = 2, 64, 2, 64
    torch.manual_seed(42)
    layer = DeltaFormerAttention(
        hidden_size=H * D,
        num_heads=H,
        layer_idx=0,
    ).to(device=device, dtype=dtype).eval()
    hidden_states = torch.randn(B, T, H * D, device=device, dtype=dtype)
    next_hidden_states = torch.randn(B, 1, H * D, device=device, dtype=dtype)
    cache = Cache()

    with torch.no_grad():
        o, _, past_key_values = layer(hidden_states=hidden_states)
        assert o.shape == (B, T, H * D)
        assert past_key_values is None
        with pytest.raises(NotImplementedError, match="does not support `past_key_values`"):
            layer(hidden_states=hidden_states, past_key_values=cache, use_cache=True)
        with pytest.raises(NotImplementedError, match="does not support `past_key_values`"):
            layer(hidden_states=next_hidden_states, past_key_values=cache, use_cache=True)

    assert cache.get_seq_length(0) == 0


@pytest.mark.parametrize('num_kv_heads', [2, 1], ids=['gqa-2', 'mqa-1'])
def test_gqa_matches_repeated_kv(num_kv_heads: int):
    """A grouped layer matches an equal-heads layer whose K/V projection heads are repeated per group."""
    torch.manual_seed(42)
    B, T, num_heads, head_dim = 2, 100, 4, 64
    hidden_size = num_heads * head_dim
    dtype = torch.bfloat16
    num_kv_groups = num_heads // num_kv_heads

    grouped = DeltaFormerAttention(
        hidden_size=hidden_size,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        qkv_bias=True,
        qk_norm=True,
        layer_idx=0,
    ).to(device=device, dtype=dtype)
    full = DeltaFormerAttention(
        hidden_size=hidden_size,
        num_heads=num_heads,
        num_kv_heads=num_heads,
        qkv_bias=True,
        qk_norm=True,
        layer_idx=0,
    ).to(device=device, dtype=dtype)

    state = grouped.state_dict()
    for name in ('k_proj', 'v_proj'):
        weight = state[f'{name}.weight'].view(num_kv_heads, head_dim, hidden_size)
        state[f'{name}.weight'] = weight.repeat_interleave(num_kv_groups, dim=0).reshape(hidden_size, hidden_size)
        bias = state[f'{name}.bias'].view(num_kv_heads, head_dim)
        state[f'{name}.bias'] = bias.repeat_interleave(num_kv_groups, dim=0).reshape(hidden_size)
    full.load_state_dict(state)

    x = torch.randn(B, T, hidden_size, device=device, dtype=dtype)
    do = torch.randn_like(x)

    ref_x = x.clone().requires_grad_(True)
    ref_o, _, _ = full(hidden_states=ref_x)
    ref_o.backward(do)

    tri_x = x.clone().requires_grad_(True)
    tri_o, _, _ = grouped(hidden_states=tri_x)
    tri_o.backward(do)

    assert_close('o', ref_o, tri_o, 0.008)
    assert_close('dx', ref_x.grad, tri_x.grad, 0.01)
    for name in ('q_proj', 'b_proj', 'o_proj'):
        module_ref, module_tri = getattr(full, name), getattr(grouped, name)
        assert_close(f'{name}.weight', module_ref.weight.grad, module_tri.weight.grad, 0.01)
        if module_ref.bias is not None:
            assert_close(f'{name}.bias', module_ref.bias.grad, module_tri.bias.grad, 0.01)
    for name in ('k_proj', 'v_proj'):
        ref_grad = getattr(full, name).weight.grad.view(num_kv_heads, num_kv_groups, head_dim, hidden_size).sum(dim=1)
        assert_close(f'{name}.weight', ref_grad.reshape(-1, hidden_size), getattr(grouped, name).weight.grad, 0.01)
        ref_bias_grad = getattr(full, name).bias.grad.view(num_kv_heads, num_kv_groups, head_dim).sum(dim=1)
        assert_close(f'{name}.bias', ref_bias_grad.reshape(-1), getattr(grouped, name).bias.grad, 0.01)


@pytest.mark.parametrize(('num_heads', 'num_kv_heads'), [(4, 3), (6, 4)], ids=['4-3', '6-4'])
def test_invalid_num_kv_heads_rejected(num_heads: int, num_kv_heads: int):
    with pytest.raises(AssertionError, match="num_heads must be divisible by num_kv_heads"):
        DeltaFormerAttention(hidden_size=256, num_heads=num_heads, num_kv_heads=num_kv_heads)
