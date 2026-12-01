# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import copy

import pytest
import torch

from fla.layers import MemoryAttention
from fla.models.cache_utils import Cache
from fla.utils import assert_close, device, find_spec_cached

pytestmark = pytest.mark.skipif(
    find_spec_cached('flash_attn') is None,
    reason="MemoryAttention requires flash-attn (`pip install flash-attn --no-build-isolation`).",
)


@pytest.mark.parametrize(
    ('num_kv_heads', 'qk_norm', 'dtype'),
    [
        pytest.param(2, False, torch.float16, id='gqa-plain-fp16'),
        pytest.param(4, False, torch.bfloat16, id='mha-plain-bf16'),
        pytest.param(2, True, torch.bfloat16, id='gqa-qknorm-bf16'),
        pytest.param(4, True, torch.float16, id='mha-qknorm-fp16'),
    ],
)
def test_memory_attn(num_kv_heads: int, qk_norm: bool, dtype: torch.dtype):
    torch.manual_seed(42)
    B, T, H, D, V = 2, 63, 4, 64, 128
    layer = MemoryAttention(
        hidden_size=H * D,
        num_heads=H,
        num_kv_heads=num_kv_heads,
        qk_norm=qk_norm,
        vocab_size=V,
    ).to(device=device, dtype=dtype)
    reference = copy.deepcopy(layer)
    hidden_states = torch.randn(B, T, H * D, device=device, dtype=dtype, requires_grad=True)
    ref_hidden = hidden_states.detach().clone().requires_grad_(True)
    input_ids = torch.randint(0, V, (B, T), device=device)

    output = layer(hidden_states=hidden_states, input_ids=input_ids)[0]

    q = reference.q_proj(ref_hidden).reshape(B, T, H, D)
    k = reference.k_proj(ref_hidden).reshape(B, T, num_kv_heads, D)
    m = reference.m_proj(input_ids).reshape(B, T, num_kv_heads, D)
    v = k + reference.m_norm(m)
    if qk_norm:
        q, k = reference.q_norm(q), reference.k_norm(k)
    q, k = reference.rotary(q, k, max_seqlen=T)
    k = k.repeat_interleave(H // num_kv_heads, dim=2)
    v = v.repeat_interleave(H // num_kv_heads, dim=2)
    scores = torch.einsum('bthd,bshd->bhts', q.float(), k.float()) / D**0.5
    mask = torch.ones(T, T, device=device, dtype=torch.bool).triu(1)
    probs = scores.masked_fill(mask, -torch.inf).softmax(dim=-1)
    expected = torch.einsum('bhts,bshd->bthd', probs, v.float()).to(dtype).reshape(B, T, H * D)
    expected = reference.o_proj(expected)

    do = torch.randn_like(output)
    output.backward(do)
    expected.backward(do)
    assert_close('o', expected, output, 0.006)
    assert_close('dx', ref_hidden.grad, hidden_states.grad, 0.006)
    for (name, param), (_, ref_param) in zip(layer.named_parameters(), reference.named_parameters(), strict=True):
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
        assert_close(name, ref_param.grad, param.grad, 0.006)


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16], ids=['fp16', 'bf16'])
def test_memory_attn_autocast(dtype: torch.dtype):
    torch.manual_seed(42)
    layer = MemoryAttention(hidden_size=256, num_heads=4, num_kv_heads=2, vocab_size=128).to(device=device)
    hidden_states = torch.randn(2, 63, 256, device=device)
    input_ids = torch.randint(0, 128, (2, 63), device=device)
    with torch.autocast(device_type=device, dtype=dtype):
        output = layer(hidden_states=hidden_states, input_ids=input_ids)[0]
    assert output.dtype == dtype
    assert torch.isfinite(output).all()


@pytest.mark.parametrize(
    ('window_size', 'q_len', 'masked'),
    [
        pytest.param(None, 3, False, id='full-chunk'),
        pytest.param(16, 1, True, id='window-decode-masked'),
        pytest.param(16, 3, False, id='window-chunk'),
        pytest.param(16, 20, False, id='window-chunk-larger-than-window'),
    ],
)
@torch.no_grad()
def test_memory_attn_cache(window_size: int | None, q_len: int, masked: bool):
    torch.manual_seed(42)
    B, T_prefill, H, D, V = 2 if masked else 1, 24, 2, 64, 128
    T = T_prefill + q_len
    layer = MemoryAttention(
        hidden_size=H * D,
        num_heads=H,
        num_kv_heads=1,
        window_size=window_size,
        layer_idx=0,
        vocab_size=V,
    ).to(device=device, dtype=torch.bfloat16).eval()
    hidden_states = torch.randn(B, T, H * D, device=device, dtype=torch.bfloat16)
    input_ids = torch.randint(3, V, (B, T), device=device)
    attention_mask = None
    if masked:
        attention_mask = torch.ones(B, T, device=device, dtype=torch.long)
        attention_mask[0, :3] = 0
        attention_mask[1, :5] = 0

    full = layer(hidden_states=hidden_states, attention_mask=attention_mask, input_ids=input_ids)[0]
    cache = Cache()
    layer(
        hidden_states=hidden_states[:, :T_prefill],
        attention_mask=None if attention_mask is None else attention_mask[:, :T_prefill],
        past_key_values=cache,
        use_cache=True,
        input_ids=input_ids[:, :T_prefill],
    )
    cached = layer(
        hidden_states=hidden_states[:, T_prefill:],
        attention_mask=attention_mask,
        past_key_values=cache,
        use_cache=True,
        input_ids=input_ids[:, T_prefill:],
    )[0]
    assert_close('cached continuation', full[:, T_prefill:], cached, 0.006)
