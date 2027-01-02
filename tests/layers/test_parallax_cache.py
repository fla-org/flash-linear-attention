# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch

from fla.layers.parallax import Parallax
from fla.models.cache_utils import Cache
from fla.utils import assert_close, device


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_empty_sliding_window_cache_prefill(dtype: torch.dtype):
    B, T, H, D, W = 2, 64, 2, 64, 16
    torch.manual_seed(42)
    layer = Parallax(
        hidden_size=H * D,
        num_heads=H,
        window_size=W,
        layer_idx=0,
    ).to(device=device, dtype=dtype).eval()
    hidden_states = torch.randn(B, T, H * D, device=device, dtype=dtype)
    next_hidden_states = torch.randn(B, 1, H * D, device=device, dtype=dtype)
    tol = 0.005 if dtype == torch.float16 else 0.02

    with torch.no_grad():
        expected, _, _ = layer(hidden_states=hidden_states)
        expected_next, _, _ = layer(hidden_states=torch.cat([hidden_states, next_hidden_states], dim=1))
        cache = Cache()
        actual, _, returned_cache = layer(hidden_states=hidden_states, past_key_values=cache, use_cache=True)
        actual_next, _, _ = layer(hidden_states=next_hidden_states, past_key_values=cache, use_cache=True)

    assert_close("prefill", expected, actual, tol)
    assert_close("decode", expected_next[:, -1:], actual_next, tol)
    assert returned_cache is cache
    cached_k, cached_v = cache[0]['attn_state']
    assert cached_k.shape == cached_v.shape == (B, W, H * D)
    assert cache.get_seq_length(0) == T + 1


@torch.no_grad()
def test_left_padded_cache_matches_unpadded():
    torch.manual_seed(42)
    layer = Parallax(hidden_size=32, num_heads=2, layer_idx=0).to(device=device, dtype=torch.float16).eval()
    hidden_states = torch.randn(2, 4, 32, device=device, dtype=torch.float16)
    next_hidden_states = torch.randn(2, 1, 32, device=device, dtype=torch.float16)
    prefill_mask = torch.tensor([[0, 1, 1, 1], [1, 1, 1, 1]], device=device, dtype=torch.long)
    decode_mask = torch.tensor([[0, 1, 1, 1, 1], [1, 1, 1, 1, 1]], device=device, dtype=torch.long)
    cache = Cache()
    actual, _, _ = layer(
        hidden_states=hidden_states,
        attention_mask=prefill_mask,
        past_key_values=cache,
        use_cache=True,
    )
    actual_next, _, _ = layer(
        hidden_states=next_hidden_states,
        attention_mask=decode_mask,
        past_key_values=cache,
        use_cache=True,
    )

    expected, expected_next = [], []
    for batch, start in ((0, 1), (1, 0)):
        reference_cache = Cache()
        output, _, _ = layer(
            hidden_states=hidden_states[batch:batch+1, start:],
            past_key_values=reference_cache,
            use_cache=True,
        )
        output_next, _, _ = layer(
            hidden_states=next_hidden_states[batch:batch+1],
            past_key_values=reference_cache,
            use_cache=True,
        )
        expected.append(output.squeeze(0))
        expected_next.append(output_next)

    assert_close("prefill", torch.cat(expected, dim=0), torch.cat([actual[0, 1:], actual[1]], dim=0), 0.005)
    assert_close("decode", torch.cat(expected_next, dim=0), actual_next, 0.005)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("q_len", [4, 20], ids=["q_le_W", "q_gt_W"])
@torch.no_grad()
def test_left_padded_sliding_window_chunked_continuation(dtype: torch.dtype, q_len: int):
    """Left-padded cached multi-token continuation with window_size must preserve
    window_size + q_len - 1 context and match unpadded full-sequence Parallax."""
    torch.manual_seed(42)
    B, T_prefill, H, D, W = 3, 20, 2, 64, 16
    tol = 0.005 if dtype == torch.float16 else 0.02
    layer = Parallax(
        hidden_size=H * D,
        num_heads=H,
        window_size=W,
        layer_idx=0,
    ).to(device=device, dtype=dtype).eval()

    chunk1 = torch.randn(B, T_prefill, H * D, device=device, dtype=dtype)
    chunk2 = torch.randn(B, q_len, H * D, device=device, dtype=dtype)
    step3 = torch.randn(B, 1, H * D, device=device, dtype=dtype)

    # Batch 0: pad=3 (all padding evicted before window),
    # Batch 1: pad=10 (padding extends inside retained W + q_len - 1 window),
    # Batch 2: pad=0 (unpadded).
    pads = (3, 10, 0)
    mask1 = torch.ones((B, T_prefill), device=device, dtype=torch.long)
    for b, p in enumerate(pads):
        if p > 0:
            mask1[b, :p] = 0
    mask2 = torch.cat([mask1, torch.ones((B, q_len), device=device, dtype=torch.long)], dim=1)
    mask3 = torch.cat([mask2, torch.ones((B, 1), device=device, dtype=torch.long)], dim=1)

    cache = Cache()
    out1, _, _ = layer(hidden_states=chunk1, attention_mask=mask1, past_key_values=cache, use_cache=True)
    out2, _, _ = layer(hidden_states=chunk2, attention_mask=mask2, past_key_values=cache, use_cache=True)
    out3, _, _ = layer(hidden_states=step3, attention_mask=mask3, past_key_values=cache, use_cache=True)

    assert torch.isfinite(out1).all()
    assert torch.isfinite(out2).all()
    assert torch.isfinite(out3).all()
    cached_k, cached_v = cache[0]['attn_state']
    assert cached_k.shape == cached_v.shape == (B, W, H * D)
    assert cache.get_seq_length(0) == T_prefill + q_len + 1

    # Compare every valid token against unpadded full-sequence Parallax (no cache).
    for b, p in enumerate(pads):
        full_unpadded = torch.cat([chunk1[b:b+1, p:], chunk2[b:b+1], step3[b:b+1]], dim=1)
        ref_full, _, _ = layer(hidden_states=full_unpadded)
        valid_prefill = T_prefill - p
        assert_close(f"b{b} prefill", ref_full[:, :valid_prefill], out1[b:b+1, p:], tol)
        assert_close(f"b{b} chunk2", ref_full[:, valid_prefill:valid_prefill + q_len], out2[b:b+1], tol)
        assert_close(f"b{b} step3", ref_full[:, -1:], out3[b:b+1], tol)


@pytest.mark.parametrize("q_len", [1, 4, 20])
@torch.no_grad()
def test_short_attention_mask_raises_value_error(q_len: int):
    """Passing an attention_mask shorter than cached KV length must fail explicitly."""
    torch.manual_seed(42)
    B, T_prefill, H, D, W = 2, 20, 2, 64, 16
    layer = Parallax(
        hidden_size=H * D,
        num_heads=H,
        window_size=W,
        layer_idx=0,
    ).to(device=device, dtype=torch.float16).eval()

    chunk1 = torch.randn(B, T_prefill, H * D, device=device, dtype=torch.float16)
    chunk2 = torch.randn(B, q_len, H * D, device=device, dtype=torch.float16)
    cache = Cache()
    layer(hidden_states=chunk1, past_key_values=cache, use_cache=True)

    cached = tuple(t.clone() for t in cache[0]["attn_state"])
    mask = torch.ones((B, W + q_len - 1), device=device, dtype=torch.long)
    short_mask = mask[:, :-1]
    with pytest.raises(ValueError, match="attention_mask length"):
        layer(hidden_states=chunk2, attention_mask=short_mask, past_key_values=cache, use_cache=True)

    assert cache.get_seq_length(0) == T_prefill
    for before, after in zip(cached, cache[0]["attn_state"], strict=True):
        torch.testing.assert_close(before, after, rtol=0, atol=0)

    actual, _, _ = layer(hidden_states=chunk2, attention_mask=mask, past_key_values=cache, use_cache=True)
    expected, _, _ = layer(hidden_states=torch.cat([chunk1, chunk2], dim=1))
    assert_close("retry", expected[:, -q_len:], actual, 0.005)


@torch.no_grad()
def test_parallax_rejects_packed_continuation_before_cache_update():
    torch.manual_seed(42)
    layer = Parallax(hidden_size=128, num_heads=2, layer_idx=0).to(device=device, dtype=torch.bfloat16).eval()
    x = torch.randn(1, 16, 128, device=device, dtype=torch.bfloat16)
    cu_seqlens = torch.tensor([0, 7, 16], device=device, dtype=torch.int32)
    cache = Cache()
    layer(hidden_states=x, past_key_values=cache, use_cache=True, cu_seqlens=cu_seqlens)

    with pytest.raises(ValueError, match="cu_seqlens"):
        layer(hidden_states=x, past_key_values=cache, use_cache=True, cu_seqlens=cu_seqlens)
    assert cache.get_seq_length(0) == x.shape[1]
