# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch

from fla.layers.path_attn import PaTHAttention
from fla.models.cache_utils import Cache, LegacyFLACache
from fla.utils import assert_close, device


@pytest.mark.parametrize(
    ('dtype', 'use_mask'),
    [
        pytest.param(torch.float16, True, id='fp16-with_mask'),
        pytest.param(torch.float16, False, id='fp16-without_mask'),
        pytest.param(torch.bfloat16, True, id='bf16-with_mask'),
        pytest.param(torch.bfloat16, False, id='bf16-without_mask'),
    ],
)
def test_decode_rejects_multi_token_query(dtype: torch.dtype, use_mask: bool):
    B, T, H, D = 2, 8, 2, 64
    torch.manual_seed(42)
    layer = PaTHAttention(
        hidden_size=H * D,
        num_heads=H,
        layer_idx=0,
    ).to(device=device, dtype=dtype).eval()
    hidden_states = torch.randn(B, T, H * D, device=device, dtype=dtype)
    chunk_hidden_states = torch.randn(B, 3, H * D, device=device, dtype=dtype)
    next_hidden_states = torch.randn(B, 1, H * D, device=device, dtype=dtype)
    attention_mask = torch.ones(B, T, dtype=torch.long, device=device) if use_mask else None
    tol = 0.005 if dtype == torch.float16 else 0.02

    with torch.no_grad():
        expected, _, _ = layer(hidden_states=hidden_states)
        expected_next, _, _ = layer(hidden_states=torch.cat([hidden_states, next_hidden_states], dim=1))
        cache = Cache()
        actual, _, returned_cache = layer(
            hidden_states=hidden_states, attention_mask=attention_mask, past_key_values=cache, use_cache=True)
        cached_k, cached_v = cache[0]['attn_state']
        cached_k, cached_v = cached_k.clone(), cached_v.clone()
        cached_conv = cache[0]['conv_state'].clone()
        with pytest.raises(AssertionError, match="only support q_len == 1 for decoding"):
            layer(
                hidden_states=chunk_hidden_states,
                attention_mask=torch.ones(B, 3, dtype=torch.long, device=device) if use_mask else None,
                past_key_values=cache,
                use_cache=True,
            )
        assert cache.get_seq_length(0) == T
        assert torch.equal(cache[0]['attn_state'][0], cached_k)
        assert torch.equal(cache[0]['attn_state'][1], cached_v)
        assert torch.equal(cache[0]['conv_state'], cached_conv)
        actual_next, _, _ = layer(
            hidden_states=next_hidden_states,
            attention_mask=torch.ones(B, T + 1, dtype=torch.long, device=device) if use_mask else None,
            past_key_values=cache,
            use_cache=True,
        )

    assert_close("prefill", expected, actual, tol)
    assert_close("decode", expected_next[:, -1:], actual_next, tol)
    assert returned_cache is cache


@pytest.mark.parametrize(
    ('cache_class', 'legacy_none', 'use_mask', 'q_len', 'use_forget_gate'),
    [
        pytest.param(Cache, True, False, 1, False, id='cache-none-unmasked-decode'),
        pytest.param(LegacyFLACache, False, True, 1, True, id='legacy-states-masked-gated-decode'),
        pytest.param(Cache, False, True, 3, False, id='cache-states-masked-chunk'),
        pytest.param(LegacyFLACache, True, False, 3, True, id='legacy-none-unmasked-gated-chunk'),
    ],
)
@torch.no_grad()
def test_prefill_without_cached_attention_state(
    cache_class: type,
    legacy_none: bool,
    use_mask: bool,
    q_len: int,
    use_forget_gate: bool,
):
    B, P, H, D = 2, 5, 2, 64
    torch.manual_seed(42)
    dtype = torch.float16
    layer = PaTHAttention(
        hidden_size=H * D,
        num_heads=H,
        use_forget_gate=use_forget_gate,
        layer_idx=0,
    ).to(device=device, dtype=dtype).eval()
    hidden_states = torch.randn(B, q_len, H * D, device=device, dtype=dtype)
    next_hidden_states = torch.randn(B, 1, H * D, device=device, dtype=dtype)
    recurrent_state = None if legacy_none else torch.randn(B, H, D, D, device=device, dtype=dtype)
    conv_state = None if legacy_none else torch.randn(B, H * D, 3, device=device, dtype=dtype)
    legacy_state = None if legacy_none else dict(
        recurrent_state=recurrent_state,
        attn_state=None,
        conv_state=conv_state,
        ffn_state=None,
    )
    cache = cache_class.from_legacy_cache(past_key_values=[legacy_state], seen_tokens=P)
    attention_mask = torch.ones(B, P + q_len, dtype=torch.long, device=device) if use_mask else None

    expected, _, _ = layer(hidden_states=hidden_states)
    expected_next, _, _ = layer(hidden_states=torch.cat([hidden_states, next_hidden_states], dim=1))
    actual, _, returned_cache = layer(
        hidden_states=hidden_states,
        attention_mask=attention_mask,
        past_key_values=cache,
        use_cache=True,
    )

    assert returned_cache is cache
    assert cache.get_seq_length(0) == P + q_len
    assert cache[0]['recurrent_state'] is recurrent_state
    assert cache[0]['attn_state'] is not None
    assert cache[0]['conv_state'] is not None

    actual_next, _, _ = layer(
        hidden_states=next_hidden_states,
        attention_mask=torch.ones(B, P + q_len + 1, dtype=torch.long, device=device) if use_mask else None,
        past_key_values=cache,
        use_cache=True,
    )

    assert_close("prefill", expected, actual, 0.005)
    assert_close("decode", expected_next[:, -1:], actual_next, 0.005)
    assert cache.get_seq_length(0) == P + q_len + 1
    assert cache[0]['recurrent_state'] is recurrent_state
    assert cache[0]['attn_state'][0].shape[1] == q_len + 1


@pytest.mark.parametrize(
    ('cache_class', 'q_len', 'use_forget_gate'),
    [
        pytest.param(Cache, 3, False, id='cache-chunk'),
        pytest.param(Cache, 1, True, id='cache-decode-gated'),
        pytest.param(LegacyFLACache, 1, False, id='legacy-decode'),
    ],
)
@torch.no_grad()
def test_read_only_call_keeps_cache(cache_class: type, q_len: int, use_forget_gate: bool):
    """A call with an existing cache and `use_cache=False` leaves every cached state and the token count unchanged."""
    B, T, H, D = 2, 8, 2, 64
    torch.manual_seed(42)
    dtype = torch.float16
    layer = PaTHAttention(
        hidden_size=H * D,
        num_heads=H,
        use_forget_gate=use_forget_gate,
        layer_idx=0,
    ).to(device=device, dtype=dtype).eval()
    cache = cache_class()
    layer(torch.randn(B, T, H * D, device=device, dtype=dtype), past_key_values=cache, use_cache=True)

    state = cache[0]
    attn_state = [s.clone() for s in state['attn_state']]
    conv_state = state['conv_state'].clone()
    seen = cache.get_seq_length(0)

    hidden_states = torch.randn(B, q_len, H * D, device=device, dtype=dtype)
    expected = layer(hidden_states)[0]
    actual = layer(hidden_states, past_key_values=cache, use_cache=False)[0]

    assert cache.get_seq_length(0) == seen
    for saved, current in zip(attn_state, cache[0]['attn_state']):
        assert torch.equal(saved, current)
    assert torch.equal(conv_state, cache[0]['conv_state'])
    assert_close('read-only', expected, actual, 0.005)


@pytest.mark.parametrize('use_qk_norm', [False, True])
@pytest.mark.parametrize('use_mask', [False, True])
@pytest.mark.parametrize('use_forget_gate', [False, True])
@torch.no_grad()
def test_qk_norm_prefill_and_decode(use_qk_norm: bool, use_mask: bool, use_forget_gate: bool):
    B, T, H, D = 2, 8, 2, 64
    torch.manual_seed(42)
    dtype = torch.bfloat16
    layer = PaTHAttention(
        hidden_size=H * D,
        num_heads=H,
        use_qk_norm=use_qk_norm,
        use_w_shortconv=False,
        use_forget_gate=use_forget_gate,
        layer_idx=0,
    ).to(device=device, dtype=dtype).eval()
    if use_qk_norm:
        layer.maybe_q_norm.weight.fill_(0.75)
        layer.maybe_k_norm.weight.fill_(1.5)
    hidden_states = torch.randn(B, T + 2, H * D, device=device, dtype=dtype)
    cache = Cache()
    mask = torch.ones(B, T, device=device, dtype=torch.long)

    expected, _, _ = layer(hidden_states[:, :T])
    actual, _, _ = layer(
        hidden_states[:, :T], attention_mask=mask if use_mask else None,
        past_key_values=cache, use_cache=True,
    )
    assert_close('prefill qk norm', expected, actual, 0.02)
    if use_mask:
        masked, _, _ = layer(hidden_states[:, :T], attention_mask=mask)
        assert_close('masked no-cache prefill', expected, masked, 0.02)

    for step in range(T, T + 2):
        expected, _, _ = layer(hidden_states[:, :step + 1])
        mask = torch.ones(B, step + 1, device=device, dtype=torch.long)
        actual, _, _ = layer(
            hidden_states[:, step:step + 1], attention_mask=mask if use_mask else None,
            past_key_values=cache, use_cache=True,
        )
        assert_close('decode qk norm', expected[:, -1:], actual, 0.02)
        projected_k = layer.k_proj(hidden_states[:, step:step + 1]).reshape(B, 1, H, D)
        expected_k = layer.maybe_k_norm(projected_k).reshape(B, 1, H * D)
        assert_close('cached new key', expected_k, cache[0]['attn_state'][0][:, -1:], 0.02)
        assert cache.get_seq_length(0) == step + 1
