# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pickle

import pytest
import torch

from fla.layers.attn import Attention
from fla.layers.bitattn import BitAttention
from fla.layers.forgetting_attn import ForgettingAttention
from fla.layers.gated_deltanet import GatedDeltaNet
from fla.layers.kda import KimiDeltaAttention
from fla.layers.memory_attn import MemoryAttention
from fla.layers.mla import MultiheadLatentAttention
from fla.layers.moba import MoBA
from fla.layers.nsa import NativeSparseAttention
from fla.layers.parallax import Parallax
from fla.layers.rodimus import SlidingWindowSharedKeyAttention
from fla.layers.rwkv6 import RWKV6Attention
from fla.layers.stickbreaking_attn import StickBreakingAttention
from fla.layers.wall_attn import WallAttention
from fla.models.cache_utils import Cache, FLACache, FLALayer, LegacyFLACache
from fla.ops.log_linear_attn.chunk import LogLinearAttentionState
from fla.utils import IS_AMD, IS_INTEL, IS_NVIDIA, assert_close, device, device_name, find_spec_cached

REQUIRES_FLASH_ATTN = pytest.mark.skipif(find_spec_cached('flash_attn') is None, reason='requires flash-attn')
REQUIRES_STICKBREAKING_GPU = pytest.mark.skipif(
    not (IS_NVIDIA or IS_AMD or IS_INTEL), reason='Stick-breaking attention requires a CUDA/HIP or Intel GPU',
)


@pytest.fixture(params=[FLACache, LegacyFLACache], ids=['layered', 'legacy'])
def cache(request):
    return request.param()


def make_attention_state(length: int, offset: int = 0):
    # token positions make window eviction visible in the cached values
    positions = torch.arange(offset, offset + length, dtype=torch.float32, device=device_name).view(1, length, 1, 1)
    keys = positions.expand(2, length, 2, 3).contiguous()
    return keys, keys + 1000


def make_mla(num_heads=2, **kwargs):
    return MultiheadLatentAttention(
        num_heads=num_heads, q_lora_rank=None, qk_rope_head_dim=32, kv_lora_rank=64, v_head_dim=64, qk_nope_head_dim=64,
        qk_head_dim=None, **kwargs,
    )


def make_moba(num_heads=2, **kwargs):
    # keep prefill within one chunk on flash_attn_varlen_func; multi-chunk MoBA kernels are tested in tests/ops/test_moba.py
    return MoBA(num_heads=num_heads, moba_chunk_size=8, moba_topk=2, **kwargs)


def make_nsa(**kwargs):
    return NativeSparseAttention(
        num_heads=16, num_kv_heads=1, head_dim=64, block_size=16, block_counts=2, window_size=4, **kwargs,
    )


def make_memory(**kwargs):
    return MemoryAttention(vocab_size=32, **kwargs)


@pytest.mark.parametrize('layer_idx', [0, 5, None], ids=['first', 'missing', 'default'])
def test_get_seq_length(layer_idx):
    cache = FLACache()
    assert cache.get_seq_length(layer_idx=layer_idx) == 0

    cache.update(attn_state=make_attention_state(length=10))
    assert cache.get_seq_length(layer_idx=layer_idx) == (0 if layer_idx == 5 else 10)


@pytest.mark.parametrize('num_layers', [4, 8], ids=['4-layers', '8-layers'])
def test_update_layers(num_layers):
    """Layer counters are independent: https://github.com/fla-org/flash-linear-attention/issues/747."""
    cache = FLACache()
    lengths = [layer_idx * 10 for layer_idx in range(num_layers)]
    for layer_idx, length in enumerate(lengths):
        assert cache.get_seq_length(layer_idx=layer_idx) == 0
        cache.update(attn_state=make_attention_state(length=length), layer_idx=layer_idx)
        assert cache.get_seq_length(layer_idx=layer_idx) == length
        assert cache.get_seq_length(layer_idx=layer_idx + 1) == 0

    cache.update(attn_state=make_attention_state(length=5), layer_idx=0)
    assert [cache.get_seq_length(layer_idx=i) for i in range(num_layers)] == [5, *lengths[1:]]


@pytest.mark.parametrize(
    ('num_layers', 'prefill_length', 'update_length', 'num_steps'),
    [
        pytest.param(4, 0, 1, 5, id='decode-from-empty'),
        pytest.param(8, 0, 1, 10, id='decode-many-layers'),
        pytest.param(4, 5, 1, 3, id='decode-after-prefill'),
        pytest.param(8, 10, 1, 3, id='decode-long-prefill'),
        pytest.param(4, 5, 3, 3, id='chunk-after-prefill'),
        pytest.param(4, 0, 5, 4, id='chunk-from-empty'),
        pytest.param(2, 0, 10, 3, id='chunk-two-layers'),
    ],
)
def test_update_decode(cache, num_layers, prefill_length, update_length, num_steps):
    """Layers see the same pre-update RoPE offset: https://github.com/fla-org/flash-linear-attention/issues/766."""
    if prefill_length:
        for layer_idx in range(num_layers):
            cache.update(attn_state=make_attention_state(length=prefill_length), layer_idx=layer_idx, offset=prefill_length)

    for step in range(num_steps):
        past_length = prefill_length + step * update_length
        for layer_idx in range(num_layers):
            assert cache.get_seq_length(layer_idx=layer_idx) == past_length
            cache.update(
                attn_state=make_attention_state(length=update_length, offset=past_length),
                layer_idx=layer_idx,
                offset=update_length,
            )
        assert [cache.get_seq_length(layer_idx=i) for i in range(num_layers)] == [past_length + update_length] * num_layers


@pytest.mark.parametrize('offset', [None, 0, 3], ids=['default', 'zero', 'explicit'])
def test_update_offset(cache, offset):
    state = torch.ones(2, 2, 3, device=device_name)
    cache.update(recurrent_state=state, offset=offset)
    assert cache.get_seq_length() == (1 if offset is None else offset)
    assert cache[0]['recurrent_state'] is state


@pytest.mark.parametrize('batch_size', [1, 2])
def test_update_attention_window_dtype(cache, batch_size):
    prefill = tuple(state[:batch_size].half() for state in make_attention_state(length=4))
    update = tuple(state[:batch_size] for state in make_attention_state(length=2, offset=4))
    cache.update(attn_state=prefill, offset=4, cache_kwargs={'window_size': 4})
    cache.update(attn_state=update, offset=2, cache_kwargs={'window_size': 4})

    expected = tuple(state[:batch_size].half() for state in make_attention_state(length=4, offset=2))
    torch.testing.assert_close(cache[0]['attn_state'], expected, rtol=0, atol=0)


@pytest.mark.parametrize('with_recurrent_state', [False, True], ids=['empty', 'recurrent'])
@pytest.mark.parametrize(
    ('prefill_length', 'update_length', 'initial_window_size', 'window_size'),
    [
        pytest.param(4, 6, 4, 4, id='replace-window'),
        pytest.param(2, 4, 4, 4, id='overflow'),
        pytest.param(7, 2, 4, 4, id='oversized-prefill'),
        pytest.param(4, 1, 4, 4, id='decode'),
        pytest.param(4, 0, 4, 4, id='empty-update'),
        pytest.param(0, 2, 4, 4, id='empty-prefill'),
        pytest.param(1, 1, 4, 4, id='partial-window'),
        pytest.param(2, 3, 1, 1, id='window-one'),
        pytest.param(2, 3, None, None, id='unbounded'),
        pytest.param(6, 1, None, 4, id='enable-window'),
        pytest.param(6, 1, 8, 4, id='shrink-window'),
    ],
)
def test_update_attention(cache, with_recurrent_state, prefill_length, update_length, initial_window_size, window_size):
    recurrent_state = torch.ones(2, 2, 3, device=device_name) if with_recurrent_state else None
    if with_recurrent_state:
        cache.update(recurrent_state=recurrent_state, offset=0)

    prefill = tuple(state.requires_grad_() for state in make_attention_state(length=prefill_length))
    update = tuple(state.requires_grad_() for state in make_attention_state(length=update_length, offset=prefill_length))
    cache.update(attn_state=prefill, offset=prefill_length, cache_kwargs={'window_size': initial_window_size})
    assert cache.get_seq_length() == prefill_length
    prefill_start = 0 if initial_window_size is None else max(0, prefill_length - initial_window_size)
    torch.testing.assert_close(cache[0]['attn_state'], tuple(state[:, prefill_start:] for state in prefill))

    cache.update(attn_state=update, offset=update_length, cache_kwargs={'window_size': window_size})
    total_length = prefill_length + update_length
    start = 0 if window_size is None else max(0, total_length - window_size)
    torch.testing.assert_close(cache[0]['attn_state'], make_attention_state(length=total_length - start, offset=start))
    assert cache.get_seq_length() == total_length
    assert cache[0]['recurrent_state'] is recurrent_state

    sum(state.sum() for state in cache[0]['attn_state']).backward()
    for states, offset, length in ((prefill, 0, prefill_length), (update, prefill_length, update_length)):
        expected = (torch.arange(offset, offset + length, device=device_name) >= start).float().view(1, length, 1, 1)
        for state in states:
            grad = torch.zeros_like(state) if state.grad is None else state.grad
            torch.testing.assert_close(grad, expected.expand_as(state), rtol=0, atol=0)


@pytest.mark.parametrize('length', [3, 6], ids=['keep-prefix', 'evict-prefix'])
@pytest.mark.parametrize('layout', [torch.contiguous_format, torch.channels_last], ids=['dense', 'channels-last'])
def test_update_attention_window_overflow(cache, length, layout):
    prefill = tuple(
        state[:1].contiguous(memory_format=layout).requires_grad_() for state in make_attention_state(length=2)
    )
    update = tuple(
        state[:1].half().contiguous(memory_format=layout).requires_grad_()
        for state in make_attention_state(length=length, offset=2)
    )
    cache.update(attn_state=prefill, offset=2, cache_kwargs={'window_size': 4})
    cache.update(attn_state=update, offset=length, cache_kwargs={'window_size': 4})

    for cached, new, result in zip(prefill, update, cache[0]['attn_state'], strict=True):
        expected = torch.cat([cached, new], dim=1)[:, -4:]
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        assert result.is_contiguous()
        assert result.untyped_storage().nbytes() == result.nbytes
        actual_grads = torch.autograd.grad(result.sum(), (cached, new))
        expected_grads = torch.autograd.grad(expected.sum(), (cached, new))
        torch.testing.assert_close(actual_grads, expected_grads, rtol=0, atol=0)


@pytest.mark.parametrize(
    ('with_recurrent_state', 'update_window'),
    [pytest.param(False, 4, id='replace'), pytest.param(True, 8, id='widen')],
)
def test_update_attention_window_storage(cache, with_recurrent_state, update_window):
    if with_recurrent_state:
        cache.update(recurrent_state=torch.ones(1, 2, 3, device=device_name), offset=0)

    positions = torch.arange(13, dtype=torch.float32, device=device_name).view(1, 13, 1, 1)
    for start, end, window in ((0, 7, 4), (7, 13, update_window)):
        keys = positions[:, start:end].clone()
        cache.update(attn_state=(keys, keys + 1000), offset=end - start, cache_kwargs={'window_size': window})
        expected = positions[:, end - window:end]
        torch.testing.assert_close(cache[0]['attn_state'], (expected, expected + 1000))
        assert cache.get_seq_length() == end
        for state in cache[0]['attn_state']:
            assert state.untyped_storage().nbytes() == state.nbytes


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    'layer_class',
    [
        pytest.param(Attention, id='attention'),
        pytest.param(BitAttention, id='bitattention'),
        pytest.param(make_mla, id='mla', marks=REQUIRES_FLASH_ATTN),
        pytest.param(Parallax, id='parallax'),
        pytest.param(SlidingWindowSharedKeyAttention, id='rodimus-shared-key'),
    ],
)
@pytest.mark.parametrize('continuation_length', [1, 3, 6], ids=['decode', 'chunk', 'chunk-larger-than-window'])
def test_sliding_window_cached_continuation(layer_class, continuation_length):
    B, P, H, D, W = 1, 6, 2, 64, 4
    torch.manual_seed(42)
    layer = layer_class(hidden_size=H * D, num_heads=H, window_size=W, layer_idx=0)
    layer = layer.to(device=device, dtype=torch.float16).eval()
    hidden_states = torch.randn(B, P + continuation_length, H * D, device=device, dtype=torch.float16)

    with torch.no_grad():
        expected_cache = Cache()
        expected = layer(hidden_states=hidden_states, attention_mask=None, past_key_values=expected_cache, use_cache=True)[0]
        cache = Cache()
        actual_prefill = layer(
            hidden_states=hidden_states[:, :P],
            attention_mask=None,
            past_key_values=cache,
            use_cache=True,
        )[0]
        actual = layer(hidden_states=hidden_states[:, P:], attention_mask=None, past_key_values=cache, use_cache=True)[0]

    assert_close('prefill', expected[:, :P], actual_prefill, 0.005)
    assert_close('continuation', expected[:, P:], actual, 0.005)
    cached_k, cached_v = cache[0]['attn_state']
    assert cached_k.shape[:2] == cached_v.shape[:2] == (B, W)
    torch.testing.assert_close(cache[0]['attn_state'], expected_cache[0]['attn_state'])
    assert cache.get_seq_length(0) == P + continuation_length


@pytest.mark.skipif(not (IS_NVIDIA or IS_AMD or IS_INTEL), reason="requires a supported GPU")
@pytest.mark.parametrize('cache_class', [Cache, LegacyFLACache], ids=['layered', 'legacy'])
@REQUIRES_FLASH_ATTN
@torch.no_grad()
def test_mla_sliding_window_masked_decode(cache_class):
    B, P, H, D, W = 2, 5, 2, 64, 4
    torch.manual_seed(42)
    layer = make_mla(hidden_size=H * D, num_heads=H, window_size=W, layer_idx=0)
    layer = layer.to(device=device, dtype=torch.float16).eval()
    hidden_states = torch.randn(B, P + 1, H * D, device=device, dtype=torch.float16)
    attention_mask = torch.ones(B, P + 1, dtype=torch.long, device=device)

    expected_cache = Cache()
    expected = layer(hidden_states=hidden_states, attention_mask=None, past_key_values=expected_cache, use_cache=True)[0]
    cache = cache_class()
    layer(hidden_states=hidden_states[:, :P], attention_mask=None, past_key_values=cache, use_cache=True)
    actual = layer(
        hidden_states=hidden_states[:, P:], attention_mask=attention_mask, past_key_values=cache, use_cache=True,
    )[0]

    assert_close('decode', expected[:, P:], actual, 0.005)
    cached_k, cached_v = cache[0]['attn_state']
    expected_k, expected_v = expected_cache[0]['attn_state']
    assert cached_k.shape[:2] == cached_v.shape[:2] == (B, W)
    torch.testing.assert_close(cached_k, expected_k)
    torch.testing.assert_close(cached_v, expected_v)
    assert cache.get_seq_length(0) == P + 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ('make_layer', 'cache_class', 'with_states', 'q_len', 'mask'),
    [
        pytest.param(Attention, Cache, False, 1, 'ones', id='attention-none-masked'),
        pytest.param(Attention, LegacyFLACache, True, 6, None, id='attention-states-oversized'),
        pytest.param(BitAttention, Cache, True, 6, None, id='bitattention-states-oversized'),
        pytest.param(BitAttention, LegacyFLACache, False, 3, 'left-padded', id='bitattention-none-masked'),
        pytest.param(lambda **kw: MemoryAttention(vocab_size=32, **kw), Cache, True, 3, 'ones', id='memory-states-masked'),
        pytest.param(lambda **kw: MemoryAttention(vocab_size=32, **kw), LegacyFLACache, False, 6, None, id='memory-oversized'),
        pytest.param(Parallax, Cache, False, 3, 'left-padded', id='parallax-none-masked'),
        pytest.param(Parallax, LegacyFLACache, True, 6, None, id='parallax-states-oversized'),
        pytest.param(SlidingWindowSharedKeyAttention, Cache, True, 6, None, id='rodimus-states-oversized'),
        pytest.param(SlidingWindowSharedKeyAttention, LegacyFLACache, False, 1, 'left-padded', id='rodimus-none-masked'),
    ],
)
def test_cached_continuation_without_attention_state(make_layer, cache_class, with_states, q_len, mask):
    B, P, H, D, W = 2, 5, 2, 64, 4
    torch.manual_seed(42)
    layer = make_layer(hidden_size=H * D, num_heads=H, window_size=W, layer_idx=0)
    layer = layer.to(device=device, dtype=torch.float16).eval()
    hidden_states = torch.randn(B, q_len, H * D, device=device, dtype=torch.float16)
    input_ids = torch.randint(0, 32, (B, q_len), device=device)
    next_hidden_states = torch.randn(B, 1, H * D, device=device, dtype=torch.float16)
    next_input_ids = torch.randint(0, 32, (B, 1), device=device)
    recurrent_state = torch.zeros(1, device=device) if with_states else None
    conv_state = torch.zeros(1, device=device) if with_states else None
    legacy_state = None if not with_states else dict(
        recurrent_state=recurrent_state, attn_state=None, conv_state=conv_state, ffn_state=None,
    )
    cache = cache_class.from_legacy_cache(past_key_values=[legacy_state], seen_tokens=P)
    attention_mask = None
    if mask is not None:
        attention_mask = torch.ones(B, P + q_len, dtype=torch.long, device=device)
        if mask == 'left-padded':
            attention_mask[1, :2] = 0
    next_attention_mask = None
    if attention_mask is not None:
        next_attention_mask = torch.cat([attention_mask, attention_mask.new_ones(B, 1)], dim=1)

    with torch.no_grad():
        expected_cache = Cache()
        expected = layer(hidden_states=hidden_states, input_ids=input_ids, past_key_values=expected_cache, use_cache=True)[0]
        output = layer(
            hidden_states=hidden_states,
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=cache,
            use_cache=True,
        )[0]

    assert_close('continuation', expected, output, 0.005)
    cached_k, cached_v = cache[0]['attn_state']
    expected_k, expected_v = expected_cache[0]['attn_state']
    assert cached_k.shape == expected_k.shape
    assert cached_v.shape == expected_v.shape
    assert cached_k.shape[:2] == cached_v.shape[:2] == (B, min(q_len, W))
    torch.testing.assert_close(cached_v, expected_v)
    assert cache[0]['recurrent_state'] is recurrent_state
    assert cache[0]['conv_state'] is conv_state
    assert cache.get_seq_length(0) == P + q_len

    # cached_k is rotated at the legacy seen_tokens offset, so validate it through a 1-token decode
    with torch.no_grad():
        expected_next = layer(
            hidden_states=next_hidden_states,
            input_ids=next_input_ids,
            past_key_values=expected_cache,
            use_cache=True,
        )[0]
        actual_next = layer(
            hidden_states=next_hidden_states,
            input_ids=next_input_ids,
            attention_mask=next_attention_mask,
            past_key_values=cache,
            use_cache=True,
        )[0]

    assert_close('decode', expected_next, actual_next, 0.005)
    assert cache.get_seq_length(0) == P + q_len + 1


@pytest.mark.skipif(not (IS_NVIDIA or IS_AMD or IS_INTEL), reason="requires a supported GPU")
@pytest.mark.parametrize(
    ('make_layer', 'cache_class', 'cache_window', 'with_states', 'q_len', 'mask'),
    [
        pytest.param(make_mla, Cache, 4, False, 3, 'left-padded', id='mla-none-chunk-masked', marks=REQUIRES_FLASH_ATTN),
        pytest.param(make_mla, LegacyFLACache, 4, True, 1, 'ones', id='mla-states-decode-masked', marks=REQUIRES_FLASH_ATTN),
        pytest.param(make_moba, Cache, 4, False, 3, 'left-padded', id='moba-none-chunk-masked', marks=REQUIRES_FLASH_ATTN),
        pytest.param(make_moba, LegacyFLACache, 4, True, 1, 'ones', id='moba-states-decode-masked', marks=REQUIRES_FLASH_ATTN),
        pytest.param(make_moba, Cache, 4, False, 6, None, id='moba-none-oversized', marks=REQUIRES_FLASH_ATTN),
        pytest.param(make_nsa, Cache, None, False, 3, 'left-padded', id='nsa-none-chunk-masked', marks=REQUIRES_FLASH_ATTN),
        pytest.param(make_nsa, LegacyFLACache, None, True, 1, 'ones',
                     id='nsa-states-decode-masked', marks=REQUIRES_FLASH_ATTN),
        pytest.param(
            lambda **kw: StickBreakingAttention(num_heads=2, **kw), Cache, None, False, 3, 'left-padded',
            id='stickbreaking-none-chunk-masked', marks=REQUIRES_STICKBREAKING_GPU,
        ),
        pytest.param(
            lambda **kw: StickBreakingAttention(num_heads=2, **kw), LegacyFLACache, None, True, 1, 'ones',
            id='stickbreaking-states-decode-masked', marks=REQUIRES_STICKBREAKING_GPU,
        ),
    ],
)
@torch.no_grad()
def test_cached_continuation_without_kv_state(make_layer, cache_class, cache_window, with_states, q_len, mask):
    B, P, H, D = 2, 5, 2, 64
    torch.manual_seed(42)
    layer_kwargs = dict(window_size=cache_window) if cache_window is not None else {}
    layer = make_layer(hidden_size=H * D, layer_idx=0, **layer_kwargs)
    layer = layer.to(device=device, dtype=torch.float16).eval()
    hidden_states = torch.randn(B, q_len, H * D, device=device, dtype=torch.float16)
    next_hidden_states = torch.randn(B, 1, H * D, device=device, dtype=torch.float16)
    recurrent_state = torch.zeros(1, device=device) if with_states else None
    conv_state = torch.zeros(1, device=device) if with_states else None
    legacy_state = None if not with_states else dict(
        recurrent_state=recurrent_state, attn_state=None, conv_state=conv_state, ffn_state=None,
    )
    cache = cache_class.from_legacy_cache(past_key_values=[legacy_state], seen_tokens=P)
    attention_mask = None
    if mask is not None:
        attention_mask = torch.ones(B, P + q_len, dtype=torch.long, device=device)
        if mask == 'left-padded':
            attention_mask[1, :2] = 0
    next_attention_mask = None
    if attention_mask is not None:
        next_attention_mask = torch.cat([attention_mask, attention_mask.new_ones(B, 1)], dim=1)

    expected_cache = Cache()
    expected = layer(hidden_states=hidden_states, attention_mask=None, past_key_values=expected_cache, use_cache=True)[0]
    output = layer(hidden_states=hidden_states, attention_mask=attention_mask, past_key_values=cache, use_cache=True)[0]

    assert_close('continuation', expected, output, 0.005)
    cached_k, cached_v = cache[0]['attn_state']
    expected_k, expected_v = expected_cache[0]['attn_state']
    expected_len = q_len if cache_window is None else min(q_len, cache_window)
    assert cached_k.shape == expected_k.shape
    assert cached_v.shape == expected_v.shape
    assert cached_k.shape[:2] == cached_v.shape[:2] == (B, expected_len)
    torch.testing.assert_close(cached_v, expected_v)
    assert cache[0]['recurrent_state'] is recurrent_state
    assert cache[0]['conv_state'] is conv_state
    assert cache.get_seq_length(0) == P + q_len

    # cached_k is rotated at the legacy seen_tokens offset, so validate it through a 1-token decode
    expected_next = layer(
        hidden_states=next_hidden_states,
        attention_mask=None,
        past_key_values=expected_cache,
        use_cache=True,
    )[0]
    actual_next = layer(
        hidden_states=next_hidden_states, attention_mask=next_attention_mask, past_key_values=cache, use_cache=True,
    )[0]

    assert_close('decode', expected_next, actual_next, 0.005)
    assert cache.get_seq_length(0) == P + q_len + 1


@pytest.mark.skipif(not (IS_NVIDIA or IS_AMD or IS_INTEL), reason="requires a supported GPU")
@pytest.mark.parametrize(
    ('make_layer', 'cache_class', 'cache_window', 'legacy_none', 'use_mask', 'q_len'),
    [
        pytest.param(ForgettingAttention, Cache, 4, True, False, 6, id='forgetting-windowed-layered-none'),
        pytest.param(ForgettingAttention, LegacyFLACache, None, False, True, 3, id='forgetting-full-legacy-states-masked'),
        pytest.param(WallAttention, Cache, None, True, True, 3, id='wall-full-layered-none-masked'),
        pytest.param(WallAttention, LegacyFLACache, 4, False, True, 6, id='wall-windowed-legacy-states-masked'),
    ],
)
@torch.no_grad()
def test_prefill_without_cached_attention_state(
    make_layer, cache_class, cache_window, legacy_none, use_mask, q_len,
):
    B, P, H, D = 2, 5, 2, 64
    torch.manual_seed(42)
    layer = make_layer(hidden_size=H * D, num_heads=H, window_size=cache_window, layer_idx=0)
    layer = layer.to(device=device, dtype=torch.float16).eval()
    hidden_states = torch.randn(B, q_len, H * D, device=device, dtype=torch.float16)
    attention_mask = torch.ones(B, P + q_len, dtype=torch.long, device=device) if use_mask else None
    recurrent_state = None if legacy_none else torch.ones(1, device=device)
    conv_state = None if legacy_none else torch.ones(1, device=device)
    legacy_state = None if legacy_none else dict(
        recurrent_state=recurrent_state, attn_state=None, conv_state=conv_state, ffn_state=None,
    )
    cache = cache_class.from_legacy_cache(past_key_values=[legacy_state], seen_tokens=P)
    expected_cache = Cache()

    expected = layer(hidden_states, past_key_values=expected_cache, use_cache=True)[0]
    actual = layer(hidden_states, attention_mask=attention_mask, past_key_values=cache, use_cache=True)[0]

    assert_close('prefill', expected, actual, 0.005)
    assert cache[0]['attn_state'] is not None
    for state, ref_state in zip(cache[0]['attn_state'], expected_cache[0]['attn_state'], strict=True):
        torch.testing.assert_close(state, ref_state)
    assert cache[0]['recurrent_state'] is recurrent_state
    assert cache[0]['conv_state'] is conv_state
    assert cache.get_seq_length(0) == P + q_len

    if make_layer is ForgettingAttention:
        with pytest.raises(AssertionError, match="only support q_len == 1 for decoding"):
            layer(hidden_states, past_key_values=cache, use_cache=True)
    else:
        with pytest.raises(AssertionError, match="attention_mask"):
            layer(hidden_states[:, :1], attention_mask=attention_mask[:, :P + 1], past_key_values=cache, use_cache=True)
    assert cache.get_seq_length(0) == P + q_len


@pytest.mark.skipif(not (IS_NVIDIA or IS_AMD or IS_INTEL), reason="requires a supported GPU")
@pytest.mark.parametrize(
    ('make_layer', 'layer_kwargs', 'cache_class', 'q_len'),
    [
        pytest.param(make_mla, dict(window_size=4), Cache, 3, id='mla-chunk', marks=REQUIRES_FLASH_ATTN),
        pytest.param(make_mla, dict(window_size=4), Cache, 4, id='mla-window-boundary', marks=REQUIRES_FLASH_ATTN),
        pytest.param(make_moba, dict(window_size=4), Cache, 3, id='moba-chunk', marks=REQUIRES_FLASH_ATTN),
        pytest.param(make_moba, dict(window_size=4), Cache, 4, id='moba-window-boundary', marks=REQUIRES_FLASH_ATTN),
        pytest.param(make_nsa, {}, Cache, 3, id='nsa-chunk', marks=REQUIRES_FLASH_ATTN),
        pytest.param(Attention, dict(window_size=4), Cache, 3, id='attention-chunk', marks=REQUIRES_FLASH_ATTN),
        pytest.param(Attention, dict(window_size=4), LegacyFLACache, 4,
                     id='attention-window-boundary', marks=REQUIRES_FLASH_ATTN),
        pytest.param(BitAttention, dict(window_size=4), LegacyFLACache, 3, id='bitattention-chunk', marks=REQUIRES_FLASH_ATTN),
        pytest.param(BitAttention, dict(window_size=4), Cache, 4,
                     id='bitattention-window-boundary', marks=REQUIRES_FLASH_ATTN),
        pytest.param(make_memory, dict(window_size=4), Cache, 3, id='memory-chunk', marks=REQUIRES_FLASH_ATTN),
        pytest.param(make_memory, dict(window_size=4), LegacyFLACache, 4,
                     id='memory-window-boundary', marks=REQUIRES_FLASH_ATTN),
        pytest.param(
            SlidingWindowSharedKeyAttention, dict(window_size=4), LegacyFLACache, 3,
            id='rodimus-chunk', marks=REQUIRES_FLASH_ATTN,
        ),
        pytest.param(
            SlidingWindowSharedKeyAttention, dict(window_size=4), Cache, 4,
            id='rodimus-window-boundary', marks=REQUIRES_FLASH_ATTN,
        ),
    ],
)
@torch.no_grad()
def test_masked_chunked_continuation_rejected(make_layer, layer_kwargs, cache_class, q_len):
    B, P, H, D = 1, 6, 2, 64
    torch.manual_seed(42)
    layer = make_layer(hidden_size=H * D, layer_idx=0, **layer_kwargs).to(device=device, dtype=torch.float16).eval()
    hidden_states = torch.randn(B, P + q_len, H * D, device=device, dtype=torch.float16)
    input_ids = torch.randint(0, 32, (B, P + q_len), device=device)
    attention_mask = torch.ones(B, P + q_len, dtype=torch.long, device=device)

    cache = cache_class()
    layer(
        hidden_states=hidden_states[:, :P],
        input_ids=input_ids[:, :P],
        attention_mask=None,
        past_key_values=cache,
        use_cache=True,
    )
    cached_k, cached_v = (state.clone() for state in cache[0]['attn_state'])

    with pytest.raises(NotImplementedError, match="q_len == k_len"):
        layer(
            hidden_states=hidden_states[:, P:],
            input_ids=input_ids[:, P:],
            attention_mask=attention_mask,
            past_key_values=cache,
            use_cache=True,
        )

    assert cache.get_seq_length(0) == P
    actual_k, actual_v = cache[0]['attn_state']
    assert torch.equal(cached_k, actual_k)
    assert torch.equal(cached_v, actual_v)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ('make_layer', 'cache_class', 'q_len'),
    [
        pytest.param(lambda **kw: GatedDeltaNet(head_dim=64, num_heads=2, **kw), Cache, 3, id='gdn-chunk'),
        pytest.param(lambda **kw: GatedDeltaNet(head_dim=64, num_heads=2, **kw), LegacyFLACache, 1, id='gdn-decode'),
        pytest.param(lambda **kw: KimiDeltaAttention(head_dim=64, num_heads=2, **kw), Cache, 3, id='kda-chunk'),
        pytest.param(lambda **kw: RWKV6Attention(num_heads=2, **kw), LegacyFLACache, 3, id='rwkv6-chunk'),
        pytest.param(lambda **kw: RWKV6Attention(num_heads=2, **kw), Cache, 1, id='rwkv6-decode'),
    ],
)
@torch.no_grad()
def test_recurrent_prefill_with_uninitialized_legacy_cache(make_layer, cache_class, q_len):
    B, P, H, D = 1, 5, 2, 64
    torch.manual_seed(42)
    layer = make_layer(hidden_size=H * D, layer_idx=0).to(device=device, dtype=torch.float16).eval()
    hidden_states = torch.randn(B, q_len, H * D, device=device, dtype=torch.float16)
    cache = cache_class.from_legacy_cache(past_key_values=[None], seen_tokens=P)

    expected = layer(hidden_states)[0]
    actual = layer(hidden_states, past_key_values=cache, use_cache=True)[0]

    assert_close('prefill', expected, actual, 0.005)
    assert cache[0]['recurrent_state'] is not None
    assert cache[0]['conv_state'] is not None
    assert cache.get_seq_length(0) == P + q_len


@pytest.mark.parametrize('operation', ['reorder_cache', 'batch_repeat_interleave', 'batch_select_indices'])
def test_batch_operations(cache, operation):
    state = torch.arange(12, dtype=torch.float32).reshape(3, 2, 2)
    cache.update(recurrent_state=state, conv_state=(state + 20, [state + 40]), offset=5)
    cache.update(attn_state=(state[:, :, None], state[:, :, None] + 60), layer_idx=1, offset=2)

    indices = torch.tensor([2, 0, 2])
    if operation == 'batch_repeat_interleave':
        cache.batch_repeat_interleave(repeats=2)
        indices = torch.arange(3).repeat_interleave(2)
    else:
        getattr(cache, operation)(indices)

    torch.testing.assert_close(cache[0]['recurrent_state'], state[indices])
    torch.testing.assert_close(cache[0]['conv_state'], (state[indices] + 20, [state[indices] + 40]))
    torch.testing.assert_close(cache[1]['attn_state'], (state[indices, :, None], state[indices, :, None] + 60))
    assert cache.get_seq_length(layer_idx=0) == 5
    assert cache.get_seq_length(layer_idx=1) == (5 if isinstance(cache, LegacyFLACache) else 2)


def test_log_linear_state_reorder():
    torch.manual_seed(42)
    state = LogLinearAttentionState(
        ht=torch.randn(3, 1, 1, 2, 2, device=device_name),
        offsets=torch.arange(3, device=device_name),
        q_prev=torch.randn(3, 2, 1, 2, device=device_name),
        k_prev=torch.randn(3, 2, 1, 2, device=device_name),
        v_prev=torch.randn(3, 2, 1, 2, device=device_name),
        g_prev=torch.randn(3, 2, 1, device=device_name),
        level_scales_prev=torch.randn(3, 2, 1, 3, device=device_name),
    )
    cache = Cache()
    cache.update(recurrent_state=state, layer_idx=0, offset=3)
    indices = torch.tensor([1, 0, 1], device=device_name)

    cache.reorder_cache(indices)

    transformed = cache[0]['recurrent_state']
    assert type(transformed) is LogLinearAttentionState
    for name, value in vars(state).items():
        torch.testing.assert_close(getattr(transformed, name), value[indices])


@pytest.mark.parametrize('max_length', [5, -2], ids=['absolute', 'relative'])
def test_crop(max_length):
    cache = FLACache()
    state = make_attention_state(length=7)
    cache.update(attn_state=state)
    cache.crop(max_length=max_length)

    torch.testing.assert_close(cache[0]['attn_state'], tuple(tensor[:, :5] for tensor in state))
    assert cache.get_seq_length() == 5
    assert cache.get_mask_sizes(query_length=3, layer_idx=0) == (8, 0)


def test_crop_recurrent():
    cache = FLACache()
    attention_state = make_attention_state(length=4)
    recurrent_state = torch.ones(2, 1, 3, 3, device=device_name)
    cache.update(attn_state=attention_state)
    cache.update(recurrent_state=recurrent_state, layer_idx=1, offset=4)

    with pytest.raises(NotImplementedError, match='rollback'):
        cache.crop(max_length=2)
    assert cache[0]['attn_state'][0] is attention_state[0]
    assert cache[1]['recurrent_state'] is recurrent_state
    assert cache.get_seq_length(layer_idx=0) == cache.get_seq_length(layer_idx=1) == 4


def test_crop_sliding_window():
    cache = FLACache()
    cache.update(attn_state=make_attention_state(length=7), cache_kwargs={'window_size': 4})
    assert cache.get_mask_sizes(query_length=3, layer_idx=0) == (6, 4)

    with pytest.raises(NotImplementedError, match='sliding-window'):
        cache.crop(max_length=5)
    assert cache.get_seq_length() == 7


@pytest.mark.parametrize('source', ['legacy', 'widened', 'disabled'])
def test_crop_truncated_attention_history(source):
    cache = FLACache()
    state = make_attention_state(length=7)
    cache.update(attn_state=state, layer_idx=0)
    cache.update(attn_state=state, layer_idx=1, cache_kwargs={'window_size': 4})

    if source == 'legacy':
        cache = FLACache.from_legacy_cache(cache.to_legacy_cache(), seen_tokens=7)
    else:
        update = make_attention_state(length=1, offset=7)
        cache.update(attn_state=update, layer_idx=0)
        window = 8 if source == 'widened' else None
        cache.update(attn_state=update, layer_idx=1, cache_kwargs={'window_size': window})

    # Only layer 1 evicted positions 0 through 2. Its mask starts at position 3.
    length = cache.get_seq_length()
    retained = 4 if source == 'legacy' else 5
    assert cache.get_mask_sizes(query_length=2, layer_idx=0) == (length + 2, 0)
    assert cache.get_mask_sizes(query_length=2, layer_idx=1) == (retained + 2, 3)

    # Reject the rollback before cropping layer 0.
    before = [layer['attn_state'] for layer in cache]
    with pytest.raises(NotImplementedError, match='sliding-window'):
        cache.crop(-2)
    for i, tensors in enumerate(before):
        assert cache.get_seq_length(i) == length
        assert cache[i]['attn_state'] is tensors


@pytest.mark.parametrize(('cache_class', 'expected_states'), [(FLACache, [None, None]), (LegacyFLACache, [])])
@pytest.mark.parametrize('window_size', [None, 4], ids=['full', 'sliding'])
def test_reset(cache_class, expected_states, window_size):
    cache = cache_class()
    initial_length = 7 if window_size is not None else 3
    cache_kwargs = {'window_size': window_size} if window_size is not None else None
    for layer_idx in range(2):
        cache.update(
            attn_state=make_attention_state(length=initial_length, offset=layer_idx * 10),
            layer_idx=layer_idx,
            offset=initial_length,
            cache_kwargs=cache_kwargs,
        )
    assert cache.get_seq_length() == initial_length

    cache.reset()
    assert cache.get_seq_length() == 0
    assert list(cache) == expected_states
    if isinstance(cache, FLACache):
        for layer in cache.layers:
            assert layer.window_size is None
            assert layer.is_sliding is False
            assert layer.is_initialized is False

    state = make_attention_state(length=5, offset=20)
    cache.update(attn_state=state, layer_idx=0, offset=5)
    torch.testing.assert_close(cache[0]['attn_state'], state)
    assert cache.get_seq_length(layer_idx=0) == 5
    if isinstance(cache, FLACache):
        assert cache.layers[0].window_size is None
        assert cache.layers[0].is_sliding is False
        assert cache.get_mask_sizes(query_length=2, layer_idx=0) == (7, 0)
        cache.crop(-1)
        assert cache.get_seq_length(layer_idx=0) == 4
        torch.testing.assert_close(cache[0]['attn_state'], tuple(tensor[:, :-1] for tensor in state))


@pytest.mark.parametrize('state', [None, {}, {'recurrent_state': None}], ids=['uninitialized', 'empty', 'none-value'])
def test_layer_offload_empty(state):
    layer = FLALayer()
    layer.state = state
    layer.offload()
    layer.prefetch()
    assert layer.state == state


@pytest.mark.parametrize(
    ('state_name', 'as_tuple'),
    [('recurrent_state', False), ('recurrent_state', True), ('attn_state', True), ('conv_state', True), ('ffn_state', False)],
    ids=['recurrent', 'composite-recurrent', 'attention', 'convolution', 'feed-forward'],
)
def test_layer_offload(state_name, as_tuple):
    layer = FLALayer()
    tensor = torch.arange(12, dtype=torch.float32, device=device_name).reshape(1, 4, 1, 3)
    state = (tensor, tensor + 1) if as_tuple else tensor
    layer.update(**{state_name: state})

    for action, expected_device in ((layer.offload, torch.device('cpu')), (layer.prefetch, tensor.device)):
        action()
        restored = layer.state[state_name]
        tensors = restored if as_tuple else (restored,)
        expected = state if as_tuple else (state,)
        for actual, original in zip(tensors, expected, strict=True):
            assert actual.device == expected_device
            torch.testing.assert_close(actual.cpu(), original.cpu())


@pytest.mark.parametrize(
    ('window_size', 'initial_length', 'reused_length'),
    [(None, 5, 2), (4, 7, 5)],
    ids=['full', 'sliding'],
)
def test_layer_reset(window_size, initial_length, reused_length):
    layer = FLALayer()
    cache_kwargs = {'window_size': window_size} if window_size is not None else None
    layer.update(attn_state=make_attention_state(length=initial_length), cache_kwargs=cache_kwargs)
    assert layer.state is not None
    assert layer.get_seq_length() == initial_length
    assert layer.window_size == window_size
    assert layer.is_sliding is (window_size is not None)

    layer.reset()
    assert layer.state is None
    assert layer.get_seq_length() == 0
    assert layer.window_size is None
    assert layer.is_sliding is False
    assert layer.is_initialized is False

    state = make_attention_state(length=reused_length, offset=20)
    layer.update(attn_state=state)
    assert layer.window_size is None
    assert layer.is_sliding is False
    torch.testing.assert_close(layer.state['attn_state'], state)
    assert layer.get_seq_length() == reused_length
    assert layer.get_mask_sizes(query_length=2) == (reused_length + 2, 0)
    layer.crop(-1)
    assert layer.get_seq_length() == reused_length - 1
    torch.testing.assert_close(layer.state['attn_state'], tuple(tensor[:, :-1] for tensor in state))


def test_reuse_fla_cache():
    cache = FLACache()
    cache.update(attn_state=make_attention_state(length=7), cache_kwargs={'window_size': 4})

    restored = Cache.from_legacy_cache(cache)
    assert restored is cache
    restored.update(attn_state=make_attention_state(length=1, offset=7))
    assert cache.get_seq_length() == 8
    assert cache.get_mask_sizes(query_length=1, layer_idx=0) == (4, 5)
    torch.testing.assert_close(cache[0]['attn_state'], make_attention_state(length=4, offset=4))


@pytest.mark.parametrize('container', [list, tuple], ids=['list', 'tuple'])
@pytest.mark.parametrize('seen_tokens', [0, 17], ids=['zero-tokens', 'seen-tokens'])
def test_legacy_conversion(cache, container, seen_tokens):
    cache.update(attn_state=make_attention_state(length=4, offset=10), offset=4)
    legacy_state = container([None, *cache.to_legacy_cache()])
    restored = type(cache).from_legacy_cache(past_key_values=legacy_state, seen_tokens=seen_tokens)

    torch.testing.assert_close(restored.to_legacy_cache(), tuple(legacy_state))
    assert restored.get_seq_length() == seen_tokens

    restored.update(attn_state=make_attention_state(length=2, offset=4), layer_idx=0, offset=2)
    torch.testing.assert_close(restored[0]['attn_state'], make_attention_state(length=2, offset=4))


@pytest.mark.parametrize('seen_tokens', [0, 5], ids=['zero-tokens', 'seen-tokens'])
def test_legacy_conversion_offload(seen_tokens):
    cache = FLACache()
    state = torch.arange(24, dtype=torch.float32, device=device_name).reshape(2, 3, 4)
    cache.update(recurrent_state=state, offset=seen_tokens)
    restored = FLACache.from_legacy_cache(past_key_values=cache.to_legacy_cache(), seen_tokens=seen_tokens)
    restored.layers[0].offload()
    restored.layers[0].prefetch()

    assert restored[0]['recurrent_state'].device == state.device
    torch.testing.assert_close(restored[0]['recurrent_state'], state)
    assert restored.get_seq_length() == seen_tokens


@pytest.mark.parametrize('module_name', ['fla.models.utils', 'fla.models.cache_utils'], ids=['legacy', 'canonical'])
@pytest.mark.parametrize('cache_class', [Cache, FLACache, LegacyFLACache])
def test_pickle(monkeypatch, module_name, cache_class):
    cache = cache_class()
    recurrent_state = (torch.arange(24).reshape(1, 2, 3, 4), torch.arange(6).reshape(1, 2, 3))
    cache.update(recurrent_state=recurrent_state, attn_state=make_attention_state(length=4, offset=10), offset=4)

    with monkeypatch.context() as patch:
        for cls in (Cache, FLACache, FLALayer, LegacyFLACache):
            patch.setattr(cls, '__module__', module_name)
        checkpoint = pickle.dumps(cache)
    restored = pickle.loads(checkpoint)

    assert type(restored) is cache_class
    torch.testing.assert_close(restored[0]['recurrent_state'], recurrent_state)
    torch.testing.assert_close(restored[0]['attn_state'], make_attention_state(length=4, offset=10))
    assert restored.get_seq_length() == 4

    restored.update(attn_state=make_attention_state(length=2, offset=14), offset=2)
    torch.testing.assert_close(restored[0]['recurrent_state'], recurrent_state)
    torch.testing.assert_close(restored[0]['attn_state'], make_attention_state(length=6, offset=10))
    assert restored.get_seq_length() == 6
