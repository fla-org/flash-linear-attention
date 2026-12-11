# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import math

import pytest
import torch
import torch.nn.functional as F

from fla.layers.mla import MultiheadLatentAttention
from fla.models.cache_utils import Cache, FLACache, LegacyFLACache
from fla.modules.rotary.ops import rotary_embedding_ref
from fla.utils import assert_close, device

try:
    import flash_attn  # noqa: F401
    HAS_FLASH = True
except ImportError:
    HAS_FLASH = False

pytestmark = pytest.mark.skipif(not HAS_FLASH, reason="flash-attn is required for MLA")


def _make_layer(window_size=None, rope_scaling=None):
    torch.manual_seed(42)
    return MultiheadLatentAttention(
        hidden_size=32,
        num_heads=2,
        q_lora_rank=None,
        qk_rope_head_dim=16,
        kv_lora_rank=32,
        v_head_dim=16,
        qk_nope_head_dim=16,
        qk_head_dim=32,
        window_size=window_size,
        rope_scaling=rope_scaling,
        layer_idx=0,
    ).to(device=device, dtype=torch.float16).eval()


def _reference(layer, hidden_states, scale=None):
    """Compute causal MLA in fp32 for a batch of unpadded sequences."""
    x = hidden_states.float()
    q = F.linear(x, layer.q_proj.weight.float()).unflatten(-1, (layer.num_heads, layer.qk_head_dim))
    q_pass, q_rot = q.split([layer.qk_nope_head_dim, layer.qk_rope_head_dim], dim=-1)
    down, norm, up = layer.kv_proj
    latent = F.linear(x, down.weight.float())
    latent = F.rms_norm(latent, (layer.kv_lora_rank,), norm.weight.float(), norm.eps)
    kv = F.linear(latent, up.weight.float()).unflatten(-1, (layer.num_heads, -1))
    k_pass, v = kv.split([layer.qk_nope_head_dim, layer.v_head_dim], dim=-1)
    k_rot = F.linear(x, layer.k_rope.weight.float()).unsqueeze(2)

    positions = torch.arange(x.shape[1], device=device)
    dim = layer.qk_rope_head_dim
    inv_freq = layer.rope_theta ** (-torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim)
    angles = positions[:, None] * inv_freq
    cos, sin = angles.cos(), angles.sin()
    q = torch.cat([q_pass, rotary_embedding_ref(q_rot, cos, sin)], dim=-1)
    k = torch.cat([k_pass, rotary_embedding_ref(k_rot, cos, sin).expand_as(q_rot)], dim=-1)

    distance = positions[:, None] - positions
    visible = distance >= 0
    if layer.window_size is not None:
        visible &= distance < layer.window_size
    scores = torch.einsum('bthd,bshd->bhts', q, k) * (layer.qk_head_dim ** -0.5 if scale is None else scale)
    weights = scores.masked_fill(~visible, -torch.inf).softmax(dim=-1)
    output = torch.einsum('bhts,bshd->bthd', weights, v).flatten(2)
    return F.linear(output, layer.o_proj.weight.float())


@pytest.mark.parametrize("q_len", [1, 3, 6], ids=["decode", "chunk", "chunk-larger-than-window"])
@torch.no_grad()
def test_sliding_window_cached_continuation(q_len):
    P, W = 6, 4
    layer = _make_layer(window_size=W)
    x = torch.randn(2, P + q_len, 32, device=device, dtype=torch.float16)
    expected = _reference(layer, x)
    cache = Cache()
    for start, end in ((0, P), (P, P + q_len)):
        actual, _, _ = layer(hidden_states=x[:, start:end], attention_mask=None, past_key_values=cache, use_cache=True)
        assert_close("cached output", expected[:, start:end], actual, 0.005)
        assert cache.get_seq_length(0) == end
        assert all(state.shape[1] == W for state in cache[0]["attn_state"])


@pytest.mark.parametrize("left_padding", [0, 4], ids=["all-valid", "window-internal-left-padding"])
@torch.no_grad()
def test_masked_decode_isolates_batches(left_padding):
    P, W = 6, 4
    layer = _make_layer(window_size=W)
    x = torch.randn(2, P + 1, 32, device=device, dtype=torch.float16)
    mask = torch.ones(2, P + 1, device=device, dtype=torch.long)
    mask[0, :left_padding] = 0
    cache = Cache()
    layer(hidden_states=x[:, :P], attention_mask=mask[:, :P], past_key_values=cache, use_cache=True)
    actual, _, _ = layer(hidden_states=x[:, P:], attention_mask=mask, past_key_values=cache, use_cache=True)

    for batch, start in enumerate((left_padding, 0)):
        expected = _reference(layer, x[batch:batch+1, start:])
        assert_close("masked decode", expected[:, -1:], actual[batch:batch+1], 0.005)
    assert cache.get_seq_length(0) == P + 1
    assert all(state.shape[1] == W for state in cache[0]["attn_state"])


@torch.no_grad()
def test_masked_chunked_continuation_rejected():
    P, W = 6, 4
    layer = _make_layer(window_size=W)
    x = torch.randn(2, P + 3, 32, device=device, dtype=torch.float16)
    mask = torch.ones(2, P + 3, device=device, dtype=torch.long)
    cache = Cache()
    layer(hidden_states=x[:, :P], attention_mask=mask[:, :P], past_key_values=cache, use_cache=True)
    keys, values = (state.clone() for state in cache[0]["attn_state"])

    with pytest.raises(NotImplementedError, match="q_len == k_len"):
        layer(hidden_states=x[:, P:], attention_mask=mask, past_key_values=cache, use_cache=True)

    assert cache.get_seq_length(0) == P
    actual_keys, actual_values = cache[0]["attn_state"]
    assert torch.equal(keys, actual_keys)
    assert torch.equal(values, actual_values)


@pytest.mark.parametrize("cache_kind", ["cache", "legacy", "cache-none-state"])
@torch.no_grad()
def test_cached_continuation_without_attention_state(cache_kind):
    P, T, W = 5, 6, 4
    layer = _make_layer(window_size=W)
    x = torch.randn(2, T, 32, device=device, dtype=torch.float16)
    if cache_kind == "cache-none-state":
        cache = FLACache.from_legacy_cache([None], seen_tokens=P)
    else:
        cache = Cache() if cache_kind == "cache" else LegacyFLACache()
        recurrent_state = torch.zeros(1, device=device)
        cache.update(recurrent_state=recurrent_state, layer_idx=0, offset=P)

    actual, _, _ = layer(hidden_states=x, attention_mask=None, past_key_values=cache, use_cache=True)

    assert_close("prefill without attention state", _reference(layer, x), actual, 0.005)
    assert cache.get_seq_length(0) == P + T
    assert all(state.shape[1] == W for state in cache[0]["attn_state"])
    if cache_kind != "cache-none-state":
        assert cache[0]["recurrent_state"] is recurrent_state


@pytest.mark.parametrize("mode", ["dense", "masked", "varlen"])
@torch.no_grad()
def test_yarn_softmax_scale(mode):
    factor, mscale_all_dim = 40.0, 1.0
    layer = _make_layer(rope_scaling={"rope_type": "yarn", "factor": factor, "mscale_all_dim": mscale_all_dim})
    x = torch.randn(1, 8, 32, device=device, dtype=torch.float16)
    mask = None
    kwargs = {}
    sequences = [x]
    if mode == "masked":
        mask = torch.ones(1, 8, device=device, dtype=torch.long)
        mask[:, :2] = 0
        sequences = [x[:, 2:]]
    elif mode == "varlen":
        kwargs["cu_seqlens"] = torch.tensor([0, 3, 8], device=device, dtype=torch.int32)
        sequences = x.split([3, 5], dim=1)

    actual, _, _ = layer(hidden_states=x, attention_mask=mask, **kwargs)
    if mode == "masked":
        actual = actual[:, 2:]
    scale = layer.qk_head_dim ** -0.5 * (1 + 0.1 * mscale_all_dim * math.log(factor)) ** 2
    expected = torch.cat([_reference(layer, sequence, scale) for sequence in sequences], dim=1)
    unscaled = torch.cat([_reference(layer, sequence) for sequence in sequences], dim=1)
    assert_close("YaRN scale", expected, actual, 0.005)
    assert (actual - unscaled).norm() > 0.005 * unscaled.norm()
