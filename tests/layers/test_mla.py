# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch
import torch.nn as nn

from fla.layers import mla
from fla.models.cache_utils import Cache, FLACache, LegacyFLACache


class _ReferenceRotary(nn.Module):
    def __init__(self, dim: int, base: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.register_buffer("inv_freq", 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)))

    def _rotate(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        freqs = positions.unsqueeze(-1).float() * self.inv_freq.to(x.device)
        cos = torch.cos(freqs).unsqueeze(2).to(x.dtype)
        sin = torch.sin(freqs).unsqueeze(2).to(x.dtype)
        x1, x2 = x[..., :self.dim // 2], x[..., self.dim // 2:]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        seqlen_offset: int | torch.Tensor = 0,
        max_seqlen: int | None = None,
        cu_seqlens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len = q.shape[:2]
        if cu_seqlens is not None:
            positions = torch.cat([
                torch.arange(int(cu_seqlens[i + 1] - cu_seqlens[i]), device=q.device)
                for i in range(len(cu_seqlens) - 1)
            ]).unsqueeze(0)
        else:
            positions = torch.arange(seq_len, device=q.device).unsqueeze(0).expand(batch_size, seq_len)
            if isinstance(seqlen_offset, torch.Tensor):
                positions = positions + seqlen_offset.to(q.device).unsqueeze(1)
            else:
                positions = positions + seqlen_offset
            positions = positions.clamp(min=0)
        return self._rotate(q, positions), self._rotate(k, positions)


def _reference_flash_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
    softmax_scale: float | None = None,
) -> torch.Tensor:
    q_len, k_len = q.shape[1], k.shape[1]
    scale = (q.shape[-1] ** -0.5) if softmax_scale is None else softmax_scale
    scores = torch.einsum("bthd,bshd->bhts", q.float(), k.float()) * scale
    q_pos = torch.arange(k_len - q_len, k_len, device=q.device)[:, None]
    k_pos = torch.arange(k_len, device=q.device)[None, :]
    mask = torch.ones((q_len, k_len), dtype=torch.bool, device=q.device)
    if causal:
        mask &= k_pos <= q_pos
    left, right = window_size
    if left >= 0:
        mask &= k_pos >= (q_pos - left)
    if right >= 0:
        mask &= k_pos <= (q_pos + right)
    scores = scores.masked_fill(~mask[None, None], float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.einsum("bhts,bshd->bthd", probs, v.float()).to(q.dtype)


def _make_cpu_mla(
    monkeypatch: pytest.MonkeyPatch,
    recorded_scales: list[float | None] | None = None,
    **kwargs,
) -> mla.MultiheadLatentAttention:
    def fake_flash_attn_func(
        q,
        k,
        v,
        causal: bool = False,
        window_size: tuple[int, int] = (-1, -1),
        softmax_scale: float | None = None,
    ):
        if recorded_scales is not None:
            recorded_scales.append(softmax_scale)
        return _reference_flash_attn(
            q,
            k,
            v,
            causal=causal,
            window_size=window_size,
            softmax_scale=softmax_scale,
        )

    def fake_flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        causal: bool = False,
        window_size: tuple[int, int] = (-1, -1),
        softmax_scale: float | None = None,
    ):
        if recorded_scales is not None:
            recorded_scales.append(softmax_scale)
        out = torch.empty_like(q)
        for b in range(len(cu_seqlens_q) - 1):
            qs, qe = int(cu_seqlens_q[b]), int(cu_seqlens_q[b + 1])
            ks, ke = int(cu_seqlens_k[b]), int(cu_seqlens_k[b + 1])
            out[qs:qe] = _reference_flash_attn(
                q[qs:qe].unsqueeze(0),
                k[ks:ke].unsqueeze(0),
                v[ks:ke].unsqueeze(0),
                causal=causal,
                window_size=window_size,
                softmax_scale=softmax_scale,
            ).squeeze(0)
        return out

    monkeypatch.setattr(mla, "flash_attn_func", fake_flash_attn_func)
    monkeypatch.setattr(mla, "flash_attn_varlen_func", fake_flash_attn_varlen_func, raising=False)

    layer = mla.MultiheadLatentAttention(
        hidden_size=32,
        num_heads=2,
        q_lora_rank=None,
        qk_rope_head_dim=8,
        kv_lora_rank=16,
        v_head_dim=8,
        qk_nope_head_dim=8,
        qk_head_dim=16,
        layer_idx=0,
        **kwargs,
    )
    layer.kv_proj[1] = nn.RMSNorm(layer.kv_lora_rank, eps=1e-5)
    layer.rotary = _ReferenceRotary(dim=layer.qk_rope_head_dim, base=layer.rope_theta)
    return layer.eval()


@pytest.mark.parametrize("left_padding", [0, 2, 4], ids=["all-valid", "left-padded", "window-internal-left-padded"])
def test_sliding_window_cached_decode_isolates_batches(
    monkeypatch: pytest.MonkeyPatch,
    left_padding: int,
):
    torch.manual_seed(42)
    B, P, W = 2, 6, 4
    layer = _make_cpu_mla(monkeypatch, window_size=W)
    hidden_states = torch.randn(B, P + 1, 32)
    attention_mask = torch.ones(B, P + 1, dtype=torch.long)
    if left_padding:
        attention_mask[0, :left_padding] = 0

    with torch.no_grad():
        expected, _, _ = layer(hidden_states=hidden_states, attention_mask=attention_mask)

        cache = Cache()
        layer(
            hidden_states=hidden_states[:, :P],
            attention_mask=attention_mask[:, :P],
            past_key_values=cache,
            use_cache=True,
        )
        cached_k, cached_v = cache[0]["attn_state"]
        assert cached_k.shape == (B, W, layer.num_heads, layer.qk_head_dim)
        assert cached_v.shape == (B, W, layer.num_heads, layer.v_head_dim)
        assert cache.get_seq_length(0) == P

        actual, _, _ = layer(
            hidden_states=hidden_states[:, P:],
            attention_mask=attention_mask,
            past_key_values=cache,
            use_cache=True,
        )
        cached_k, cached_v = cache[0]["attn_state"]
        assert cached_k.shape == (B, W, layer.num_heads, layer.qk_head_dim)
        assert cached_v.shape == (B, W, layer.num_heads, layer.v_head_dim)
        assert cache.get_seq_length(0) == P + 1

        # perturbing batch 0 must not leak into batch 1's sliding-window decode
        perturbed = hidden_states.clone()
        perturbed[0, :P] = torch.randn_like(perturbed[0, :P]) * 10.0
        perturbed_cache = Cache()
        layer(
            hidden_states=perturbed[:, :P],
            attention_mask=attention_mask[:, :P],
            past_key_values=perturbed_cache,
            use_cache=True,
        )
        perturbed_decode, _, _ = layer(
            hidden_states=perturbed[:, P:],
            attention_mask=attention_mask,
            past_key_values=perturbed_cache,
            use_cache=True,
        )

    torch.testing.assert_close(actual, expected[:, P:], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(perturbed_decode[1], actual[1], rtol=0, atol=0)


@pytest.mark.parametrize(
    "continuation_length",
    [1, 3, 6],
    ids=["decode", "chunk", "chunk-larger-than-window"],
)
def test_sliding_window_cached_continuation(
    monkeypatch: pytest.MonkeyPatch,
    continuation_length: int,
):
    torch.manual_seed(42)
    B, P, W = 2, 6, 4
    layer = _make_cpu_mla(monkeypatch, window_size=W)
    hidden_states = torch.randn(B, P + continuation_length, 32)

    with torch.no_grad():
        expected_cache = Cache()
        expected, _, _ = layer(
            hidden_states=hidden_states,
            attention_mask=None,
            past_key_values=expected_cache,
            use_cache=True,
        )

        cache = Cache()
        actual_prefill, _, _ = layer(
            hidden_states=hidden_states[:, :P],
            attention_mask=None,
            past_key_values=cache,
            use_cache=True,
        )
        actual_cont, _, _ = layer(
            hidden_states=hidden_states[:, P:],
            attention_mask=None,
            past_key_values=cache,
            use_cache=True,
        )

    torch.testing.assert_close(actual_prefill, expected[:, :P], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(actual_cont, expected[:, P:], rtol=1e-5, atol=1e-5)
    cached_k, cached_v = cache[0]["attn_state"]
    assert cached_k.shape == (B, W, layer.num_heads, layer.qk_head_dim)
    assert cached_v.shape == (B, W, layer.num_heads, layer.v_head_dim)
    torch.testing.assert_close(cache[0]["attn_state"], expected_cache[0]["attn_state"])
    assert cache.get_seq_length(0) == P + continuation_length


@pytest.mark.parametrize(
    "cache_kind",
    ["cache", "legacy", "legacy-none-state"],
    ids=["cache", "legacy", "legacy-none-state"],
)
def test_cached_continuation_without_attention_state(
    monkeypatch: pytest.MonkeyPatch,
    cache_kind: str,
):
    torch.manual_seed(42)
    B, P, T, W = 2, 5, 6, 4
    layer = _make_cpu_mla(monkeypatch, window_size=W)
    hidden_states = torch.randn(B, T, 32)
    recurrent_state = torch.zeros(1)
    if cache_kind == "legacy-none-state":
        cache = FLACache.from_legacy_cache([None], seen_tokens=P)
    else:
        cache = Cache() if cache_kind == "cache" else LegacyFLACache()
        cache.update(recurrent_state=recurrent_state, layer_idx=0, offset=P)

    with torch.no_grad():
        output, _, _ = layer(
            hidden_states=hidden_states,
            attention_mask=None,
            past_key_values=cache,
            use_cache=True,
        )

    assert output.shape == (B, T, 32)
    assert torch.isfinite(output).all()
    if cache_kind != "legacy-none-state":
        assert cache[0]["recurrent_state"] is recurrent_state
    cached_k, cached_v = cache[0]["attn_state"]
    assert cached_k.shape == (B, W, layer.num_heads, layer.qk_head_dim)
    assert cached_v.shape == (B, W, layer.num_heads, layer.v_head_dim)
    assert cache.get_seq_length(0) == P + T


@pytest.mark.parametrize("continuation_length", [3, 4], ids=["chunk-lt-window", "chunk-eq-window"])
def test_masked_chunked_continuation_rejected(
    monkeypatch: pytest.MonkeyPatch,
    continuation_length: int,
):
    torch.manual_seed(42)
    B, P, W = 2, 6, 4
    layer = _make_cpu_mla(monkeypatch, window_size=W)
    hidden_states = torch.randn(B, P + continuation_length, 32)
    attention_mask = torch.ones(B, P + continuation_length, dtype=torch.long)

    cache = Cache()
    with torch.no_grad():
        layer(
            hidden_states=hidden_states[:, :P],
            attention_mask=attention_mask[:, :P],
            past_key_values=cache,
            use_cache=True,
        )
        with pytest.raises(NotImplementedError, match="q_len == k_len"):
            layer(
                hidden_states=hidden_states[:, P:],
                attention_mask=attention_mask,
                past_key_values=cache,
                use_cache=True,
            )
    assert cache.get_seq_length(0) == P


@pytest.mark.parametrize(
    ("rope_scaling", "mode"),
    [
        pytest.param(None, "dense", id="default-dense"),
        pytest.param({"rope_type": "yarn", "factor": 40.0, "mscale_all_dim": 1.0}, "dense", id="yarn-dense"),
        pytest.param({"rope_type": "yarn", "factor": 40.0, "mscale_all_dim": 1.0}, "masked", id="yarn-masked"),
        pytest.param({"rope_type": "yarn", "factor": 40.0, "mscale_all_dim": 1.0}, "varlen", id="yarn-varlen"),
    ],
)
def test_softmax_scale_forwarded(
    monkeypatch: pytest.MonkeyPatch,
    rope_scaling: dict | None,
    mode: str,
):
    torch.manual_seed(42)
    recorded_scales: list[float | None] = []
    layer = _make_cpu_mla(monkeypatch, recorded_scales=recorded_scales, rope_scaling=rope_scaling)

    default_scale = layer.qk_head_dim ** -0.5
    if rope_scaling is not None:
        mscale = mla.yarn_get_mscale(rope_scaling["factor"], rope_scaling["mscale_all_dim"])
        expected_scale = default_scale * mscale * mscale
        assert layer.scaling == pytest.approx(expected_scale)
        assert layer.scaling != pytest.approx(default_scale)
    else:
        assert layer.scaling == pytest.approx(default_scale)

    x = torch.randn(1, 6, 32)
    with torch.no_grad():
        if mode == "dense":
            out, _, _ = layer(hidden_states=x, attention_mask=None)
        elif mode == "masked":
            out, _, _ = layer(hidden_states=x, attention_mask=torch.ones(1, 6, dtype=torch.long))
        else:
            cu_seqlens = torch.tensor([0, 2, 6], dtype=torch.int32)
            out, _, _ = layer(hidden_states=x, attention_mask=None, cu_seqlens=cu_seqlens)

    assert len(recorded_scales) == 1
    assert recorded_scales[0] == pytest.approx(layer.scaling)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()

    if rope_scaling is not None:
        # verify the YaRN softmax_scale actually changes attention outputs relative to unscaled default
        unscaled_layer = _make_cpu_mla(monkeypatch, rope_scaling=None)
        unscaled_layer.load_state_dict(layer.state_dict())
        with torch.no_grad():
            if mode == "dense":
                unscaled_out, _, _ = unscaled_layer(hidden_states=x, attention_mask=None)
            elif mode == "masked":
                unscaled_out, _, _ = unscaled_layer(hidden_states=x, attention_mask=torch.ones(1, 6, dtype=torch.long))
            else:
                cu_seqlens = torch.tensor([0, 2, 6], dtype=torch.int32)
                unscaled_out, _, _ = unscaled_layer(hidden_states=x, attention_mask=None, cu_seqlens=cu_seqlens)
        assert not torch.allclose(out, unscaled_out, atol=1e-4, rtol=1e-4)
