# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
#
# Wall attention, contributed by Tilde Research (Timor Averbuch, Dhruv Pai).

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from einops import rearrange
from transformers.utils import logging

from fla.layers.utils import get_layer_cache, pad_input, unpad_input
from fla.modules import GroupNorm
from fla.ops.utils.constant import RCP_LN2
from fla.ops.utils.cumsum import chunk_global_cumsum
from fla.ops.wall_attn import build_wall_kv_cache, parallel_wall_attn, parallel_wall_attn_decoding

if TYPE_CHECKING:
    from fla.models.cache_utils import Cache

logger = logging.get_logger(__name__)

# Chunk size for the pre-rescaled Wall decode cache (per-chunk log-space anchors).
WALL_DECODE_CHUNK = 64


class WallAttention(nn.Module):
    r"""Wall attention: full attention with a learned per-channel multiplicative decay.

    With ``P = cumsum(g)`` in :math:`\log_2` space, the logit for pair :math:`(i, j)` is
    :math:`\mathrm{scale}\sum_n q_{in} k_{jn}\,\exp_2(P_{in} - P_{jn})`. The per-channel
    log-decay ``g`` is produced by ``g_proj`` followed by ``logsigmoid`` (so ``g <= 0``
    and the prefix is monotone). An optional FoX-style per-head scalar gate can be added.

    Args:
        hidden_size (int, Optional):
            The hidden size of the input. Default: 2048.
        num_heads (int, Optional):
            The number of query heads. Default: 32.
        num_kv_heads (int, Optional):
            The number of key/value heads, equal to `num_heads` if `None`.
            GQA is applied when `num_heads` is a multiple of `num_kv_heads`. Default: `None`.
        qkv_bias (bool, Optional):
            Whether to use bias in the q/k/v projections. Default: `False`.
        qk_norm (bool, Optional):
            Whether to apply RMS GroupNorm to queries and keys. Default: `False`.
        window_size (int, Optional):
            Sliding-window size; `None` for full causal attention. Default: `None`.
        use_output_gate (bool, Optional):
            Whether to apply a sigmoid output gate on the attention output. Default: `False`.
        use_scalar_gate (bool, Optional):
            Whether to add a FoX-style per-head scalar log-decay gate. Default: `False`.
        gate_init_bias (float, Optional):
            Init bias for the decay-gate projections, so `logsigmoid(bias) ~ 0`
            (near-vanilla attention at init). Default: 8.0.
        layer_idx (int, Optional):
            The index of the layer, used for cache keying. Default: `None`.
    """

    def __init__(
        self,
        hidden_size: int = 2048,
        num_heads: int = 32,
        num_kv_heads: int | None = None,
        qkv_bias: bool = False,
        qk_norm: bool = False,
        window_size: int | None = None,
        use_output_gate: bool = False,
        use_scalar_gate: bool = False,
        gate_init_bias: float = 8.0,
        layer_idx: int = None,
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        if num_kv_heads is None:
            self.num_kv_heads = self.num_heads
        else:
            self.num_kv_heads = num_kv_heads
        assert self.num_heads % self.num_kv_heads == 0, "num_heads must be divisible by num_kv_heads"
        self.num_kv_groups = num_heads // self.num_kv_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.qkv_bias = qkv_bias
        self.qk_norm = qk_norm

        self.window_size = window_size
        self.use_output_gate = use_output_gate
        self.use_scalar_gate = use_scalar_gate
        self.gate_init_bias = gate_init_bias
        self.layer_idx = layer_idx

        self.q_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=self.qkv_bias)
        self.k_proj = nn.Linear(self.hidden_size, self.kv_dim, bias=self.qkv_bias)
        self.v_proj = nn.Linear(self.hidden_size, self.kv_dim, bias=self.qkv_bias)
        # Per-channel (per Q-head per key channel) log-decay gate.
        self.g_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=True)
        # Tag so the model's `_init_weights` seeds the bias to `gate_init_bias`
        # (logsigmoid(bias) ~ 0 => near-vanilla attention at init) instead of zero.
        self.g_proj._is_wall_gate_proj = True
        self.g_proj._wall_gate_init_bias = gate_init_bias
        if use_scalar_gate:
            self.gs_proj = nn.Linear(self.hidden_size, self.num_heads, bias=True)
            self.gs_proj._is_wall_gate_proj = True
            self.gs_proj._wall_gate_init_bias = gate_init_bias

        if use_output_gate:
            self.o_gate_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.o_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)

        if qk_norm:
            self.q_norm = GroupNorm(
                num_groups=self.num_heads,
                hidden_size=self.hidden_size,
                is_rms_norm=True,
            )
            self.k_norm = GroupNorm(
                num_groups=self.num_kv_heads,
                hidden_size=self.kv_dim,
                is_rms_norm=True,
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None, tuple[torch.Tensor] | None]:
        if attention_mask is not None:
            assert len(attention_mask.shape) == 2, (
                "Expected attention_mask as a 0-1 matrix with shape [batch_size, seq_len] "
                "for padding purposes (0 indicating padding). "
                "Arbitrary attention masks of shape [batch_size, seq_len, seq_len] are not allowed."
            )

        batch_size, q_len, _ = hidden_states.size()

        q, k, v = self.q_proj(hidden_states), self.k_proj(hidden_states), self.v_proj(hidden_states)
        # Cast to fp32 then logsigmoid for log-domain accumulation precision (g <= 0).
        g = F.logsigmoid(self.g_proj(hidden_states).float())
        gs = F.logsigmoid(self.gs_proj(hidden_states).float()) if self.use_scalar_gate else None
        if self.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)

        q = rearrange(q, '... (h d) -> ... h d', d=self.head_dim)
        k = rearrange(k, '... (h d) -> ... h d', d=self.head_dim)
        v = rearrange(v, '... (h d) -> ... h d', d=self.head_dim)
        g = rearrange(g, '... (h d) -> ... h d', d=self.head_dim)

        cu_seqlens = kwargs.get('cu_seqlens')

        last_state = get_layer_cache(module=self, past_key_values=past_key_values)
        attn_state = last_state.get('attn_state') if last_state is not None else None
        if attn_state is not None and (attn_state[0] is None or attn_state[0].shape[1] == 0):
            attn_state = None
        if past_key_values is not None:
            assert cu_seqlens is None, "cu_seqlens should not be provided when past_key_values is not None"
            assert attention_mask is None or attn_state is None, \
                "attention_mask should not be provided when past_key_values has content"

        current = (k, v, g, gs) if self.use_scalar_gate else (k, v, g)
        valid = None
        if cu_seqlens is None and attention_mask is not None:
            mask = attention_mask if attention_mask.shape[1] == q_len else attention_mask[:, -q_len:]
            q_unpad, packed, indices, (_, cu), _ = unpad_input(q, current, mask, q_len, keepdim=True)
            o = parallel_wall_attn(
                q_unpad, *packed[:3], g_scalar=packed[3] if self.use_scalar_gate else None,
                window_size=self.window_size, cu_seqlens=cu,
            )
            o = pad_input(o.squeeze(0), indices, batch_size, q_len)
            if past_key_values is not None and use_cache and indices.numel() < batch_size * q_len:
                valid = mask.ne(0)
                current = tuple(pad_input(t.squeeze(0), indices, batch_size, q_len) for t in packed)
        elif attn_state is None:
            o = parallel_wall_attn(q, k, v, g, g_scalar=gs, window_size=self.window_size, cu_seqlens=cu_seqlens)

        if past_key_values is not None and (use_cache or attn_state is not None):
            if self.window_size is None:
                current = self._rescale_cache(current, attn_state)
            # Only padded prompts carry a trailing validity mask. All new decode tokens are valid.
            if attn_state is not None and len(attn_state) > len(current):
                valid = attn_state[-1].new_ones((batch_size, q_len))
            if valid is not None:
                current = (*current, valid)
                if self.window_size is not None:
                    # Keep original columns for cache.crop() until the first eviction.
                    seen = past_key_values.get_seq_length(self.layer_idx)
                    if attn_state is None and seen + q_len > self.window_size:
                        current = self._right_align(current)
                    elif attn_state is not None and seen <= self.window_size < seen + q_len:
                        attn_state = self._right_align(attn_state)

            if use_cache:
                # A crop to zero or the first eviction can change the history to append to.
                if last_state is not None and last_state.get('attn_state') is not attn_state:
                    last_state['attn_state'] = attn_state
                state = past_key_values.update(
                    attn_state=current,
                    layer_idx=self.layer_idx,
                    offset=q_len,
                    cache_kwargs=dict(window_size=self.window_size),
                )['attn_state']
            if attn_state is not None:
                if not use_cache or (self.window_size is not None and q_len > 1):
                    # Multi-token queries can still need keys evicted by the last query.
                    state = tuple(torch.cat((x, y), dim=1) for x, y in zip(attn_state, current, strict=True))
                    if self.window_size is not None and q_len == 1:
                        state = tuple(t[:, -self.window_size:] for t in state)
                if valid is not None:
                    state, valid = state[:-1], state[-1]
                o = self._decode(q, state, valid)

        o = rearrange(o, '... h d -> ... (h d)')
        if self.use_output_gate:
            o = self.o_gate_proj(hidden_states).sigmoid() * o
        o = self.o_proj(o)
        return o, None, past_key_values

    @staticmethod
    def _right_align(state):
        """Move padding to the front so window eviction keeps the most recent valid keys."""
        valid = state[-1]
        rows = torch.arange(valid.shape[0], device=valid.device)[:, None]
        order = valid.int().argsort(dim=1, stable=True)
        return tuple(t[rows, order] for t in state)

    def _rescale_cache(self, current, attn_state):
        """Build or extend the non-windowed pre-rescaled KV cache.

        Cache ``(k_tilde, v, P[, gs_cumsum])`` instead of the raw keys and gates.
        Only new columns need rescaling during decode. The open chunk's anchor
        is the cached prefix at its start, so it never needs to be stored separately.
        """
        k, v, g = current[:3]
        C = WALL_DECODE_CHUNK
        G = self.num_kv_groups
        # Running prefix P (base-2) for the new tokens, offset by the cached tail.
        p_offset = attn_state[2][:, -1:].float() if attn_state is not None else 0.0
        p_new = p_offset + torch.cumsum(g.float(), dim=1) * RCP_LN2  # [B, q_len, HQ, K]

        if attn_state is None:
            # Prefill: lean on the tested builder for the full pass.
            k_tilde_new, _ = build_wall_kv_cache(k, p_new, C, out_dtype=torch.bfloat16)
        else:
            prior_len = attn_state[2].shape[1]
            k_tilde_new = self._rescale_new_keys(k, p_new, attn_state[2], prior_len, C, G)

        if self.use_scalar_gate:
            gs_offset = attn_state[3][:, -1:].float() if attn_state is not None else 0.0
            gs_new = gs_offset + torch.cumsum(current[3].float(), dim=1) * RCP_LN2
            return k_tilde_new, v, p_new, gs_new
        return k_tilde_new, v, p_new

    @staticmethod
    def _rescale_new_keys(k, p_new, prior_p, prior_len, C, G):
        """``k_tilde[i] = k[i] * exp2(R_{c(i)} - P[i])`` for the new tokens only."""
        q_len = k.shape[1]
        if q_len == 1 and not torch.is_grad_enabled():
            chunk_start = prior_len - prior_len % C
            r = (p_new if chunk_start == prior_len else prior_p[:, chunk_start:chunk_start + 1]).float()
        else:
            abs_idx = torch.arange(prior_len, prior_len + q_len, device=k.device)
            chunk_start = (abs_idx // C) * C
            # Anchors live in the prior cache (open chunk) or in p_new (a chunk opened this step).
            in_prior = chunk_start < prior_len
            idx_prior = chunk_start.clamp(max=prior_len - 1)
            idx_new = (chunk_start - prior_len).clamp(min=0)
            r_prior = prior_p.index_select(1, idx_prior).float()
            r_new = p_new.index_select(1, idx_new).float()
            r = torch.where(in_prior[None, :, None, None], r_prior, r_new)  # [B, q_len, HQ, K]
        k_q = k.repeat_interleave(G, dim=2).float()
        return (k_q * torch.exp2(r - p_new)).to(torch.bfloat16)

    def _decode(self, q, state, valid):
        """Decode with pre-rescaled keys or rebuild the anchors of a rolling window."""
        k, v, g = state[:3]
        gs = state[3] if self.use_scalar_gate else None
        if self.window_size is None:
            k_tilde, p, gs_cumsum = k, g, gs
            r_cache = p[:, ::WALL_DECODE_CHUNK].contiguous()
        else:
            p = chunk_global_cumsum(g, scale=RCP_LN2)
            k_tilde, r_cache = build_wall_kv_cache(k=k, g_cumsum=p, chunk_size=WALL_DECODE_CHUNK, out_dtype=torch.bfloat16)
            gs_cumsum = chunk_global_cumsum(gs, scale=RCP_LN2) if gs is not None else None
        if valid is not None:
            # Decode adds c_query - c_key. Only past keys can be padding, so +inf
            # excludes them from softmax without changing the running scalar prefix.
            if gs_cumsum is None:
                gs_cumsum = p.new_zeros(self.num_heads)
            gs_cumsum = torch.where(valid.unsqueeze(-1), gs_cumsum, float('inf'))
        p_curr = p[:, -q.shape[1]:].contiguous()
        o, _ = parallel_wall_attn_decoding(
            q=q,
            v=v,
            p_curr=p_curr,
            k_tilde=k_tilde,
            r_cache=r_cache,
            sink_bias=None,
            scale=self.head_dim ** -0.5,
            cache_chunk_size=WALL_DECODE_CHUNK,
            g_scalar_cumsum=gs_cumsum,
            window_size=self.window_size,
        )
        return o
