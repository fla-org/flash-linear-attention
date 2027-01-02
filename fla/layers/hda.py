# Copyright (c) 2023-2027, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
# HDA contributions (c) 2027 Vladislav Balashov (XRedMzK), available under MIT or CC BY 4.0.

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch.nn import functional as F

from fla.layers.kda import KimiDeltaAttention
from fla.layers.utils import get_layer_cache, repad_hidden_states, unpad_hidden_states, update_layer_cache
from fla.ops.hda import HDAState, chunk_hda, fused_recurrent_hda
from fla.ops.hda.state import validate, validate_offsets
from fla.ops.kda import fused_kda_gate, naive_kda_gate
from fla.utils import IS_NVIDIA

if TYPE_CHECKING:
    from fla.models.cache_utils import Cache


class HydrogeniumDeltaAttention(KimiDeltaAttention):
    """HDA 2.0 with the projections and output gate of FLA's KimiDeltaAttention.

    Keys and values use the same head dimension (64 or 128). Each query/key head
    serves a whole number of value heads. Use a distinct layer_idx for each
    cached layer. The optional short convolution needs a supported accelerator.
    """

    def __init__(
        self,
        hidden_size: int = 2048,
        head_dim: int = 128,
        num_heads: int = 16,
        num_v_heads: int | None = None,
        mode: str = "chunk",
        use_short_conv: bool = False,
        conv_size: int = 4,
        conv_bias: bool = False,
        layer_idx: int | None = None,
        norm_eps: float = 1e-5,
    ):
        hv = num_heads if num_v_heads is None else num_v_heads
        if head_dim not in (64, 128) or num_heads < 1 or hv < 1 or hv % num_heads:
            raise ValueError("HDA requires head_dim 64 or 128 and a positive multiple of num_heads for num_v_heads")
        if mode not in ("chunk", "fused_recurrent"):
            raise ValueError("HDA mode must be 'chunk' or 'fused_recurrent'")
        super().__init__(
            hidden_size=hidden_size,
            head_dim=head_dim,
            num_heads=num_heads,
            num_v_heads=hv,
            mode=mode,
            use_short_conv=use_short_conv,
            conv_size=conv_size,
            conv_bias=conv_bias,
            layer_idx=layer_idx,
            norm_eps=norm_eps,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool | None = False,
        output_attentions: bool | None = False,
        **kwargs,
    ) -> tuple[torch.Tensor, None, Cache | None]:
        batch, length, _ = hidden_states.shape
        cu = kwargs.get("cu_seqlens")
        if attention_mask is not None:
            if cu is not None:
                raise ValueError("Pass only one of attention_mask and cu_seqlens")
            if attention_mask.ndim != 2 or attention_mask.shape[0] != batch or attention_mask.shape[1] < length:
                raise ValueError("HDA expects a 2D padding mask covering the current tokens")
        prev = get_layer_cache(self, past_key_values)
        save = bool(use_cache and past_key_values is not None)
        state = prev["recurrent_state"] if prev is not None else None
        # FLA cache transformations (e.g. beam reordering) rebuild plain tuples.
        if isinstance(state, tuple):
            state = HDAState(*state)
        elif state is not None:
            raise TypeError("HDA needs its own matrix, tags and metadata in the cache")

        x, indices, cu = unpad_hidden_states(hidden_states, cu, attention_mask, length)
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        conv_state = None
        if self.use_short_conv:
            validate_offsets(x.size(0), x.size(1), x.device, cu)
            old = prev["conv_state"] if prev is not None else None
            if old is not None and old[0].size(0) != (cu.numel() - 1 if cu is not None else batch):
                raise ValueError("Convolution cache and input sequence count must match")

            def convolve(layer, tensor, i):
                # Single-token convolution may update its input cache in place.
                cache = old[i].clone() if old is not None else None
                return layer(x=tensor, cache=cache, output_final_state=save, cu_seqlens=cu)

            q, sq = convolve(self.q_conv1d, q, 0)
            k, sk = convolve(self.k_conv1d, k, 1)
            v, sv = convolve(self.v_conv1d, v, 2)
            conv_state = sq, sk, sv
        else:
            q, k, v = map(F.silu, (q, k, v))

        def heads(tensor):
            return tensor.unflatten(-1, (-1, self.head_dim))

        raw_gate = heads(self.f_proj(x))
        beta = self.b_proj(x).float().sigmoid()
        q, k, v = heads(q), heads(k), heads(v)
        fast_gate = IS_NVIDIA and raw_gate.is_cuda and raw_gate.dtype == torch.bfloat16
        if fast_gate and torch.is_grad_enabled():
            from fla.ops.hda.backward import differentiable_hda
            scale, _ = validate(q, k, v, raw_gate, beta, None, state, cu)
            with torch.cuda.device(x.device), torch.autocast(device_type='cuda', enabled=False):
                o, state = differentiable_hda(
                    q, k, v, raw_gate, beta, state, scale, save, None if cu is None else cu.contiguous(),
                    self.A_log.contiguous(), self.dt_bias.contiguous(),
                )
        else:
            gate_fn = fused_kda_gate if fast_gate else naive_kda_gate
            g = gate_fn(raw_gate, self.A_log, self.dt_bias)
            recurrent = not self.training and not torch.is_grad_enabled() and (length <= 64 or self.mode == "fused_recurrent")
            op = fused_recurrent_hda if recurrent else chunk_hda
            o, state = op(q, k, v, g, beta, initial_state=state, output_final_state=save, cu_seqlens=cu)
        gate = heads(self.g_proj(x))
        if o.device.type == "cpu":
            norm = F.rms_norm(o.float(), (self.head_dim,), self.o_norm.weight.float(), self.o_norm.eps)
            o = (norm * gate.float().sigmoid()).to(o.dtype)
        else:
            o = self.o_norm(o, gate)
        o = repad_hidden_states(self.o_proj(o.flatten(-2)), indices, batch, length)
        if save:
            update_layer_cache(self, past_key_values, recurrent_state=state, conv_state=conv_state, offset=length)
        return o, None, past_key_values
