# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

# Portions adapted from CyclicFlowAttention, Copyright (c) 2026 Yixiao Chen.
# https://github.com/Chyxx/CyclicFlowAttention

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from fla.layers.utils import get_layer_cache, repad_hidden_states, unpad_hidden_states, update_layer_cache
from fla.modules import FusedRMSNormGated, RMSNorm, ShortConvolution
from fla.ops.cyfa import chunk_cyfa, fused_recurrent_cyfa
from fla.ops.cyfa.utils import validate_num_slots

if TYPE_CHECKING:
    from transformers.processing_utils import Unpack

    from fla.models.cache_utils import Cache


class CyclicFlowAttention(nn.Module):
    """
    Cyclic Flow Attention (CyFA) layer implementation.

    Reference: [CyFA: Linear Sequence Modeling with Relative-Time-Partitioned Memory](https://arxiv.org/abs/2609.36259)

    CyFA maintains aligned key and value memories over relative-time slots. A learned clock transports stored
    associations through the slots, while content-based readout retrieves from the resulting memory.

    Args:
        hidden_size (int, Optional):
            The hidden size of the input. Default: 1024.
        expand_k (float, Optional):
            The expansion ratio for the key dimension. Default: 1.0.
        expand_v (float, Optional):
            The expansion ratio for the value dimension. Default: 1.0.
        head_dim (int, Optional):
            The dimension of each head. Default: 256.
        num_heads (int, Optional):
            The number of heads. Default: 4.
        mode (str, Optional):
            Which CyFA kernel to use without autograd (`chunk` or `fused_recurrent`). With autograd, `chunk` is always
            used; in eval mode without autograd, inputs of at most 64 tokens use `fused_recurrent`. Default: `chunk`.
        use_short_conv (bool, Optional):
            Whether to use short convolutions. Default: `True`.
        conv_size (int, Optional):
            The kernel size of the short convolution, only used when `use_short_conv` is `True`. Default: 4.
        conv_bias (bool, Optional):
            Whether to use bias in the short convolution, only used when `use_short_conv` is `True`. Default: `False`.
        num_slots (int, Optional):
            The number of rows used to store the relative-time memory. Default: 128.
        checkpoint_level (int, Optional):
            The activation checkpointing level used by the chunk kernel (`0` or `1`). Default: 0.
        layer_idx (int, Optional):
            The index of the layer. Default: `None`.
        norm_eps (float, Optional):
            The epsilon value for the normalization layers. Default: 1e-5.
    """

    def __init__(
        self,
        hidden_size: int = 1024,
        expand_k: float = 1.0,
        expand_v: float = 1.0,
        head_dim: int = 256,
        num_heads: int = 4,
        mode: str = 'chunk',
        use_short_conv: bool = True,
        conv_size: int = 4,
        conv_bias: bool = False,
        num_slots: int = 128,
        checkpoint_level: int = 0,
        layer_idx: int | None = None,
        norm_eps: float = 1e-5,
        **kwargs,
    ) -> CyclicFlowAttention:
        super().__init__()

        self.mode = mode
        self.hidden_size = hidden_size
        self.expand_k = expand_k
        self.expand_v = expand_v

        self.use_short_conv = use_short_conv
        self.conv_size = conv_size
        self.conv_bias = conv_bias

        self.head_dim = head_dim
        self.num_heads = num_heads

        self.head_k_dim = round(head_dim * expand_k)
        self.head_v_dim = round(head_dim * expand_v)
        self.key_dim = num_heads * self.head_k_dim
        self.value_dim = num_heads * self.head_v_dim
        self.layer_idx = layer_idx

        if not math.isclose(head_dim * expand_k, self.head_k_dim, rel_tol=1e-5):
            raise ValueError(f"expand_k={expand_k} does not produce an integer head dimension for head_dim={head_dim}.")
        if not math.isclose(head_dim * expand_v, self.head_v_dim, rel_tol=1e-5):
            raise ValueError(f"expand_v={expand_v} does not produce an integer head dimension for head_dim={head_dim}.")
        self.num_slots = validate_num_slots(num_slots)
        if checkpoint_level not in (0, 1):
            raise ValueError("`checkpoint_level` must be either 0 or 1.")
        assert mode in ('chunk', 'fused_recurrent'), f"Not supported mode `{mode}`."
        self.num_readout_slots = self.num_slots - 1
        self.checkpoint_level = checkpoint_level
        self.scale = self.head_k_dim ** -0.5

        self.q_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.value_dim, bias=False)
        self.a_proj = nn.Linear(hidden_size, num_heads, bias=False)
        dt = torch.exp(
            torch.rand(num_heads, dtype=torch.float32) * (math.log(0.1) - math.log(0.001)) + math.log(0.001),
        ).clamp(min=1e-4)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.dt_bias._no_weight_decay = True
        self.d_proj = nn.Linear(hidden_size, num_heads, bias=True)
        self.b_proj = nn.Linear(hidden_size, num_heads, bias=True)
        self.A_log = nn.Parameter(torch.log(torch.empty(num_heads, dtype=torch.float32).uniform_(0.0, 16.0)))
        self.A_log._no_weight_decay = True
        self.readout = nn.Parameter(
            torch.eye(self.num_readout_slots, dtype=torch.float32).expand(num_heads, -1, -1).clone(),
        )
        self.q_norm = RMSNorm(self.head_k_dim, eps=norm_eps, dtype=torch.float32)
        self.k_norm = RMSNorm(self.head_k_dim, eps=norm_eps, dtype=torch.float32)

        if use_short_conv:
            self.q_conv1d = ShortConvolution(
                hidden_size=self.key_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation=None,
            )
            self.k_conv1d = ShortConvolution(
                hidden_size=self.key_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation=None,
            )
            self.v_conv1d = ShortConvolution(
                hidden_size=self.value_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation=None,
            )

        self.g_proj = nn.Sequential(
            nn.Linear(hidden_size, self.head_v_dim, bias=False),
            nn.Linear(self.head_v_dim, self.value_dim, bias=True),
        )
        self.o_norm = FusedRMSNormGated(self.head_v_dim, eps=norm_eps, activation='sigmoid')
        self.o_proj = nn.Linear(self.value_dim, hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool | None = False,
        output_attentions: bool | None = False,
        **kwargs: Unpack[dict],
    ) -> tuple[torch.Tensor, torch.Tensor | None, Cache | None]:
        if attention_mask is not None:
            assert len(attention_mask.shape) == 2, (
                "Expected attention_mask as a 0-1 matrix with shape [batch_size, seq_len] "
                "for padding purposes (0 indicating padding). "
                "Arbitrary attention masks of shape [batch_size, seq_len, seq_len] are not allowed."
            )

        batch_size, q_len, _ = hidden_states.shape
        if torch.is_grad_enabled():
            mode = 'chunk'
        elif q_len <= 64 and not self.training:
            mode = 'fused_recurrent'
        else:
            mode = self.mode
        if self.training:
            assert mode == 'chunk', "Only chunk mode is supported in training."

        last_state = get_layer_cache(self, past_key_values)

        cu_seqlens = kwargs.get('cu_seqlens')
        hidden_states, indices, cu_seqlens = unpad_hidden_states(hidden_states, cu_seqlens, attention_mask, q_len)

        conv_state_q, conv_state_k, conv_state_v = None, None, None
        if self.use_short_conv:
            if last_state is not None:
                conv_state_q, conv_state_k, conv_state_v = last_state['conv_state']
            q, conv_state_q = self.q_conv1d(
                x=self.q_proj(hidden_states),
                cache=conv_state_q,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens,
            )
            k, conv_state_k = self.k_conv1d(
                x=self.k_proj(hidden_states),
                cache=conv_state_k,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens,
            )
            v, conv_state_v = self.v_conv1d(
                x=self.v_proj(hidden_states),
                cache=conv_state_v,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens,
            )
        else:
            q = self.q_proj(hidden_states)
            k = self.k_proj(hidden_states)
            v = self.v_proj(hidden_states)

        g = -self.A_log.float().exp() * F.softplus(self.a_proj(hidden_states).float() + self.dt_bias.float())
        beta = self.b_proj(hidden_states).float().sigmoid()
        # detach hidden_states so clock-phase gradients update d_proj without flowing into the residual stream
        delta = self.d_proj(hidden_states.detach()).float().sigmoid()

        q, k = (rearrange(x, '... (h d) -> ... h d', d=self.head_k_dim) for x in (q, k))
        v = rearrange(v, '... (h d) -> ... h d', d=self.head_v_dim)

        recurrent_state = last_state['recurrent_state'] if last_state is not None else None
        if mode == 'chunk':
            o, recurrent_state = chunk_cyfa(
                q=q,
                k=k,
                v=v,
                g=g,
                delta=delta,
                beta=beta,
                readout=self.readout,
                q_norm_weight=self.q_norm.weight,
                k_norm_weight=self.k_norm.weight,
                q_norm_eps=self.q_norm.eps,
                k_norm_eps=self.k_norm.eps,
                scale=self.scale,
                initial_state=recurrent_state,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens,
                checkpoint_level=self.checkpoint_level,
            )
        elif mode == 'fused_recurrent':
            o, recurrent_state = fused_recurrent_cyfa(
                q=q,
                k=k,
                v=v,
                g=g,
                delta=delta,
                beta=beta,
                readout=self.readout,
                q_norm_weight=self.q_norm.weight,
                k_norm_weight=self.k_norm.weight,
                q_norm_eps=self.q_norm.eps,
                k_norm_eps=self.k_norm.eps,
                scale=self.scale,
                initial_state=recurrent_state,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens,
            )
        else:
            raise NotImplementedError(f"Not supported mode `{mode}`.")

        update_layer_cache(
            self,
            past_key_values,
            recurrent_state=recurrent_state,
            conv_state=(conv_state_q, conv_state_k, conv_state_v) if self.use_short_conv else None,
            offset=q_len,
        )

        # keep small readout activations above the RMSNorm epsilon floor
        o = self.o_norm(
            o * self.num_readout_slots,
            rearrange(self.g_proj(hidden_states), '... (h d) -> ... h d', d=self.head_v_dim),
        )
        o = rearrange(o, '... h d -> ... (h d)')
        o = self.o_proj(o)
        o = repad_hidden_states(o, indices, batch_size, q_len)

        return o, None, past_key_values
