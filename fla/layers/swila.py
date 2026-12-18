# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
#
# Portions of this file are adapted from SwiLA:
#   Copyright (c) 2026 Hyun Dong Lee

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from einops import rearrange
from torch.nn import functional as F

from fla.layers.utils import get_layer_cache, repad_hidden_states, unpad_hidden_states, update_layer_cache
from fla.modules import FusedRMSNormGated, RMSNorm, ShortConvolution
from fla.modules.activations import swiglu_linear
from fla.ops.swila import fused_recurrent_swila

if TYPE_CHECKING:
    from transformers.processing_utils import Unpack

    from fla.models.cache_utils import Cache


class LowRankProjection(nn.Module):
    def __init__(self, in_features: int, out_features: int, rank: int):
        super().__init__()
        self.down = nn.Linear(in_features, rank, bias=False)
        self.up = nn.Linear(rank, out_features, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(x))


class SwiGLUProjection(nn.Module):
    def __init__(self, rank: int, out_features: int):
        super().__init__()
        self.gate = nn.Linear(rank, rank, bias=False)
        self.feat = nn.Linear(rank, rank, bias=False)
        self.out = nn.Linear(rank, out_features, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return swiglu_linear(self.gate(x), self.feat(x), self.out.weight, self.out.bias)


class SwitchingLinearAttention(nn.Module):
    """
    Switching Linear Attention (SwiLA) layer implementation.

    Reference: `Switching Linear Attention <https://arxiv.org/abs/2609.39034>`_

    Each head L2-normalizes queries and keys and maintains one linear memory per expert.
    Sequences start from the same learnable, zero-initialized state.
    For each value channel, key routing logits and expert prediction errors weight the memory updates.
    The query router mixes reads from the updated memories.

    Args:
        hidden_size (int, Optional):
            The hidden size of the input. Default: 1024.
        expand_k (float, Optional):
            The expansion ratio for the query and key dimensions. Default: 0.5.
        expand_v (float, Optional):
            The expansion ratio for the value dimension. Default: 0.5.
        num_heads (int, Optional):
            The number of heads. Fractional per-head dimensions are truncated. Default: 4.
        num_experts (int, Optional):
            The number of experts per head (1, 2, 4 or 8). Default: 4.
        scale (float, Optional):
            The query scale factor. Default: `None` (`1 / sqrt(head_k_dim)`).
        use_short_conv (bool, Optional):
            Whether to apply short convolutions to queries, keys, values and router inputs. Default: `False`.
        conv_size (int, Optional):
            The kernel size of the short convolutions. Default: 4.
        conv_bias (bool, Optional):
            Whether to use bias in the short convolutions. Default: `False`.
        pi_proj_rank (int, Optional):
            The hidden dimension of the query and key routers. Default: `None` (`value_dim // 2`).
        b_proj_rank (int, Optional):
            The rank of the update rate projection. Default: `None` (`head_v_dim // 2`).
        norm_eps (float, Optional):
            The epsilon for output RMSNorm and, with short convolutions, router RMSNorm. Default: 1e-5.
        mi_loss_weight (float, Optional):
            Training weight for the negative normalized mutual information of the two routers. Default: 0.0 (disabled).
        layer_idx (int, Optional):
            The layer index in the cache. Default: `None`.
        use_gate (bool, Optional):
            Whether to apply a sigmoid output gate of rank `hidden_size // num_heads`. Default: `True`.
    """

    def __init__(
        self,
        hidden_size: int = 1024,
        expand_k: float = 0.5,
        expand_v: float = 0.5,
        num_heads: int = 4,
        num_experts: int = 4,
        scale: float | None = None,
        use_short_conv: bool = False,
        conv_size: int = 4,
        conv_bias: bool = False,
        pi_proj_rank: int | None = None,
        b_proj_rank: int | None = None,
        norm_eps: float = 1e-5,
        mi_loss_weight: float = 0.0,
        layer_idx: int | None = None,
        use_gate: bool = True,
        **kwargs,
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.expand_k = expand_k
        self.expand_v = expand_v
        self.num_heads = num_heads
        self.num_experts = num_experts
        self.scale = scale
        self.use_short_conv = use_short_conv
        self.conv_size = conv_size
        self.conv_bias = conv_bias
        self.mi_loss_weight = mi_loss_weight
        self.layer_idx = layer_idx
        self.use_gate = use_gate

        if num_experts not in [1, 2, 4, 8]:
            raise ValueError(f"num_experts must be 1, 2, 4 or 8, got {num_experts!r}.")

        self.head_k_dim = int(self.hidden_size * self.expand_k / self.num_heads)
        self.head_v_dim = int(self.hidden_size * self.expand_v / self.num_heads)
        self.key_dim = self.num_heads * self.head_k_dim
        self.value_dim = self.num_heads * self.head_v_dim
        pi_proj_rank = self.value_dim // 2 if pi_proj_rank is None else pi_proj_rank
        b_proj_rank = self.head_v_dim // 2 if b_proj_rank is None else b_proj_rank

        self.init_state = nn.Parameter(torch.zeros(1, num_heads, self.head_v_dim, num_experts, self.head_k_dim))

        self.q_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.value_dim, bias=False)
        self.b_proj = LowRankProjection(hidden_size, self.value_dim, b_proj_rank)

        self.pi_q_input_proj = nn.Linear(hidden_size, pi_proj_rank, bias=False)
        self.pi_k_input_proj = nn.Linear(hidden_size, pi_proj_rank, bias=False)
        self.pi_q_proj = SwiGLUProjection(pi_proj_rank, self.value_dim * num_experts)
        self.pi_k_proj = SwiGLUProjection(pi_proj_rank, self.value_dim * num_experts)

        if use_short_conv:
            self.q_conv1d = ShortConvolution(
                hidden_size=self.key_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation='silu',
            )
            self.k_conv1d = ShortConvolution(
                hidden_size=self.key_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation='silu',
            )
            self.v_conv1d = ShortConvolution(
                hidden_size=self.value_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation='silu',
            )
            self.pi_q_conv1d = ShortConvolution(
                hidden_size=pi_proj_rank,
                kernel_size=conv_size,
                bias=conv_bias,
                activation='silu',
            )
            self.pi_k_conv1d = ShortConvolution(
                hidden_size=pi_proj_rank,
                kernel_size=conv_size,
                bias=conv_bias,
                activation='silu',
            )
            self.pi_q_norm = RMSNorm(pi_proj_rank, eps=norm_eps)
            self.pi_k_norm = RMSNorm(pi_proj_rank, eps=norm_eps)

        if use_gate:
            gate_rank = hidden_size // num_heads
            self.g_proj = nn.Sequential(
                nn.Linear(hidden_size, gate_rank, bias=False),
                nn.Linear(gate_rank, self.value_dim, bias=True),
            )
            self.o_norm = FusedRMSNormGated(self.head_v_dim, activation='sigmoid', eps=norm_eps)
        else:
            self.o_norm = RMSNorm(self.head_v_dim, eps=norm_eps)
        self.o_proj = nn.Linear(self.value_dim, hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool | None = False,
        output_attentions: bool | None = False,
        **kwargs: Unpack[dict],
    ) -> tuple[torch.Tensor, torch.Tensor | None, Cache | None, torch.Tensor | None]:
        if attention_mask is not None:
            assert len(attention_mask.shape) == 2, (
                "Expected attention_mask as a 0-1 matrix with shape [batch_size, seq_len] "
                "for padding purposes (0 indicating padding). "
                "Arbitrary attention masks of shape [batch_size, seq_len, seq_len] are not allowed."
            )

        batch_size, q_len, _ = hidden_states.shape
        last_state = get_layer_cache(self, past_key_values)

        cu_seqlens = kwargs.get('cu_seqlens')
        hidden_states, indices, cu_seqlens = unpad_hidden_states(hidden_states, cu_seqlens, attention_mask, q_len)
        num_sequences = batch_size if cu_seqlens is None else cu_seqlens.numel() - 1
        recurrent_state = last_state['recurrent_state'] if last_state is not None else None
        if recurrent_state is None:
            recurrent_state = self.init_state.expand(num_sequences, -1, -1, -1, -1)

        if self.use_short_conv:
            conv_state_q, conv_state_k, conv_state_v, conv_state_pi_q, conv_state_pi_k = None, None, None, None, None
            if last_state is not None:
                conv_state = last_state['conv_state']
                # single-token decoding updates the convolution cache in place even with use_cache=False
                if not use_cache:
                    conv_state = tuple(state.clone() for state in conv_state)
                conv_state_q, conv_state_k, conv_state_v, conv_state_pi_q, conv_state_pi_k = conv_state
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
            pi_q, conv_state_pi_q = self.pi_q_conv1d(
                x=self.pi_q_input_proj(hidden_states),
                cache=conv_state_pi_q,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens,
            )
            pi_k, conv_state_pi_k = self.pi_k_conv1d(
                x=self.pi_k_input_proj(hidden_states),
                cache=conv_state_pi_k,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens,
            )
            pi_q = self.pi_q_norm(pi_q)
            pi_k = self.pi_k_norm(pi_k)
        else:
            q = F.silu(self.q_proj(hidden_states))
            k = F.silu(self.k_proj(hidden_states))
            v = F.silu(self.v_proj(hidden_states))
            pi_q = self.pi_q_input_proj(hidden_states)
            pi_k = self.pi_k_input_proj(hidden_states)

        pi_q = self.pi_q_proj(pi_q)
        pi_k = self.pi_k_proj(pi_k)
        beta = self.b_proj(hidden_states)

        q, k = (rearrange(x, '... (h d) -> ... h d', d=self.head_k_dim) for x in (q, k))
        v, beta = (rearrange(x, '... (h d) -> ... h d', d=self.head_v_dim) for x in (v, beta))
        pi_q, pi_k = (
            rearrange(x, '... (h d e) -> ... h d e', d=self.head_v_dim, e=self.num_experts) for x in (pi_q, pi_k)
        )

        output_mi_loss = self.training and kwargs.get('output_aux_loss', True) and self.mi_loss_weight > 0
        o, recurrent_state, mi_loss = fused_recurrent_swila(
            q=q,
            k=k,
            v=v,
            beta=beta,
            pi_q=pi_q,
            pi_k=pi_k,
            scale=self.scale,
            initial_state=recurrent_state,
            output_final_state=use_cache,
            use_qk_l2norm_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            cu_seqlens=cu_seqlens,
            output_mi_loss=output_mi_loss,
        )
        aux_loss = self.mi_loss_weight * mi_loss if mi_loss is not None else None

        if use_cache:
            update_layer_cache(
                self,
                past_key_values,
                recurrent_state=recurrent_state,
                conv_state=(
                    conv_state_q, conv_state_k, conv_state_v, conv_state_pi_q, conv_state_pi_k,
                ) if self.use_short_conv else None,
                offset=q_len,
            )

        if self.use_gate:
            g = rearrange(self.g_proj(hidden_states), '... (h d) -> ... h d', d=self.head_v_dim)
            o = self.o_norm(o, g)
        else:
            o = self.o_norm(o)
        o = rearrange(o, 'b t h d -> b t (h d)')
        o = self.o_proj(o)
        o = repad_hidden_states(o, indices, batch_size, q_len)

        return o, None, past_key_values, aux_loss
