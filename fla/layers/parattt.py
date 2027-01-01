# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from __future__ import annotations

import math
import warnings
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from einops import rearrange
from torch.nn import functional as F

from fla.layers.utils import get_layer_cache, repad_hidden_states, unpad_hidden_states, update_layer_cache
from fla.modules import RMSNorm, RotaryEmbedding, ShortConvolution
from fla.ops.attn import parallel_attn
from fla.ops.attn.decoding import attn_decoding_one_step
from fla.ops.parattt import chunk_parattt, fused_recurrent_step_parattt
from fla.ops.parattt.naive import READOUT_MODES, init_state_parattt

if TYPE_CHECKING:
    from transformers.processing_utils import Unpack

    from fla.models.cache_utils import Cache


class ParaTTT(nn.Module):
    r"""
    ParaTTT layer: test-time training of a two-layer MLP memory, evaluated in parallel over the sequence.

    Reference: `ParaTTT: Parallelizing Test-Time Training Layers with Deep Memories <https://arxiv.org/abs/2610.38255>`_

    The recurrent state of each head is the weights of an MLP,
    :math:`f_W(k) = W_2\,\mathrm{proj}(\mathrm{silu}(W_1 k + b_1))`.
    Every token decays the fast weights and takes one gradient step on :math:`\frac12\|f_W(k_t) - v_t\|^2` in both layers;
    the output is :math:`f_{W_t}(q_t)`.
    The layer is a Gated DeltaNet whose memory is this MLP:
    queries, keys, values, the decay gate and the short convolutions are those of `fla.layers.GatedDeltaNet`,
    and two per-token learning rates replace its `beta`.

    Optionally, the output of a sliding-window attention branch is added to the output of the memory (`swa_window_size`);
    the branch attends over the same queries, keys and values.

    A sequence is processed by `num_iters` refinement iterations (`fla.ops.parattt.chunk_parattt`),
    each parallel over all tokens; the exact token-by-token recurrence is their fixed point.
    With a cache, new tokens are processed by the exact recurrence (`fla.ops.parattt.fused_recurrent_step_parattt`),
    one kernel launch per token and layer, which does not support backward.
    With `use_cache=False` the cache is read but not updated.

    Args:
        hidden_size (int, Optional):
            The hidden size of the input. Default: 2048.
        expand_v (float, Optional):
            The expansion ratio for the value dimension. Default: 1.0.
        head_dim (int, Optional):
            The dimension of each head, at most 256. Default: 128.
        num_heads (int, Optional):
            The number of heads. Default: 16.
        memory_dim (int, Optional):
            The hidden width of the memory MLP, at most 256, equal to `head_dim` if `None`. Default: `None`.
        num_iters (int, Optional):
            The number of refinement iterations.
            `0` freezes the hidden layer of the memory, which leaves a gated delta rule on the features of the slow MLP.
            Default: 2.
        damping (float, Optional):
            The mixing factor of the damped update of the iteration. Default: 0.8.
        readout (str, Optional):
            The parameterization of the readout layer:
            `centered` (a learned initial readout whose output on the features of the slow MLP is subtracted,
            so that the memory outputs zero at the start of a sequence),
            `uncentered` (a learned initial readout) or `zero` (the readout starts at zero). Default: `centered`.
        poisson_iters (bool, Optional):
            Whether to sample the number of iterations of each forward pass in training from a Poisson distribution,
            redrawn while zero and capped at `poisson_iters_max`. Evaluation always uses `num_iters`.
            Default: `False`.
        poisson_iters_mean (float, Optional):
            The mean of the Poisson distribution. Default: 2.0.
        poisson_iters_max (int, Optional):
            The largest number of iterations sampled. Default: 5.
        hidden_grad_damping (float, Optional):
            Coefficient of the gradient rescaling of the key-side hidden scans, see `chunk_parattt`.
            Affects the backward pass only. Default: 2e-4.
        swa_window_size (int, Optional):
            The window of a causal sliding-window attention branch with rotary position embeddings.
            The branch attends over the queries, keys and values of the memory,
            and its output is added to the normalized output of the memory.
            `None` disables the branch. Default: `None`.
        swa_norm (bool, Optional):
            Whether to apply RMS normalization with a learned gain to the queries, keys and values of the attention branch.
            The memory is not affected. Default: `False`.
        swa_rope_theta (float, Optional):
            The base of the rotary position embeddings of the attention branch. Default: 10000.
        mode (str, Optional):
            Which kernel to use. Currently available: `chunk`. Default: `chunk`.
        use_short_conv (bool, Optional):
            Whether to use short convolutions. Default: `True`.
        conv_size (int, Optional):
            The kernel size of the short convolution, only used when `use_short_conv` is `True`. Default: 4.
        conv_bias (bool, Optional):
            Whether to use bias in the short convolution, only used when `use_short_conv` is `True`. Default: `False`.
        layer_idx (int, Optional):
            The index of the layer. Default: `None`.
        norm_eps (float, Optional):
            The epsilon value for the normalization layer. Default: 1e-5.
    """

    def __init__(
        self,
        hidden_size: int = 2048,
        expand_v: float = 1,
        head_dim: int = 128,
        num_heads: int = 16,
        memory_dim: int | None = None,
        num_iters: int = 2,
        damping: float = 0.8,
        readout: str = 'centered',
        poisson_iters: bool = False,
        poisson_iters_mean: float = 2.0,
        poisson_iters_max: int = 5,
        hidden_grad_damping: float | None = 2e-4,
        swa_window_size: int | None = None,
        swa_norm: bool = False,
        swa_rope_theta: float = 10000.,
        mode: str = 'chunk',
        use_short_conv: bool = True,
        conv_size: int = 4,
        conv_bias: bool = False,
        layer_idx: int = None,
        norm_eps: float = 1e-5,
        **kwargs,
    ) -> ParaTTT:
        super().__init__()

        self.mode = mode
        self.hidden_size = hidden_size
        self.expand_v = expand_v

        self.use_short_conv = use_short_conv
        self.conv_size = conv_size
        self.conv_bias = conv_bias

        self.head_dim = head_dim
        self.num_heads = num_heads
        self.memory_dim = memory_dim if memory_dim is not None else head_dim

        self.head_k_dim = head_dim
        self.head_v_dim = int(self.head_dim * self.expand_v)
        self.key_dim = int(self.num_heads * self.head_k_dim)
        self.value_dim = int(self.num_heads * self.head_v_dim)
        self.layer_idx = layer_idx

        self.num_iters = num_iters
        self.damping = damping
        self.readout = readout
        self.poisson_iters = poisson_iters
        self.poisson_iters_mean = poisson_iters_mean
        self.poisson_iters_max = poisson_iters_max
        self.hidden_grad_damping = hidden_grad_damping
        self.swa_window_size = swa_window_size
        self.swa_norm = swa_norm
        self.swa_rope_theta = swa_rope_theta

        if not math.isclose(head_dim * expand_v, self.head_v_dim, rel_tol=1e-5):
            raise ValueError(
                f"expand_v={expand_v} does not produce an integer value when multiplied by head_dim={head_dim}. "
                f"Resulting head_v_dim would be {head_dim * expand_v}, which is invalid for nn.Linear.",
            )
        assert mode in ['chunk'], f"Not supported mode `{mode}`."
        if readout not in READOUT_MODES:
            raise ValueError(f"readout must be one of {READOUT_MODES}, got {readout!r}.")
        if num_iters < 0:
            raise ValueError(f"num_iters must be non-negative, got {num_iters}.")
        if poisson_iters and poisson_iters_max < 1:
            raise ValueError(f"poisson_iters_max must be at least 1, got {poisson_iters_max}.")
        if poisson_iters and poisson_iters_mean <= 0:
            raise ValueError(f"poisson_iters_mean must be positive, got {poisson_iters_mean}.")
        if head_dim > 256:
            raise ValueError(f"head_dim must be at most 256, got {head_dim}.")
        if not 1 <= self.memory_dim <= 256:
            raise ValueError(f"memory_dim must be in [1, 256], got {self.memory_dim}.")
        if swa_window_size is not None and swa_window_size < 1:
            raise ValueError(f"swa_window_size must be positive, got {swa_window_size}.")

        self.q_proj = nn.Linear(in_features=hidden_size, out_features=self.key_dim, bias=False)
        self.k_proj = nn.Linear(in_features=hidden_size, out_features=self.key_dim, bias=False)
        self.v_proj = nn.Linear(in_features=hidden_size, out_features=self.value_dim, bias=False)
        self.a_proj = nn.Linear(in_features=hidden_size, out_features=self.num_heads, bias=False)
        # per-token learning rates of the two layers of the memory: [hidden | readout]
        self.lr_proj = nn.Linear(in_features=hidden_size, out_features=2 * self.num_heads, bias=False)

        self.A_log = nn.Parameter(torch.empty(self.num_heads, dtype=torch.float32))
        self.A_log._no_weight_decay = True
        self.dt_bias = nn.Parameter(torch.empty(self.num_heads))
        self.dt_bias._no_weight_decay = True

        # slow weights of the memory: hidden weight, hidden bias, gain on the fast hidden pre-activation, readout
        self.W1 = nn.Parameter(torch.empty(self.num_heads, self.memory_dim, self.head_k_dim))
        self.b1 = nn.Parameter(torch.empty(self.num_heads, self.memory_dim))
        self.log_gain = nn.Parameter(torch.empty(self.num_heads))
        self.log_gain._no_weight_decay = True
        if readout == 'zero':
            self.register_parameter('W2', None)
        else:
            self.W2 = nn.Parameter(torch.empty(self.num_heads, self.memory_dim, self.head_v_dim))
            self.W2._no_weight_decay = True
        self.reset_parameters()

        if use_short_conv:
            self.conv_size = conv_size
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
        else:
            warnings.warn(
                "ShortConvolution is crucial to the performance. "
                "Do not turn it off, i.e., setting `use_short_conv=False` unless you know what you are doing.",
            )
        # the memory reads and writes with RMS-normalized queries and keys
        self.q_norm = RMSNorm(hidden_size=self.head_k_dim, elementwise_affine=False, eps=1e-8)
        self.k_norm = RMSNorm(hidden_size=self.head_k_dim, elementwise_affine=False, eps=1e-8)
        if swa_window_size is not None:
            self.rotary = RotaryEmbedding(dim=self.head_k_dim, base=swa_rope_theta)
            if swa_norm:
                self.swa_q_norm = RMSNorm(hidden_size=self.head_k_dim, eps=norm_eps, dtype=torch.float32)
                self.swa_k_norm = RMSNorm(hidden_size=self.head_k_dim, eps=norm_eps, dtype=torch.float32)
                self.swa_v_norm = RMSNorm(hidden_size=self.head_v_dim, eps=norm_eps, dtype=torch.float32)
        self.o_norm = RMSNorm(hidden_size=self.head_v_dim, eps=norm_eps, dtype=torch.float32)
        self.o_proj = nn.Linear(in_features=self.value_dim, out_features=hidden_size, bias=False)

    def reset_parameters(self):
        with torch.no_grad():
            self.A_log.copy_(nn.init.uniform_(self.A_log, a=0, b=16).log())
            dt_min = 0.001
            dt_max = 0.1
            dt_init_floor = 1e-4
            dt = torch.exp(nn.init.uniform_(self.dt_bias) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
            dt = torch.clamp(dt, min=dt_init_floor)
            # inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
            self.dt_bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        # the hidden weight follows nn.Linear's default init for each head; the readout starts at zero,
        # so that the memory is initially a delta rule on the features of the slow hidden layer
        bound = self.head_k_dim ** -0.5
        nn.init.uniform_(self.W1, -bound, bound)
        nn.init.zeros_(self.b1)
        nn.init.zeros_(self.log_gain)
        if self.W2 is not None:
            nn.init.zeros_(self.W2)

    def _sample_num_iters(self) -> int:
        if not (self.poisson_iters and self.training):
            return self.num_iters
        rate = torch.tensor(float(self.poisson_iters_mean))
        num_iters = 0
        while num_iters < 1:
            num_iters = int(torch.poisson(rate).item())
        return min(num_iters, self.poisson_iters_max)

    def _recurrent(self, q, k, v, g, lr_readout, lr_hidden, state):
        """Exact recurrence over the tokens of `[B, T, H, ...]` inputs from `state`; `q` and `k` are not yet normalized."""
        B, T = k.shape[:2]
        if state is None:
            state = init_state_parattt(
                B=B,
                H=self.num_heads,
                K=self.head_k_dim,
                D=self.memory_dim,
                V=self.head_v_dim,
                device=k.device,
            )
        W1, b1, gain = self.W1.float(), self.b1.float(), self.log_gain.float().exp()
        W2 = self.W2.float() if self.W2 is not None else None
        o = []
        for t in range(T):
            o_t, state = fused_recurrent_step_parattt(
                q=q[:, t],
                k=k[:, t],
                v=v[:, t],
                g=g[:, t],
                lr_readout=lr_readout[:, t],
                lr_hidden=lr_hidden[:, t],
                W1=W1,
                b1=b1,
                W2=W2,
                gain=gain,
                state=state,
                readout=self.readout,
                update_hidden=self.num_iters > 0,
                normalize=True,
            )
            o.append(o_t)
        return torch.stack(o, 1), state

    def _decode_attention(self, q, k, v, num_cached):
        """
        Attention of the `[B, T, H, K]` queries of new tokens over `[B, L + T, H, ...]` keys and values: `L` cached slots,
        of which the last `num_cached` of every sequence hold tokens, followed by the new tokens.
        """
        B, T = q.shape[:2]
        L = k.shape[1] - T
        k, v = k.flatten(0, 1).unsqueeze(0), v.flatten(0, 1).unsqueeze(0)
        # the decoding kernel takes one query per run of packed keys:
        # the tokens of the sequences alternate with the slots between them, which get a zero query
        queries = q.new_zeros(T, 2 * B - 1, *q.shape[2:])
        queries[:, 0::2] = q.transpose(0, 1)
        start = torch.arange(B, device=q.device) * (L + T) + L - num_cached
        o = []
        for t in range(T):
            cu_seqlens = torch.stack([start, start + num_cached + t + 1], 1).flatten()
            o_t = attn_decoding_one_step(queries[t:t + 1], k, v, cu_seqlens=cu_seqlens, window_size=self.swa_window_size)
            o.append(o_t[0, 0::2])
        return torch.stack(o, 1)

    def _sliding_window_attention(self, q, k, v, last_state, cu_seqlens, q_len, seen_tokens, use_cache):
        """
        The attention branch on the queries, keys and values of the memory, before the memory normalizes them.

        Returns the output in the layout of the inputs.
        With `use_cache`, it also returns the positions, the rotated keys and the values of the new tokens for the cache.
        Cached tokens are laid out as `[B, T, ...]` with the last token of every sequence in the last slot;
        slots without a token have position -1.
        The cache counts the tokens along its first state, so the positions cover all `T` of them,
        while the keys and values of a packed input cover only the window that the cache keeps.
        `q_len` is the length of the padded input when `cu_seqlens` come from an attention mask.
        `seen_tokens` is the token count of the cache, `None` for a legacy cache, a tuple of layer states without one.
        """
        T, window_size = q.shape[1], self.swa_window_size
        if self.swa_norm:
            q, k, v = self.swa_q_norm(q), self.swa_k_norm(k), self.swa_v_norm(v)

        if last_state is None:
            q, k = self.rotary(q, k, cu_seqlens=cu_seqlens, max_seqlen=T)
            o = parallel_attn(q, k, v, window_size=window_size, cu_seqlens=cu_seqlens)
            if not use_cache:
                return o, None
            if cu_seqlens is None:
                position = torch.arange(T, device=q.device).expand(q.shape[0], -1)
            else:
                # move the sequences of the packed input to `[N, T, ...]`, aligned at their last tokens
                bos, eos = cu_seqlens[:-1, None].to(q.device), cu_seqlens[1:, None].to(q.device)
                T = q_len if q_len is not None else int((eos - bos).max())
                index = eos - T + torch.arange(T, device=q.device)
                position = torch.where(index >= bos, index - bos, -1)
                index = index[:, -window_size:].clamp(min=0)
                k, v = k[0, index], v[0, index]
        else:
            position_cached, k_cached, v_cached = last_state['attn_state']
            k_cached = rearrange(k_cached, '... (h d) -> ... h d', d=self.head_k_dim)
            v_cached = rearrange(v_cached, '... (h d) -> ... h d', d=self.head_v_dim)
            # sequences continue from their last cached positions, which padding may have left different
            position = position_cached[:, -1:] + 1 + torch.arange(T, device=q.device)
            # an upper bound of the positions, rounded up so that the rotary tables are rarely rebuilt;
            # the token count of the cache gives one without device synchronization
            if seen_tokens is None:
                seen_tokens = int(position_cached.max()) + 1
            max_seqlen = -(-(seen_tokens + T) // 1024) * 1024
            q, k = self.rotary(q, k, seqlen_offset=position[:, 0].contiguous(), max_seqlen=max_seqlen)
            o = self._decode_attention(
                q=q,
                k=torch.cat([k_cached, k], 1),
                v=torch.cat([v_cached, v], 1),
                num_cached=(position_cached >= 0).sum(1),
            )
        return o, (position, k.flatten(-2, -1), v.flatten(-2, -1))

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
        last_state = get_layer_cache(module=self, past_key_values=past_key_values)
        cache_active = bool(use_cache and past_key_values is not None)
        if last_state is not None and last_state['recurrent_state'] is None:
            last_state = None
        cu_seqlens = kwargs.get('cu_seqlens')
        num_iters = kwargs.get('_parattt_num_iters')

        # tokens that continue a cached state follow the exact recurrence, which has no backward pass;
        # so does a single token without a cache, unless it is padded or gradients are tracked
        recurrent = last_state is not None
        if recurrent or (q_len == 1 and not torch.is_grad_enabled()):
            padded = cu_seqlens is not None or (attention_mask is not None and not attention_mask[:, -q_len:].all())
            if recurrent and padded:
                raise NotImplementedError(
                    "Padding and `cu_seqlens` are not supported for tokens that continue a cached state.",
                )
            recurrent = not padded
        indices = None
        if not recurrent:
            hidden_states, indices, cu_seqlens = unpad_hidden_states(
                hidden_states=hidden_states,
                cu_seqlens=cu_seqlens,
                attention_mask=attention_mask,
                q_len=q_len,
            )

        conv_state_q, conv_state_k, conv_state_v = None, None, None
        if self.use_short_conv:
            if last_state is not None:
                conv_state_q, conv_state_k, conv_state_v = last_state['conv_state']
                if not cache_active:
                    # the single-token convolution step updates its cache in place, so read-only calls work on copies
                    conv_state_q, conv_state_k, conv_state_v = (
                        state.clone() for state in (conv_state_q, conv_state_k, conv_state_v)
                    )
            q, conv_state_q = self.q_conv1d(
                x=self.q_proj(hidden_states),
                cache=conv_state_q,
                output_final_state=cache_active,
                cu_seqlens=cu_seqlens,
            )
            k, conv_state_k = self.k_conv1d(
                x=self.k_proj(hidden_states),
                cache=conv_state_k,
                output_final_state=cache_active,
                cu_seqlens=cu_seqlens,
            )
            v, conv_state_v = self.v_conv1d(
                x=self.v_proj(hidden_states),
                cache=conv_state_v,
                output_final_state=cache_active,
                cu_seqlens=cu_seqlens,
            )
        else:
            q = F.silu(self.q_proj(hidden_states))
            k = F.silu(self.k_proj(hidden_states))
            v = F.silu(self.v_proj(hidden_states))

        q, k = map(lambda x: rearrange(x, '... (h d) -> ... h d', d=self.head_k_dim), (q, k))
        v = rearrange(v, '... (h d) -> ... h d', d=self.head_v_dim)

        swa_out, attn_state = None, None
        if self.swa_window_size is not None:
            has_token_count = hasattr(past_key_values, 'get_seq_length')
            swa_out, attn_state = self._sliding_window_attention(
                q=q,
                k=k,
                v=v,
                last_state=last_state,
                cu_seqlens=cu_seqlens,
                q_len=q_len if indices is not None else None,
                seen_tokens=past_key_values.get_seq_length(self.layer_idx) if has_token_count else None,
                use_cache=cache_active,
            )

        # log decay of the fast weights, shared by the two layers of the memory, and their learning rates
        g = -self.A_log.float().exp() * F.softplus(self.a_proj(hidden_states).float() + self.dt_bias.float())
        lr = self.lr_proj(hidden_states)
        lr_hidden, lr_readout = lr.float().sigmoid().to(lr.dtype).chunk(2, dim=-1)

        recurrent_state = last_state['recurrent_state'] if last_state is not None else None
        if recurrent:
            o, recurrent_state = self._recurrent(q, k, v, g, lr_readout, lr_hidden, recurrent_state)
        else:
            o, recurrent_state = chunk_parattt(
                q=self.q_norm(q),
                k=self.k_norm(k),
                v=v,
                g=g,
                lr_readout=lr_readout,
                lr_hidden=lr_hidden,
                W1=self.W1,
                b1=self.b1,
                W2=self.W2,
                gain=self.log_gain.exp(),
                num_iters=self._sample_num_iters() if num_iters is None else num_iters[self.layer_idx],
                damping=self.damping,
                readout=self.readout,
                output_final_state=cache_active,
                cu_seqlens=cu_seqlens,
                hidden_grad_damping=self.hidden_grad_damping,
            )

        if cache_active:
            update_layer_cache(
                module=self,
                past_key_values=past_key_values,
                recurrent_state=recurrent_state,
                conv_state=(conv_state_q, conv_state_k, conv_state_v) if self.use_short_conv else None,
                attn_state=attn_state,
                offset=q_len,
                cache_kwargs=dict(window_size=self.swa_window_size),
            )

        o = self.o_norm(o)
        if swa_out is not None:
            o = o + swa_out
        o = rearrange(o, 'b t h d -> b t (h d)')
        o = self.o_proj(o)
        o = repad_hidden_states(hidden_states=o, indices=indices, batch_size=batch_size, q_len=q_len)

        return o, None, past_key_values
