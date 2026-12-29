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

from fla.layers.utils import get_layer_cache, repad_hidden_states, unpad_hidden_states, update_layer_cache
from fla.modules import FusedRMSNormGated, ShortConvolution
from fla.ops.kda import chunk_kda, fused_recurrent_kda

if TYPE_CHECKING:
    from transformers.processing_utils import Unpack

    from fla.models.cache_utils import Cache


def complex_kda_gate(
    z: torch.Tensor,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    lower_bound: float = -5.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(sign, log|alpha|)` for Complex KDA decay `alpha in [-1, 1]`.

    Uses `a = tanh(u / 2)` (the numerically stable form of `2 * sigmoid(u) - 1`) and
    `|alpha| = eps + (1 - eps) * |a|` with `eps = exp(lower_bound)`, keeping `log|alpha|`
    bounded in `[lower_bound, 0]`. `sign` is detached as `int8` in `{-1, +1}`.
    """
    eps = math.exp(lower_bound)
    u = z.float()
    if dt_bias is not None:
        u = u + dt_bias.view(*([1] * (z.dim() - 2)), *z.shape[-2:])
    if A_log is not None:
        u = A_log.float().exp().view(*([1] * (z.dim() - 2)), -1, 1) * u
    a = torch.tanh(0.5 * u)
    sign = torch.where(a.detach() < 0, -1, 1).to(torch.int8)
    g = (eps + (1.0 - eps) * a.abs()).log()
    return sign, g


def init_complex_kda_dt_bias(
    gate_dim: int | None = None,
    lower_bound: float = -5.0,
    gate_init_style: str = "shipped",
    dt: torch.Tensor | None = None,
) -> torch.Tensor:
    """Initialize `dt_bias` for `complex_kda_gate`.

    - `"shipped"`: starts every channel at `alpha = +exp(-dt)` (matching standard KDA).
    - `"spread"`: keeps the same `|alpha|` and flips half the channels to negative sign.
    """
    if gate_init_style not in ("shipped", "spread"):
        raise ValueError(f"gate_init_style must be 'shipped' or 'spread', got {gate_init_style!r}")
    if dt is None:
        dt = torch.exp(
            torch.rand(gate_dim, dtype=torch.float32) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)
        ).clamp(min=1e-4)
    eps = math.exp(lower_bound)
    target = ((torch.exp(-dt) - eps) / (1.0 - eps)).clamp(1e-7, 1.0 - 1e-7)
    init = 2.0 * torch.atanh(target)
    if gate_init_style == "spread":
        init = init * torch.where(torch.rand_like(init) < 0.5, -1.0, 1.0)
    return init


def _beta_spread_init_params(logit_std: float, quadrature_points: int = 1024) -> tuple[float, float]:
    """Return weight scale and bias that jointly match standard beta's std and modes at 0.5 / 1.5."""
    if logit_std <= 0:
        return 1.0, math.log(3.0)

    q = (torch.arange(quadrature_points, dtype=torch.float64) + 0.5) / quadrature_points
    z = math.sqrt(2.0) * torch.erfinv(2.0 * q - 1.0)
    target_std = torch.sigmoid(logit_std * z).std(correction=0).item()
    log3 = math.log(3.0)

    def solve_bias(spread_std: float) -> float:
        def mode_residual(bias: float) -> float:
            return log3 - bias * math.tanh(bias * log3 / spread_std**2) - 0.5 * spread_std**2

        lo, hi = 0.0, log3 + 2.0
        for _ in range(64):
            mid = 0.5 * (lo + hi)
            if mode_residual(mid) > 0:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    lo, hi = 1e-6, math.sqrt(2.0 * log3) * (1.0 - 1e-6)
    for _ in range(64):
        spread_std = 0.5 * (lo + hi)
        bias = solve_bias(spread_std)
        beta = 2.0 * torch.sigmoid(spread_std * z - bias)
        if beta.std(correction=0).item() < target_std:
            lo = spread_std
        else:
            hi = spread_std
    spread_std = 0.5 * (lo + hi)
    return spread_std / logit_std, solve_bias(spread_std)


@torch.no_grad()
def _init_beta_projection_spread_(projection: nn.Linear) -> None:
    if projection.bias is None:
        raise ValueError("beta spread initialization requires a projection bias")
    if projection.weight.device.type == "meta":
        return

    logit_std = projection.weight.float().square().sum(dim=-1).mean().sqrt().item()
    weight_scale, bias = _beta_spread_init_params(logit_std)
    projection.weight.mul_(weight_scale)
    signs = torch.ones(projection.out_features, device=projection.bias.device, dtype=projection.bias.dtype)
    signs[: projection.out_features // 2] = -1
    signs = signs[torch.randperm(projection.out_features, device=projection.bias.device)]
    projection.bias.copy_(signs * bias)


class ComplexKimiDeltaAttention(nn.Module):
    """
    Complex Kimi Delta Attention (CKDA) layer implementation.

    Reference: `Complex Kimi Delta Attention: Understanding and Enhancing the Expressivity of
    Kimi Delta Attention <https://arxiv.org/abs/2609.24797>`_

    CKDA extends KDA with a channel-wise decay gate ``alpha in [-1, 1]`` (parameterized via
    ``tanh(u / 2) = 2 * sigmoid(u) - 1`` with log-magnitude lower-bounded by ``lower_bound``)
    and defaults to ``allow_neg_eigval=True`` (``beta in [0, 2)``) without SiLU on ``q/k/v``.
    The sign is carried through the recurrence via an exact running-parity gauge on ``q/k``
    (``fla/ops/kda/gauge.py``), reusing the underlying KDA Triton and TileLang kernels unchanged.

    Args:
        hidden_size (int, Optional):
            The hidden size of the input. Default: 2048.
        expand_v (float, Optional):
            The expansion ratio for the value dimension. Default: 1.0.
        head_dim (int, Optional):
            The dimension of each head. Default: 128.
        num_heads (int, Optional):
            The number of heads. Default: 16.
        num_v_heads (int, Optional):
            The number of heads for the value projection, equal to `num_heads` if `None`.
            Default: `None`.
        mode (str, Optional):
            Which KDA kernel to use (`chunk` or `fused_recurrent`). Default: `chunk`.
        use_short_conv (bool, Optional):
            Whether to use short convolutions on `q/k/v` (without SiLU). Default: `True`.
        allow_neg_eigval (bool, Optional):
            Whether to scale `beta` to `[0, 2)` via `2 * sigmoid(beta)`. Default: `True`.
        lower_bound (float, Optional):
            Lower bound for `log|alpha|` in `[-5, 0)`. Default: `-5.0`.
        gate_init_style (str, Optional):
            Decay gate initialization: `"shipped"` starts all channels at `alpha > 0`;
            `"spread"` flips half the channels to negative sign at the same `|alpha|` and
            scales `f_proj[-1].weight` by `0.1`. Default: `"shipped"`.
        beta_init_style (str, Optional):
            Beta projection initialization: `"standard"` keeps the bias-free projection;
            `"spread"` initializes bimodal beta populations at 0.5 / 1.5 (requires
            `allow_neg_eigval=True`). Default: `"standard"`.
        conv_size (int, Optional):
            Kernel size of the short convolution when `use_short_conv=True`. Default: 4.
        conv_bias (bool, Optional):
            Whether to use bias in the short convolution. Default: `False`.
        layer_idx (int, Optional):
            The index of the layer. Default: `None`.
        norm_eps (float, Optional):
            The epsilon value for the gated RMSNorm layer. Default: `1e-5`.
    """

    def __init__(
        self,
        hidden_size: int = 2048,
        expand_v: float = 1,
        head_dim: int = 128,
        num_heads: int = 16,
        num_v_heads: int | None = None,
        mode: str = "chunk",
        use_short_conv: bool = True,
        allow_neg_eigval: bool = True,
        lower_bound: float = -5.0,
        gate_init_style: str = "shipped",
        beta_init_style: str = "standard",
        conv_size: int = 4,
        conv_bias: bool = False,
        layer_idx: int | None = None,
        norm_eps: float = 1e-5,
        **kwargs,
    ) -> ComplexKimiDeltaAttention:
        super().__init__()

        if gate_init_style not in ("shipped", "spread"):
            raise ValueError(f"gate_init_style must be 'shipped' or 'spread', got {gate_init_style!r}")
        if beta_init_style not in ("standard", "spread"):
            raise ValueError(f"beta_init_style must be 'standard' or 'spread', got {beta_init_style!r}")
        if beta_init_style == "spread" and not allow_neg_eigval:
            raise ValueError("beta_init_style='spread' requires allow_neg_eigval=True")
        if not (-5 <= lower_bound < 0):
            raise ValueError(f"lower_bound must be in [-5, 0), got {lower_bound}")

        self.mode = mode
        self.allow_neg_eigval = allow_neg_eigval
        self.lower_bound = lower_bound
        self.gate_init_style = gate_init_style
        self.beta_init_style = beta_init_style
        self.hidden_size = hidden_size
        self.expand_v = expand_v

        self.use_short_conv = use_short_conv
        self.conv_size = conv_size
        self.conv_bias = conv_bias

        self.head_dim = head_dim
        self.num_heads = num_heads
        self.num_v_heads = num_v_heads if num_v_heads is not None else num_heads

        self.head_k_dim = head_dim
        self.head_v_dim = int(self.head_dim * self.expand_v)
        self.key_dim = int(self.num_heads * self.head_k_dim)
        self.value_dim = int(self.num_v_heads * self.head_v_dim)
        self.layer_idx = layer_idx

        if not math.isclose(self.num_v_heads * self.head_dim * expand_v, self.value_dim, rel_tol=1e-5):
            raise ValueError(
                f"expand_v={expand_v} does not produce an integer value when multiplied by key_dim={self.key_dim}. "
                f"Resulting value_dim would be {self.num_v_heads * self.head_dim * expand_v}, which is invalid for nn.Linear.",
            )
        if self.num_v_heads > self.num_heads and self.num_v_heads % self.num_heads != 0:
            raise ValueError(
                f"num_v_heads={self.num_v_heads} must be divisible by num_heads={self.num_heads}.",
            )
        if not math.isclose(head_dim * expand_v, self.head_v_dim, rel_tol=1e-5):
            raise ValueError(
                f"expand_v={expand_v} does not produce an integer value when multiplied by head_dim={head_dim}. "
                f"Resulting head_v_dim would be {head_dim * expand_v}, which is invalid for FusedRMSNormGated.",
            )
        assert mode in ["chunk", "fused_recurrent"], f"Not supported mode `{mode}`."
        if self.num_v_heads > self.num_heads:
            warnings.warn(
                "Complex KDA under GVA expands q/k to num_v_heads (the gauge is per "
                "value head while q/k are shared), losing the GVA memory saving.",
                stacklevel=2,
            )

        self.q_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.value_dim, bias=False)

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

        self.gate_dim = int(self.num_v_heads * self.head_k_dim)
        self.f_proj = nn.Sequential(
            nn.Linear(hidden_size, self.head_v_dim, bias=False),
            nn.Linear(self.head_v_dim, self.gate_dim, bias=False),
        )
        self.b_proj = nn.Linear(hidden_size, self.num_v_heads, bias=beta_init_style == "spread")
        if beta_init_style == "spread":
            _init_beta_projection_spread_(self.b_proj)

        self.A_log = nn.Parameter(torch.zeros(self.num_v_heads, dtype=torch.float32))
        self.A_log._no_weight_decay = True
        self.dt_bias = nn.Parameter(init_complex_kda_dt_bias(self.gate_dim, lower_bound, gate_init_style))
        if gate_init_style == "spread" and self.f_proj[-1].weight.device.type != "meta":
            with torch.no_grad():
                self.f_proj[-1].weight.mul_(0.1)
        self.dt_bias._no_weight_decay = True

        self.g_proj = nn.Sequential(
            nn.Linear(hidden_size, self.head_v_dim, bias=False),
            nn.Linear(self.head_v_dim, self.value_dim, bias=True),
        )
        self.o_norm = FusedRMSNormGated(self.head_v_dim, activation="sigmoid", eps=norm_eps)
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
            mode = "chunk"
        elif q_len <= 64 and not self.training:
            mode = "fused_recurrent"
        else:
            mode = self.mode
        if self.training:
            assert mode == "chunk", "Only chunk mode is supported in training."

        last_state = get_layer_cache(self, past_key_values)

        cu_seqlens = kwargs.get("cu_seqlens")
        hidden_states, indices, cu_seqlens = unpad_hidden_states(hidden_states, cu_seqlens, attention_mask, q_len)

        if self.use_short_conv:
            conv_state_q, conv_state_k, conv_state_v = None, None, None
            if last_state is not None:
                conv_state_q, conv_state_k, conv_state_v = last_state["conv_state"]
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

        g = self.f_proj(hidden_states)
        beta = self.b_proj(hidden_states)

        q, k = (rearrange(x, "... (h d) -> ... h d", d=self.head_k_dim) for x in (q, k))
        g = rearrange(g, "... (h d) -> ... h d", d=self.head_k_dim)
        v = rearrange(v, "... (h d) -> ... h d", d=self.head_v_dim)

        sign, g = complex_kda_gate(g, self.A_log, self.dt_bias, self.lower_bound)

        # under GVA the sign gauge is per value head, so expand shared q/k to HV
        if sign.shape[2] != q.shape[2]:
            r = sign.shape[2] // q.shape[2]
            q, k = q.repeat_interleave(r, dim=2), k.repeat_interleave(r, dim=2)

        recurrent_state = last_state["recurrent_state"] if last_state is not None else None
        if mode == "chunk":
            o, recurrent_state = chunk_kda(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                sign=sign,
                initial_state=recurrent_state,
                output_final_state=use_cache,
                use_qk_l2norm_in_kernel=True,
                use_gate_in_kernel=False,
                use_beta_sigmoid_in_kernel=True,
                allow_neg_eigval=self.allow_neg_eigval,
                safe_gate=True,
                lower_bound=self.lower_bound,
                state_v_first=True,
                cu_seqlens=cu_seqlens,
            )
        elif mode == "fused_recurrent":
            o, recurrent_state = fused_recurrent_kda(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                sign=sign,
                initial_state=recurrent_state,
                output_final_state=use_cache,
                use_qk_l2norm_in_kernel=True,
                use_gate_in_kernel=False,
                use_beta_sigmoid_in_kernel=True,
                allow_neg_eigval=self.allow_neg_eigval,
                lower_bound=self.lower_bound,
                state_v_first=True,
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

        o = self.o_norm(o, rearrange(self.g_proj(hidden_states), "... (h d) -> ... h d", d=self.head_v_dim))
        o = rearrange(o, "b t h d -> b t (h d)")
        o = self.o_proj(o)
        o = repad_hidden_states(o, indices, batch_size, q_len)

        return o, None, past_key_values
