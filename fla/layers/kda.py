# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from einops import rearrange
from torch.nn import functional as F

from fla.layers.utils import get_layer_cache, repad_hidden_states, unpad_hidden_states, update_layer_cache
from fla.modules import FusedRMSNormGated, ShortConvolution
from fla.modules.causal_conv1d import causal_conv1d_bwd, causal_conv1d_fwd
from fla.modules.norm.fused_norm_gate import layer_norm_gated_bwd, layer_norm_gated_fwd, rms_norm_gated_linear
from fla.modules.norm.l2norm import l2norm_fwd
from fla.ops.common.gate import fused_beta_sigmoid, fused_beta_sigmoid_bwd
from fla.ops.kda import chunk_kda, fused_recurrent_kda
from fla.ops.kda.chunk_bwd import chunk_kda_bwd
from fla.ops.kda.chunk_fwd import chunk_kda_fwd
from fla.ops.utils.index import prepare_chunk_indices
from fla.utils import autocast_custom_bwd, autocast_custom_fwd, input_guard

try:
    from torch.distributed.tensor import DTensor
except (ImportError, AttributeError):
    DTensor = None

if TYPE_CHECKING:
    from transformers.processing_utils import Unpack

    from fla.models.cache_utils import Cache


def _is_plain_module(module: nn.Module | None, expected_cls: type[nn.Module]) -> bool:
    if type(module) is not expected_cls:
        return False
    if module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks:
        return False
    return DTensor is None or not any(isinstance(p, DTensor) for p in module.parameters(recurse=False))


def _cast_linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, dtype: torch.dtype) -> torch.Tensor:
    x_c = x.to(dtype) if x.dtype != dtype else x
    w_c = weight.to(dtype) if weight.dtype != dtype else weight
    b_c = bias.to(dtype) if (bias is not None and bias.dtype != dtype) else bias
    return F.linear(x_c, w_c, b_c)


def _qkv_short_conv_fwd(
    xs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ws: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    bs: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None],
    states: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None],
    output_final_state: bool,
    activation: str | None,
    cu_seqlens: torch.LongTensor | None,
    cu_seqlens_cpu: torch.LongTensor | None,
    chunk_indices: torch.LongTensor | None,
):
    outs, next_states = [], []
    for x, w, b, st in zip(xs, ws, bs, states):
        y, next_st = causal_conv1d_fwd(
            x=x,
            weight=w.squeeze(1),
            bias=b,
            residual=None,
            initial_state=st,
            output_final_state=output_final_state,
            activation=activation,
            cu_seqlens=cu_seqlens,
            cu_seqlens_cpu=cu_seqlens_cpu,
            chunk_indices=chunk_indices,
            chunk_size=64,
        )
        outs.append(y)
        next_states.append(next_st)
    return (*outs, *next_states)


class KDAConvChunkFunction(torch.autograd.Function):
    """Decoupled KDA entry path that recomputes short convolutions, QK L2Norm, and `f_proj[1]` in backward."""

    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(
        ctx,
        q_pre: torch.Tensor,
        k_pre: torch.Tensor,
        v_pre: torch.Tensor,
        w_qconv: torch.Tensor,
        b_qconv: torch.Tensor | None,
        w_kconv: torch.Tensor,
        b_kconv: torch.Tensor | None,
        w_vconv: torch.Tensor,
        b_vconv: torch.Tensor | None,
        conv_state_q: torch.Tensor | None,
        conv_state_k: torch.Tensor | None,
        conv_state_v: torch.Tensor | None,
        f_mid: torch.Tensor,
        w_f1: torch.Tensor,
        b_f1: torch.Tensor | None,
        beta_raw: torch.Tensor,
        A_log: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        initial_state: torch.Tensor | None,
        num_heads: int,
        num_v_heads: int,
        head_k_dim: int,
        head_v_dim: int,
        scale: float,
        output_final_state: bool,
        allow_neg_eigval: bool,
        safe_gate: bool,
        lower_bound: float | None,
        conv_activation: str | None,
        cu_seqlens: torch.LongTensor | None,
        cu_seqlens_cpu: torch.LongTensor | None,
    ):
        ctx.set_materialize_grads(False)
        B, T, _ = q_pre.shape
        H, HV, K, V = num_heads, num_v_heads, head_k_dim, head_v_dim
        chunk_indices = (
            prepare_chunk_indices(cu_seqlens=cu_seqlens, chunk_size=64, cu_seqlens_cpu=cu_seqlens_cpu)
            if cu_seqlens is not None
            else None
        )
        q_conv, k_conv, v_conv, conv_out_q, conv_out_k, conv_out_v = _qkv_short_conv_fwd(
            xs=(q_pre, k_pre, v_pre),
            ws=(w_qconv, w_kconv, w_vconv),
            bs=(b_qconv, b_kconv, b_vconv),
            states=(conv_state_q, conv_state_k, conv_state_v),
            output_final_state=output_final_state,
            activation=conv_activation,
            cu_seqlens=cu_seqlens,
            cu_seqlens_cpu=cu_seqlens_cpu,
            chunk_indices=chunk_indices,
        )
        q_norm, _ = l2norm_fwd(q_conv.view(B, T, H, K))
        k_norm, _ = l2norm_fwd(k_conv.view(B, T, H, K))
        out_dtype = q_norm.dtype
        del q_conv, k_conv

        g_raw = _cast_linear(f_mid, w_f1, b_f1, f_mid.dtype).view(B, T, HV, K)
        beta = fused_beta_sigmoid(x=beta_raw, scale=2.0 if allow_neg_eigval else 1.0)
        o, final_state, _, Aqk, Akk, _, _, _, _, _, _, initial_state = chunk_kda_fwd(
            q=q_norm,
            k=k_norm,
            v=v_conv.view(B, T, HV, V),
            g=g_raw,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            A_log=A_log,
            dt_bias=dt_bias,
            use_gate_in_kernel=True,
            safe_gate=safe_gate,
            lower_bound=lower_bound,
            disable_recompute=False,
            return_intermediate_states=False,
            state_v_first=True,
            cu_seqlens=cu_seqlens,
            cu_seqlens_cpu=cu_seqlens_cpu,
            chunk_indices=chunk_indices,
            chunk_size=64,
        )
        del q_norm, k_norm, v_conv, g_raw

        ctx.save_for_backward(
            q_pre, k_pre, v_pre, w_qconv, b_qconv, w_kconv, b_kconv, w_vconv, b_vconv,
            conv_state_q, conv_state_k, conv_state_v, f_mid, w_f1, b_f1,
            beta_raw, beta, A_log, dt_bias, Aqk, Akk, initial_state, cu_seqlens, chunk_indices,
        )
        ctx.dims = (H, HV, K, V)
        ctx.scale = scale
        ctx.allow_neg_eigval = allow_neg_eigval
        ctx.safe_gate = safe_gate
        ctx.lower_bound = lower_bound
        ctx.conv_activation = conv_activation
        ctx.cu_seqlens_cpu = cu_seqlens_cpu
        return o.to(out_dtype), final_state, conv_out_q, conv_out_k, conv_out_v

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx, do, dht, dconv_q, dconv_k, dconv_v):
        (
            q_pre, k_pre, v_pre, w_qconv, b_qconv, w_kconv, b_kconv, w_vconv, b_vconv,
            conv_state_q, conv_state_k, conv_state_v, f_mid, w_f1, b_f1,
            beta_raw, beta, A_log, dt_bias, Aqk, Akk, initial_state, cu_seqlens, chunk_indices,
        ) = ctx.saved_tensors
        B, T, _ = q_pre.shape
        H, HV, K, V = ctx.dims

        df_mid = dw_f1 = db_f1 = db_raw = dA = dbias = dh0 = None
        if do is not None or dht is not None:
            if do is None:
                do = q_pre.new_zeros(B, T, HV, V)
            q_conv, k_conv, v_conv, _, _, _ = _qkv_short_conv_fwd(
                xs=(q_pre, k_pre, v_pre),
                ws=(w_qconv, w_kconv, w_vconv),
                bs=(b_qconv, b_kconv, b_vconv),
                states=(conv_state_q, conv_state_k, conv_state_v),
                output_final_state=False,
                activation=ctx.conv_activation,
                cu_seqlens=cu_seqlens,
                cu_seqlens_cpu=ctx.cu_seqlens_cpu,
                chunk_indices=chunk_indices,
            )
            q_norm, q_rstd = l2norm_fwd(q_conv.view(B, T, H, K))
            k_norm, k_rstd = l2norm_fwd(k_conv.view(B, T, H, K))
            del q_conv, k_conv

            g_raw = _cast_linear(f_mid, w_f1, b_f1, f_mid.dtype).view(B, T, HV, K)
            dq, dk, dv, db, dg, dh0, dA, dbias = chunk_kda_bwd(
                q=q_norm,
                k=k_norm,
                v=v_conv.view(B, T, HV, V),
                beta=beta,
                Aqk=Aqk,
                Akk=Akk,
                scale=ctx.scale,
                initial_state=initial_state,
                do=do,
                dht=dht,
                g_org=g_raw,
                A_log=A_log,
                dt_bias=dt_bias,
                q_rstd=q_rstd,
                k_rstd=k_rstd,
                use_gate_in_kernel=True,
                safe_gate=ctx.safe_gate,
                lower_bound=ctx.lower_bound,
                disable_recompute=False,
                state_v_first=True,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                chunk_size=64,
            )
            del q_norm, k_norm, v_conv, q_rstd, k_rstd, g_raw

            if ctx.needs_input_grad[15]:
                db_raw = fused_beta_sigmoid_bwd(
                    x=beta_raw,
                    dy=db,
                    scale=2.0 if ctx.allow_neg_eigval else 1.0,
                ).to(beta_raw)
            del db

            if any(ctx.needs_input_grad[12:15]):
                dg_2d = dg.reshape(-1, HV * K).to(f_mid.dtype)
                w_f1_c = w_f1.to(f_mid.dtype) if w_f1.dtype != f_mid.dtype else w_f1
                if ctx.needs_input_grad[12]:
                    df_mid = F.linear(dg_2d, w_f1_c.t()).reshape_as(f_mid)
                if ctx.needs_input_grad[13]:
                    dw_f1 = torch.matmul(dg_2d.t(), f_mid.reshape(-1, f_mid.shape[-1])).to(w_f1.dtype)
                if b_f1 is not None and ctx.needs_input_grad[14]:
                    db_f1 = dg_2d.sum(0).to(b_f1.dtype)
                del dg_2d
            del dg
        else:
            dq = dk = dv = None

        conv_grads = []
        conv_specs = (
            (q_pre, dq, dconv_q, w_qconv, b_qconv, conv_state_q, 0, 3, 4, 9),
            (k_pre, dk, dconv_k, w_kconv, b_kconv, conv_state_k, 1, 5, 6, 10),
            (v_pre, dv, dconv_v, w_vconv, b_vconv, conv_state_v, 2, 7, 8, 11),
        )
        del dq, dk, dv
        for x_in, dy_in, dstate_out, w_in, b_in, state_in, i_x, i_w, i_b, i_s in conv_specs:
            need_conv = (
                ctx.needs_input_grad[i_x]
                or ctx.needs_input_grad[i_w]
                or (b_in is not None and ctx.needs_input_grad[i_b])
                or (state_in is not None and ctx.needs_input_grad[i_s])
            )
            if not need_conv or (dy_in is None and dstate_out is None):
                conv_grads.append((None, None, None, None))
                continue
            dy_conv = torch.zeros_like(x_in) if dy_in is None else dy_in.reshape_as(x_in).to(x_in.dtype)
            dx_in, dw_in, db_in, _, dstate_in = causal_conv1d_bwd(
                x=x_in,
                dy=dy_conv,
                dht=dstate_out,
                weight=w_in.squeeze(1),
                bias=b_in,
                residual=None,
                initial_state=state_in,
                activation=ctx.conv_activation,
                cu_seqlens=cu_seqlens,
                cu_seqlens_cpu=ctx.cu_seqlens_cpu,
                chunk_indices=chunk_indices,
                chunk_size=64,
            )
            conv_grads.append((
                dx_in if ctx.needs_input_grad[i_x] else None,
                dw_in.unsqueeze(1) if (dw_in is not None and ctx.needs_input_grad[i_w]) else None,
                db_in if (b_in is not None and ctx.needs_input_grad[i_b]) else None,
                dstate_in if (state_in is not None and ctx.needs_input_grad[i_s]) else None,
            ))
        (dq_pre, dw_q, db_q, dcs_q), (dk_pre, dw_k, db_k, dcs_k), (dv_pre, dw_v, db_v, dcs_v) = conv_grads

        return (
            dq_pre, dk_pre, dv_pre,
            dw_q, db_q, dw_k, db_k, dw_v, db_v,
            dcs_q, dcs_k, dcs_v,
            df_mid, dw_f1, db_f1, db_raw,
            dA if (A_log is not None and ctx.needs_input_grad[16]) else None,
            dbias if (dt_bias is not None and ctx.needs_input_grad[17]) else None,
            dh0 if (initial_state is not None and ctx.needs_input_grad[18]) else None,
            None, None, None, None, None, None, None, None, None, None, None, None,
        )


class KDAGateNormLinearFunction(torch.autograd.Function):
    """Decoupled KDA output path that recomputes `g_proj[1]` and gated RMSNorm output in backward."""

    @staticmethod
    @input_guard
    def forward(
        ctx,
        x: torch.Tensor,
        g_mid: torch.Tensor,
        gate_weight: torch.Tensor,
        gate_bias: torch.Tensor | None,
        norm_weight: torch.Tensor | None,
        linear_weight: torch.Tensor,
        linear_bias: torch.Tensor | None,
        eps: float,
        activation: str,
    ):
        B, T, HV, V = x.shape
        device_type = x.device.type
        autocast_on = torch.is_autocast_enabled(device_type)
        gate_dtype = torch.get_autocast_dtype(device_type) if autocast_on else g_mid.dtype
        g_full = _cast_linear(g_mid, gate_weight, gate_bias, gate_dtype).reshape(-1, V)
        y, _, rstd, residual_out = layer_norm_gated_fwd(
            x=x.reshape(-1, V),
            g=g_full,
            weight=norm_weight,
            bias=None,
            activation=activation,
            eps=eps,
            is_rms_norm=True,
        )
        del g_full
        lin_dtype = torch.get_autocast_dtype(device_type) if autocast_on else y.dtype
        out = _cast_linear(y.reshape(-1, HV * V), linear_weight, linear_bias, lin_dtype).reshape(B, T, -1)

        ctx.save_for_backward(
            residual_out, g_mid, gate_weight, gate_bias, norm_weight, linear_weight, linear_bias, rstd,
        )
        ctx.x_shape_og = x.shape
        ctx.g_mid_shape_og = g_mid.shape
        ctx.eps = eps
        ctx.activation = activation
        ctx.x_dtype = x.dtype
        ctx.gate_dtype = gate_dtype
        return out

    @staticmethod
    @input_guard
    def backward(ctx, dout):
        x, g_mid, gate_weight, gate_bias, norm_weight, linear_weight, linear_bias, rstd = ctx.saved_tensors
        dout = dout.reshape(-1, dout.shape[-1])
        _, _, HV, V = ctx.x_shape_og
        in_features = HV * V

        need_dgate = any(ctx.needs_input_grad[1:4])
        need_dnorm = ctx.needs_input_grad[0] or ctx.needs_input_grad[4] or need_dgate
        need_dlinear_w = ctx.needs_input_grad[5]
        dlinear_bias = dout.sum(0).to(linear_bias.dtype) if (linear_bias is not None and ctx.needs_input_grad[6]) else None

        dx = dg_mid = dgate_weight = dgate_bias = dnorm_weight = dlinear_weight = y = dg_full = None
        if need_dnorm or need_dlinear_w:
            g_full = _cast_linear(g_mid, gate_weight, gate_bias, ctx.gate_dtype).reshape(-1, V)
            if need_dnorm:
                lw_c = linear_weight.to(dout.dtype) if linear_weight.dtype != dout.dtype else linear_weight
                dy = F.linear(dout, lw_c.t()).reshape_as(x)
                bwd_out = layer_norm_gated_bwd(
                    dy=dy,
                    x=x,
                    g=g_full,
                    weight=norm_weight,
                    bias=None,
                    activation=ctx.activation,
                    eps=ctx.eps,
                    rstd=rstd,
                    is_rms_norm=True,
                    x_dtype=ctx.x_dtype,
                    recompute_output=need_dlinear_w,
                )
                if need_dlinear_w:
                    dx, dg_full, dnorm_weight, _, _, y = bwd_out
                else:
                    dx, dg_full, dnorm_weight, _, _ = bwd_out
            else:
                y, _, _, _ = layer_norm_gated_fwd(
                    x=x,
                    g=g_full,
                    weight=norm_weight,
                    bias=None,
                    activation=ctx.activation,
                    eps=ctx.eps,
                    out_dtype=dout.dtype,
                    is_rms_norm=True,
                )
            del g_full

        if need_dlinear_w:
            y_2d = y.reshape(-1, in_features)
            y_c = y_2d.to(dout.dtype) if y_2d.dtype != dout.dtype else y_2d
            dlinear_weight = torch.matmul(dout.t(), y_c).to(linear_weight.dtype)

        if need_dgate:
            dg_2d = dg_full.reshape(-1, in_features)
            gw_c = gate_weight.to(dg_2d.dtype) if gate_weight.dtype != dg_2d.dtype else gate_weight
            if ctx.needs_input_grad[1]:
                dg_mid = F.linear(dg_2d, gw_c.t()).reshape(ctx.g_mid_shape_og).to(g_mid.dtype)
            if ctx.needs_input_grad[2]:
                g_mid_2d = g_mid.reshape(-1, g_mid.shape[-1]).to(dg_2d.dtype)
                dgate_weight = torch.matmul(dg_2d.t(), g_mid_2d).to(gate_weight.dtype)
            if gate_bias is not None and ctx.needs_input_grad[3]:
                dgate_bias = dg_2d.sum(0).to(gate_bias.dtype)

        return (
            dx.reshape(ctx.x_shape_og) if (dx is not None and ctx.needs_input_grad[0]) else None,
            dg_mid, dgate_weight, dgate_bias,
            dnorm_weight if (dnorm_weight is not None and ctx.needs_input_grad[4]) else None,
            dlinear_weight, dlinear_bias, None, None,
        )


class KimiDeltaAttention(nn.Module):
    """
    Kimi Delta Attention (KDA) layer implementation.

    Reference: `Kimi Linear: An Expressive, Efficient Attention Architecture <https://arxiv.org/abs/2510.26692>`_

    KDA extends the delta rule with per-key-dim gating: the forget gate ``g`` has shape ``[B, T, H, K]``
    (vector per head), compared to GDN's scalar per-head gate ``[B, T, H]``.
    The gate is computed as ``g = -exp(A_log) * softplus(f_proj(x) + dt_bias)`` where
    ``A_log`` has shape ``[H]`` and ``dt_bias`` has shape ``[H * K]``.

    Each layer contains around ``hidden_size * key_dim * 2 + hidden_size * value_dim * 3`` parameters
    (q/k projections + v/g/o projections), plus the low-rank f_proj bottleneck.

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
            GVA (Grouped Value Attention) is applied if `num_v_heads` > `num_heads`,
            where `num_v_heads` must be divisible by `num_heads`. Default: `None`.
        mode (str, Optional):
            Which KDA kernel to use.
            Currently available: `chunk` and `fused_recurrent`.
            Default: `chunk`.
        use_short_conv (bool, Optional):
            Whether to use short convolutions. Default: `True`.
        allow_neg_eigval (bool, Optional):
            Allow negative eigenvalues. Default: `False`. If set to `True`, the beta will be multiplied by 2.
            See reference:
            `Unlocking State-Tracking in Linear RNNs Through Negative Eigenvalues <https://arxiv.org/abs/2411.12537>`_
        conv_size (int, Optional):
            The kernel size of the short convolution, only used when `use_short_conv` is `True`. Default: 4.
        conv_bias (bool, Optional):
            Whether to use bias in the short convolution, only used when `use_short_conv` is `True`. Default: `False`.
        safe_gate (bool, Optional):
            Whether the kernel can assume the gate values (in log space) are in ``[lower_bound, 0)``
            and use M=16 TensorCore acceleration. Requires ``lower_bound`` to be set.
            See :func:`chunk_kda` for details. Default: ``False``.
        lower_bound (float, Optional):
            Lower bound for the forget gate in log space. Clamps the gate output to ``[lower_bound, 0)``.
            With ``-5``, the per-step decay ``exp(g) ≈ 0.0067`` at minimum — negligible impact on quality.
            See :func:`chunk_kda` for details. Default: ``None``.
        layer_idx (int, Optional):
            The index of the layer. Default: None.
        norm_eps (float, Optional):
            The epsilon value for the normalization layer. Default: 1e-5.
        recompute_activations (bool, Optional):
            Whether to recompute short-convolution, QK L2Norm, gated output RMSNorm, and low-rank gate expansion
            activations during backward without recomputing QKV/output projections or the KDA recurrence.
            Default: `False`.
    """

    def __init__(
        self,
        hidden_size: int = 2048,
        expand_v: float = 1,
        head_dim: int = 128,
        num_heads: int = 16,
        num_v_heads: int = None,
        mode: str = "chunk",
        use_short_conv: bool = True,
        allow_neg_eigval: bool = False,
        safe_gate: bool = False,
        lower_bound: float | None = None,
        conv_size: int = 4,
        conv_bias: bool = False,
        layer_idx: int = None,
        norm_eps: float = 1e-5,
        recompute_activations: bool = False,
        **kwargs,
    ) -> KimiDeltaAttention:
        super().__init__()

        self.mode = mode
        self.allow_neg_eigval = allow_neg_eigval
        self.safe_gate = safe_gate
        self.lower_bound = lower_bound
        self.recompute_activations = recompute_activations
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

        # Consistency check: Ensure expand_v produces integer values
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

        self.q_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.value_dim, bias=False)

        if use_short_conv:
            self.q_conv1d = ShortConvolution(
                hidden_size=self.key_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation="silu",
            )
            self.k_conv1d = ShortConvolution(
                hidden_size=self.key_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation="silu",
            )
            self.v_conv1d = ShortConvolution(
                hidden_size=self.value_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation="silu",
            )

        # Gate dim = HV * K: per value-head, per key-dim gating.
        self.gate_dim = int(self.num_v_heads * self.head_k_dim)
        self.f_proj = nn.Sequential(
            nn.Linear(hidden_size, self.head_v_dim, bias=False),
            nn.Linear(self.head_v_dim, self.gate_dim, bias=False),
        )
        self.b_proj = nn.Linear(hidden_size, self.num_v_heads, bias=False)

        # A_log and dt_bias are per value-head for native GVA support.
        if safe_gate:
            self.A_log = nn.Parameter(torch.zeros(self.num_v_heads, dtype=torch.float32))
        else:
            self.A_log = nn.Parameter(torch.log(torch.empty(self.num_v_heads, dtype=torch.float32).uniform_(1, 16)))
        self.A_log._no_weight_decay = True
        dt = torch.exp(
            torch.rand(self.gate_dim, dtype=torch.float32) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)
        ).clamp(min=1e-4)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        self.dt_bias = nn.Parameter(inv_dt)
        self.dt_bias._no_weight_decay = True

        self.g_proj = nn.Sequential(
            nn.Linear(hidden_size, self.head_v_dim, bias=False),
            nn.Linear(self.head_v_dim, self.value_dim, bias=True),
        )
        self.o_norm = FusedRMSNormGated(self.head_v_dim, activation="sigmoid", eps=norm_eps)
        self.o_proj = nn.Linear(self.value_dim, hidden_size, bias=False)

    def _can_recompute_entry(
        self,
        hidden_states: torch.Tensor,
        mode: str,
        recurrent_state: torch.Tensor | None,
        cu_seqlens: torch.LongTensor | None,
        extra_kwargs: dict,
    ) -> bool:
        if not (mode == "chunk" and self.use_short_conv):
            return False
        if extra_kwargs.get("cp_context") is not None or extra_kwargs.get("use_graph", False):
            return False
        if self.safe_gate and (self.lower_bound is None or not (-5 <= self.lower_bound < 0)):
            return False
        if cu_seqlens is not None and hidden_states.shape[0] != 1:
            return False
        if recurrent_state is not None:
            if recurrent_state.dtype != torch.float32:
                return False
            if cu_seqlens is not None and recurrent_state.shape[0] != len(cu_seqlens) - 1:
                return False
        if DTensor is not None and any(isinstance(p, DTensor) for p in (self.A_log, self.dt_bias) if p is not None):
            return False
        convs = (
            (self.q_conv1d, self.key_dim),
            (self.k_conv1d, self.key_dim),
            (self.v_conv1d, self.value_dim),
        )
        if not all(
            _is_plain_module(c, ShortConvolution) and c.backend == "triton" and c.weight.shape[:2] == (dim, 1)
            for c, dim in convs
        ):
            return False
        if not (conv_act := self.q_conv1d.activation) == self.k_conv1d.activation == self.v_conv1d.activation:
            return False
        return (
            conv_act in (None, "silu", "swish")
            and _is_plain_module(self.f_proj, nn.Sequential)
            and len(self.f_proj) == 2
            and _is_plain_module(self.f_proj[0], nn.Linear)
            and _is_plain_module(self.f_proj[1], nn.Linear)
            and self.f_proj[1].out_features == self.gate_dim
        )

    def _forward_recompute(
        self,
        hidden_states: torch.Tensor,
        indices: torch.Tensor | None,
        cu_seqlens: torch.LongTensor | None,
        cu_seqlens_cpu: torch.LongTensor | None,
        last_state: dict | None,
        past_key_values: Cache | None,
        use_cache: bool | None,
        batch_size: int,
        q_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor | None, Cache | None]:
        conv_state_q, conv_state_k, conv_state_v = None, None, None
        if last_state is not None and last_state.get("conv_state") is not None:
            conv_state_q, conv_state_k, conv_state_v = last_state["conv_state"]
        recurrent_state = last_state["recurrent_state"] if last_state is not None else None

        o, recurrent_state, conv_state_q, conv_state_k, conv_state_v = KDAConvChunkFunction.apply(
            self.q_proj(hidden_states),
            self.k_proj(hidden_states),
            self.v_proj(hidden_states),
            self.q_conv1d.weight,
            self.q_conv1d.bias,
            self.k_conv1d.weight,
            self.k_conv1d.bias,
            self.v_conv1d.weight,
            self.v_conv1d.bias,
            conv_state_q,
            conv_state_k,
            conv_state_v,
            self.f_proj[0](hidden_states),
            self.f_proj[1].weight,
            self.f_proj[1].bias,
            self.b_proj(hidden_states),
            self.A_log,
            self.dt_bias,
            recurrent_state,
            self.num_heads,
            self.num_v_heads,
            self.head_k_dim,
            self.head_v_dim,
            self.head_k_dim ** -0.5,
            bool(use_cache),
            self.allow_neg_eigval,
            self.safe_gate,
            self.lower_bound,
            self.q_conv1d.activation,
            cu_seqlens,
            cu_seqlens_cpu,
        )
        update_layer_cache(
            self,
            past_key_values,
            recurrent_state=recurrent_state,
            conv_state=(conv_state_q, conv_state_k, conv_state_v),
            offset=q_len,
        )
        o = self._apply_output_norm_proj(o=o, hidden_states=hidden_states)
        o = repad_hidden_states(o, indices, batch_size, q_len)
        return o, None, past_key_values

    def _apply_output_norm_proj(self, o: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            self.recompute_activations
            and torch.is_grad_enabled()
            and o.numel() > 0
            and _is_plain_module(self.o_norm, FusedRMSNormGated)
            and self.o_norm.hidden_size == self.head_v_dim
            and self.o_norm.bias is None
            and _is_plain_module(self.o_proj, nn.Linear)
            and self.o_proj.in_features == self.value_dim
        ):
            if (
                _is_plain_module(self.g_proj, nn.Sequential)
                and len(self.g_proj) == 2
                and _is_plain_module(self.g_proj[0], nn.Linear)
                and _is_plain_module(self.g_proj[1], nn.Linear)
                and self.g_proj[1].out_features == self.value_dim
            ):
                return KDAGateNormLinearFunction.apply(
                    o,
                    self.g_proj[0](hidden_states),
                    self.g_proj[1].weight,
                    self.g_proj[1].bias,
                    self.o_norm.weight,
                    self.o_proj.weight,
                    self.o_proj.bias,
                    self.o_norm.eps,
                    self.o_norm.activation,
                )
            return rms_norm_gated_linear(
                x=o,
                g=rearrange(self.g_proj(hidden_states), "... (h d) -> ... h d", d=self.head_v_dim),
                norm_weight=self.o_norm.weight,
                norm_bias=self.o_norm.bias,
                linear_weight=self.o_proj.weight,
                linear_bias=self.o_proj.bias,
                activation=self.o_norm.activation,
                eps=self.o_norm.eps,
            )
        o = self.o_norm(o, rearrange(self.g_proj(hidden_states), "... (h d) -> ... h d", d=self.head_v_dim))
        o = rearrange(o, "b t h d -> b t (h d)")
        return self.o_proj(o)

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
        recurrent_state = last_state["recurrent_state"] if last_state is not None else None
        if (
            self.recompute_activations
            and torch.is_grad_enabled()
            and hidden_states.numel() > 0
            and self._can_recompute_entry(hidden_states, mode, recurrent_state, cu_seqlens, kwargs)
        ):
            return self._forward_recompute(
                hidden_states=hidden_states,
                indices=indices,
                cu_seqlens=cu_seqlens,
                cu_seqlens_cpu=kwargs.get("cu_seqlens_cpu"),
                last_state=last_state,
                past_key_values=past_key_values,
                use_cache=use_cache,
                batch_size=batch_size,
                q_len=q_len,
            )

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
            q = F.silu(self.q_proj(hidden_states))
            k = F.silu(self.k_proj(hidden_states))
            v = F.silu(self.v_proj(hidden_states))

        g = self.f_proj(hidden_states)
        beta = self.b_proj(hidden_states)

        q, k = (rearrange(x, "... (h d) -> ... h d", d=self.head_k_dim) for x in (q, k))
        # g and v are at value-head dimension (HV); q/k are at qk-head dimension (H).
        g = rearrange(g, "... (h d) -> ... h d", d=self.head_k_dim)
        v = rearrange(v, "... (h d) -> ... h d", d=self.head_v_dim)

        recurrent_state = last_state["recurrent_state"] if last_state is not None else None
        if mode == "chunk":
            o, recurrent_state = chunk_kda(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                initial_state=recurrent_state,
                output_final_state=use_cache,
                use_qk_l2norm_in_kernel=True,
                use_gate_in_kernel=True,
                use_beta_sigmoid_in_kernel=True,
                allow_neg_eigval=self.allow_neg_eigval,
                safe_gate=self.safe_gate,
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
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                initial_state=recurrent_state,
                output_final_state=use_cache,
                use_qk_l2norm_in_kernel=True,
                use_gate_in_kernel=True,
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

        o = self._apply_output_norm_proj(o=o, hidden_states=hidden_states)
        o = repad_hidden_states(o, indices, batch_size, q_len)

        return o, None, past_key_values
