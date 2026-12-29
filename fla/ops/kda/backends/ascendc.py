# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Opt-in Ascend C KDA adapters backed by a source-built ``fla_npu`` provider."""

from __future__ import annotations

import math
import os
from typing import TYPE_CHECKING

import torch

from fla.backends import AscendCBackend, register
from fla.modules.norm.l2norm import l2norm_bwd, l2norm_fwd
from fla.ops.common.gate import fused_beta_sigmoid, fused_beta_sigmoid_bwd
from fla.ops.kda.chunk import chunk_kda
from fla.ops.kda.fused_recurrent import fused_recurrent_kda_fwd
from fla.ops.utils.index import ensure_cu_seqlens_cpu
from fla.utils import ascendc as ascendc_utils
from fla.utils import autocast_custom_bwd, autocast_custom_fwd, input_guard

if TYPE_CHECKING:
    from fla.ops.cp import FLACPContext

_FLOAT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_LOW_PREC_DTYPES = (torch.bfloat16, torch.float16)
_BF16_FP32_DTYPES = (torch.bfloat16, torch.float32)
_INT_DTYPES = (torch.int32, torch.int64)


def _host_ints(value, fallback=None):
    if value is None:
        return None
    if fallback is not None and not isinstance(fallback, torch.Tensor):
        source = fallback
    elif isinstance(value, torch.Tensor):
        source = ensure_cu_seqlens_cpu(value, fallback)
    else:
        source = fallback if fallback is not None else value
    if hasattr(source, 'detach'):
        detached = source.detach().reshape(-1)
        source = detached.cpu().tolist() if detached.device.type != 'cpu' else detached.tolist()
    flat: list[int] = []
    for item in source:
        if isinstance(item, (list, tuple)):
            flat.extend(int(sub) for sub in item)
        else:
            flat.append(int(item))
    return tuple(flat)


def _promote_fp32(tensor: torch.Tensor | None) -> torch.Tensor | None:
    if tensor is None:
        return None
    return tensor.float() if tensor.dtype != torch.float32 else tensor


def _same_device(device: torch.device, *tensors: torch.Tensor | None) -> bool:
    return all(t is None or t.device == device for t in tensors)


def _is_valid_state_tensor(
    state: torch.Tensor | None,
    hv: int,
    k_dim: int,
    v_dim: int,
    state_v_first: bool,
    *,
    allowed_dtypes: tuple[torch.dtype, ...] = (torch.float32,),
) -> bool:
    if state is None:
        return True
    if state.ndim != 4 or state.dtype not in allowed_dtypes or state.shape[0] <= 0 or state.shape[1] != hv:
        return False
    expected_tail = (v_dim, k_dim) if state_v_first else (k_dim, v_dim)
    return tuple(state.shape[2:]) == expected_tail


class _AscendCChunkKDAFunction(torch.autograd.Function):
    """Atomic forward/backward autograd binding for ``fla_npu`` chunk KDA."""

    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        A_log: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        scale: float,
        initial_state: torch.Tensor | None,
        output_final_state: bool,
        use_qk_l2norm_in_kernel: bool,
        use_gate_in_kernel: bool,
        use_beta_sigmoid_in_kernel: bool,
        allow_neg_eigval: bool,
        state_v_first: bool,
        cu_seqlens: torch.LongTensor | None,
        cu_seqlens_cpu: torch.LongTensor | None,
        safe_gate: bool,
        lower_bound: float | None,
        chunk_size: int,
        disable_recompute: bool,
        return_intermediate_states: bool,
    ):
        from fla_npu.ops.ascendc import chunk_kda_fwd as npu_chunk_kda_fwd

        q_rstd, k_rstd = None, None
        if use_qk_l2norm_in_kernel:
            q, q_rstd = l2norm_fwd(q)
            k, k_rstd = l2norm_fwd(k)

        beta_raw = beta
        if use_beta_sigmoid_in_kernel:
            beta = fused_beta_sigmoid(x=beta_raw, scale=2.0 if allow_neg_eigval else 1.0)

        cu_host = _host_ints(cu_seqlens, cu_seqlens_cpu)
        g_input = g if use_gate_in_kernel else None
        effective_safe_gate = bool(safe_gate) if use_gate_in_kernel else False
        effective_lb = float(lower_bound) if (use_gate_in_kernel and safe_gate) else -5.0

        # Let fla_npu derive canonical chunk_indices from host cu_seqlens and keep
        # saved intermediates in native BNSD layout so backward avoids round-trip transposes.
        outputs = npu_chunk_kda_fwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            chunk_size=chunk_size,
            layout='BSND',
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_host,
            chunk_indices=None,
            safe_gate=effective_safe_gate,
            lower_bound=effective_lb,
            use_gate_in_kernel=use_gate_in_kernel,
            A_log=_promote_fp32(A_log),
            dt_bias=_promote_fp32(dt_bias),
            disable_recompute=disable_recompute,
            return_intermediate_states=return_intermediate_states,
            state_v_first=state_v_first,
            use_exp2=True,
        )
        if len(outputs) != 12:
            raise RuntimeError(f'fla_npu chunk_kda_fwd returned {len(outputs)} values; expected 12')
        o, final_state, g_cumsum, Aqk, Akk, w, u, qg, kg, v_new, h, init_state_out = outputs

        if return_intermediate_states:
            return o.type_as(q), final_state, h

        ctx.save_for_backward(
            q,
            q_rstd,
            k,
            k_rstd,
            v,
            g_cumsum,
            g_input,
            beta_raw,
            beta,
            A_log,
            dt_bias,
            Aqk,
            Akk,
            w,
            u,
            qg,
            kg,
            v_new,
            h,
            init_state_out,
        )
        ctx.cu_host = cu_host
        ctx.scale = scale
        ctx.chunk_size = chunk_size
        ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
        ctx.use_gate_in_kernel = use_gate_in_kernel
        ctx.use_beta_sigmoid_in_kernel = use_beta_sigmoid_in_kernel
        ctx.allow_neg_eigval = allow_neg_eigval
        ctx.effective_safe_gate = effective_safe_gate
        ctx.effective_lb = effective_lb
        ctx.disable_recompute = disable_recompute
        ctx.state_v_first = state_v_first
        ctx.g_dtype = g.dtype
        return o.type_as(q), final_state

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx, do: torch.Tensor, dht: torch.Tensor):
        from fla_npu.ops.ascendc import chunk_kda_bwd as npu_chunk_kda_bwd

        (
            q,
            q_rstd,
            k,
            k_rstd,
            v,
            g_cumsum,
            g_input,
            beta_raw,
            beta,
            A_log,
            dt_bias,
            Aqk,
            Akk,
            w,
            _u,
            qg,
            kg,
            v_new,
            h,
            initial_state,
        ) = ctx.saved_tensors

        dq, dk, dv, db, dg, dh0, dA, dbias = npu_chunk_kda_bwd(
            q=q,
            k=k,
            v=v,
            beta=beta,
            gk=g_cumsum,
            Aqk=Aqk,
            Akk=Akk,
            w=w,
            qg=qg,
            kg=kg,
            v_new=v_new,
            h=h,
            d_o=do,
            scale=ctx.scale,
            raw_g=g_input if ctx.use_gate_in_kernel else None,
            A_log=_promote_fp32(A_log),
            dt_bias=_promote_fp32(dt_bias),
            initial_state=initial_state,
            dht=dht,
            cu_seqlens=ctx.cu_host,
            chunk_indices=None,
            chunk_size=ctx.chunk_size,
            safe_gate=ctx.effective_safe_gate,
            lower_bound=ctx.effective_lb,
            use_gate_in_kernel=ctx.use_gate_in_kernel,
            disable_recompute=ctx.disable_recompute,
            use_exp2=True,
            state_v_first=ctx.state_v_first,
            layout='BSND',
            use_beta_sigmoid_in_kernel=False,
            allow_neg_eigval=False,
        )
        if q_rstd is not None and k_rstd is not None:
            dq = l2norm_bwd(q, q_rstd, dq)
            dk = l2norm_bwd(k, k_rstd, dk)
        if ctx.use_beta_sigmoid_in_kernel:
            db = fused_beta_sigmoid_bwd(x=beta_raw, dy=db, scale=2.0 if ctx.allow_neg_eigval else 1.0)
        return (
            dq.to(q),
            dk.to(k),
            dv.to(v),
            dg.to(ctx.g_dtype),
            db.to(beta_raw),
            dA,
            dbias,
            None,
            dh0,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


@register(chunk_kda)
class AscendCKDABackend(AscendCBackend):
    """Opt-in Ascend C backend for public ``chunk_kda`` with atomic fwd/bwd selection."""

    env_var = 'FLA_KDA_ASCENDC'

    def chunk_kda_verifier(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float | None = None,
        initial_state: torch.Tensor | None = None,
        output_final_state: bool = False,
        use_qk_l2norm_in_kernel: bool = False,
        use_gate_in_kernel: bool = False,
        use_beta_sigmoid_in_kernel: bool = False,
        allow_neg_eigval: bool = False,
        safe_gate: bool = False,
        lower_bound: float | None = None,
        disable_recompute: bool = False,
        return_intermediate_states: bool = False,
        state_v_first: bool = False,
        cu_seqlens: torch.LongTensor | None = None,
        cu_seqlens_cpu: torch.LongTensor | None = None,
        cp_context: FLACPContext | None = None,
        use_graph: bool = False,
        max_num_seqs: int | None = None,
        **kwargs,
    ) -> tuple[bool, str | None]:
        if 'transpose_state_layout' in kwargs:
            return False, 'AscendC KDA defers deprecated transpose_state_layout to default chunk_kda'
        if return_intermediate_states and (torch.is_grad_enabled() or disable_recompute):
            return False, 'AscendC KDA defers invalid return_intermediate_states combinations to chunk_kda'
        if allow_neg_eigval and not use_beta_sigmoid_in_kernel:
            return False, 'allow_neg_eigval=True requires use_beta_sigmoid_in_kernel=True'
        if ascendc_utils.get_npu_arch(q.device) != 'arch22':
            return False, f'AscendC KDA currently supports Ascend A2/A3 (910B/910C/910_93) only, got {q.device}'
        if cp_context is not None:
            return False, 'AscendC KDA defers CP orchestration to staged dispatch'
        if use_graph:
            return False, 'AscendC KDA requires host chunk metadata and is not graph-capturable'
        if (
            cu_seqlens is not None
            and torch.is_inference_mode_enabled()
            and os.environ.get('FLA_INTRACARD_CP', '0') != '0'
        ):
            return False, 'AscendC KDA defers intra-card CP to staged dispatch'

        A_log = kwargs.get('A_log') if use_gate_in_kernel else None
        dt_bias = kwargs.get('dt_bias') if use_gate_in_kernel else None
        chunk_size = kwargs.get('chunk_size', 64)

        if not _same_device(q.device, k, v, g, beta, initial_state, A_log, dt_bias):
            return False, 'AscendC KDA requires all non-metadata tensors on q.device'
        if q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or g.ndim != 4 or beta.ndim != 3:
            return False, 'AscendC KDA requires 4D BSND q/k/v/g and 3D beta'

        batch, seqlen, hk, k_dim = q.shape
        hv, v_dim = v.shape[2], v.shape[3]
        if (
            tuple(k.shape) != (batch, seqlen, hk, k_dim)
            or tuple(v.shape[:2]) != (batch, seqlen)
            or tuple(g.shape) != (batch, seqlen, hv, k_dim)
            or tuple(beta.shape) != (batch, seqlen, hv)
        ):
            return False, 'AscendC KDA input shapes must match BSND contract'
        if min(batch, seqlen, hk, hv, k_dim, v_dim) <= 0:
            return False, 'AscendC KDA requires positive batch, sequence, head, and feature dimensions'
        if hv < hk or hv % hk != 0 or hk > 128 or hv > 128:
            return False, f'AscendC KDA requires HV % HK == 0 and HK/HV <= 128, got HK={hk}, HV={hv}'
        if cu_seqlens is not None:
            if cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2 or cu_seqlens.dtype not in _INT_DTYPES:
                return False, 'AscendC KDA requires 1D int32/int64 cu_seqlens with at least 2 entries'
            if batch != 1:
                return False, f'AscendC KDA varlen requires B=1, got B={batch}'
        num_seqs = batch if cu_seqlens is None else int(cu_seqlens.shape[0]) - 1

        if scale is not None and not math.isfinite(float(scale)):
            return False, 'AscendC KDA requires finite scale'
        if lower_bound is not None and not math.isfinite(float(lower_bound)):
            return False, 'AscendC KDA requires finite lower_bound'
        if A_log is not None and (A_log.ndim != 1 or A_log.shape[0] != hv):
            return False, f'AscendC KDA expects 1D A_log of length {hv}'
        if dt_bias is not None and tuple(dt_bias.shape) != (hv * k_dim,):
            return False, f'AscendC KDA expects 1D dt_bias of shape [{hv * k_dim}]'
        if not _is_valid_state_tensor(initial_state, hv, k_dim, v_dim, state_v_first):
            return False, 'AscendC KDA requires FP32 4D initial_state matching [N, HV, K/V, V/K]'
        if initial_state is not None and initial_state.shape[0] != num_seqs:
            return False, f'AscendC KDA expects initial_state batch {num_seqs}, got {initial_state.shape[0]}'

        if chunk_size not in (32, 64):
            return False, f'AscendC KDA on A2/A3 supports chunk_size 32 or 64, got {chunk_size}'
        if q.dtype != k.dtype or q.dtype != v.dtype:
            return False, 'AscendC KDA requires q, k, and v to share the same dtype'
        if chunk_size == 32:
            # fla_npu C32 backward (KdaFused32) accepts only FP16/BF16 q/k/v and {v.dtype, FP32} beta/raw_g.
            if q.dtype not in _LOW_PREC_DTYPES:
                return False, f'AscendC KDA C32 on A2/A3 requires FP16/BF16 q/k/v, got {q.dtype}'
            if beta.dtype not in (v.dtype, torch.float32):
                return False, f'AscendC KDA C32 requires beta in ({v.dtype}, float32), got {beta.dtype}'
            if use_gate_in_kernel and g.dtype not in (v.dtype, torch.float32):
                return False, f'AscendC KDA C32 requires raw g in ({v.dtype}, float32), got {g.dtype}'
            if not use_gate_in_kernel and g.dtype not in _FLOAT_DTYPES:
                return False, f'AscendC KDA C32 requires FP16/BF16/FP32 g, got {g.dtype}'
        else:
            if q.dtype not in _FLOAT_DTYPES or beta.dtype not in _FLOAT_DTYPES or g.dtype not in _FLOAT_DTYPES:
                return False, (
                    f'AscendC KDA on A2/A3 requires FP16/BF16/FP32 inputs, '
                    f'got q={q.dtype}, beta={beta.dtype}, g={g.dtype}'
                )

        is_kv256 = k_dim == 256 and v_dim == 256
        if not (is_kv256 or (1 <= k_dim <= 128 and 1 <= v_dim <= 128)):
            return False, f'AscendC KDA on A2/A3 supports 1<=K,V<=128 or K=V=256, got K={k_dim}, V={v_dim}'
        if is_kv256:
            if hv != hk:
                return False, f'AscendC KDA KV256 on A2/A3 requires equal heads, got HK={hk}, HV={hv}'
            if chunk_size == 64 and not disable_recompute and use_gate_in_kernel and not safe_gate:
                return False, 'AscendC KDA KV256 C64 recompute with raw gate requires safe_gate=True'
            if chunk_size == 64 and state_v_first and not disable_recompute:
                return False, 'AscendC KDA KV256 C64 recompute requires state_v_first=False'

        # FLA selects bounded-sigmoid gate by `lower_bound is not None`, while fla_npu couples it to `safe_gate`.
        if use_gate_in_kernel:
            if bool(safe_gate) != (lower_bound is not None):
                return False, 'AscendC KDA requires safe_gate=True iff lower_bound is provided when use_gate_in_kernel=True'
            if safe_gate:
                lb = float(lower_bound)
                if not (-5.0 <= lb < 0.0):
                    return False, f'AscendC KDA safe_gate requires -5 <= lower_bound < 0, got {lb}'

        ok, reason = ascendc_utils.has_fla_npu_entrypoint('fla_npu.ops.ascendc', 'chunk_kda_fwd')
        if not ok:
            return False, reason
        if torch.is_grad_enabled():
            ok, reason = ascendc_utils.has_fla_npu_entrypoint('fla_npu.ops.ascendc', 'chunk_kda_bwd')
            if not ok:
                return False, reason
        return True, None

    def chunk_kda(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float | None = None,
        initial_state: torch.Tensor | None = None,
        output_final_state: bool = False,
        use_qk_l2norm_in_kernel: bool = False,
        use_gate_in_kernel: bool = False,
        use_beta_sigmoid_in_kernel: bool = False,
        allow_neg_eigval: bool = False,
        safe_gate: bool = False,
        lower_bound: float | None = None,
        disable_recompute: bool = False,
        return_intermediate_states: bool = False,
        state_v_first: bool = False,
        cu_seqlens: torch.LongTensor | None = None,
        cu_seqlens_cpu: torch.LongTensor | None = None,
        cp_context: FLACPContext | None = None,
        use_graph: bool = False,
        max_num_seqs: int | None = None,
        **kwargs,
    ):
        A_log = kwargs.get('A_log') if use_gate_in_kernel else None
        dt_bias = kwargs.get('dt_bias') if use_gate_in_kernel else None
        chunk_size = kwargs.get('chunk_size', 64)
        if scale is None:
            scale = q.shape[-1] ** -0.5
        return _AscendCChunkKDAFunction.apply(
            q,
            k,
            v,
            g,
            beta,
            A_log,
            dt_bias,
            scale,
            initial_state,
            output_final_state,
            use_qk_l2norm_in_kernel,
            use_gate_in_kernel,
            use_beta_sigmoid_in_kernel,
            allow_neg_eigval,
            state_v_first,
            cu_seqlens,
            cu_seqlens_cpu,
            safe_gate,
            lower_bound,
            chunk_size,
            disable_recompute,
            return_intermediate_states,
        )


def _fused_recurrent_kda_fwd_verifier(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    scale: float | None = None,
    output_final_state: bool = False,
    inplace_final_state: bool = True,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    ssm_state_indices: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    use_gate_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    lower_bound: float | None = None,
    out: torch.Tensor | None = None,
    **kwargs,
) -> tuple[bool, str | None]:
    if ascendc_utils.get_npu_arch(q.device) != 'arch22':
        return False, f'AscendC recurrent KDA currently supports Ascend A2/A3 (910B/910C/910_93) only, got {q.device}'
    if not _same_device(
        q.device,
        k,
        v,
        g,
        beta,
        A_log,
        dt_bias,
        initial_state,
        cu_seqlens,
        ssm_state_indices,
        num_accepted_tokens,
        out,
    ):
        return False, 'AscendC recurrent KDA requires all tensors on q.device'
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or g.ndim != 4:
        return False, 'AscendC recurrent KDA requires 4D BSND q/k/v/g tensors'
    if beta.ndim != 3:
        return False, f'AscendC recurrent KDA requires 3D scalar-per-head beta, got {beta.ndim}D'

    batch, seqlen, hk, k_dim = q.shape
    hv, v_dim = v.shape[2], v.shape[3]
    if (
        tuple(k.shape) != (batch, seqlen, hk, k_dim)
        or tuple(v.shape) != (batch, seqlen, hv, v_dim)
        or tuple(g.shape) != (batch, seqlen, hv, k_dim)
        or tuple(beta.shape) != (batch, seqlen, hv)
    ):
        return False, 'AscendC recurrent KDA input shapes must match BSND contract'
    if min(batch, seqlen, hk, hv, k_dim, v_dim) <= 0:
        return False, 'AscendC recurrent KDA requires positive tensor dimensions'
    if hv < hk or hv % hk != 0 or hk > 256 or hv > 256:
        return False, f'AscendC recurrent KDA requires HV % HK == 0 and H/HV <= 256, got HK={hk}, HV={hv}'
    if inplace_final_state and initial_state is None:
        return False, 'inplace_final_state=True requires initial_state'
    if allow_neg_eigval and not use_beta_sigmoid_in_kernel:
        return False, 'allow_neg_eigval=True requires use_beta_sigmoid_in_kernel=True'
    if not use_gate_in_kernel and (A_log is not None or dt_bias is not None):
        return False, 'A_log and dt_bias require use_gate_in_kernel=True'
    if scale is not None and not math.isfinite(float(scale)):
        return False, 'AscendC recurrent KDA requires finite scale'
    if use_gate_in_kernel and lower_bound is not None:
        lb = float(lower_bound)
        if not (math.isfinite(lb) and -5.0 <= lb < 0.0):
            return False, f'AscendC recurrent KDA safe_gate requires -5 <= lower_bound < 0, got {lb}'
    if A_log is not None and not ((A_log.ndim == 1 and A_log.shape[0] == hv) or (A_log.ndim == 0 and hv == 1)):
        return False, f'AscendC recurrent KDA expects A_log of shape [{hv}]'
    if dt_bias is not None and not (
        (dt_bias.ndim == 1 and dt_bias.shape[0] == hv * k_dim)
        or (dt_bias.ndim == 2 and tuple(dt_bias.shape) == (hv, k_dim))
    ):
        return False, f'AscendC recurrent KDA expects dt_bias of shape [{hv * k_dim}] or [{hv}, {k_dim}]'

    if q.dtype != k.dtype or q.dtype != v.dtype:
        return False, 'AscendC recurrent KDA requires q, k, and v to share the same dtype'
    if g.dtype not in _FLOAT_DTYPES or beta.dtype not in _FLOAT_DTYPES:
        return False, f'AscendC recurrent KDA requires FP16/BF16/FP32 g and beta, got g={g.dtype}, beta={beta.dtype}'

    if not (1 <= k_dim <= 128 and 1 <= v_dim <= 256):
        return False, f'AscendC recurrent KDA on A2/A3 supports 1<=K<=128 and 1<=V<=256, got K={k_dim}, V={v_dim}'
    if q.dtype not in _FLOAT_DTYPES:
        return False, f'AscendC recurrent KDA on A2/A3 requires FP16/BF16/FP32 q/k/v, got {q.dtype}'

    if cu_seqlens is not None:
        if cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2 or cu_seqlens.dtype not in _INT_DTYPES:
            return False, 'AscendC recurrent KDA requires 1D int32/int64 cu_seqlens with at least 2 entries'
        if batch != 1:
            return False, f'AscendC recurrent KDA varlen requires B=1, got B={batch}'
    num_seqs = batch if cu_seqlens is None else int(cu_seqlens.numel()) - 1

    state_dtypes = _BF16_FP32_DTYPES if inplace_final_state else _FLOAT_DTYPES
    if not _is_valid_state_tensor(initial_state, hv, k_dim, v_dim, state_v_first, allowed_dtypes=state_dtypes):
        return False, 'AscendC recurrent KDA requires valid 4D initial_state matching [N, HV, K/V, V/K]'
    if initial_state is not None and not initial_state.is_contiguous():
        return False, 'AscendC recurrent KDA requires contiguous initial_state'
    if initial_state is not None and ssm_state_indices is None and initial_state.shape[0] != num_seqs:
        return False, f'AscendC recurrent KDA expects initial_state batch {num_seqs}, got {initial_state.shape[0]}'

    if ssm_state_indices is not None:
        if initial_state is None:
            return False, 'AscendC recurrent KDA requires initial_state when ssm_state_indices is provided'
        if ssm_state_indices.dtype not in _INT_DTYPES:
            return False, f'AscendC recurrent KDA requires int32/int64 ssm_state_indices, got {ssm_state_indices.dtype}'
        total_tokens = batch * seqlen
        packed_1d = ssm_state_indices.ndim == 1 and ssm_state_indices.shape[0] >= total_tokens
        speculative_2d = (
            ssm_state_indices.ndim == 2
            and ssm_state_indices.shape[0] == num_seqs
            and ssm_state_indices.shape[1] > 0
        )
        if not (packed_1d or speculative_2d):
            return False, 'AscendC recurrent KDA requires ssm_state_indices shaped [T] or [N, max_step]'
        if speculative_2d and cu_seqlens is None and inplace_final_state and ssm_state_indices.shape[1] < seqlen:
            return False, 'AscendC recurrent KDA dense 2D ssm_state_indices width must be >= T'

    if num_accepted_tokens is not None:
        if ssm_state_indices is None:
            return False, 'num_accepted_tokens requires ssm_state_indices'
        if (
            num_accepted_tokens.ndim != 1
            or num_accepted_tokens.shape[0] != num_seqs
            or num_accepted_tokens.dtype not in _INT_DTYPES
        ):
            return False, f'AscendC recurrent KDA expects 1D int32/int64 num_accepted_tokens of length {num_seqs}'

    if out is not None and (tuple(out.shape) != tuple(v.shape) or out.dtype != v.dtype or not out.is_contiguous()):
        return False, 'AscendC recurrent KDA requires contiguous out matching v shape and dtype'
    return ascendc_utils.has_fla_npu_entrypoint('fla_npu.ops.ascendc', 'recurrent_kda')


@register(
    fused_recurrent_kda_fwd,
    backend=AscendCBackend,
    verifier=_fused_recurrent_kda_fwd_verifier,
    env_var='FLA_KDA_ASCENDC',
)
def _fused_recurrent_kda_fwd_ascendc(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    scale: float | None = None,
    output_final_state: bool = False,
    inplace_final_state: bool = True,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    ssm_state_indices: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    use_gate_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    lower_bound: float | None = None,
    out: torch.Tensor | None = None,
    **kwargs,
):
    from fla_npu.ops.ascendc import recurrent_kda as npu_recurrent_kda

    batch, _, _, key_dim = k.shape
    hv, value_dim = v.shape[2], v.shape[3]
    num_seqs = batch if cu_seqlens is None else len(cu_seqlens) - 1
    if scale is None:
        scale = float(key_dim) ** -0.5

    if initial_state is None:
        state_shape = (num_seqs, hv, value_dim, key_dim) if state_v_first else (num_seqs, hv, key_dim, value_dim)
        init_state = torch.zeros(state_shape, dtype=torch.float32, device=q.device)
    elif not inplace_final_state and initial_state.dtype != torch.float32:
        init_state = initial_state.to(torch.float32)
    else:
        init_state = initial_state

    if A_log is not None and A_log.ndim == 0 and hv == 1:
        A_log = A_log.reshape(1)
    if ssm_state_indices is not None and not ssm_state_indices.is_contiguous():
        ssm_state_indices = ssm_state_indices.contiguous()
    out_buf = out if out is not None else (torch.zeros_like(v) if cu_seqlens is not None else None)

    attn_out, final_state = npu_recurrent_kda(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=init_state,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=ssm_state_indices,
        A_log=_promote_fp32(A_log),
        dt_bias=_promote_fp32(dt_bias),
        num_accepted_tokens=num_accepted_tokens,
        layout='BSND',
        scale=scale,
        output_final_state=bool(output_final_state),
        inplace_final_state=bool(inplace_final_state),
        use_qk_l2norm_in_kernel=bool(use_qk_l2norm_in_kernel),
        use_gate_in_kernel=bool(use_gate_in_kernel),
        use_beta_sigmoid_in_kernel=bool(use_beta_sigmoid_in_kernel),
        allow_neg_eigval=bool(allow_neg_eigval),
        safe_gate=bool(use_gate_in_kernel and lower_bound is not None),
        lower_bound=lower_bound,
        state_v_first=bool(state_v_first),
        out=out_buf,
    )
    if inplace_final_state:
        final_state = initial_state
    elif not output_final_state:
        final_state = None
    return attn_out, final_state
