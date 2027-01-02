# Copyright (c) 2023-2027, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import warnings
from inspect import unwrap

import torch

from fla.backends import TritonAscendBackend, register
from fla.ops.cp import FLACPContext
from fla.ops.cp.chunk_delta_h import (
    chunk_gated_delta_rule_bwd_dhu_pre_process,
    chunk_gated_delta_rule_fwd_h_pre_process,
    compress_h0,
    expand_h0,
)
from fla.ops.generalized_delta_rule.dplr.backends.triton_ascend.chunk_A_bwd import chunk_dplr_bwd_dqk_intra_npu
from fla.ops.generalized_delta_rule.dplr.backends.triton_ascend.chunk_A_fwd import chunk_dplr_fwd_intra_npu
from fla.ops.generalized_delta_rule.dplr.backends.triton_ascend.chunk_h_fwd import chunk_dplr_fwd_h_npu
from fla.ops.generalized_delta_rule.dplr.backends.triton_ascend.chunk_o_bwd import chunk_dplr_bwd_dv_npu, chunk_dplr_bwd_o_npu
from fla.ops.generalized_delta_rule.dplr.backends.triton_ascend.wy_fast_bwd import chunk_dplr_bwd_wy_npu
from fla.ops.generalized_delta_rule.dplr.chunk import chunk_dplr_delta_rule, gate_bound_is_safe
from fla.ops.generalized_delta_rule.dplr.chunk_A_bwd import chunk_dplr_bwd_dqk_intra
from fla.ops.generalized_delta_rule.dplr.chunk_h_bwd import chunk_dplr_bwd_dhu
from fla.ops.generalized_delta_rule.dplr.chunk_o_bwd import chunk_dplr_bwd_dAu
from fla.ops.generalized_delta_rule.dplr.chunk_o_fwd import chunk_dplr_fwd_o
from fla.ops.generalized_delta_rule.dplr.wy_fast_fwd import prepare_wy_repr_fwd
from fla.ops.rwkv6.chunk import chunk_rwkv6_fwd_cumsum
from fla.ops.utils import prepare_chunk_indices
from fla.ops.utils.constant import RCP_LN2
from fla.utils import IS_ASCEND_950, TRITON_ABOVE_3_4_0, autocast_custom_bwd, autocast_custom_fwd, input_guard

# The non-safe gate uses the generic backward kernel without a second backend lookup.
_bwd_dqk_intra = unwrap(chunk_dplr_bwd_dqk_intra)


def _prepare_chunk(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    gk: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    output_final_state: bool,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 16,
    safe_gate: bool = False,
    chunk_indices: torch.LongTensor | None = None,
    save_intermediates: bool = True,
    cp_context: FLACPContext | None = None,
):
    gi, ge = chunk_rwkv6_fwd_cumsum(
        gk,
        chunk_size,
        scale=RCP_LN2,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )

    A_ab, A_qk, A_ak, A_qb, qg, kg, ag, bg = chunk_dplr_fwd_intra_npu(
        q=q,
        k=k,
        a=a,
        b=b,
        gi=gi,
        ge=ge,
        scale=scale,
        cu_seqlens=cu_seqlens,
        safe_gate=safe_gate,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
    )

    w, u, A_ab_inv = prepare_wy_repr_fwd(
        ag=ag,
        A_ab=A_ab,
        A_ak=A_ak,
        v=v,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
        safe_gate=safe_gate,
    )
    del A_ab
    if not save_intermediates:
        del A_ak, ag, A_ab_inv

    if cp_context is not None:
        initial_state = chunk_gated_delta_rule_fwd_h_pre_process(
            k=kg,
            w=w,
            u=u,
            gk=gi,
            bg=bg,
            v=v,
            cu_seqlens=cu_seqlens,
            initial_state=initial_state,
            context=cp_context,
            chunk_size=chunk_size,
        )

    h, v_new, final_state = chunk_dplr_fwd_h_npu(
        kg=kg,
        bg=bg,
        v=v,
        w=w,
        u=u,
        gk=gi,
        initial_state=initial_state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
    )
    if cp_context is not None:
        initial_state = compress_h0(initial_state, context=cp_context)

    outputs = (A_qk, A_qb, qg, h, v_new)
    saved = (gi, ge, A_ak, kg, ag, bg, w, A_ab_inv) if save_intermediates else ()
    return final_state, initial_state, outputs, saved


class ChunkDPLRDeltaRuleFunctionNPU(torch.autograd.Function):

    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        gk: torch.Tensor,
        scale: float,
        initial_state: torch.Tensor,
        output_final_state: bool,
        cu_seqlens: torch.LongTensor | None = None,
        cu_seqlens_cpu: torch.LongTensor | None = None,
        safe_gate: bool = False,
        lower_bound: float | None = None,
        chunk_size: int | None = None,
        disable_recompute: bool = False,
        cp_context: FLACPContext | None = None,
    ):
        if chunk_size is None:
            if TRITON_ABOVE_3_4_0 and lower_bound is not None and gate_bound_is_safe(lower_bound, 64):
                chunk_size = 64
            else:
                chunk_size = 16
        elif not TRITON_ABOVE_3_4_0:
            # Avoid Triton Compiler error
            warnings.warn(
                "Set chunk_size to 16, to avoid Triton compiler error. "
                f"original chunk_size {chunk_size}",
                category=RuntimeWarning,
                stacklevel=2,
            )
            chunk_size = 16
        if not safe_gate and lower_bound is not None and gate_bound_is_safe(lower_bound, chunk_size):
            # the caller-asserted gate bound licenses the same centered
            # tensor-core scheme as safe_gate=True
            safe_gate = True
        chunk_indices = None
        if cu_seqlens is not None:
            chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)

        # retain the CP boundary states for backward recomputation
        final_state, initial_state, outputs, saved = _prepare_chunk(
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            gk=gk,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            safe_gate=safe_gate,
            chunk_indices=chunk_indices,
            save_intermediates=disable_recompute,
            cp_context=cp_context,
        )

        A_qk, A_qb, qg, h, v_new = outputs
        if disable_recompute:
            ctx.save_for_backward(q, k, v, a, b, gk, initial_state, *outputs, *saved)
        else:
            ctx.save_for_backward(q, k, v, a, b, gk, initial_state)

        o = chunk_dplr_fwd_o(
            qg=qg,
            v=v,
            v_new=v_new,
            A_qk=A_qk,
            A_qb=A_qb,
            h=h,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
        )

        ctx.cu_seqlens = cu_seqlens
        ctx.scale = scale
        ctx.chunk_size = chunk_size
        ctx.chunk_indices = chunk_indices
        ctx.safe_gate = safe_gate
        ctx.disable_recompute = disable_recompute
        ctx.cp_context = cp_context
        return o.to(q.dtype), final_state

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(
        ctx,
        do: torch.Tensor,
        dht: torch.Tensor,
    ):
        q, k, v, a, b, gk, initial_state, *cache = ctx.saved_tensors
        chunk_size = ctx.chunk_size
        cu_seqlens = ctx.cu_seqlens
        scale = ctx.scale
        cp_context = ctx.cp_context

        # restore each part's boundary state to its original local sequence before recomputation
        if cp_context is not None:
            initial_state = expand_h0(initial_state, context=cp_context)

        if not ctx.disable_recompute:
            # CP boundary states are already expanded. Do not repeat the forward collective.
            _, _, outputs, saved = _prepare_chunk(
                q=q,
                k=k,
                v=v,
                a=a,
                b=b,
                gk=gk,
                scale=scale,
                initial_state=initial_state,
                output_final_state=False,
                cu_seqlens=cu_seqlens,
                chunk_size=chunk_size,
                safe_gate=ctx.safe_gate,
                chunk_indices=ctx.chunk_indices,
            )
            cache = (*outputs, *saved)
            del outputs, saved
        A_qk, A_qb, qg, h, v_new, gi, ge, A_ak, kg, ag, bg, w, A_ab_inv = cache
        del cache

        dv_new_intra, dA_qk, dA_qb = chunk_dplr_bwd_dAu(
            v=v,
            v_new=v_new,
            do=do,
            A_qb=A_qb,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=ctx.chunk_indices,
        )
        del A_qb

        if cp_context is not None:
            dht, initial_state = chunk_gated_delta_rule_bwd_dhu_pre_process(
                q=qg,
                k=kg,
                w=w,
                do=do,
                dv=dv_new_intra,
                gk=gi,
                bg=bg,
                scale=1.0,
                cu_seqlens=cu_seqlens,
                dht=dht,
                initial_state=initial_state,
                context=cp_context,
                chunk_size=chunk_size,
            )

        dh, dh0, dv_new = chunk_dplr_bwd_dhu(
            qg=qg,
            bg=bg,
            w=w,
            gk=gi,
            h0=initial_state,
            dht=dht,
            do=do,
            dv=dv_new_intra,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=ctx.chunk_indices,
        )
        del qg, dv_new_intra

        dv = chunk_dplr_bwd_dv_npu(
            A_qk=A_qk,
            kg=kg,
            do=do,
            dh=dh,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=ctx.chunk_indices,
        )
        del A_qk

        dqg, dkg, dw, dbg, dgk_last = chunk_dplr_bwd_o_npu(
            k=kg,
            b=bg,
            v=v,
            v_new=v_new,
            do=do,
            h=h,
            dh=dh,
            dv=dv_new,
            w=w,
            gk=gi,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            scale=scale,
            chunk_indices=ctx.chunk_indices,
        )
        del v_new, h, dh, w, kg, bg

        dA_ab, dA_ak, dv, dag = chunk_dplr_bwd_wy_npu(
            A_ab_inv=A_ab_inv,
            A_ak=A_ak,
            v=v,
            ag=ag,
            dw=dw,
            du=dv_new,
            dv0=dv,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=ctx.chunk_indices,
        )
        del A_ak, A_ab_inv, ag, dw, dv_new

        bwd_dqk_intra = chunk_dplr_bwd_dqk_intra_npu if ctx.safe_gate else _bwd_dqk_intra
        dq, dk, da, db, dgk = bwd_dqk_intra(
            q=q,
            k=k,
            a=a,
            b=b,
            gi=gi,
            ge=ge,
            dAqk=dA_qk,
            dAqb=dA_qb,
            dAak=dA_ak,
            dAab=dA_ab,
            dgk_last=dgk_last,
            dqg=dqg,
            dkg=dkg,
            dag=dag,
            dbg=dbg,
            chunk_size=chunk_size,
            scale=scale,
            cu_seqlens=cu_seqlens,
            safe_gate=ctx.safe_gate,
            chunk_indices=ctx.chunk_indices,
        )
        del gi, ge, dA_qk, dA_qb, dA_ak, dA_ab, dgk_last, dqg, dkg, dag, dbg

        return (
            dq.to(q), dk.to(k), dv.to(v), da.to(a), db.to(b), dgk.to(gk),
            None, dh0, None, None, None, None, None, None, None, None,
        )


def chunk_dplr_delta_rule_verifier(q: torch.Tensor, *args, **kwargs) -> tuple[bool, str | None]:
    if not IS_ASCEND_950 or q.device.type != 'npu':
        return False, 'requires Ascend 950'
    return True, None


@register(chunk_dplr_delta_rule, backend=TritonAscendBackend, verifier=chunk_dplr_delta_rule_verifier)
def chunk_dplr_delta_rule_npu(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    gk: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
    safe_gate: bool = False,
    chunk_size: int | None = None,
    disable_recompute: bool = False,
    cp_context: FLACPContext | None = None,
    lower_bound: float | None = None,
    **kwargs,
):
    if q.dtype == torch.float32:
        warnings.warn(
            """ChunkDeltaRuleFunction does not support float32 on some platforms. Please use bfloat16/float16.
            If you want to use float32, please solve the issue by yourself.""",
            category=RuntimeWarning,
            stacklevel=2,
        )
    if 'head_first' in kwargs:
        raise DeprecationWarning(
            "head_first has been removed. Inputs must be in `[B, T, H, ...]` format.",
        )
    if lower_bound is not None and lower_bound >= 0:
        raise ValueError(f"`lower_bound` must be negative (gk is a log-decay < 0), got {lower_bound}.")
    if cp_context is not None:
        assert initial_state is None, "Initial state is not supported for CP"
        assert output_final_state is False, "Output final state is not supported for CP"
        assert cp_context.cu_seqlens is not None, "cu_seqlens is required for CP"
        cu_seqlens = cp_context.cu_seqlens
        if cp_context.cu_seqlens_cpu is not None:
            cu_seqlens_cpu = cp_context.cu_seqlens_cpu
    if cu_seqlens is not None:
        if q.shape[0] != 1:
            raise ValueError(
                f"The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`."
                f"Please flatten variable-length inputs before processing.",
            )
        if initial_state is not None and initial_state.shape[0] != len(cu_seqlens) - 1:
            raise ValueError(
                f"The number of initial states is expected to be equal to the number of input sequences, "
                f"i.e., {len(cu_seqlens) - 1} rather than {initial_state.shape[0]}.",
            )
    scale = k.shape[-1] ** -0.5 if scale is None else scale
    o, final_state = ChunkDPLRDeltaRuleFunctionNPU.apply(
        q,
        k,
        v,
        a,
        b,
        gk,
        scale,
        initial_state,
        output_final_state,
        cu_seqlens,
        cu_seqlens_cpu,
        safe_gate,
        lower_bound,
        chunk_size,
        disable_recompute,
        cp_context,
    )
    return o, final_state
