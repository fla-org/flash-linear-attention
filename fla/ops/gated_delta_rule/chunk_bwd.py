# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
import triton

from fla.modules.norm.l2norm import l2norm_bwd
from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_bwd_dhu, chunk_gated_delta_rule_fwd_h
from fla.ops.common.chunk_o import chunk_bwd_dv_local
from fla.ops.common.gate import chunk_gate_cumsum_bwd, fused_beta_sigmoid_bwd
from fla.ops.cp import FLACPContext
from fla.ops.cp.chunk_delta_h import chunk_gated_delta_rule_bwd_dhu_pre_process, expand_h0
from fla.ops.gated_delta_rule.chunk_bwd_h import chunk_gated_delta_rule_bwd_dhu_dv
from fla.ops.gated_delta_rule.chunk_bwd_wy import (
    BK_LIST,
    chunk_gated_delta_rule_bwd_wy_dqkg,
    chunk_gated_delta_rule_bwd_wy_dqkg_fused,
)
from fla.ops.gated_delta_rule.chunk_fwd_wy import chunk_gated_delta_rule_fwd_wy
from fla.utils import IS_NVIDIA, IS_TF32_SUPPORTED


def chunk_gated_delta_rule_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None,
    do: torch.Tensor,
    dht: torch.Tensor | None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    cp_context: FLACPContext | None = None,
    chunk_indices: torch.LongTensor | None = None,
    use_gate_in_kernel: bool = False,
    g_input: torch.Tensor | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    chunk_size: int = 64,
    w: torch.Tensor | None = None,
    v_new: torch.Tensor | None = None,
    h: torch.Tensor | None = None,
    Aqk: torch.Tensor | None = None,
    q_rstd: torch.Tensor | None = None,
    k_rstd: torch.Tensor | None = None,
    beta_raw: torch.Tensor | None = None,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
):
    B, T, H, K = q.shape
    HV = v.shape[2]
    N = B if cu_seqlens is None else max(1, len(cu_seqlens) - 1)
    NT = (
        triton.cdiv(T, chunk_size)
        if cu_seqlens is None
        else (len(chunk_indices) if chunk_indices is not None else triton.cdiv(T, chunk_size) + N)
    )
    num_chunks = B * NT * HV
    use_qk_l2norm = q_rstd is not None and k_rstd is not None

    can_fuse = (
        IS_NVIDIA
        and IS_TF32_SUPPORTED
        and cp_context is None
        and q.dtype in (torch.bfloat16, torch.float16)
        and q.dtype == k.dtype == v.dtype == do.dtype
    )
    # when Aqk is saved from forward, fused bwd_dhu_dv avoids K@Q^T spills and wins across all chunk counts;
    # without Aqk (K <= 64 small shapes or external callers), inline K@Q^T stays faster up to 2048 chunks
    fuse_dhu_dv = (
        can_fuse
        and K <= 128
        and (Aqk is not None or (K <= 64 and num_chunks <= 2048))
    )
    # fusing gate/beta epilogue wins across all chunk counts for K <= 64 and up to 4096 chunks for wider K
    fuse_bwd_epilogue = (
        IS_NVIDIA
        and IS_TF32_SUPPORTED
        and (K <= 64 or num_chunks <= 4096)
    )
    # fusing l2norm_bwd into bwd_wy_dqkg forces BK >= K; K <= 64 has no occupancy penalty, while K=128 wins <= 2048
    fuse_l2norm_bwd = (
        fuse_bwd_epilogue
        and use_qk_l2norm
        and H == HV
        and max(BK_LIST) >= K
        and (K <= 64 or num_chunks <= 2048)
    )

    # w, v_new, and h are the forward intermediates saved when `disable_recompute=True`
    if h is None:
        w, u = chunk_gated_delta_rule_fwd_wy(
            k=k,
            v=v,
            beta=beta,
            A=A,
            g=g,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )

    if cp_context is not None:
        initial_state = expand_h0(initial_state, context=cp_context)

    if h is None:
        h, v_new, _ = chunk_gated_delta_rule_fwd_h(
            k=k,
            w=w,
            u=u,
            g=g,
            initial_state=initial_state,
            output_final_state=False,
            chunk_size=chunk_size,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )

    if fuse_dhu_dv:
        dh, dh0, dv = chunk_gated_delta_rule_bwd_dhu_dv(
            q=q,
            k=k,
            w=w,
            do=do,
            g=g,
            Aqk=Aqk,
            scale=scale,
            h0=initial_state,
            dht=dht,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=chunk_size,
        )
    else:
        dv = chunk_bwd_dv_local(
            q=q,
            k=k,
            do=do,
            g=g,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
        )

        if cp_context is not None:
            dht, initial_state = chunk_gated_delta_rule_bwd_dhu_pre_process(
                q=q,
                k=k,
                w=w,
                do=do,
                dv=dv,
                g=g,
                scale=scale,
                state_v_first=state_v_first,
                cu_seqlens=cu_seqlens,
                dht=dht,
                initial_state=initial_state,
                context=cp_context,
                chunk_size=chunk_size,
            )

        dh, dh0, dv = chunk_gated_delta_rule_bwd_dhu(
            q=q,
            k=k,
            w=w,
            do=do,
            dv=dv,
            g=g,
            h0=initial_state,
            dht=dht,
            scale=scale,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
        )

    if fuse_bwd_epilogue:
        dq, dk, dv, db, dg, dA_log, ddt_bias = chunk_gated_delta_rule_bwd_wy_dqkg_fused(
            q=q,
            k=k,
            v=v,
            v_new=v_new,
            g=g,
            beta=beta,
            A=A,
            h=h,
            do=do,
            dh=dh,
            dv=dv,
            scale=scale,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
            use_gate_in_kernel=use_gate_in_kernel,
            g_input=g_input,
            A_log=A_log,
            dt_bias=dt_bias,
            beta_raw=beta_raw if use_beta_sigmoid_in_kernel else None,
            beta_scale=2.0 if allow_neg_eigval else 1.0,
            q_rstd=q_rstd if fuse_l2norm_bwd else None,
            k_rstd=k_rstd if fuse_l2norm_bwd else None,
        )
        if use_qk_l2norm and not fuse_l2norm_bwd:
            dq = l2norm_bwd(q, q_rstd, dq)
            dk = l2norm_bwd(k, k_rstd, dk)
        return dq, dk, dv, db, dg, dh0, dA_log, ddt_bias

    dq, dk, dv, db, dg = chunk_gated_delta_rule_bwd_wy_dqkg(
        q=q,
        k=k,
        v=v,
        v_new=v_new,
        g=g,
        beta=beta,
        A=A,
        h=h,
        do=do,
        dh=dh,
        dv=dv,
        scale=scale,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
    )
    dg, dA_log, ddt_bias = chunk_gate_cumsum_bwd(
        dg=dg,
        g=g_input,
        A_log=A_log,
        dt_bias=dt_bias,
        chunk_size=chunk_size,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        use_gate=use_gate_in_kernel,
    )
    if use_qk_l2norm:
        dq = l2norm_bwd(q, q_rstd, dq)
        dk = l2norm_bwd(k, k_rstd, dk)
    if use_beta_sigmoid_in_kernel:
        db = fused_beta_sigmoid_bwd(x=beta_raw, dy=db, scale=2.0 if allow_neg_eigval else 1.0)
    return dq, dk, dv, db, dg, dh0, dA_log, ddt_bias
