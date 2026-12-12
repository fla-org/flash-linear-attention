# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Asymmetric WY backward adapted for triton-ascend on Ascend NPU."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from fla.backends import TritonAscendBackend, register
from fla.ops.common.backends.triton_ascend.chunk_delta_h import need_kv_dma_mask, time_axis_needs_mask
from fla.ops.gated_delta_rule.backends.triton_ascend import chunk_bwd_wy, chunk_fwd_wy
from fla.ops.precond_gated_delta_rule.chunk_precond_wy_bwd import prepare_precond_wy_repr_bwd
from fla.ops.utils import prepare_chunk_indices
from fla.ops.utils.triton_ascend.addressing import clamp_token_rows
from fla.utils import ascend_compile_kwargs, input_guard, is_ascend_950

# Extra k_precond / dk_precond tiles vs the symmetric GDN finalize_k.
PRECOND_BWD_K_MEM_MULT = chunk_bwd_wy.PREPARE_BWD_K_MEM_MULT + 1.0


@triton.heuristics({
    "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
})
@triton.jit(do_not_specialize=["T", "B", "task_num", "num_core"])
def prepare_precond_wy_repr_bwd_finalize_k_npu(
    k, k_precond, beta, dA_out, dk, dk_precond, db,
    cu_seqlens, chunk_indices, T, B,
    task_num, num_core,
    H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr,
    BT: tl.constexpr, BK: tl.constexpr, KP: tl.constexpr,
    IS_VARLEN: tl.constexpr, BETA_T_CONTIG: tl.constexpr, DB_T_CONTIG: tl.constexpr,
    SAFE_TAIL: tl.constexpr,
):
    T_seq = T
    core_id = tl.program_id(0)
    for task_id in tl.range(core_id, task_num, num_core):
        i_t_o = task_id // (B * HV)
        i_bh = task_id % (B * HV)
        i_b, i_h = i_bh // HV, i_bh % HV
        i_t_o64 = tl.cast(i_t_o, tl.int64)
        if IS_VARLEN:
            i_n = tl.load(chunk_indices + i_t_o64 * 2).to(tl.int32)
            i_t = tl.load(chunk_indices + i_t_o64 * 2 + 1).to(tl.int64)
            bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(
                cu_seqlens + i_n + 1
            ).to(tl.int64)
            T = (eos - bos).to(tl.int32)
        else:
            i_t = i_t_o64
            bos = tl.cast(i_b, tl.int64) * T_seq

        o_t = i_t * BT + tl.arange(0, BT)
        m_t = o_t < T
        if BETA_T_CONTIG:
            beta_ptr = chunk_fwd_wy.get_gate_base(beta, bos, i_b, i_h, T_seq, HV, IS_VARLEN)
            b_b = tl.load(beta_ptr + o_t, mask=m_t, other=0).to(tl.float32)
        else:
            b_b = tl.load(beta + (bos * HV + i_h) + o_t * HV, mask=m_t, other=0).to(tl.float32)
        if DB_T_CONTIG:
            db_ptr = chunk_fwd_wy.get_gate_base(db, bos, i_b, i_h, T_seq, HV, IS_VARLEN)
            b_db = tl.load(db_ptr + o_t, mask=m_t, other=0).to(tl.float32)
        else:
            b_db = tl.load(db + (bos * HV + i_h) + o_t * HV, mask=m_t, other=0).to(tl.float32)
        o_i = tl.arange(0, BT)
        o_read_t = clamp_token_rows(o_t, T) if SAFE_TAIL else o_t
        b_dA = chunk_bwd_wy.wy_load(
            dA_out + (bos * HV + i_h) * BT + o_i[:, None] + o_read_t[None, :] * (HV * BT),
            m_t[None, :], True, SAFE_TAIL,
        ).to(tl.float32)
        if SAFE_TAIL:
            b_dA = tl.where(m_t[:, None], b_dA, 0)
        i_key = i_h // (HV // H)

        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_tk = m_t[:, None] & (o_k[None, :] < K)
            o_read_k = tl.minimum(o_k, K - 1) if SAFE_TAIL else o_k
            p_k = k + (bos * H + i_key) * K + o_read_t[:, None] * (H * K) + o_read_k[None, :]
            p_kp = k_precond + (bos * H + i_key) * K + o_read_t[:, None] * (H * K) + o_read_k[None, :]
            p_dk = dk + (bos * HV + i_h) * KP + o_t[:, None] * (HV * KP) + o_k[None, :]
            p_dkp = dk_precond + (bos * HV + i_h) * KP + o_t[:, None] * (HV * KP) + o_k[None, :]
            b_k = chunk_bwd_wy.wy_load(p_k, m_tk, True, SAFE_TAIL).to(tl.float32)
            b_kp = chunk_bwd_wy.wy_load(p_kp, m_tk, True, SAFE_TAIL).to(tl.float32)
            b_kb = b_k * b_b[:, None]
            if SAFE_TAIL:
                b_kb = tl.where(m_tk, b_kb, 0)
            # lhs dot consumes its copy; the original dA stays for the rhs dot.
            b_dA_lhs = b_dA + 0.0
            b_dkb = tl.dot(b_dA_lhs, b_kp, allow_tf32=False)
            if SAFE_TAIL:
                b_dkb = tl.where(m_tk, b_dkb, 0)
            b_db += tl.sum(b_dkb * b_k, 1)
            b_dk = b_dkb * b_b[:, None]
            b_dk += tl.load(p_dk, mask=m_tk, other=0).to(tl.float32)
            b_dkp = tl.trans(tl.dot(tl.trans(b_kb), b_dA, allow_tf32=False))
            tl.store(p_dk, b_dk.to(dk.dtype.element_ty), mask=m_tk)
            tl.store(p_dkp, b_dkp.to(dk_precond.dtype.element_ty), mask=m_tk)

        if DB_T_CONTIG:
            tl.store(db_ptr + o_t, b_db.to(db.dtype.element_ty), mask=m_t)
        else:
            tl.store(db + (bos * HV + i_h) + o_t * HV, b_db.to(db.dtype.element_ty), mask=m_t)


@triton.jit(do_not_specialize=['T'])
def prepare_precond_wy_repr_bwd_finalize_a2_dg_npu(
    k, k_precond, beta, dA_out, dg,
    cu_seqlens, chunk_indices, T,
    H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr,
    BT: tl.constexpr, BK: tl.constexpr,
    IS_VARLEN: tl.constexpr, BETA_T_CONTIG: tl.constexpr, DG_T_CONTIG: tl.constexpr,
    SAFE_TAIL: tl.constexpr,
    NT_OFFSET: tl.constexpr, BH_OFFSET: tl.constexpr,
):
    """Fuse A_asymm = (beta * k) @ k_precond^T with dg += row(dA*A) - col(dA*A)."""
    i_t = tl.cast(tl.program_id(0), tl.int64) + NT_OFFSET
    i_bh = tl.program_id(1) + BH_OFFSET
    i_b, i_h = i_bh // HV, i_bh % HV
    T_seq = T
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = (eos - bos).to(tl.int32)
    else:
        bos = tl.cast(i_b, tl.int64) * T

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    if BETA_T_CONTIG:
        beta_ptr = chunk_fwd_wy.get_gate_base(beta, bos, i_b, i_h, T_seq, HV, IS_VARLEN)
        b_b = tl.load(beta_ptr + o_t, mask=m_t, other=0).to(tl.float32)
    else:
        b_b = tl.load(beta + (bos * HV + i_h) + o_t * HV, mask=m_t, other=0).to(tl.float32)
    if DG_T_CONTIG:
        dg_ptr = chunk_fwd_wy.get_gate_base(dg, bos, i_b, i_h, T_seq, HV, IS_VARLEN)
    o_i = tl.arange(0, BT)
    o_read_t = clamp_token_rows(o_t, T) if SAFE_TAIL else o_t
    b_A_asymm = tl.zeros([BT, BT], dtype=tl.float32)
    i_key = i_h // (HV // H)
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_tk = m_t[:, None] & (o_k[None, :] < K)
        o_read_k = tl.minimum(o_k, K - 1) if SAFE_TAIL else o_k
        offsets = (bos * H + i_key) * K + o_read_t[:, None] * (H * K) + o_read_k[None, :]
        b_k = chunk_bwd_wy.wy_load(k + offsets, m_tk, True, SAFE_TAIL).to(tl.float32)
        b_kp = chunk_bwd_wy.wy_load(k_precond + offsets, m_tk, True, SAFE_TAIL).to(tl.float32)
        b_kb = b_k * b_b[:, None]
        b_A_asymm = tl.dot(b_kb, tl.trans(b_kp), b_A_asymm, allow_tf32=False)
    b_dA = tl.load(
        dA_out + (bos * HV + i_h) * BT + o_i[:, None] + o_t[None, :] * (HV * BT),
        mask=m_t[None, :],
        other=0,
    ).to(tl.float32)
    b_prod = b_dA * b_A_asymm
    if SAFE_TAIL:
        b_prod = tl.where(m_t[:, None] & m_t[None, :], b_prod, 0)
    if DG_T_CONTIG:
        b_dg = tl.load(dg_ptr + o_t, mask=m_t, other=0).to(tl.float32)
    else:
        b_dg = tl.load(dg + (bos * HV + i_h) + o_t * HV, mask=m_t, other=0).to(tl.float32)
    b_dg += tl.sum(b_prod, axis=1) - tl.sum(b_prod, axis=0)
    if DG_T_CONTIG:
        tl.store(dg_ptr + o_t, b_dg.to(dg.dtype.element_ty), mask=m_t)
    else:
        tl.store(dg + (bos * HV + i_h) + o_t * HV, b_dg.to(dg.dtype.element_ty), mask=m_t)


def prepare_precond_wy_repr_bwd_verifier(k, k_precond, v, *args, **kwargs):
    from fla.utils import IS_NPU
    if not IS_NPU:
        return False, "not running on NPU"
    for tensor in (k, k_precond, v):
        if isinstance(tensor, torch.Tensor) and tensor.device.type != "npu":
            return False, "input device is not NPU"
    return True, None


@register(prepare_precond_wy_repr_bwd, backend=TritonAscendBackend, verifier=prepare_precond_wy_repr_bwd_verifier)
@input_guard
def prepare_precond_wy_repr_bwd_npu(
    k: torch.Tensor,
    k_precond: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    A: torch.Tensor,
    dw: torch.Tensor,
    du: torch.Tensor,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, K = k.shape
    HV, V = v.shape[2], v.shape[-1]
    BT = A.shape[-1]
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    is_varlen = cu_seqlens is not None
    # packed chunks fill exactly NT * BT rows only when all sequences are aligned.
    mask_time = NT * BT != T if is_ascend_950 else time_axis_needs_mask(T, BT, cu_seqlens)
    # clamped tail loads keep extra address and predicate tiles live in UB.
    small_kv = is_ascend_950 and mask_time and (is_varlen or k.element_size() == 2)
    max_kv = chunk_bwd_wy.MAX_TILE_BWD_KV
    if is_ascend_950:
        max_kv = 32 if small_kv else 64
    BK = chunk_fwd_wy.get_wy_block_size(BT, K, chunk_bwd_wy.PREPARE_BWD_KV_MEM_MULT, max_kv)
    BV = chunk_fwd_wy.get_wy_block_size(BT, V, chunk_bwd_wy.PREPARE_BWD_KV_MEM_MULT, max_kv)
    BK_FIN = chunk_fwd_wy.get_wy_block_size(BT, K, PRECOND_BWD_K_MEM_MULT, 64 if is_ascend_950 else chunk_bwd_wy.MAX_TILE_BWD)
    safe_tail = is_ascend_950 and (mask_time or K % BK_FIN != 0)
    use_g = g is not None
    KP = K
    # the ATK recomputation determines the dtype shared by the two key gradients.
    alloc_k = k_precond.new_zeros if mask_time else k_precond.new_empty
    dk = alloc_k(B, T, HV, K)
    dk_precond = alloc_k(B, T, HV, K)
    dv = v.new_zeros(B, T, HV, V) if mask_time else v.new_empty(B, T, HV, V)
    db, db_t_contig = chunk_fwd_wy.allocate_time_buffer(B, T, HV, dtype=beta.dtype, device=k.device)
    beta_arg, beta_t_contig = chunk_fwd_wy.prepare_beta_input(beta, HV)
    dg, dg_t_contig = None, False
    g_gate, g_t_contig = None, False
    g_k_arg = k
    g_exp_precomp = False
    if use_g:
        dg, dg_t_contig = chunk_fwd_wy.allocate_time_buffer(B, T, HV, dtype=g.dtype, device=k.device)
        g_gate, g_t_contig = chunk_fwd_wy.prepare_gate_input(g, HV)
        g_k_arg = g_gate
        if not is_varlen and not is_ascend_950:
            g_k_arg = torch.exp2(g_gate.float()).to(g_gate.dtype)
            g_exp_precomp = True
    dg_arg = dg if use_g else beta
    dA_scr = torch.empty_like(A, dtype=torch.float32)
    dA_mid = torch.empty_like(A, dtype=torch.float32)
    dA_out = torch.empty_like(A, dtype=k_precond.dtype if is_ascend_950 else A.dtype)

    mask_dma = mask_time or need_kv_dma_mask(K, BK, V, BV)
    base = dict(
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        BT=BT,
        IS_VARLEN=is_varlen,
    )
    core_base = dict(B=B, **base)
    task_num = NT * B * HV
    chunk_fwd_wy.launch_wy_core_grid(
        chunk_bwd_wy.chunk_gated_delta_rule_bwd_kernel_wy_kv_npu,
        task_num=task_num,
        disable_dynamic_cv_pipeline=small_kv,
        kernel_kwargs=dict(
            k=k,
            v=v,
            beta=beta_arg,
            g=g_k_arg,
            A=A,
            dw=dw,
            du=du,
            dk=dk,
            dv=dv,
            dA=dA_scr,
            db=db,
            dg=dg_arg,
            H=H,
            HV=HV,
            K=K,
            V=V,
            BK=BK,
            BV=BV,
            USE_G=use_g,
            G_T_CONTIG=g_t_contig,
            BETA_T_CONTIG=beta_t_contig,
            DG_T_CONTIG=dg_t_contig,
            DB_T_CONTIG=db_t_contig,
            MASK_DMA=mask_dma,
            SAFE_DMA=is_ascend_950 and mask_dma,
            # avoid rounding the gated operands before the ATK scale reduction.
            DA_FP32=is_ascend_950 and k.dtype == torch.bfloat16,
            G_EXP_PRECOMP=g_exp_precomp,
            **core_base,
        ),
    )
    chunk_fwd_wy.launch_wy_kernel(
        chunk_bwd_wy.chunk_gated_delta_rule_bwd_kernel_wy_da_mask_dot1_npu,
        NT=NT,
        bh_total=B * HV,
        kernel_kwargs=dict(
            A=A,
            dA_scr=dA_scr,
            dA_mid=dA_mid,
            HV=HV,
            MASK_DMA=mask_time,
            **base,
        ),
    )
    chunk_fwd_wy.launch_wy_kernel(
        chunk_bwd_wy.chunk_gated_delta_rule_bwd_kernel_wy_da_dot2_npu,
        NT=NT,
        bh_total=B * HV,
        kernel_kwargs=dict(
            A=A,
            dA_mid=dA_mid,
            dA_out=dA_out,
            HV=HV,
            MASK_DMA=mask_time,
            **base,
        ),
    )
    if use_g:
        chunk_fwd_wy.launch_wy_kernel(
            chunk_bwd_wy.chunk_gated_delta_rule_bwd_kernel_wy_da_gate_npu,
            NT=NT,
            bh_total=B * HV,
            kernel_kwargs=dict(
                g=g_gate,
                dA_out=dA_out,
                HV=HV,
                G_T_CONTIG=g_t_contig,
                MASK_DMA=mask_time,
                **base,
            ),
        )
    chunk_fwd_wy.launch_wy_core_grid(
        prepare_precond_wy_repr_bwd_finalize_k_npu,
        task_num=task_num,
        kernel_kwargs=dict(
            k=k,
            k_precond=k_precond,
            beta=beta_arg,
            dA_out=dA_out,
            dk=dk,
            dk_precond=dk_precond,
            db=db,
            H=H,
            HV=HV,
            K=K,
            BK=BK_FIN,
            KP=KP,
            SAFE_TAIL=safe_tail,
            BETA_T_CONTIG=beta_t_contig,
            DB_T_CONTIG=db_t_contig,
            **core_base,
        ),
    )
    if use_g:
        chunk_fwd_wy.launch_wy_kernel(
            prepare_precond_wy_repr_bwd_finalize_a2_dg_npu,
            NT=NT,
            bh_total=B * HV,
            kernel_kwargs=dict(
                k=k,
                k_precond=k_precond,
                beta=beta_arg,
                dA_out=dA_out,
                dg=dg_arg,
                H=H,
                HV=HV,
                K=K,
                BK=BK_FIN,
                SAFE_TAIL=safe_tail,
                BETA_T_CONTIG=beta_t_contig,
                DG_T_CONTIG=dg_t_contig,
                **base,
                **ascend_compile_kwargs(),
            ),
        )
    if H != HV:
        dk = dk.view(B, T, H, HV // H, K).sum(3)
        dk_precond = dk_precond.view(B, T, H, HV // H, K).sum(3)
    if db_t_contig:
        db = db.transpose(1, 2).contiguous()
    if use_g and dg_t_contig:
        dg = dg.transpose(1, 2).contiguous()
    return dk, dk_precond, dv, db, dg
