# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
import triton
import triton.language as tl

from fla.backends import TritonAscendBackend, register
from fla.ops.generalized_delta_rule.dplr.chunk_A_bwd import chunk_dplr_bwd_dgk_kernel, chunk_dplr_bwd_dqk_intra
from fla.ops.utils import prepare_chunk_indices
from fla.ops.utils.op import exp2, unflatten_program_id
from fla.utils import IS_ASCEND_950, autotune_cache_kwargs, check_shared_mem


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [4, 8]
        for num_stages in [2, 3, 4]
    ],
    key=['BK', 'BT'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_dplr_bwd_kernel_intra_tensorcore(
    q,
    k,
    a,
    b,
    gi,
    ge,
    dAqk,
    dAqb,
    dAak,
    dAab,
    dq,
    dk,
    da,
    db,
    dqg,
    dkg,
    dag,
    dbg,
    dgk,
    dgk_offset,
    cu_seqlens,
    chunk_indices,
    scale: tl.constexpr,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_k, i_t = unflatten_program_id(tl.cdiv(K, BK))
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T_len = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T
        T_len = T

    if i_t * BT >= T_len:
        return

    offset_base_k = (bos * H + i_h) * K
    offset_base_attn = (bos * H + i_h) * BT

    valid_len = min(T_len - i_t * BT, BT)
    mid_idx = valid_len // 2
    m_k = tl.arange(0, BK) + i_k * BK < K
    p_offset = gi + offset_base_k + (i_t * BT + mid_idx) * H * K + tl.arange(0, BK) + i_k * BK
    b_offset = tl.load(p_offset, mask=m_k, other=0.0).to(tl.float32)

    o_t = i_t * BT + tl.arange(0, BT)
    o_k = tl.arange(0, BK) + i_k * BK
    m_t = o_t < T_len
    m_kk = m_t[:, None] & (o_k[None, :] < K)
    p_q = q + offset_base_k + o_t[:, None] * (H*K) + o_k[None, :]
    p_k = k + offset_base_k + o_t[:, None] * (H*K) + o_k[None, :]
    p_a = a + offset_base_k + o_t[:, None] * (H*K) + o_k[None, :]
    p_b = b + offset_base_k + o_t[:, None] * (H*K) + o_k[None, :]
    p_gi = gi + offset_base_k + o_t[:, None] * (H*K) + o_k[None, :]
    p_ge = ge + offset_base_k + o_t[:, None] * (H*K) + o_k[None, :]

    b_q = tl.load(p_q, mask=m_kk, other=0.0)
    b_k = tl.load(p_k, mask=m_kk, other=0.0)
    b_a = tl.load(p_a, mask=m_kk, other=0.0)
    b_b = tl.load(p_b, mask=m_kk, other=0.0)
    b_gi_val = tl.load(p_gi, mask=m_kk, other=0.0).to(tl.float32)
    b_ge_val = tl.load(p_ge, mask=m_kk, other=0.0).to(tl.float32)

    b_gi_shifted = b_gi_val - b_offset[None, :]
    b_ge_shifted = b_ge_val - b_offset[None, :]
    exp_gi_shifted = exp2(b_gi_shifted)
    inv_exp_gi_shifted = exp2(-b_gi_shifted)
    exp_ge_shifted = exp2(b_ge_shifted)

    q_ops = (b_q * exp_gi_shifted).to(tl.float32)
    k_ops = (b_k * inv_exp_gi_shifted).to(tl.float32)
    b_ops = (b_b * inv_exp_gi_shifted).to(tl.float32)
    a_ops = (b_a * exp_ge_shifted).to(tl.float32)

    o_A = tl.arange(0, BT)
    m_dA = m_t[:, None] & (o_A[None, :] < BT)
    p_dAqk = dAqk + offset_base_attn + o_t[:, None] * (H*BT) + o_A[None, :]
    p_dAqb = dAqb + offset_base_attn + o_t[:, None] * (H*BT) + o_A[None, :]
    p_dAak = dAak + offset_base_attn + o_t[:, None] * (H*BT) + o_A[None, :]
    p_dAab = dAab + offset_base_attn + o_t[:, None] * (H*BT) + o_A[None, :]

    b_dAqk = tl.load(p_dAqk, mask=m_dA, other=0.0)
    b_dAqb = tl.load(p_dAqb, mask=m_dA, other=0.0)
    b_dAak = tl.load(p_dAak, mask=m_dA, other=0.0)
    b_dAab = tl.load(p_dAab, mask=m_dA, other=0.0)

    offs_n = tl.arange(0, BT)
    offs_m = tl.arange(0, BT)
    mask_inclusive = offs_m[:, None] >= offs_n[None, :]
    mask_strict = offs_m[:, None] > offs_n[None, :]

    b_dAqk = tl.where(mask_inclusive, b_dAqk, 0.0).to(b_dAqk.dtype)
    b_dAqb = tl.where(mask_inclusive, b_dAqb, 0.0).to(b_dAqb.dtype)
    b_dAak = tl.where(mask_strict, b_dAak, 0.0).to(tl.float32)
    b_dAab = tl.where(mask_strict, b_dAab, 0.0).to(tl.float32)

    k_ops_h = k_ops.to(b_dAqk.dtype)
    b_ops_h = b_ops.to(b_dAqb.dtype)
    b_dq_intra = tl.dot(b_dAqk, k_ops_h) + tl.dot(b_dAqb, b_ops_h)
    b_da_intra = tl.dot(b_dAak, k_ops) + tl.dot(b_dAab, b_ops)

    b_dAqk_T = tl.trans(b_dAqk)
    b_dAqb_T = tl.trans(b_dAqb)
    b_dAak_T = tl.trans(b_dAak)
    b_dAab_T = tl.trans(b_dAab)
    # The two score gradients can have different dtypes when Aqk is stored in FP32.
    b_dk_intra = tl.dot(b_dAqk_T, q_ops.to(b_dAqk.dtype)) + tl.dot(b_dAak_T, a_ops)
    b_db_intra = tl.dot(b_dAqb_T, q_ops.to(b_dAqb.dtype)) + tl.dot(b_dAab_T, a_ops)

    p_dqg = dqg + offset_base_k + o_t[:, None] * (H*K) + o_k[None, :]
    p_dkg = dkg + offset_base_k + o_t[:, None] * (H*K) + o_k[None, :]
    p_dag = dag + offset_base_k + o_t[:, None] * (H*K) + o_k[None, :]
    p_dbg = dbg + offset_base_k + o_t[:, None] * (H*K) + o_k[None, :]

    b_dqg = tl.load(p_dqg, mask=m_kk, other=0.0)
    b_dag = tl.load(p_dag, mask=m_kk, other=0.0)
    b_dkg = tl.load(p_dkg, mask=m_kk, other=0.0)
    b_dbg = tl.load(p_dbg, mask=m_kk, other=0.0)

    last_idx = min((i_t+1) * BT, T_len) - 1
    p_g_last = gi + offset_base_k + last_idx * H * K + tl.arange(0, BK) + i_k * BK
    b_g_last = tl.load(p_g_last, mask=m_k, other=0.0)

    b_dq = b_dq_intra * exp_gi_shifted + b_dqg * exp2(b_gi_val) * scale
    b_da = b_da_intra * exp_ge_shifted + b_dag * exp2(b_ge_val)
    term_inter_stabilized = exp2(b_g_last[None, :] - b_gi_val)
    b_dk = b_dk_intra * inv_exp_gi_shifted + b_dkg * term_inter_stabilized
    b_db = b_db_intra * inv_exp_gi_shifted + b_dbg * term_inter_stabilized

    b_dgk = (b_dq * b_q + b_da * b_a - b_dk * b_k - b_db * b_b)
    b_dgk_offset = b_da * b_a

    p_dq = dq + offset_base_k + o_t[:, None] * (H*K) + o_k[None, :]
    p_dk = dk + offset_base_k + o_t[:, None] * (H*K) + o_k[None, :]
    p_da = da + offset_base_k + o_t[:, None] * (H*K) + o_k[None, :]
    p_db = db + offset_base_k + o_t[:, None] * (H*K) + o_k[None, :]
    p_dgk = dgk + offset_base_k + o_t[:, None] * (H*K) + o_k[None, :]
    p_dgk_offset = dgk_offset + offset_base_k + o_t[:, None] * (H*K) + o_k[None, :]

    tl.store(p_dq, b_dq.to(p_dq.dtype.element_ty), mask=m_kk)
    tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), mask=m_kk)
    tl.store(p_da, b_da.to(p_da.dtype.element_ty), mask=m_kk)
    tl.store(p_db, b_db.to(p_db.dtype.element_ty), mask=m_kk)
    tl.store(p_dgk, b_dgk.to(p_dgk.dtype.element_ty), mask=m_kk)
    tl.store(p_dgk_offset, b_dgk_offset.to(p_dgk_offset.dtype.element_ty), mask=m_kk)


def chunk_dplr_bwd_dqk_intra_verifier(
    q: torch.Tensor,
    k: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    gi: torch.Tensor,
    ge: torch.Tensor,
    dAqk: torch.Tensor,
    dAqb: torch.Tensor,
    dAak: torch.Tensor,
    dAab: torch.Tensor,
    dqg: torch.Tensor,
    dkg: torch.Tensor,
    dag: torch.Tensor,
    dbg: torch.Tensor,
    dgk_last: torch.Tensor,
    scale: float = 1.0,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    safe_gate: bool = False,
    chunk_indices: torch.LongTensor | None = None,
) -> tuple[bool, str | None]:
    if not IS_ASCEND_950 or q.device.type != 'npu' or not safe_gate:
        return False, 'requires Ascend 950 with safe_gate=True'
    return True, None


@register(chunk_dplr_bwd_dqk_intra, backend=TritonAscendBackend, verifier=chunk_dplr_bwd_dqk_intra_verifier)
def chunk_dplr_bwd_dqk_intra_npu(
    q: torch.Tensor,
    k: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    gi: torch.Tensor,
    ge: torch.Tensor,
    dAqk: torch.Tensor,
    dAqb: torch.Tensor,
    dAak: torch.Tensor,
    dAab: torch.Tensor,
    dqg: torch.Tensor,
    dkg: torch.Tensor,
    dag: torch.Tensor,
    dbg: torch.Tensor,
    dgk_last: torch.Tensor,
    scale: float = 1.0,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    safe_gate: bool = False,
    chunk_indices: torch.LongTensor | None = None,
):
    B, T, H, K = q.shape
    BT = chunk_size
    BK = min(max(triton.next_power_of_2(K), 16), 64) if check_shared_mem() else min(max(triton.next_power_of_2(K), 16), 32)

    if chunk_indices is None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT) if cu_seqlens is not None else None
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    NK = triton.cdiv(K, BK)

    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    da = torch.empty_like(a)
    db = torch.empty_like(b)
    dgk = torch.empty_like(gi, dtype=torch.float)
    dgk_offset = torch.empty_like(gi, dtype=torch.float)

    grid = (NK * NT, B * H)
    chunk_dplr_bwd_kernel_intra_tensorcore[grid](
        q=q,
        k=k,
        a=a,
        b=b,
        gi=gi,
        ge=ge,
        dAqk=dAqk,
        dAqb=dAqb,
        dAak=dAak,
        dAab=dAab,
        dq=dq,
        dk=dk,
        dgk=dgk,
        dgk_offset=dgk_offset,
        dqg=dqg,
        dkg=dkg,
        dag=dag,
        dbg=dbg,
        da=da,
        db=db,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        T=T,
        H=H,
        K=K,
        BT=BT,
        BK=BK,
    )

    dgk_output = torch.empty_like(dgk)

    def grid(meta): return (NT, triton.cdiv(K, meta['BK']), B * H)
    chunk_dplr_bwd_dgk_kernel[grid](
        dgk=dgk,
        dgk_offset=dgk_offset,
        dgk_last=dgk_last,
        dgk_output=dgk_output,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        K=K,
        BT=BT,
    )
    return dq, dk, da, db, dgk_output
