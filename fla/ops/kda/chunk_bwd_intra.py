# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
import triton
import triton.language as tl

from fla.backends import dispatch
from fla.ops.utils import prepare_chunk_indices
from fla.ops.utils.cache import fla_cache_autotune
from fla.ops.utils.constant import RCP_LN2
from fla.ops.utils.graph import get_static_buffer
from fla.ops.utils.op import exp2, unflatten_program_id
from fla.utils import IS_AMD_RDNA4, IS_BF16X3_SUPPORTED, IS_NPU, IS_NVIDIA, autotune_cache_kwargs, check_shared_mem

# TF32 rounding makes safe-gate gradient error grow with context length; bf16x3 reduces it and runs faster than TF32.
SAFE_GATE_DOT_PRECISION = tl.constexpr('bf16x3' if IS_BF16X3_SUPPORTED else 'ieee')


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [1, 2, 4, 8]
        for num_stages in ([1] if IS_AMD_RDNA4 else [2, 3, 4])
    ],
    key=['BK', 'NC', 'BT', 'HV'],
    restore_value=['dq2', 'dk2', 'dg'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['B', 'T'])
def chunk_kda_bwd_kernel_intra(
    q,
    k,
    g,
    beta,
    dAqk,
    dAkk,
    dq,
    dk,
    dq2,
    dk2,
    dg,
    db,
    cu_seqlens,
    chunk_indices,
    B,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    NC: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    i_kc, i_t = unflatten_program_id(tl.cdiv(K, BK) * NC)
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_hv = i_bh // HV, i_bh % HV
    i_h = i_hv // (HV // H)
    i_k, i_i = i_kc // NC, i_kc % NC

    total_tokens = B * T
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        if USE_GRAPH and i_n < 0:
            return
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    else:
        bos, eos = i_b * T, i_b * T + T
    T = eos - bos

    i_ti = i_t * BT + i_i * BC
    if i_ti >= T:
        return

    o_k = i_k * BK + tl.arange(0, BK)
    m_k = o_k < K

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    g += (bos * HV + i_hv) * K
    beta += bos * HV + i_hv

    dAqk += (bos * HV + i_hv) * BT
    dAkk += (bos * HV + i_hv) * BT
    dq += (bos * HV + i_hv) * K
    dk += (bos * HV + i_hv) * K
    dq2 += (bos * HV + i_hv) * K
    dk2 += (bos * HV + i_hv) * K
    dg += (bos * HV + i_hv) * K
    db += (i_k * total_tokens + bos) * HV + i_hv

    o_i = tl.arange(0, BC)
    o_c = i_ti + o_i
    m_c = o_c < T
    m_ck = m_c[:, None] & m_k[None, :]
    m_dAf = m_c[:, None] & (o_i[None, :] < BT)
    p_g = g + o_c[:, None] * (HV*K) + o_k[None, :]
    b_g = tl.load(p_g, mask=m_ck, other=0.0).to(tl.float32)

    p_b = beta + o_c * HV
    b_b = tl.load(p_b, mask=m_c, other=0.0)

    b_dq = tl.zeros([BC, BK], dtype=tl.float32)
    b_dk = tl.zeros([BC, BK], dtype=tl.float32)
    if i_i > 0:
        # [1, BK]
        b_gn = tl.load(g + i_ti * HV*K + o_k, mask=m_k, other=0).to(tl.float32)[None, :]
        for i_j in range(0, i_i):
            o_j = i_t * BT + i_j * BC + o_i
            m_jk = (o_j < T)[:, None] & m_k[None, :]
            p_k = k + o_j[:, None] * (H*K) + o_k[None, :]
            p_gk = g + o_j[:, None] * (HV*K) + o_k[None, :]
            p_dAqk = dAqk + o_c[:, None] * (HV*BT) + (i_j * BC + o_i)[None, :]
            p_dAkk = dAkk + o_c[:, None] * (HV*BT) + (i_j * BC + o_i)[None, :]
            # [BC, BK]
            b_k = tl.load(p_k, mask=m_jk, other=0.0)
            b_gk = tl.load(p_gk, mask=m_jk, other=0.0)
            b_kg = b_k * exp2(b_gn - b_gk)
            # [BC, BC]
            b_dAqk = tl.load(p_dAqk, mask=m_dAf, other=0.0)
            b_dAkk = tl.load(p_dAkk, mask=m_dAf, other=0.0)
            # [BC, BK]
            b_dq = tl.dot(b_dAqk, b_kg, b_dq)
            b_dk = tl.dot(b_dAkk, b_kg, b_dk)
        b_gqn = exp2(b_g - b_gn)
        b_dq *= b_gqn
        b_dk *= b_gqn

    o_i = tl.arange(0, BC)
    m_dA = (i_ti + o_i) < T
    o_dA = (i_ti + o_i) * HV*BT + i_i * BC
    p_kj = k + i_ti * H*K + o_k
    p_gkj = g + i_ti * HV*K + o_k

    p_q = q + o_c[:, None] * (H*K) + o_k[None, :]
    p_k = k + o_c[:, None] * (H*K) + o_k[None, :]
    b_q = tl.load(p_q, mask=m_ck, other=0.0)
    b_k = tl.load(p_k, mask=m_ck, other=0.0)

    b_dkt = tl.zeros([BC, BK], dtype=tl.float32)
    o_dAt = i_ti * HV * BT + i_i * BC + o_i
    p_qj = q + i_ti * H * K + o_k
    p_bj = beta + i_ti * HV
    b_dq_d = tl.zeros_like(b_dq)
    b_dk_d = tl.zeros_like(b_dk)
    for j in range(0, min(BC, T - i_t * BT - i_i * BC)):
        m_i = (o_i > j) & m_dA
        m_it = (o_i < j) & m_dA
        # [BC]
        b_dAqk = tl.load(dAqk + o_dA + j, mask=m_i, other=0.0)
        b_dAkk = tl.load(dAkk + o_dA + j, mask=m_i, other=0.0)
        b_dAqkt = tl.load(dAqk + o_dAt + j * HV * BT, mask=m_it, other=0.0)
        b_dAkkt = tl.load(dAkk + o_dAt + j * HV * BT, mask=m_it, other=0.0)
        # [BK]
        b_qj = tl.load(p_qj, mask=m_k, other=0.0).to(tl.float32)
        b_kj = tl.load(p_kj, mask=m_k, other=0.0).to(tl.float32)
        b_gkj = tl.load(p_gkj, mask=m_k, other=0.0).to(tl.float32)
        b_bj = tl.load(p_bj).to(tl.float32)
        # [BC, BK]
        b_gqk = tl.where(m_i[:, None], exp2(tl.where(m_i[:, None], b_g - b_gkj[None, :], 0.0)), 0.0)
        b_dq_d += b_dAqk[:, None] * b_kj[None, :] * b_gqk
        b_dk_d += b_dAkk[:, None] * b_kj[None, :] * b_gqk
        b_gkq = tl.where(m_it[:, None], exp2(tl.where(m_it[:, None], b_gkj[None, :] - b_g, 0.0)), 0.0)
        b_dkt += (b_dAqkt[:, None] * b_qj[None, :] + b_dAkkt[:, None] * (b_kj * b_bj)[None, :]) * b_gkq

        p_qj += H * K
        p_kj += H * K
        p_gkj += HV * K
        p_bj += HV
    b_dq += b_dq_d
    b_dk += b_dk_d

    b_db = tl.sum(b_dk * b_k, 1)
    b_dk *= b_b[:, None]

    p_dq = dq + o_c[:, None] * (HV*K) + o_k[None, :]
    p_dq2 = dq2 + o_c[:, None] * (HV*K) + o_k[None, :]
    p_db = db + o_c * HV

    b_dAqk_ii = tl.load(dAqk + o_dA + o_i, mask=m_c & (i_i * BC + o_i < BT), other=0.0).to(tl.float32)
    b_dg = b_q * b_dq
    b_dq += b_dAqk_ii[:, None] * b_k
    b_dq += tl.load(p_dq, mask=m_ck, other=0.0)
    tl.store(p_dq2, b_dq.to(p_dq2.dtype.element_ty), mask=m_ck)
    tl.store(p_db, b_db.to(p_db.dtype.element_ty), mask=m_c)

    NC = min(NC, tl.cdiv(T - i_t * BT, BC))
    if i_i < NC - 1:
        b_dkt2 = tl.zeros([BC, BK], dtype=tl.float32)
        # [1, BK]
        b_gn = tl.load(g + (min(i_ti + BC, T) - 1) * HV*K + o_k, mask=m_k, other=0).to(tl.float32)[None, :]
        for i_j in range(i_i + 1, NC):
            o_j = i_t * BT + i_j * BC + o_i
            m_j = o_j < T
            m_jk = m_j[:, None] & m_k[None, :]
            m_dAj = (o_i[:, None] < BT) & m_j[None, :]
            p_q = q + o_j[:, None] * (H*K) + o_k[None, :]
            p_k = k + o_j[:, None] * (H*K) + o_k[None, :]
            p_gk = g + o_j[:, None] * (HV*K) + o_k[None, :]
            p_b = beta + o_j * HV
            p_dAqk = dAqk + (i_i * BC + o_i)[:, None] + o_j[None, :] * (HV*BT)
            p_dAkk = dAkk + (i_i * BC + o_i)[:, None] + o_j[None, :] * (HV*BT)
            # [BC]
            b_b = tl.load(p_b, mask=m_j, other=0.0)
            # [BC, BK]
            b_qj = tl.load(p_q, mask=m_jk, other=0.0)
            b_kb = tl.load(p_k, mask=m_jk, other=0.0) * b_b[:, None]
            b_gk = tl.load(p_gk, mask=m_jk, other=0.0).to(tl.float32)
            # [BC, BC]
            b_dAqk = tl.load(p_dAqk, mask=m_dAj, other=0.0)
            b_dAkk = tl.load(p_dAkk, mask=m_dAj, other=0.0)

            # [BC, BK]
            b_gkn = exp2(b_gk - b_gn)
            b_qg = b_qj * tl.where(m_j[:, None], b_gkn, 0)
            b_kbg = b_kb * tl.where(m_j[:, None], b_gkn, 0)
            # [BC, BK]
            # (SY 09/17) important to not use bf16 here to have a good precision.
            b_dkt2 = tl.dot(b_dAqk, b_qg, b_dkt2)
            b_dkt2 = tl.dot(b_dAkk, b_kbg, b_dkt2)
        b_dkt += b_dkt2 * exp2(b_gn - b_g)
    p_dk = dk + o_c[:, None] * (HV*K) + o_k[None, :]
    p_dk2 = dk2 + o_c[:, None] * (HV*K) + o_k[None, :]
    p_dg = dg + o_c[:, None] * (HV*K) + o_k[None, :]

    b_dg += (b_dk - b_dkt) * b_k + tl.load(p_dg, mask=m_ck, other=0.0)
    b_dk += b_dAqk_ii[:, None] * b_q
    b_dk += tl.load(p_dk, mask=m_ck, other=0.0)
    b_dk += b_dkt

    tl.store(p_dk2, b_dk.to(p_dk2.dtype.element_ty), mask=m_ck)
    tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), mask=m_ck)


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [1, 2, 4, 8]
        for num_stages in [2, 3, 4]
    ] + [
        triton.Config({}, num_warps=4, num_stages=num_stages, maxnreg=128)
        for num_stages in ([2, 3] if IS_NVIDIA else [])
    ],
    key=['BK', 'NC', 'BT', 'HV'],
    restore_value=['dq2', 'dk2', 'dg'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['B', 'T'])
def chunk_kda_bwd_kernel_intra_safe_gate(
    q,
    k,
    g,
    beta,
    dAqk,
    dAkk,
    dq,
    dk,
    dq2,
    dk2,
    dg,
    db,
    cu_seqlens,
    chunk_indices,
    B,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    NC: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    GATE_SHIFT: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    i_kc, i_t = unflatten_program_id(tl.cdiv(K, BK) * NC)
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_hv = i_bh // HV, i_bh % HV
    i_h = i_hv // (HV // H)
    i_k, i_i = i_kc // NC, i_kc % NC

    total_tokens = B * T
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        if USE_GRAPH and i_n < 0:
            return
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    else:
        bos, eos = i_b * T, i_b * T + T
    T = eos - bos

    i_ti = i_t * BT + i_i * BC
    if i_ti >= T:
        return

    o_k = i_k * BK + tl.arange(0, BK)
    m_k = o_k < K

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    g += (bos * HV + i_hv) * K
    beta += bos * HV + i_hv

    dAqk += (bos * HV + i_hv) * BT
    dAkk += (bos * HV + i_hv) * BT
    dq += (bos * HV + i_hv) * K
    dk += (bos * HV + i_hv) * K
    dq2 += (bos * HV + i_hv) * K
    dk2 += (bos * HV + i_hv) * K
    dg += (bos * HV + i_hv) * K
    db += (i_k * total_tokens + bos) * HV + i_hv

    o_i = tl.arange(0, BC)
    o_c = i_ti + o_i
    o_Ai = i_i * BC + o_i
    m_c = o_c < T
    m_Ai = o_Ai < BT
    m_ck = m_c[:, None] & m_k[None, :]
    i_te = min(i_ti + BC, T) - 1

    # run the future-block dkt loop first while only b_dkt is live to cut peak register pressure
    b_dkt = tl.zeros([BC, BK], dtype=tl.float32)
    NC = min(NC, tl.cdiv(T - i_t * BT, BC))
    if i_i < NC - 1:
        b_gn_end = tl.load(g + i_te * HV * K + o_k, mask=m_k, other=0.0).to(tl.float32)[None, :]
        for i_j in range(i_i + 1, NC):
            o_j = i_t * BT + i_j * BC + o_i
            m_j = o_j < T
            m_jk = m_j[:, None] & m_k[None, :]
            m_dAj = m_j[:, None] & m_Ai[None, :]

            b_gk = tl.load(g + o_j[:, None] * (HV * K) + o_k[None, :], mask=m_jk, other=0.0).to(tl.float32)
            b_gkn = tl.where(m_j[:, None], exp2(b_gk - b_gn_end), 0.0)
            b_q = tl.load(q + o_j[:, None] * (H * K) + o_k[None, :], mask=m_jk, other=0.0)
            # load row-contiguous tiles and transpose in registers to keep dA loads coalesced
            b_dAqk = tl.trans(tl.load(dAqk + o_j[:, None] * (HV * BT) + o_Ai[None, :], mask=m_dAj, other=0.0))
            b_dkt = tl.dot(b_dAqk, b_q * b_gkn, b_dkt)

            b_b = tl.load(beta + o_j * HV, mask=m_j, other=0.0)
            b_kb = tl.load(k + o_j[:, None] * (H * K) + o_k[None, :], mask=m_jk, other=0.0) * b_b[:, None]
            b_dAkk = tl.trans(tl.load(dAkk + o_j[:, None] * (HV * BT) + o_Ai[None, :], mask=m_dAj, other=0.0))
            b_dkt = tl.dot(b_dAkk, b_kb * b_gkn, b_dkt)

    b_dq = tl.zeros([BC, BK], dtype=tl.float32)
    b_dk = tl.zeros([BC, BK], dtype=tl.float32)
    b_gn = tl.load(g + i_ti * HV * K + o_k, mask=m_k, other=0.0).to(tl.float32)[None, :]
    if i_i > 0:
        for i_j in range(0, i_i):
            o_j = i_t * BT + i_j * BC + o_i
            o_Aj = i_j * BC + o_i
            m_dAf = m_c[:, None] & (o_Aj[None, :] < BT)

            # prior sub-chunks (i_j < i_i) are strictly within T since i_ti < T
            b_k = tl.load(k + o_j[:, None] * (H * K) + o_k[None, :], mask=m_k[None, :], other=0.0)
            b_gk = tl.load(g + o_j[:, None] * (HV * K) + o_k[None, :], mask=m_k[None, :], other=0.0).to(tl.float32)
            b_kg = b_k * exp2(b_gn - b_gk)
            b_dAqk = tl.load(dAqk + o_c[:, None] * (HV * BT) + o_Aj[None, :], mask=m_dAf, other=0.0)
            b_dAkk = tl.load(dAkk + o_c[:, None] * (HV * BT) + o_Aj[None, :], mask=m_dAf, other=0.0)
            b_dq = tl.dot(b_dAqk, b_kg, b_dq)
            b_dk = tl.dot(b_dAkk, b_kg, b_dk)

    b_g = tl.load(g + o_c[:, None] * (HV * K) + o_k[None, :], mask=m_ck, other=0.0).to(tl.float32)
    if i_i < NC - 1:
        b_gn_end = tl.load(g + i_te * HV * K + o_k, mask=m_k, other=0.0).to(tl.float32)[None, :]
        b_dkt *= exp2(b_gn_end - b_g)
    if i_i > 0:
        b_gqn = exp2(b_g - b_gn)
        b_dq *= b_gqn
        b_dk *= b_gqn

    b_b = tl.load(beta + o_c * HV, mask=m_c, other=0.0)
    b_q = tl.load(q + o_c[:, None] * (H * K) + o_k[None, :], mask=m_ck, other=0.0)
    b_k = tl.load(k + o_c[:, None] * (H * K) + o_k[None, :], mask=m_ck, other=0.0)

    # match the forward anchor so shared query/key diagonal gate factors cancel
    b_gn = b_gn - 0.5 * (BC - 1) * GATE_SHIFT
    m_dAf = m_c[:, None] & m_Ai[None, :]
    b_dAqk = tl.load(dAqk + o_c[:, None] * (HV * BT) + o_Ai[None, :], mask=m_dAf, other=0.0).to(tl.float32)
    b_dAkk = tl.load(dAkk + o_c[:, None] * (HV * BT) + o_Ai[None, :], mask=m_dAf, other=0.0).to(tl.float32)

    m_i = (o_i[:, None] > o_i[None, :]) & m_c[:, None] & m_c[None, :]
    b_dAqk = tl.where(m_i, b_dAqk, 0.0)
    b_dAkk = tl.where(m_i, b_dAkk, 0.0)
    b_g_diag = tl.where(m_c[:, None], b_g - b_gn, 0.0)
    b_gq_diag = tl.where(m_c[:, None], exp2(b_g_diag), 0.0)
    b_gk_diag = tl.where(m_c[:, None], exp2(-b_g_diag), 0.0)

    b_kg = b_k * b_gk_diag
    b_dq += tl.dot(b_dAqk, b_kg, input_precision=SAFE_GATE_DOT_PRECISION) * b_gq_diag
    b_dk += tl.dot(b_dAkk, b_kg, input_precision=SAFE_GATE_DOT_PRECISION) * b_gq_diag

    # finish and store dq before diagonal dkt dots to keep b_dq out of the peak live set
    p_dq = dq + o_c[:, None] * (HV * K) + o_k[None, :]
    p_dq2 = dq2 + o_c[:, None] * (HV * K) + o_k[None, :]
    p_db = db + o_c * HV

    b_dAqk_ii = tl.load(dAqk + o_c * (HV * BT) + o_Ai, mask=m_c & m_Ai, other=0.0).to(tl.float32)
    b_dg = b_q * b_dq
    b_dq += b_dAqk_ii[:, None] * b_k
    b_dq += tl.load(p_dq, mask=m_ck, other=0.0)
    tl.store(p_dq2, b_dq.to(p_dq2.dtype.element_ty), mask=m_ck)

    b_db = tl.sum(b_dk * b_k, axis=1)
    tl.store(p_db, b_db.to(p_db.dtype.element_ty), mask=m_c)
    b_dk *= b_b[:, None]

    b_dkt_diag = tl.dot(tl.trans(b_dAqk), b_q * b_gq_diag, input_precision=SAFE_GATE_DOT_PRECISION)
    b_dkt_diag = tl.dot(
        tl.trans(b_dAkk),
        b_k * b_b[:, None] * b_gq_diag,
        acc=b_dkt_diag,
        input_precision=SAFE_GATE_DOT_PRECISION,
    )
    b_dkt += b_dkt_diag * b_gk_diag

    p_dk = dk + o_c[:, None] * (HV * K) + o_k[None, :]
    p_dk2 = dk2 + o_c[:, None] * (HV * K) + o_k[None, :]
    p_dg = dg + o_c[:, None] * (HV * K) + o_k[None, :]

    b_dg += (b_dk - b_dkt) * b_k + tl.load(p_dg, mask=m_ck, other=0.0)
    b_dk += b_dAqk_ii[:, None] * b_q
    b_dk += tl.load(p_dk, mask=m_ck, other=0.0)
    b_dk += b_dkt

    tl.store(p_dk2, b_dk.to(p_dk2.dtype.element_ty), mask=m_ck)
    tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), mask=m_ck)


@dispatch
def chunk_kda_bwd_intra(
    q: torch.Tensor,
    k: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    dAqk: torch.Tensor,
    dAkk: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    db: torch.Tensor,
    dg: torch.Tensor,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 64,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    use_graph: bool = False,
    output_dtype: torch.dtype | None = None,
):
    B, T, H, K, HV = *k.shape, g.shape[2]
    BT = chunk_size
    BC = min(16, BT)
    BK = min(64 if check_shared_mem() else 32, triton.next_power_of_2(K))

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    NC = triton.cdiv(BT, BC)
    NK = triton.cdiv(K, BK)

    if dg.dtype != torch.float:
        dg = dg.float()
    if use_graph:
        db2 = get_static_buffer("intra_db2", (NK, *beta.shape), torch.float, beta.device, zero=IS_NPU)
    else:
        db2 = beta.new_empty(NK, *beta.shape, dtype=torch.float)
    dq2 = dq if output_dtype is None or output_dtype == dq.dtype else dq.new_empty(dq.shape, dtype=output_dtype)
    dk2 = dk if output_dtype is None or output_dtype == dk.dtype else dk.new_empty(dk.shape, dtype=output_dtype)
    grid = (NK * NC * NT, B * HV)
    kernel = chunk_kda_bwd_kernel_intra_safe_gate if safe_gate else chunk_kda_bwd_kernel_intra
    gate_kwargs = {'GATE_SHIFT': (-lower_bound if lower_bound is not None else 2.0) * RCP_LN2} if safe_gate else {}
    kernel[grid](
        q=q,
        k=k,
        g=g,
        beta=beta,
        dAqk=dAqk,
        dAkk=dAkk,
        dq=dq,
        dk=dk,
        dq2=dq2,
        dk2=dk2,
        dg=dg,
        db=db2,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        B=B,
        T=T,
        H=H,
        HV=HV,
        K=K,
        BT=BT,
        BC=BC,
        BK=BK,
        NC=NC,
        **gate_kwargs,
        USE_GRAPH=use_graph,
    )
    db = db2.sum(0).add_(db)

    return dq2, dk2, db, dg
