# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
import triton
import triton.language as tl

from fla.ops.gdn2.chunk_intra_diagonal import gdn2_bwd_diagonal_precompute
from fla.ops.gdn2.gate import gdn2_local_log_cumsum, gdn2_local_log_scans
from fla.ops.utils import prepare_chunk_indices
from fla.ops.utils.cache import fla_cache_autotune
from fla.ops.utils.constant import RCP_LN2
from fla.ops.utils.op import exp2, gather, unflatten_program_id
from fla.utils import IS_BF16X3_SUPPORTED, IS_GATHER_SUPPORTED, IS_NPU, autotune_cache_kwargs

# TF32 rounding makes safe-gate gradient error grow with context length; bf16x3 reduces it and runs faster than TF32.
SAFE_GATE_DOT_PRECISION = tl.constexpr('bf16x3' if IS_BF16X3_SUPPORTED else 'ieee')


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
    'PRECOMPUTED_SCANS': lambda args: args['g_local_prefix'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [1, 2, 4, 8]
        for num_stages in [2, 3, 4]
    ],
    key=['BK', 'NC', 'BT'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['B', 'T'])
def chunk_gdn2_bwd_kernel_intra(
    q,
    k,
    g,
    g_raw,
    g_local_prefix,
    g_local_suffix,
    dq_diagonal,
    dk_diagonal,
    dkt_diagonal,
    b,
    dAqk,
    dAkk,
    dq,
    dq2,
    dk,
    dk2,
    dg,
    dg2,
    db,
    cu_seqlens,
    chunk_indices,
    B,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    NC: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    SAFE_GATE: tl.constexpr,
    GATE_SHIFT: tl.constexpr,
    USE_GATHER: tl.constexpr,
    PRECOMPUTED_SCANS: tl.constexpr,
):
    i_kc, i_t = unflatten_program_id(tl.cdiv(K, BK) * NC)
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    i_k, i_i = i_kc // NC, i_kc % NC

    all = B.to(tl.int64) * T
    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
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
    g += (bos * H + i_h) * K
    if not SAFE_GATE:
        g_raw += (bos * H + i_h) * K
        if PRECOMPUTED_SCANS:
            g_local_prefix += (bos * H + i_h) * K
            g_local_suffix += (bos * H + i_h) * K
            dq_diagonal += (bos * H + i_h) * K
            dk_diagonal += (bos * H + i_h) * K
            dkt_diagonal += (bos * H + i_h) * K
    b += (bos * H + i_h) * K

    dAqk += (bos * H + i_h) * BT
    dAkk += (bos * H + i_h) * BT
    dq += (bos * H + i_h) * K
    dq2 += (bos * H + i_h) * K
    dk += (bos * H + i_h) * K
    dk2 += (bos * H + i_h) * K
    dg += (bos * H + i_h) * K
    dg2 += (bos * H + i_h) * K
    db += (i_k * all + bos) * H * BK + i_h * BK

    o_i = tl.arange(0, BC)
    o_c = i_ti + o_i
    m_c = o_c < T
    m_kc = m_c[:, None] & m_k[None, :]
    p_g = g + o_c[:, None] * (H * K) + o_k[None, :]
    b_g = tl.load(p_g, mask=m_kc, other=0.0).to(tl.float32)

    p_b = b + o_c[:, None] * (H * K) + o_k[None, :]
    b_b = tl.load(p_b, mask=m_kc, other=0.0)

    b_dq2 = tl.zeros([BC, BK], dtype=tl.float32)
    b_dk2 = tl.zeros([BC, BK], dtype=tl.float32)

    if i_i > 0:
        p_gn = g + i_ti * H * K + o_k
        b_gn = tl.load(p_gn, mask=m_k, other=0).to(tl.float32)[None, :]
        b_gap = tl.zeros([BK], tl.float32)
        for j in range(i_i):
            i_j = j if SAFE_GATE else i_i - 1 - j
            o_j = i_t * BT + i_j * BC + o_i
            m_j = o_j < T
            m_jk = m_j[:, None] & m_k[None, :]
            m_dj = m_c[:, None] & ((i_j * BC + o_i)[None, :] < BT)
            p_k = k + o_j[:, None] * (H * K) + o_k[None, :]
            p_gk = g + o_j[:, None] * (H * K) + o_k[None, :]
            p_dAqk = dAqk + o_c[:, None] * (H * BT) + (i_j * BC + o_i)[None, :]
            p_dAkk = dAkk + o_c[:, None] * (H * BT) + (i_j * BC + o_i)[None, :]
            b_kj = tl.load(p_k, mask=m_jk, other=0.0)
            b_gk = tl.load(p_gk, mask=m_jk, other=0.0)
            b_kg = b_kj * exp2(b_gn - b_gk)
            if not SAFE_GATE:
                if PRECOMPUTED_SCANS:
                    b_gkj = tl.load(g_local_suffix + o_j[:, None] * H * K + o_k[None, :], mask=m_jk, other=0)
                else:
                    b_gkj = gdn2_local_log_cumsum(g_raw, i_t * BT + i_j * BC, i_t * BT + (i_j + 1) * BC, o_k, H, K, BC, True)
                b_kg = b_kj * exp2(b_gkj + b_gap[None, :])
                b_raw = tl.load(g_raw + o_j[:, None] * H * K + o_k[None, :], mask=m_jk, other=0).to(tl.float32)
                b_gap += tl.sum(b_raw, axis=0) * RCP_LN2
            b_dAqk = tl.load(p_dAqk, mask=m_dj, other=0.0)
            b_dAkk = tl.load(p_dAkk, mask=m_dj, other=0.0)
            b_dq2 = tl.dot(b_dAqk, b_kg, b_dq2)
            b_dk2 = tl.dot(b_dAkk, b_kg, b_dk2)
        b_gqn = exp2(b_g - b_gn)
        if not SAFE_GATE:
            if PRECOMPUTED_SCANS:
                b_gp = tl.load(g_local_prefix + o_c[:, None] * H * K + o_k[None, :], mask=m_kc, other=0)
            else:
                b_gp = gdn2_local_log_cumsum(g_raw, i_ti, min(i_ti + BC, T), o_k, H, K, BC)
            b_gqn = exp2(b_gp)
        b_dq2 *= b_gqn
        b_dk2 *= b_gqn

    m_dA = (i_ti + o_i) < T
    o_dA = (i_ti + o_i) * H * BT + i_i * BC

    p_q = q + o_c[:, None] * (H * K) + o_k[None, :]
    p_k = k + o_c[:, None] * (H * K) + o_k[None, :]
    b_q = tl.load(p_q, mask=m_kc, other=0.0)
    b_k = tl.load(p_k, mask=m_kc, other=0.0)

    if SAFE_GATE:
        if USE_GATHER:
            b_gn = gather(b_g, tl.zeros([1, BK], dtype=tl.int16), axis=0)
        else:
            p_gn = g + i_ti * H * K + o_k
            b_gn = tl.load(p_gn, mask=m_k, other=0)[None, :]
        b_gn = b_gn - 0.5 * (BC - 1) * GATE_SHIFT

        m_dd = m_c[:, None] & ((i_i * BC + o_i)[None, :] < BT)
        p_dAqk = dAqk + o_c[:, None] * (H * BT) + (i_i * BC + o_i)[None, :]
        p_dAkk = dAkk + o_c[:, None] * (H * BT) + (i_i * BC + o_i)[None, :]
        b_dAqk_diag_qk = tl.load(p_dAqk, mask=m_dd, other=0.0).to(tl.float32)
        b_dAkk_diag_qk = tl.load(p_dAkk, mask=m_dd, other=0.0).to(tl.float32)

        m_i_diag_qk = (o_i[:, None] >= o_i[None, :]) & ((i_ti + o_i[:, None]) < T) & ((i_ti + o_i[None, :]) < T)
        m_j_diag_qk = (i_ti + o_i[:, None]) < T

        b_dAqk_diag_qk = tl.where(m_i_diag_qk, b_dAqk_diag_qk, 0.)
        b_dAkk_diag_qk = tl.where(m_i_diag_qk, b_dAkk_diag_qk, 0.)
        b_g_diag_qk = tl.where(m_j_diag_qk, b_g - b_gn, 0.)
        exp_b_g_diag_qk = tl.where(m_j_diag_qk, exp2(b_g_diag_qk), 0.)
        exp_neg_b_g_diag_qk = tl.where(m_j_diag_qk, exp2(-b_g_diag_qk), 0.)

        b_k_exp_diag_qk = b_k * exp_neg_b_g_diag_qk
        b_dq2 += tl.dot(b_dAqk_diag_qk, b_k_exp_diag_qk, input_precision=SAFE_GATE_DOT_PRECISION) * exp_b_g_diag_qk
        b_dk2 += tl.dot(b_dAkk_diag_qk, b_k_exp_diag_qk, input_precision=SAFE_GATE_DOT_PRECISION) * exp_b_g_diag_qk
    elif PRECOMPUTED_SCANS:
        o_diag = o_c[:, None] * H * K + o_k[None, :]
        b_dq2 += tl.load(dq_diagonal + o_diag, mask=m_kc, other=0)
        b_dk2 += tl.load(dk_diagonal + o_diag, mask=m_kc, other=0)
    else:
        b_interval = tl.zeros([BC, BK], tl.float32)
        for j in range(min(BC, T - i_ti) - 1, -1, -1):
            b_dAqk = tl.load(dAqk + o_dA + j, mask=m_dA, other=0)
            b_dAkk = tl.load(dAkk + o_dA + j, mask=m_dA, other=0)
            b_kj = tl.load(k + (i_ti + j) * H * K + o_k, mask=m_k, other=0).to(tl.float32)
            b_gj = tl.load(g_raw + (i_ti + j) * H * K + o_k, mask=m_k, other=0).to(tl.float32)
            m_i = o_i[:, None] >= j
            b_gqk = exp2(b_interval * RCP_LN2)
            b_dq2 += tl.where(m_i, b_dAqk[:, None] * b_kj[None, :] * b_gqk, 0.)
            b_dk2 += tl.where(m_i, b_dAkk[:, None] * b_kj[None, :] * b_gqk, 0.)
            b_interval += tl.where(m_i, b_gj[None, :], 0.)

    # db gets the elementwise b * k contribution from dk2 (before b is folded
    # back into dk2 itself); then dk2 is rescaled by the channel-wise gate.
    b_db_tile = b_dk2 * b_k
    b_dk2 = b_dk2 * b_b

    o_db = tl.arange(0, BK)
    m_db = m_c[:, None] & (o_db[None, :] < BK)
    p_dq = dq + o_c[:, None] * (H * K) + o_k[None, :]
    p_dq2 = dq2 + o_c[:, None] * (H * K) + o_k[None, :]
    p_db = db + o_c[:, None] * (H * BK) + o_db[None, :]

    b_dg2 = b_q * b_dq2
    b_dq2 = b_dq2 + tl.load(p_dq, mask=m_kc, other=0.0)
    tl.store(p_dq2, b_dq2.to(p_dq2.dtype.element_ty), mask=m_kc)
    tl.store(p_db, b_db_tile.to(p_db.dtype.element_ty), mask=m_db)

    tl.debug_barrier()
    b_dkt = tl.zeros([BC, BK], dtype=tl.float32)

    NC = min(NC, tl.cdiv(T - i_t * BT, BC))
    if i_i < NC - 1:
        p_gn = g + (min(i_ti + BC, T) - 1) * H * K + o_k
        b_gn = tl.load(p_gn, mask=m_k, other=0).to(tl.float32)[None, :]
        b_gap = tl.zeros([BK], tl.float32)
        for i_j in range(i_i + 1, NC):
            o_j = i_t * BT + i_j * BC + o_i
            m_j = o_j < T
            m_jk = m_j[:, None] & m_k[None, :]
            m_dj = ((i_i * BC + o_i)[:, None] < BT) & m_j[None, :]
            p_q = q + o_j[:, None] * (H * K) + o_k[None, :]
            p_k = k + o_j[:, None] * (H * K) + o_k[None, :]
            p_gk = g + o_j[:, None] * (H * K) + o_k[None, :]
            p_bj = b + o_j[:, None] * (H * K) + o_k[None, :]
            p_dAqk = dAqk + (i_i * BC + o_i)[:, None] + o_j[None, :] * (H * BT)
            p_dAkk = dAkk + (i_i * BC + o_i)[:, None] + o_j[None, :] * (H * BT)
            b_bj = tl.load(p_bj, mask=m_jk, other=0.0)
            b_qj = tl.load(p_q, mask=m_jk, other=0.0)
            b_kbj = tl.load(p_k, mask=m_jk, other=0.0) * b_bj
            b_gk = tl.load(p_gk, mask=m_jk, other=0.0).to(tl.float32)
            b_dAqk = tl.load(p_dAqk, mask=m_dj, other=0.0)
            b_dAkk = tl.load(p_dAkk, mask=m_dj, other=0.0)
            b_gkn = exp2(b_gk - b_gn)
            if not SAFE_GATE:
                if PRECOMPUTED_SCANS:
                    b_gqj = tl.load(g_local_prefix + o_j[:, None] * H * K + o_k[None, :], mask=m_jk, other=0)
                else:
                    b_gqj = gdn2_local_log_cumsum(g_raw, i_t * BT + i_j * BC, min(i_t * BT + (i_j + 1) * BC, T), o_k, H, K, BC)
                b_gkn = exp2(b_gqj + b_gap[None, :])
                b_raw = tl.load(g_raw + o_j[:, None] * H * K + o_k[None, :], mask=m_jk, other=0).to(tl.float32)
                b_gap += tl.sum(b_raw, axis=0) * RCP_LN2
            b_qg = b_qj * tl.where(m_j[:, None], b_gkn, 0)
            b_kbg = b_kbj * tl.where(m_j[:, None], b_gkn, 0)
            b_dkt = tl.dot(b_dAqk, b_qg, b_dkt)
            b_dkt = tl.dot(b_dAkk, b_kbg, b_dkt)
        if SAFE_GATE:
            b_dkt *= exp2(b_gn - b_g)
        else:
            if PRECOMPUTED_SCANS:
                b_gs = tl.load(g_local_suffix + o_c[:, None] * H * K + o_k[None, :], mask=m_kc, other=0)
            else:
                b_gs = gdn2_local_log_cumsum(g_raw, i_ti, min(i_ti + BC, T), o_k, H, K, BC, True)
            b_dkt *= exp2(b_gs)

    o_dA = i_ti * H * BT + i_i * BC + o_i
    p_qj = q + i_ti * H * K + o_k
    p_kj = k + i_ti * H * K + o_k
    p_bj_ptr = b + i_ti * H * K + o_k

    if SAFE_GATE:
        if USE_GATHER:
            b_gn = gather(b_g, tl.zeros([1, BK], dtype=tl.int16), axis=0)
        else:
            p_gn = g + i_ti * H * K + o_k
            b_gn = tl.load(p_gn, mask=m_k, other=0).to(tl.float32)[None, :]
        b_gn = b_gn - 0.5 * (BC - 1) * GATE_SHIFT
        p_q = q + o_c[:, None] * (H * K) + o_k[None, :]
        b_q = tl.load(p_q, mask=m_kc, other=0.0)
        m_dk = ((i_i * BC + o_i)[:, None] < BT) & m_c[None, :]
        p_dAqk = dAqk + (i_i * BC + o_i)[:, None] + o_c[None, :] * (H * BT)
        p_dAkk = dAkk + (i_i * BC + o_i)[:, None] + o_c[None, :] * (H * BT)
        b_dAqk_diag_kk = tl.load(p_dAqk, mask=m_dk, other=0.0).to(tl.float32)
        b_dAkk_diag_kk = tl.load(p_dAkk, mask=m_dk, other=0.0).to(tl.float32)

        m_i_diag_kk = (o_i[:, None] <= o_i[None, :]) & ((i_ti + o_i[:, None]) < T) & ((i_ti + o_i[None, :]) < T)
        m_j_diag_kk = (i_ti + o_i[:, None]) < T

        b_dAqk_diag_kk = tl.where(m_i_diag_kk, b_dAqk_diag_kk, 0.)
        b_dAkk_diag_kk = tl.where(m_i_diag_kk, b_dAkk_diag_kk, 0.)
        b_g_diag_kk = tl.where(m_j_diag_kk, b_g - b_gn, 0.)
        exp_b_g_diag_kk = tl.where(m_j_diag_kk, exp2(b_g_diag_kk), 0.)
        exp_neg_b_g_diag_kk = tl.where(m_j_diag_kk, exp2(-b_g_diag_kk), 0.)

        b_q_exp = b_q * exp_b_g_diag_kk
        b_kb_exp = b_k * b_b * exp_b_g_diag_kk

        b_dkt += tl.dot(b_dAqk_diag_kk, b_q_exp, input_precision=SAFE_GATE_DOT_PRECISION) * exp_neg_b_g_diag_kk
        b_dkt += tl.dot(b_dAkk_diag_kk, b_kb_exp, input_precision=SAFE_GATE_DOT_PRECISION) * exp_neg_b_g_diag_kk
    elif PRECOMPUTED_SCANS:
        o_diag = o_c[:, None] * H * K + o_k[None, :]
        b_dkt += tl.load(dkt_diagonal + o_diag, mask=m_kc, other=0)
    else:
        b_interval = tl.zeros([BC, BK], tl.float32)
        for j in range(0, min(BC, T - i_ti)):
            b_dAqk = tl.load(dAqk + o_dA + j * H * BT)
            b_dAkk = tl.load(dAkk + o_dA + j * H * BT)
            b_qj = tl.load(p_qj, mask=m_k, other=0).to(tl.float32)
            b_kj = tl.load(p_kj, mask=m_k, other=0).to(tl.float32)
            b_bj = tl.load(p_bj_ptr, mask=m_k, other=0).to(tl.float32)
            b_gj = tl.load(g_raw + (i_ti + j) * H * K + o_k, mask=m_k, other=0).to(tl.float32)
            b_interval += tl.where(o_i[:, None] < j, b_gj[None, :], 0.)
            b_kbj = b_kj * b_bj
            m_i = o_i[:, None] <= j
            b_gkq = exp2(b_interval * RCP_LN2)
            b_dkt += tl.where(m_i, b_dAqk[:, None] * b_qj[None, :] * b_gkq, 0.)
            b_dkt += tl.where(m_i, b_dAkk[:, None] * b_kbj[None, :] * b_gkq, 0.)

            p_qj += H * K
            p_kj += H * K
            p_bj_ptr += H * K

    p_dk = dk + o_c[:, None] * (H * K) + o_k[None, :]
    p_dk2 = dk2 + o_c[:, None] * (H * K) + o_k[None, :]
    p_dg = dg + o_c[:, None] * (H * K) + o_k[None, :]
    p_dg2 = dg2 + o_c[:, None] * (H * K) + o_k[None, :]

    b_dg2 += (b_dk2 - b_dkt) * b_k + tl.load(p_dg, mask=m_kc, other=0.0)
    b_dk2 += tl.load(p_dk, mask=m_kc, other=0.0)
    b_dk2 += b_dkt

    tl.store(p_dk2, b_dk2.to(p_dk2.dtype.element_ty), mask=m_kc)
    tl.store(p_dg2, b_dg2.to(p_dg2.dtype.element_ty), mask=m_kc)


def chunk_gdn2_bwd_intra(
    q: torch.Tensor,
    k: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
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
    g_raw: torch.Tensor | None = None,
):
    """Intra-chunk backward: q, k, g, b contributions from dAqk, dAkk.

    Adds the intra-chunk piece of db (channel-wise, K-dim) to the running ``db``
    accumulator passed in.
    """
    B, T, H, K = k.shape
    BT = chunk_size
    BC = min(16, BT)
    # Keep the raw-log backward key tile consistent with its local scans.
    max_bk = 16 if IS_NPU and not safe_gate else 32
    BK = min(max_bk, triton.next_power_of_2(K))

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    NC = triton.cdiv(BT, BC)
    NK = triton.cdiv(K, BK)

    g_local_prefix, g_local_suffix = None, None
    dq_diagonal, dk_diagonal, dkt_diagonal = None, None, None
    if IS_NPU and not safe_gate:
        g_local_prefix, g_local_suffix = gdn2_local_log_scans(g_raw, cu_seqlens, chunk_indices, BT, BC, BK)
        dq_diagonal, dk_diagonal, dkt_diagonal = gdn2_bwd_diagonal_precompute(
            q=q,
            k=k,
            b=b,
            g_raw=g_raw,
            dAqk=dAqk,
            dAkk=dAkk,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=BT,
            subchunk_size=BC,
            key_tile_size=BK,
        )

    dq2 = torch.empty_like(q)
    dk2 = torch.empty_like(k)
    db2 = q.new_empty(NK, B, T, H, BK, dtype=torch.float32)
    dg2 = torch.empty_like(dg, dtype=torch.float32)

    grid = (NK * NC * NT, B * H)
    chunk_gdn2_bwd_kernel_intra[grid](
        q=q,
        k=k,
        g=g,
        g_raw=g_raw,
        g_local_prefix=g_local_prefix,
        g_local_suffix=g_local_suffix,
        dq_diagonal=dq_diagonal,
        dk_diagonal=dk_diagonal,
        dkt_diagonal=dkt_diagonal,
        b=b,
        dAqk=dAqk,
        dAkk=dAkk,
        dq=dq,
        dq2=dq2,
        dk=dk,
        dk2=dk2,
        dg=dg,
        dg2=dg2,
        db=db2,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        B=B,
        T=T,
        H=H,
        K=K,
        BT=BT,
        BC=BC,
        BK=BK,
        NC=NC,
        SAFE_GATE=safe_gate,
        GATE_SHIFT=(-lower_bound if lower_bound is not None else 2.) * RCP_LN2,
        USE_GATHER=IS_GATHER_SUPPORTED,
    )
    dq = dq2
    dk = dk2
    db2_combined = db2.permute(1, 2, 3, 0, 4).contiguous().reshape(B, T, H, NK * BK)[..., :K]
    db = db.add_(db2_combined)
    dg = dg2
    return dq, dk, db, dg
