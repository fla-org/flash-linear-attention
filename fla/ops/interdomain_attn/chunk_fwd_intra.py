# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from __future__ import annotations

import triton
import triton.language as tl

from fla.ops.utils.op import exp, unflatten_program_id
from fla.utils import autotune_cache_kwargs

NUM_WARPS = [4, 8]


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.autotune(
    configs=[
        triton.Config({}, num_warps=w, num_stages=1)
        for w in NUM_WARPS
    ],
    key=['BK', 'BM'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T', 'Hkv', 'K', 'M'])
def chunk_interdomain_attn_fwd_a_kernel(
    q,
    k,
    log_decay,
    h_k_all_r,
    h_k_all_i,
    a_r,
    a_i,
    cu_seqlens,
    chunk_indices,
    T,
    Hkv,
    K,
    M,
    H: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BM: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    H_64 = tl.cast(H, tl.int64)
    Hkv_64 = tl.cast(Hkv, tl.int64)
    K_64 = tl.cast(K, tl.int64)
    M_64 = tl.cast(M, tl.int64)
    G_64 = H_64 // Hkv_64

    i_h, i_chunk = unflatten_program_id(H)
    i_kv = i_h // G_64

    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_chunk * 2).to(tl.int64)
        i_t = tl.load(chunk_indices + i_chunk * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        seg_len = eos - bos
    else:
        T_64 = tl.cast(T, tl.int64)
        nt_seq = tl.cdiv(T_64, BT)
        i_n = i_chunk // nt_seq
        i_t = i_chunk % nt_seq
        bos = i_n * T_64
        seg_len = T_64

    t_start = i_t * BT
    chunk_len = tl.minimum(BT, seg_len - t_start)
    o_j = tl.arange(0, BT).to(tl.int64)
    m_j = o_j < chunk_len
    t_abs = bos + t_start + o_j

    b_A = tl.zeros((BT, BT), dtype=tl.float32)
    for k_start in range(0, K, BK):
        o_k = tl.cast(k_start, tl.int64) + tl.arange(0, BK).to(tl.int64)
        m_k = o_k < K_64
        p_q = q + (t_abs[:, None] * H_64 + i_h) * K_64 + o_k[None, :]
        p_k = k + (t_abs[:, None] * Hkv_64 + i_kv) * K_64 + o_k[None, :]
        b_q = tl.load(p_q, mask=m_j[:, None] & m_k[None, :], other=0.0).to(tl.float32)
        b_k = tl.load(p_k, mask=m_j[:, None] & m_k[None, :], other=0.0).to(tl.float32)
        b_A += tl.dot(b_q, tl.trans(b_k), input_precision='ieee')

    # index the causal Gram matrix by lag, b_L[j, d] = b_A[j, j - d] for 0 <= d <= j < chunk_len.
    o_j32 = tl.arange(0, BT)
    m_causal = (o_j32[:, None] >= o_j32[None, :]) & m_j[:, None]
    lag_idx = tl.where(m_causal, o_j32[:, None] - o_j32[None, :], 0)
    b_L = tl.where(m_causal, tl.gather(b_A, lag_idx, axis=1), 0.0)

    d_f = o_j32.to(tl.float32)[:, None]
    p1_f = (o_j32 + 1).to(tl.float32)[:, None]
    h_base = (i_chunk * Hkv_64 + i_kv) * K_64 * M_64

    for m_start in range(0, M, BM):
        o_m = tl.cast(m_start, tl.int64) + tl.arange(0, BM).to(tl.int64)
        m_m = o_m < M_64
        p_ell = log_decay + (i_kv * M_64 + o_m) * 2
        ell_r = tl.load(p_ell, mask=m_m, other=0.0).to(tl.float32)
        ell_i = tl.load(p_ell + 1, mask=m_m, other=0.0).to(tl.float32)

        mag_d = exp(d_f * ell_r[None, :])
        ang_d = d_f * ell_i[None, :]
        b_dr = tl.where(m_m[None, :], mag_d * tl.cos(ang_d), 0.0)
        b_di = tl.where(m_m[None, :], mag_d * tl.sin(ang_d), 0.0)

        b_ar = tl.dot(b_L, b_dr, input_precision='ieee')
        b_ai = tl.dot(b_L, b_di, input_precision='ieee')

        b_pr = tl.zeros((BT, BM), dtype=tl.float32)
        b_pi = tl.zeros((BT, BM), dtype=tl.float32)
        for k_start in range(0, K, BK):
            o_k = tl.cast(k_start, tl.int64) + tl.arange(0, BK).to(tl.int64)
            m_k = o_k < K_64
            p_q = q + (t_abs[:, None] * H_64 + i_h) * K_64 + o_k[None, :]
            b_q = tl.load(p_q, mask=m_j[:, None] & m_k[None, :], other=0.0).to(tl.float32)
            p_h = h_base + o_k[:, None] * M_64 + o_m[None, :]
            m_km = m_k[:, None] & m_m[None, :]
            b_hr = tl.load(h_k_all_r + p_h, mask=m_km, other=0.0).to(tl.float32)
            b_hi = tl.load(h_k_all_i + p_h, mask=m_km, other=0.0).to(tl.float32)
            b_pr += tl.dot(b_q, b_hr, input_precision='ieee')
            b_pi += tl.dot(b_q, b_hi, input_precision='ieee')

        mag_s = exp(p1_f * ell_r[None, :])
        ang_s = p1_f * ell_i[None, :]
        b_sr = tl.where(m_m[None, :], mag_s * tl.cos(ang_s), 0.0)
        b_si = tl.where(m_m[None, :], mag_s * tl.sin(ang_s), 0.0)

        b_ar += b_pr * b_sr - b_pi * b_si
        b_ai += b_pr * b_si + b_pi * b_sr

        p_a = (t_abs[:, None] * H_64 + i_h) * M_64 + o_m[None, :]
        m_jm = m_j[:, None] & m_m[None, :]
        tl.store(a_r + p_a, b_ar, mask=m_jm)
        tl.store(a_i + p_a, b_ai, mask=m_jm)


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.autotune(
    configs=[
        triton.Config({}, num_warps=w, num_stages=1)
        for w in NUM_WARPS
    ],
    key=['BV', 'BM'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T', 'Hkv', 'V', 'M'])
def chunk_interdomain_attn_fwd_o_kernel(
    v,
    beta_r,
    beta_i,
    log_decay,
    h_v_all_r,
    h_v_all_i,
    o,
    cu_seqlens,
    chunk_indices,
    T,
    Hkv,
    V,
    M,
    H: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    BM: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    H_64 = tl.cast(H, tl.int64)
    Hkv_64 = tl.cast(Hkv, tl.int64)
    V_64 = tl.cast(V, tl.int64)
    M_64 = tl.cast(M, tl.int64)
    G_64 = H_64 // Hkv_64

    i_h, i_chunk = unflatten_program_id(H)
    i_kv = i_h // G_64

    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_chunk * 2).to(tl.int64)
        i_t = tl.load(chunk_indices + i_chunk * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        seg_len = eos - bos
    else:
        T_64 = tl.cast(T, tl.int64)
        nt_seq = tl.cdiv(T_64, BT)
        i_n = i_chunk // nt_seq
        i_t = i_chunk % nt_seq
        bos = i_n * T_64
        seg_len = T_64

    t_start = i_t * BT
    chunk_len = tl.minimum(BT, seg_len - t_start)
    o_j = tl.arange(0, BT).to(tl.int64)
    o_j32 = tl.arange(0, BT)
    m_j = o_j < chunk_len
    t_abs = bos + t_start + o_j

    d_f = o_j32.to(tl.float32)[:, None]
    p1_f = (o_j32 + 1).to(tl.float32)[:, None]

    # intra-chunk lag weights M_beta[j, d] = 2 Re sum_m beta[j, m] * lam_m^d.
    b_M = tl.zeros((BT, BT), dtype=tl.float32)
    for m_start in range(0, M, BM):
        o_m = tl.cast(m_start, tl.int64) + tl.arange(0, BM).to(tl.int64)
        m_m = o_m < M_64
        p_b = (t_abs[:, None] * H_64 + i_h) * M_64 + o_m[None, :]
        m_jm = m_j[:, None] & m_m[None, :]
        b_br = tl.load(beta_r + p_b, mask=m_jm, other=0.0).to(tl.float32)
        b_bi = tl.load(beta_i + p_b, mask=m_jm, other=0.0).to(tl.float32)

        p_ell = log_decay + (i_kv * M_64 + o_m) * 2
        ell_r = tl.load(p_ell, mask=m_m, other=0.0).to(tl.float32)
        ell_i = tl.load(p_ell + 1, mask=m_m, other=0.0).to(tl.float32)
        mag_d = exp(d_f * ell_r[None, :])
        ang_d = d_f * ell_i[None, :]
        b_dr = tl.where(m_m[None, :], mag_d * tl.cos(ang_d), 0.0)
        b_di = tl.where(m_m[None, :], mag_d * tl.sin(ang_d), 0.0)

        b_M += 2.0 * (
            tl.dot(b_br, tl.trans(b_dr), input_precision='ieee')
            - tl.dot(b_bi, tl.trans(b_di), input_precision='ieee')
        )

    m_causal = (o_j32[:, None] >= o_j32[None, :]) & m_j[:, None]
    lag_idx = tl.where(m_causal, o_j32[:, None] - o_j32[None, :], 0)
    b_W = tl.where(m_causal, tl.gather(b_M, lag_idx, axis=1), 0.0)

    hv_base = (i_chunk * Hkv_64 + i_kv) * M_64 * V_64
    for v_start in range(0, V, BV):
        o_v = tl.cast(v_start, tl.int64) + tl.arange(0, BV).to(tl.int64)
        m_v = o_v < V_64
        p_v = v + (t_abs[:, None] * Hkv_64 + i_kv) * V_64 + o_v[None, :]
        b_v = tl.load(p_v, mask=m_j[:, None] & m_v[None, :], other=0.0).to(tl.float32)
        b_o = tl.dot(b_W, b_v, input_precision='ieee')

        for m_start in range(0, M, BM):
            o_m = tl.cast(m_start, tl.int64) + tl.arange(0, BM).to(tl.int64)
            m_m = o_m < M_64
            p_b = (t_abs[:, None] * H_64 + i_h) * M_64 + o_m[None, :]
            m_jm = m_j[:, None] & m_m[None, :]
            b_br = tl.load(beta_r + p_b, mask=m_jm, other=0.0).to(tl.float32)
            b_bi = tl.load(beta_i + p_b, mask=m_jm, other=0.0).to(tl.float32)

            p_ell = log_decay + (i_kv * M_64 + o_m) * 2
            ell_r = tl.load(p_ell, mask=m_m, other=0.0).to(tl.float32)
            ell_i = tl.load(p_ell + 1, mask=m_m, other=0.0).to(tl.float32)
            mag_s = exp(p1_f * ell_r[None, :])
            ang_s = p1_f * ell_i[None, :]
            b_sr = tl.where(m_m[None, :], mag_s * tl.cos(ang_s), 0.0)
            b_si = tl.where(m_m[None, :], mag_s * tl.sin(ang_s), 0.0)

            b_bsr = b_br * b_sr - b_bi * b_si
            b_bsi = b_br * b_si + b_bi * b_sr

            p_hv = hv_base + o_m[:, None] * V_64 + o_v[None, :]
            m_mv = m_m[:, None] & m_v[None, :]
            b_hvr = tl.load(h_v_all_r + p_hv, mask=m_mv, other=0.0).to(tl.float32)
            b_hvi = tl.load(h_v_all_i + p_hv, mask=m_mv, other=0.0).to(tl.float32)

            b_o += 2.0 * (
                tl.dot(b_bsr, b_hvr, input_precision='ieee')
                - tl.dot(b_bsi, b_hvi, input_precision='ieee')
            )

        p_o = o + (t_abs[:, None] * H_64 + i_h) * V_64 + o_v[None, :]
        tl.store(p_o, b_o.to(o.dtype.element_ty), mask=m_j[:, None] & m_v[None, :])
