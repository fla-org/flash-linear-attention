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
    key=['BV', 'BM'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T', 'Hkv', 'V', 'M'])
def chunk_interdomain_attn_bwd_dbeta_kernel(
    do,
    v,
    beta_r,
    beta_i,
    log_decay,
    h_v_all_r,
    h_v_all_i,
    d_beta_r,
    d_beta_i,
    dlog_decay_vo,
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

    b_A = tl.zeros((BT, BT), dtype=tl.float32)
    for v_start in range(0, V, BV):
        o_v = tl.cast(v_start, tl.int64) + tl.arange(0, BV).to(tl.int64)
        m_v = o_v < V_64
        p_do = do + (t_abs[:, None] * H_64 + i_h) * V_64 + o_v[None, :]
        p_v = v + (t_abs[:, None] * Hkv_64 + i_kv) * V_64 + o_v[None, :]
        b_do = tl.load(p_do, mask=m_j[:, None] & m_v[None, :], other=0.0).to(tl.float32)
        b_v = tl.load(p_v, mask=m_j[:, None] & m_v[None, :], other=0.0).to(tl.float32)
        b_A += tl.dot(b_do, tl.trans(b_v), input_precision='ieee')

    m_causal = (o_j32[:, None] >= o_j32[None, :]) & m_j[:, None]
    lag_idx = tl.where(m_causal, o_j32[:, None] - o_j32[None, :], 0)
    b_L = tl.where(m_causal, tl.gather(b_A, lag_idx, axis=1), 0.0)

    d_f = o_j32.to(tl.float32)[:, None]
    p1_f = (o_j32 + 1).to(tl.float32)[:, None]
    hv_base = (i_chunk * Hkv_64 + i_kv) * M_64 * V_64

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

        b_dbr = 2.0 * tl.dot(b_L, b_dr, input_precision='ieee')
        b_dbi = -2.0 * tl.dot(b_L, b_di, input_precision='ieee')

        b_sr_acc = tl.zeros((BT, BM), dtype=tl.float32)
        b_si_acc = tl.zeros((BT, BM), dtype=tl.float32)
        for v_start in range(0, V, BV):
            o_v = tl.cast(v_start, tl.int64) + tl.arange(0, BV).to(tl.int64)
            m_v = o_v < V_64
            p_do = do + (t_abs[:, None] * H_64 + i_h) * V_64 + o_v[None, :]
            b_do = tl.load(p_do, mask=m_j[:, None] & m_v[None, :], other=0.0).to(tl.float32)
            p_hv = hv_base + o_m[:, None] * V_64 + o_v[None, :]
            m_mv = m_m[:, None] & m_v[None, :]
            b_hvr = tl.load(h_v_all_r + p_hv, mask=m_mv, other=0.0).to(tl.float32)
            b_hvi = tl.load(h_v_all_i + p_hv, mask=m_mv, other=0.0).to(tl.float32)
            b_sr_acc += tl.dot(b_do, tl.trans(b_hvr), input_precision='ieee')
            b_si_acc -= tl.dot(b_do, tl.trans(b_hvi), input_precision='ieee')

        mag_s = exp(p1_f * ell_r[None, :])
        ang_s = p1_f * ell_i[None, :]
        b_sr = tl.where(m_m[None, :], mag_s * tl.cos(ang_s), 0.0)
        b_si = tl.where(m_m[None, :], mag_s * tl.sin(ang_s), 0.0)

        b_db_inter_r = 2.0 * (b_sr_acc * b_sr + b_si_acc * b_si)
        b_db_inter_i = 2.0 * (b_si_acc * b_sr - b_sr_acc * b_si)

        b_dbr += b_db_inter_r
        b_dbi += b_db_inter_i

        p_b = (t_abs[:, None] * H_64 + i_h) * M_64 + o_m[None, :]
        m_jm = m_j[:, None] & m_m[None, :]
        tl.store(d_beta_r + p_b, b_dbr, mask=m_jm)
        tl.store(d_beta_i + p_b, b_dbi, mask=m_jm)

        b_br = tl.load(beta_r + p_b, mask=m_jm, other=0.0).to(tl.float32)
        b_bi = tl.load(beta_i + p_b, mask=m_jm, other=0.0).to(tl.float32)

        gc_r = tl.sum(p1_f * (b_db_inter_r * b_br + b_db_inter_i * b_bi), axis=0)
        gc_i = tl.sum(p1_f * (b_db_inter_i * b_br - b_db_inter_r * b_bi), axis=0)

        b_gr = 2.0 * tl.dot(tl.trans(b_L), b_br, input_precision='ieee')
        b_gi = -2.0 * tl.dot(tl.trans(b_L), b_bi, input_precision='ieee')
        gd_r = tl.sum(d_f * (b_gr * b_dr + b_gi * b_di), axis=0)
        gd_i = tl.sum(d_f * (b_gi * b_dr - b_gr * b_di), axis=0)

        p_dl = dlog_decay_vo + ((i_chunk * H_64 + i_h) * M_64 + o_m) * 2
        tl.store(p_dl, gc_r + gd_r, mask=m_m)
        tl.store(p_dl + 1, gc_i + gd_i, mask=m_m)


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
@triton.jit(do_not_specialize=['T', 'H', 'V', 'M'])
def chunk_interdomain_attn_bwd_dv_kernel(
    do,
    v,
    beta_r,
    beta_i,
    log_decay,
    h_v_all_r,
    h_v_all_i,
    dh_v_all_r,
    dh_v_all_i,
    dv,
    dlog_decay_vs,
    cu_seqlens,
    chunk_indices,
    T,
    H,
    V,
    M,
    NV: tl.constexpr,
    Hkv: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    BM: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_v, i_kv, i_chunk = unflatten_program_id(NV, Hkv)
    H_64 = tl.cast(H, tl.int64)
    Hkv_64 = tl.cast(Hkv, tl.int64)
    V_64 = tl.cast(V, tl.int64)
    M_64 = tl.cast(M, tl.int64)
    G = H // Hkv
    G_64 = H_64 // Hkv_64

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

    o_v = i_v * BV + tl.arange(0, BV).to(tl.int64)
    m_v = o_v < V_64
    m_jv = m_j[:, None] & m_v[None, :]
    p_v = v + (t_abs[:, None] * Hkv_64 + i_kv) * V_64 + o_v[None, :]
    b_v = tl.load(p_v, mask=m_jv, other=0.0).to(tl.float32)

    d_f = o_j32.to(tl.float32)[:, None]
    p_u_f = tl.maximum(chunk_len - 1 - o_j, 0).to(tl.float32)[:, None]
    cl_f = chunk_len.to(tl.float32)
    hv_base = (i_chunk * Hkv_64 + i_kv) * M_64 * V_64

    b_dv = tl.zeros((BT, BV), dtype=tl.float32)
    for m_start in range(0, M, BM):
        o_m = tl.cast(m_start, tl.int64) + tl.arange(0, BM).to(tl.int64)
        m_m = o_m < M_64
        m_mv = m_m[:, None] & m_v[None, :]
        p_ell = log_decay + (i_kv * M_64 + o_m) * 2
        ell_r = tl.load(p_ell, mask=m_m, other=0.0).to(tl.float32)
        ell_i = tl.load(p_ell + 1, mask=m_m, other=0.0).to(tl.float32)

        mag_w = exp(p_u_f * ell_r[None, :])
        ang_w = p_u_f * ell_i[None, :]
        m_jm = m_j[:, None] & m_m[None, :]
        b_wr = tl.where(m_jm, mag_w * tl.cos(ang_w), 0.0)
        b_wi = tl.where(m_jm, mag_w * tl.sin(ang_w), 0.0)

        p_hv = hv_base + o_m[:, None] * V_64 + o_v[None, :]
        b_dhr = tl.load(dh_v_all_r + p_hv, mask=m_mv, other=0.0).to(tl.float32)
        b_dhi = tl.load(dh_v_all_i + p_hv, mask=m_mv, other=0.0).to(tl.float32)
        b_hvr = tl.load(h_v_all_r + p_hv, mask=m_mv, other=0.0).to(tl.float32)
        b_hvi = tl.load(h_v_all_i + p_hv, mask=m_mv, other=0.0).to(tl.float32)

        b_dv += (
            tl.dot(b_wr, b_dhr, input_precision='ieee')
            + tl.dot(b_wi, b_dhi, input_precision='ieee')
        )

        # both the incoming state and the writes within this chunk depend on the decay
        mag_l = exp(cl_f * ell_r)
        lam_r = tl.where(m_m, mag_l * tl.cos(cl_f * ell_i), 0.0)
        lam_i = tl.where(m_m, mag_l * tl.sin(cl_f * ell_i), 0.0)
        pa_r = tl.sum(b_dhr * b_hvr + b_dhi * b_hvi, axis=1)
        pa_i = tl.sum(b_dhi * b_hvr - b_dhr * b_hvi, axis=1)
        ga_r = cl_f * (pa_r * lam_r + pa_i * lam_i)
        ga_i = cl_f * (pa_i * lam_r - pa_r * lam_i)

        b_sr = tl.dot(b_v, tl.trans(b_dhr), input_precision='ieee')
        b_si = tl.dot(b_v, tl.trans(b_dhi), input_precision='ieee')
        gb_r = tl.sum(p_u_f * (b_sr * b_wr + b_si * b_wi), axis=0)
        gb_i = tl.sum(p_u_f * (b_si * b_wr - b_sr * b_wi), axis=0)

        p_dl = dlog_decay_vs + (((i_chunk * Hkv_64 + i_kv) * NV + i_v) * M_64 + o_m) * 2
        tl.store(p_dl, ga_r + gb_r, mask=m_m)
        tl.store(p_dl + 1, ga_i + gb_i, mask=m_m)

    m_causal = (o_j32[:, None] >= o_j32[None, :]) & m_j[:, None]
    lag_idx = tl.where(m_causal, o_j32[:, None] - o_j32[None, :], 0)
    for g_off in range(G):
        i_h = i_kv * G_64 + tl.cast(g_off, tl.int64)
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
        b_W = tl.where(m_causal, tl.gather(b_M, lag_idx, axis=1), 0.0)
        p_do = do + (t_abs[:, None] * H_64 + i_h) * V_64 + o_v[None, :]
        b_do = tl.load(p_do, mask=m_jv, other=0.0).to(tl.float32)
        b_dv += tl.dot(tl.trans(b_W), b_do, input_precision='ieee')

    p_dv = dv + (t_abs[:, None] * Hkv_64 + i_kv) * V_64 + o_v[None, :]
    tl.store(p_dv, b_dv.to(dv.dtype.element_ty), mask=m_jv)


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.autotune(
    configs=[
        triton.Config({}, num_warps=w, num_stages=1)
        for w in NUM_WARPS
    ],
    key=['BM'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T', 'Hkv', 'M'])
def chunk_interdomain_attn_bwd_dec_kernel(
    da_r,
    da_i,
    log_decay,
    dec_r,
    dec_i,
    cu_seqlens,
    chunk_indices,
    T,
    Hkv,
    M,
    NM: tl.constexpr,
    H: tl.constexpr,
    BT: tl.constexpr,
    BM: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_m, i_h, i_chunk = unflatten_program_id(NM, H)
    H_64 = tl.cast(H, tl.int64)
    Hkv_64 = tl.cast(Hkv, tl.int64)
    M_64 = tl.cast(M, tl.int64)
    G_64 = H_64 // Hkv_64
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

    o_m = i_m * BM + tl.arange(0, BM).to(tl.int64)
    m_m = o_m < M_64
    m_jm = m_j[:, None] & m_m[None, :]

    p_da = (t_abs[:, None] * H_64 + i_h) * M_64 + o_m[None, :]
    b_dar = tl.load(da_r + p_da, mask=m_jm, other=0.0).to(tl.float32)
    b_dai = tl.load(da_i + p_da, mask=m_jm, other=0.0).to(tl.float32)

    p_ell = log_decay + (i_kv * M_64 + o_m) * 2
    ell_r = tl.load(p_ell, mask=m_m, other=0.0).to(tl.float32)
    ell_i = tl.load(p_ell + 1, mask=m_m, other=0.0).to(tl.float32)
    p1_f = (o_j32 + 1).to(tl.float32)[:, None]
    mag_s = exp(p1_f * ell_r[None, :])
    ang_s = p1_f * ell_i[None, :]
    b_sr = tl.where(m_m[None, :], mag_s * tl.cos(ang_s), 0.0)
    b_si = tl.where(m_m[None, :], mag_s * tl.sin(ang_s), 0.0)

    b_decr = b_dar * b_sr + b_dai * b_si
    b_deci = b_dai * b_sr - b_dar * b_si
    tl.store(dec_r + p_da, b_decr, mask=m_jm)
    tl.store(dec_i + p_da, b_deci, mask=m_jm)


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
def chunk_interdomain_attn_bwd_dq_kernel(
    q,
    k,
    da_r,
    da_i,
    dec_r,
    dec_i,
    log_decay,
    h_k_all_r,
    h_k_all_i,
    dq,
    dlog_decay_ko,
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
    o_j32 = tl.arange(0, BT)
    m_j = o_j < chunk_len
    t_abs = bos + t_start + o_j

    d_f = o_j32.to(tl.float32)[:, None]
    p1_f = (o_j32 + 1).to(tl.float32)[:, None]

    # lag matrix M_da[j, d] = Re sum_m da[j, m] * conj(lam_m^d).
    b_M = tl.zeros((BT, BT), dtype=tl.float32)
    for m_start in range(0, M, BM):
        o_m = tl.cast(m_start, tl.int64) + tl.arange(0, BM).to(tl.int64)
        m_m = o_m < M_64
        p_da = (t_abs[:, None] * H_64 + i_h) * M_64 + o_m[None, :]
        m_jm = m_j[:, None] & m_m[None, :]
        b_dar = tl.load(da_r + p_da, mask=m_jm, other=0.0).to(tl.float32)
        b_dai = tl.load(da_i + p_da, mask=m_jm, other=0.0).to(tl.float32)

        p_ell = log_decay + (i_kv * M_64 + o_m) * 2
        ell_r = tl.load(p_ell, mask=m_m, other=0.0).to(tl.float32)
        ell_i = tl.load(p_ell + 1, mask=m_m, other=0.0).to(tl.float32)
        mag_d = exp(d_f * ell_r[None, :])
        ang_d = d_f * ell_i[None, :]
        b_dr = tl.where(m_m[None, :], mag_d * tl.cos(ang_d), 0.0)
        b_di = tl.where(m_m[None, :], mag_d * tl.sin(ang_d), 0.0)

        b_M += (
            tl.dot(b_dar, tl.trans(b_dr), input_precision='ieee')
            + tl.dot(b_dai, tl.trans(b_di), input_precision='ieee')
        )

    m_causal = (o_j32[:, None] >= o_j32[None, :]) & m_j[:, None]
    lag_idx = tl.where(m_causal, o_j32[:, None] - o_j32[None, :], 0)
    b_dA = tl.where(m_causal, tl.gather(b_M, lag_idx, axis=1), 0.0)

    hk_base = (i_chunk * Hkv_64 + i_kv) * K_64 * M_64
    b_Aqk = tl.zeros((BT, BT), dtype=tl.float32)
    for k_start in range(0, K, BK):
        o_k = tl.cast(k_start, tl.int64) + tl.arange(0, BK).to(tl.int64)
        m_k = o_k < K_64
        m_jk = m_j[:, None] & m_k[None, :]
        p_q = q + (t_abs[:, None] * H_64 + i_h) * K_64 + o_k[None, :]
        p_k = k + (t_abs[:, None] * Hkv_64 + i_kv) * K_64 + o_k[None, :]
        b_q = tl.load(p_q, mask=m_jk, other=0.0).to(tl.float32)
        b_k = tl.load(p_k, mask=m_jk, other=0.0).to(tl.float32)
        b_Aqk += tl.dot(b_q, tl.trans(b_k), input_precision='ieee')

        b_dq = tl.dot(b_dA, b_k, input_precision='ieee')
        for m_start in range(0, M, BM):
            o_m = tl.cast(m_start, tl.int64) + tl.arange(0, BM).to(tl.int64)
            m_m = o_m < M_64
            p_dec = (t_abs[:, None] * H_64 + i_h) * M_64 + o_m[None, :]
            m_jm = m_j[:, None] & m_m[None, :]
            b_decr = tl.load(dec_r + p_dec, mask=m_jm, other=0.0).to(tl.float32)
            b_deci = tl.load(dec_i + p_dec, mask=m_jm, other=0.0).to(tl.float32)

            p_hk = hk_base + o_k[:, None] * M_64 + o_m[None, :]
            m_km = m_k[:, None] & m_m[None, :]
            b_hkr = tl.load(h_k_all_r + p_hk, mask=m_km, other=0.0).to(tl.float32)
            b_hki = tl.load(h_k_all_i + p_hk, mask=m_km, other=0.0).to(tl.float32)

            b_dq += (
                tl.dot(b_decr, tl.trans(b_hkr), input_precision='ieee')
                + tl.dot(b_deci, tl.trans(b_hki), input_precision='ieee')
            )

        p_dq = dq + (t_abs[:, None] * H_64 + i_h) * K_64 + o_k[None, :]
        tl.store(p_dq, b_dq.to(dq.dtype.element_ty), mask=m_jk)

    b_Lqk = tl.where(m_causal, tl.gather(b_Aqk, lag_idx, axis=1), 0.0)
    for m_start in range(0, M, BM):
        o_m = tl.cast(m_start, tl.int64) + tl.arange(0, BM).to(tl.int64)
        m_m = o_m < M_64
        p_da = (t_abs[:, None] * H_64 + i_h) * M_64 + o_m[None, :]
        m_jm = m_j[:, None] & m_m[None, :]
        b_decr = tl.load(dec_r + p_da, mask=m_jm, other=0.0).to(tl.float32)
        b_deci = tl.load(dec_i + p_da, mask=m_jm, other=0.0).to(tl.float32)

        b_pr = tl.zeros((BT, BM), dtype=tl.float32)
        b_pi = tl.zeros((BT, BM), dtype=tl.float32)
        for k_start in range(0, K, BK):
            o_k = tl.cast(k_start, tl.int64) + tl.arange(0, BK).to(tl.int64)
            m_k = o_k < K_64
            p_q = q + (t_abs[:, None] * H_64 + i_h) * K_64 + o_k[None, :]
            b_q = tl.load(p_q, mask=m_j[:, None] & m_k[None, :], other=0.0).to(tl.float32)
            p_hk = hk_base + o_k[:, None] * M_64 + o_m[None, :]
            m_km = m_k[:, None] & m_m[None, :]
            b_hkr = tl.load(h_k_all_r + p_hk, mask=m_km, other=0.0).to(tl.float32)
            b_hki = tl.load(h_k_all_i + p_hk, mask=m_km, other=0.0).to(tl.float32)
            b_pr += tl.dot(b_q, b_hkr, input_precision='ieee')
            b_pi += tl.dot(b_q, b_hki, input_precision='ieee')

        gc_r = tl.sum(p1_f * (b_decr * b_pr + b_deci * b_pi), axis=0)
        gc_i = tl.sum(p1_f * (b_deci * b_pr - b_decr * b_pi), axis=0)

        b_dar = tl.load(da_r + p_da, mask=m_jm, other=0.0).to(tl.float32)
        b_dai = tl.load(da_i + p_da, mask=m_jm, other=0.0).to(tl.float32)
        p_ell = log_decay + (i_kv * M_64 + o_m) * 2
        ell_r = tl.load(p_ell, mask=m_m, other=0.0).to(tl.float32)
        ell_i = tl.load(p_ell + 1, mask=m_m, other=0.0).to(tl.float32)
        mag_d = exp(d_f * ell_r[None, :])
        ang_d = d_f * ell_i[None, :]
        b_dr = tl.where(m_m[None, :], mag_d * tl.cos(ang_d), 0.0)
        b_di = tl.where(m_m[None, :], mag_d * tl.sin(ang_d), 0.0)
        b_gr = tl.dot(tl.trans(b_Lqk), b_dar, input_precision='ieee')
        b_gi = tl.dot(tl.trans(b_Lqk), b_dai, input_precision='ieee')
        gd_r = tl.sum(d_f * (b_gr * b_dr + b_gi * b_di), axis=0)
        gd_i = tl.sum(d_f * (b_gi * b_dr - b_gr * b_di), axis=0)

        p_dl = dlog_decay_ko + ((i_chunk * H_64 + i_h) * M_64 + o_m) * 2
        tl.store(p_dl, gc_r + gd_r, mask=m_m)
        tl.store(p_dl + 1, gc_i + gd_i, mask=m_m)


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
@triton.jit(do_not_specialize=['T', 'H', 'K', 'M'])
def chunk_interdomain_attn_bwd_dk_kernel(
    q,
    k,
    da_r,
    da_i,
    log_decay,
    h_k_all_r,
    h_k_all_i,
    dh_k_all_r,
    dh_k_all_i,
    dk,
    dlog_decay_ks,
    cu_seqlens,
    chunk_indices,
    T,
    H,
    K,
    M,
    NK: tl.constexpr,
    Hkv: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BM: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_k, i_kv, i_chunk = unflatten_program_id(NK, Hkv)
    H_64 = tl.cast(H, tl.int64)
    Hkv_64 = tl.cast(Hkv, tl.int64)
    K_64 = tl.cast(K, tl.int64)
    M_64 = tl.cast(M, tl.int64)
    G = H // Hkv
    G_64 = H_64 // Hkv_64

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

    o_k = i_k * BK + tl.arange(0, BK).to(tl.int64)
    m_k = o_k < K_64
    m_jk = m_j[:, None] & m_k[None, :]
    p_k = k + (t_abs[:, None] * Hkv_64 + i_kv) * K_64 + o_k[None, :]
    b_k = tl.load(p_k, mask=m_jk, other=0.0).to(tl.float32)

    d_f = o_j32.to(tl.float32)[:, None]
    p_u_f = tl.maximum(chunk_len - 1 - o_j, 0).to(tl.float32)[:, None]
    cl_f = chunk_len.to(tl.float32)
    hk_base = (i_chunk * Hkv_64 + i_kv) * K_64 * M_64

    b_dk = tl.zeros((BT, BK), dtype=tl.float32)
    for m_start in range(0, M, BM):
        o_m = tl.cast(m_start, tl.int64) + tl.arange(0, BM).to(tl.int64)
        m_m = o_m < M_64
        m_km = m_k[:, None] & m_m[None, :]
        p_ell = log_decay + (i_kv * M_64 + o_m) * 2
        ell_r = tl.load(p_ell, mask=m_m, other=0.0).to(tl.float32)
        ell_i = tl.load(p_ell + 1, mask=m_m, other=0.0).to(tl.float32)

        mag_w = exp(p_u_f * ell_r[None, :])
        ang_w = p_u_f * ell_i[None, :]
        m_jm = m_j[:, None] & m_m[None, :]
        b_wr = tl.where(m_jm, mag_w * tl.cos(ang_w), 0.0)
        b_wi = tl.where(m_jm, mag_w * tl.sin(ang_w), 0.0)

        p_hk = hk_base + o_k[:, None] * M_64 + o_m[None, :]
        b_dhr = tl.load(dh_k_all_r + p_hk, mask=m_km, other=0.0).to(tl.float32)
        b_dhi = tl.load(dh_k_all_i + p_hk, mask=m_km, other=0.0).to(tl.float32)
        b_hkr = tl.load(h_k_all_r + p_hk, mask=m_km, other=0.0).to(tl.float32)
        b_hki = tl.load(h_k_all_i + p_hk, mask=m_km, other=0.0).to(tl.float32)

        b_dk += (
            tl.dot(b_wr, tl.trans(b_dhr), input_precision='ieee')
            + tl.dot(b_wi, tl.trans(b_dhi), input_precision='ieee')
        )

        # both the incoming state and the writes within this chunk depend on the decay
        mag_l = exp(cl_f * ell_r)
        lam_r = tl.where(m_m, mag_l * tl.cos(cl_f * ell_i), 0.0)
        lam_i = tl.where(m_m, mag_l * tl.sin(cl_f * ell_i), 0.0)
        pa_r = tl.sum(b_dhr * b_hkr + b_dhi * b_hki, axis=0)
        pa_i = tl.sum(b_dhi * b_hkr - b_dhr * b_hki, axis=0)
        ga_r = cl_f * (pa_r * lam_r + pa_i * lam_i)
        ga_i = cl_f * (pa_i * lam_r - pa_r * lam_i)

        b_sr = tl.dot(b_k, b_dhr, input_precision='ieee')
        b_si = tl.dot(b_k, b_dhi, input_precision='ieee')
        gb_r = tl.sum(p_u_f * (b_sr * b_wr + b_si * b_wi), axis=0)
        gb_i = tl.sum(p_u_f * (b_si * b_wr - b_sr * b_wi), axis=0)

        p_dl = dlog_decay_ks + (((i_chunk * Hkv_64 + i_kv) * NK + i_k) * M_64 + o_m) * 2
        tl.store(p_dl, ga_r + gb_r, mask=m_m)
        tl.store(p_dl + 1, ga_i + gb_i, mask=m_m)

    m_causal = (o_j32[:, None] >= o_j32[None, :]) & m_j[:, None]
    lag_idx = tl.where(m_causal, o_j32[:, None] - o_j32[None, :], 0)
    for g_off in range(G):
        i_h = i_kv * G_64 + tl.cast(g_off, tl.int64)
        b_M = tl.zeros((BT, BT), dtype=tl.float32)
        for m_start in range(0, M, BM):
            o_m = tl.cast(m_start, tl.int64) + tl.arange(0, BM).to(tl.int64)
            m_m = o_m < M_64
            p_da = (t_abs[:, None] * H_64 + i_h) * M_64 + o_m[None, :]
            m_jm = m_j[:, None] & m_m[None, :]
            b_dar = tl.load(da_r + p_da, mask=m_jm, other=0.0).to(tl.float32)
            b_dai = tl.load(da_i + p_da, mask=m_jm, other=0.0).to(tl.float32)
            p_ell = log_decay + (i_kv * M_64 + o_m) * 2
            ell_r = tl.load(p_ell, mask=m_m, other=0.0).to(tl.float32)
            ell_i = tl.load(p_ell + 1, mask=m_m, other=0.0).to(tl.float32)
            mag_d = exp(d_f * ell_r[None, :])
            ang_d = d_f * ell_i[None, :]
            b_dr = tl.where(m_m[None, :], mag_d * tl.cos(ang_d), 0.0)
            b_di = tl.where(m_m[None, :], mag_d * tl.sin(ang_d), 0.0)
            b_M += (
                tl.dot(b_dar, tl.trans(b_dr), input_precision='ieee')
                + tl.dot(b_dai, tl.trans(b_di), input_precision='ieee')
            )
        b_dA = tl.where(m_causal, tl.gather(b_M, lag_idx, axis=1), 0.0)
        p_q = q + (t_abs[:, None] * H_64 + i_h) * K_64 + o_k[None, :]
        b_q = tl.load(p_q, mask=m_jk, other=0.0).to(tl.float32)
        b_dk += tl.dot(tl.trans(b_dA), b_q, input_precision='ieee')

    p_dk = dk + (t_abs[:, None] * Hkv_64 + i_kv) * K_64 + o_k[None, :]
    tl.store(p_dk, b_dk.to(dk.dtype.element_ty), mask=m_jk)
