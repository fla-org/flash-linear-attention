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
    'USE_FINAL_STATE_GRAD': lambda args: args['dht'] is not None,
    'STORE_INITIAL_STATE_GRAD': lambda args: args['dh0'] is not None,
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
@triton.jit(do_not_specialize=['T', 'H', 'Hkv', 'V', 'M'])
def chunk_interdomain_attn_bwd_dhv_kernel(
    do,
    beta_r,
    beta_i,
    log_decay,
    dht,
    dh_v_all_r,
    dh_v_all_i,
    dh0,
    cu_seqlens,
    chunk_offsets,
    T,
    H,
    Hkv,
    V,
    M,
    NV: tl.constexpr,
    NM: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    BM: tl.constexpr,
    USE_FINAL_STATE_GRAD: tl.constexpr,
    STORE_INITIAL_STATE_GRAD: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_m, i_v, i_nh = unflatten_program_id(NM, NV)
    H_64 = tl.cast(H, tl.int64)
    Hkv_64 = tl.cast(Hkv, tl.int64)
    V_64 = tl.cast(V, tl.int64)
    M_64 = tl.cast(M, tl.int64)
    G = H // Hkv
    G_64 = H_64 // Hkv_64
    i_n = i_nh // Hkv_64
    i_kv = i_nh % Hkv_64

    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        c_base = tl.load(chunk_offsets + i_n).to(tl.int64)
        seg_len = eos - bos
    else:
        T_64 = tl.cast(T, tl.int64)
        bos = i_n * T_64
        seg_len = T_64
        c_base = i_n * tl.cdiv(T_64, BT)

    o_v = i_v * BV + tl.arange(0, BV).to(tl.int64)
    o_m = i_m * BM + tl.arange(0, BM).to(tl.int64)
    o_j = tl.arange(0, BT).to(tl.int64)
    m_v = o_v < V_64
    m_m = o_m < M_64
    m_mv = m_m[:, None] & m_v[None, :]
    state_off = o_m[:, None] * V_64 + o_v[None, :]

    p_ell = log_decay + (i_kv * M_64 + o_m) * 2
    ell_r = tl.load(p_ell, mask=m_m, other=0.0).to(tl.float32)
    ell_i = tl.load(p_ell + 1, mask=m_m, other=0.0).to(tl.float32)

    p1_f = (tl.arange(0, BT) + 1).to(tl.float32)[:, None]
    mag_s = exp(p1_f * ell_r[None, :])
    ang_s = p1_f * ell_i[None, :]
    b_sr = tl.where(m_m[None, :], mag_s * tl.cos(ang_s), 0.0)
    b_si = tl.where(m_m[None, :], mag_s * tl.sin(ang_s), 0.0)

    bt_f = float(BT)
    mag_c = exp(bt_f * ell_r)
    lam_c_r = tl.where(m_m, mag_c * tl.cos(bt_f * ell_i), 0.0)
    lam_c_i = tl.where(m_m, mag_c * tl.sin(bt_f * ell_i), 0.0)

    if USE_FINAL_STATE_GRAD:
        p_dht = dht + ((i_n * Hkv_64 + i_kv) * M_64 * V_64 + state_off) * 2
        b_dhr = tl.load(p_dht, mask=m_mv, other=0.0).to(tl.float32)
        b_dhi = tl.load(p_dht + 1, mask=m_mv, other=0.0).to(tl.float32)
    else:
        b_dhr = tl.zeros((BM, BV), dtype=tl.float32)
        b_dhi = tl.zeros((BM, BV), dtype=tl.float32)

    num_chunks = tl.cdiv(seg_len, BT)
    for rev in range(num_chunks):
        i_c = num_chunks - 1 - tl.cast(rev, tl.int64)
        c_global = c_base + i_c
        dh_base = (c_global * Hkv_64 + i_kv) * M_64 * V_64 + state_off
        tl.store(dh_v_all_r + dh_base, b_dhr, mask=m_mv)
        tl.store(dh_v_all_i + dh_base, b_dhi, mask=m_mv)

        t_start = i_c * BT
        chunk_len = tl.minimum(BT, seg_len - t_start)
        m_j = o_j < chunk_len
        t_abs = bos + t_start + o_j

        delta_r = tl.zeros((BM, BV), dtype=tl.float32)
        delta_i = tl.zeros((BM, BV), dtype=tl.float32)
        for g_off in range(G):
            i_h = i_kv * G_64 + tl.cast(g_off, tl.int64)
            p_do = do + (t_abs[:, None] * H_64 + i_h) * V_64 + o_v[None, :]
            b_do = tl.load(p_do, mask=m_j[:, None] & m_v[None, :], other=0.0).to(tl.float32)

            p_b = (t_abs[:, None] * H_64 + i_h) * M_64 + o_m[None, :]
            m_jm = m_j[:, None] & m_m[None, :]
            b_br = tl.load(beta_r + p_b, mask=m_jm, other=0.0).to(tl.float32)
            b_bi = tl.load(beta_i + p_b, mask=m_jm, other=0.0).to(tl.float32)

            b_bsr = b_br * b_sr - b_bi * b_si
            b_bsi = b_br * b_si + b_bi * b_sr
            delta_r += 2.0 * tl.dot(tl.trans(b_bsr), b_do, input_precision='ieee')
            delta_i -= 2.0 * tl.dot(tl.trans(b_bsi), b_do, input_precision='ieee')

        if chunk_len == BT:
            lam_r = lam_c_r
            lam_i = lam_c_i
        else:
            cl_f = chunk_len.to(tl.float32)
            mag_l = exp(cl_f * ell_r)
            lam_r = tl.where(m_m, mag_l * tl.cos(cl_f * ell_i), 0.0)
            lam_i = tl.where(m_m, mag_l * tl.sin(cl_f * ell_i), 0.0)

        new_r = b_dhr * lam_r[:, None] + b_dhi * lam_i[:, None] + delta_r
        new_i = b_dhi * lam_r[:, None] - b_dhr * lam_i[:, None] + delta_i
        b_dhr, b_dhi = new_r, new_i

    if STORE_INITIAL_STATE_GRAD:
        p_dh0 = dh0 + ((i_n * Hkv_64 + i_kv) * M_64 * V_64 + state_off) * 2
        tl.store(p_dh0, b_dhr, mask=m_mv)
        tl.store(p_dh0 + 1, b_dhi, mask=m_mv)


@triton.heuristics({
    'USE_FINAL_STATE_GRAD': lambda args: args['dht'] is not None,
    'STORE_INITIAL_STATE_GRAD': lambda args: args['dh0'] is not None,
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
@triton.jit(do_not_specialize=['T', 'H', 'Hkv', 'K', 'M'])
def chunk_interdomain_attn_bwd_dhk_kernel(
    q,
    da_r,
    da_i,
    log_decay,
    dht,
    dh_k_all_r,
    dh_k_all_i,
    dh0,
    cu_seqlens,
    chunk_offsets,
    T,
    H,
    Hkv,
    K,
    M,
    NK: tl.constexpr,
    NM: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BM: tl.constexpr,
    USE_FINAL_STATE_GRAD: tl.constexpr,
    STORE_INITIAL_STATE_GRAD: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_m, i_k, i_nh = unflatten_program_id(NM, NK)
    H_64 = tl.cast(H, tl.int64)
    Hkv_64 = tl.cast(Hkv, tl.int64)
    K_64 = tl.cast(K, tl.int64)
    M_64 = tl.cast(M, tl.int64)
    G = H // Hkv
    G_64 = H_64 // Hkv_64
    i_n = i_nh // Hkv_64
    i_kv = i_nh % Hkv_64

    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        c_base = tl.load(chunk_offsets + i_n).to(tl.int64)
        seg_len = eos - bos
    else:
        T_64 = tl.cast(T, tl.int64)
        bos = i_n * T_64
        seg_len = T_64
        c_base = i_n * tl.cdiv(T_64, BT)

    o_k = i_k * BK + tl.arange(0, BK).to(tl.int64)
    o_m = i_m * BM + tl.arange(0, BM).to(tl.int64)
    o_j = tl.arange(0, BT).to(tl.int64)
    m_k = o_k < K_64
    m_m = o_m < M_64
    m_km = m_k[:, None] & m_m[None, :]
    state_off = o_k[:, None] * M_64 + o_m[None, :]

    p_ell = log_decay + (i_kv * M_64 + o_m) * 2
    ell_r = tl.load(p_ell, mask=m_m, other=0.0).to(tl.float32)
    ell_i = tl.load(p_ell + 1, mask=m_m, other=0.0).to(tl.float32)

    p1_f = (tl.arange(0, BT) + 1).to(tl.float32)[:, None]
    mag_s = exp(p1_f * ell_r[None, :])
    ang_s = p1_f * ell_i[None, :]
    b_sr = tl.where(m_m[None, :], mag_s * tl.cos(ang_s), 0.0)
    b_si = tl.where(m_m[None, :], mag_s * tl.sin(ang_s), 0.0)

    bt_f = float(BT)
    mag_c = exp(bt_f * ell_r)
    lam_c_r = tl.where(m_m, mag_c * tl.cos(bt_f * ell_i), 0.0)
    lam_c_i = tl.where(m_m, mag_c * tl.sin(bt_f * ell_i), 0.0)

    if USE_FINAL_STATE_GRAD:
        p_dht = dht + ((i_n * Hkv_64 + i_kv) * K_64 * M_64 + state_off) * 2
        b_dhr = tl.load(p_dht, mask=m_km, other=0.0).to(tl.float32)
        b_dhi = tl.load(p_dht + 1, mask=m_km, other=0.0).to(tl.float32)
    else:
        b_dhr = tl.zeros((BK, BM), dtype=tl.float32)
        b_dhi = tl.zeros((BK, BM), dtype=tl.float32)

    num_chunks = tl.cdiv(seg_len, BT)
    for rev in range(num_chunks):
        i_c = num_chunks - 1 - tl.cast(rev, tl.int64)
        c_global = c_base + i_c
        dh_base = (c_global * Hkv_64 + i_kv) * K_64 * M_64 + state_off
        tl.store(dh_k_all_r + dh_base, b_dhr, mask=m_km)
        tl.store(dh_k_all_i + dh_base, b_dhi, mask=m_km)

        t_start = i_c * BT
        chunk_len = tl.minimum(BT, seg_len - t_start)
        m_j = o_j < chunk_len
        t_abs = bos + t_start + o_j

        delta_r = tl.zeros((BK, BM), dtype=tl.float32)
        delta_i = tl.zeros((BK, BM), dtype=tl.float32)
        for g_off in range(G):
            i_h = i_kv * G_64 + tl.cast(g_off, tl.int64)
            p_q = q + (t_abs[:, None] * H_64 + i_h) * K_64 + o_k[None, :]
            b_q = tl.load(p_q, mask=m_j[:, None] & m_k[None, :], other=0.0).to(tl.float32)

            p_da = (t_abs[:, None] * H_64 + i_h) * M_64 + o_m[None, :]
            m_jm = m_j[:, None] & m_m[None, :]
            b_dar = tl.load(da_r + p_da, mask=m_jm, other=0.0).to(tl.float32)
            b_dai = tl.load(da_i + p_da, mask=m_jm, other=0.0).to(tl.float32)

            b_decr = b_dar * b_sr + b_dai * b_si
            b_deci = b_dai * b_sr - b_dar * b_si
            delta_r += tl.dot(tl.trans(b_q), b_decr, input_precision='ieee')
            delta_i += tl.dot(tl.trans(b_q), b_deci, input_precision='ieee')

        if chunk_len == BT:
            lam_r = lam_c_r
            lam_i = lam_c_i
        else:
            cl_f = chunk_len.to(tl.float32)
            mag_l = exp(cl_f * ell_r)
            lam_r = tl.where(m_m, mag_l * tl.cos(cl_f * ell_i), 0.0)
            lam_i = tl.where(m_m, mag_l * tl.sin(cl_f * ell_i), 0.0)

        new_r = b_dhr * lam_r[None, :] + b_dhi * lam_i[None, :] + delta_r
        new_i = b_dhi * lam_r[None, :] - b_dhr * lam_i[None, :] + delta_i
        b_dhr, b_dhi = new_r, new_i

    if STORE_INITIAL_STATE_GRAD:
        p_dh0 = dh0 + ((i_n * Hkv_64 + i_kv) * K_64 * M_64 + state_off) * 2
        tl.store(p_dh0, b_dhr, mask=m_km)
        tl.store(p_dh0 + 1, b_dhi, mask=m_km)
