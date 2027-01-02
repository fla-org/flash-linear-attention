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
    'USE_INITIAL_STATE': lambda args: args['h0'] is not None,
    'STORE_FINAL_STATE': lambda args: args['ht'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.autotune(
    configs=[
        triton.Config({}, num_warps=w, num_stages=1)
        for w in NUM_WARPS
    ],
    key=['BD', 'BM', 'TRANSPOSE_STATE'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T', 'Hkv', 'D', 'M'])
def chunk_interdomain_attn_fwd_h_kernel(
    x,
    log_decay,
    h0,
    h_all_r,
    h_all_i,
    ht,
    cu_seqlens,
    chunk_offsets,
    T,
    Hkv,
    D,
    M,
    ND: tl.constexpr,
    NM: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    BM: tl.constexpr,
    TRANSPOSE_STATE: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_m, i_d, i_nh = unflatten_program_id(NM, ND)
    Hkv_64 = tl.cast(Hkv, tl.int64)
    D_64 = tl.cast(D, tl.int64)
    M_64 = tl.cast(M, tl.int64)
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

    o_d = i_d * BD + tl.arange(0, BD).to(tl.int64)
    o_m = i_m * BM + tl.arange(0, BM).to(tl.int64)
    o_local = tl.arange(0, BT).to(tl.int64)
    m_d = o_d < D_64
    m_m = o_m < M_64

    p_ell = log_decay + (i_kv * M_64 + o_m) * 2
    ell_r = tl.load(p_ell, mask=m_m, other=0.0).to(tl.float32)
    ell_i = tl.load(p_ell + 1, mask=m_m, other=0.0).to(tl.float32)

    p_full = (BT - 1 - o_local).to(tl.float32)[:, None]
    mag_full = exp(p_full * ell_r[None, :])
    ang_full = p_full * ell_i[None, :]
    b_wr_full = tl.where(m_m[None, :], mag_full * tl.cos(ang_full), 0.0)
    b_wi_full = tl.where(m_m[None, :], mag_full * tl.sin(ang_full), 0.0)

    bt_f = float(BT)
    mag_c = exp(bt_f * ell_r)
    lam_c_r = tl.where(m_m, mag_c * tl.cos(bt_f * ell_i), 0.0)
    lam_c_i = tl.where(m_m, mag_c * tl.sin(bt_f * ell_i), 0.0)

    if TRANSPOSE_STATE:
        m_h = m_m[:, None] & m_d[None, :]
        state_off = o_m[:, None] * D_64 + o_d[None, :]
        if USE_INITIAL_STATE:
            p_h0 = h0 + ((i_n * Hkv_64 + i_kv) * M_64 * D_64 + state_off) * 2
            b_hr = tl.load(p_h0, mask=m_h, other=0.0).to(tl.float32)
            b_hi = tl.load(p_h0 + 1, mask=m_h, other=0.0).to(tl.float32)
        else:
            b_hr = tl.zeros((BM, BD), dtype=tl.float32)
            b_hi = tl.zeros((BM, BD), dtype=tl.float32)
    else:
        m_h = m_d[:, None] & m_m[None, :]
        state_off = o_d[:, None] * M_64 + o_m[None, :]
        if USE_INITIAL_STATE:
            p_h0 = h0 + ((i_n * Hkv_64 + i_kv) * D_64 * M_64 + state_off) * 2
            b_hr = tl.load(p_h0, mask=m_h, other=0.0).to(tl.float32)
            b_hi = tl.load(p_h0 + 1, mask=m_h, other=0.0).to(tl.float32)
        else:
            b_hr = tl.zeros((BD, BM), dtype=tl.float32)
            b_hi = tl.zeros((BD, BM), dtype=tl.float32)

    num_chunks = tl.cdiv(seg_len, BT)
    for i_c in range(num_chunks):
        i_c64 = tl.cast(i_c, tl.int64)
        c_global = c_base + i_c64
        h_all_base = (c_global * Hkv_64 + i_kv) * D_64 * M_64 + state_off
        tl.store(h_all_r + h_all_base, b_hr, mask=m_h)
        tl.store(h_all_i + h_all_base, b_hi, mask=m_h)

        t_start = i_c64 * BT
        chunk_len = tl.minimum(BT, seg_len - t_start)
        m_t = o_local < chunk_len

        p_x = x + ((bos + t_start + o_local[:, None]) * Hkv_64 + i_kv) * D_64 + o_d[None, :]
        b_x = tl.load(p_x, mask=m_t[:, None] & m_d[None, :], other=0.0).to(tl.float32)

        if chunk_len == BT:
            b_wr = b_wr_full
            b_wi = b_wi_full
            lam_r = lam_c_r
            lam_i = lam_c_i
        else:
            p_tail = tl.maximum(chunk_len - 1 - o_local, 0).to(tl.float32)[:, None]
            mag_t = exp(p_tail * ell_r[None, :])
            ang_t = p_tail * ell_i[None, :]
            m_tm = m_t[:, None] & m_m[None, :]
            b_wr = tl.where(m_tm, mag_t * tl.cos(ang_t), 0.0)
            b_wi = tl.where(m_tm, mag_t * tl.sin(ang_t), 0.0)
            cl_f = chunk_len.to(tl.float32)
            mag_l = exp(cl_f * ell_r)
            lam_r = tl.where(m_m, mag_l * tl.cos(cl_f * ell_i), 0.0)
            lam_i = tl.where(m_m, mag_l * tl.sin(cl_f * ell_i), 0.0)

        if TRANSPOSE_STATE:
            contrib_r = tl.dot(tl.trans(b_wr), b_x, input_precision='ieee')
            contrib_i = tl.dot(tl.trans(b_wi), b_x, input_precision='ieee')
            new_hr = b_hr * lam_r[:, None] - b_hi * lam_i[:, None] + contrib_r
            new_hi = b_hr * lam_i[:, None] + b_hi * lam_r[:, None] + contrib_i
        else:
            contrib_r = tl.dot(tl.trans(b_x), b_wr, input_precision='ieee')
            contrib_i = tl.dot(tl.trans(b_x), b_wi, input_precision='ieee')
            new_hr = b_hr * lam_r[None, :] - b_hi * lam_i[None, :] + contrib_r
            new_hi = b_hr * lam_i[None, :] + b_hi * lam_r[None, :] + contrib_i
        b_hr, b_hi = new_hr, new_hi

    if STORE_FINAL_STATE:
        p_ht = ht + ((i_n * Hkv_64 + i_kv) * D_64 * M_64 + state_off) * 2
        tl.store(p_ht, b_hr, mask=m_h)
        tl.store(p_ht + 1, b_hi, mask=m_h)
