# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from __future__ import annotations

import triton
import triton.language as tl

from fla.ops.utils.op import unflatten_program_id
from fla.utils import autotune_cache_kwargs

NUM_WARPS = [4, 8]


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=w, num_stages=1)
        for w in NUM_WARPS
    ],
    key=['BM'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['TOTAL', 'M'])
def chunk_interdomain_attn_bwd_readout_da_fused_kernel(
    d_beta_r,
    d_beta_i,
    readout,
    dalpha,
    da_r,
    da_i,
    TOTAL,
    M,
    H: tl.constexpr,
    BT: tl.constexpr,
    BM: tl.constexpr,
):
    i_h, i_tb = unflatten_program_id(H)
    total_64 = tl.cast(TOTAL, tl.int64)
    H_64 = tl.cast(H, tl.int64)
    M_64 = tl.cast(M, tl.int64)
    o_t = i_tb * BT + tl.arange(0, BT).to(tl.int64)
    o_m = tl.arange(0, BM).to(tl.int64)
    m_t = o_t < total_64
    m_m = o_m < M_64
    m_tm = m_t[:, None] & m_m[None, :]

    p_b = (o_t[:, None] * H_64 + i_h) * M_64 + o_m[None, :]
    b_dbr = tl.load(d_beta_r + p_b, mask=m_tm, other=0.0).to(tl.float32)
    b_dbi = tl.load(d_beta_i + p_b, mask=m_tm, other=0.0).to(tl.float32)

    p_c = readout + ((i_h * M_64 + o_m[:, None]) * M_64 + o_m[None, :]) * 2
    m_mm = m_m[:, None] & m_m[None, :]
    b_cr = tl.load(p_c, mask=m_mm, other=0.0).to(tl.float32)
    b_ci = tl.load(p_c + 1, mask=m_mm, other=0.0).to(tl.float32)

    b_dal = (
        tl.dot(b_dbr, tl.trans(b_cr), input_precision='ieee')
        + tl.dot(b_dbi, tl.trans(b_ci), input_precision='ieee')
    )
    b_dal = tl.where(m_tm, b_dal, 0.0)
    b_dar = 2.0 * tl.dot(b_dal, b_cr, input_precision='ieee')
    b_dai = -2.0 * tl.dot(b_dal, b_ci, input_precision='ieee')

    tl.store(dalpha + p_b, b_dal, mask=m_tm)
    tl.store(da_r + p_b, b_dar, mask=m_tm)
    tl.store(da_i + p_b, b_dai, mask=m_tm)


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=w, num_stages=1)
        for w in NUM_WARPS
    ],
    key=['BM'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['TOTAL', 'M'])
def chunk_interdomain_attn_bwd_dalpha_tiled_kernel(
    d_beta_r,
    d_beta_i,
    readout,
    dalpha,
    TOTAL,
    M,
    NM: tl.constexpr,
    H: tl.constexpr,
    BT: tl.constexpr,
    BM: tl.constexpr,
):
    i_n, i_h, i_tb = unflatten_program_id(NM, H)
    total_64 = tl.cast(TOTAL, tl.int64)
    H_64 = tl.cast(H, tl.int64)
    M_64 = tl.cast(M, tl.int64)
    o_t = i_tb * BT + tl.arange(0, BT).to(tl.int64)
    o_n = i_n * BM + tl.arange(0, BM).to(tl.int64)
    m_t = o_t < total_64
    m_n = o_n < M_64

    b_dal = tl.zeros((BT, BM), dtype=tl.float32)
    for s_start in range(0, M, BM):
        o_s = tl.cast(s_start, tl.int64) + tl.arange(0, BM).to(tl.int64)
        m_s = o_s < M_64
        p_b = (o_t[:, None] * H_64 + i_h) * M_64 + o_s[None, :]
        m_ts = m_t[:, None] & m_s[None, :]
        b_dbr = tl.load(d_beta_r + p_b, mask=m_ts, other=0.0).to(tl.float32)
        b_dbi = tl.load(d_beta_i + p_b, mask=m_ts, other=0.0).to(tl.float32)
        p_c = readout + ((i_h * M_64 + o_n[:, None]) * M_64 + o_s[None, :]) * 2
        m_ns = m_n[:, None] & m_s[None, :]
        b_cr = tl.load(p_c, mask=m_ns, other=0.0).to(tl.float32)
        b_ci = tl.load(p_c + 1, mask=m_ns, other=0.0).to(tl.float32)
        b_dal += (
            tl.dot(b_dbr, tl.trans(b_cr), input_precision='ieee')
            + tl.dot(b_dbi, tl.trans(b_ci), input_precision='ieee')
        )

    p_out = (o_t[:, None] * H_64 + i_h) * M_64 + o_n[None, :]
    tl.store(dalpha + p_out, b_dal, mask=m_t[:, None] & m_n[None, :])


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=w, num_stages=1)
        for w in NUM_WARPS
    ],
    key=['BM'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['TOTAL', 'M'])
def chunk_interdomain_attn_bwd_da_tiled_kernel(
    dalpha,
    readout,
    da_r,
    da_i,
    TOTAL,
    M,
    NM: tl.constexpr,
    H: tl.constexpr,
    BT: tl.constexpr,
    BM: tl.constexpr,
):
    i_s, i_h, i_tb = unflatten_program_id(NM, H)
    total_64 = tl.cast(TOTAL, tl.int64)
    H_64 = tl.cast(H, tl.int64)
    M_64 = tl.cast(M, tl.int64)
    o_t = i_tb * BT + tl.arange(0, BT).to(tl.int64)
    o_s = i_s * BM + tl.arange(0, BM).to(tl.int64)
    m_t = o_t < total_64
    m_s = o_s < M_64

    b_dar = tl.zeros((BT, BM), dtype=tl.float32)
    b_dai = tl.zeros((BT, BM), dtype=tl.float32)
    for n_start in range(0, M, BM):
        o_n = tl.cast(n_start, tl.int64) + tl.arange(0, BM).to(tl.int64)
        m_n = o_n < M_64
        p_al = (o_t[:, None] * H_64 + i_h) * M_64 + o_n[None, :]
        b_dal = tl.load(dalpha + p_al, mask=m_t[:, None] & m_n[None, :], other=0.0).to(tl.float32)
        p_c = readout + ((i_h * M_64 + o_n[:, None]) * M_64 + o_s[None, :]) * 2
        m_ns = m_n[:, None] & m_s[None, :]
        b_cr = tl.load(p_c, mask=m_ns, other=0.0).to(tl.float32)
        b_ci = tl.load(p_c + 1, mask=m_ns, other=0.0).to(tl.float32)
        b_dar += 2.0 * tl.dot(b_dal, b_cr, input_precision='ieee')
        b_dai -= 2.0 * tl.dot(b_dal, b_ci, input_precision='ieee')

    p_out = (o_t[:, None] * H_64 + i_h) * M_64 + o_s[None, :]
    m_ts = m_t[:, None] & m_s[None, :]
    tl.store(da_r + p_out, b_dar, mask=m_ts)
    tl.store(da_i + p_out, b_dai, mask=m_ts)


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=w, num_stages=1)
        for w in NUM_WARPS
    ],
    key=['BM'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['TOTAL', 'PART_LEN', 'H', 'M'])
def chunk_interdomain_attn_bwd_dc_kernel(
    alpha,
    dalpha,
    a_r,
    a_i,
    d_beta_r,
    d_beta_i,
    dc_part,
    TOTAL,
    PART_LEN,
    H,
    M,
    NM: tl.constexpr,
    BT: tl.constexpr,
    BM: tl.constexpr,
):
    i_s, i_n, i_hp = unflatten_program_id(NM, NM)
    H_64 = tl.cast(H, tl.int64)
    M_64 = tl.cast(M, tl.int64)
    i_h = i_hp % H_64
    i_p = i_hp // H_64

    total_64 = tl.cast(TOTAL, tl.int64)
    part_64 = tl.cast(PART_LEN, tl.int64)
    t_begin = i_p * part_64
    t_end = tl.minimum(t_begin + part_64, total_64)

    o_n = i_n * BM + tl.arange(0, BM).to(tl.int64)
    o_s = i_s * BM + tl.arange(0, BM).to(tl.int64)
    m_n = o_n < M_64
    m_s = o_s < M_64
    m_ns = m_n[:, None] & m_s[None, :]

    b_dcr = tl.zeros((BM, BM), dtype=tl.float32)
    b_dci = tl.zeros((BM, BM), dtype=tl.float32)
    num_steps = tl.cdiv(tl.maximum(t_end - t_begin, 0), BT)
    for step in range(num_steps):
        o_t = t_begin + tl.cast(step, tl.int64) * BT + tl.arange(0, BT).to(tl.int64)
        m_t = o_t < t_end
        p_n = (o_t[:, None] * H_64 + i_h) * M_64 + o_n[None, :]
        p_s = (o_t[:, None] * H_64 + i_h) * M_64 + o_s[None, :]
        m_tn = m_t[:, None] & m_n[None, :]
        m_ts = m_t[:, None] & m_s[None, :]

        b_al = tl.load(alpha + p_n, mask=m_tn, other=0.0).to(tl.float32)
        b_dal = tl.load(dalpha + p_n, mask=m_tn, other=0.0).to(tl.float32)
        b_ar = tl.load(a_r + p_s, mask=m_ts, other=0.0).to(tl.float32)
        b_ai = tl.load(a_i + p_s, mask=m_ts, other=0.0).to(tl.float32)
        b_dbr = tl.load(d_beta_r + p_s, mask=m_ts, other=0.0).to(tl.float32)
        b_dbi = tl.load(d_beta_i + p_s, mask=m_ts, other=0.0).to(tl.float32)

        b_dcr += (
            tl.dot(tl.trans(b_al), b_dbr, input_precision='ieee')
            + 2.0 * tl.dot(tl.trans(b_dal), b_ar, input_precision='ieee')
        )
        b_dci += (
            tl.dot(tl.trans(b_al), b_dbi, input_precision='ieee')
            - 2.0 * tl.dot(tl.trans(b_dal), b_ai, input_precision='ieee')
        )

    p_out = dc_part + (((i_p * H_64 + i_h) * M_64 + o_n[:, None]) * M_64 + o_s[None, :]) * 2
    tl.store(p_out, b_dcr, mask=m_ns)
    tl.store(p_out + 1, b_dci, mask=m_ns)
