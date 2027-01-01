# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from __future__ import annotations

import torch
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
    key=['BM', 'SAVE_ALPHA'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['TOTAL', 'M'])
def chunk_interdomain_attn_fwd_readout_fused_kernel(
    a_r,
    a_i,
    readout,
    alpha,
    beta_r,
    beta_i,
    TOTAL,
    M,
    H: tl.constexpr,
    BT: tl.constexpr,
    BM: tl.constexpr,
    SAVE_ALPHA: tl.constexpr,
):
    i_h, i_tb = unflatten_program_id(H)
    total_64 = tl.cast(TOTAL, tl.int64)
    H_64 = tl.cast(H, tl.int64)
    M_64 = tl.cast(M, tl.int64)
    o_t = i_tb * BT + tl.arange(0, BT).to(tl.int64)
    o_m = tl.arange(0, BM).to(tl.int64)
    m_t = o_t < total_64
    m_m = o_m < M_64

    p_a = (o_t[:, None] * H_64 + i_h) * M_64 + o_m[None, :]
    m_tm = m_t[:, None] & m_m[None, :]
    b_ar = tl.load(a_r + p_a, mask=m_tm, other=0.0).to(tl.float32)
    b_ai = tl.load(a_i + p_a, mask=m_tm, other=0.0).to(tl.float32)

    p_c = readout + ((i_h * M_64 + o_m[:, None]) * M_64 + o_m[None, :]) * 2
    m_mm = m_m[:, None] & m_m[None, :]
    b_cr = tl.load(p_c, mask=m_mm, other=0.0).to(tl.float32)
    b_ci = tl.load(p_c + 1, mask=m_mm, other=0.0).to(tl.float32)

    b_alpha = 2.0 * (
        tl.dot(b_ar, tl.trans(b_cr), input_precision='ieee')
        - tl.dot(b_ai, tl.trans(b_ci), input_precision='ieee')
    )
    b_alpha = tl.where(m_tm, b_alpha, 0.0)
    b_br = tl.dot(b_alpha, b_cr, input_precision='ieee')
    b_bi = tl.dot(b_alpha, b_ci, input_precision='ieee')

    if SAVE_ALPHA:
        tl.store(alpha + p_a, b_alpha, mask=m_tm)
    tl.store(beta_r + p_a, b_br, mask=m_tm)
    tl.store(beta_i + p_a, b_bi, mask=m_tm)


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=w, num_stages=1)
        for w in NUM_WARPS
    ],
    key=['BT', 'BM', 'NM'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['TOTAL', 'M'])
def chunk_interdomain_attn_fwd_beta_no_alpha_tiled_kernel(
    a_r,
    a_i,
    readout,
    beta_r,
    beta_i,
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

    b_br = tl.zeros((BT, BM), dtype=tl.float32)
    b_bi = tl.zeros((BT, BM), dtype=tl.float32)
    for n_start in range(0, M, BM):
        o_n = tl.cast(n_start, tl.int64) + tl.arange(0, BM).to(tl.int64)
        m_n = o_n < M_64
        b_al = tl.zeros((BT, BM), dtype=tl.float32)
        for k_start in range(0, M, BM):
            o_k = tl.cast(k_start, tl.int64) + tl.arange(0, BM).to(tl.int64)
            m_k = o_k < M_64
            p_a = (o_t[:, None] * H_64 + i_h) * M_64 + o_k[None, :]
            m_tk = m_t[:, None] & m_k[None, :]
            b_ar = tl.load(a_r + p_a, mask=m_tk, other=0.0).to(tl.float32)
            b_ai = tl.load(a_i + p_a, mask=m_tk, other=0.0).to(tl.float32)
            p_cn = readout + ((i_h * M_64 + o_n[:, None]) * M_64 + o_k[None, :]) * 2
            m_nk = m_n[:, None] & m_k[None, :]
            b_cnr = tl.load(p_cn, mask=m_nk, other=0.0).to(tl.float32)
            b_cni = tl.load(p_cn + 1, mask=m_nk, other=0.0).to(tl.float32)
            b_al += 2.0 * (
                tl.dot(b_ar, tl.trans(b_cnr), input_precision='ieee')
                - tl.dot(b_ai, tl.trans(b_cni), input_precision='ieee')
            )
        b_al = tl.where(m_t[:, None] & m_n[None, :], b_al, 0.0)
        p_cs = readout + ((i_h * M_64 + o_n[:, None]) * M_64 + o_s[None, :]) * 2
        m_ns = m_n[:, None] & m_s[None, :]
        b_csr = tl.load(p_cs, mask=m_ns, other=0.0).to(tl.float32)
        b_csi = tl.load(p_cs + 1, mask=m_ns, other=0.0).to(tl.float32)
        b_br += tl.dot(b_al, b_csr, input_precision='ieee')
        b_bi += tl.dot(b_al, b_csi, input_precision='ieee')

    p_out = (o_t[:, None] * H_64 + i_h) * M_64 + o_s[None, :]
    m_ts = m_t[:, None] & m_s[None, :]
    tl.store(beta_r + p_out, b_br, mask=m_ts)
    tl.store(beta_i + p_out, b_bi, mask=m_ts)


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=w, num_stages=1)
        for w in NUM_WARPS
    ],
    key=['BM'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['TOTAL', 'M'])
def chunk_interdomain_attn_fwd_alpha_tiled_kernel(
    a_r,
    a_i,
    readout,
    alpha,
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

    b_alpha = tl.zeros((BT, BM), dtype=tl.float32)
    for s_start in range(0, M, BM):
        o_s = tl.cast(s_start, tl.int64) + tl.arange(0, BM).to(tl.int64)
        m_s = o_s < M_64
        p_a = (o_t[:, None] * H_64 + i_h) * M_64 + o_s[None, :]
        m_ts = m_t[:, None] & m_s[None, :]
        b_ar = tl.load(a_r + p_a, mask=m_ts, other=0.0).to(tl.float32)
        b_ai = tl.load(a_i + p_a, mask=m_ts, other=0.0).to(tl.float32)
        p_c = readout + ((i_h * M_64 + o_n[:, None]) * M_64 + o_s[None, :]) * 2
        m_ns = m_n[:, None] & m_s[None, :]
        b_cr = tl.load(p_c, mask=m_ns, other=0.0).to(tl.float32)
        b_ci = tl.load(p_c + 1, mask=m_ns, other=0.0).to(tl.float32)
        b_alpha += 2.0 * (
            tl.dot(b_ar, tl.trans(b_cr), input_precision='ieee')
            - tl.dot(b_ai, tl.trans(b_ci), input_precision='ieee')
        )

    p_out = (o_t[:, None] * H_64 + i_h) * M_64 + o_n[None, :]
    tl.store(alpha + p_out, b_alpha, mask=m_t[:, None] & m_n[None, :])


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=w, num_stages=1)
        for w in NUM_WARPS
    ],
    key=['BM'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['TOTAL', 'M'])
def chunk_interdomain_attn_fwd_beta_tiled_kernel(
    alpha,
    readout,
    beta_r,
    beta_i,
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

    b_br = tl.zeros((BT, BM), dtype=tl.float32)
    b_bi = tl.zeros((BT, BM), dtype=tl.float32)
    for n_start in range(0, M, BM):
        o_n = tl.cast(n_start, tl.int64) + tl.arange(0, BM).to(tl.int64)
        m_n = o_n < M_64
        p_al = (o_t[:, None] * H_64 + i_h) * M_64 + o_n[None, :]
        b_al = tl.load(alpha + p_al, mask=m_t[:, None] & m_n[None, :], other=0.0).to(tl.float32)
        p_c = readout + ((i_h * M_64 + o_n[:, None]) * M_64 + o_s[None, :]) * 2
        m_ns = m_n[:, None] & m_s[None, :]
        b_cr = tl.load(p_c, mask=m_ns, other=0.0).to(tl.float32)
        b_ci = tl.load(p_c + 1, mask=m_ns, other=0.0).to(tl.float32)
        b_br += tl.dot(b_al, b_cr, input_precision='ieee')
        b_bi += tl.dot(b_al, b_ci, input_precision='ieee')

    p_out = (o_t[:, None] * H_64 + i_h) * M_64 + o_s[None, :]
    m_ts = m_t[:, None] & m_s[None, :]
    tl.store(beta_r + p_out, b_br, mask=m_ts)
    tl.store(beta_i + p_out, b_bi, mask=m_ts)


def chunk_interdomain_attn_fwd_readout(
    a_r: torch.Tensor,
    a_i: torch.Tensor,
    readout: torch.Tensor,
    output_alpha: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
    B, T, H, M = a_r.shape
    total = B * T
    beta_r = torch.empty((B, T, H, M), device=a_r.device, dtype=torch.float32)
    beta_i = torch.empty((B, T, H, M), device=a_r.device, dtype=torch.float32)
    if M <= 32:
        BT = 64
        num_tb = triton.cdiv(total, BT)
        BM = max(16, triton.next_power_of_2(M))
        alpha = torch.empty((B, T, H, M), device=a_r.device, dtype=torch.float32) if output_alpha else None
        chunk_interdomain_attn_fwd_readout_fused_kernel[(H * num_tb,)](
            a_r=a_r,
            a_i=a_i,
            readout=readout,
            alpha=alpha,
            beta_r=beta_r,
            beta_i=beta_i,
            TOTAL=total,
            M=M,
            H=H,
            BT=BT,
            BM=BM,
            SAVE_ALPHA=output_alpha,
        )
        return alpha, beta_r, beta_i
    if (not output_alpha) and ((M <= 64 and total <= 32) or (M <= 96 and total < 16)):
        BM = 32
        BT = min(64, max(16, triton.next_power_of_2(total)))
        NM = triton.cdiv(M, BM)
        num_tb = triton.cdiv(total, BT)
        chunk_interdomain_attn_fwd_beta_no_alpha_tiled_kernel[(NM * H * num_tb,)](
            a_r=a_r,
            a_i=a_i,
            readout=readout,
            beta_r=beta_r,
            beta_i=beta_i,
            TOTAL=total,
            M=M,
            NM=NM,
            H=H,
            BT=BT,
            BM=BM,
        )
        return None, beta_r, beta_i

    BT = 64
    num_tb = triton.cdiv(total, BT)
    BM = 32
    NM = triton.cdiv(M, BM)
    alpha = torch.empty((B, T, H, M), device=a_r.device, dtype=torch.float32)
    chunk_interdomain_attn_fwd_alpha_tiled_kernel[(NM * H * num_tb,)](
        a_r=a_r,
        a_i=a_i,
        readout=readout,
        alpha=alpha,
        TOTAL=total,
        M=M,
        NM=NM,
        H=H,
        BT=BT,
        BM=BM,
    )
    chunk_interdomain_attn_fwd_beta_tiled_kernel[(NM * H * num_tb,)](
        alpha=alpha,
        readout=readout,
        beta_r=beta_r,
        beta_i=beta_i,
        TOTAL=total,
        M=M,
        NM=NM,
        H=H,
        BT=BT,
        BM=BM,
    )
    if not output_alpha:
        alpha = None
    return alpha, beta_r, beta_i
