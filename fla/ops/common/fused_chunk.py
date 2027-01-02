# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
import triton
import triton.language as tl

from fla.ops.utils import chunk_local_cumsum
from fla.ops.utils.constant import RCP_LN2
from fla.ops.utils.op import exp2, unflatten_program_id
from fla.utils import (
    IS_NVIDIA_HOPPER,
    autocast_custom_bwd,
    autocast_custom_fwd,
    autotune_cache_kwargs,
    check_shared_mem,
    input_guard,
)

HAS_ADA_SMEM = check_shared_mem('ada')
AUTOTUNE_CONFIGS = (
    [triton.Config({}, num_warps=num_warps, num_stages=num_stages)
     for num_warps, num_stages in [(4, 2), (4, 3)]]
    if IS_NVIDIA_HOPPER else
    [triton.Config({}, num_warps=num_warps, num_stages=num_stages)
     for num_warps, num_stages in [(4, 1), (4, 2), (4, 3), (8, 1), (8, 2)]]
)


@triton.jit
def reduce_split_kernel(
    x,
    out,
    N_EL,
    S: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N_EL
    acc = tl.load(x + offs, mask=mask, other=0.0).to(tl.float32)
    for s in tl.static_range(1, S):
        acc += tl.load(x + s * N_EL + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(out + offs, acc.to(out.dtype.element_ty), mask=mask)


def _reduce_split_sum(x: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    S = x.shape[0]
    if S == 1:
        return x[0].to(out_dtype) if x.dtype != out_dtype else x[0]
    out = torch.empty(x.shape[1:], dtype=out_dtype, device=x.device)
    n_el = out.numel()
    if n_el == 0:
        return out
    block = 2048 if x.dtype == torch.float32 else 4096
    reduce_split_kernel[(triton.cdiv(n_el, block),)](
        x, out, n_el, S=S, BLOCK=block, num_warps=8,
    )
    return out


def _choose_split_s(base_ctas: int, max_nt: int, min_ctas: int = 128, min_chunks_per_seg: int = 16) -> int:
    if base_ctas >= min_ctas or max_nt < 2 * min_chunks_per_seg:
        return 1
    s = min(triton.cdiv(min_ctas, base_ctas), max_nt // min_chunks_per_seg, 8)
    return triton.next_power_of_2(s) if s > 1 else 1


@triton.jit
def _unflatten_pid_3(Z: tl.constexpr, Y: tl.constexpr, X: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    return pid % X, (pid // X) % Y, (pid // (X * Y)) % Z, pid // (X * Y * Z)


@triton.jit(do_not_specialize=['T'])
def fused_chunk_fwd_seg_h_kernel(
    k,
    v,
    g,
    g_gamma,
    h_seg,
    g_seg,
    cu_seqlens,
    T,
    NH: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    S: tl.constexpr,
    CHUNKS_PER_SEG: tl.constexpr,
    USE_G: tl.constexpr,
    USE_G_GAMMA: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_v, i_k, i_s, i_nh = _unflatten_pid_3(S, tl.cdiv(K, BK), tl.cdiv(V, BV))
    i_n, i_h = i_nh // H, i_nh % H
    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        T = tl.load(cu_seqlens + i_n + 1).to(tl.int64) - bos
    else:
        bos = (i_n * T).to(tl.int64)
    NT = tl.cdiv(T, BT)
    t_start = i_s * CHUNKS_PER_SEG
    t_end = tl.minimum(t_start + CHUNKS_PER_SEG, NT)

    o_k = i_k * BK + tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    m_k = o_k < K
    m_v = o_v < V

    k = k + (bos * H + i_h) * K
    v = v + (bos * H + i_h) * V

    b_h = tl.zeros([BK, BV], dtype=tl.float32)

    if USE_G_GAMMA:
        b_gamma = tl.load(g_gamma + i_h)

    b_g_seg = 0.0
    for i_t in range(t_start, t_end):
        o_t = i_t.to(tl.int64) * BT + tl.arange(0, BT)
        m_t = o_t < T
        b_k = tl.load(k + o_k[:, None] + o_t[None, :] * (H * K), mask=m_k[:, None] & m_t[None, :], other=0.0)
        b_v = tl.load(v + o_t[:, None] * (H * V) + o_v[None, :], mask=m_t[:, None] & m_v[None, :], other=0.0)
        if USE_G:
            last_idx = tl.minimum(i_t.to(tl.int64) * BT + BT, T.to(tl.int64)) - 1
            b_g = tl.load(g + (bos + o_t) * H + i_h, mask=m_t, other=0.0)
            b_g_last = tl.load(g + (bos + last_idx) * H + i_h)
            b_gk = exp2(b_g_last - b_g)
            b_gn = exp2(b_g_last)
            b_g_seg += b_g_last
        elif USE_G_GAMMA:
            b_g_last = b_gamma * tl.minimum(BT, (T - i_t.to(tl.int64) * BT).to(tl.float32))
            b_gk = tl.where(m_t, exp2(b_g_last - b_gamma * (tl.arange(0, BT) + 1)), 0.0)
            b_gn = exp2(b_g_last)
            b_g_seg += b_g_last
        else:
            b_gk = 1.0
            b_gn = 1.0

        if USE_G or USE_G_GAMMA:
            b_v = (b_v * b_gk[:, None]).to(b_v.dtype)
            b_h *= b_gn
        b_h = tl.dot(b_k, b_v, b_h)

    tl.store(h_seg + (i_s * NH + i_nh) * K * V + o_k[:, None] * V + o_v[None, :], b_h, mask=m_k[:, None] & m_v[None, :])
    tl.store(g_seg + (i_s * NH + i_nh).to(tl.int64), b_g_seg)


@triton.jit(do_not_specialize=['T'])
def fused_chunk_fwd_seg_scan_kernel(
    h_seg,
    g_seg,
    h0,
    h_init,
    ht,
    T,
    NH: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    S: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
):
    i_v, i_k, i_nh = unflatten_program_id(tl.cdiv(V, BV), tl.cdiv(K, BK))
    o_k = i_k * BK + tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    m_kv = (o_k[:, None] < K) & (o_v[None, :] < V)

    b_h = tl.zeros([BK, BV], dtype=tl.float32)
    if USE_INITIAL_STATE:
        p_h0 = h0 + i_nh * K * V + o_k[:, None] * V + o_v[None, :]
        b_h = tl.load(p_h0, mask=m_kv, other=0.0).to(tl.float32)

    for s in tl.static_range(0, S):
        tl.store(h_init + (s * NH + i_nh) * K * V + o_k[:, None] * V + o_v[None, :], b_h, mask=m_kv)
        if s < S - 1 or STORE_FINAL_STATE:
            b_gn = exp2(tl.load(g_seg + (s * NH + i_nh).to(tl.int64)))
            b_h = b_h * b_gn + tl.load(
                h_seg + (s * NH + i_nh) * K * V + o_k[:, None] * V + o_v[None, :],
                mask=m_kv,
                other=0.0,
            )
    if STORE_FINAL_STATE:
        p_ht = ht + i_nh * K * V + o_k[:, None] * V + o_v[None, :]
        tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=m_kv)


@triton.heuristics({
    'USE_G': lambda args: args['g'] is not None,
    'USE_G_GAMMA': lambda args: args['g_gamma'] is not None,
    'USE_INITIAL_STATE': lambda args: args['h0'] is not None,
    'STORE_FINAL_STATE': lambda args: args['ht'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.autotune(
    configs=AUTOTUNE_CONFIGS,
    key=['H', 'K', 'V', 'BT', 'S'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def fused_chunk_fwd_kernel(
    q,
    k,
    v,
    g,
    g_gamma,
    o,
    h0,
    h_init,
    ht,
    cu_seqlens,
    scale,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    NH: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    S: tl.constexpr,
    CHUNKS_PER_SEG: tl.constexpr,
    USE_G: tl.constexpr,
    USE_G_GAMMA: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    IS_SPLIT: tl.constexpr,
):
    if IS_SPLIT:
        i_v, i_k, i_s, i_nh = _unflatten_pid_3(S, tl.cdiv(K, BK), tl.cdiv(V, BV))
    else:
        i_v, i_k, i_nh = unflatten_program_id(tl.cdiv(V, BV), tl.cdiv(K, BK))
        i_s = 0
    i_n, i_h = i_nh // H, i_nh % H

    all = B * T
    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        T = tl.load(cu_seqlens + i_n + 1).to(tl.int64) - bos
    else:
        bos = (i_n * T).to(tl.int64)
    NT = tl.cdiv(T, BT)
    t_start = (i_s * CHUNKS_PER_SEG) if IS_SPLIT else 0
    t_end = tl.minimum(t_start + CHUNKS_PER_SEG, NT) if IS_SPLIT else NT

    o_i = tl.arange(0, BT)
    o_k = i_k * BK + tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    m_k = o_k < K
    m_v = o_v < V
    m_s = o_i[:, None] >= o_i[None, :]

    if USE_G_GAMMA:
        b_gamma = tl.load(g_gamma + i_h)
        b_g = b_gamma * (o_i + 1)
        b_gq = exp2(b_g)

    q = q + (bos * H + i_h) * K
    k = k + (bos * H + i_h) * K
    v = v + (bos * H + i_h) * V
    o = o + (i_k * all + bos) * H * V + i_h * V

    b_h = tl.zeros([BK, BV], dtype=tl.float32)
    if USE_INITIAL_STATE and (not IS_SPLIT or i_s == 0):
        p_h = h0 + i_nh * K * V + o_k[:, None] * V + o_v[None, :]
        b_h = tl.load(p_h, mask=m_k[:, None] & m_v[None, :], other=0.0).to(tl.float32)
    elif IS_SPLIT and i_s > 0:
        p_hi = h_init + (i_s * NH + i_nh) * K * V + o_k[:, None] * V + o_v[None, :]
        b_h = tl.load(p_hi, mask=m_k[:, None] & m_v[None, :], other=0.0)

    for i_t in range(t_start, t_end):
        o_t = i_t * BT + tl.arange(0, BT)
        m_t = o_t < T
        b_q = tl.load(q + o_t[:, None] * (H * K) + o_k[None, :], mask=m_t[:, None] & m_k[None, :], other=0.0)
        b_q = (b_q * scale).to(b_q.dtype)
        b_k = tl.load(k + o_k[:, None] + o_t[None, :] * (H * K), mask=m_k[:, None] & m_t[None, :], other=0.0)
        b_v = tl.load(v + o_t[:, None] * (H * V) + o_v[None, :], mask=m_t[:, None] & m_v[None, :], other=0.0)

        b_s = tl.dot(b_q, b_k)

        if USE_G:
            last_idx = tl.minimum(i_t * BT + BT, T.to(tl.int64)) - 1
            b_g = tl.load(g + (bos + o_t) * H + i_h, mask=m_t, other=0.0)
            b_g_last = tl.load(g + (bos + last_idx) * H + i_h)
            b_gq = exp2(b_g)
            b_gk = exp2(b_g_last - b_g)
            b_gn = exp2(b_g_last)
        elif USE_G_GAMMA:
            b_g_last = b_gamma * tl.minimum(BT, (T - i_t * BT).to(tl.float32))
            b_gk = tl.where(m_t, exp2(b_g_last - b_g), 0.0)
            b_gn = exp2(b_g_last)

        if USE_G or USE_G_GAMMA:
            b_gs = tl.where(m_s & m_t, exp2(b_g[:, None] - b_g[None, :]), 0.0)
            b_s *= b_gs
            b_o = tl.dot(b_s.to(b_q.dtype), b_v) + tl.dot(b_q, b_h.to(b_q.dtype)) * b_gq[:, None]
            b_v = (b_v * b_gk[:, None]).to(b_v.dtype)
            b_h *= b_gn
        else:
            b_s = tl.where(m_s & m_t, b_s, 0.0)
            b_o = tl.dot(b_s.to(b_q.dtype), b_v) + tl.dot(b_q, b_h.to(b_q.dtype))

        b_h = tl.dot(b_k, b_v, b_h)
        tl.store(o + o_t[:, None] * (H * V) + o_v[None, :], b_o.to(o.dtype.element_ty), mask=m_t[:, None] & m_v[None, :])

    if not IS_SPLIT and STORE_FINAL_STATE:
        p_ht = ht + i_nh * K * V + o_k[:, None] * V + o_v[None, :]
        tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=m_k[:, None] & m_v[None, :])


@triton.heuristics({
    'USE_G': lambda args: args['g'] is not None,
    'USE_G_GAMMA': lambda args: args['g_gamma'] is not None,
    'USE_INITIAL_STATE': lambda args: args['h0'] is not None,
    'STORE_H_FINAL': lambda args: args['h_final'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.autotune(
    configs=AUTOTUNE_CONFIGS,
    key=['H', 'K', 'V', 'BT', 'BV', 'S'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def fused_chunk_bwd_dq_kernel(
    q,
    k,
    v,
    g,
    g_gamma,
    do,
    dq,
    dg_q,
    h0,
    h_init,
    h_final,
    cu_seqlens,
    scale,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    NH: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    S: tl.constexpr,
    CHUNKS_PER_SEG: tl.constexpr,
    USE_G: tl.constexpr,
    USE_G_GAMMA: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_H_FINAL: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    IS_SPLIT: tl.constexpr,
):
    if IS_SPLIT:
        i_v, i_k, i_s, i_nh = _unflatten_pid_3(S, tl.cdiv(K, BK), tl.cdiv(V, BV))
    else:
        i_v, i_k, i_nh = unflatten_program_id(tl.cdiv(V, BV), tl.cdiv(K, BK))
        i_s = 0
    i_n, i_h = i_nh // H, i_nh % H

    all = B * T
    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        T = tl.load(cu_seqlens + i_n + 1).to(tl.int64) - bos
    else:
        bos = (i_n * T).to(tl.int64)
    NT = tl.cdiv(T, BT)
    NV_DG = tl.cdiv(V, BV)
    t_start = (i_s * CHUNKS_PER_SEG) if IS_SPLIT else 0
    t_end = tl.minimum(t_start + CHUNKS_PER_SEG, NT) if IS_SPLIT else NT

    o_i = tl.arange(0, BT)
    o_k = i_k * BK + tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    m_k = o_k < K
    m_v = o_v < V
    m_s = o_i[:, None] >= o_i[None, :]

    if USE_G_GAMMA:
        b_gamma = tl.load(g_gamma + i_h)
        b_g = b_gamma * (o_i + 1)
        b_gq = exp2(b_g)

    q = q + (bos * H + i_h) * K
    k = k + (bos * H + i_h) * K
    v = v + (bos * H + i_h) * V
    do = do + (bos * H + i_h) * V
    dq = dq + (i_v * all + bos) * H * K + i_h * K

    b_h = tl.zeros([BV, BK], dtype=tl.float32)
    if USE_INITIAL_STATE and (not IS_SPLIT or i_s == 0):
        p_h = h0 + i_nh * K * V + o_v[:, None] + o_k[None, :] * V
        b_h = tl.load(p_h, mask=m_v[:, None] & m_k[None, :], other=0.0).to(tl.float32)
    elif IS_SPLIT and i_s > 0:
        p_hi = h_init + (i_s * NH + i_nh) * K * V + o_v[:, None] + o_k[None, :] * V
        b_h = tl.load(p_hi, mask=m_v[:, None] & m_k[None, :], other=0.0)

    for i_t in range(t_start, t_end):
        o_t = i_t * BT + tl.arange(0, BT)
        m_t = o_t < T
        b_k = tl.load(k + o_t[:, None] * (H * K) + o_k[None, :], mask=m_t[:, None] & m_k[None, :], other=0.0)
        b_v = tl.load(v + o_v[:, None] + o_t[None, :] * (H * V), mask=m_v[:, None] & m_t[None, :], other=0.0)
        b_do = tl.load(do + o_t[:, None] * (H * V) + o_v[None, :], mask=m_t[:, None] & m_v[None, :], other=0.0)

        b_ds = tl.dot(b_do, b_v) * scale

        if USE_G:
            last_idx = tl.minimum(i_t * BT + BT, T.to(tl.int64)) - 1
            b_g = tl.load(g + (bos + o_t) * H + i_h, mask=m_t, other=0.0)
            b_g_last = tl.load(g + (bos + last_idx) * H + i_h)
            b_gq = exp2(b_g)
            b_gk = exp2(b_g_last - b_g)
            b_gn = exp2(b_g_last)
            b_gs = tl.where(m_s & m_t, exp2(b_g[:, None] - b_g[None, :]), 0.0)
            b_ds = b_ds * b_gs
            b_q = tl.load(q + o_t[:, None] * (H * K) + o_k[None, :], mask=m_t[:, None] & m_k[None, :], other=0.0)
            b_dq = tl.dot(b_ds, b_k.to(tl.float32), input_precision='tf32') + tl.dot((b_do * (b_gq[:, None] * scale)).to(tl.float32), b_h, input_precision='tf32')
            p_dg = dg_q + ((i_k * NV_DG + i_v) * all + (bos + o_t)) * H + i_h
            tl.store(p_dg, tl.sum(b_q.to(tl.float32) * b_dq, 1).to(p_dg.dtype.element_ty), mask=m_t)
            b_h = b_h * b_gn + tl.dot(b_v, (b_k * b_gk[:, None]).to(b_k.dtype))
        elif USE_G_GAMMA:
            b_g_last = b_gamma * tl.minimum(BT, (T - i_t * BT).to(tl.float32))
            b_gk = tl.where(m_t, exp2(b_g_last - b_g), 0.0)
            b_gn = exp2(b_g_last)
            b_gs = tl.where(m_s & m_t, exp2(b_g[:, None] - b_g[None, :]), 0.0)
            b_ds = b_ds * b_gs
            b_dq = tl.dot(b_ds, b_k.to(tl.float32), input_precision='tf32') + tl.dot((b_do * (b_gq[:, None] * scale)).to(tl.float32), b_h, input_precision='tf32')
            b_h = b_h * b_gn + tl.dot(b_v, (b_k * b_gk[:, None]).to(b_k.dtype))
        else:
            b_ds = tl.where(m_s & m_t, b_ds, 0.0)
            b_dq = tl.dot(b_ds, b_k.to(tl.float32), input_precision='tf32') + tl.dot((b_do * scale).to(tl.float32), b_h, input_precision='tf32')
            b_h = tl.dot(b_v, b_k, b_h)

        tl.store(dq + o_t[:, None] * (H * K) + o_k[None, :], b_dq.to(dq.dtype.element_ty), mask=m_t[:, None] & m_k[None, :])

    if not IS_SPLIT and STORE_H_FINAL:
        p_hf = h_final + i_nh * K * V + o_k[:, None] * V + o_v[None, :]
        tl.store(p_hf, tl.trans(b_h).to(p_hf.dtype.element_ty), mask=m_k[:, None] & m_v[None, :])


@triton.jit(do_not_specialize=['T'])
def fused_chunk_bwd_seg_dh_kernel(
    q,
    g,
    g_gamma,
    do,
    dh_seg,
    g_seg,
    cu_seqlens,
    scale,
    T,
    NH: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    S: tl.constexpr,
    CHUNKS_PER_SEG: tl.constexpr,
    USE_G: tl.constexpr,
    USE_G_GAMMA: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_v, i_k, i_s, i_nh = _unflatten_pid_3(S, tl.cdiv(K, BK), tl.cdiv(V, BV))
    i_n, i_h = i_nh // H, i_nh % H
    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        T = tl.load(cu_seqlens + i_n + 1).to(tl.int64) - bos
    else:
        bos = (i_n * T).to(tl.int64)
    NT = tl.cdiv(T, BT)
    t_start = i_s * CHUNKS_PER_SEG
    t_end = tl.minimum(t_start + CHUNKS_PER_SEG, NT)

    o_i = tl.arange(0, BT)
    o_k = i_k * BK + tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    m_k = o_k < K
    m_v = o_v < V

    q = q + (bos * H + i_h) * K
    do = do + (bos * H + i_h) * V

    b_dh = tl.zeros([BK, BV], dtype=tl.float32)

    if USE_G_GAMMA:
        b_gamma = tl.load(g_gamma + i_h)
        b_g = b_gamma * (o_i + 1)
        b_gq = exp2(b_g)

    b_g_seg = 0.0
    for i_t in range(t_end - 1, t_start - 1, -1):
        o_t = i_t.to(tl.int64) * BT + tl.arange(0, BT)
        m_t = o_t < T
        b_q = tl.load(q + o_k[:, None] + o_t[None, :] * (H * K), mask=m_k[:, None] & m_t[None, :], other=0.0)
        b_do = tl.load(do + o_t[:, None] * (H * V) + o_v[None, :], mask=m_t[:, None] & m_v[None, :], other=0.0)
        if USE_G:
            last_idx = tl.minimum(i_t.to(tl.int64) * BT + BT, T.to(tl.int64)) - 1
            b_g = tl.load(g + (bos + o_t) * H + i_h, mask=m_t, other=0.0)
            b_g_last = tl.load(g + (bos + last_idx) * H + i_h)
            b_gq = exp2(b_g)
            b_gn = exp2(b_g_last)
            b_g_seg += b_g_last
        elif USE_G_GAMMA:
            b_g_last = b_gamma * tl.minimum(BT, (T - i_t.to(tl.int64) * BT).to(tl.float32))
            b_gn = exp2(b_g_last)
            b_g_seg += b_g_last
        else:
            b_gq = 1.0
            b_gn = 1.0

        if USE_G or USE_G_GAMMA:
            b_dh = b_dh * b_gn + tl.dot(b_q, (b_do * (b_gq[:, None] * scale)).to(b_do.dtype))
        else:
            b_dh = tl.dot(b_q, (b_do * scale).to(b_do.dtype), b_dh)

    tl.store(dh_seg + (i_s * NH + i_nh) * K * V + o_k[:, None] * V + o_v[None, :], b_dh, mask=m_k[:, None] & m_v[None, :])
    tl.store(g_seg + (i_s * NH + i_nh).to(tl.int64), b_g_seg)


@triton.jit(do_not_specialize=['T'])
def fused_chunk_bwd_seg_dh_scan_kernel(
    dh_seg,
    g_seg,
    dht,
    dh_init,
    dh0,
    NH: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    S: tl.constexpr,
    USE_FINAL_STATE: tl.constexpr,
    STORE_INITIAL_STATE_GRADIENT: tl.constexpr,
):
    i_v, i_k, i_nh = unflatten_program_id(tl.cdiv(V, BV), tl.cdiv(K, BK))
    o_k = i_k * BK + tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    m_kv = (o_k[:, None] < K) & (o_v[None, :] < V)

    b_dh = tl.zeros([BK, BV], dtype=tl.float32)
    if USE_FINAL_STATE:
        p_dht = dht + i_nh * K * V + o_k[:, None] * V + o_v[None, :]
        b_dh = tl.load(p_dht, mask=m_kv, other=0.0).to(tl.float32)

    for idx in tl.static_range(0, S):
        s = S - 1 - idx
        tl.store(dh_init + (s * NH + i_nh) * K * V + o_k[:, None] * V + o_v[None, :], b_dh, mask=m_kv)
        if s > 0 or STORE_INITIAL_STATE_GRADIENT:
            b_gn = exp2(tl.load(g_seg + (s * NH + i_nh).to(tl.int64)))
            b_dh = b_dh * b_gn + tl.load(
                dh_seg + (s * NH + i_nh) * K * V + o_k[:, None] * V + o_v[None, :],
                mask=m_kv,
                other=0.0,
            )
    if STORE_INITIAL_STATE_GRADIENT:
        p_dh0 = dh0 + i_nh * K * V + o_k[:, None] * V + o_v[None, :]
        tl.store(p_dh0, b_dh.to(p_dh0.dtype.element_ty), mask=m_kv)


@triton.heuristics({
    'USE_G': lambda args: args['g'] is not None,
    'USE_G_GAMMA': lambda args: args['g_gamma'] is not None,
    'USE_FINAL_STATE': lambda args: args['dht'] is not None,
    'USE_DG_LAST': lambda args: args['dg_last_init'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.autotune(
    configs=AUTOTUNE_CONFIGS,
    key=['H', 'K', 'V', 'BT', 'BV', 'S'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def fused_chunk_bwd_dk_kernel(
    q,
    k,
    v,
    g,
    g_gamma,
    do,
    dk,
    dg_q,
    dg,
    dg_last_init,
    seg_dg_sum,
    dht,
    dh_init,
    cu_seqlens,
    scale,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    NH: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    S: tl.constexpr,
    CHUNKS_PER_SEG: tl.constexpr,
    USE_G: tl.constexpr,
    USE_G_GAMMA: tl.constexpr,
    USE_FINAL_STATE: tl.constexpr,
    USE_DG_LAST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    IS_SPLIT: tl.constexpr,
):
    if IS_SPLIT:
        i_v, i_k, i_s, i_nh = _unflatten_pid_3(S, tl.cdiv(K, BK), tl.cdiv(V, BV))
    else:
        i_v, i_k, i_nh = unflatten_program_id(tl.cdiv(V, BV), tl.cdiv(K, BK))
        i_s = 0
    i_n, i_h = i_nh // H, i_nh % H

    all = B * T
    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        T = tl.load(cu_seqlens + i_n + 1).to(tl.int64) - bos
    else:
        bos = (i_n * T).to(tl.int64)
    NT = tl.cdiv(T, BT)
    NV_DG = tl.cdiv(V, BV)
    t_start = (i_s * CHUNKS_PER_SEG) if IS_SPLIT else 0
    t_end = tl.minimum(t_start + CHUNKS_PER_SEG, NT) if IS_SPLIT else NT

    o_i = tl.arange(0, BT)
    o_k = i_k * BK + tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    m_k = o_k < K
    m_v = o_v < V
    m_s_t = o_i[None, :] >= o_i[:, None]

    if USE_G_GAMMA:
        b_gamma = tl.load(g_gamma + i_h)
        b_g = b_gamma * (o_i + 1)
        b_gq = exp2(b_g)

    q = q + (bos * H + i_h) * K
    k = k + (bos * H + i_h) * K
    v = v + (bos * H + i_h) * V
    do = do + (bos * H + i_h) * V
    dk = dk + (i_v * all + bos) * H * K + i_h * K

    b_dh = tl.zeros([BK, BV], dtype=tl.float32)
    if IS_SPLIT:
        p_dhi = dh_init + (i_s * NH + i_nh) * K * V + o_k[:, None] * V + o_v[None, :]
        b_dh = tl.load(p_dhi, mask=m_k[:, None] & m_v[None, :], other=0.0)
    elif USE_FINAL_STATE:
        p_dht = dht + i_nh * K * V + o_k[:, None] * V + o_v[None, :]
        b_dh = tl.load(p_dht, mask=m_k[:, None] & m_v[None, :], other=0.0).to(tl.float32)

    b_dg_last = tl.zeros([], dtype=tl.float32)
    if not IS_SPLIT and USE_DG_LAST and i_k == 0 and i_v == 0:
        b_dg_last = tl.load(dg_last_init + i_nh).to(tl.float32)

    for i_t in range(t_end - 1, t_start - 1, -1):
        o_t = i_t * BT + tl.arange(0, BT)
        m_t = o_t < T
        b_q = tl.load(q + o_k[:, None] + o_t[None, :] * (H * K), mask=m_k[:, None] & m_t[None, :], other=0.0)
        b_v = tl.load(v + o_t[:, None] * (H * V) + o_v[None, :], mask=m_t[:, None] & m_v[None, :], other=0.0)
        b_do = tl.load(do + o_t[:, None] * (H * V) + o_v[None, :], mask=m_t[:, None] & m_v[None, :], other=0.0)

        b_ds = tl.dot(b_v, tl.trans(b_do))

        if USE_G:
            last_idx = tl.minimum(i_t * BT + BT, T.to(tl.int64)) - 1
            b_g = tl.load(g + (bos + o_t) * H + i_h, mask=m_t, other=0.0)
            b_g_last = tl.load(g + (bos + last_idx) * H + i_h)
            b_gq = exp2(b_g)
            b_gk = exp2(b_g_last - b_g)
            b_gn = exp2(b_g_last)

            m_ct = m_s_t & m_t[:, None] & m_t[None, :]
            b_gs_t = tl.where(m_ct, exp2(tl.where(m_ct, b_g[None, :] - b_g[:, None], 0.0)), 0.0) * scale
            b_ds = b_ds * b_gs_t
            b_dk = tl.dot(b_v.to(tl.float32), tl.trans(b_dh), input_precision='tf32') * b_gk[:, None]
            b_dk = tl.dot(b_ds, tl.trans(b_q).to(tl.float32), acc=b_dk, input_precision='tf32')
            tl.store(dk + o_t[:, None] * (H * K) + o_k[None, :], b_dk.to(dk.dtype.element_ty), mask=m_t[:, None] & m_k[None, :])

            b_k = tl.load(k + o_t[:, None] * (H * K) + o_k[None, :], mask=m_t[:, None] & m_k[None, :], other=0.0)
            p_dgq = dg_q + ((i_k * NV_DG + i_v) * all + (bos + o_t)) * H + i_h
            p_dg = dg + ((i_k * NV_DG + i_v) * all + (bos + o_t)) * H + i_h
            b_dg_t = tl.where(m_t, tl.load(p_dgq, mask=m_t, other=0.0) - tl.sum(b_k.to(tl.float32) * b_dk, 1), 0.0)
            b_dg_last += tl.sum(b_dg_t, 0)
            b_dg = b_dg_last + b_dg_t - tl.cumsum(b_dg_t, 0)
            tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), mask=m_t)

            b_dh = b_dh * b_gn + tl.dot(b_q, (b_do * (b_gq[:, None] * scale)).to(b_do.dtype))
        elif USE_G_GAMMA:
            b_g_last = b_gamma * tl.minimum(BT, (T - i_t * BT).to(tl.float32))
            b_gk = tl.where(m_t, exp2(b_g_last - b_g), 0.0)
            b_gn = exp2(b_g_last)
            m_ct = m_s_t & m_t[:, None] & m_t[None, :]
            b_gs_t = tl.where(m_ct, exp2(tl.where(m_ct, b_g[None, :] - b_g[:, None], 0.0)), 0.0) * scale
            b_ds = b_ds * b_gs_t
            b_dk = tl.dot(b_v.to(tl.float32), tl.trans(b_dh), input_precision='tf32') * b_gk[:, None]
            b_dk = tl.dot(b_ds, tl.trans(b_q).to(tl.float32), acc=b_dk, input_precision='tf32')
            tl.store(dk + o_t[:, None] * (H * K) + o_k[None, :], b_dk.to(dk.dtype.element_ty), mask=m_t[:, None] & m_k[None, :])
            b_dh = b_dh * b_gn + tl.dot(b_q, (b_do * (b_gq[:, None] * scale)).to(b_do.dtype))
        else:
            m_ct = m_s_t & m_t[:, None] & m_t[None, :]
            b_ds = tl.where(m_ct, b_ds * scale, 0.0)
            b_dk = tl.dot(b_v.to(tl.float32), tl.trans(b_dh), input_precision='tf32')
            b_dk = tl.dot(b_ds, tl.trans(b_q).to(tl.float32), acc=b_dk, input_precision='tf32')
            tl.store(dk + o_t[:, None] * (H * K) + o_k[None, :], b_dk.to(dk.dtype.element_ty), mask=m_t[:, None] & m_k[None, :])
            b_dh = tl.dot(b_q, (b_do * scale).to(b_do.dtype), b_dh)

    if IS_SPLIT and USE_G:
        tl.store(seg_dg_sum + ((i_k * NV_DG + i_v) * S + i_s) * NH + i_nh, b_dg_last)


@triton.heuristics({
    'USE_INITIAL_STATE': lambda args: args['dg_last_init'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.jit(do_not_specialize=['T'])
def fused_chunk_bwd_dg_seg_scan_kernel(
    dg,
    seg_dg_sum,
    dg_last_init,
    cu_seqlens,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    NH: tl.constexpr,
    NK: tl.constexpr,
    NV: tl.constexpr,
    BT: tl.constexpr,
    S: tl.constexpr,
    CHUNKS_PER_SEG: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_v, i_k, i_nh = unflatten_program_id(NV, NK)
    i_kv = i_k * NV + i_v
    i_n, i_h = i_nh // H, i_nh % H
    all = B * T
    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        T = tl.load(cu_seqlens + i_n + 1).to(tl.int64) - bos
    else:
        bos = (i_n * T).to(tl.int64)
    NT = tl.cdiv(T, BT)

    dg_base = dg + (i_kv * all + bos) * H + i_h
    b_off = tl.load(dg_last_init + i_nh).to(tl.float32) if (USE_INITIAL_STATE and i_k == 0 and i_v == 0) else tl.zeros([], dtype=tl.float32)

    for idx in range(0, S):
        s = S - 1 - idx
        t_start = s * CHUNKS_PER_SEG
        t_end = tl.minimum(t_start + CHUNKS_PER_SEG, NT)
        for i_t in range(t_end - 1, t_start - 1, -1):
            o_t = i_t.to(tl.int64) * BT + tl.arange(0, BT)
            m_t = o_t < T
            p_dg = dg_base + o_t * H
            b_dg = tl.load(p_dg, mask=m_t, other=0.0) + b_off
            tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), mask=m_t)
        b_off += tl.load(seg_dg_sum + (i_kv * S + s) * NH + i_nh)


@triton.heuristics({
    'USE_G': lambda args: args['g'] is not None,
    'USE_G_GAMMA': lambda args: args['g_gamma'] is not None,
    'USE_FINAL_STATE': lambda args: args['dht'] is not None,
    'STORE_INITIAL_STATE_GRADIENT': lambda args: args['dh0'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.autotune(
    configs=AUTOTUNE_CONFIGS,
    key=['H', 'K', 'V', 'BT', 'BV', 'S'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def fused_chunk_bwd_dv_kernel(
    q,
    k,
    v,
    g,
    g_gamma,
    do,
    dv,
    dht,
    dh_init,
    dh0,
    cu_seqlens,
    scale,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    NH: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    S: tl.constexpr,
    CHUNKS_PER_SEG: tl.constexpr,
    USE_G: tl.constexpr,
    USE_G_GAMMA: tl.constexpr,
    USE_FINAL_STATE: tl.constexpr,
    STORE_INITIAL_STATE_GRADIENT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    IS_SPLIT: tl.constexpr,
):
    if IS_SPLIT:
        i_v, i_k, i_s, i_nh = _unflatten_pid_3(S, tl.cdiv(K, BK), tl.cdiv(V, BV))
    else:
        i_v, i_k, i_nh = unflatten_program_id(tl.cdiv(V, BV), tl.cdiv(K, BK))
        i_s = 0
    i_n, i_h = i_nh // H, i_nh % H

    all = B * T
    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        T = tl.load(cu_seqlens + i_n + 1).to(tl.int64) - bos
    else:
        bos = (i_n * T).to(tl.int64)
    NT = tl.cdiv(T, BT)
    t_start = (i_s * CHUNKS_PER_SEG) if IS_SPLIT else 0
    t_end = tl.minimum(t_start + CHUNKS_PER_SEG, NT) if IS_SPLIT else NT

    o_i = tl.arange(0, BT)
    o_k = i_k * BK + tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    m_k = o_k < K
    m_v = o_v < V
    m_s_t = o_i[None, :] >= o_i[:, None]

    if USE_G_GAMMA:
        b_gamma = tl.load(g_gamma + i_h)
        b_g = b_gamma * (o_i + 1)
        b_gq = exp2(b_g)

    q = q + (bos * H + i_h) * K
    k = k + (bos * H + i_h) * K
    v = v + (bos * H + i_h) * V
    do = do + (bos * H + i_h) * V
    dv = dv + (i_k * all + bos) * H * V + i_h * V

    b_dh = tl.zeros([BK, BV], dtype=tl.float32)
    if IS_SPLIT:
        p_dhi = dh_init + (i_s * NH + i_nh) * K * V + o_k[:, None] * V + o_v[None, :]
        b_dh = tl.load(p_dhi, mask=m_k[:, None] & m_v[None, :], other=0.0)
    elif USE_FINAL_STATE:
        p_dht = dht + i_nh * K * V + o_k[:, None] * V + o_v[None, :]
        b_dh = tl.load(p_dht, mask=m_k[:, None] & m_v[None, :], other=0.0).to(tl.float32)

    for i_t in range(t_end - 1, t_start - 1, -1):
        o_t = i_t * BT + tl.arange(0, BT)
        m_t = o_t < T
        b_k = tl.load(k + o_t[:, None] * (H * K) + o_k[None, :], mask=m_t[:, None] & m_k[None, :], other=0.0)
        b_q = tl.load(q + o_k[:, None] + o_t[None, :] * (H * K), mask=m_k[:, None] & m_t[None, :], other=0.0)
        b_do = tl.load(do + o_t[:, None] * (H * V) + o_v[None, :], mask=m_t[:, None] & m_v[None, :], other=0.0)

        b_s = tl.dot(b_k, b_q)

        if USE_G:
            last_idx = tl.minimum(i_t * BT + BT, T.to(tl.int64)) - 1
            b_g = tl.load(g + (bos + o_t) * H + i_h, mask=m_t, other=0.0)
            b_g_last = tl.load(g + (bos + last_idx) * H + i_h)
            b_gq = exp2(b_g)
            b_gk = exp2(b_g_last - b_g)
            b_gn = exp2(b_g_last)
            m_ct = m_s_t & m_t[:, None] & m_t[None, :]
            b_gs = tl.where(m_ct, exp2(tl.where(m_ct, b_g[None, :] - b_g[:, None], 0.0)), 0.0) * scale
            b_s = b_s * b_gs
            b_dv = tl.dot(b_s.to(b_do.dtype), b_do) + tl.dot(b_k, b_dh.to(b_k.dtype)) * b_gk[:, None]
            b_dh = b_dh * b_gn + tl.dot(b_q, (b_do * (b_gq[:, None] * scale)).to(b_do.dtype))
        elif USE_G_GAMMA:
            b_g_last = b_gamma * tl.minimum(BT, (T - i_t * BT).to(tl.float32))
            b_gk = tl.where(m_t, exp2(b_g_last - b_g), 0.0)
            b_gn = exp2(b_g_last)
            m_ct = m_s_t & m_t[:, None] & m_t[None, :]
            b_gs = tl.where(m_ct, exp2(tl.where(m_ct, b_g[None, :] - b_g[:, None], 0.0)), 0.0) * scale
            b_s = b_s * b_gs
            b_dv = tl.dot(b_s.to(b_do.dtype), b_do) + tl.dot(b_k, b_dh.to(b_k.dtype)) * b_gk[:, None]
            b_dh = b_dh * b_gn + tl.dot(b_q, (b_do * (b_gq[:, None] * scale)).to(b_do.dtype))
        else:
            m_ct = m_s_t & m_t[:, None] & m_t[None, :]
            b_s = tl.where(m_ct, b_s * scale, 0.0)
            b_dv = tl.dot(b_s.to(b_do.dtype), b_do) + tl.dot(b_k, b_dh.to(b_k.dtype))
            b_dh = tl.dot(b_q, (b_do * scale).to(b_do.dtype), b_dh)

        tl.store(dv + o_t[:, None] * (H * V) + o_v[None, :], b_dv.to(dv.dtype.element_ty), mask=m_t[:, None] & m_v[None, :])

    if not IS_SPLIT and STORE_INITIAL_STATE_GRADIENT:
        p_dh0 = dh0 + i_nh * K * V + o_k[:, None] * V + o_v[None, :]
        tl.store(p_dh0, b_dh.to(p_dh0.dtype.element_ty), mask=m_k[:, None] & m_v[None, :])


def fused_chunk_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None = None,
    g_gamma: torch.Tensor | None = None,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
):
    B, T, H, K, V = *q.shape, v.shape[-1]
    BT = chunk_size
    BK = min(max(triton.next_power_of_2(K), 16), 64 if q.dtype == torch.float32 else 128)
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    NK = triton.cdiv(K, BK)

    o = v.new_empty(NK, *v.shape, dtype=torch.float) if NK > 1 else torch.empty_like(v)
    ht = k.new_empty(N, H, K, V, dtype=torch.float) if output_final_state else None

    BV = min(max(triton.next_power_of_2(V), 16), 64)
    NV = triton.cdiv(V, BV)
    max_nt = triton.cdiv(T, BT)
    S = _choose_split_s(N * H * NK * NV, max_nt) if T > 0 else 1
    h_init = None
    if S > 1:
        chunks_per_seg = triton.cdiv(max_nt, S)
        BV_seg = min(BV, 64)
        h_seg = torch.empty(S, N * H, K, V, dtype=torch.float32, device=k.device)
        g_seg = torch.empty(S, N * H, dtype=torch.float32, device=k.device)
        h_init = torch.empty_like(h_seg)
        seg_stages = 1 if k.dtype == torch.float32 else 2
        fused_chunk_fwd_seg_h_kernel[(triton.cdiv(V, BV_seg) * NK * S * N * H,)](
            k=k,
            v=v,
            g=g,
            g_gamma=g_gamma,
            h_seg=h_seg,
            g_seg=g_seg,
            cu_seqlens=cu_seqlens,
            T=T,
            NH=N * H,
            H=H,
            K=K,
            V=V,
            BT=BT,
            BK=BK,
            BV=BV_seg,
            S=S,
            CHUNKS_PER_SEG=chunks_per_seg,
            USE_G=g is not None,
            USE_G_GAMMA=g_gamma is not None,
            IS_VARLEN=cu_seqlens is not None,
            num_stages=seg_stages,
        )
        fused_chunk_fwd_seg_scan_kernel[(triton.cdiv(V, BV_seg) * NK * N * H,)](
            h_seg=h_seg,
            g_seg=g_seg,
            h0=initial_state,
            h_init=h_init,
            ht=ht,
            T=T,
            NH=N * H,
            K=K,
            V=V,
            BK=BK,
            BV=BV_seg,
            S=S,
            USE_INITIAL_STATE=initial_state is not None,
            STORE_FINAL_STATE=output_final_state,
        )
    else:
        chunks_per_seg = max_nt

    fused_chunk_fwd_kernel[(NV * NK * S * N * H,)](
        q=q,
        k=k,
        v=v,
        g=g,
        g_gamma=g_gamma,
        o=o,
        h0=initial_state,
        h_init=h_init,
        ht=ht,
        cu_seqlens=cu_seqlens,
        scale=scale,
        B=B,
        NH=N * H,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
        BK=BK,
        BV=BV,
        S=S,
        CHUNKS_PER_SEG=chunks_per_seg,
        IS_SPLIT=S > 1,
    )
    if NK > 1:
        o = _reduce_split_sum(o, v.dtype)
    return o, ht


def fused_chunk_bwd(
    q,
    k,
    v,
    g,
    g_gamma,
    do,
    scale,
    initial_state: torch.Tensor,
    dht: torch.Tensor,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
):
    B, T, H, K, V = *q.shape, v.shape[-1]
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    BT = chunk_size
    BK_dq = min(max(triton.next_power_of_2(K), 16), 64)
    BK_dv = min(max(triton.next_power_of_2(K), 16), 64 if q.dtype == torch.float32 else 128)
    BV_dq = min(max(triton.next_power_of_2(V), 16), 128 if (HAS_ADA_SMEM and q.dtype != torch.float32) else 64)
    BV_dv = min(max(triton.next_power_of_2(V), 16), 64)
    NK_dq, NV_dq = triton.cdiv(K, BK_dq), triton.cdiv(V, BV_dq)
    NK_dv, NV_dv = triton.cdiv(K, BK_dv), triton.cdiv(V, BV_dv)

    max_nt = triton.cdiv(T, BT)
    S_dq = _choose_split_s(N * H * NK_dq * NV_dq, max_nt) if T > 0 else 1
    S_dv = _choose_split_s(N * H * NK_dv * NV_dv, max_nt) if T > 0 else 1

    dq = q.new_empty(NV_dq, *q.shape, dtype=torch.float) if NV_dq > 1 else torch.empty_like(q)
    dk = k.new_empty(NV_dq, *k.shape, dtype=torch.float) if NV_dq > 1 else torch.empty_like(k)
    dv = v.new_empty(NK_dv, *v.shape, dtype=torch.float) if NK_dv > 1 else torch.empty_like(v)
    dg_q = g.new_empty(NK_dq * NV_dq, *g.shape, dtype=torch.float) if g is not None else None
    dg = g.new_empty(NK_dq * NV_dq, *g.shape, dtype=torch.float) if g is not None else None
    h_final = k.new_empty(N, H, K, V, dtype=torch.float) if (g is not None and dht is not None) else None
    dh0 = torch.empty_like(initial_state) if initial_state is not None else None

    h_init_dq, dh_init_dk, dh_init_dv = None, None, None
    seg_dg_sum = None
    cps_dq = max_nt
    cps_dv = max_nt

    seg_stages = 1 if q.dtype == torch.float32 else 2

    if S_dq > 1:
        BV_seg = min(BV_dq, 64)
        cps_dq = triton.cdiv(max_nt, S_dq)
        h_seg = torch.empty(S_dq, N * H, K, V, dtype=torch.float32, device=k.device)
        g_seg = torch.empty(S_dq, N * H, dtype=torch.float32, device=k.device)
        h_init_dq = torch.empty_like(h_seg)
        fused_chunk_fwd_seg_h_kernel[(triton.cdiv(V, BV_seg) * NK_dq * S_dq * N * H,)](
            k=k, v=v, g=g, g_gamma=g_gamma,
            h_seg=h_seg, g_seg=g_seg, cu_seqlens=cu_seqlens, T=T,
            NH=N * H, H=H, K=K, V=V, BT=BT, BK=BK_dq, BV=BV_seg,
            S=S_dq, CHUNKS_PER_SEG=cps_dq,
            USE_G=g is not None, USE_G_GAMMA=g_gamma is not None,
            IS_VARLEN=cu_seqlens is not None, num_stages=seg_stages,
        )
        ht_tmp = k.new_empty(N, H, K, V, dtype=torch.float) if (g is not None and dht is not None) else None
        fused_chunk_fwd_seg_scan_kernel[(triton.cdiv(V, BV_seg) * NK_dq * N * H,)](
            h_seg=h_seg, g_seg=g_seg, h0=initial_state, h_init=h_init_dq, ht=ht_tmp, T=T,
            NH=N * H, K=K, V=V, BK=BK_dq, BV=BV_seg, S=S_dq,
            USE_INITIAL_STATE=initial_state is not None,
            STORE_FINAL_STATE=ht_tmp is not None,
        )
        if ht_tmp is not None:
            h_final = ht_tmp

    if S_dq > 1:
        BV_seg = min(BV_dq, 64)
        dh_seg = torch.empty(S_dq, N * H, K, V, dtype=torch.float32, device=k.device)
        g_seg_b = torch.empty(S_dq, N * H, dtype=torch.float32, device=k.device)
        dh_init_dk = torch.empty_like(dh_seg)
        fused_chunk_bwd_seg_dh_kernel[(triton.cdiv(V, BV_seg) * NK_dq * S_dq * N * H,)](
            q=q, g=g, g_gamma=g_gamma, do=do,
            dh_seg=dh_seg, g_seg=g_seg_b, cu_seqlens=cu_seqlens, scale=scale, T=T,
            NH=N * H, H=H, K=K, V=V, BT=BT, BK=BK_dq, BV=BV_seg,
            S=S_dq, CHUNKS_PER_SEG=cps_dq,
            USE_G=g is not None, USE_G_GAMMA=g_gamma is not None,
            IS_VARLEN=cu_seqlens is not None, num_stages=seg_stages,
        )
        fused_chunk_bwd_seg_dh_scan_kernel[(triton.cdiv(V, BV_seg) * NK_dq * N * H,)](
            dh_seg=dh_seg, g_seg=g_seg_b, dht=dht, dh_init=dh_init_dk, dh0=dh0 if S_dq == S_dv else None,
            NH=N * H, K=K, V=V, BK=BK_dq, BV=BV_seg, S=S_dq,
            USE_FINAL_STATE=dht is not None,
            STORE_INITIAL_STATE_GRADIENT=(dh0 is not None and S_dq == S_dv),
        )
        if g is not None:
            seg_dg_sum = torch.empty(NK_dq * NV_dq, S_dq, N * H, dtype=torch.float32, device=k.device)

    if S_dv > 1:
        cps_dv = triton.cdiv(max_nt, S_dv)
        if S_dv == S_dq:
            dh_init_dv = dh_init_dk
        else:
            BV_seg = min(BV_dv, 64)
            dh_seg_dv = torch.empty(S_dv, N * H, K, V, dtype=torch.float32, device=k.device)
            g_seg_dv = torch.empty(S_dv, N * H, dtype=torch.float32, device=k.device)
            dh_init_dv = torch.empty_like(dh_seg_dv)
            fused_chunk_bwd_seg_dh_kernel[(triton.cdiv(V, BV_seg) * NK_dv * S_dv * N * H,)](
                q=q, g=g, g_gamma=g_gamma, do=do,
                dh_seg=dh_seg_dv, g_seg=g_seg_dv, cu_seqlens=cu_seqlens, scale=scale, T=T,
                NH=N * H, H=H, K=K, V=V, BT=BT, BK=BK_dv, BV=BV_seg,
                S=S_dv, CHUNKS_PER_SEG=cps_dv,
                USE_G=g is not None, USE_G_GAMMA=g_gamma is not None,
                IS_VARLEN=cu_seqlens is not None, num_stages=seg_stages,
            )
            fused_chunk_bwd_seg_dh_scan_kernel[(triton.cdiv(V, BV_seg) * NK_dv * N * H,)](
                dh_seg=dh_seg_dv, g_seg=g_seg_dv, dht=dht, dh_init=dh_init_dv, dh0=dh0,
                NH=N * H, K=K, V=V, BK=BK_dv, BV=BV_seg, S=S_dv,
                USE_FINAL_STATE=dht is not None,
                STORE_INITIAL_STATE_GRADIENT=dh0 is not None,
            )

    # 1. bwd_dq (also computes dg_q and h_final when S_dq == 1)
    fused_chunk_bwd_dq_kernel[(NV_dq * NK_dq * S_dq * N * H,)](
        q=q, k=k, v=v, g=g, g_gamma=g_gamma, do=do,
        dq=dq, dg_q=dg_q, h0=initial_state, h_init=h_init_dq, h_final=h_final if S_dq == 1 else None,
        cu_seqlens=cu_seqlens, scale=scale, B=B, NH=N * H, T=T, H=H, K=K, V=V, BT=BT, BK=BK_dq, BV=BV_dq,
        S=S_dq, CHUNKS_PER_SEG=cps_dq, IS_SPLIT=S_dq > 1,
    )
    if NV_dq > 1:
        dq = _reduce_split_sum(dq, q.dtype)

    dg_last_init = (h_final * dht).sum(dim=(-1, -2)) if (h_final is not None and dht is not None) else None

    # 2. bwd_dk (also computes dg using dg_q and dg_last_init)
    fused_chunk_bwd_dk_kernel[(NV_dq * NK_dq * S_dq * N * H,)](
        q=q, k=k, v=v, g=g, g_gamma=g_gamma, do=do,
        dk=dk, dg_q=dg_q, dg=dg, dg_last_init=dg_last_init if S_dq == 1 else None,
        seg_dg_sum=seg_dg_sum, dht=dht if S_dq == 1 else None, dh_init=dh_init_dk,
        cu_seqlens=cu_seqlens, scale=scale, B=B, NH=N * H, T=T, H=H, K=K, V=V, BT=BT, BK=BK_dq, BV=BV_dq,
        S=S_dq, CHUNKS_PER_SEG=cps_dq, IS_SPLIT=S_dq > 1,
    )
    if NV_dq > 1:
        dk = _reduce_split_sum(dk, k.dtype)
    if dg is not None:
        if S_dq > 1:
            fused_chunk_bwd_dg_seg_scan_kernel[(NV_dq * NK_dq * N * H,)](
                dg=dg, seg_dg_sum=seg_dg_sum, dg_last_init=dg_last_init,
                cu_seqlens=cu_seqlens, T=T, B=B, NH=N * H, H=H, NK=NK_dq, NV=NV_dq, BT=BT,
                S=S_dq, CHUNKS_PER_SEG=cps_dq,
            )
        dg = _reduce_split_sum(dg, g.dtype) if NK_dq * NV_dq > 1 else dg[0].to(g)

    # 3. bwd_dv (also stores dh0 when S_dv == 1)
    fused_chunk_bwd_dv_kernel[(NV_dv * NK_dv * S_dv * N * H,)](
        q=q, k=k, v=v, g=g, g_gamma=g_gamma, do=do,
        dv=dv, dht=dht if S_dv == 1 else None, dh_init=dh_init_dv,
        dh0=dh0 if S_dv == 1 else None,
        cu_seqlens=cu_seqlens, scale=scale, B=B, NH=N * H, T=T, H=H, K=K, V=V, BT=BT, BK=BK_dv, BV=BV_dv,
        S=S_dv, CHUNKS_PER_SEG=cps_dv, IS_SPLIT=S_dv > 1,
    )
    if NK_dv > 1:
        dv = _reduce_split_sum(dv, v.dtype)

    return dq, dk, dv, dg, dh0


class FusedChunkFunction(torch.autograd.Function):

    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(
        ctx,
        q,
        k,
        v,
        g,
        g_gamma,
        scale,
        initial_state,
        output_final_state,
        cu_seqlens,
    ):
        chunk_size = min(64, max(16, triton.next_power_of_2(q.shape[1])))
        # Pre-scale by RCP_LN2 so downstream kernels can use exp2 directly.
        if g is not None:
            g = chunk_local_cumsum(
                g,
                chunk_size=chunk_size,
                scale=RCP_LN2,
                cu_seqlens=cu_seqlens,
            )
        if g_gamma is not None:
            g_gamma = g_gamma * RCP_LN2
        o, ht = fused_chunk_fwd(
            q=q,
            k=k,
            v=v,
            g=g,
            g_gamma=g_gamma,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
        )

        ctx.save_for_backward(q, k, v, g, g_gamma, initial_state)
        ctx.chunk_size = chunk_size
        ctx.scale = scale
        ctx.cu_seqlens = cu_seqlens
        return o.to(q.dtype), ht

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx, do, dht=None):
        q, k, v, g, g_gamma, initial_state = ctx.saved_tensors

        dq, dk, dv, dg, dh0 = fused_chunk_bwd(
            q=q,
            k=k,
            v=v,
            g=g,
            g_gamma=g_gamma,
            do=do,
            scale=ctx.scale,
            initial_state=initial_state,
            dht=dht,
            cu_seqlens=ctx.cu_seqlens,
            chunk_size=ctx.chunk_size,
        )
        if g is not None:
            dg = dg.to(g)
        return dq.to(q), dk.to(k), dv.to(v), dg, None, None, dh0, None, None


def fused_chunk(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None = None,
    g_gamma: torch.Tensor | None = None,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""
    Args:
        q (torch.Tensor):
            queries of shape `[B, T, H, K]`.
        k (torch.Tensor):
            keys of shape `[B, T, H, K]`.
        v (torch.Tensor):
            values of shape `[B, T, H, V]`.
        g (torch.Tensor):
            Forget gates of shape `[B, T, H]`.
            Compared to GLA, the gating is head-wise instead of elementwise.
        g_gamma (torch.Tensor):
            Log decay of shape `[H]`.
            Head-wise data-independent decay is used if `g_gamma` is provided.
            Only one of `g` or `g_gamma` should be provided.
        scale (Optional[int]):
            Scale factor for the attention scores.
            If not provided, it will default to `1 / sqrt(K)`. Default: `None`.
        initial_state (Optional[torch.Tensor]):
            Initial state of shape `[N, H, K, V]` for `N` input sequences.
            For equal-length input sequences, `N` equals the batch size `B`.
            Default: `None`.
        output_final_state (Optional[bool]):
            Whether to output the final state of shape `[N, H, K, V]`. Default: `False`.
        cu_seqlens (torch.LongTensor):
            Cumulative sequence lengths of shape `[N+1]` used for variable-length training,
            consistent with the FlashAttention API.

    Returns:
        o (torch.Tensor):
            Outputs of shape `[B, T, H, V]`.
        final_state (torch.Tensor):
            Final state of shape `[N, H, K, V]` if `output_final_state=True` else `None`.
    """
    if g is not None and g_gamma is not None:
        raise ValueError("Only one of `g` or `g_gamma` should be provided.")
    if scale is None:
        scale = k.shape[-1] ** -0.5
    o, final_state = FusedChunkFunction.apply(
        q,
        k,
        v,
        g,
        g_gamma,
        scale,
        initial_state,
        output_final_state,
        cu_seqlens,
    )
    return o, final_state

