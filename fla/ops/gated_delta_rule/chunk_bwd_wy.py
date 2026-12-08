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
from fla.ops.utils.op import exp, exp2
from fla.ops.utils.softplus import softplus
from fla.utils import (
    IS_NVIDIA_BLACKWELL,
    IS_NVIDIA_HOPPER,
    IS_NVIDIA_SM100,
    IS_TF32_SUPPORTED,
    autotune_cache_kwargs,
    check_shared_mem,
)

DOT_PRECISION = tl.constexpr('tf32x3' if IS_TF32_SUPPORTED else 'ieee')

BK_LIST = [32, 64, 128] if check_shared_mem('ampere') else ([32, 64] if check_shared_mem() else [16, 32])
BV_LIST = [64, 128] if check_shared_mem('ampere') else [16, 32]
NUM_WARPS = [2, 4] if IS_NVIDIA_HOPPER else [2, 4, 8]


def prune_wy_bwd_configs(configs, nargs, **kwargs):
    args = {**(nargs or {}), **kwargs}
    min_bk = max(min(BK_LIST), triton.next_power_of_2(args['K'])) if args.get('USE_QK_L2NORM') else min(BK_LIST)
    max_bk = max(min(BK_LIST), triton.next_power_of_2(args['K']))
    max_bv = max(min(BV_LIST), triton.next_power_of_2(args['V']))
    return [
        c for c in configs
        if min_bk <= c.kwargs['BK'] <= max_bk and c.kwargs['BV'] <= max_bv
        if not (
            IS_NVIDIA_HOPPER
            and args['V'] > c.kwargs['BV']
            and c.kwargs['BK'] == 64
            and c.kwargs['BV'] == 64
            and c.num_warps == 4
            and c.num_stages > 1
        )
    ]


@triton.heuristics({
    'USE_G': lambda args: args['g'] is not None,
    'USE_A': lambda args: args['A_log'] is not None,
    'USE_BIAS': lambda args: args['dt_bias'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({'BK': BK, 'BV': BV}, num_warps=num_warps, num_stages=num_stages)
        for BK in BK_LIST
        for BV in BV_LIST
        for num_warps in NUM_WARPS
        for num_stages in [1, 2, 3, 4]
        if not (num_stages == 1 and not (BK == 64 and num_warps == 4 and (BV == 128 or (IS_NVIDIA_HOPPER and BV == 64))))
        if not (IS_NVIDIA_HOPPER and BK == 32 and num_warps == 4)
        if not (IS_NVIDIA_SM100 and BK == 32 and num_warps != 2)
        if not (BK == 128 and (num_warps < 4 or num_stages > 3 or (BV == 128 and num_stages > 2)))
    ],
    key=['BT', 'HV', 'STATE_V_FIRST', 'K', 'V', 'USE_G', 'USE_QK_L2NORM'],
    prune_configs_by={'early_config_prune': prune_wy_bwd_configs},
    restore_value=['dv'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_gated_delta_rule_bwd_kernel_wy_dqkg(
    q,
    k,
    v,
    v_new,
    g,
    beta,
    A,
    h,
    do,
    dh,
    dv,
    dq,
    dk,
    dv2,
    db,
    dg,
    g_input,
    A_log,
    dt_bias,
    dA_partial,
    dbias_partial,
    beta_raw,
    q_rstd,
    k_rstd,
    cu_seqlens,
    chunk_indices,
    scale,
    beta_scale,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    FUSE_GATE_BWD: tl.constexpr,
    USE_GATE_IN_KERNEL: tl.constexpr,
    USE_A: tl.constexpr,
    USE_BIAS: tl.constexpr,
    USE_BETA_SIGMOID: tl.constexpr,
    USE_QK_L2NORM: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_hv = i_bh // HV, i_bh % HV
    i_h = i_hv // (HV // H)

    if IS_VARLEN:
        i_tg = i_t
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos, eos = i_b * T, i_b * T + T

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    m_last = (o_t == min(T, i_t * BT + BT) - 1)

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    v += (bos * HV + i_hv) * V
    v_new += (bos * HV + i_hv) * V
    beta += bos * HV + i_hv
    A += (bos * HV + i_hv) * BT
    h += (i_tg * HV + i_hv) * K * V
    do += (bos * HV + i_hv) * V
    dh += (i_tg * HV + i_hv) * K * V
    dv += (bos * HV + i_hv) * V
    dq += (bos * HV + i_hv) * K
    dk += (bos * HV + i_hv) * K
    dv2 += (bos * HV + i_hv) * V
    db += bos * HV + i_hv
    if USE_G:
        g += bos * HV + i_hv
        dg += bos * HV + i_hv
        if USE_GATE_IN_KERNEL:
            g_input += bos * HV + i_hv
    if USE_BETA_SIGMOID:
        beta_raw += bos * HV + i_hv
    if USE_QK_L2NORM:
        q_rstd += bos * H + i_h
        k_rstd += bos * H + i_h

    p_beta = beta + o_t * HV
    b_beta = tl.load(p_beta, mask=m_t, other=0.0).to(tl.float32)

    o_A = tl.arange(0, BT)
    m_A = m_t[:, None] & (o_A[None, :] < BT)
    m_s = (o_t[:, None] >= o_t[None, :]) & (m_t[:, None] & m_t)
    m_dA = (o_t[:, None] > o_t[None, :]) & (m_t[:, None] & m_t)
    p_A = A + o_t[:, None] * (HV * BT) + o_A[None, :]
    b_A = tl.load(p_A, mask=m_A, other=0.0)
    b_A = tl.where(m_s, b_A, 0.0)
    b_A = tl.trans(b_A).to(dv.dtype.element_ty)

    if V <= BV:
        o_v = tl.arange(0, BV)
        m_v = o_v < V
        m_tv = m_t[:, None] & m_v[None, :]
        p_v = v + o_t[:, None] * (HV * V) + o_v[None, :]
        p_v_new = v_new + o_t[:, None] * (HV * V) + o_v[None, :]
        p_do = do + o_t[:, None] * (HV * V) + o_v[None, :]
        p_dv = dv + o_t[:, None] * (HV * V) + o_v[None, :]
        p_dv2 = dv2 + o_t[:, None] * (HV * V) + o_v[None, :]
        # [BT, BV]
        b_v = tl.load(p_v, mask=m_tv, other=0.0)
        b_dv = tl.load(p_dv, mask=m_tv, other=0.0)

        b_dvb = tl.dot(b_A, b_dv)
        b_dv2 = b_dvb * b_beta[:, None]
        tl.store(p_dv2, b_dv2.to(p_dv2.dtype.element_ty), mask=m_tv)
        b_db = tl.sum(b_dvb * b_v, axis=1)

        b_v_new = tl.load(p_v_new, mask=m_tv, other=0.0)
        b_dvb = b_dvb.to(b_v_new.dtype)
        # [BT, BT]
        b_dA = tl.dot(b_dvb, tl.trans(b_v_new))
        b_do = tl.load(p_do, mask=m_tv, other=0.0)
        b_ds = tl.dot(b_do, tl.trans(b_v_new))
    else:
        b_dA = tl.zeros([BT, BT], dtype=tl.float32)
        b_ds = tl.zeros([BT, BT], dtype=tl.float32)
        b_db = tl.zeros([BT], dtype=tl.float32)
        for i_v in range(tl.cdiv(V, BV)):
            o_v = i_v * BV + tl.arange(0, BV)
            m_v = o_v < V
            m_tv = m_t[:, None] & m_v[None, :]
            p_v = v + o_t[:, None] * (HV * V) + o_v[None, :]
            p_v_new = v_new + o_t[:, None] * (HV * V) + o_v[None, :]
            p_do = do + o_t[:, None] * (HV * V) + o_v[None, :]
            p_dv = dv + o_t[:, None] * (HV * V) + o_v[None, :]
            p_dv2 = dv2 + o_t[:, None] * (HV * V) + o_v[None, :]
            # [BT, BV]
            b_v = tl.load(p_v, mask=m_tv, other=0.0)
            b_dv = tl.load(p_dv, mask=m_tv, other=0.0)
            b_dvb = tl.dot(b_A, b_dv)
            b_dv2 = b_dvb * b_beta[:, None]
            tl.store(p_dv2, b_dv2.to(p_dv2.dtype.element_ty), mask=m_tv)
            b_db += tl.sum(b_dvb * b_v, axis=1)

            b_v_new = tl.load(p_v_new, mask=m_tv, other=0.0)
            b_do = tl.load(p_do, mask=m_tv, other=0.0)
            b_dvb = b_dvb.to(b_v_new.dtype)
            b_dA = tl.dot(b_dvb, tl.trans(b_v_new), b_dA)
            b_ds = tl.dot(b_do, tl.trans(b_v_new), b_ds)

            # reuse the dead dv buffer to pass dvb = A^T @ dv to the K-loop
            tl.store(p_dv, b_dvb.to(p_dv.dtype.element_ty), mask=m_tv)
        tl.debug_barrier()

    if USE_G:
        p_g = g + o_t * HV
        p_gn = g + (min(T, i_t * BT + BT) - 1).to(tl.int64) * HV
        b_g = tl.load(p_g, mask=m_t, other=0.0).to(tl.float32)
        b_gn = tl.load(p_gn).to(tl.float32)
        b_g_exp = tl.where(m_t, exp2(b_g), 0.0)
        b_gn_exp = exp2(b_gn)
        b_g_diff = exp2(tl.where(m_s, b_g[:, None] - b_g[None, :], 0.0))
        b_ds = tl.where(m_s, b_ds * b_g_diff * scale, 0.0).to(k.dtype.element_ty)
        b_dA = tl.where(m_dA, -b_dA * b_g_diff, 0.0).to(k.dtype.element_ty)
        b_dg = tl.zeros([BT], dtype=tl.float32)
        b_dg_last = tl.zeros([1], dtype=tl.float32)
    else:
        b_ds = tl.where(m_s, b_ds * scale, 0.0).to(k.dtype.element_ty)
        b_dA = tl.where(m_dA, -b_dA, 0.0).to(k.dtype.element_ty)

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        m_tk = m_t[:, None] & m_k[None, :]

        if V <= BV:
            if STATE_V_FIRST:
                m_h = m_v[:, None] & m_k[None, :]
                p_h = h + o_v[:, None] * K + o_k[None, :]
                p_dh = dh + o_v[:, None] * K + o_k[None, :]
                # [BV, BK]
                b_h = tl.load(p_h, mask=m_h, other=0.0)
                b_dh = tl.load(p_dh, mask=m_h, other=0.0)
                b_dq = tl.dot(b_do, b_h.to(b_do.dtype))
                b_dkgb = tl.dot(b_dvb, b_h.to(b_v_new.dtype))
                b_dk = tl.dot(b_v_new, b_dh.to(b_v_new.dtype))
                if USE_G:
                    b_dg_last += tl.sum(b_h.to(tl.float32) * b_dh.to(tl.float32)) * b_gn_exp
            else:
                m_h = m_k[:, None] & m_v[None, :]
                p_h = h + o_k[:, None] * V + o_v[None, :]
                p_dh = dh + o_k[:, None] * V + o_v[None, :]
                # [BK, BV] -> [BV, BK]
                b_h = tl.load(p_h, mask=m_h, other=0.0)
                b_dh = tl.load(p_dh, mask=m_h, other=0.0)
                b_ht = tl.trans(b_h)
                b_dht = tl.trans(b_dh)
                b_dq = tl.dot(b_do, b_ht.to(b_do.dtype))
                b_dkgb = tl.dot(b_dvb, b_ht.to(b_v_new.dtype))
                b_dk = tl.dot(b_v_new, b_dht.to(b_v_new.dtype))
                if USE_G:
                    b_dg_last += tl.sum(b_h.to(tl.float32) * b_dh.to(tl.float32)) * b_gn_exp
        else:
            b_dq = tl.zeros([BT, BK], dtype=tl.float32)
            b_dk = tl.zeros([BT, BK], dtype=tl.float32)
            b_dkgb = tl.zeros([BT, BK], dtype=tl.float32)
            for i_v in range(tl.cdiv(V, BV)):
                o_v = i_v * BV + tl.arange(0, BV)
                m_v = o_v < V
                m_tv = m_t[:, None] & m_v[None, :]
                p_v_new = v_new + o_t[:, None] * (HV * V) + o_v[None, :]
                p_do = do + o_t[:, None] * (HV * V) + o_v[None, :]
                p_dv = dv + o_t[:, None] * (HV * V) + o_v[None, :]
                # [BT, BV]
                b_v_new = tl.load(p_v_new, mask=m_tv, other=0.0)
                b_do = tl.load(p_do, mask=m_tv, other=0.0)
                b_dvb = tl.load(p_dv, mask=m_tv, other=0.0)
                if STATE_V_FIRST:
                    m_h = m_v[:, None] & m_k[None, :]
                    p_h = h + o_v[:, None] * K + o_k[None, :]
                    p_dh = dh + o_v[:, None] * K + o_k[None, :]
                    # [BV, BK]
                    b_h = tl.load(p_h, mask=m_h, other=0.0)
                    b_dh = tl.load(p_dh, mask=m_h, other=0.0)
                    b_dq = tl.dot(b_do, b_h.to(b_do.dtype), b_dq)
                    b_dkgb = tl.dot(b_dvb.to(b_v_new.dtype), b_h.to(b_v_new.dtype), b_dkgb)
                    b_dk = tl.dot(b_v_new, b_dh.to(b_v_new.dtype), b_dk)
                    if USE_G:
                        b_dg_last += tl.sum(b_h.to(tl.float32) * b_dh.to(tl.float32)) * b_gn_exp
                else:
                    m_h = m_k[:, None] & m_v[None, :]
                    p_h = h + o_k[:, None] * V + o_v[None, :]
                    p_dh = dh + o_k[:, None] * V + o_v[None, :]
                    # [BK, BV] -> [BV, BK]
                    b_h = tl.load(p_h, mask=m_h, other=0.0)
                    b_dh = tl.load(p_dh, mask=m_h, other=0.0)
                    b_ht = tl.trans(b_h)
                    b_dht = tl.trans(b_dh)
                    b_dq = tl.dot(b_do, b_ht.to(b_do.dtype), b_dq)
                    b_dkgb = tl.dot(b_dvb.to(b_v_new.dtype), b_ht.to(b_v_new.dtype), b_dkgb)
                    b_dk = tl.dot(b_v_new, b_dht.to(b_v_new.dtype), b_dk)
                    if USE_G:
                        b_dg_last += tl.sum(b_h.to(tl.float32) * b_dh.to(tl.float32)) * b_gn_exp

        p_q = q + o_t[:, None] * (H * K) + o_k[None, :]
        p_k = k + o_t[:, None] * (H * K) + o_k[None, :]
        b_q = tl.load(p_q, mask=m_tk, other=0.0)
        b_k = tl.load(p_k, mask=m_tk, other=0.0)

        if USE_G:
            b_dq = b_dq * b_g_exp[:, None] * scale
            b_dk = b_dk * tl.where(m_t, exp2(b_gn - b_g), 0.0)[:, None]
            b_dg_last += tl.sum(b_dk * b_k)
        else:
            b_dq = b_dq * scale

        # tf32 rounding breaks QK/KK cancellation in dg under strong fp32 decay
        b_dq = tl.dot(b_ds, b_k, b_dq, input_precision=DOT_PRECISION)
        if USE_G or USE_QK_L2NORM:
            b_dq_q = tl.sum(b_dq * b_q.to(tl.float32), axis=1)
        if USE_G:
            b_dg += b_dq_q
        if USE_QK_L2NORM:
            b_q_rstd = tl.load(q_rstd + o_t * H, mask=m_t, other=0.0).to(tl.float32)
            b_dq_out = (b_dq - b_dq_q[:, None] * b_q.to(tl.float32)) * b_q_rstd[:, None]
        else:
            b_dq_out = b_dq
        p_dq = dq + o_t[:, None] * (HV * K) + o_k[None, :]
        tl.store(p_dq, b_dq_out.to(p_dq.dtype.element_ty), mask=m_tk)

        b_dk = tl.dot(tl.trans(b_ds), b_q.to(b_k.dtype), b_dk, input_precision=DOT_PRECISION)
        b_dkb = tl.dot(b_dA, b_k, input_precision=DOT_PRECISION)
        b_kb = (b_k * b_beta[:, None]).to(b_dA.dtype)
        b_dk = tl.dot(tl.trans(b_dA), b_kb, b_dk, input_precision=DOT_PRECISION)

        if USE_G:
            b_dkb -= b_dkgb * b_g_exp[:, None]
        else:
            b_dkb -= b_dkgb
        b_dbk = tl.sum(b_dkb * b_k, axis=1)
        b_db += b_dbk
        if USE_G or USE_QK_L2NORM:
            b_dk_k = tl.sum(b_dk * b_k.to(tl.float32), axis=1)
        if USE_G:
            b_dg += b_dbk * b_beta - b_dk_k
        b_dk += b_dkb * b_beta[:, None]
        if USE_QK_L2NORM:
            b_k_rstd = tl.load(k_rstd + o_t * H, mask=m_t, other=0.0).to(tl.float32)
            b_dk_out = (b_dk - (b_dk_k + b_dbk * b_beta)[:, None] * b_k.to(tl.float32)) * b_k_rstd[:, None]
        else:
            b_dk_out = b_dk
        p_dk = dk + o_t[:, None] * (HV * K) + o_k[None, :]
        tl.store(p_dk, b_dk_out.to(p_dk.dtype.element_ty), mask=m_tk)

    if USE_BETA_SIGMOID:
        b_beta_raw = tl.load(beta_raw + o_t * HV, mask=m_t, other=0.0).to(tl.float32)
        b_sig = tl.sigmoid(b_beta_raw)
        b_db = b_db * beta_scale * b_sig * (1.0 - b_sig)
    p_db = db + o_t * HV
    tl.store(p_db, b_db.to(p_db.dtype.element_ty), mask=m_t)
    if USE_G:
        b_dg = tl.where(m_last, b_dg + b_dg_last, b_dg)
        if FUSE_GATE_BWD:
            b_dyg = tl.where(m_t, tl.cumsum(tl.where(m_t, b_dg, 0.0), axis=0, reverse=True), 0.0)
            if USE_GATE_IN_KERNEL:
                b_g_in = tl.load(g_input + o_t * HV, mask=m_t, other=0.0).to(tl.float32)
                if USE_BIAS:
                    b_g_in = b_g_in + tl.load(dt_bias + i_hv).to(tl.float32)
                b_A_gate = exp(tl.load(A_log + i_hv).to(tl.float32)) if USE_A else 1.0
                b_dg = -b_A_gate * (b_dyg * tl.sigmoid(b_g_in))
                if USE_A:
                    tl.store(
                        dA_partial + i_tg * HV + i_hv,
                        tl.sum(tl.where(m_t, b_dyg * (-b_A_gate * softplus(b_g_in)), 0.0), 0),
                    )
                if USE_BIAS:
                    tl.store(dbias_partial + i_tg * HV + i_hv, tl.sum(tl.where(m_t, b_dg, 0.0), 0))
            else:
                b_dg = b_dyg
        p_dg = dg + o_t * HV
        tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), mask=m_t)


@dispatch
def chunk_gated_delta_rule_bwd_wy_dqkg(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    v_new: torch.Tensor,
    g: torch.Tensor | None,
    beta: torch.Tensor,
    A: torch.Tensor,
    h: torch.Tensor,
    do: torch.Tensor,
    dh: torch.Tensor,
    dv: torch.Tensor,
    scale: float,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    B, T, H, K, HV, V = *k.shape, v.shape[2], v.shape[-1]
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    dq = q.new_empty(B, T, HV, K)
    dk = k.new_empty(B, T, HV, K)
    dv2 = torch.empty_like(v)
    db = torch.empty_like(beta)
    dg = torch.empty_like(g, dtype=torch.float32) if g is not None else None

    chunk_gated_delta_rule_bwd_kernel_wy_dqkg[(NT, B * HV)](
        q=q,
        k=k,
        v=v,
        v_new=v_new,
        g=g,
        beta=beta,
        A=A,
        h=h,
        do=do,
        dh=dh,
        dv=dv,
        dq=dq,
        dk=dk,
        dv2=dv2,
        db=db,
        dg=dg,
        g_input=None,
        A_log=None,
        dt_bias=None,
        dA_partial=None,
        dbias_partial=None,
        beta_raw=None,
        q_rstd=None,
        k_rstd=None,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        beta_scale=1.0,
        T=T,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BT=BT,
        STATE_V_FIRST=state_v_first,
        FUSE_GATE_BWD=False,
        USE_GATE_IN_KERNEL=False,
        USE_BETA_SIGMOID=False,
        USE_QK_L2NORM=False,
    )
    if H != HV:
        dq = dq.view(B, T, H, HV // H, K).sum(3)
        dk = dk.view(B, T, H, HV // H, K).sum(3)
    return dq, dk, dv2, db, dg


def chunk_gated_delta_rule_bwd_wy_dqkg_fused(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    v_new: torch.Tensor,
    g: torch.Tensor | None,
    beta: torch.Tensor,
    A: torch.Tensor,
    h: torch.Tensor,
    do: torch.Tensor,
    dh: torch.Tensor,
    dv: torch.Tensor,
    scale: float,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    use_gate_in_kernel: bool = False,
    g_input: torch.Tensor | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    beta_raw: torch.Tensor | None = None,
    beta_scale: float = 1.0,
    q_rstd: torch.Tensor | None = None,
    k_rstd: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    B, T, H, K, HV, V = *k.shape, v.shape[2], v.shape[-1]
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    use_beta_sigmoid = beta_raw is not None
    use_qk_l2norm = q_rstd is not None and k_rstd is not None
    if use_qk_l2norm:
        assert H == HV, f"Fused QK L2-norm backward requires H == HV, got H={H}, HV={HV}"

    dq = q.new_empty(B, T, HV, K)
    dk = k.new_empty(B, T, HV, K)
    dv2 = torch.empty_like(v)
    db = torch.empty_like(beta_raw) if use_beta_sigmoid else torch.empty_like(beta)
    if g is None:
        dg = None
    elif use_gate_in_kernel:
        dg = torch.empty_like(g_input)
    else:
        dg = torch.empty_like(g, dtype=torch.float32)

    if NT == 0:
        dA = torch.zeros_like(A_log) if (use_gate_in_kernel and A_log is not None) else None
        dbias = torch.zeros_like(dt_bias) if (use_gate_in_kernel and dt_bias is not None) else None
        if H != HV:
            dq = dq.view(B, T, H, HV // H, K).sum(3)
            dk = dk.view(B, T, H, HV // H, K).sum(3)
        return dq, dk, dv2, db, dg, dA, dbias

    has_A = g is not None and use_gate_in_kernel and A_log is not None
    has_bias = g is not None and use_gate_in_kernel and dt_bias is not None
    if has_A and has_bias:
        dA_dbias_partial = dg.new_empty(2, B * NT, HV, dtype=torch.float32)
        dA_partial, dbias_partial = dA_dbias_partial[0], dA_dbias_partial[1]
    else:
        dA_dbias_partial = None
        dA_partial = dg.new_empty(B * NT, HV, dtype=torch.float32) if has_A else None
        dbias_partial = dg.new_empty(B * NT, HV, dtype=torch.float32) if has_bias else None

    chunk_gated_delta_rule_bwd_kernel_wy_dqkg[(NT, B * HV)](
        q=q,
        k=k,
        v=v,
        v_new=v_new,
        g=g,
        beta=beta,
        A=A,
        h=h,
        do=do,
        dh=dh,
        dv=dv,
        dq=dq,
        dk=dk,
        dv2=dv2,
        db=db,
        dg=dg,
        g_input=g_input if use_gate_in_kernel else None,
        A_log=A_log if has_A else None,
        dt_bias=dt_bias if has_bias else None,
        dA_partial=dA_partial,
        dbias_partial=dbias_partial,
        beta_raw=beta_raw,
        q_rstd=q_rstd if use_qk_l2norm else None,
        k_rstd=k_rstd if use_qk_l2norm else None,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        beta_scale=beta_scale,
        T=T,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BT=BT,
        STATE_V_FIRST=state_v_first,
        FUSE_GATE_BWD=g is not None,
        USE_GATE_IN_KERNEL=g is not None and use_gate_in_kernel,
        USE_BETA_SIGMOID=use_beta_sigmoid,
        USE_QK_L2NORM=use_qk_l2norm,
    )
    if H != HV:
        dq = dq.view(B, T, H, HV // H, K).sum(3)
        dk = dk.view(B, T, H, HV // H, K).sum(3)
    if dA_dbias_partial is not None:
        reduced = dA_dbias_partial.sum(1)
        dA = reduced[0].view_as(A_log).type_as(A_log)
        dbias = reduced[1].view_as(dt_bias).to(dt_bias)
    else:
        dA = dA_partial.sum(0).view_as(A_log).type_as(A_log) if has_A else None
        dbias = dbias_partial.sum(0).view_as(dt_bias).to(dt_bias) if has_bias else None
    return dq, dk, dv2, db, dg, dA, dbias


# Blackwell can select unstable Triton configs during autotuning (see #913);
# restrict to the config validated on B200 until the wider config space is re-validated.
BWD_WY_NUM_WARPS = [2] if IS_NVIDIA_BLACKWELL else [2, 4]
BWD_WY_NUM_STAGES = [4] if IS_NVIDIA_BLACKWELL else [2, 3, 4]


@triton.heuristics({
    'USE_G': lambda args: args['g'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in BWD_WY_NUM_WARPS
        for num_stages in BWD_WY_NUM_STAGES
    ],
    key=['H', 'HV', 'K', 'V', 'BT', 'BK', 'BV', 'IS_VARLEN'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_gated_delta_rule_bwd_kernel_wy(
    k,
    v,
    beta,
    g,
    A,
    dw,
    du,
    dk,
    dv,
    db,
    dg,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // HV, i_bh % HV
    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    o_t = i_t * BT + tl.arange(0, BT)
    o_A = tl.arange(0, BT)
    m_t = o_t < T
    m_AT = (o_A[:, None] < BT) & m_t[None, :]
    p_b = beta + (bos * HV + i_h) + o_t * HV
    p_db = db + (bos * HV + i_h) + o_t * HV
    p_A = A + (bos * HV + i_h) * BT + o_A[:, None] + o_t[None, :] * (HV * BT)

    b_b = tl.load(p_b, mask=m_t, other=0.0)
    b_db = tl.zeros([BT], dtype=tl.float32)
    b_A = tl.load(p_A, mask=m_AT, other=0.0)
    b_dA = tl.zeros([BT, BT], dtype=tl.float32)

    if USE_G:
        p_g = g + (bos * HV + i_h) + o_t * HV
        b_g = tl.load(p_g, mask=m_t, other=0.0)
        b_g_exp = exp2(b_g)
        b_dg = tl.zeros([BT], dtype=tl.float32)

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = m_t[:, None] & (o_k[None, :] < K)
        p_k = k + (bos * H + i_h // (HV // H)) * K + o_t[:, None] * (H * K) + o_k[None, :]
        p_dk = dk + (bos * HV + i_h) * K + o_t[:, None] * (HV * K) + o_k[None, :]
        p_dw = dw + (bos * HV + i_h) * K + o_t[:, None] * (HV * K) + o_k[None, :]
        # [BT, BK]
        b_k = tl.load(p_k, mask=m_k, other=0.0)
        if USE_G:
            b_kbg = b_k * (b_b * b_g_exp)[:, None]
        else:
            b_kbg = b_k * b_b[:, None]
        b_dw = tl.load(p_dw, mask=m_k, other=0.0)

        b_dA = tl.dot(b_dw, tl.trans(b_kbg).to(b_dw.dtype), b_dA)
        b_dkbg = tl.dot(b_A, b_dw)
        if USE_G:
            b_dk = b_dkbg * (b_g_exp * b_b)[:, None]
            b_db += tl.sum(b_dkbg * b_k * b_g_exp[:, None], 1)
            b_dg += tl.sum(b_dkbg * b_kbg, 1)
        else:
            b_dk = b_dkbg * b_b[:, None]
            b_db += tl.sum(b_dkbg * b_k, 1)
        tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), mask=m_k)

    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = m_t[:, None] & (o_v[None, :] < V)
        p_v = v + (bos * HV + i_h) * V + o_t[:, None] * (HV * V) + o_v[None, :]
        p_dv = dv + (bos * HV + i_h) * V + o_t[:, None] * (HV * V) + o_v[None, :]
        p_du = du + (bos * HV + i_h) * V + o_t[:, None] * (HV * V) + o_v[None, :]
        b_v = tl.load(p_v, mask=m_v, other=0.0)
        b_vb = (b_v * b_b[:, None]).to(b_v.dtype)
        b_du = tl.load(p_du, mask=m_v, other=0.0)
        b_dA = tl.dot(b_du, tl.trans(b_vb), b_dA)
        b_dvb = tl.dot(b_A, b_du)
        b_dv = b_dvb * b_b[:, None]
        b_db += tl.sum(b_dvb * b_v, 1)
        tl.store(p_dv, b_dv.to(p_dv.dtype.element_ty), mask=m_v)

    m_A = (o_t[:, None] > o_t[None, :]) & (m_t[:, None] & m_t)
    b_dA = tl.where(m_A, b_dA, 0)
    b_dA = tl.dot(b_dA.to(b_A.dtype), b_A)
    b_dA = tl.dot(b_A, b_dA.to(b_A.dtype))

    if USE_G:
        b_dA *= exp2(b_g[:, None] - b_g[None, :])

    b_A = tl.zeros([BT, BT], dtype=tl.float32)
    b_dA = tl.where(m_A, -b_dA, 0).to(k.dtype.element_ty)

    tl.debug_barrier()
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = m_t[:, None] & (o_k[None, :] < K)
        p_k = k + (bos * H + i_h // (HV // H)) * K + o_t[:, None] * (H * K) + o_k[None, :]
        p_dk = dk + (bos * HV + i_h) * K + o_t[:, None] * (HV * K) + o_k[None, :]
        b_k = tl.load(p_k, mask=m_k, other=0.0)
        b_kt = tl.trans(b_k)
        b_kb = b_k * b_b[:, None]

        b_A = tl.dot(b_k, b_kt, b_A)
        b_dkb = tl.dot(b_dA, b_k)
        b_db += tl.sum(b_dkb * b_k, 1)
        b_dk = b_dkb * b_b[:, None] + tl.trans(tl.dot(tl.trans(b_kb).to(b_dA.dtype), b_dA))
        b_dk += tl.load(p_dk, mask=m_k, other=0.0)

        tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), mask=m_k)
    tl.store(p_db, b_db.to(p_db.dtype.element_ty), mask=m_t)

    b_A *= b_b[:, None]
    if USE_G:
        b_AdA = b_dA * b_A
        p_dg = dg + (bos * HV + i_h) + o_t * HV
        b_dg += tl.sum(b_AdA, axis=1) - tl.sum(b_AdA, axis=0)
        tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), mask=m_t)


@dispatch
def chunk_gated_delta_rule_bwd_wy(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    dw: torch.Tensor,
    du: torch.Tensor,
    g: torch.Tensor | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    B, T, H, K, V, HV = *k.shape, v.shape[-1], v.shape[2]
    BT = A.shape[-1]
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    CONST_TILING = 64 if check_shared_mem() else 32
    BK = min(max(triton.next_power_of_2(K), 16), CONST_TILING)
    BV = min(max(triton.next_power_of_2(V), 16), CONST_TILING)

    dk = k.new_empty(B, T, HV, K)
    dv = torch.empty_like(v)
    dg = torch.empty_like(g) if g is not None else None
    db = torch.empty_like(beta)
    chunk_gated_delta_rule_bwd_kernel_wy[(NT, B * HV)](
        k=k,
        v=v,
        beta=beta,
        g=g,
        A=A,
        dw=dw,
        du=du,
        dk=dk,
        dv=dv,
        db=db,
        dg=dg,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BT=BT,
        BK=BK,
        BV=BV,
    )
    if H != HV:
        dk = dk.view(B, T, H, HV // H, K).sum(3)
    return dk, dv, db, dg
