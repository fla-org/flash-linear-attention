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
from fla.ops.utils.op import exp, exp2
from fla.ops.utils.softplus import softplus
from fla.utils import (
    IS_BF16X3_SUPPORTED,
    IS_NVIDIA_BLACKWELL,
    IS_NVIDIA_HOPPER,
    IS_NVIDIA_SM100,
    autotune_cache_kwargs,
    check_shared_mem,
    maxnreg_kwargs,
)

BK_LIST = [32, 64, 128] if check_shared_mem('ampere') else ([32, 64] if check_shared_mem() else [16, 32])
BV_LIST = [64, 128] if check_shared_mem('ampere') else [16, 32]
NUM_WARPS = [2, 4] if IS_NVIDIA_HOPPER else [2, 4, 8]
BWD_SAFE_NUM_WARPS = [4, 2] if IS_NVIDIA_BLACKWELL else [4]
SAFE_GATE_DOT_PRECISION = tl.constexpr('bf16x3' if IS_BF16X3_SUPPORTED else 'ieee')


def _prune_wy_bwd_configs(configs, nargs, **kwargs):
    args = {**(nargs or {}), **kwargs}
    max_bk = max(min(BK_LIST), triton.next_power_of_2(args['K']))
    max_bv = max(min(BV_LIST), triton.next_power_of_2(args['V']))
    return [
        c for c in configs
        if c.kwargs['BK'] <= max_bk and c.kwargs['BV'] <= max_bv
    ]


@triton.heuristics({
    'USE_DAQK': lambda args: args['dAqk'] is not None,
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
    key=['BT', 'HV', 'STATE_V_FIRST', 'K', 'V', 'USE_DAQK'],
    prune_configs_by={'early_config_prune': _prune_wy_bwd_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_kda_bwd_kernel_wy_dqkg(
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
    dq,
    dk,
    dv,
    dv2,
    dg,
    db,
    dA,
    dAqk,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_DAQK: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_hv = i_bh // HV, i_bh % HV
    i_h = i_hv // (HV // H)

    if IS_VARLEN:
        i_tg = i_t.to(tl.int64)
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        if USE_GRAPH and i_n < 0:
            return
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = (eos - bos).to(tl.int32)
        NT = tl.cdiv(T, BT)
    else:
        NT = tl.cdiv(T, BT)
        i_tg = (i_b * NT + i_t).to(tl.int64)
        bos, eos = (i_b * T).to(tl.int64), (i_b * T + T).to(tl.int64)

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    m_last = (o_t == min(T, i_t * BT + BT) - 1)

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    v += (bos * HV + i_hv) * V
    v_new += (bos * HV + i_hv) * V
    g += (bos * HV + i_hv) * K
    beta += bos * HV + i_hv
    A += (bos * HV + i_hv) * BT
    h += (i_tg * HV + i_hv) * K * V
    do += (bos * HV + i_hv) * V
    dh += (i_tg * HV + i_hv) * K * V
    dq += (bos * HV + i_hv) * K
    dk += (bos * HV + i_hv) * K
    dv += (bos * HV + i_hv) * V
    dv2 += (bos * HV + i_hv) * V
    dg += (bos * HV + i_hv) * K
    db += bos * HV + i_hv
    dA += (bos * HV + i_hv) * BT
    if USE_DAQK:
        dAqk += (bos * HV + i_hv) * BT

    p_beta = beta + o_t * HV
    b_beta = tl.load(p_beta, mask=m_t, other=0.0)

    o_A = tl.arange(0, BT)
    m_A = m_t[:, None] & (o_A[None, :] < BT)
    p_A = A + o_t[:, None] * (HV * BT) + o_A[None, :]
    b_A = tl.load(p_A, mask=m_A, other=0.0)
    b_A = tl.where(o_t[:, None] >= o_t[None, :], b_A, 0.0)
    b_A = tl.trans(b_A).to(dv.dtype.element_ty)

    if V <= BV:
        o_v = tl.arange(0, BV)
        m_v = o_v < V
        m_tv = m_t[:, None] & m_v[None, :]
        p_v = v + o_t[:, None] * (HV * V) + o_v[None, :]
        p_v_new = v_new + o_t[:, None] * (HV * V) + o_v[None, :]
        p_dv = dv + o_t[:, None] * (HV * V) + o_v[None, :]
        p_dv2 = dv2 + o_t[:, None] * (HV * V) + o_v[None, :]
        # [BT, BV]
        b_v = tl.load(p_v, mask=m_tv, other=0.0)
        b_v_new = tl.load(p_v_new, mask=m_tv, other=0.0)
        b_dv = tl.load(p_dv, mask=m_tv, other=0.0)

        b_dvb = tl.dot(b_A, b_dv)
        b_dv2 = b_dvb * b_beta[:, None]
        tl.store(p_dv2, b_dv2.to(p_dv2.dtype.element_ty), mask=m_tv)
        b_db = tl.sum(b_dvb * b_v, 1)
        b_dvb = b_dvb.to(b_v_new.dtype)
        b_dA = tl.dot(b_dvb, tl.trans(b_v_new))
    else:
        b_dA = tl.zeros([BT, BT], dtype=tl.float32)
        if USE_DAQK:
            b_dAqk = tl.zeros([BT, BT], dtype=tl.float32)
        b_db = tl.zeros([BT], dtype=tl.float32)

        for i_v in range(tl.cdiv(V, BV)):
            o_v = i_v * BV + tl.arange(0, BV)
            m_v = o_v < V
            m_tv = m_t[:, None] & m_v[None, :]
            p_v = v + o_t[:, None] * (HV * V) + o_v[None, :]
            p_v_new = v_new + o_t[:, None] * (HV * V) + o_v[None, :]
            p_dv = dv + o_t[:, None] * (HV * V) + o_v[None, :]
            p_dv2 = dv2 + o_t[:, None] * (HV * V) + o_v[None, :]
            # [BT, BV]
            b_v = tl.load(p_v, mask=m_tv, other=0.0)
            b_v_new = tl.load(p_v_new, mask=m_tv, other=0.0)
            b_dv = tl.load(p_dv, mask=m_tv, other=0.0)

            b_dvb = tl.dot(b_A, b_dv)
            b_dv2 = b_dvb * b_beta[:, None]
            tl.store(p_dv2, b_dv2.to(p_dv2.dtype.element_ty), mask=m_tv)
            b_db += tl.sum(b_dvb * b_v, 1)
            b_dvb = b_dvb.to(b_v_new.dtype)
            b_dA = tl.dot(b_dvb, tl.trans(b_v_new), b_dA)
            if USE_DAQK:
                p_do = do + o_t[:, None] * (HV * V) + o_v[None, :]
                b_do = tl.load(p_do, mask=m_tv, other=0.0)
                b_dAqk = tl.dot(b_do, tl.trans(b_v_new.to(b_do.dtype)), b_dAqk)

    b_dA = tl.where((o_t[:, None] > o_t[None, :]) & (m_t[:, None] & m_t), -b_dA, 0.0)
    p_dA = dA + o_t[:, None] * (HV * BT) + o_A[None, :]
    tl.store(p_dA, b_dA.to(p_dA.dtype.element_ty), mask=m_A)
    if V <= BV:
        p_do = do + o_t[:, None] * (HV * V) + o_v[None, :]
        b_do = tl.load(p_do, mask=m_tv, other=0.0)
        if USE_DAQK:
            b_dAqk = tl.dot(b_do, tl.trans(b_v_new.to(b_do.dtype)))
    if USE_DAQK:
        b_dAqk = tl.where((o_t[:, None] >= o_t[None, :]) & (m_t[:, None] & m_t), b_dAqk * scale, 0.0)
        p_dAqk = dAqk + o_t[:, None] * (HV * BT) + o_A[None, :]
        tl.store(p_dAqk, b_dAqk.to(p_dAqk.dtype.element_ty), mask=m_A)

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
                b_dgk = tl.sum(b_h.to(tl.float32) * b_dh.to(tl.float32), axis=0)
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
                b_dgk = tl.sum(b_h.to(tl.float32) * b_dh.to(tl.float32), axis=1)
        else:
            b_dq = tl.zeros([BT, BK], dtype=tl.float32)
            b_dk = tl.zeros([BT, BK], dtype=tl.float32)
            b_dw = tl.zeros([BT, BK], dtype=tl.float32)
            b_dgk = tl.zeros([BK], dtype=tl.float32)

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
                b_dv = tl.load(p_dv, mask=m_tv, other=0.0)
                if STATE_V_FIRST:
                    m_h = m_v[:, None] & m_k[None, :]
                    p_h = h + o_v[:, None] * K + o_k[None, :]
                    p_dh = dh + o_v[:, None] * K + o_k[None, :]
                    # [BV, BK]
                    b_h = tl.load(p_h, mask=m_h, other=0.0)
                    b_dh = tl.load(p_dh, mask=m_h, other=0.0)
                    b_dq = tl.dot(b_do, b_h.to(b_do.dtype), b_dq)
                    b_dw = tl.dot(b_dv.to(b_v_new.dtype), b_h.to(b_v_new.dtype), b_dw)
                    b_dk = tl.dot(b_v_new, b_dh.to(b_v_new.dtype), b_dk)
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
                    b_dw = tl.dot(b_dv.to(b_v_new.dtype), b_ht.to(b_v_new.dtype), b_dw)
                    b_dk = tl.dot(b_v_new, b_dht.to(b_v_new.dtype), b_dk)

            b_dkgb = tl.dot(b_A, b_dw.to(b_A.dtype))

            for i_v in range(tl.cdiv(V, BV)):
                o_v = i_v * BV + tl.arange(0, BV)
                m_v = o_v < V
                if STATE_V_FIRST:
                    m_h = m_v[:, None] & m_k[None, :]
                    p_h = h + o_v[:, None] * K + o_k[None, :]
                    p_dh = dh + o_v[:, None] * K + o_k[None, :]
                    b_h = tl.load(p_h, mask=m_h, other=0.0)
                    b_dh = tl.load(p_dh, mask=m_h, other=0.0)
                    b_dgk += tl.sum(b_h.to(tl.float32) * b_dh.to(tl.float32), axis=0)
                else:
                    m_h = m_k[:, None] & m_v[None, :]
                    p_h = h + o_k[:, None] * V + o_v[None, :]
                    p_dh = dh + o_k[:, None] * V + o_v[None, :]
                    b_h = tl.load(p_h, mask=m_h, other=0.0)
                    b_dh = tl.load(p_dh, mask=m_h, other=0.0)
                    b_dgk += tl.sum(b_h.to(tl.float32) * b_dh.to(tl.float32), axis=1)

        p_q = q + o_t[:, None] * (H * K) + o_k[None, :]
        p_k = k + o_t[:, None] * (H * K) + o_k[None, :]
        p_g = g + o_t[:, None] * (HV * K) + o_k[None, :]
        p_gn = g + (min(T, i_t * BT + BT) - 1).to(tl.int64) * HV * K + o_k
        b_q = tl.load(p_q, mask=m_tk, other=0.0)
        b_k = tl.load(p_k, mask=m_tk, other=0.0)
        b_g = tl.load(p_g, mask=m_tk, other=0.0).to(tl.float32)
        b_gn = tl.load(p_gn, mask=m_k, other=0.0).to(tl.float32)

        b_gk_exp = exp2(b_g)
        b_dq = b_dq * b_gk_exp * scale
        p_dq = dq + o_t[:, None] * (HV * K) + o_k[None, :]
        tl.store(p_dq, b_dq.to(p_dq.dtype.element_ty), mask=m_tk)

        b_dg = b_q * b_dq
        b_dk = b_dk * tl.where(m_t[:, None], exp2(b_gn[None, :] - b_g), 0.0)
        b_kdk = b_k * b_dk
        b_dgk = b_dgk * exp2(b_gn) + tl.sum(b_kdk, axis=0)
        b_dg = b_dg - b_kdk + m_last[:, None] * b_dgk

        b_kg = b_k * b_gk_exp
        b_db -= tl.sum(b_dkgb * b_kg, 1)
        b_dg = b_dg - b_kg * b_dkgb * b_beta[:, None]
        p_dg = dg + o_t[:, None] * (HV * K) + o_k[None, :]
        tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), mask=m_tk)

        b_dk = b_dk - b_dkgb * (b_gk_exp * b_beta[:, None])
        p_dk = dk + o_t[:, None] * (HV * K) + o_k[None, :]
        tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), mask=m_tk)

    p_db = db + o_t * HV
    tl.store(p_db, b_db.to(p_db.dtype.element_ty), mask=m_t)


@triton.heuristics({
    'USE_RSTD': lambda args: args['q_rstd'] is not None,
    'USE_GATE': lambda args: args['g_org'] is not None,
    'USE_A': lambda args: args['A_log'] is not None,
    'USE_BIAS': lambda args: args['dt_bias'] is not None,
    'USE_LOWER_BOUND': lambda args: args['lower_bound'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=2, **maxnreg_kwargs)
        for num_warps in BWD_SAFE_NUM_WARPS
    ],
    key=['H', 'HV', 'BT', 'STATE_V_FIRST', 'K', 'V', 'USE_GATE', 'USE_RSTD'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_kda_bwd_kernel_wy_dqkg_intra_safe(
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
    g_org,
    A_log,
    dt_bias,
    q_rstd,
    k_rstd,
    dq,
    dk,
    dv2,
    dg,
    db,
    dA_log,
    ddt_bias,
    scale,
    lower_bound,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    GATE_SHIFT: tl.constexpr,
    USE_RSTD: tl.constexpr,
    USE_GATE: tl.constexpr,
    USE_A: tl.constexpr,
    USE_BIAS: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    """Fuse WY ``dq/dk/dv/dg/db``, safe-gate ``bwd_intra``, reverse gate cumsum, and optional ``l2norm_bwd``."""
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_hv = i_bh // HV, i_bh % HV
    i_h = i_hv // (HV // H)

    BC: tl.constexpr = 16
    BK: tl.constexpr = 64
    BV: tl.constexpr = 64
    o_k = tl.arange(0, BK)
    m_k = o_k < K

    if IS_VARLEN:
        i_tg = i_t
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        if USE_GRAPH and i_n < 0:
            if USE_GATE:
                if USE_A:
                    tl.store(dA_log + i_tg * HV + i_hv, 0.0)
                if USE_BIAS:
                    tl.store(ddt_bias + (i_tg * HV + i_hv) * K + o_k, tl.zeros([BK], dtype=tl.float32), mask=m_k)
            return
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        T = T.to(tl.int64)
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos, eos = i_b * T, i_b * T + T

    i_tc0 = i_t * BT
    if i_tc0 >= T:
        if USE_GATE:
            if USE_A:
                tl.store(dA_log + i_tg * HV + i_hv, 0.0)
            if USE_BIAS:
                tl.store(ddt_bias + (i_tg * HV + i_hv) * K + o_k, tl.zeros([BK], dtype=tl.float32), mask=m_k)
        return
    i_tc1 = i_tc0 + BC
    i_tc2 = i_tc0 + 2 * BC
    i_tc3 = i_tc0 + 3 * BC

    o_i = tl.arange(0, BC)
    o_j = tl.arange(0, 2 * BC)
    o_t = i_tc0 + tl.arange(0, BT)
    m_t = o_t < T
    m_tc0 = (i_tc0 + o_i) < T
    m_tc1 = (i_tc1 + o_i) < T
    m_tc2 = (i_tc2 + o_i) < T
    m_tc3 = (i_tc3 + o_i) < T
    m_tc01 = (i_tc0 + o_j) < T
    m_tc23 = (i_tc2 + o_j) < T
    last_idx = min(T, i_tc0 + BT) - 1
    m_last = o_t == last_idx

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    v += (bos * HV + i_hv) * V
    v_new += (bos * HV + i_hv) * V
    g += (bos * HV + i_hv) * K
    beta += bos * HV + i_hv
    A += (bos * HV + i_hv) * BT
    h += (i_tg * HV + i_hv) * K * V
    do += (bos * HV + i_hv) * V
    dh += (i_tg * HV + i_hv) * K * V
    dv += (bos * HV + i_hv) * V
    dv2 += (bos * HV + i_hv) * V
    dq += (bos * HV + i_hv) * K
    dk += (bos * HV + i_hv) * K
    dg += (bos * HV + i_hv) * K
    db += bos * HV + i_hv
    if USE_GATE:
        g_org += (bos * HV + i_hv) * K
    if USE_RSTD:
        q_rstd += bos * H + i_h
        k_rstd += bos * H + i_h

    b_beta = tl.load(beta + o_t * HV, mask=m_t, other=0.0).to(tl.float32)

    o_A = tl.arange(0, BT)
    m_A = m_t[:, None] & (o_A[None, :] < BT)
    m_s = (o_t[:, None] >= o_t[None, :]) & (m_t[:, None] & m_t[None, :])
    m_dA = (o_t[:, None] > o_t[None, :]) & (m_t[:, None] & m_t[None, :])
    b_A = tl.load(A + o_t[:, None] * (HV * BT) + o_A[None, :], mask=m_A, other=0.0)
    b_A = tl.trans(tl.where(m_s, b_A, 0.0)).to(dv.dtype.element_ty)

    o_v = tl.arange(0, BV)
    m_v = o_v < V
    m_tv = m_t[:, None] & m_v[None, :]
    b_v = tl.load(v + o_t[:, None] * (HV * V) + o_v[None, :], mask=m_tv, other=0.0)
    b_v_new = tl.load(v_new + o_t[:, None] * (HV * V) + o_v[None, :], mask=m_tv, other=0.0)
    b_do = tl.load(do + o_t[:, None] * (HV * V) + o_v[None, :], mask=m_tv, other=0.0)
    b_dv = tl.load(dv + o_t[:, None] * (HV * V) + o_v[None, :], mask=m_tv, other=0.0)

    b_dvb = tl.dot(b_A, b_dv)
    b_dv2 = b_dvb * b_beta[:, None]
    tl.store(dv2 + o_t[:, None] * (HV * V) + o_v[None, :], b_dv2.to(dv2.dtype.element_ty), mask=m_tv)
    b_db = tl.sum(b_dvb * b_v, axis=1)
    b_dvb = b_dvb.to(b_v_new.dtype)
    b_dAkk = tl.where(m_dA, -tl.dot(b_dvb, tl.trans(b_v_new)), 0.0)
    b_dAqk = tl.where(m_s, tl.dot(b_do, tl.trans(b_v_new)) * scale, 0.0)

    b_qk01, b_qk23 = tl.split(tl.permute(tl.reshape(b_dAqk, [2, 2 * BC, BT]), [1, 2, 0]))
    b_dAqk01, _ = tl.split(tl.permute(tl.reshape(b_qk01, [2 * BC, 2, 2 * BC]), [0, 2, 1]))
    b_dAqk20, b_dAqk23 = tl.split(tl.permute(tl.reshape(b_qk23, [2 * BC, 2, 2 * BC]), [0, 2, 1]))
    b_qk0, b_qk1 = tl.split(tl.permute(tl.reshape(b_dAqk01, [2, BC, 2 * BC]), [1, 2, 0]))
    b_dAqk00, _ = tl.split(tl.permute(tl.reshape(b_qk0, [BC, 2, BC]), [0, 2, 1]))
    b_dAqk10, b_dAqk11 = tl.split(tl.permute(tl.reshape(b_qk1, [BC, 2, BC]), [0, 2, 1]))
    b_qk2, b_qk3 = tl.split(tl.permute(tl.reshape(b_dAqk23, [2, BC, 2 * BC]), [1, 2, 0]))
    b_dAqk22, _ = tl.split(tl.permute(tl.reshape(b_qk2, [BC, 2, BC]), [0, 2, 1]))
    b_dAqk32, b_dAqk33 = tl.split(tl.permute(tl.reshape(b_qk3, [BC, 2, BC]), [0, 2, 1]))

    b_kk01, b_kk23 = tl.split(tl.permute(tl.reshape(b_dAkk, [2, 2 * BC, BT]), [1, 2, 0]))
    b_dAkk01, _ = tl.split(tl.permute(tl.reshape(b_kk01, [2 * BC, 2, 2 * BC]), [0, 2, 1]))
    b_dAkk20, b_dAkk23 = tl.split(tl.permute(tl.reshape(b_kk23, [2 * BC, 2, 2 * BC]), [0, 2, 1]))
    b_kk0, b_kk1 = tl.split(tl.permute(tl.reshape(b_dAkk01, [2, BC, 2 * BC]), [1, 2, 0]))
    b_dAkk00, _ = tl.split(tl.permute(tl.reshape(b_kk0, [BC, 2, BC]), [0, 2, 1]))
    b_dAkk10, b_dAkk11 = tl.split(tl.permute(tl.reshape(b_kk1, [BC, 2, BC]), [0, 2, 1]))
    b_kk2, b_kk3 = tl.split(tl.permute(tl.reshape(b_dAkk23, [2, BC, 2 * BC]), [1, 2, 0]))
    b_dAkk22, _ = tl.split(tl.permute(tl.reshape(b_kk2, [BC, 2, BC]), [0, 2, 1]))
    b_dAkk32, b_dAkk33 = tl.split(tl.permute(tl.reshape(b_kk3, [BC, 2, BC]), [0, 2, 1]))

    b_b01, b_b23 = tl.split(tl.permute(tl.reshape(b_beta[:, None], [2, 2 * BC, 1]), [1, 2, 0]))
    b_b0, b_b1 = tl.split(tl.permute(tl.reshape(b_b01, [2, BC, 1]), [1, 2, 0]))
    b_b2, b_b3 = tl.split(tl.permute(tl.reshape(b_b23, [2, BC, 1]), [1, 2, 0]))

    m_tk = m_t[:, None] & m_k[None, :]
    if STATE_V_FIRST:
        m_h = m_v[:, None] & m_k[None, :]
        b_h = tl.load(h + o_v[:, None] * K + o_k[None, :], mask=m_h, other=0.0)
        b_dh = tl.load(dh + o_v[:, None] * K + o_k[None, :], mask=m_h, other=0.0)
        b_dq = tl.dot(b_do, b_h.to(b_do.dtype))
        b_dkgb = tl.dot(b_dvb, b_h.to(b_v_new.dtype))
        b_dk = tl.dot(b_v_new, b_dh.to(b_v_new.dtype))
        b_dgk = tl.sum(b_h.to(tl.float32) * b_dh.to(tl.float32), axis=0)
    else:
        m_h = m_k[:, None] & m_v[None, :]
        b_h = tl.load(h + o_k[:, None] * V + o_v[None, :], mask=m_h, other=0.0)
        b_dh = tl.load(dh + o_k[:, None] * V + o_v[None, :], mask=m_h, other=0.0)
        b_ht = tl.trans(b_h)
        b_dht = tl.trans(b_dh)
        b_dq = tl.dot(b_do, b_ht.to(b_do.dtype))
        b_dkgb = tl.dot(b_dvb, b_ht.to(b_v_new.dtype))
        b_dk = tl.dot(b_v_new, b_dht.to(b_v_new.dtype))
        b_dgk = tl.sum(b_h.to(tl.float32) * b_dh.to(tl.float32), axis=1)

    b_q = tl.load(q + o_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0)
    b_k = tl.load(k + o_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0)
    b_g = tl.load(g + o_t[:, None] * (HV * K) + o_k[None, :], mask=m_tk, other=0.0).to(tl.float32)
    b_gn = tl.load(g + last_idx * HV * K + o_k, mask=m_k, other=0.0).to(tl.float32)

    b_gk_exp = tl.where(m_t[:, None], exp2(b_g), 0.0)
    b_dq_inter = b_dq * b_gk_exp * scale
    b_dg_inter = b_q * b_dq_inter
    b_dk_inter = b_dk * tl.where(m_t[:, None], exp2(tl.where(m_t[:, None], b_gn[None, :] - b_g, 0.0)), 0.0)
    b_kdk = b_k * b_dk_inter
    b_dgk = b_dgk * exp2(b_gn) + tl.sum(b_kdk, axis=0)
    b_dg_inter = b_dg_inter - b_kdk + m_last[:, None] * b_dgk

    b_kg = b_k * b_gk_exp
    b_db -= tl.sum(b_dkgb * b_kg, axis=1)
    b_dg_inter = b_dg_inter - b_kg * b_dkgb * b_beta[:, None]
    b_dk_inter = b_dk_inter - b_dkgb * (b_gk_exp * b_beta[:, None])

    b_q01, b_q23 = tl.split(tl.permute(tl.reshape(b_q, [2, 2 * BC, BK]), [1, 2, 0]))
    b_k01, b_k23 = tl.split(tl.permute(tl.reshape(b_k, [2, 2 * BC, BK]), [1, 2, 0]))
    b_g01, b_g23 = tl.split(tl.permute(tl.reshape(b_g, [2, 2 * BC, BK]), [1, 2, 0]))
    b_q0, b_q1 = tl.split(tl.permute(tl.reshape(b_q01, [2, BC, BK]), [1, 2, 0]))
    b_k0, b_k1 = tl.split(tl.permute(tl.reshape(b_k01, [2, BC, BK]), [1, 2, 0]))
    b_g0, b_g1 = tl.split(tl.permute(tl.reshape(b_g01, [2, BC, BK]), [1, 2, 0]))
    b_q2, b_q3 = tl.split(tl.permute(tl.reshape(b_q23, [2, BC, BK]), [1, 2, 0]))
    b_k2, b_k3 = tl.split(tl.permute(tl.reshape(b_k23, [2, BC, BK]), [1, 2, 0]))
    b_g2, b_g3 = tl.split(tl.permute(tl.reshape(b_g23, [2, BC, BK]), [1, 2, 0]))

    b_gn0 = tl.sum(tl.where((o_i == 0)[:, None], b_g0, 0.0), axis=0)[None, :]
    b_gm0 = tl.where(m_tc0[:, None], b_g0 - (b_gn0 - 0.5 * (BC - 1) * GATE_SHIFT), 0.0)
    b_gq0 = tl.where(m_tc0[:, None], exp2(b_gm0), 0.0)
    b_gk0 = tl.where(m_tc0[:, None], exp2(-b_gm0), 0.0)
    b_kg0 = b_k0 * b_gk0
    b_dq0 = tl.dot(b_dAqk00, b_kg0, input_precision=SAFE_GATE_DOT_PRECISION) * b_gq0
    b_dk0 = tl.dot(b_dAkk00, b_kg0, input_precision=SAFE_GATE_DOT_PRECISION) * b_gq0
    b_dkt0 = tl.dot(tl.trans(b_dAqk00), b_q0 * b_gq0, input_precision=SAFE_GATE_DOT_PRECISION)
    b_dkt0 = tl.dot(
        tl.trans(b_dAkk00),
        b_k0 * b_b0 * b_gq0,
        acc=b_dkt0,
        input_precision=SAFE_GATE_DOT_PRECISION,
    ) * b_gk0

    b_dq1 = tl.zeros([BC, BK], dtype=tl.float32)
    b_dk1 = tl.zeros([BC, BK], dtype=tl.float32)
    b_dkt1 = tl.zeros([BC, BK], dtype=tl.float32)
    if i_tc1 < T:
        b_gn1 = tl.sum(tl.where((o_i == 0)[:, None], b_g1, 0.0), axis=0)[None, :]
        b_gm1 = tl.where(m_tc1[:, None], b_g1 - (b_gn1 - 0.5 * (BC - 1) * GATE_SHIFT), 0.0)
        b_gq1 = tl.where(m_tc1[:, None], exp2(b_gm1), 0.0)
        b_gk1 = tl.where(m_tc1[:, None], exp2(-b_gm1), 0.0)
        b_kg1 = b_k1 * b_gk1
        b_dq1 = tl.dot(b_dAqk11, b_kg1, input_precision=SAFE_GATE_DOT_PRECISION) * b_gq1
        b_dk1 = tl.dot(b_dAkk11, b_kg1, input_precision=SAFE_GATE_DOT_PRECISION) * b_gq1
        b_dkt1 = tl.dot(tl.trans(b_dAqk11), b_q1 * b_gq1, input_precision=SAFE_GATE_DOT_PRECISION)
        b_dkt1 = tl.dot(
            tl.trans(b_dAkk11),
            b_k1 * b_b1 * b_gq1,
            acc=b_dkt1,
            input_precision=SAFE_GATE_DOT_PRECISION,
        ) * b_gk1

        b_gkn10 = tl.where(m_tc0[:, None], exp2(b_gn1 - b_g0), 0.0)
        b_gqn1 = tl.where(m_tc1[:, None], exp2(tl.where(m_tc1[:, None], b_g1 - b_gn1, 0.0)), 0.0)
        b_kg10 = b_k0 * b_gkn10
        b_dq1 += tl.dot(b_dAqk10, b_kg10) * b_gqn1
        b_dk1 += tl.dot(b_dAkk10, b_kg10) * b_gqn1
        b_kbg1 = b_k1 * b_b1 * b_gqn1
        b_dkt0 += tl.dot(tl.trans(b_dAkk10), b_kbg1, tl.dot(tl.trans(b_dAqk10), b_q1 * b_gqn1)) * b_gkn10

    b_dq01 = tl.reshape(tl.permute(tl.join(b_dq0, b_dq1), [2, 0, 1]), [2 * BC, BK])
    b_dk01 = tl.reshape(tl.permute(tl.join(b_dk0, b_dk1), [2, 0, 1]), [2 * BC, BK])
    b_dkt01 = tl.reshape(tl.permute(tl.join(b_dkt0, b_dkt1), [2, 0, 1]), [2 * BC, BK])

    b_dq23 = tl.zeros([2 * BC, BK], dtype=tl.float32)
    b_dk23 = tl.zeros([2 * BC, BK], dtype=tl.float32)
    b_dkt23 = tl.zeros([2 * BC, BK], dtype=tl.float32)
    if i_tc2 < T:
        b_gn2 = tl.sum(tl.where((o_i == 0)[:, None], b_g2, 0.0), axis=0)[None, :]
        b_gm2 = tl.where(m_tc2[:, None], b_g2 - (b_gn2 - 0.5 * (BC - 1) * GATE_SHIFT), 0.0)
        b_gq2 = tl.where(m_tc2[:, None], exp2(b_gm2), 0.0)
        b_gk2 = tl.where(m_tc2[:, None], exp2(-b_gm2), 0.0)
        b_kg2 = b_k2 * b_gk2
        b_dq2 = tl.dot(b_dAqk22, b_kg2, input_precision=SAFE_GATE_DOT_PRECISION) * b_gq2
        b_dk2 = tl.dot(b_dAkk22, b_kg2, input_precision=SAFE_GATE_DOT_PRECISION) * b_gq2
        b_dkt2 = tl.dot(tl.trans(b_dAqk22), b_q2 * b_gq2, input_precision=SAFE_GATE_DOT_PRECISION)
        b_dkt2 = tl.dot(
            tl.trans(b_dAkk22),
            b_k2 * b_b2 * b_gq2,
            acc=b_dkt2,
            input_precision=SAFE_GATE_DOT_PRECISION,
        ) * b_gk2

        b_dq3 = tl.zeros([BC, BK], dtype=tl.float32)
        b_dk3 = tl.zeros([BC, BK], dtype=tl.float32)
        b_dkt3 = tl.zeros([BC, BK], dtype=tl.float32)
        if i_tc3 < T:
            b_gn3 = tl.sum(tl.where((o_i == 0)[:, None], b_g3, 0.0), axis=0)[None, :]
            b_gm3 = tl.where(m_tc3[:, None], b_g3 - (b_gn3 - 0.5 * (BC - 1) * GATE_SHIFT), 0.0)
            b_gq3 = tl.where(m_tc3[:, None], exp2(b_gm3), 0.0)
            b_gk3 = tl.where(m_tc3[:, None], exp2(-b_gm3), 0.0)
            b_kg3 = b_k3 * b_gk3
            b_dq3 = tl.dot(b_dAqk33, b_kg3, input_precision=SAFE_GATE_DOT_PRECISION) * b_gq3
            b_dk3 = tl.dot(b_dAkk33, b_kg3, input_precision=SAFE_GATE_DOT_PRECISION) * b_gq3
            b_dkt3 = tl.dot(tl.trans(b_dAqk33), b_q3 * b_gq3, input_precision=SAFE_GATE_DOT_PRECISION)
            b_dkt3 = tl.dot(
                tl.trans(b_dAkk33),
                b_k3 * b_b3 * b_gq3,
                acc=b_dkt3,
                input_precision=SAFE_GATE_DOT_PRECISION,
            ) * b_gk3

            b_gkn32 = exp2(b_gn3 - b_g2)
            b_gqn3 = tl.where(m_tc3[:, None], exp2(tl.where(m_tc3[:, None], b_g3 - b_gn3, 0.0)), 0.0)
            b_kg32 = b_k2 * b_gkn32
            b_dq3 += tl.dot(b_dAqk32, b_kg32) * b_gqn3
            b_dk3 += tl.dot(b_dAkk32, b_kg32) * b_gqn3
            b_kbg3 = b_k3 * b_b3 * b_gqn3
            b_dkt2 += tl.dot(tl.trans(b_dAkk32), b_kbg3, tl.dot(tl.trans(b_dAqk32), b_q3 * b_gqn3)) * b_gkn32

        b_dq23 = tl.reshape(tl.permute(tl.join(b_dq2, b_dq3), [2, 0, 1]), [2 * BC, BK])
        b_dk23 = tl.reshape(tl.permute(tl.join(b_dk2, b_dk3), [2, 0, 1]), [2 * BC, BK])
        b_dkt23 = tl.reshape(tl.permute(tl.join(b_dkt2, b_dkt3), [2, 0, 1]), [2 * BC, BK])

        b_gkn20 = tl.where(m_tc01[:, None], exp2(b_gn2 - b_g01), 0.0)
        b_gqn23 = tl.where(m_tc23[:, None], exp2(tl.where(m_tc23[:, None], b_g23 - b_gn2, 0.0)), 0.0)
        b_kg20 = b_k01 * b_gkn20
        b_dq23 += tl.dot(b_dAqk20, b_kg20) * b_gqn23
        b_dk23 += tl.dot(b_dAkk20, b_kg20) * b_gqn23
        b_kbg23 = b_k23 * b_b23 * b_gqn23
        b_dkt01 += tl.dot(tl.trans(b_dAkk20), b_kbg23, tl.dot(tl.trans(b_dAqk20), b_q23 * b_gqn23)) * b_gkn20

    b_dq_intra = tl.reshape(tl.permute(tl.join(b_dq01, b_dq23), [2, 0, 1]), [BT, BK])
    b_dk_intra = tl.reshape(tl.permute(tl.join(b_dk01, b_dk23), [2, 0, 1]), [BT, BK])
    b_dkt = tl.reshape(tl.permute(tl.join(b_dkt01, b_dkt23), [2, 0, 1]), [BT, BK])

    b_db += tl.sum(b_dk_intra * b_k, axis=1)
    b_dk_intra *= b_beta[:, None]

    b_dg = b_dg_inter + b_q * b_dq_intra + (b_dk_intra - b_dkt) * b_k
    b_dq = b_dq_inter + b_dq_intra
    b_dk = b_dk_inter + b_dk_intra + b_dkt

    if USE_RSTD:
        b_q_rstd = tl.load(q_rstd + o_t * H, mask=m_t, other=0.0).to(tl.float32)
        b_k_rstd = tl.load(k_rstd + o_t * H, mask=m_t, other=0.0).to(tl.float32)
        b_q = tl.where(m_tk, b_q.to(tl.float32), 0.0)
        b_k = tl.where(m_tk, b_k.to(tl.float32), 0.0)
        b_dq = (b_dq - tl.sum(b_dq * b_q, axis=1)[:, None] * b_q) * b_q_rstd[:, None]
        b_dk = (b_dk - tl.sum(b_dk * b_k, axis=1)[:, None] * b_k) * b_k_rstd[:, None]

    tl.store(dq + o_t[:, None] * (HV * K) + o_k[None, :], b_dq.to(dq.dtype.element_ty), mask=m_tk)
    tl.store(dk + o_t[:, None] * (HV * K) + o_k[None, :], b_dk.to(dk.dtype.element_ty), mask=m_tk)
    tl.store(db + o_t * HV, b_db.to(db.dtype.element_ty), mask=m_t)

    b_dyg = tl.where(m_tk, b_dg, 0.0)
    b_dyg = tl.cumsum(b_dyg, axis=0, reverse=True)
    b_dyg = tl.where(m_tk, b_dyg, 0.0)
    if USE_GATE:
        b_g = tl.load(g_org + o_t[:, None] * (HV * K) + o_k[None, :], mask=m_tk, other=0.0).to(tl.float32)
        if USE_BIAS:
            b_bias = tl.load(dt_bias + i_hv * K + o_k, mask=m_k, other=0.0).to(tl.float32)
            b_g = b_g + b_bias[None, :]
        b_A = exp(tl.load(A_log + i_hv).to(tl.float32)) if USE_A else 1.0
        if not USE_LOWER_BOUND:
            b_dg = -b_A * (b_dyg * tl.sigmoid(b_g))
            if USE_A:
                b_dA = tl.sum(tl.where(m_tk, b_dyg * (-b_A * softplus(b_g)), 0.0))
                tl.store(dA_log + i_tg * HV + i_hv, b_dA)
        else:
            b_inner = b_A * b_g
            # avoid cancellation in 1 - sigmoid(z) when the bounded gate saturates
            b_r = tl.exp(-tl.abs(b_inner))
            b_inv = 1.0 / (1.0 + b_r)
            b_dsig = b_r * (b_inv * b_inv)
            b_dg = b_dyg * (lower_bound * b_dsig) * b_A
            if USE_A:
                b_dA = tl.sum(tl.where(m_tk, b_dg * b_g, 0.0))
                tl.store(dA_log + i_tg * HV + i_hv, b_dA)
        if USE_BIAS:
            tl.store(ddt_bias + (i_tg * HV + i_hv) * K + o_k, tl.sum(tl.where(m_tk, b_dg, 0.0), axis=0), mask=m_k)
        tl.store(dg + o_t[:, None] * (HV * K) + o_k[None, :], b_dg.to(dg.dtype.element_ty), mask=m_tk)
    else:
        tl.store(dg + o_t[:, None] * (HV * K) + o_k[None, :], b_dyg.to(dg.dtype.element_ty), mask=m_tk)


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [2, 4]
        for num_stages in [2, 3, 4]
    ],
    key=['H', 'HV', 'K', 'V', 'BT', 'BK', 'BV', 'IS_VARLEN'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_kda_bwd_kernel_wy(
    k,
    v,
    beta,
    gk,
    A,
    dA,
    dw,
    du,
    dk,
    dk2,
    dv,
    db,
    dg,
    dg2,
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
    IS_VARLEN: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_hv = i_bh // HV, i_bh % HV
    i_h = i_hv // (HV // H)
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        if USE_GRAPH and i_n < 0:
            return
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    k += (bos * H + i_h) * K
    v += (bos * HV + i_hv) * V
    beta += bos * HV + i_hv
    gk += (bos * HV + i_hv) * K
    A += (bos * HV + i_hv) * BT
    dA += (bos * HV + i_hv) * BT
    dk += (bos * HV + i_hv) * K
    dk2 += (bos * HV + i_hv) * K
    dw += (bos * HV + i_hv) * K
    du += (bos * HV + i_hv) * V
    dv += (bos * HV + i_hv) * V
    db += bos * HV + i_hv
    dg += (bos * HV + i_hv) * K
    dg2 += (bos * HV + i_hv) * K

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    p_b = beta + o_t * HV
    p_db = db + o_t * HV
    o_A = tl.arange(0, BT)
    m_AT = (o_A[:, None] < BT) & m_t[None, :]
    p_A = A + o_A[:, None] + o_t[None, :] * (HV * BT)

    b_b = tl.load(p_b, mask=m_t, other=0.0)
    b_db = tl.zeros([BT], dtype=tl.float32)
    b_A = tl.load(p_A, mask=m_AT, other=0.0)
    b_dA = tl.zeros([BT, BT], dtype=tl.float32)

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = m_t[:, None] & (o_k[None, :] < K)
        p_k = k + o_t[:, None] * (H * K) + o_k[None, :]
        p_dk = dk + o_t[:, None] * (HV * K) + o_k[None, :]
        p_dk2 = dk2 + o_t[:, None] * (HV * K) + o_k[None, :]
        p_dw = dw + o_t[:, None] * (HV * K) + o_k[None, :]
        p_dg = dg + o_t[:, None] * (HV * K) + o_k[None, :]
        p_dg2 = dg2 + o_t[:, None] * (HV * K) + o_k[None, :]

        # [BT, BK]
        b_k = tl.load(p_k, mask=m_k, other=0.0)
        p_gk = gk + o_t[:, None] * (HV * K) + o_k[None, :]
        b_gk_exp = exp2(tl.load(p_gk, mask=m_k, other=0.0))
        b_kbg = b_k * b_b[:, None] * b_gk_exp
        b_dw = tl.load(p_dw, mask=m_k, other=0.0)

        b_dA = tl.dot(b_dw, tl.trans(b_kbg).to(b_dw.dtype), b_dA)
        b_dkbg = tl.dot(b_A, b_dw)
        b_dk = b_dkbg * b_gk_exp * b_b[:, None] + tl.load(p_dk, mask=m_k, other=0.0)
        b_db += tl.sum(b_dkbg * b_k * b_gk_exp, 1)
        b_dg = b_kbg * b_dkbg + tl.load(p_dg, mask=m_k, other=0.0)

        tl.store(p_dk2, b_dk.to(p_dk2.dtype.element_ty), mask=m_k)
        tl.store(p_dg2, b_dg.to(p_dg2.dtype.element_ty), mask=m_k)

    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = m_t[:, None] & (o_v[None, :] < V)
        p_v = v + o_t[:, None] * (HV * V) + o_v[None, :]
        p_dv = dv + o_t[:, None] * (HV * V) + o_v[None, :]
        p_du = du + o_t[:, None] * (HV * V) + o_v[None, :]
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
    b_dA = tl.where(m_A, -b_dA, 0)

    m_dA = m_t[:, None] & (o_A[None, :] < BT)
    p_dA = dA + o_t[:, None] * (HV * BT) + o_A[None, :]
    tl.store(p_dA, b_dA.to(p_dA.dtype.element_ty), mask=m_dA)
    tl.store(p_db, b_db.to(p_db.dtype.element_ty), mask=m_t)


@dispatch
def chunk_kda_bwd_wy_dqkg(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    v_new: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    h: torch.Tensor,
    do: torch.Tensor,
    dh: torch.Tensor,
    dv: torch.Tensor,
    dAqk: torch.Tensor | None = None,
    scale: float | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    chunk_offsets: torch.LongTensor | None = None,
    use_graph: bool = False,
):
    B, T, H, K = k.shape
    HV, V = v.shape[2], v.shape[-1]
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    # dq, dk are allocated at HV dimension; caller reduces to H if GVA
    if use_graph:
        dq = get_static_buffer("wy_dq", (B, T, HV, K), torch.float, q.device, zero=True)
        dk = get_static_buffer("wy_dk", (B, T, HV, K), torch.float, q.device, zero=True)
        dv2 = get_static_buffer("wy_dv2", tuple(v.shape), v.dtype, v.device, zero=True)
        dg = get_static_buffer("wy_dg", tuple(g.shape), torch.float, g.device, zero=True)
        db = get_static_buffer("wy_db", tuple(beta.shape), torch.float, beta.device, zero=True)
        dA = get_static_buffer("wy_dA", tuple(A.shape), torch.float, A.device)
    elif cu_seqlens is not None:
        dq = g.new_zeros(B, T, HV, K, dtype=torch.float)
        dk = g.new_zeros(B, T, HV, K, dtype=torch.float)
        dv2 = torch.zeros_like(v)
        dg = torch.zeros_like(g, dtype=torch.float)
        db = torch.zeros_like(beta, dtype=torch.float)
        dA = torch.empty_like(A, dtype=torch.float)
    else:
        dq = g.new_empty(B, T, HV, K, dtype=torch.float)
        dk = g.new_empty(B, T, HV, K, dtype=torch.float)
        dv2 = torch.empty_like(v)
        dg = torch.empty_like(g, dtype=torch.float)
        db = torch.empty_like(beta, dtype=torch.float)
        dA = torch.empty_like(A, dtype=torch.float)

    chunk_kda_bwd_kernel_wy_dqkg[(NT, B * HV)](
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
        dq=dq,
        dk=dk,
        dv=dv,
        dv2=dv2,
        dg=dg,
        db=db,
        dA=dA,
        dAqk=dAqk,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        T=T,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BT=BT,
        STATE_V_FIRST=state_v_first,
        USE_GRAPH=use_graph,
    )
    return dq, dk, dv2, db, dg, dA


def chunk_kda_bwd_wy_dqkg_intra_safe(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    v_new: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    h: torch.Tensor,
    do: torch.Tensor,
    dh: torch.Tensor,
    dv: torch.Tensor,
    g_org: torch.Tensor | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    q_rstd: torch.Tensor | None = None,
    k_rstd: torch.Tensor | None = None,
    scale: float | None = None,
    lower_bound: float | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    use_graph: bool = False,
    output_dtype: torch.dtype | None = None,
):
    B, T, H, K = k.shape
    HV, V = v.shape[2], v.shape[-1]
    BT = chunk_size
    assert BT == 64 and K <= 64 and V <= 64
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    dq_dtype = torch.float32 if (HV > H or output_dtype is None) else output_dtype
    dg_dtype = g_org.dtype if g_org is not None else torch.float32
    if use_graph:
        dq = get_static_buffer("bwd_safe_dq", (B, T, HV, K), dq_dtype, q.device, zero=True)
        dk = get_static_buffer("bwd_safe_dk", (B, T, HV, K), dq_dtype, k.device, zero=True)
        dv2 = get_static_buffer("bwd_safe_dv2", tuple(v.shape), v.dtype, v.device, zero=True)
        db = beta.new_zeros(beta.shape, dtype=torch.float32)
        dg = torch.zeros_like(g_org if g_org is not None else g, dtype=dg_dtype)
    elif cu_seqlens is not None:
        dq = q.new_zeros(B, T, HV, K, dtype=dq_dtype)
        dk = k.new_zeros(B, T, HV, K, dtype=dq_dtype)
        dv2 = torch.zeros_like(v)
        db = beta.new_zeros(beta.shape, dtype=torch.float32)
        dg = torch.zeros_like(g_org if g_org is not None else g, dtype=dg_dtype)
    else:
        dq = q.new_empty(B, T, HV, K, dtype=dq_dtype)
        dk = k.new_empty(B, T, HV, K, dtype=dq_dtype)
        dv2 = torch.empty_like(v)
        db = beta.new_empty(beta.shape, dtype=torch.float32)
        dg = torch.empty_like(g_org if g_org is not None else g, dtype=dg_dtype)

    if NT == 0:
        if HV > H:
            dq = dq.view(B, T, H, HV // H, K).sum(dim=3)
            dk = dk.view(B, T, H, HV // H, K).sum(dim=3)
            if output_dtype is not None:
                dq = dq.to(output_dtype)
                dk = dk.to(output_dtype)
        dA_log = torch.zeros_like(A_log) if (g_org is not None and A_log is not None) else None
        ddt_bias = torch.zeros_like(dt_bias) if (g_org is not None and dt_bias is not None) else None
        return dq, dk, dv2, db, dg, dA_log, ddt_bias

    dA_log = g.new_empty(B * NT, HV, dtype=torch.float32) if (g_org is not None and A_log is not None) else None
    ddt_bias = g.new_empty(B * NT, HV * K, dtype=torch.float32) if (g_org is not None and dt_bias is not None) else None
    chunk_kda_bwd_kernel_wy_dqkg_intra_safe[(NT, B * HV)](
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
        g_org=g_org,
        A_log=A_log,
        dt_bias=dt_bias,
        q_rstd=q_rstd,
        k_rstd=k_rstd,
        dq=dq,
        dk=dk,
        dv2=dv2,
        dg=dg,
        db=db,
        dA_log=dA_log,
        ddt_bias=ddt_bias,
        scale=scale,
        lower_bound=lower_bound,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BT=BT,
        GATE_SHIFT=2.0 * RCP_LN2,
        STATE_V_FIRST=state_v_first,
        USE_GRAPH=use_graph,
    )
    if HV > H:
        dq = dq.view(B, T, H, HV // H, K).sum(dim=3)
        dk = dk.view(B, T, H, HV // H, K).sum(dim=3)
        if output_dtype is not None:
            dq = dq.to(output_dtype)
            dk = dk.to(output_dtype)
    if dA_log is not None:
        dA_log = dA_log.sum(0).view_as(A_log).type_as(A_log)
    if ddt_bias is not None:
        ddt_bias = ddt_bias.sum(0).view_as(dt_bias).to(dt_bias)
    return dq, dk, dv2, db, dg, dA_log, ddt_bias


def chunk_kda_bwd_wy(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    gk: torch.Tensor,
    A: torch.Tensor,
    dk: torch.Tensor,
    dw: torch.Tensor,
    du: torch.Tensor,
    dg: torch.Tensor,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    use_graph: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, K, V = *k.shape, v.shape[-1]
    HV = v.shape[2]
    BT = A.shape[-1]
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    CONST_TILING = 64 if check_shared_mem() else 32
    BK = min(max(triton.next_power_of_2(K), 16), CONST_TILING)
    BV = min(max(triton.next_power_of_2(V), 16), CONST_TILING)

    dk2 = torch.empty_like(dk, dtype=torch.float)
    dv = torch.empty_like(v)
    dg2 = torch.empty_like(gk, dtype=torch.float)
    dA = torch.empty_like(A, dtype=torch.float)
    db = torch.empty_like(beta, dtype=torch.float)
    chunk_kda_bwd_kernel_wy[(NT, B * HV)](
        k=k,
        v=v,
        beta=beta,
        gk=gk,
        A=A,
        dA=dA,
        dw=dw,
        du=du,
        dk=dk,
        dk2=dk2,
        dv=dv,
        db=db,
        dg=dg,
        dg2=dg2,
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
        USE_GRAPH=use_graph,
    )
    return dk2, dv, db, dg2, dA
