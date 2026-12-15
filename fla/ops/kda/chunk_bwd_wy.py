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
from fla.ops.utils.chunk_state import compact_chunk_state_gradient_index, compact_chunk_state_index
from fla.ops.utils.constant import RCP_LN2
from fla.ops.utils.graph import get_static_buffer
from fla.ops.utils.op import exp, exp2, unflatten_program_id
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
BWD_SAFE_NUM_WARPS = [2, 4] if IS_NVIDIA_BLACKWELL else [4]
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
    'STORE_DAQK': lambda args: args['dAqk'] is not None,
    'USE_FINAL_STATE_GRADIENT': lambda args: args['dht'] is not None,
    'USE_LAST_FINAL_STATE_GRADIENT': lambda args: args['last_sequence_idx'] is not None,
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
    key=['BT', 'HV', 'STATE_V_FIRST', 'K', 'V', 'STORE_DAQK'],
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
    dht,
    last_sequence_idx,
    scale,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    STORE_DAQK: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
    COMPACT_H: tl.constexpr = False,
    H_CHUNKS: tl.constexpr = 0,
    HAS_INITIAL_STATE: tl.constexpr = False,
    COMPACT_DH: tl.constexpr = False,
    USE_FINAL_STATE_GRADIENT: tl.constexpr = False,
    USE_LAST_FINAL_STATE_GRADIENT: tl.constexpr = False,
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
    i_hg = i_tg
    if COMPACT_H:
        i_hg = compact_chunk_state_index(bos, i_t, i_n, H_CHUNKS, BT, HAS_INITIAL_STATE)
    h += (tl.maximum(i_hg, 0) * HV + i_hv).to(tl.int64) * K*V
    do += (bos * HV + i_hv) * V
    load_dh = True
    if COMPACT_DH:
        i_dhg = compact_chunk_state_gradient_index(bos, eos, i_t, BT)
        load_dh = i_dhg >= 0
        dh += (tl.maximum(i_dhg, 0) * HV + i_hv).to(tl.int64) * K*V
        if USE_FINAL_STATE_GRADIENT:
            read_dht = i_t == NT - 1
            if USE_LAST_FINAL_STATE_GRADIENT:
                dht += i_hv.to(tl.int64) * K*V
                read_dht = read_dht & (i_n == tl.load(last_sequence_idx))
            else:
                dht += (i_n.to(tl.int64) * HV + i_hv) * K*V
    else:
        dh += (i_tg * HV + i_hv) * K*V
    dq += (bos * HV + i_hv) * K
    dk += (bos * HV + i_hv) * K
    dv += (bos * HV + i_hv) * V
    dv2 += (bos * HV + i_hv) * V
    dg += (bos * HV + i_hv) * K
    db += bos * HV + i_hv
    dA += (bos * HV + i_hv) * BT
    if STORE_DAQK:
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
        p_v = v + o_t[:, None] * (HV*V) + o_v[None, :]
        p_v_new = v_new + o_t[:, None] * (HV*V) + o_v[None, :]
        p_dv = dv + o_t[:, None] * (HV*V) + o_v[None, :]
        p_dv2 = dv2 + o_t[:, None] * (HV*V) + o_v[None, :]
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
        if STORE_DAQK:
            b_dAqk = tl.zeros([BT, BT], dtype=tl.float32)
        b_db = tl.zeros([BT], dtype=tl.float32)

        for i_v in range(tl.cdiv(V, BV)):
            o_v = i_v * BV + tl.arange(0, BV)
            m_v = o_v < V
            m_tv = m_t[:, None] & m_v[None, :]
            p_v = v + o_t[:, None] * (HV*V) + o_v[None, :]
            p_v_new = v_new + o_t[:, None] * (HV*V) + o_v[None, :]
            p_dv = dv + o_t[:, None] * (HV*V) + o_v[None, :]
            p_dv2 = dv2 + o_t[:, None] * (HV*V) + o_v[None, :]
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
            if STORE_DAQK:
                p_do = do + o_t[:, None] * (HV * V) + o_v[None, :]
                b_do = tl.load(p_do, mask=m_tv, other=0.0)
                b_dAqk = tl.dot(b_do, tl.trans(b_v_new.to(b_do.dtype)), b_dAqk)

    b_dA = tl.where((o_t[:, None] > o_t[None, :]) & (m_t[:, None] & m_t), -b_dA, 0.0)
    p_dA = dA + o_t[:, None] * (HV * BT) + o_A[None, :]
    tl.store(p_dA, b_dA.to(p_dA.dtype.element_ty), mask=m_A)
    if V <= BV:
        p_do = do + o_t[:, None] * (HV*V) + o_v[None, :]
        b_do = tl.load(p_do, mask=m_tv, other=0.0)
        if STORE_DAQK:
            b_dAqk = tl.dot(b_do, tl.trans(b_v_new.to(b_do.dtype)))
    if STORE_DAQK:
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
                b_h = tl.load(p_h, mask=m_h & (i_hg >= 0), other=0.0)
                b_dh = tl.load(p_dh, mask=m_h & load_dh, other=0.0)
                if COMPACT_DH and USE_FINAL_STATE_GRADIENT:
                    p_dht = dht + o_v[:, None] * K + o_k[None, :]
                    b_dht_last = tl.full([BV, BK], 0, tl.float32)
                    b_dht_last += tl.load(p_dht, mask=m_h & read_dht, other=0.0)
                    # Preserve the rounding of the original dh checkpoint.
                    b_dh = tl.where(load_dh, b_dh, b_dht_last.to(dh.dtype.element_ty))
                b_dq = tl.dot(b_do, b_h.to(b_do.dtype))
                b_dkgb = tl.dot(b_dvb, b_h.to(b_v_new.dtype))
                b_dk = tl.dot(b_v_new, b_dh.to(b_v_new.dtype))
                b_dgk = tl.sum(b_h.to(tl.float32) * b_dh.to(tl.float32), axis=0)
            else:
                m_h = m_k[:, None] & m_v[None, :]
                p_h = h + o_k[:, None] * V + o_v[None, :]
                p_dh = dh + o_k[:, None] * V + o_v[None, :]
                # [BK, BV] -> [BV, BK]
                b_h = tl.load(p_h, mask=m_h & (i_hg >= 0), other=0.0)
                b_dh = tl.load(p_dh, mask=m_h & load_dh, other=0.0)
                if COMPACT_DH and USE_FINAL_STATE_GRADIENT:
                    p_dht = dht + o_k[:, None] * V + o_v[None, :]
                    b_dht_last = tl.full([BK, BV], 0, tl.float32)
                    b_dht_last += tl.load(p_dht, mask=m_h & read_dht, other=0.0)
                    # Preserve the rounding of the original dh checkpoint.
                    b_dh = tl.where(load_dh, b_dh, b_dht_last.to(dh.dtype.element_ty))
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
                p_v_new = v_new + o_t[:, None] * (HV*V) + o_v[None, :]
                p_do = do + o_t[:, None] * (HV*V) + o_v[None, :]
                p_dv = dv + o_t[:, None] * (HV*V) + o_v[None, :]
                # [BT, BV]
                b_v_new = tl.load(p_v_new, mask=m_tv, other=0.0)
                b_do = tl.load(p_do, mask=m_tv, other=0.0)
                b_dv = tl.load(p_dv, mask=m_tv, other=0.0)
                if STATE_V_FIRST:
                    m_h = m_v[:, None] & m_k[None, :]
                    p_h = h + o_v[:, None] * K + o_k[None, :]
                    p_dh = dh + o_v[:, None] * K + o_k[None, :]
                    # [BV, BK]
                    b_h = tl.load(p_h, mask=m_h & (i_hg >= 0), other=0.0)
                    b_dh = tl.load(p_dh, mask=m_h & load_dh, other=0.0)
                    if COMPACT_DH and USE_FINAL_STATE_GRADIENT:
                        p_dht = dht + o_v[:, None] * K + o_k[None, :]
                        b_dht_last = tl.full([BV, BK], 0, tl.float32)
                        b_dht_last += tl.load(p_dht, mask=m_h & read_dht, other=0.0)
                        # Preserve the rounding of the original dh checkpoint.
                        b_dh = tl.where(load_dh, b_dh, b_dht_last.to(dh.dtype.element_ty))
                    b_dq = tl.dot(b_do, b_h.to(b_do.dtype), b_dq)
                    b_dw = tl.dot(b_dv.to(b_v_new.dtype), b_h.to(b_v_new.dtype), b_dw)
                    b_dk = tl.dot(b_v_new, b_dh.to(b_v_new.dtype), b_dk)
                else:
                    m_h = m_k[:, None] & m_v[None, :]
                    p_h = h + o_k[:, None] * V + o_v[None, :]
                    p_dh = dh + o_k[:, None] * V + o_v[None, :]
                    # [BK, BV] -> [BV, BK]
                    b_h = tl.load(p_h, mask=m_h & (i_hg >= 0), other=0.0)
                    b_dh = tl.load(p_dh, mask=m_h & load_dh, other=0.0)
                    if COMPACT_DH and USE_FINAL_STATE_GRADIENT:
                        p_dht = dht + o_k[:, None] * V + o_v[None, :]
                        b_dht_last = tl.full([BK, BV], 0, tl.float32)
                        b_dht_last += tl.load(p_dht, mask=m_h & read_dht, other=0.0)
                        # Preserve the rounding of the original dh checkpoint.
                        b_dh = tl.where(load_dh, b_dh, b_dht_last.to(dh.dtype.element_ty))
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
                    b_h = tl.load(p_h, mask=m_h & (i_hg >= 0), other=0.0)
                    b_dh = tl.load(p_dh, mask=m_h & load_dh, other=0.0)
                    if COMPACT_DH and USE_FINAL_STATE_GRADIENT:
                        p_dht = dht + o_v[:, None] * K + o_k[None, :]
                        b_dht_last = tl.full([BV, BK], 0, tl.float32)
                        b_dht_last += tl.load(p_dht, mask=m_h & read_dht, other=0.0)
                        # Preserve the rounding of the original dh checkpoint.
                        b_dh = tl.where(load_dh, b_dh, b_dht_last.to(dh.dtype.element_ty))
                    b_dgk += tl.sum(b_h.to(tl.float32) * b_dh.to(tl.float32), axis=0)
                else:
                    m_h = m_k[:, None] & m_v[None, :]
                    p_h = h + o_k[:, None] * V + o_v[None, :]
                    p_dh = dh + o_k[:, None] * V + o_v[None, :]
                    b_h = tl.load(p_h, mask=m_h & (i_hg >= 0), other=0.0)
                    b_dh = tl.load(p_dh, mask=m_h & load_dh, other=0.0)
                    if COMPACT_DH and USE_FINAL_STATE_GRADIENT:
                        p_dht = dht + o_k[:, None] * V + o_v[None, :]
                        b_dht_last = tl.full([BK, BV], 0, tl.float32)
                        b_dht_last += tl.load(p_dht, mask=m_h & read_dht, other=0.0)
                        # Preserve the rounding of the original dh checkpoint.
                        b_dh = tl.where(load_dh, b_dh, b_dht_last.to(dh.dtype.element_ty))
                    b_dgk += tl.sum(b_h.to(tl.float32) * b_dh.to(tl.float32), axis=1)

        p_q = q + o_t[:, None] * (H*K) + o_k[None, :]
        p_k = k + o_t[:, None] * (H*K) + o_k[None, :]
        p_g = g + o_t[:, None] * (HV*K) + o_k[None, :]
        p_gn = g + (min(T, i_t * BT + BT) - 1).to(tl.int64) * HV*K + o_k
        b_q = tl.load(p_q, mask=m_tk, other=0.0)
        b_k = tl.load(p_k, mask=m_tk, other=0.0)
        b_g = tl.load(p_g, mask=m_tk, other=0.0).to(tl.float32)
        b_gn = tl.load(p_gn, mask=m_k, other=0.0).to(tl.float32)

        b_gk_exp = exp2(b_g)
        b_dq = b_dq * b_gk_exp * scale
        p_dq = dq + o_t[:, None] * (HV*K) + o_k[None, :]
        tl.store(p_dq, b_dq.to(p_dq.dtype.element_ty), mask=m_tk)

        b_dg = b_q * b_dq
        b_dk = b_dk * tl.where(m_t[:, None], exp2(b_gn[None, :] - b_g), 0.0)
        b_kdk = b_k * b_dk
        b_dgk = b_dgk * exp2(b_gn) + tl.sum(b_kdk, axis=0)
        b_dg = b_dg - b_kdk + m_last[:, None] * b_dgk

        b_kg = b_k * b_gk_exp
        b_db -= tl.sum(b_dkgb * b_kg, 1)
        b_dg = b_dg - b_kg * b_dkgb * b_beta[:, None]
        p_dg = dg + o_t[:, None] * (HV*K) + o_k[None, :]
        tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), mask=m_tk)

        b_dk = b_dk - b_dkgb * (b_gk_exp * b_beta[:, None])
        p_dk = dk + o_t[:, None] * (HV*K) + o_k[None, :]
        tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), mask=m_tk)

    p_db = db + o_t * HV
    tl.store(p_db, b_db.to(p_db.dtype.element_ty), mask=m_t)


@triton.heuristics({
    'USE_QK_L2NORM': lambda args: args['q_rstd'] is not None,
    'USE_GATE': lambda args: args['g_org'] is not None,
    'USE_A': lambda args: args['A_log'] is not None,
    'USE_BIAS': lambda args: args['dt_bias'] is not None,
    'USE_FINAL_STATE_GRADIENT': lambda args: args['dht'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=2, **maxnreg_kwargs)
        for num_warps in BWD_SAFE_NUM_WARPS
    ],
    key=['H', 'HV', 'BT', 'STATE_V_FIRST', 'K', 'V', 'USE_GATE', 'USE_QK_L2NORM'],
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
    db,
    dg,
    dA,
    dbias,
    scale,
    lower_bound,
    cu_seqlens,
    chunk_indices,
    dht,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    GATE_SHIFT: tl.constexpr,
    USE_QK_L2NORM: tl.constexpr,
    USE_GATE: tl.constexpr,
    USE_A: tl.constexpr,
    USE_BIAS: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
    COMPACT_H: tl.constexpr = False,
    H_CHUNKS: tl.constexpr = 0,
    HAS_INITIAL_STATE: tl.constexpr = False,
    COMPACT_DH: tl.constexpr = False,
    USE_FINAL_STATE_GRADIENT: tl.constexpr = False,
):
    """Fuse WY ``dq/dk/dv/dg/db``, safe-gate ``bwd_intra``, reverse gate cumsum, and optional ``l2norm_bwd``."""
    i_bh, i_t = unflatten_program_id(B * HV)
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
                    tl.store(dA + i_tg * HV + i_hv, 0.0)
                if USE_BIAS:
                    tl.store(dbias + (i_tg * HV + i_hv) * K + o_k, tl.zeros([BK], dtype=tl.float32), mask=m_k)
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
                tl.store(dA + i_tg * HV + i_hv, 0.0)
            if USE_BIAS:
                tl.store(dbias + (i_tg * HV + i_hv) * K + o_k, tl.zeros([BK], dtype=tl.float32), mask=m_k)
        return
    i_tc1 = i_tc0 + BC
    i_tc2 = i_tc0 + 2 * BC
    i_tc3 = i_tc0 + 3 * BC

    o_j = tl.arange(0, 2 * BC)
    o_c01 = i_tc0 + o_j
    o_c23 = i_tc2 + o_j
    m_tc01 = o_c01 < T
    m_tc23 = o_c23 < T
    last_idx = min(T, i_tc0 + BT) - 1
    m_last01 = o_c01 == last_idx
    m_last23 = o_c23 == last_idx

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    v += (bos * HV + i_hv) * V
    v_new += (bos * HV + i_hv) * V
    g += (bos * HV + i_hv) * K
    beta += bos * HV + i_hv
    A += (bos * HV + i_hv) * BT
    i_hg = i_tg
    if COMPACT_H:
        i_hg = compact_chunk_state_index(bos, i_t, i_n, H_CHUNKS, BT, HAS_INITIAL_STATE)
    h += (tl.maximum(i_hg, 0) * HV + i_hv).to(tl.int64) * K*V
    do += (bos * HV + i_hv) * V
    load_dh = True
    if COMPACT_DH:
        i_dhg = compact_chunk_state_gradient_index(bos, eos, i_t, BT)
        load_dh = i_dhg >= 0
        dh += (tl.maximum(i_dhg, 0) * HV + i_hv).to(tl.int64) * K*V
        if USE_FINAL_STATE_GRADIENT:
            read_dht = i_t == tl.cdiv(T, BT) - 1
            dht += (i_n.to(tl.int64) * HV + i_hv) * K*V
    else:
        dh += (i_tg * HV + i_hv) * K*V
    dv += (bos * HV + i_hv) * V
    dv2 += (bos * HV + i_hv) * V
    dq += (bos * HV + i_hv) * K
    dk += (bos * HV + i_hv) * K
    dg += (bos * HV + i_hv) * K
    db += bos * HV + i_hv
    if USE_GATE:
        g_org += (bos * HV + i_hv) * K
    if USE_QK_L2NORM:
        q_rstd += bos * H + i_h
        k_rstd += bos * H + i_h

    b_b01 = tl.load(beta + o_c01 * HV, mask=m_tc01, other=0.0).to(tl.float32)
    b_b23 = tl.load(beta + o_c23 * HV, mask=m_tc23, other=0.0).to(tl.float32)

    m_lo = o_j < BC
    m_hi = o_j >= BC
    m_Aqk01 = (o_j[:, None] >= o_j[None, :]) & (m_tc01[:, None] & m_tc01[None, :])
    m_Akk01 = (o_j[:, None] > o_j[None, :]) & (m_tc01[:, None] & m_tc01[None, :])
    m_Aqk23 = (o_j[:, None] >= o_j[None, :]) & (m_tc23[:, None] & m_tc23[None, :])
    m_Akk23 = (o_j[:, None] > o_j[None, :]) & (m_tc23[:, None] & m_tc23[None, :])
    m_Aqk_diag = (m_lo[:, None] == m_lo[None, :]) & (o_j[:, None] >= o_j[None, :])
    m_Akk_diag = (m_lo[:, None] == m_lo[None, :]) & (o_j[:, None] > o_j[None, :])
    m_sub = m_hi[:, None] & m_lo[None, :]

    b_A01 = tl.load(A + o_c01[:, None] * (HV * BT) + o_j[None, :], mask=m_tc01[:, None], other=0.0)
    b_A01 = tl.trans(tl.where(m_Aqk01, b_A01, 0.0)).to(dv.dtype.element_ty)

    o_v = tl.arange(0, BV)
    m_v = o_v < V
    m_cv01 = m_tc01[:, None] & m_v[None, :]
    m_cv23 = m_tc23[:, None] & m_v[None, :]
    b_v01 = tl.load(v + o_c01[:, None] * (HV * V) + o_v[None, :], mask=m_cv01, other=0.0)
    b_v_new01 = tl.load(v_new + o_c01[:, None] * (HV * V) + o_v[None, :], mask=m_cv01, other=0.0)
    b_do01 = tl.load(do + o_c01[:, None] * (HV * V) + o_v[None, :], mask=m_cv01, other=0.0)
    b_dv01 = tl.load(dv + o_c01[:, None] * (HV * V) + o_v[None, :], mask=m_cv01, other=0.0)

    b_v23 = tl.load(v + o_c23[:, None] * (HV * V) + o_v[None, :], mask=m_cv23, other=0.0)
    b_v_new23 = tl.load(v_new + o_c23[:, None] * (HV * V) + o_v[None, :], mask=m_cv23, other=0.0)
    b_do23 = tl.load(do + o_c23[:, None] * (HV * V) + o_v[None, :], mask=m_cv23, other=0.0)
    b_dv23 = tl.load(dv + o_c23[:, None] * (HV * V) + o_v[None, :], mask=m_cv23, other=0.0)

    if i_tc2 < T:
        b_A20 = tl.load(A + o_c23[:, None] * (HV * BT) + o_j[None, :], mask=m_tc23[:, None], other=0.0)
        b_A20 = tl.trans(tl.where(m_tc23[:, None] & m_tc01[None, :], b_A20, 0.0)).to(dv.dtype.element_ty)
        b_A23 = tl.load(A + o_c23[:, None] * (HV * BT) + (2 * BC + o_j)[None, :], mask=m_tc23[:, None], other=0.0)
        b_A23 = tl.trans(tl.where(m_Aqk23, b_A23, 0.0)).to(dv.dtype.element_ty)
        b_dvb01 = tl.dot(b_A01, b_dv01, tl.dot(b_A20, b_dv23))
        b_dvb23 = tl.dot(b_A23, b_dv23)
    else:
        b_dvb01 = tl.dot(b_A01, b_dv01)
        b_dvb23 = tl.zeros([2 * BC, BV], dtype=tl.float32)

    tl.store(
        dv2 + o_c01[:, None] * (HV * V) + o_v[None, :],
        (b_dvb01 * b_b01[:, None]).to(dv2.dtype.element_ty),
        mask=m_cv01,
    )
    tl.store(
        dv2 + o_c23[:, None] * (HV * V) + o_v[None, :],
        (b_dvb23 * b_b23[:, None]).to(dv2.dtype.element_ty),
        mask=m_cv23,
    )
    b_db01 = tl.sum(b_dvb01 * b_v01, axis=1)
    b_db23 = tl.sum(b_dvb23 * b_v23, axis=1)
    b_dvb01 = b_dvb01.to(b_v_new01.dtype)
    b_dvb23 = b_dvb23.to(b_v_new23.dtype)

    b_v_new01_t = tl.trans(b_v_new01)
    b_dAkk01 = tl.where(m_Akk01, -tl.dot(b_dvb01, b_v_new01_t), 0.0)
    b_dAqk01 = tl.where(m_Aqk01, tl.dot(b_do01, b_v_new01_t) * scale, 0.0)
    b_v_new23_t = tl.trans(b_v_new23)
    b_dAkk23 = tl.where(m_Akk23, -tl.dot(b_dvb23, b_v_new23_t), 0.0)
    b_dAqk23 = tl.where(m_Aqk23, tl.dot(b_do23, b_v_new23_t) * scale, 0.0)
    b_dAkk20 = -tl.dot(b_dvb23, b_v_new01_t)
    b_dAqk20 = tl.dot(b_do23, b_v_new01_t) * scale

    m_ck01 = m_tc01[:, None] & m_k[None, :]
    m_ck23 = m_tc23[:, None] & m_k[None, :]
    if STATE_V_FIRST:
        m_h = m_v[:, None] & m_k[None, :]
        b_h = tl.load(h + o_v[:, None] * K + o_k[None, :], mask=m_h & (i_hg >= 0), other=0.0)
        b_dh = tl.load(dh + o_v[:, None] * K + o_k[None, :], mask=m_h & load_dh, other=0.0)
        if COMPACT_DH and USE_FINAL_STATE_GRADIENT:
            p_dht = dht + o_v[:, None] * K + o_k[None, :]
            b_dht_last = tl.full([BV, BK], 0, tl.float32)
            b_dht_last += tl.load(p_dht, mask=m_h & read_dht, other=0.0)
            # Preserve the rounding of the original dh checkpoint.
            b_dh = tl.where(load_dh, b_dh, b_dht_last.to(dh.dtype.element_ty))
        b_dq01 = tl.dot(b_do01, b_h.to(b_do01.dtype))
        b_dkgb01 = tl.dot(b_dvb01, b_h.to(b_v_new01.dtype))
        b_dk01 = tl.dot(b_v_new01, b_dh.to(b_v_new01.dtype))
        b_dq23 = tl.dot(b_do23, b_h.to(b_do23.dtype))
        b_dkgb23 = tl.dot(b_dvb23, b_h.to(b_v_new23.dtype))
        b_dk23 = tl.dot(b_v_new23, b_dh.to(b_v_new23.dtype))
        b_dgk = tl.sum(b_h.to(tl.float32) * b_dh.to(tl.float32), axis=0)
    else:
        m_h = m_k[:, None] & m_v[None, :]
        b_h = tl.load(h + o_k[:, None] * V + o_v[None, :], mask=m_h & (i_hg >= 0), other=0.0)
        b_dh = tl.load(dh + o_k[:, None] * V + o_v[None, :], mask=m_h & load_dh, other=0.0)
        if COMPACT_DH and USE_FINAL_STATE_GRADIENT:
            p_dht = dht + o_k[:, None] * V + o_v[None, :]
            b_dht_last = tl.full([BK, BV], 0, tl.float32)
            b_dht_last += tl.load(p_dht, mask=m_h & read_dht, other=0.0)
            # Preserve the rounding of the original dh checkpoint.
            b_dh = tl.where(load_dh, b_dh, b_dht_last.to(dh.dtype.element_ty))
        b_ht = tl.trans(b_h)
        b_dht = tl.trans(b_dh)
        b_dq01 = tl.dot(b_do01, b_ht.to(b_do01.dtype))
        b_dkgb01 = tl.dot(b_dvb01, b_ht.to(b_v_new01.dtype))
        b_dk01 = tl.dot(b_v_new01, b_dht.to(b_v_new01.dtype))
        b_dq23 = tl.dot(b_do23, b_ht.to(b_do23.dtype))
        b_dkgb23 = tl.dot(b_dvb23, b_ht.to(b_v_new23.dtype))
        b_dk23 = tl.dot(b_v_new23, b_dht.to(b_v_new23.dtype))
        b_dgk = tl.sum(b_h.to(tl.float32) * b_dh.to(tl.float32), axis=1)

    b_q01 = tl.load(q + o_c01[:, None] * (H * K) + o_k[None, :], mask=m_ck01, other=0.0)
    b_k01 = tl.load(k + o_c01[:, None] * (H * K) + o_k[None, :], mask=m_ck01, other=0.0)
    b_g01 = tl.load(g + o_c01[:, None] * (HV * K) + o_k[None, :], mask=m_ck01, other=0.0).to(tl.float32)
    b_q23 = tl.load(q + o_c23[:, None] * (H * K) + o_k[None, :], mask=m_ck23, other=0.0)
    b_k23 = tl.load(k + o_c23[:, None] * (H * K) + o_k[None, :], mask=m_ck23, other=0.0)
    b_g23 = tl.load(g + o_c23[:, None] * (HV * K) + o_k[None, :], mask=m_ck23, other=0.0).to(tl.float32)
    b_gn = tl.load(g + last_idx * HV * K + o_k, mask=m_k, other=0.0).to(tl.float32)

    b_gk01_exp = tl.where(m_tc01[:, None], exp2(b_g01), 0.0)
    b_gk23_exp = tl.where(m_tc23[:, None], exp2(b_g23), 0.0)
    b_dq01_inter = b_dq01 * b_gk01_exp * scale
    b_dq23_inter = b_dq23 * b_gk23_exp * scale
    b_dg01_inter = b_q01 * b_dq01_inter
    b_dg23_inter = b_q23 * b_dq23_inter
    b_dk01_inter = b_dk01 * tl.where(m_tc01[:, None], exp2(tl.where(m_tc01[:, None], b_gn[None, :] - b_g01, 0.0)), 0.0)
    b_dk23_inter = b_dk23 * tl.where(m_tc23[:, None], exp2(tl.where(m_tc23[:, None], b_gn[None, :] - b_g23, 0.0)), 0.0)
    b_kdk01 = b_k01 * b_dk01_inter
    b_kdk23 = b_k23 * b_dk23_inter
    b_dgk = b_dgk * exp2(b_gn) + tl.sum(b_kdk01, axis=0) + tl.sum(b_kdk23, axis=0)
    b_dg01_inter = b_dg01_inter - b_kdk01 + m_last01[:, None] * b_dgk
    b_dg23_inter = b_dg23_inter - b_kdk23 + m_last23[:, None] * b_dgk

    b_kg01 = b_k01 * b_gk01_exp
    b_kg23 = b_k23 * b_gk23_exp
    b_db01 -= tl.sum(b_dkgb01 * b_kg01, axis=1)
    b_db23 -= tl.sum(b_dkgb23 * b_kg23, axis=1)
    b_dg01_inter = b_dg01_inter - b_kg01 * b_dkgb01 * b_b01[:, None]
    b_dg23_inter = b_dg23_inter - b_kg23 * b_dkgb23 * b_b23[:, None]
    b_dk01_inter = b_dk01_inter - b_dkgb01 * (b_gk01_exp * b_b01[:, None])
    b_dk23_inter = b_dk23_inter - b_dkgb23 * (b_gk23_exp * b_b23[:, None])

    # intra backward on two [32, 32] halves (diagonal 16x16 blocks use fixed shift; L1/L2 use boundary anchors)
    b_gn0 = tl.sum(tl.where((o_j == 0)[:, None], b_g01, 0.0), axis=0)[None, :]
    b_gn1 = tl.sum(tl.where((o_j == BC)[:, None], b_g01, 0.0), axis=0)[None, :]
    b_gm01 = tl.where(m_tc01[:, None], b_g01 - (tl.where(m_lo[:, None], b_gn0, b_gn1) - 0.5 * (BC - 1) * GATE_SHIFT), 0.0)
    b_gq01 = tl.where(m_tc01[:, None], exp2(b_gm01), 0.0)
    b_gk01 = tl.where(m_tc01[:, None], exp2(-b_gm01), 0.0)
    b_kg01_diag = b_k01 * b_gk01
    b_dAqk01_diag = tl.where(m_Aqk_diag, b_dAqk01, 0.0)
    b_dAkk01_diag = tl.where(m_Akk_diag, b_dAkk01, 0.0)
    b_dq01_intra = tl.dot(b_dAqk01_diag, b_kg01_diag, input_precision=SAFE_GATE_DOT_PRECISION) * b_gq01
    b_dk01_intra = tl.dot(b_dAkk01_diag, b_kg01_diag, input_precision=SAFE_GATE_DOT_PRECISION) * b_gq01
    b_dkt01 = tl.dot(tl.trans(b_dAqk01_diag), b_q01 * b_gq01, input_precision=SAFE_GATE_DOT_PRECISION)
    b_dkt01 = tl.dot(
        tl.trans(b_dAkk01_diag),
        b_k01 * b_b01[:, None] * b_gq01,
        acc=b_dkt01,
        input_precision=SAFE_GATE_DOT_PRECISION,
    ) * b_gk01

    if i_tc1 < T:
        m_q10 = m_tc01 & m_hi
        m_k10 = m_tc01 & m_lo
        b_gqn10 = tl.where(m_q10[:, None], exp2(tl.where(m_q10[:, None], b_g01 - b_gn1, 0.0)), 0.0)
        b_gkn10 = tl.where(m_k10[:, None], exp2(tl.where(m_k10[:, None], b_gn1 - b_g01, 0.0)), 0.0)
        b_kg10 = b_k01 * b_gkn10
        b_dAqk10 = tl.where(m_sub, b_dAqk01, 0.0)
        b_dAkk10 = tl.where(m_sub, b_dAkk01, 0.0)
        b_dq01_intra += tl.dot(b_dAqk10, b_kg10) * b_gqn10
        b_dk01_intra += tl.dot(b_dAkk10, b_kg10) * b_gqn10
        b_dkt01 += tl.dot(
            tl.trans(b_dAkk10),
            b_k01 * b_b01[:, None] * b_gqn10,
            tl.dot(tl.trans(b_dAqk10), b_q01 * b_gqn10),
        ) * b_gkn10

    b_dq23_intra = tl.zeros([2 * BC, BK], dtype=tl.float32)
    b_dk23_intra = tl.zeros([2 * BC, BK], dtype=tl.float32)
    b_dkt23 = tl.zeros([2 * BC, BK], dtype=tl.float32)
    if i_tc2 < T:
        b_gn2 = tl.sum(tl.where((o_j == 0)[:, None], b_g23, 0.0), axis=0)[None, :]
        b_gn3 = tl.sum(tl.where((o_j == BC)[:, None], b_g23, 0.0), axis=0)[None, :]
        b_gm23 = tl.where(m_tc23[:, None], b_g23 - (tl.where(m_lo[:, None], b_gn2, b_gn3) - 0.5 * (BC - 1) * GATE_SHIFT), 0.0)
        b_gq23 = tl.where(m_tc23[:, None], exp2(b_gm23), 0.0)
        b_gk23 = tl.where(m_tc23[:, None], exp2(-b_gm23), 0.0)
        b_kg23_diag = b_k23 * b_gk23
        b_dAqk23_diag = tl.where(m_Aqk_diag, b_dAqk23, 0.0)
        b_dAkk23_diag = tl.where(m_Akk_diag, b_dAkk23, 0.0)
        b_dq23_intra = tl.dot(b_dAqk23_diag, b_kg23_diag, input_precision=SAFE_GATE_DOT_PRECISION) * b_gq23
        b_dk23_intra = tl.dot(b_dAkk23_diag, b_kg23_diag, input_precision=SAFE_GATE_DOT_PRECISION) * b_gq23
        b_dkt23 = tl.dot(tl.trans(b_dAqk23_diag), b_q23 * b_gq23, input_precision=SAFE_GATE_DOT_PRECISION)
        b_dkt23 = tl.dot(
            tl.trans(b_dAkk23_diag),
            b_k23 * b_b23[:, None] * b_gq23,
            acc=b_dkt23,
            input_precision=SAFE_GATE_DOT_PRECISION,
        ) * b_gk23

        if i_tc3 < T:
            m_q32 = m_tc23 & m_hi
            m_k32 = m_tc23 & m_lo
            b_gqn32 = tl.where(m_q32[:, None], exp2(tl.where(m_q32[:, None], b_g23 - b_gn3, 0.0)), 0.0)
            b_gkn32 = tl.where(m_k32[:, None], exp2(tl.where(m_k32[:, None], b_gn3 - b_g23, 0.0)), 0.0)
            b_kg32 = b_k23 * b_gkn32
            b_dAqk32 = tl.where(m_sub, b_dAqk23, 0.0)
            b_dAkk32 = tl.where(m_sub, b_dAkk23, 0.0)
            b_dq23_intra += tl.dot(b_dAqk32, b_kg32) * b_gqn32
            b_dk23_intra += tl.dot(b_dAkk32, b_kg32) * b_gqn32
            b_dkt23 += tl.dot(
                tl.trans(b_dAkk32),
                b_k23 * b_b23[:, None] * b_gqn32,
                tl.dot(tl.trans(b_dAqk32), b_q23 * b_gqn32),
            ) * b_gkn32

        b_gqn20 = tl.where(m_tc23[:, None], exp2(tl.where(m_tc23[:, None], b_g23 - b_gn2, 0.0)), 0.0)
        b_gkn20 = exp2(b_gn2 - b_g01)
        b_kg20 = b_k01 * b_gkn20
        b_dq23_intra += tl.dot(b_dAqk20, b_kg20) * b_gqn20
        b_dk23_intra += tl.dot(b_dAkk20, b_kg20) * b_gqn20
        b_dkt01 += tl.dot(
            tl.trans(b_dAkk20),
            b_k23 * b_b23[:, None] * b_gqn20,
            tl.dot(tl.trans(b_dAqk20), b_q23 * b_gqn20),
        ) * b_gkn20

    b_db01 += tl.sum(b_dk01_intra * b_k01, axis=1)
    b_db23 += tl.sum(b_dk23_intra * b_k23, axis=1)
    b_dk01_intra *= b_b01[:, None]
    b_dk23_intra *= b_b23[:, None]

    b_dg01 = b_dg01_inter + b_q01 * b_dq01_intra + (b_dk01_intra - b_dkt01) * b_k01
    b_dg23 = b_dg23_inter + b_q23 * b_dq23_intra + (b_dk23_intra - b_dkt23) * b_k23
    b_dq01 = b_dq01_inter + b_dq01_intra
    b_dq23 = b_dq23_inter + b_dq23_intra
    b_dk01 = b_dk01_inter + b_dk01_intra + b_dkt01
    b_dk23 = b_dk23_inter + b_dk23_intra + b_dkt23

    if USE_QK_L2NORM:
        b_q_rstd01 = tl.load(q_rstd + o_c01 * H, mask=m_tc01, other=0.0).to(tl.float32)
        b_k_rstd01 = tl.load(k_rstd + o_c01 * H, mask=m_tc01, other=0.0).to(tl.float32)
        b_q01 = b_q01.to(tl.float32)
        b_k01 = b_k01.to(tl.float32)
        b_dq01 = (b_dq01 - tl.sum(b_dq01 * b_q01, axis=1)[:, None] * b_q01) * b_q_rstd01[:, None]
        b_dk01 = (b_dk01 - tl.sum(b_dk01 * b_k01, axis=1)[:, None] * b_k01) * b_k_rstd01[:, None]

        b_q_rstd23 = tl.load(q_rstd + o_c23 * H, mask=m_tc23, other=0.0).to(tl.float32)
        b_k_rstd23 = tl.load(k_rstd + o_c23 * H, mask=m_tc23, other=0.0).to(tl.float32)
        b_q23 = b_q23.to(tl.float32)
        b_k23 = b_k23.to(tl.float32)
        b_dq23 = (b_dq23 - tl.sum(b_dq23 * b_q23, axis=1)[:, None] * b_q23) * b_q_rstd23[:, None]
        b_dk23 = (b_dk23 - tl.sum(b_dk23 * b_k23, axis=1)[:, None] * b_k23) * b_k_rstd23[:, None]

    tl.store(dq + o_c01[:, None] * (HV * K) + o_k[None, :], b_dq01.to(dq.dtype.element_ty), mask=m_ck01)
    tl.store(dq + o_c23[:, None] * (HV * K) + o_k[None, :], b_dq23.to(dq.dtype.element_ty), mask=m_ck23)
    tl.store(dk + o_c01[:, None] * (HV * K) + o_k[None, :], b_dk01.to(dk.dtype.element_ty), mask=m_ck01)
    tl.store(dk + o_c23[:, None] * (HV * K) + o_k[None, :], b_dk23.to(dk.dtype.element_ty), mask=m_ck23)
    tl.store(db + o_c01 * HV, b_db01.to(db.dtype.element_ty), mask=m_tc01)
    tl.store(db + o_c23 * HV, b_db23.to(db.dtype.element_ty), mask=m_tc23)

    b_dyg23 = tl.where(m_ck23, tl.cumsum(tl.where(m_ck23, b_dg23, 0.0), axis=0, reverse=True), 0.0)
    b_dyg23_first = tl.sum(tl.where((o_j == 0)[:, None], b_dyg23, 0.0), axis=0)[None, :]
    b_dyg01 = tl.where(m_ck01, tl.cumsum(tl.where(m_ck01, b_dg01, 0.0), axis=0, reverse=True) + b_dyg23_first, 0.0)

    if USE_GATE:
        b_g_org01 = tl.load(g_org + o_c01[:, None] * (HV * K) + o_k[None, :], mask=m_ck01, other=0.0).to(tl.float32)
        b_g_org23 = tl.load(g_org + o_c23[:, None] * (HV * K) + o_k[None, :], mask=m_ck23, other=0.0).to(tl.float32)
        if USE_BIAS:
            b_bias = tl.load(dt_bias + i_hv * K + o_k, mask=m_k, other=0.0).to(tl.float32)
            b_g_org01 = b_g_org01 + b_bias[None, :]
            b_g_org23 = b_g_org23 + b_bias[None, :]
        b_A = exp(tl.load(A_log + i_hv).to(tl.float32)) if USE_A else 1.0
        # avoid cancellation in 1 - sigmoid(z) when the bounded gate saturates
        b_r01 = tl.exp(-tl.abs(b_A * b_g_org01))
        b_inv01 = 1.0 / (1.0 + b_r01)
        b_dg01 = b_dyg01 * (lower_bound * b_r01 * b_inv01 * b_inv01) * b_A
        b_r23 = tl.exp(-tl.abs(b_A * b_g_org23))
        b_inv23 = 1.0 / (1.0 + b_r23)
        b_dg23 = b_dyg23 * (lower_bound * b_r23 * b_inv23 * b_inv23) * b_A
        if USE_A:
            b_dA = tl.sum(tl.where(m_ck01, b_dg01 * b_g_org01, 0.0)) + tl.sum(tl.where(m_ck23, b_dg23 * b_g_org23, 0.0))
            tl.store(dA + i_tg * HV + i_hv, b_dA)
        if USE_BIAS:
            b_dbias = tl.sum(tl.where(m_ck01, b_dg01, 0.0), axis=0) + tl.sum(tl.where(m_ck23, b_dg23, 0.0), axis=0)
            tl.store(dbias + (i_tg * HV + i_hv) * K + o_k, b_dbias, mask=m_k)
        tl.store(dg + o_c01[:, None] * (HV * K) + o_k[None, :], b_dg01.to(dg.dtype.element_ty), mask=m_ck01)
        tl.store(dg + o_c23[:, None] * (HV * K) + o_k[None, :], b_dg23.to(dg.dtype.element_ty), mask=m_ck23)
    else:
        tl.store(dg + o_c01[:, None] * (HV * K) + o_k[None, :], b_dyg01.to(dg.dtype.element_ty), mask=m_ck01)
        tl.store(dg + o_c23[:, None] * (HV * K) + o_k[None, :], b_dyg23.to(dg.dtype.element_ty), mask=m_ck23)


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
    p_A = A + o_A[:, None] + o_t[None, :] * (HV*BT)

    b_b = tl.load(p_b, mask=m_t, other=0.0)
    b_db = tl.zeros([BT], dtype=tl.float32)
    b_A = tl.load(p_A, mask=m_AT, other=0.0)
    b_dA = tl.zeros([BT, BT], dtype=tl.float32)

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = m_t[:, None] & (o_k[None, :] < K)
        p_k = k + o_t[:, None] * (H*K) + o_k[None, :]
        p_dk = dk + o_t[:, None] * (HV*K) + o_k[None, :]
        p_dk2 = dk2 + o_t[:, None] * (HV*K) + o_k[None, :]
        p_dw = dw + o_t[:, None] * (HV*K) + o_k[None, :]
        p_dg = dg + o_t[:, None] * (HV*K) + o_k[None, :]
        p_dg2 = dg2 + o_t[:, None] * (HV*K) + o_k[None, :]

        # [BT, BK]
        b_k = tl.load(p_k, mask=m_k, other=0.0)
        p_gk = gk + o_t[:, None] * (HV*K) + o_k[None, :]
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
        p_v = v + o_t[:, None] * (HV*V) + o_v[None, :]
        p_dv = dv + o_t[:, None] * (HV*V) + o_v[None, :]
        p_du = du + o_t[:, None] * (HV*V) + o_v[None, :]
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
    p_dA = dA + o_t[:, None] * (HV*BT) + o_A[None, :]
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
    compact_h: bool = False,
    compact_dh: bool = False,
    dht: torch.Tensor | None = None,
    last_sequence_idx: torch.Tensor | None = None,
):
    B, T, H, K, HV, V = *k.shape, v.shape[2], v.shape[-1]
    BT = chunk_size

    if compact_h or compact_dh:
        assert cu_seqlens is not None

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
    else:
        dq = g.new_empty(B, T, HV, K, dtype=torch.float)
        dk = g.new_empty(B, T, HV, K, dtype=torch.float)
        dv2 = torch.empty_like(v)
        dg = torch.empty_like(g, dtype=torch.float)
        db = torch.empty_like(beta, dtype=torch.float)
        dA = torch.empty_like(A, dtype=torch.float)

    grid = (NT, B * HV)
    chunk_kda_bwd_kernel_wy_dqkg[grid](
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
        dht=dht,
        last_sequence_idx=last_sequence_idx,
        scale=scale,
        T=T,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BT=BT,
        STATE_V_FIRST=state_v_first,
        USE_GRAPH=use_graph,
        COMPACT_H=compact_h,
        H_CHUNKS=T // BT if compact_h else 0,
        HAS_INITIAL_STATE=compact_h and h.shape[1] > T // BT,
        COMPACT_DH=compact_dh,
        USE_FINAL_STATE_GRADIENT=compact_dh and dht is not None,
        USE_LAST_FINAL_STATE_GRADIENT=compact_dh and last_sequence_idx is not None,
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
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 64,
    use_graph: bool = False,
    output_dtype: torch.dtype | None = None,
    compact_h: bool = False,
    compact_dh: bool = False,
    dht: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    B, T, H, K = k.shape
    HV, V = v.shape[2], v.shape[-1]
    BT = chunk_size
    assert BT == 64 and K <= 64 and V <= 64
    assert g_org is None or lower_bound is not None
    if compact_h or compact_dh:
        assert cu_seqlens is not None
    if scale is None:
        scale = K ** -0.5
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    dq_dtype = torch.float32 if (HV > H or output_dtype is None) else output_dtype
    dg_dtype = g_org.dtype if g_org is not None else torch.float32
    if use_graph:
        dq = get_static_buffer("wy_safe_dq", (B, T, HV, K), dq_dtype, q.device, zero=True)
        dk = get_static_buffer("wy_safe_dk", (B, T, HV, K), dq_dtype, k.device, zero=True)
        dv2 = get_static_buffer("wy_safe_dv2", tuple(v.shape), v.dtype, v.device, zero=True)
        db = beta.new_zeros(beta.shape, dtype=torch.float32)
        dg = torch.zeros_like(g_org if g_org is not None else g, dtype=dg_dtype)
    else:
        dq = q.new_empty(B, T, HV, K, dtype=dq_dtype)
        dk = k.new_empty(B, T, HV, K, dtype=dq_dtype)
        dv2 = torch.empty_like(v)
        db = beta.new_empty(beta.shape, dtype=torch.float32)
        dg = torch.empty_like(g_org if g_org is not None else g, dtype=dg_dtype)

    if NT > 0:
        dA = g.new_empty(B * NT, HV, dtype=torch.float32) if (g_org is not None and A_log is not None) else None
        dbias = g.new_empty(B * NT, HV * K, dtype=torch.float32) if (g_org is not None and dt_bias is not None) else None
        chunk_kda_bwd_kernel_wy_dqkg_intra_safe[(B * HV * NT,)](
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
            db=db,
            dg=dg,
            dA=dA,
            dbias=dbias,
            scale=scale,
            lower_bound=lower_bound,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            dht=dht,
            T=T,
            B=B,
            H=H,
            HV=HV,
            K=K,
            V=V,
            BT=BT,
            GATE_SHIFT=2.0 * RCP_LN2,
            STATE_V_FIRST=state_v_first,
            USE_GRAPH=use_graph,
            COMPACT_H=compact_h,
            H_CHUNKS=T // BT if compact_h else 0,
            HAS_INITIAL_STATE=compact_h and h.shape[1] > T // BT,
            COMPACT_DH=compact_dh,
            USE_FINAL_STATE_GRADIENT=compact_dh and dht is not None,
        )
        if dA is not None:
            dA = dA.sum(0).view_as(A_log).type_as(A_log)
        if dbias is not None:
            dbias = dbias.sum(0).view_as(dt_bias).to(dt_bias)
    else:
        dA = torch.zeros_like(A_log) if (g_org is not None and A_log is not None) else None
        dbias = torch.zeros_like(dt_bias) if (g_org is not None and dt_bias is not None) else None

    if HV > H:
        dq = dq.view(B, T, H, HV // H, K).sum(dim=3)
        dk = dk.view(B, T, H, HV // H, K).sum(dim=3)
        if output_dtype is not None:
            dq = dq.to(output_dtype)
            dk = dk.to(output_dtype)
    return dq, dk, dv2, db, dg, dA, dbias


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
    dk = dk2
    dg = dg2
    return dk, dv, db, dg, dA
