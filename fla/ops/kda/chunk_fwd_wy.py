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
from fla.ops.utils.op import exp, exp2, unflatten_program_id
from fla.ops.utils.solve_tril import recursive_doubling_16x16
from fla.utils import (
    IS_AMD_RDNA4,
    IS_BF16X3_SUPPORTED,
    IS_NVIDIA_HOPPER,
    autotune_cache_kwargs,
    check_shared_mem,
    maxnreg_kwargs,
)

# TF32 rounding makes safe-gate gradient error grow with context length; bf16x3 reduces it and runs faster than TF32.
SAFE_GATE_DOT_PRECISION = tl.constexpr('bf16x3' if IS_BF16X3_SUPPORTED else 'ieee')
BKV_LIST = [64, 128] if check_shared_mem('ampere') else [64]


def _prune_fwd_wy_configs(configs, named_args, **kwargs):
    args = {**(named_args or {}), **kwargs}
    max_bk = max(64, triton.next_power_of_2(args['K']))
    max_bv = max(64, triton.next_power_of_2(args['V']))
    return [
        c for c in configs
        if c.kwargs.get('BK', 64) <= max_bk and c.kwargs.get('BV', 64) <= max_bv
    ]


@triton.heuristics({
    'STORE_QG': lambda args: args['qg'] is not None,
    'STORE_KG': lambda args: args['kg'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({'BK': BK, 'BV': BV}, num_warps=num_warps, num_stages=num_stages)
        for BK in BKV_LIST
        for BV in BKV_LIST
        for num_warps in [2, 4, 8]
        for num_stages in ([1] if IS_AMD_RDNA4 else [2, 3])
        if num_warps >= 4 or (BK == 64 and BV == 64)
    ],
    key=['H', 'HV', 'K', 'V', 'BT', 'STORE_QG', 'IS_VARLEN'],
    prune_configs_by={'early_config_prune': _prune_fwd_wy_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_kda_fwd_kernel_wy(
    q,
    k,
    qg,
    kg,
    v,
    beta,
    w,
    u,
    A,
    gk,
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
    STORE_QG: tl.constexpr,
    STORE_KG: tl.constexpr,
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
    u += (bos * HV + i_hv) * V
    w += (bos * HV + i_hv) * K
    gk += (bos * HV + i_hv) * K
    beta += bos * HV + i_hv
    A += (bos * HV + i_hv) * BT
    if STORE_QG:
        q += (bos * H + i_h) * K
        qg += (bos * HV + i_hv) * K
    if STORE_KG:
        kg += (bos * HV + i_hv) * K

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    p_b = beta + o_t * HV
    b_b = tl.load(p_b, mask=m_t, other=0.0)

    o_A = tl.arange(0, BT)
    m_A = m_t[:, None] & (o_A[None, :] < BT)
    p_A = A + o_t[:, None] * (HV*BT) + o_A[None, :]
    b_A = tl.load(p_A, mask=m_A, other=0.0)

    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = m_t[:, None] & (o_v[None, :] < V)
        p_v = v + o_t[:, None] * (HV*V) + o_v[None, :]
        p_u = u + o_t[:, None] * (HV*V) + o_v[None, :]
        b_v = tl.load(p_v, mask=m_v, other=0.0)
        b_vb = (b_v * b_b[:, None]).to(b_v.dtype)
        b_u = tl.dot(b_A, b_vb)
        tl.store(p_u, b_u.to(p_u.dtype.element_ty), mask=m_v)

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        m_tk = m_t[:, None] & m_k[None, :]
        p_w = w + o_t[:, None] * (HV*K) + o_k[None, :]
        p_k = k + o_t[:, None] * (H*K) + o_k[None, :]
        b_k = tl.load(p_k, mask=m_tk, other=0.0)
        b_kb = b_k * b_b[:, None]

        p_gk = gk + o_t[:, None] * (HV*K) + o_k[None, :]
        b_gk = tl.load(p_gk, mask=m_tk, other=0.0).to(tl.float32)
        b_gk_exp = exp2(b_gk)
        b_kb *= b_gk_exp
        if STORE_QG:
            p_q = q + o_t[:, None] * (H*K) + o_k[None, :]
            p_qg = qg + o_t[:, None] * (HV*K) + o_k[None, :]
            b_q = tl.load(p_q, mask=m_tk, other=0.0)
            b_qg = b_q * b_gk_exp
            tl.store(p_qg, b_qg.to(p_qg.dtype.element_ty), mask=m_tk)
        if STORE_KG:
            last_idx = min(i_t * BT + BT, T) - 1
            b_gn = tl.load(gk + last_idx * HV*K + o_k, mask=m_k, other=0.).to(tl.float32)
            b_kg = b_k * tl.where(m_t[:, None], exp2(b_gn[None, :] - b_gk), 0)
            p_kg = kg + o_t[:, None] * (HV*K) + o_k[None, :]
            tl.store(p_kg, b_kg.to(p_kg.dtype.element_ty), mask=m_tk)

        b_w = tl.dot(b_A, b_kb.to(b_k.dtype))
        tl.store(p_w, b_w.to(p_w.dtype.element_ty), mask=m_tk)


@triton.heuristics({
    'STORE_QG': lambda args: args['qg'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({'BK': BK, 'BV': BV}, num_warps=num_warps, num_stages=num_stages)
        for BK in BKV_LIST
        for BV in BKV_LIST
        for num_warps in ([4, 8] if IS_NVIDIA_HOPPER else [2, 4, 8])
        for num_stages in [2, 3]
        if num_warps >= 4 or (BK == 64 and BV == 64)
        if not (num_warps == 8 and BK == 64 and BV == 64)
        if not (BK == 128 and BV == 128 and num_stages > 2)
    ],
    key=['H', 'HV', 'K', 'V', 'BT', 'STORE_QG'],
    prune_configs_by={'early_config_prune': _prune_fwd_wy_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_kda_fwd_kernel_inter_solve_wy(
    q,
    k,
    v,
    g,
    beta,
    Ai,
    Aqk,
    Akk,
    w,
    u,
    qg,
    kg,
    scale,
    cu_seqlens,
    chunk_indices,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    SOLVE_TRIL_DOT_PRECISION: tl.constexpr,
    STORE_QG: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    """Merge the bottom-left ``(BT/2) x (BT/2)`` block of ``Aqk`` / ``Akk`` and compute ``w, u, qg, kg``.

    Keeping ``[[Ai01, 0], [Ai20, Ai23]]`` in registers avoids re-reading ``Akk`` from HBM and
    skips multiplying the zero upper-right quadrant.
    """
    i_bh, i_t = unflatten_program_id(B * HV)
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
        T = T.to(tl.int64)
        bos, eos = i_b * T, i_b * T + T

    BC: tl.constexpr = BT // 2
    i_tc0 = i_t * BT
    if i_tc0 >= T:
        return
    i_tc2 = i_tc0 + BC
    last_idx = min(i_tc0 + BT, T) - 1

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    v += (bos * HV + i_hv) * V
    g += (bos * HV + i_hv) * K
    beta += bos * HV + i_hv
    Ai += (bos * HV + i_hv) * BC
    Aqk += (bos * HV + i_hv) * BT
    Akk += (bos * HV + i_hv) * BT
    w += (bos * HV + i_hv) * K
    u += (bos * HV + i_hv) * V
    kg += (bos * HV + i_hv) * K
    if STORE_QG:
        qg += (bos * HV + i_hv) * K

    o_i = tl.arange(0, BC)
    o_c01 = i_tc0 + o_i
    o_c23 = i_tc2 + o_i
    m_tc01 = o_c01 < T
    m_tc23 = o_c23 < T

    b_b01 = tl.load(beta + o_c01 * HV, mask=m_tc01, other=0.0).to(tl.float32)
    p_Ai01 = Ai + o_c01[:, None] * (HV * BC) + o_i[None, :]
    b_Ai01 = tl.load(p_Ai01, mask=m_tc01[:, None], other=0.0)

    if i_tc2 >= T:
        b_A01 = b_Ai01.to(k.dtype.element_ty)
        for i_v in range(tl.cdiv(V, BV)):
            o_v = i_v * BV + tl.arange(0, BV)
            m_cv01 = m_tc01[:, None] & (o_v[None, :] < V)
            p_v01 = v + o_c01[:, None] * (HV * V) + o_v[None, :]
            p_u01 = u + o_c01[:, None] * (HV * V) + o_v[None, :]
            b_v01 = tl.load(p_v01, mask=m_cv01, other=0.0)
            b_u01 = tl.dot(b_A01, (b_v01 * b_b01[:, None]).to(b_v01.dtype))
            tl.store(p_u01, b_u01.to(p_u01.dtype.element_ty), mask=m_cv01)
        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            m_ck01 = m_tc01[:, None] & m_k[None, :]
            b_k01 = tl.load(k + o_c01[:, None] * (H * K) + o_k[None, :], mask=m_ck01, other=0.0)
            b_g01 = tl.load(g + o_c01[:, None] * (HV * K) + o_k[None, :], mask=m_ck01, other=0.0).to(tl.float32)
            b_gk01_exp = tl.where(m_tc01[:, None], exp2(b_g01), 0.0)
            b_w01 = tl.dot(b_A01, (b_k01 * b_b01[:, None] * b_gk01_exp).to(b_k01.dtype))
            p_w01 = w + o_c01[:, None] * (HV * K) + o_k[None, :]
            tl.store(p_w01, b_w01.to(p_w01.dtype.element_ty), mask=m_ck01)
            if STORE_QG:
                b_q01 = tl.load(q + o_c01[:, None] * (H * K) + o_k[None, :], mask=m_ck01, other=0.0)
                p_qg01 = qg + o_c01[:, None] * (HV * K) + o_k[None, :]
                tl.store(p_qg01, (b_q01 * b_gk01_exp).to(p_qg01.dtype.element_ty), mask=m_ck01)
            b_gn = tl.load(g + last_idx * HV * K + o_k, mask=m_k, other=0.0).to(tl.float32)
            b_kg01 = b_k01 * tl.where(m_tc01[:, None], exp2(tl.where(m_tc01[:, None], b_gn[None, :] - b_g01, 0.0)), 0.0)
            p_kg01 = kg + o_c01[:, None] * (HV * K) + o_k[None, :]
            tl.store(p_kg01, b_kg01.to(p_kg01.dtype.element_ty), mask=m_ck01)
        return

    if K <= BK:
        o_k = tl.arange(0, BK)
        m_k = o_k < K
        m_ck01 = m_tc01[:, None] & m_k[None, :]
        m_ck23 = m_tc23[:, None] & m_k[None, :]
        b_gn2 = tl.load(g + i_tc2 * HV * K + o_k, mask=m_k, other=0.0).to(tl.float32)[None, :]
        b_k01 = tl.load(k + o_c01[:, None] * (H * K) + o_k[None, :], mask=m_ck01, other=0.0)
        b_g01 = tl.load(g + o_c01[:, None] * (HV * K) + o_k[None, :], mask=m_ck01, other=0.0).to(tl.float32)
        b_kgt01 = tl.trans(b_k01 * exp2(b_gn2 - b_g01))
        b_g23 = tl.load(g + o_c23[:, None] * (HV * K) + o_k[None, :], mask=m_ck23, other=0.0).to(tl.float32)
        b_gqn23 = tl.where(m_tc23[:, None], exp2(tl.where(m_tc23[:, None], b_g23 - b_gn2, 0.0)), 0.0)
        b_q23 = tl.load(q + o_c23[:, None] * (H * K) + o_k[None, :], mask=m_ck23, other=0.0)
        b_k23 = tl.load(k + o_c23[:, None] * (H * K) + o_k[None, :], mask=m_ck23, other=0.0)
        b_Aqk = tl.dot(b_q23 * b_gqn23, b_kgt01)
        b_Akk = tl.dot(b_k23 * b_gqn23, b_kgt01)
    else:
        b_Aqk = tl.zeros([BC, BC], dtype=tl.float32)
        b_Akk = tl.zeros([BC, BC], dtype=tl.float32)
        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            m_ck01 = m_tc01[:, None] & m_k[None, :]
            m_ck23 = m_tc23[:, None] & m_k[None, :]
            b_gn2 = tl.load(g + i_tc2 * HV * K + o_k, mask=m_k, other=0.0).to(tl.float32)[None, :]
            b_k01 = tl.load(k + o_c01[:, None] * (H * K) + o_k[None, :], mask=m_ck01, other=0.0)
            b_g01 = tl.load(g + o_c01[:, None] * (HV * K) + o_k[None, :], mask=m_ck01, other=0.0).to(tl.float32)
            b_kgt01 = tl.trans(b_k01 * exp2(b_gn2 - b_g01))
            b_g23 = tl.load(g + o_c23[:, None] * (HV * K) + o_k[None, :], mask=m_ck23, other=0.0).to(tl.float32)
            b_gqn23 = tl.where(m_tc23[:, None], exp2(tl.where(m_tc23[:, None], b_g23 - b_gn2, 0.0)), 0.0)
            b_q23 = tl.load(q + o_c23[:, None] * (H * K) + o_k[None, :], mask=m_ck23, other=0.0)
            b_k23 = tl.load(k + o_c23[:, None] * (H * K) + o_k[None, :], mask=m_ck23, other=0.0)
            b_Aqk = tl.dot(b_q23 * b_gqn23, b_kgt01, b_Aqk)
            b_Akk = tl.dot(b_k23 * b_gqn23, b_kgt01, b_Akk)

    p_Aqk = Aqk + o_c23[:, None] * (HV * BT) + o_i[None, :]
    tl.store(p_Aqk, (b_Aqk * scale).to(p_Aqk.dtype.element_ty), mask=m_tc23[:, None])

    b_b23 = tl.load(beta + o_c23 * HV, mask=m_tc23, other=0.0).to(tl.float32)
    p_Ai23 = Ai + o_c23[:, None] * (HV * BC) + o_i[None, :]
    b_Ai23 = tl.load(p_Ai23, mask=m_tc23[:, None], other=0.0)
    b_Akk = tl.dot(b_Ai23, b_Akk * b_b23[:, None], input_precision=SOLVE_TRIL_DOT_PRECISION)
    b_Ai20 = -tl.dot(b_Akk, b_Ai01, input_precision=SOLVE_TRIL_DOT_PRECISION)
    p_Akk = Akk + o_c23[:, None] * (HV * BT) + o_i[None, :]
    tl.store(p_Akk, b_Ai20.to(p_Akk.dtype.element_ty), mask=m_tc23[:, None])

    b_A01 = b_Ai01.to(k.dtype.element_ty)
    b_A23 = b_Ai23.to(k.dtype.element_ty)
    b_A20 = b_Ai20.to(k.dtype.element_ty)
    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V
        m_cv01 = m_tc01[:, None] & m_v[None, :]
        m_cv23 = m_tc23[:, None] & m_v[None, :]
        p_v01 = v + o_c01[:, None] * (HV * V) + o_v[None, :]
        p_v23 = v + o_c23[:, None] * (HV * V) + o_v[None, :]
        p_u01 = u + o_c01[:, None] * (HV * V) + o_v[None, :]
        p_u23 = u + o_c23[:, None] * (HV * V) + o_v[None, :]
        b_v01 = tl.load(p_v01, mask=m_cv01, other=0.0)
        b_v23 = tl.load(p_v23, mask=m_cv23, other=0.0)
        b_vb01 = (b_v01 * b_b01[:, None]).to(b_v01.dtype)
        b_vb23 = (b_v23 * b_b23[:, None]).to(b_v23.dtype)
        b_u01 = tl.dot(b_A01, b_vb01)
        b_u23 = tl.dot(b_A23, b_vb23, tl.dot(b_A20, b_vb01))
        tl.store(p_u01, b_u01.to(p_u01.dtype.element_ty), mask=m_cv01)
        tl.store(p_u23, b_u23.to(p_u23.dtype.element_ty), mask=m_cv23)

    if K <= BK:
        b_gk01_exp = exp2(b_g01)
        b_gk23_exp = tl.where(m_tc23[:, None], exp2(b_g23), 0.0)
        b_kb01 = (b_k01 * b_b01[:, None] * b_gk01_exp).to(b_k01.dtype)
        b_kb23 = (b_k23 * b_b23[:, None] * b_gk23_exp).to(b_k23.dtype)
        b_w01 = tl.dot(b_A01, b_kb01)
        b_w23 = tl.dot(b_A23, b_kb23, tl.dot(b_A20, b_kb01))
        p_w01 = w + o_c01[:, None] * (HV * K) + o_k[None, :]
        p_w23 = w + o_c23[:, None] * (HV * K) + o_k[None, :]
        tl.store(p_w01, b_w01.to(p_w01.dtype.element_ty), mask=m_ck01)
        tl.store(p_w23, b_w23.to(p_w23.dtype.element_ty), mask=m_ck23)
        if STORE_QG:
            b_q01 = tl.load(q + o_c01[:, None] * (H * K) + o_k[None, :], mask=m_ck01, other=0.0)
            p_qg01 = qg + o_c01[:, None] * (HV * K) + o_k[None, :]
            p_qg23 = qg + o_c23[:, None] * (HV * K) + o_k[None, :]
            tl.store(p_qg01, (b_q01 * b_gk01_exp).to(p_qg01.dtype.element_ty), mask=m_ck01)
            tl.store(p_qg23, (b_q23 * b_gk23_exp).to(p_qg23.dtype.element_ty), mask=m_ck23)
        b_gn = tl.load(g + last_idx * HV * K + o_k, mask=m_k, other=0.0).to(tl.float32)
        b_kg01 = b_k01 * exp2(b_gn[None, :] - b_g01)
        b_kg23 = b_k23 * tl.where(m_tc23[:, None], exp2(tl.where(m_tc23[:, None], b_gn[None, :] - b_g23, 0.0)), 0.0)
        p_kg01 = kg + o_c01[:, None] * (HV * K) + o_k[None, :]
        p_kg23 = kg + o_c23[:, None] * (HV * K) + o_k[None, :]
        tl.store(p_kg01, b_kg01.to(p_kg01.dtype.element_ty), mask=m_ck01)
        tl.store(p_kg23, b_kg23.to(p_kg23.dtype.element_ty), mask=m_ck23)
    else:
        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            m_ck01 = m_tc01[:, None] & m_k[None, :]
            m_ck23 = m_tc23[:, None] & m_k[None, :]
            b_k01 = tl.load(k + o_c01[:, None] * (H * K) + o_k[None, :], mask=m_ck01, other=0.0)
            b_k23 = tl.load(k + o_c23[:, None] * (H * K) + o_k[None, :], mask=m_ck23, other=0.0)
            b_g01 = tl.load(g + o_c01[:, None] * (HV * K) + o_k[None, :], mask=m_ck01, other=0.0).to(tl.float32)
            b_g23 = tl.load(g + o_c23[:, None] * (HV * K) + o_k[None, :], mask=m_ck23, other=0.0).to(tl.float32)
            b_gk01_exp = exp2(b_g01)
            b_gk23_exp = tl.where(m_tc23[:, None], exp2(b_g23), 0.0)
            b_kb01 = (b_k01 * b_b01[:, None] * b_gk01_exp).to(b_k01.dtype)
            b_kb23 = (b_k23 * b_b23[:, None] * b_gk23_exp).to(b_k23.dtype)
            b_w01 = tl.dot(b_A01, b_kb01)
            b_w23 = tl.dot(b_A23, b_kb23, tl.dot(b_A20, b_kb01))
            p_w01 = w + o_c01[:, None] * (HV * K) + o_k[None, :]
            p_w23 = w + o_c23[:, None] * (HV * K) + o_k[None, :]
            tl.store(p_w01, b_w01.to(p_w01.dtype.element_ty), mask=m_ck01)
            tl.store(p_w23, b_w23.to(p_w23.dtype.element_ty), mask=m_ck23)
            if STORE_QG:
                b_q01 = tl.load(q + o_c01[:, None] * (H * K) + o_k[None, :], mask=m_ck01, other=0.0)
                b_q23 = tl.load(q + o_c23[:, None] * (H * K) + o_k[None, :], mask=m_ck23, other=0.0)
                p_qg01 = qg + o_c01[:, None] * (HV * K) + o_k[None, :]
                p_qg23 = qg + o_c23[:, None] * (HV * K) + o_k[None, :]
                tl.store(p_qg01, (b_q01 * b_gk01_exp).to(p_qg01.dtype.element_ty), mask=m_ck01)
                tl.store(p_qg23, (b_q23 * b_gk23_exp).to(p_qg23.dtype.element_ty), mask=m_ck23)
            b_gn = tl.load(g + last_idx * HV * K + o_k, mask=m_k, other=0.0).to(tl.float32)
            b_kg01 = b_k01 * exp2(b_gn[None, :] - b_g01)
            b_kg23 = b_k23 * tl.where(m_tc23[:, None], exp2(tl.where(m_tc23[:, None], b_gn[None, :] - b_g23, 0.0)), 0.0)
            p_kg01 = kg + o_c01[:, None] * (HV * K) + o_k[None, :]
            p_kg23 = kg + o_c23[:, None] * (HV * K) + o_k[None, :]
            tl.store(p_kg01, b_kg01.to(p_kg01.dtype.element_ty), mask=m_ck01)
            tl.store(p_kg23, b_kg23.to(p_kg23.dtype.element_ty), mask=m_ck23)


@triton.heuristics({
    'USE_A': lambda args: args['A_log'] is not None,
    'USE_BIAS': lambda args: args['dt_bias'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config(
            {'BV': BV},
            num_warps=num_warps,
            num_stages=num_stages,
            **(
                {'maxnreg': 240}
                if maxnreg_kwargs and num_warps >= 8
                else maxnreg_kwargs
            ),
        )
        for BV in BKV_LIST
        for num_warps in ([4, 8] if IS_NVIDIA_HOPPER else [2, 4, 8])
        for num_stages in [2, 3]
        if not (BV == 128 and num_warps < 4)
        if not (num_warps == 8 and BV == 64)
    ],
    key=['H', 'HV', 'K', 'V', 'BT', 'USE_GATE'],
    prune_configs_by={'early_config_prune': _prune_fwd_wy_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_kda_fwd_kernel_intra_wy_safe(
    q,
    k,
    v,
    g,
    beta,
    A_log,
    dt_bias,
    Aqk,
    Akk,
    w,
    u,
    qg,
    kg,
    gk,
    gk_last,
    scale,
    lower_bound,
    cu_seqlens,
    chunk_indices,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    GATE_SHIFT: tl.constexpr,
    SOLVE_TRIL_DIAG_PRECISION: tl.constexpr,
    SOLVE_TRIL_DOT_PRECISION: tl.constexpr,
    USE_GATE: tl.constexpr,
    USE_A: tl.constexpr,
    USE_BIAS: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    """Fuse gate cumsum, safe-gate intra ``Aqk`` / ``Akk`` solve, and WY ``w, u, qg, kg`` for ``BT == 64, K <= 64``."""
    i_bh, i_t = unflatten_program_id(B * HV)
    i_b, i_hv = i_bh // HV, i_bh % HV
    i_h = i_hv // (HV // H)

    if IS_VARLEN:
        i_tg = i_t
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        if USE_GRAPH and i_n < 0:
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
        return
    BC: tl.constexpr = 16
    BK: tl.constexpr = 64
    RCP_LN2: tl.constexpr = 1.4426950216
    i_tc1 = i_tc0 + BC
    i_tc2 = i_tc0 + 2 * BC
    i_tc3 = i_tc0 + 3 * BC

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    v += (bos * HV + i_hv) * V
    g += (bos * HV + i_hv) * K
    beta += bos * HV + i_hv
    Aqk += (bos * HV + i_hv) * BT
    Akk += (bos * HV + i_hv) * BT
    w += (bos * HV + i_hv) * K
    u += (bos * HV + i_hv) * V
    qg += (bos * HV + i_hv) * K
    kg += (bos * HV + i_hv) * K
    if USE_GATE:
        gk_last += (i_tg * HV + i_hv) * K
    else:
        gk += (bos * HV + i_hv) * K

    o_i = tl.arange(0, BC)
    o_j = tl.arange(0, 2 * BC)
    o_c01 = i_tc0 + o_j
    o_c23 = i_tc2 + o_j
    m_tc01 = o_c01 < T
    m_tc23 = o_c23 < T
    last_idx = min(i_tc0 + BT, T) - 1

    o_k = tl.arange(0, BK)
    m_k = o_k < K
    m_ck01 = m_tc01[:, None] & m_k[None, :]
    m_ck23 = m_tc23[:, None] & m_k[None, :]

    m_lo = o_j < BC
    m_hi = o_j >= BC
    m_diag = (m_lo[:, None] == m_lo[None, :]) & (o_j[:, None] >= o_j[None, :])
    m_sub = m_hi[:, None] & m_lo[None, :]
    m_Akk = o_i[None, :, None] > o_i[None, None, :]

    b_q01 = tl.load(q + o_c01[:, None] * (H * K) + o_k[None, :], mask=m_ck01, other=0.0)
    b_k01 = tl.load(k + o_c01[:, None] * (H * K) + o_k[None, :], mask=m_ck01, other=0.0)
    b_g01 = tl.load(g + o_c01[:, None] * (HV * K) + o_k[None, :], mask=m_ck01, other=0.0).to(tl.float32)
    b_b01 = tl.load(beta + o_c01 * HV, mask=m_tc01, other=0.0).to(tl.float32)

    if USE_GATE:
        b_A = exp(tl.load(A_log + i_hv).to(tl.float32)) if USE_A else 1.0
        if USE_BIAS:
            b_bias = tl.load(dt_bias + i_hv * K + o_k, mask=m_k, other=0.0).to(tl.float32)
            b_g01 = b_g01 + b_bias[None, :]
        b_g01 = lower_bound * tl.sigmoid(b_A * b_g01)
    b_g01 = tl.cumsum(tl.where(m_ck01, b_g01, 0.0), axis=0) * RCP_LN2
    if not USE_GATE:
        tl.store(gk + o_c01[:, None] * (HV * K) + o_k[None, :], b_g01.to(gk.dtype.element_ty), mask=m_ck01)

    b_gn0 = tl.sum(tl.where((o_j == 0)[:, None], b_g01, 0.0), axis=0)[None, :]
    b_gn1 = tl.sum(tl.where((o_j == BC)[:, None], b_g01, 0.0), axis=0)[None, :]
    b_g01_last = tl.sum(tl.where((o_j == 2 * BC - 1)[:, None], b_g01, 0.0), axis=0)[None, :]

    # diagonal 16x16 blocks (00, 11) use fixed shift C_m = G_{16m} - d in batched [2, 16, BK] dots
    b_gm01 = b_g01 - (tl.where(m_lo[:, None], b_gn0, b_gn1) - 0.5 * (BC - 1) * GATE_SHIFT)
    b_gq01 = tl.where(m_tc01[:, None], exp2(tl.where(m_tc01[:, None], b_gm01, 0.0)), 0.0)
    b_gk01 = tl.where(m_tc01[:, None], exp2(tl.where(m_tc01[:, None], -b_gm01, 0.0)), 0.0)
    b_kgt01_diag = tl.trans((b_k01 * b_gk01).reshape(2, BC, BK), (0, 2, 1))
    b_Aqk01_diag = tl.dot((b_q01 * b_gq01).reshape(2, BC, BK), b_kgt01_diag, input_precision=SAFE_GATE_DOT_PRECISION)
    b_Akk01_diag = tl.dot((b_k01 * b_gq01).reshape(2, BC, BK), b_kgt01_diag, input_precision=SAFE_GATE_DOT_PRECISION)

    m_t01 = m_tc01.reshape(2, BC)
    b_Ai01_diag = -tl.where(
        m_Akk & m_t01[:, :, None] & m_t01[:, None, :],
        b_Akk01_diag * b_b01.reshape(2, BC)[:, :, None],
        0.0,
    )
    b_Ai01_diag = recursive_doubling_16x16(b_Ai01_diag, SOLVE_TRIL_DIAG_PRECISION)

    # embed [2, BC, BC] diagonal blocks into [2*BC, 2*BC]
    b_Aqk01 = tl.where(
        m_diag,
        tl.broadcast_to(b_Aqk01_diag.reshape(2 * BC, 1, BC), (2 * BC, 2, BC)).reshape(2 * BC, 2 * BC),
        0.0,
    )
    b_Ai01 = tl.where(
        m_diag,
        tl.broadcast_to(b_Ai01_diag.reshape(2 * BC, 1, BC), (2 * BC, 2, BC)).reshape(2 * BC, 2 * BC),
        0.0,
    )

    # sub-diagonal 16x16 block (10) anchored at boundary G_16 so both factors stay in (0, 1]
    if i_tc1 < T:
        m_q10 = m_tc01 & m_hi
        m_k10 = m_tc01 & m_lo
        b_gqn10 = tl.where(m_q10[:, None], exp2(tl.where(m_q10[:, None], b_g01 - b_gn1, 0.0)), 0.0)
        b_kgt10 = tl.trans(b_k01 * tl.where(m_k10[:, None], exp2(tl.where(m_k10[:, None], b_gn1 - b_g01, 0.0)), 0.0))
        b_Aqk01 = tl.where(m_sub, tl.dot(b_q01 * b_gqn10, b_kgt10), b_Aqk01)
        b_Akk10 = -tl.where(
            m_sub & m_tc01[:, None] & m_tc01[None, :],
            tl.dot(b_k01 * b_gqn10, b_kgt10) * b_b01[:, None],
            0.0,
        )
        b_Ai01 = tl.dot(
            tl.dot(b_Ai01, b_Akk10, input_precision=SOLVE_TRIL_DOT_PRECISION),
            b_Ai01,
            b_Ai01,
            input_precision=SOLVE_TRIL_DOT_PRECISION,
        )

    b_zero = tl.zeros([2 * BC, 2 * BC], dtype=Aqk.dtype.element_ty)
    tl.store(Aqk + o_c01[:, None] * (HV * BT) + o_j[None, :], (b_Aqk01 * scale).to(Aqk.dtype.element_ty), mask=m_tc01[:, None])
    tl.store(Aqk + o_c01[:, None] * (HV * BT) + (2 * BC + o_j)[None, :], b_zero, mask=m_tc01[:, None])
    tl.store(Akk + o_c01[:, None] * (HV * BT) + o_j[None, :], b_Ai01.to(Akk.dtype.element_ty), mask=m_tc01[:, None])
    tl.store(Akk + o_c01[:, None] * (HV * BT) + (2 * BC + o_j)[None, :], b_zero, mask=m_tc01[:, None])
    b_A01 = b_Ai01.to(k.dtype.element_ty)

    if i_tc2 >= T:
        for i_v in range(tl.cdiv(V, BV)):
            o_v = i_v * BV + tl.arange(0, BV)
            m_cv01 = m_tc01[:, None] & (o_v[None, :] < V)
            b_v01 = tl.load(v + o_c01[:, None] * (HV * V) + o_v[None, :], mask=m_cv01, other=0.0)
            b_u01 = tl.dot(b_A01, (b_v01 * b_b01[:, None]).to(b_v01.dtype))
            tl.store(u + o_c01[:, None] * (HV * V) + o_v[None, :], b_u01.to(u.dtype.element_ty), mask=m_cv01)
        b_gk01_exp = tl.where(m_tc01[:, None], exp2(b_g01), 0.0)
        tl.store(qg + o_c01[:, None] * (HV * K) + o_k[None, :], (b_q01 * b_gk01_exp).to(qg.dtype.element_ty), mask=m_ck01)
        b_gn = tl.sum(tl.where((o_c01 == last_idx)[:, None], b_g01, 0.0), axis=0)
        if USE_GATE:
            tl.store(gk_last + o_k, b_gn.to(gk_last.dtype.element_ty), mask=m_k)
        b_kg01 = b_k01 * tl.where(m_tc01[:, None], exp2(tl.where(m_tc01[:, None], b_gn[None, :] - b_g01, 0.0)), 0.0)
        tl.store(kg + o_c01[:, None] * (HV * K) + o_k[None, :], b_kg01.to(kg.dtype.element_ty), mask=m_ck01)
        b_w01 = tl.dot(b_A01, (b_k01 * b_b01[:, None] * b_gk01_exp).to(b_k01.dtype))
        tl.store(w + o_c01[:, None] * (HV * K) + o_k[None, :], b_w01.to(w.dtype.element_ty), mask=m_ck01)
    else:
        b_q23 = tl.load(q + o_c23[:, None] * (H * K) + o_k[None, :], mask=m_ck23, other=0.0)
        b_k23 = tl.load(k + o_c23[:, None] * (H * K) + o_k[None, :], mask=m_ck23, other=0.0)
        b_g23 = tl.load(g + o_c23[:, None] * (HV * K) + o_k[None, :], mask=m_ck23, other=0.0).to(tl.float32)
        b_b23 = tl.load(beta + o_c23 * HV, mask=m_tc23, other=0.0).to(tl.float32)
        if USE_GATE:
            if USE_BIAS:
                b_g23 = b_g23 + b_bias[None, :]
            b_g23 = lower_bound * tl.sigmoid(b_A * b_g23)
        b_g23 = b_g01_last + tl.cumsum(tl.where(m_ck23, b_g23, 0.0), axis=0) * RCP_LN2
        if not USE_GATE:
            tl.store(gk + o_c23[:, None] * (HV * K) + o_k[None, :], b_g23.to(gk.dtype.element_ty), mask=m_ck23)

        b_gn2 = tl.sum(tl.where((o_j == 0)[:, None], b_g23, 0.0), axis=0)[None, :]
        b_gn3 = tl.sum(tl.where((o_j == BC)[:, None], b_g23, 0.0), axis=0)[None, :]

        # off-diagonal 32x32 block (20) anchored at boundary G_32 so both factors stay in (0, 1]
        b_gqn20 = tl.where(m_tc23[:, None], exp2(tl.where(m_tc23[:, None], b_g23 - b_gn2, 0.0)), 0.0)
        b_kgt20 = tl.trans(b_k01 * exp2(b_gn2 - b_g01))
        b_Aqk20 = tl.dot(b_q23 * b_gqn20, b_kgt20)
        b_Akk20 = tl.dot(b_k23 * b_gqn20, b_kgt20)

        # diagonal 16x16 blocks (22, 33) in batched [2, 16, BK] dots
        b_gm23 = b_g23 - (tl.where(m_lo[:, None], b_gn2, b_gn3) - 0.5 * (BC - 1) * GATE_SHIFT)
        b_gq23 = tl.where(m_tc23[:, None], exp2(tl.where(m_tc23[:, None], b_gm23, 0.0)), 0.0)
        b_gk23 = tl.where(m_tc23[:, None], exp2(tl.where(m_tc23[:, None], -b_gm23, 0.0)), 0.0)
        b_kgt23_diag = tl.trans((b_k23 * b_gk23).reshape(2, BC, BK), (0, 2, 1))
        b_Aqk23_diag = tl.dot((b_q23 * b_gq23).reshape(2, BC, BK), b_kgt23_diag, input_precision=SAFE_GATE_DOT_PRECISION)
        b_Akk23_diag = tl.dot((b_k23 * b_gq23).reshape(2, BC, BK), b_kgt23_diag, input_precision=SAFE_GATE_DOT_PRECISION)

        m_t23 = m_tc23.reshape(2, BC)
        b_Ai23_diag = -tl.where(
            m_Akk & m_t23[:, :, None] & m_t23[:, None, :],
            b_Akk23_diag * b_b23.reshape(2, BC)[:, :, None],
            0.0,
        )
        b_Ai23_diag = recursive_doubling_16x16(b_Ai23_diag, SOLVE_TRIL_DIAG_PRECISION)

        b_Aqk23 = tl.where(
            m_diag,
            tl.broadcast_to(b_Aqk23_diag.reshape(2 * BC, 1, BC), (2 * BC, 2, BC)).reshape(2 * BC, 2 * BC),
            0.0,
        )
        b_Ai23 = tl.where(
            m_diag,
            tl.broadcast_to(b_Ai23_diag.reshape(2 * BC, 1, BC), (2 * BC, 2, BC)).reshape(2 * BC, 2 * BC),
            0.0,
        )

        # sub-diagonal 16x16 block (32) anchored at boundary G_48 so both factors stay in (0, 1]
        if i_tc3 < T:
            m_q32 = m_tc23 & m_hi
            m_k32 = m_tc23 & m_lo
            b_gqn32 = tl.where(m_q32[:, None], exp2(tl.where(m_q32[:, None], b_g23 - b_gn3, 0.0)), 0.0)
            b_kgt32 = tl.trans(b_k23 * tl.where(m_k32[:, None], exp2(tl.where(m_k32[:, None], b_gn3 - b_g23, 0.0)), 0.0))
            b_Aqk23 = tl.where(m_sub, tl.dot(b_q23 * b_gqn32, b_kgt32), b_Aqk23)
            b_Akk32 = -tl.where(
                m_sub & m_tc23[:, None] & m_tc23[None, :],
                tl.dot(b_k23 * b_gqn32, b_kgt32) * b_b23[:, None],
                0.0,
            )
            b_Ai23 = tl.dot(
                tl.dot(b_Ai23, b_Akk32, input_precision=SOLVE_TRIL_DOT_PRECISION),
                b_Ai23,
                b_Ai23,
                input_precision=SOLVE_TRIL_DOT_PRECISION,
            )

        b_Akk20 = tl.where(m_tc23[:, None], b_Akk20 * b_b23[:, None], 0.0)
        b_Ai20 = -tl.dot(
            tl.dot(b_Ai23, b_Akk20, input_precision=SOLVE_TRIL_DOT_PRECISION),
            b_Ai01,
            input_precision=SOLVE_TRIL_DOT_PRECISION,
        )

        tl.store(
            Aqk + o_c23[:, None] * (HV * BT) + o_j[None, :],
            (b_Aqk20 * scale).to(Aqk.dtype.element_ty),
            mask=m_tc23[:, None],
        )
        tl.store(
            Aqk + o_c23[:, None] * (HV * BT) + (2 * BC + o_j)[None, :],
            (b_Aqk23 * scale).to(Aqk.dtype.element_ty),
            mask=m_tc23[:, None],
        )
        tl.store(Akk + o_c23[:, None] * (HV * BT) + o_j[None, :], b_Ai20.to(Akk.dtype.element_ty), mask=m_tc23[:, None])
        tl.store(
            Akk + o_c23[:, None] * (HV * BT) + (2 * BC + o_j)[None, :],
            b_Ai23.to(Akk.dtype.element_ty),
            mask=m_tc23[:, None],
        )
        b_A23 = b_Ai23.to(k.dtype.element_ty)
        b_A20 = b_Ai20.to(k.dtype.element_ty)

        for i_v in range(tl.cdiv(V, BV)):
            o_v = i_v * BV + tl.arange(0, BV)
            m_v = o_v < V
            m_cv01 = m_tc01[:, None] & m_v[None, :]
            m_cv23 = m_tc23[:, None] & m_v[None, :]
            b_v01 = tl.load(v + o_c01[:, None] * (HV * V) + o_v[None, :], mask=m_cv01, other=0.0)
            b_v23 = tl.load(v + o_c23[:, None] * (HV * V) + o_v[None, :], mask=m_cv23, other=0.0)
            b_vb01 = (b_v01 * b_b01[:, None]).to(b_v01.dtype)
            b_vb23 = (b_v23 * b_b23[:, None]).to(b_v23.dtype)
            b_u01 = tl.dot(b_A01, b_vb01)
            b_u23 = tl.dot(b_A23, b_vb23, tl.dot(b_A20, b_vb01))
            tl.store(u + o_c01[:, None] * (HV * V) + o_v[None, :], b_u01.to(u.dtype.element_ty), mask=m_cv01)
            tl.store(u + o_c23[:, None] * (HV * V) + o_v[None, :], b_u23.to(u.dtype.element_ty), mask=m_cv23)

        b_gk01_exp = exp2(b_g01)
        b_gk23_exp = tl.where(m_tc23[:, None], exp2(b_g23), 0.0)
        tl.store(qg + o_c01[:, None] * (HV * K) + o_k[None, :], (b_q01 * b_gk01_exp).to(qg.dtype.element_ty), mask=m_ck01)
        tl.store(qg + o_c23[:, None] * (HV * K) + o_k[None, :], (b_q23 * b_gk23_exp).to(qg.dtype.element_ty), mask=m_ck23)

        b_gn = tl.sum(tl.where((o_c23 == last_idx)[:, None], b_g23, 0.0), axis=0)
        if USE_GATE:
            tl.store(gk_last + o_k, b_gn.to(gk_last.dtype.element_ty), mask=m_k)
        b_kg01 = b_k01 * exp2(b_gn[None, :] - b_g01)
        b_kg23 = b_k23 * tl.where(m_tc23[:, None], exp2(tl.where(m_tc23[:, None], b_gn[None, :] - b_g23, 0.0)), 0.0)
        tl.store(kg + o_c01[:, None] * (HV * K) + o_k[None, :], b_kg01.to(kg.dtype.element_ty), mask=m_ck01)
        tl.store(kg + o_c23[:, None] * (HV * K) + o_k[None, :], b_kg23.to(kg.dtype.element_ty), mask=m_ck23)

        b_kb01 = (b_k01 * b_b01[:, None] * b_gk01_exp).to(b_k01.dtype)
        b_kb23 = (b_k23 * b_b23[:, None] * b_gk23_exp).to(b_k23.dtype)
        b_w01 = tl.dot(b_A01, b_kb01)
        b_w23 = tl.dot(b_A23, b_kb23, tl.dot(b_A20, b_kb01))
        tl.store(w + o_c01[:, None] * (HV * K) + o_k[None, :], b_w01.to(w.dtype.element_ty), mask=m_ck01)
        tl.store(w + o_c23[:, None] * (HV * K) + o_k[None, :], b_w23.to(w.dtype.element_ty), mask=m_ck23)


@dispatch
def chunk_kda_fwd_wy(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    gk: torch.Tensor,
    q: torch.Tensor | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    use_graph: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    B, T, H, K, V = *k.shape, v.shape[-1]
    HV = v.shape[2]
    BT = A.shape[-1]

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    w = torch.empty(B, T, HV, K, device=k.device, dtype=k.dtype)
    u = torch.empty_like(v)
    qg = torch.empty(B, T, HV, K, device=k.device, dtype=k.dtype) if q is not None else None
    kg = torch.empty(B, T, HV, K, device=k.device, dtype=k.dtype)
    chunk_kda_fwd_kernel_wy[(NT, B*HV)](
        q=q,
        k=k,
        qg=qg,
        kg=kg,
        v=v,
        beta=beta,
        w=w,
        u=u,
        A=A,
        gk=gk,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BT=BT,
        USE_GRAPH=use_graph,
    )
    return w, u, qg, kg


def chunk_kda_fwd_intra_wy(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gk: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    store_qg: bool = True,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 64,
    use_graph: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Solve ``BT == 64`` intra-chunk ``Aqk`` / ``Akk`` and fuse the off-diagonal merge with WY ``w, u, qg, kg``."""
    from fla.ops.kda.chunk_fwd_intra import (
        SOLVE_TRIL_DOT_PRECISION,
        chunk_kda_fwd_intra_token_parallel,
        chunk_kda_fwd_kernel_intra_sub_chunk,
    )

    B, T, H, K = k.shape
    HV, V = gk.shape[2], v.shape[-1]
    BT = chunk_size
    assert BT == 64
    BC = 16
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    NC = BT // (2 * BC)

    Aqk = torch.empty(B, T, HV, BT, device=k.device, dtype=k.dtype)
    Akk = torch.empty(B, T, HV, BT, device=k.device, dtype=k.dtype)
    w = torch.empty(B, T, HV, K, device=k.device, dtype=k.dtype)
    u = torch.empty_like(v)
    qg = torch.empty(B, T, HV, K, device=k.device, dtype=k.dtype) if store_qg else None
    kg = torch.empty(B, T, HV, K, device=k.device, dtype=k.dtype)
    if NT == 0:
        return w, u, qg, kg, Aqk, Akk

    Akkd = None
    if not safe_gate:
        Akkd = torch.empty(B, T, HV, BC, device=k.device, dtype=torch.float32)
        Aqk, Akkd = chunk_kda_fwd_intra_token_parallel(
            q=q,
            k=k,
            gk=gk,
            beta=beta,
            Aqk=Aqk,
            Akk=Akkd,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_size=BT,
            sub_chunk_size=BC,
            use_graph=use_graph,
        )

    Ai = torch.empty(B, T, HV, 2 * BC, device=k.device, dtype=torch.float32)
    chunk_kda_fwd_kernel_intra_sub_chunk[(B * HV * NC * NT,)](
        q=q,
        k=k,
        g=gk,
        beta=beta,
        Aqk=Aqk,
        Akkd=Akkd,
        Akk=Akk,
        Ai=Ai,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        B=B,
        H=H,
        HV=HV,
        K=K,
        BT=BT,
        BC=BC,
        SAFE_GATE=safe_gate,
        GATE_SHIFT=(-lower_bound if lower_bound is not None else 2.0) * RCP_LN2,
        USE_GRAPH=use_graph,
    )

    chunk_kda_fwd_kernel_inter_solve_wy[(B * HV * NT,)](
        q=q,
        k=k,
        v=v,
        g=gk,
        beta=beta,
        Ai=Ai,
        Aqk=Aqk,
        Akk=Akk,
        w=w,
        u=u,
        qg=qg,
        kg=kg,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        B=B,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BT=BT,
        SOLVE_TRIL_DOT_PRECISION=SOLVE_TRIL_DOT_PRECISION,
        USE_GRAPH=use_graph,
    )
    return w, u, qg, kg, Aqk, Akk


def chunk_kda_fwd_intra_wy_safe(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    scale: float | None = None,
    use_gate_in_kernel: bool = False,
    lower_bound: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 64,
    use_graph: bool = False,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    from fla.ops.kda.chunk_fwd_intra import (
        SOLVE_TRIL_DIAG_PRECISION,
        SOLVE_TRIL_DOT_PRECISION,
    )

    B, T, H, K = k.shape
    HV, V = g.shape[2], v.shape[-1]
    BT = chunk_size
    assert BT == 64 and K <= 64
    assert not use_gate_in_kernel or lower_bound is not None
    if scale is None:
        scale = K ** -0.5
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    Aqk = torch.empty(B, T, HV, BT, device=k.device, dtype=k.dtype)
    Akk = torch.empty(B, T, HV, BT, device=k.device, dtype=k.dtype)
    w = torch.empty(B, T, HV, K, device=k.device, dtype=k.dtype)
    u = torch.empty_like(v)
    qg = torch.empty(B, T, HV, K, device=k.device, dtype=k.dtype)
    kg = torch.empty(B, T, HV, K, device=k.device, dtype=k.dtype)

    if use_gate_in_kernel:
        gk = None
        gk_last = torch.empty(B, NT, HV, K, device=k.device, dtype=torch.float32)
    else:
        gk = (torch.zeros if use_graph else torch.empty)(B, T, HV, K, device=k.device, dtype=torch.float32)
        gk_last = None

    if NT == 0:
        return w, u, qg, kg, Aqk, Akk, gk, gk_last

    # chunk_kda calls intra with default shift s=2 so query/key anchor matches chunk_kda_fwd_intra
    chunk_kda_fwd_kernel_intra_wy_safe[(B * HV * NT,)](
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        A_log=A_log,
        dt_bias=dt_bias,
        Aqk=Aqk,
        Akk=Akk,
        w=w,
        u=u,
        qg=qg,
        kg=kg,
        gk=gk,
        gk_last=gk_last,
        scale=scale,
        lower_bound=lower_bound,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        B=B,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BT=BT,
        GATE_SHIFT=2.0 * RCP_LN2,
        SOLVE_TRIL_DIAG_PRECISION=SOLVE_TRIL_DIAG_PRECISION,
        SOLVE_TRIL_DOT_PRECISION=SOLVE_TRIL_DOT_PRECISION,
        USE_GATE=use_gate_in_kernel,
        USE_GRAPH=use_graph,
    )
    return w, u, qg, kg, Aqk, Akk, gk, gk_last
