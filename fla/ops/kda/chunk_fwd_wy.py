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
from fla.ops.utils.softplus import softplus
from fla.ops.utils.solve_tril import forward_substitution_16x16, recursive_doubling_16x16
from fla.utils import (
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
        for num_stages in [2, 3]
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
    p_A = A + o_t[:, None] * (HV * BT) + o_A[None, :]
    b_A = tl.load(p_A, mask=m_A, other=0.0)

    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = m_t[:, None] & (o_v[None, :] < V)
        p_v = v + o_t[:, None] * (HV * V) + o_v[None, :]
        p_u = u + o_t[:, None] * (HV * V) + o_v[None, :]
        b_v = tl.load(p_v, mask=m_v, other=0.0)
        b_vb = (b_v * b_b[:, None]).to(b_v.dtype)
        b_u = tl.dot(b_A, b_vb)
        tl.store(p_u, b_u.to(p_u.dtype.element_ty), mask=m_v)

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        m_tk = m_t[:, None] & m_k[None, :]
        p_w = w + o_t[:, None] * (HV * K) + o_k[None, :]
        p_k = k + o_t[:, None] * (H * K) + o_k[None, :]
        b_k = tl.load(p_k, mask=m_tk, other=0.0)
        b_kb = b_k * b_b[:, None]

        p_gk = gk + o_t[:, None] * (HV * K) + o_k[None, :]
        b_gk = tl.load(p_gk, mask=m_tk, other=0.0).to(tl.float32)
        b_gk_exp = exp2(b_gk)
        b_kb *= b_gk_exp
        if STORE_QG:
            p_q = q + o_t[:, None] * (H * K) + o_k[None, :]
            p_qg = qg + o_t[:, None] * (HV * K) + o_k[None, :]
            b_q = tl.load(p_q, mask=m_tk, other=0.0)
            b_qg = b_q * b_gk_exp
            tl.store(p_qg, b_qg.to(p_qg.dtype.element_ty), mask=m_tk)
        if STORE_KG:
            last_idx = min(i_t * BT + BT, T) - 1
            b_gn = tl.load(gk + last_idx * HV * K + o_k, mask=m_k, other=0.0).to(tl.float32)
            b_kg = b_k * tl.where(m_t[:, None], exp2(b_gn[None, :] - b_gk), 0.0)
            p_kg = kg + o_t[:, None] * (HV * K) + o_k[None, :]
            tl.store(p_kg, b_kg.to(p_kg.dtype.element_ty), mask=m_tk)

        b_w = tl.dot(b_A, b_kb.to(b_k.dtype))
        tl.store(p_w, b_w.to(p_w.dtype.element_ty), mask=m_tk)


@triton.heuristics({
    'USE_QG': lambda args: args['qg'] is not None,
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
    key=['H', 'HV', 'K', 'V', 'BT', 'USE_QG'],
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
    SOLVE_DOT_PRECISION: tl.constexpr,
    USE_QG: tl.constexpr,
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
    if USE_QG:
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
            b_g01_exp = tl.where(m_tc01[:, None], exp2(b_g01), 0.0)
            b_w01 = tl.dot(b_A01, (b_k01 * b_b01[:, None] * b_g01_exp).to(b_k01.dtype))
            p_w01 = w + o_c01[:, None] * (HV * K) + o_k[None, :]
            tl.store(p_w01, b_w01.to(w.dtype.element_ty), mask=m_ck01)
            if USE_QG:
                b_q01 = tl.load(q + o_c01[:, None] * (H * K) + o_k[None, :], mask=m_ck01, other=0.0)
                p_qg01 = qg + o_c01[:, None] * (HV * K) + o_k[None, :]
                tl.store(p_qg01, (b_q01 * b_g01_exp).to(qg.dtype.element_ty), mask=m_ck01)
            b_gn = tl.load(g + last_idx * HV * K + o_k, mask=m_k, other=0.0).to(tl.float32)
            b_kg01 = b_k01 * tl.where(m_tc01[:, None], exp2(tl.where(m_tc01[:, None], b_gn[None, :] - b_g01, 0.0)), 0.0)
            p_kg01 = kg + o_c01[:, None] * (HV * K) + o_k[None, :]
            tl.store(p_kg01, b_kg01.to(kg.dtype.element_ty), mask=m_ck01)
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
    b_Akk = tl.dot(b_Ai23, b_Akk * b_b23[:, None], input_precision=SOLVE_DOT_PRECISION)
    b_Ai20 = -tl.dot(b_Akk, b_Ai01, input_precision=SOLVE_DOT_PRECISION)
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
        b_g01_exp = exp2(b_g01)
        b_g23_exp = tl.where(m_tc23[:, None], exp2(b_g23), 0.0)
        b_kb01 = (b_k01 * b_b01[:, None] * b_g01_exp).to(b_k01.dtype)
        b_kb23 = (b_k23 * b_b23[:, None] * b_g23_exp).to(b_k23.dtype)
        b_w01 = tl.dot(b_A01, b_kb01)
        b_w23 = tl.dot(b_A23, b_kb23, tl.dot(b_A20, b_kb01))
        p_w01 = w + o_c01[:, None] * (HV * K) + o_k[None, :]
        p_w23 = w + o_c23[:, None] * (HV * K) + o_k[None, :]
        tl.store(p_w01, b_w01.to(w.dtype.element_ty), mask=m_ck01)
        tl.store(p_w23, b_w23.to(w.dtype.element_ty), mask=m_ck23)
        if USE_QG:
            b_q01 = tl.load(q + o_c01[:, None] * (H * K) + o_k[None, :], mask=m_ck01, other=0.0)
            p_qg01 = qg + o_c01[:, None] * (HV * K) + o_k[None, :]
            p_qg23 = qg + o_c23[:, None] * (HV * K) + o_k[None, :]
            tl.store(p_qg01, (b_q01 * b_g01_exp).to(qg.dtype.element_ty), mask=m_ck01)
            tl.store(p_qg23, (b_q23 * b_g23_exp).to(qg.dtype.element_ty), mask=m_ck23)
        b_gn = tl.load(g + last_idx * HV * K + o_k, mask=m_k, other=0.0).to(tl.float32)
        b_kg01 = b_k01 * exp2(b_gn[None, :] - b_g01)
        b_kg23 = b_k23 * tl.where(m_tc23[:, None], exp2(tl.where(m_tc23[:, None], b_gn[None, :] - b_g23, 0.0)), 0.0)
        p_kg01 = kg + o_c01[:, None] * (HV * K) + o_k[None, :]
        p_kg23 = kg + o_c23[:, None] * (HV * K) + o_k[None, :]
        tl.store(p_kg01, b_kg01.to(kg.dtype.element_ty), mask=m_ck01)
        tl.store(p_kg23, b_kg23.to(kg.dtype.element_ty), mask=m_ck23)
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
            b_g01_exp = exp2(b_g01)
            b_g23_exp = tl.where(m_tc23[:, None], exp2(b_g23), 0.0)
            b_kb01 = (b_k01 * b_b01[:, None] * b_g01_exp).to(b_k01.dtype)
            b_kb23 = (b_k23 * b_b23[:, None] * b_g23_exp).to(b_k23.dtype)
            b_w01 = tl.dot(b_A01, b_kb01)
            b_w23 = tl.dot(b_A23, b_kb23, tl.dot(b_A20, b_kb01))
            p_w01 = w + o_c01[:, None] * (HV * K) + o_k[None, :]
            p_w23 = w + o_c23[:, None] * (HV * K) + o_k[None, :]
            tl.store(p_w01, b_w01.to(w.dtype.element_ty), mask=m_ck01)
            tl.store(p_w23, b_w23.to(w.dtype.element_ty), mask=m_ck23)
            if USE_QG:
                b_q01 = tl.load(q + o_c01[:, None] * (H * K) + o_k[None, :], mask=m_ck01, other=0.0)
                b_q23 = tl.load(q + o_c23[:, None] * (H * K) + o_k[None, :], mask=m_ck23, other=0.0)
                p_qg01 = qg + o_c01[:, None] * (HV * K) + o_k[None, :]
                p_qg23 = qg + o_c23[:, None] * (HV * K) + o_k[None, :]
                tl.store(p_qg01, (b_q01 * b_g01_exp).to(qg.dtype.element_ty), mask=m_ck01)
                tl.store(p_qg23, (b_q23 * b_g23_exp).to(qg.dtype.element_ty), mask=m_ck23)
            b_gn = tl.load(g + last_idx * HV * K + o_k, mask=m_k, other=0.0).to(tl.float32)
            b_kg01 = b_k01 * exp2(b_gn[None, :] - b_g01)
            b_kg23 = b_k23 * tl.where(m_tc23[:, None], exp2(tl.where(m_tc23[:, None], b_gn[None, :] - b_g23, 0.0)), 0.0)
            p_kg01 = kg + o_c01[:, None] * (HV * K) + o_k[None, :]
            p_kg23 = kg + o_c23[:, None] * (HV * K) + o_k[None, :]
            tl.store(p_kg01, b_kg01.to(kg.dtype.element_ty), mask=m_ck01)
            tl.store(p_kg23, b_kg23.to(kg.dtype.element_ty), mask=m_ck23)


@triton.heuristics({
    'USE_A': lambda args: args['A_log'] is not None,
    'USE_BIAS': lambda args: args['dt_bias'] is not None,
    'USE_LOWER_BOUND': lambda args: args['lower_bound'] is not None,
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
        for num_warps in ([4, 8] if IS_NVIDIA_HOPPER else [4, 2, 8])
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
    A_log,
    dt_bias,
    beta,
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
    SOLVE_DIAG_PRECISION: tl.constexpr,
    SOLVE_DOT_PRECISION: tl.constexpr,
    USE_RECURSIVE_DOUBLING: tl.constexpr,
    USE_GATE: tl.constexpr,
    USE_A: tl.constexpr,
    USE_BIAS: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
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
    o_t = i_tc0 + tl.arange(0, BT)
    o_c0 = i_tc0 + o_i
    o_c1 = i_tc1 + o_i
    o_c2 = i_tc2 + o_i
    o_c3 = i_tc3 + o_i
    o_c01 = i_tc0 + o_j
    o_c23 = i_tc2 + o_j

    m_tc0 = o_c0 < T
    m_tc1 = o_c1 < T
    m_tc2 = o_c2 < T
    m_tc3 = o_c3 < T
    m_tc01 = o_c01 < T
    m_tc23 = o_c23 < T
    m_t = o_t < T
    m_last = o_t == (min(i_tc0 + BT, T) - 1)

    m_Aqk = o_i[:, None] >= o_i[None, :]
    m_Akk = o_i[:, None] > o_i[None, :]
    m_I = o_i[:, None] == o_i[None, :]

    o_k = tl.arange(0, BK)
    m_k = o_k < K
    m_tk = m_t[:, None] & m_k[None, :]

    b_q = tl.load(q + o_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0)
    b_k = tl.load(k + o_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0)
    b_g = tl.load(g + o_t[:, None] * (HV * K) + o_k[None, :], mask=m_tk, other=0.0).to(tl.float32)

    if USE_GATE:
        b_A = exp(tl.load(A_log + i_hv).to(tl.float32)) if USE_A else 1.0
        if USE_BIAS:
            b_bias = tl.load(dt_bias + i_hv * K + o_k, mask=m_k, other=0.0).to(tl.float32)
            b_g = b_g + b_bias[None, :]
        if USE_LOWER_BOUND:
            b_g = lower_bound * tl.sigmoid(b_A * b_g)
        else:
            b_g = -b_A * softplus(b_g)
    b_g = tl.where(m_tk, b_g, 0.0)
    b_g = tl.cumsum(b_g, axis=0) * RCP_LN2

    b_q01, b_q23 = tl.split(tl.permute(tl.reshape(b_q, [2, 2 * BC, BK]), [1, 2, 0]))
    b_k01, b_k23 = tl.split(tl.permute(tl.reshape(b_k, [2, 2 * BC, BK]), [1, 2, 0]))
    b_g01, b_g23 = tl.split(tl.permute(tl.reshape(b_g, [2, 2 * BC, BK]), [1, 2, 0]))
    b_q0, b_q1 = tl.split(tl.permute(tl.reshape(b_q01, [2, BC, BK]), [1, 2, 0]))
    b_k0, b_k1 = tl.split(tl.permute(tl.reshape(b_k01, [2, BC, BK]), [1, 2, 0]))
    b_g0, b_g1 = tl.split(tl.permute(tl.reshape(b_g01, [2, BC, BK]), [1, 2, 0]))

    b_gn0 = tl.sum(tl.where((o_i == 0)[:, None], b_g0, 0.0), axis=0)[None, :]
    b_gm0 = b_g0 - (b_gn0 - 0.5 * (BC - 1) * GATE_SHIFT)
    b_gq0 = tl.where(m_tc0[:, None], exp2(tl.where(m_tc0[:, None], b_gm0, 0.0)), 0.0)
    b_kgt0 = tl.trans(b_k0 * tl.where(m_tc0[:, None], exp2(tl.where(m_tc0[:, None], -b_gm0, 0.0)), 0.0))
    b_Aqk00 = tl.dot(b_q0 * b_gq0, b_kgt0, input_precision=SAFE_GATE_DOT_PRECISION)
    b_Akk00 = tl.dot(b_k0 * b_gq0, b_kgt0, input_precision=SAFE_GATE_DOT_PRECISION)
    p_Aqk00 = Aqk + o_c0[:, None] * (HV * BT) + o_i[None, :]
    tl.store(p_Aqk00, tl.where(m_Aqk, b_Aqk00 * scale, 0.0).to(Aqk.dtype.element_ty), mask=m_tc0[:, None])

    b_b = tl.load(beta + o_t * HV, mask=m_t, other=0.0).to(tl.float32)
    b_b01, b_b23 = tl.split(tl.permute(tl.reshape(b_b[:, None], [2, 2 * BC, 1]), [1, 2, 0]))
    b_b0, b_b1 = tl.split(tl.permute(tl.reshape(b_b01, [2, BC, 1]), [1, 2, 0]))
    b_b2, b_b3 = tl.split(tl.permute(tl.reshape(b_b23, [2, BC, 1]), [1, 2, 0]))

    b_Ai00 = -tl.where(m_Akk, b_Akk00 * b_b0, 0.0)
    if USE_RECURSIVE_DOUBLING:
        b_Ai00 = recursive_doubling_16x16(b_Ai00, SOLVE_DIAG_PRECISION)
    else:
        b_Ai00 = forward_substitution_16x16(None, b_Ai00, i_tc0, T, HV, BC) + m_I

    b_zero = tl.zeros([BC, BC], dtype=tl.float32)
    if i_tc1 < T:
        b_gn1 = tl.sum(tl.where((o_i == 0)[:, None], b_g1, 0.0), axis=0)[None, :]
        b_gm1 = b_g1 - (b_gn1 - 0.5 * (BC - 1) * GATE_SHIFT)
        b_gq1 = tl.where(m_tc1[:, None], exp2(tl.where(m_tc1[:, None], b_gm1, 0.0)), 0.0)
        b_kgt1 = tl.trans(b_k1 * tl.where(m_tc1[:, None], exp2(tl.where(m_tc1[:, None], -b_gm1, 0.0)), 0.0))
        b_Aqk11 = tl.dot(b_q1 * b_gq1, b_kgt1, input_precision=SAFE_GATE_DOT_PRECISION)
        b_Akk11 = tl.dot(b_k1 * b_gq1, b_kgt1, input_precision=SAFE_GATE_DOT_PRECISION)

        b_kgt10 = tl.trans(b_k0 * tl.where(m_tc0[:, None], exp2(tl.where(m_tc0[:, None], b_gn1 - b_g0, 0.0)), 0.0))
        b_gqn1 = tl.where(m_tc1[:, None], exp2(tl.where(m_tc1[:, None], b_g1 - b_gn1, 0.0)), 0.0)
        b_Aqk10 = tl.dot(b_q1 * b_gqn1, b_kgt10)
        b_Akk10 = tl.dot(b_k1 * b_gqn1, b_kgt10)

        p_Aqk10 = Aqk + o_c1[:, None] * (HV * BT) + o_i[None, :]
        p_Aqk11 = Aqk + o_c1[:, None] * (HV * BT) + (BC + o_i)[None, :]
        tl.store(p_Aqk10, (b_Aqk10 * scale).to(Aqk.dtype.element_ty), mask=m_tc1[:, None])
        tl.store(p_Aqk11, tl.where(m_Aqk, b_Aqk11 * scale, 0.0).to(Aqk.dtype.element_ty), mask=m_tc1[:, None])

        b_Akk10 = tl.dot(b_Akk10 * b_b1, b_Ai00, input_precision=SOLVE_DOT_PRECISION)
        b_Ai11 = -tl.where(m_Akk, b_Akk11 * b_b1, 0.0)
        if USE_RECURSIVE_DOUBLING:
            b_Ai11 = recursive_doubling_16x16(b_Ai11, SOLVE_DIAG_PRECISION)
        else:
            b_Ai11 = forward_substitution_16x16(None, b_Ai11, i_tc1, T, HV, BC) + m_I
        b_Ai10 = -tl.dot(b_Ai11, b_Akk10, input_precision=SOLVE_DOT_PRECISION)
    else:
        b_Ai11 = b_zero
        b_Ai10 = b_zero
    b_Ai0 = tl.reshape(tl.permute(tl.join(b_Ai00, b_zero), [0, 2, 1]), [BC, 2 * BC])
    b_Ai1 = tl.reshape(tl.permute(tl.join(b_Ai10, b_Ai11), [0, 2, 1]), [BC, 2 * BC])
    b_Ai01 = tl.reshape(tl.permute(tl.join(b_Ai0, b_Ai1), [2, 0, 1]), [2 * BC, 2 * BC])

    if i_tc2 < T:
        b_q2, b_q3 = tl.split(tl.permute(tl.reshape(b_q23, [2, BC, BK]), [1, 2, 0]))
        b_k2, b_k3 = tl.split(tl.permute(tl.reshape(b_k23, [2, BC, BK]), [1, 2, 0]))
        b_g2, b_g3 = tl.split(tl.permute(tl.reshape(b_g23, [2, BC, BK]), [1, 2, 0]))

        b_gn2 = tl.sum(tl.where((o_i == 0)[:, None], b_g2, 0.0), axis=0)[None, :]
        b_gm2 = b_g2 - (b_gn2 - 0.5 * (BC - 1) * GATE_SHIFT)
        b_gq2 = tl.where(m_tc2[:, None], exp2(tl.where(m_tc2[:, None], b_gm2, 0.0)), 0.0)
        b_kgt2 = tl.trans(b_k2 * tl.where(m_tc2[:, None], exp2(tl.where(m_tc2[:, None], -b_gm2, 0.0)), 0.0))
        b_Aqk22 = tl.dot(b_q2 * b_gq2, b_kgt2, input_precision=SAFE_GATE_DOT_PRECISION)
        b_Akk22 = tl.dot(b_k2 * b_gq2, b_kgt2, input_precision=SAFE_GATE_DOT_PRECISION)

        b_kgt01 = tl.trans(b_k01 * exp2(b_gn2 - b_g01))
        b_gqn23 = tl.where(m_tc23[:, None], exp2(tl.where(m_tc23[:, None], b_g23 - b_gn2, 0.0)), 0.0)
        b_Aqk20 = tl.dot(b_q23 * b_gqn23, b_kgt01)
        b_Akk20 = tl.dot(b_k23 * b_gqn23, b_kgt01)

        p_Aqk20 = Aqk + o_c23[:, None] * (HV * BT) + o_j[None, :]
        p_Aqk22 = Aqk + o_c2[:, None] * (HV * BT) + (2 * BC + o_i)[None, :]
        tl.store(p_Aqk20, (b_Aqk20 * scale).to(Aqk.dtype.element_ty), mask=m_tc23[:, None])
        tl.store(p_Aqk22, tl.where(m_Aqk, b_Aqk22 * scale, 0.0).to(Aqk.dtype.element_ty), mask=m_tc2[:, None])

        b_Ai22 = -tl.where(m_Akk, b_Akk22 * b_b2, 0.0)
        if USE_RECURSIVE_DOUBLING:
            b_Ai22 = recursive_doubling_16x16(b_Ai22, SOLVE_DIAG_PRECISION)
        else:
            b_Ai22 = forward_substitution_16x16(None, b_Ai22, i_tc2, T, HV, BC) + m_I
        if i_tc3 < T:
            b_gn3 = tl.sum(tl.where((o_i == 0)[:, None], b_g3, 0.0), axis=0)[None, :]
            b_gm3 = b_g3 - (b_gn3 - 0.5 * (BC - 1) * GATE_SHIFT)
            b_gq3 = tl.where(m_tc3[:, None], exp2(tl.where(m_tc3[:, None], b_gm3, 0.0)), 0.0)
            b_kgt3 = tl.trans(b_k3 * tl.where(m_tc3[:, None], exp2(tl.where(m_tc3[:, None], -b_gm3, 0.0)), 0.0))
            b_Aqk33 = tl.dot(b_q3 * b_gq3, b_kgt3, input_precision=SAFE_GATE_DOT_PRECISION)
            b_Akk33 = tl.dot(b_k3 * b_gq3, b_kgt3, input_precision=SAFE_GATE_DOT_PRECISION)

            b_kgt32 = tl.trans(b_k2 * exp2(b_gn3 - b_g2))
            b_gqn3 = tl.where(m_tc3[:, None], exp2(tl.where(m_tc3[:, None], b_g3 - b_gn3, 0.0)), 0.0)
            b_Aqk32 = tl.dot(b_q3 * b_gqn3, b_kgt32)
            b_Akk32 = tl.dot(b_k3 * b_gqn3, b_kgt32)

            p_Aqk32 = Aqk + o_c3[:, None] * (HV * BT) + (2 * BC + o_i)[None, :]
            p_Aqk33 = Aqk + o_c3[:, None] * (HV * BT) + (3 * BC + o_i)[None, :]
            tl.store(p_Aqk32, (b_Aqk32 * scale).to(Aqk.dtype.element_ty), mask=m_tc3[:, None])
            tl.store(p_Aqk33, tl.where(m_Aqk, b_Aqk33 * scale, 0.0).to(Aqk.dtype.element_ty), mask=m_tc3[:, None])

            b_Akk32 = tl.dot(b_Akk32 * b_b3, b_Ai22, input_precision=SOLVE_DOT_PRECISION)
            b_Ai33 = -tl.where(m_Akk, b_Akk33 * b_b3, 0.0)
            if USE_RECURSIVE_DOUBLING:
                b_Ai33 = recursive_doubling_16x16(b_Ai33, SOLVE_DIAG_PRECISION)
            else:
                b_Ai33 = forward_substitution_16x16(None, b_Ai33, i_tc3, T, HV, BC) + m_I
            b_Ai32 = -tl.dot(b_Ai33, b_Akk32, input_precision=SOLVE_DOT_PRECISION)
        else:
            b_Ai33 = b_zero
            b_Ai32 = b_zero
        b_Ai2 = tl.reshape(tl.permute(tl.join(b_Ai22, b_zero), [0, 2, 1]), [BC, 2 * BC])
        b_Ai3 = tl.reshape(tl.permute(tl.join(b_Ai32, b_Ai33), [0, 2, 1]), [BC, 2 * BC])
        b_Ai23 = tl.reshape(tl.permute(tl.join(b_Ai2, b_Ai3), [2, 0, 1]), [2 * BC, 2 * BC])
        b_Akk20 = tl.dot(b_Ai23, b_Akk20 * b_b23, input_precision=SOLVE_DOT_PRECISION)
        b_Ai20 = -tl.dot(b_Akk20, b_Ai01, input_precision=SOLVE_DOT_PRECISION)
    else:
        b_Ai23 = tl.zeros([2 * BC, 2 * BC], dtype=tl.float32)
        b_Ai20 = tl.zeros([2 * BC, 2 * BC], dtype=tl.float32)

    p_Akk01 = Akk + o_c01[:, None] * (HV * BT) + o_j[None, :]
    p_Akk02 = Akk + o_c01[:, None] * (HV * BT) + (2 * BC + o_j)[None, :]
    tl.store(p_Akk01, b_Ai01.to(Akk.dtype.element_ty), mask=m_tc01[:, None])
    tl.store(p_Akk02, tl.zeros([2 * BC, 2 * BC], dtype=Akk.dtype.element_ty), mask=m_tc01[:, None])
    if i_tc2 < T:
        p_Akk20 = Akk + o_c23[:, None] * (HV * BT) + o_j[None, :]
        p_Akk23 = Akk + o_c23[:, None] * (HV * BT) + (2 * BC + o_j)[None, :]
        tl.store(p_Akk20, b_Ai20.to(Akk.dtype.element_ty), mask=m_tc23[:, None])
        tl.store(p_Akk23, b_Ai23.to(Akk.dtype.element_ty), mask=m_tc23[:, None])

    b_A01 = b_Ai01.to(k.dtype.element_ty)
    b_A23 = b_Ai23.to(k.dtype.element_ty)
    b_A20 = b_Ai20.to(k.dtype.element_ty)

    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V
        m_cv01 = m_tc01[:, None] & m_v[None, :]
        b_v01 = tl.load(v + o_c01[:, None] * (HV * V) + o_v[None, :], mask=m_cv01, other=0.0)
        b_vb01 = (b_v01 * b_b01).to(b_v01.dtype)
        b_u01 = tl.dot(b_A01, b_vb01)
        tl.store(u + o_c01[:, None] * (HV * V) + o_v[None, :], b_u01.to(u.dtype.element_ty), mask=m_cv01)
        if i_tc2 < T:
            m_cv23 = m_tc23[:, None] & m_v[None, :]
            b_v23 = tl.load(v + o_c23[:, None] * (HV * V) + o_v[None, :], mask=m_cv23, other=0.0)
            b_vb23 = (b_v23 * b_b23).to(b_v23.dtype)
            b_u23 = tl.dot(b_A23, b_vb23, tl.dot(b_A20, b_vb01))
            tl.store(u + o_c23[:, None] * (HV * V) + o_v[None, :], b_u23.to(u.dtype.element_ty), mask=m_cv23)

    b_g_exp = tl.where(m_t[:, None], exp2(b_g), 0.0)
    b_qg = b_q * b_g_exp
    tl.store(qg + o_t[:, None] * (HV * K) + o_k[None, :], b_qg.to(qg.dtype.element_ty), mask=m_tk)

    b_gn = tl.sum(tl.where(m_last[:, None], b_g, 0.0), axis=0)
    if USE_GATE:
        tl.store(gk_last + o_k, b_gn.to(gk_last.dtype.element_ty), mask=m_k)
    else:
        tl.store(gk + o_t[:, None] * (HV * K) + o_k[None, :], b_g.to(gk.dtype.element_ty), mask=m_tk)
    b_kg = b_k * tl.where(m_t[:, None], exp2(tl.where(m_t[:, None], b_gn[None, :] - b_g, 0.0)), 0.0)
    tl.store(kg + o_t[:, None] * (HV * K) + o_k[None, :], b_kg.to(kg.dtype.element_ty), mask=m_tk)

    b_kb = (b_k * b_b[:, None] * b_g_exp).to(b_k.dtype)
    b_kb01, b_kb23 = tl.split(tl.permute(tl.reshape(b_kb, [2, 2 * BC, BK]), [1, 2, 0]))
    b_w01 = tl.dot(b_A01, b_kb01)
    p_w01 = w + o_c01[:, None] * (HV * K) + o_k[None, :]
    tl.store(p_w01, b_w01.to(w.dtype.element_ty), mask=m_tc01[:, None] & m_k[None, :])
    if i_tc2 < T:
        b_w23 = tl.dot(b_A23, b_kb23, tl.dot(b_A20, b_kb01))
        p_w23 = w + o_c23[:, None] * (HV * K) + o_k[None, :]
        tl.store(p_w23, b_w23.to(w.dtype.element_ty), mask=m_tc23[:, None] & m_k[None, :])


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
    chunk_kda_fwd_kernel_wy[(NT, B * HV)](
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
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    use_qg: bool = True,
    use_graph: bool = False,
):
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

    w = torch.empty(B, T, HV, K, device=k.device, dtype=k.dtype)
    u = torch.empty_like(v)
    qg = torch.empty(B, T, HV, K, device=k.device, dtype=k.dtype) if use_qg else None
    kg = torch.empty(B, T, HV, K, device=k.device, dtype=k.dtype)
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
        SOLVE_DOT_PRECISION=SOLVE_TRIL_DOT_PRECISION,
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
    lower_bound: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    use_gate_in_kernel: bool = False,
    use_graph: bool = False,
):
    from fla.ops.kda.chunk_fwd_intra import (
        SOLVE_TRIL_DIAG_PRECISION,
        SOLVE_TRIL_DOT_PRECISION,
        USE_RECURSIVE_DOUBLING,
    )

    B, T, H, K = k.shape
    HV, V = g.shape[2], v.shape[-1]
    BT = chunk_size
    assert BT == 64 and K <= 64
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

    # chunk_kda calls intra with default shift s=2 so query/key anchor matches chunk_kda_fwd_intra
    chunk_kda_fwd_kernel_intra_wy_safe[(B * HV * NT,)](
        q=q,
        k=k,
        v=v,
        g=g,
        A_log=A_log,
        dt_bias=dt_bias,
        beta=beta,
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
        SOLVE_DIAG_PRECISION=SOLVE_TRIL_DIAG_PRECISION,
        SOLVE_DOT_PRECISION=SOLVE_TRIL_DOT_PRECISION,
        USE_RECURSIVE_DOUBLING=USE_RECURSIVE_DOUBLING,
        USE_GATE=use_gate_in_kernel,
        USE_GRAPH=use_graph,
    )
    return w, u, qg, kg, Aqk, Akk, gk, gk_last
