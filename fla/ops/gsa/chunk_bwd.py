# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
import triton
import triton.language as tl

from fla.ops.common.chunk_h import chunk_bwd_dh, chunk_fwd_h
from fla.ops.gla.chunk import chunk_gla_bwd
from fla.ops.utils import prepare_chunk_indices, softmax_bwd
from fla.ops.utils.cache import fla_cache_autotune
from fla.ops.utils.op import exp2, unflatten_program_id
from fla.utils import autotune_cache_kwargs, check_shared_mem


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({}, num_warps=num_warps)
        for num_warps in [2, 4, 8]
    ],
    key=['H', 'V', 'BT', 'IS_VARLEN'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_gsa_bwd_kernel_dA(
    v,
    g,
    do,
    dA,
    chunk_indices,
    cu_seqlens,
    scale,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BV: tl.constexpr,
    NC: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    N_PAIRS: tl.constexpr = NC * (NC + 1) // 2
    i_pair, i_t = unflatten_program_id(N_PAIRS)
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    if NC == 1:
        i_i = 0
        i_j = 0
    else:
        u = i_pair // (NC + 1)
        v_idx = i_pair % (NC + 1)
        i_i = tl.where(v_idx <= u, u, NC - 1 - u)
        i_j = tl.where(v_idx <= u, v_idx, v_idx - u - 1)
    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int64), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    if i_t * BT + i_i * BC >= T:
        return

    o_i = tl.arange(0, BC)
    o_c = i_t * BT + i_i * BC + o_i
    o_jA = i_j * BC + o_i
    m_c = o_c < T
    m_A = m_c[:, None] & (o_jA[None, :] < BT)
    p_dA = dA + (bos * H + i_h) * BT + o_c[:, None] * (H * BT) + o_jA[None, :]

    # [BC, BC]
    b_dA = tl.zeros([BC, BC], dtype=tl.float32)
    if i_i > i_j:
        o_j = i_t * BT + i_j * BC + o_i
        m_j = o_j < T
        for i_v in range(tl.cdiv(V, BV)):
            o_v = i_v * BV + tl.arange(0, BV).to(tl.int64)
            m_v = o_v < V
            m_cv = m_c[:, None] & m_v[None, :]
            m_jv = m_j[:, None] & m_v[None, :]
            p_v = v + (bos * H + i_h) * V + o_j[:, None] * (H * V) + o_v[None, :]
            p_gv = g + (bos * H + i_h) * V + o_j[:, None] * (H * V) + o_v[None, :]
            p_gn = g + (bos + i_t * BT + i_i * BC) * H * V + i_h * V + o_v
            p_g = g + (bos * H + i_h) * V + o_c[:, None] * (H * V) + o_v[None, :]
            p_do = do + (bos * H + i_h) * V + o_c[:, None] * (H * V) + o_v[None, :]
            # [BV,]
            b_gn = tl.load(p_gn, mask=m_v, other=0.0)
            # [BC, BV]
            b_g = tl.load(p_g, mask=m_cv, other=0.0)
            b_do = tl.load(p_do, mask=m_cv, other=0.0)
            b_do = tl.where(m_cv, b_do * exp2(b_g - b_gn[None, :]), 0.0).to(b_do.dtype)
            # [BC, BV]
            b_v = tl.load(p_v, mask=m_jv, other=0.0)
            b_gv = tl.load(p_gv, mask=m_jv, other=0.0)
            b_vg = tl.where(m_jv, b_v * exp2(b_gn[None, :] - b_gv), 0.0).to(b_v.dtype)
            # [BC, BC]
            b_dA = tl.dot(b_do, tl.trans(b_vg), b_dA)
        b_dA *= scale
    else:
        m_dA = o_i[:, None] >= o_i[None, :]
        n_j = min(BC, T - i_t * BT - i_j * BC)
        for i_v in range(tl.cdiv(V, BV)):
            o_v = i_v * BV + tl.arange(0, BV).to(tl.int64)
            m_v = o_v < V
            m_cv = m_c[:, None] & m_v[None, :]
            p_g = g + (bos * H + i_h) * V + o_c[:, None] * (H * V) + o_v[None, :]
            p_do = do + (bos * H + i_h) * V + o_c[:, None] * (H * V) + o_v[None, :]
            p_v = v + (bos + i_t * BT + i_j * BC) * H * V + i_h * V + o_v
            p_gv = g + (bos + i_t * BT + i_j * BC) * H * V + i_h * V + o_v
            # [BC, BV]
            b_g = tl.load(p_g, mask=m_cv, other=0.0)
            b_do = tl.load(p_do, mask=m_cv, other=0.0).to(tl.float32)
            for j in range(0, n_j):
                # [BV,]
                b_v = tl.load(p_v, mask=m_v, other=0.0).to(tl.float32)
                b_gv = tl.load(p_gv, mask=m_v, other=0.0).to(tl.float32)
                # [BC,]
                b_dAj = tl.sum(b_do * b_v[None, :] * exp2(b_g - b_gv[None, :]), 1)
                b_dA = tl.where((o_i == j)[None, :], b_dA + b_dAj[:, None], b_dA)

                p_v += H * V
                p_gv += H * V
        b_dA = tl.where(m_dA, b_dA * scale, 0.0)
    tl.store(p_dA, b_dA.to(dA.dtype.element_ty), mask=m_A)


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [4, 8]
        for num_stages in [2, 3]
    ],
    key=['H', 'K', 'V', 'BT', 'BV', 'IS_VARLEN', 'STATE_V_FIRST'],
    restore_value=['dg'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_gsa_bwd_kernel_dqkvg(
    q,
    k,
    v,
    h,
    g,
    A,
    do,
    dh,
    dq,
    dk,
    dv,
    dg,
    dgv,
    dA,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_tg = i_t
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int64), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos, eos = i_b * T, i_b * T + T

    o_i = tl.arange(0, BT)
    o_t = min(i_t * BT + BT, T)
    m_s = o_i[:, None] >= o_i[None, :]

    o_q = i_t * BT + o_i
    m_q = o_q < T
    m_A = m_q[:, None] & (o_i[None, :] < BT)
    p_dA = dA + (bos * H + i_h) * BT + o_q[:, None] * (H * BT) + o_i[None, :]
    # [BT, BT]
    b_dA = tl.where(m_s, tl.load(p_dA, mask=m_A, other=0.0), 0.0).to(q.dtype.element_ty)

    NV: tl.constexpr = (V + BV - 1) // BV
    for i_v in range(NV):
        o_v = i_v * BV + tl.arange(0, BV).to(tl.int64)
        m_v = o_v < V
        m_qv = m_q[:, None] & m_v[None, :]
        p_v = v + (bos * H + i_h) * V + o_q[:, None] * (H * V) + o_v[None, :]
        p_g = g + (bos * H + i_h) * V + o_q[:, None] * (H * V) + o_v[None, :]
        p_gn = g + (bos + o_t - 1) * H * V + i_h * V + o_v
        p_do = do + (bos * H + i_h) * V + o_q[:, None] * (H * V) + o_v[None, :]

        # [BV,]
        b_gn = tl.load(p_gn, mask=m_v, other=0.0)
        # [BT, BV]
        b_g = tl.load(p_g, mask=m_qv, other=0.0)
        b_v = tl.load(p_v, mask=m_qv, other=0.0)
        b_do = tl.load(p_do, mask=m_qv, other=0.0)
        b_do_g = tl.where(m_qv, b_do * exp2(b_g), 0.0).to(b_do.dtype)
        b_v_gv = tl.where(m_qv, b_v * exp2(b_gn[None, :] - b_g), 0.0).to(b_v.dtype)

        b_A = tl.zeros([BT, BT], dtype=tl.float32)
        b_dv = tl.zeros([BT, BV], dtype=tl.float32)
        b_dg = tl.zeros([BV], dtype=tl.float32)
        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK).to(tl.int64)
            m_k = o_k < K
            m_qk = m_q[:, None] & m_k[None, :]
            p_q = q + (bos * H + i_h) * K + o_q[:, None] * (H * K) + o_k[None, :]
            p_k = k + (bos * H + i_h) * K + o_q[:, None] * (H * K) + o_k[None, :]
            p_dq = dq + (bos * H + i_h) * K + o_q[:, None] * (H * K) + o_k[None, :]
            p_dk = dk + (bos * H + i_h) * K + o_q[:, None] * (H * K) + o_k[None, :]

            b_q = tl.load(p_q, mask=m_qk, other=0.0)
            b_k = tl.load(p_k, mask=m_qk, other=0.0)
            b_A = tl.dot((b_q * scale).to(b_q.dtype), tl.trans(b_k), b_A)

            if STATE_V_FIRST:
                m_h = m_v[:, None] & m_k[None, :]
                p_h = h + (i_tg * H + i_h) * K * V + o_v[:, None] * K + o_k[None, :]
                p_dh = dh + (i_tg * H + i_h) * K * V + o_v[:, None] * K + o_k[None, :]
                b_h = tl.load(p_h, mask=m_h, other=0.0)
                b_dq = tl.dot(b_do_g, b_h.to(b_k.dtype)) * scale
                if V <= BV or i_v == 0:
                    b_dq = tl.dot(b_dA, b_k, b_dq)
                else:
                    b_dq += tl.load(p_dq, mask=m_qk, other=0.0).to(tl.float32)
                tl.store(p_dq, b_dq.to(p_dq.dtype.element_ty), mask=m_qk)

                b_dh = tl.load(p_dh, mask=m_h, other=0.0)
                b_dg += tl.sum(b_h * b_dh, 1)
                b_dh = b_dh.to(b_k.dtype)
                b_dv = tl.dot(b_k, tl.trans(b_dh), b_dv)
                b_dk = tl.dot(b_v_gv, b_dh)
            else:
                m_h = m_k[:, None] & m_v[None, :]
                p_h = h + (i_tg * H + i_h) * K * V + o_k[:, None] * V + o_v[None, :]
                p_dh = dh + (i_tg * H + i_h) * K * V + o_k[:, None] * V + o_v[None, :]
                b_h = tl.load(p_h, mask=m_h, other=0.0)
                b_dq = tl.dot(b_do_g, tl.trans(b_h).to(b_k.dtype)) * scale
                if V <= BV or i_v == 0:
                    b_dq = tl.dot(b_dA, b_k, b_dq)
                else:
                    b_dq += tl.load(p_dq, mask=m_qk, other=0.0).to(tl.float32)
                tl.store(p_dq, b_dq.to(p_dq.dtype.element_ty), mask=m_qk)

                b_dh = tl.load(p_dh, mask=m_h, other=0.0)
                b_dg += tl.sum(b_h * b_dh, 0)
                b_dh = b_dh.to(b_k.dtype)
                b_dv = tl.dot(b_k, b_dh, b_dv)
                b_dk = tl.dot(b_v_gv, tl.trans(b_dh))

            if V <= BV or i_v == 0:
                b_dk = tl.dot(tl.trans(b_dA).to(b_k.dtype), b_q, b_dk)
            else:
                b_dk += tl.load(p_dk, mask=m_qk, other=0.0).to(tl.float32)
            tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), mask=m_qk)

        if V <= BV or i_v == 0:
            p_A = A + (bos * H + i_h) * BT + o_q[:, None] * (H * BT) + o_i[None, :]
            b_A = tl.where(m_s, b_A, 0.0)
            tl.store(p_A, b_A.to(p_A.dtype.element_ty), mask=m_A)

        # reload g and v instead of keeping FP32 g live across the i_k loop to avoid register spills
        b_g = tl.load(p_g, mask=m_qv, other=0.0)
        b_v = tl.load(p_v, mask=m_qv, other=0.0)
        b_dv = tl.where(m_qv, b_dv * exp2(b_gn[None, :] - b_g), 0.0)
        b_dg = b_dg * exp2(b_gn) + tl.sum(b_dv * b_v, 0)

        p_dv = dv + (bos * H + i_h) * V + o_q[:, None] * (H * V) + o_v[None, :]
        p_dg = dg + (bos * H + i_h) * V + o_q[:, None] * (H * V) + o_v[None, :]
        tl.store(p_dv, b_dv.to(p_dv.dtype.element_ty), mask=m_qv)
        b_dg_out = tl.load(p_dg, mask=m_qv, other=0.0).to(tl.float32) + b_dg[None, :]
        tl.store(p_dg, b_dg_out.to(p_dg.dtype.element_ty), mask=m_qv)


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=2)
        for num_warps in [2, 4, 8]
    ],
    key=['H', 'V', 'BT', 'IS_VARLEN'],
    restore_value=['dv', 'dg'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_gsa_bwd_kernel_intra_dvg(
    v,
    g,
    o,
    A,
    do,
    dv,
    dg,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BV: tl.constexpr,
    NC: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_v, i_t = unflatten_program_id(tl.cdiv(V, BV))
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int64), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    o_i = tl.arange(0, BC)
    o_v = i_v * BV + tl.arange(0, BV).to(tl.int64)
    m_v = o_v < V
    b_dg_acc = tl.zeros([BV], dtype=tl.float32)

    for i_i in range(NC - 1, -1, -1):
        if i_t * BT + i_i * BC < T:
            o_c = i_t * BT + i_i * BC + o_i
            m_c = o_c < T
            m_cv = m_c[:, None] & m_v[None, :]
            p_gv = g + (bos * H + i_h) * V + o_c[:, None] * (H * V) + o_v[None, :]
            p_gn = g + (bos + min(i_t * BT + i_i * BC + BC, T) - 1) * H * V + i_h * V + o_v
            # [BV,]
            b_gn = tl.load(p_gn, mask=m_v, other=0.0)
            # [BC, BV]
            b_gv = tl.load(p_gv, mask=m_cv, other=0.0)
            b_dv = tl.zeros([BC, BV], dtype=tl.float32)
            o_iA = i_i * BC + o_i
            for i_j in range(i_i + 1, NC):
                if i_t * BT + i_j * BC < T:
                    o_j = i_t * BT + i_j * BC + o_i
                    m_j = o_j < T
                    m_jv = m_j[:, None] & m_v[None, :]
                    m_A = m_j[:, None] & (o_iA[None, :] < BT)
                    p_g = g + (bos * H + i_h) * V + o_j[:, None] * (H * V) + o_v[None, :]
                    p_A = A + (bos * H + i_h) * BT + o_j[:, None] * (H * BT) + o_iA[None, :]
                    p_do = do + (bos * H + i_h) * V + o_j[:, None] * (H * V) + o_v[None, :]
                    # [BC, BV]
                    b_g = tl.load(p_g, mask=m_jv, other=0.0)
                    b_do = tl.load(p_do, mask=m_jv, other=0.0) * tl.where(m_j[:, None], exp2(b_g - b_gn[None, :]), 0.0)
                    # [BC, BC]
                    b_A = tl.load(p_A, mask=m_A, other=0.0)
                    # [BC, BV]
                    b_dv = tl.dot(tl.trans(b_A), b_do.to(b_A.dtype), b_dv)
            b_dv *= exp2(b_gn[None, :] - b_gv)

            p_g = g + (bos + i_t * BT + i_i * BC) * H * V + i_h * V + o_v
            p_A = A + (bos + i_t * BT + i_i * BC) * H * BT + i_h * BT + i_i * BC + o_i
            p_do = do + (bos + i_t * BT + i_i * BC) * H * V + i_h * V + o_v
            for j in range(0, min(BC, T - i_t * BT - i_i * BC)):
                # [BC,]
                b_A = tl.load(p_A)
                # [BV,]
                b_g = tl.load(p_g, mask=m_v, other=0.0)
                b_do = tl.load(p_do, mask=m_v, other=0.0)
                # [BC, BV]
                m_i = o_i[:, None] <= j
                b_dv += tl.where(m_i, exp2(b_g[None, :] - b_gv) * b_A[:, None] * b_do[None, :], 0.0)

                p_g += H * V
                p_A += H * BT
                p_do += H * V

            p_o = o + (bos * H + i_h) * V + o_c[:, None] * (H * V) + o_v[None, :]
            p_v = v + (bos * H + i_h) * V + o_c[:, None] * (H * V) + o_v[None, :]
            p_do = do + (bos * H + i_h) * V + o_c[:, None] * (H * V) + o_v[None, :]
            p_dv = dv + (bos * H + i_h) * V + o_c[:, None] * (H * V) + o_v[None, :]
            p_dg = dg + (bos * H + i_h) * V + o_c[:, None] * (H * V) + o_v[None, :]

            b_o = tl.load(p_o, mask=m_cv, other=0.0).to(tl.float32)
            b_v = tl.load(p_v, mask=m_cv, other=0.0).to(tl.float32)
            b_do = tl.load(p_do, mask=m_cv, other=0.0).to(tl.float32)
            b_dv = b_dv + tl.load(p_dv, mask=m_cv, other=0.0).to(tl.float32)
            b_dg_local = tl.where(m_cv, b_o * b_do - b_v * b_dv, 0.0)
            b_dg = tl.load(p_dg, mask=m_cv, other=0.0).to(tl.float32)
            b_dg = b_dg + tl.cumsum(b_dg_local, axis=0, reverse=True) + b_dg_acc[None, :]
            b_dg_acc += tl.sum(b_dg_local, axis=0)
            tl.store(p_dv, b_dv.to(p_dv.dtype.element_ty), mask=m_cv)
            tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), mask=m_cv)


def chunk_gsa_bwd_k(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    h: torch.Tensor,
    h0: torch.Tensor,
    o: torch.Tensor,
    do: torch.Tensor,
    dht: torch.Tensor,
    dg: torch.Tensor,
    scale: float = 1.,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
):
    B, T, H, K, V = *k.shape, v.shape[-1]
    BT = chunk_size
    BC = min(16, BT)
    BV = min(64, max(16, triton.next_power_of_2(V)))
    BV_dqkvg = 128 if (64 < V <= 128 and q.dtype != torch.float32 and check_shared_mem('ampere')) else BV
    BK = min(32, triton.next_power_of_2(K))

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    NC = triton.cdiv(BT, BC)

    if h is None:
        h, _ = chunk_fwd_h(
            k=k,
            v=v,
            g=None,
            gk=None,
            gv=g,
            h0=h0,
            output_final_state=False,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
            chunk_size=BT,
            states_in_fp32=False,
            chunk_indices=chunk_indices,
        )
    dh, dh0 = chunk_bwd_dh(
        q=q,
        k=k,
        v=v,
        do=do,
        h0=h0,
        dht=dht,
        scale=scale,
        g=None,
        gk=None,
        gv=g,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        chunk_size=BT,
        states_in_fp32=True,
        chunk_indices=chunk_indices,
    )
    # only the causal lower triangle of dA is written; upper entries are masked on read in dqkvg
    dA = q.new_empty(B, T, H, BT)
    grid = (NT * NC * (NC + 1) // 2, B * H)
    chunk_gsa_bwd_kernel_dA[grid](
        v=v,
        g=g,
        do=do,
        dA=dA,
        chunk_indices=chunk_indices,
        cu_seqlens=cu_seqlens,
        scale=scale,
        T=T,
        B=B,
        H=H,
        V=V,
        BT=BT,
        BC=BC,
        BV=BV,
        NC=NC,
    )

    A = do.new_empty(B, T, H, BT)
    dq = torch.empty_like(q) if BV_dqkvg >= V else q.new_empty(B, T, H, K, dtype=torch.float)
    dk = k.new_empty(B, T, H, K) if BV_dqkvg >= V else k.new_empty(B, T, H, K, dtype=torch.float)
    dv = v.new_empty(B, T, H, V)
    if dg.dtype != torch.float or not dg.is_contiguous():
        dg = dg.to(torch.float).contiguous()
    grid = (NT, B * H)
    chunk_gsa_bwd_kernel_dqkvg[grid](
        q=q,
        k=k,
        v=v,
        h=h,
        g=g,
        A=A,
        do=do,
        dh=dh,
        dq=dq,
        dk=dk,
        dv=dv,
        dg=dg,
        dgv=dg,
        dA=dA,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        T=T,
        B=B,
        H=H,
        K=K,
        V=V,
        BT=BT,
        BK=BK,
        BV=BV_dqkvg,
        STATE_V_FIRST=state_v_first,
    )
    del dA
    if dq.dtype != q.dtype:
        dq, dk = dq.to(q.dtype), dk.to(k.dtype)

    grid = (triton.cdiv(V, BV) * NT, B * H)
    chunk_gsa_bwd_kernel_intra_dvg[grid](
        v=v,
        g=g,
        o=o,
        A=A,
        do=do,
        dv=dv,
        dg=dg,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        V=V,
        BT=BT,
        BC=BC,
        BV=BV,
        NC=NC,
    )
    del A

    return dq, dk, dv, dg, dh0


def chunk_gsa_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    s: torch.Tensor,
    g: torch.Tensor,
    ok: torch.Tensor,
    p: torch.Tensor,
    A: torch.Tensor,
    h: tuple[torch.Tensor, torch.Tensor],
    initial_state: tuple[torch.Tensor, torch.Tensor] | None,
    scale: float,
    do: torch.Tensor,
    dht: tuple[torch.Tensor, torch.Tensor],
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
):
    hk0, hv0 = None, None
    if initial_state is not None:
        hk0, hv0 = initial_state

    hk, hv = h
    dhkt, dhvt = dht

    qv = p.to(q.dtype)
    dqv, dsv, dv, dg, dhv0 = chunk_gla_bwd(
        q=qv,
        k=s,
        v=v,
        g=None,
        g_cumsum=g,
        scale=1.,
        initial_state=hv0,
        h=hv,
        A=A,
        do=do,
        dht=dhvt,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
    )

    dok = softmax_bwd(p, dqv, dtype=ok.dtype)

    dq, dk, dsk, dg, dhk0 = chunk_gsa_bwd_k(
        q=q,
        k=k,
        v=s,
        g=g,
        h=hk,
        h0=hk0,
        o=ok,
        do=dok,
        dht=dhkt,
        dg=dg,
        scale=scale,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
    )

    ds = dsv.add_(dsk)
    dg = dg.to(s.dtype)
    return dq, dk, dv, ds, dg, dhk0, dhv0
