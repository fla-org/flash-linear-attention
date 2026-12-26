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
from fla.ops.utils import softmax_bwd, softmax_fwd
from fla.ops.utils.logcumsumexp import logcumsumexp_fwd_kernel
from fla.ops.utils.op import exp, unflatten_program_id
from fla.utils import input_guard


@triton.jit(do_not_specialize=['T', 'NT'])
def chunk_abc_fwd_kernel_h(
    k,
    v,
    z,
    z0,
    h,
    h0,
    ht,
    T,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NT,
    NORMK: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
):
    i_v, i_k, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64), tl.program_id(2).to(tl.int64)

    o_k = i_k * BK + tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    m_kv = (o_k[:, None] < K) & (o_v[None, :] < V)
    b_h = tl.zeros([BK, BV], dtype=tl.float32)
    if USE_INITIAL_STATE:
        p_h0 = h0 + i_bh * K * V + o_k[:, None] * V + o_v[None, :]
        b_h += tl.load(p_h0, mask=m_kv, other=0.0).to(tl.float32)
    # rescale the prefix state to the first token's normalizer before storing the first tile.
    if NORMK:
        p_z0 = z + i_bh * T*K + o_k
        b_zp = tl.load(p_z0, mask=o_k < K, other=0.0).to(tl.float32)
        if z0 is not None:
            b_prev = tl.load(z0 + i_bh * K + o_k, mask=o_k < K, other=0.0)
            b_h *= exp(b_prev - b_zp)[:, None]
    else:
        p_z0 = z + i_bh * T*V + o_v
        b_zp = tl.load(p_z0, mask=o_v < V, other=0.0).to(tl.float32)
        if z0 is not None:
            b_prev = tl.load(z0 + i_bh * V + o_v, mask=o_v < V, other=0.0)
            b_h *= exp(b_prev - b_zp)[None, :]
    for i_t in range(NT):
        o_t = i_t.to(tl.int64) * BT + tl.arange(0, BT)
        m_kt = (o_k[:, None] < K) & (o_t[None, :] < T)
        m_tv = (o_t[:, None] < T) & (o_v[None, :] < V)
        p_k = k + i_bh * T*K + o_k[:, None] + o_t[None, :] * K
        p_v = v + i_bh * T*V + o_t[:, None] * V + o_v[None, :]
        p_h = h + i_bh * NT*K*V + i_t * K * V + o_k[:, None] * V + o_v[None, :]

        tl.store(p_h, b_h.to(p_h.dtype.element_ty), mask=m_kv)
        # [BK, BT]
        b_k = tl.load(p_k, mask=m_kt, other=0.0)
        # [BT, BV]
        b_v = tl.load(p_v, mask=m_tv, other=0.0)
        if NORMK:
            # the last row of the chunk, which is row T - 1 for a partial last chunk
            o_zc = (tl.minimum(i_t * BT + BT, T) - 1).to(tl.int64) * K + i_k * BK + tl.arange(0, BK)
            p_zc = z + i_bh * T*K + o_zc
            # [BK,]
            b_zc = tl.load(p_zc, mask=o_zc < T*K, other=0.0)
            b_r, b_zp = exp(b_zp - b_zc), b_zc
            # [BK, BV]
            b_h = b_h * b_r[:, None]
            b_k = exp(b_k - b_zc[:, None]).to(b_k.dtype)
        else:
            # the last row of the chunk, which is row T - 1 for a partial last chunk
            o_zc = (tl.minimum(i_t * BT + BT, T) - 1).to(tl.int64) * V + i_v * BV + tl.arange(0, BV)
            p_zc = z + i_bh * T*V + o_zc
            # [BV,]
            b_zc = tl.load(p_zc, mask=o_zc < T*V, other=0.0)
            b_r, b_zp = exp(b_zp - b_zc), b_zc
            # [BK, BV]
            b_h = b_h * b_r[None, :]
            b_v = exp(b_v - b_zc[None, :]).to(b_v.dtype)
        # [BK, BV]
        b_h = tl.dot(b_k, b_v, b_h, allow_tf32=False)

    if STORE_FINAL_STATE:
        p_ht = ht + i_bh * K * V + o_k[:, None] * V + o_v[None, :]
        tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=m_kv)


@triton.jit(do_not_specialize=['T'])
def chunk_abc_fwd_kernel_intra_K(
    v,
    z,
    o,
    A,
    T,
    V: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BV: tl.constexpr,
    NC: tl.constexpr,
):
    NV = tl.cdiv(V, BV)
    i_v, i_c, i_bh = tl.program_id(0).to(tl.int64) % NV, tl.program_id(0).to(tl.int64) // NV, tl.program_id(1).to(tl.int64)
    i_t, i_i = i_c // NC, i_c % NC

    o_r = i_t * BT + i_i * BC + tl.arange(0, BC)
    o_v = i_v * BV + tl.arange(0, BV)
    m_rv = (o_r[:, None] < T) & (o_v[None, :] < V)
    o_zn = (i_t * BT + i_i * BC) * V + o_v
    p_z = z + i_bh * T*V + o_r[:, None] * V + o_v[None, :]
    p_zn = z + i_bh * T*V + o_zn
    # [BV,]
    b_zn = tl.load(p_zn, mask=o_zn < T*V, other=0.0)
    # [BC, BV]
    b_o = tl.zeros([BC, BV], dtype=tl.float32)
    for i_j in range(0, i_i):
        o_vr = i_t * BT + i_j * BC + tl.arange(0, BC)
        o_Aj = i_j * BC + tl.arange(0, BC)
        m_vr = (o_vr[:, None] < T) & (o_v[None, :] < V)
        m_A = (o_r[:, None] < T) & (o_Aj[None, :] < BT)
        p_A = A + i_bh * T * BT + o_r[:, None] * BT + o_Aj[None, :]
        p_v = v + i_bh * T*V + o_vr[:, None] * V + o_v[None, :]
        # [BC, BV]
        b_v = tl.load(p_v, mask=m_vr, other=0.0)
        # [BC, BC]
        b_A = tl.load(p_A, mask=m_A, other=0.0)
        b_o = tl.dot(b_A, exp(b_v - b_zn[None, :]).to(b_v.dtype), b_o, allow_tf32=False)
    b_z = tl.load(p_z, mask=m_rv, other=0.0)
    b_o *= exp(b_zn[None, :] - b_z)

    o_i = tl.arange(0, BC)
    o_A = i_bh * T * BT + (i_t * BT + i_i * BC + tl.arange(0, BC)) * BT + i_i * BC
    m_A = (i_t * BT + i_i * BC + tl.arange(0, BC)) < T
    for j in range(0, BC):
        o_vj = (i_t * BT + i_i * BC + j) * V + o_v
        p_vj = v + i_bh * T*V + o_vj
        # [BC,]
        b_A = tl.load(A + o_A + j, mask=m_A, other=0)
        # [BV,]
        b_v = tl.load(p_vj, mask=o_vj < T*V, other=0.0).to(tl.float32)
        # [BC, BV]
        # avoid 0 * inf = inf
        m_i = o_i[:, None] >= j
        b_o += tl.where(m_i, b_A[:, None] * exp(b_v[None, :] - b_z), 0)
    p_o = o + i_bh * T*V + o_r[:, None] * V + o_v[None, :]
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_rv)


@triton.jit(do_not_specialize=['T', 'NT'])
def chunk_abc_fwd_kernel_K(
    q,
    k,
    z,
    h,
    o,
    A,
    scale,
    T,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NT,
):
    i_v, i_t = unflatten_program_id(tl.cdiv(V, BV))
    i_bh = tl.program_id(1).to(tl.int64)
    i_p = tl.maximum(i_t * BT - 1, 0)

    o_i = tl.arange(0, BT)
    m_s = o_i[:, None] >= o_i[None, :]

    o_t = i_t * BT + tl.arange(0, BT)
    o_v = i_v * BV + tl.arange(0, BV)
    m_t = o_t < T
    m_tv = m_t[:, None] & (o_v[None, :] < V)
    b_o = tl.zeros([BT, BV], dtype=tl.float32)
    b_A = tl.zeros([BT, BT], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_tk = m_t[:, None] & (o_k[None, :] < K)
        m_kt = (o_k[:, None] < K) & m_t[None, :]
        m_kv = (o_k[:, None] < K) & (o_v[None, :] < V)
        p_q = q + i_bh * T*K + o_t[:, None] * K + o_k[None, :]
        p_k = k + i_bh * T*K + o_k[:, None] + o_t[None, :] * K
        p_h = h + i_bh * NT*K*V + i_t * K * V + o_k[:, None] * V + o_v[None, :]

        # [BT, BK]
        b_q = tl.load(p_q, mask=m_tk, other=0.0)
        b_q = (b_q * scale).to(b_q.dtype)
        # [BK, BT]
        b_k = tl.load(p_k, mask=m_kt, other=0.0)
        # [BK, BV]
        b_h = tl.load(p_h, mask=m_kv, other=0.0)
        # [BT, BV]
        b_o = tl.dot(b_q, b_h, b_o, allow_tf32=False)
        # [BT, BT]
        b_A = tl.dot(b_q, b_k, b_A, allow_tf32=False)
    p_z = z + i_bh * T*V + o_t[:, None] * V + o_v[None, :]
    p_o = o + i_bh * T*V + o_t[:, None] * V + o_v[None, :]
    # [BT, BV]
    b_z = tl.load(p_z, mask=m_tv, other=0.0)
    # [BT, BV]
    o_zp = i_p * V + o_v
    p_zp = z + i_bh * T*V + o_zp
    b_zp = tl.load(p_zp, mask=o_zp < T*V, other=0.0)
    b_o = b_o * exp(b_zp[None, :] - b_z)
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_tv)

    o_A = tl.arange(0, BT)
    m_AT = m_t[:, None] & (o_A[None, :] < BT)
    p_A = A + i_bh * T * BT + o_t[:, None] * BT + o_A[None, :]
    # [BT, BT]
    b_A = tl.where(m_s, b_A, 0.)
    if i_v == 0:
        tl.store(p_A, b_A.to(p_A.dtype.element_ty), mask=m_AT)


@triton.jit(do_not_specialize=['T'])
def chunk_abc_fwd_kernel_intra_V(
    q,
    k,
    z,
    A,
    scale,
    T,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    NC: tl.constexpr,
):
    NK = tl.cdiv(K, BK)
    i_k, i_c, i_bh = tl.program_id(0).to(tl.int64) % NK, tl.program_id(0).to(tl.int64) // NK, tl.program_id(1).to(tl.int64)
    i_t, i_i, i_j = i_c // (NC * NC), (i_c % (NC * NC)) // NC, (i_c % (NC * NC)) % NC
    n_bh = tl.num_programs(1).to(tl.int64)

    o_q = i_t * BT + i_i * BC + tl.arange(0, BC)
    o_k = i_k * BK + tl.arange(0, BK)
    m_qk = (o_q[:, None] < T) & (o_k[None, :] < K)
    if i_i > i_j:
        o_kj = i_t * BT + i_j * BC + tl.arange(0, BC)
        o_Aj = i_j * BC + tl.arange(0, BC)
        o_zn = (i_t * BT + i_i * BC) * K + o_k
        p_q = q + i_bh * T*K + o_q[:, None] * K + o_k[None, :]
        p_k = k + i_bh * T*K + o_k[:, None] + o_kj[None, :] * K
        p_z = z + i_bh * T*K + o_q[:, None] * K + o_k[None, :]
        p_A = A + (i_k*n_bh+i_bh)*T*BT + o_q[:, None] * BT + o_Aj[None, :]
        p_zn = z + i_bh * T*K + o_zn
        # [BK,]
        b_zn = tl.load(p_zn, mask=o_zn < T*K, other=0.0)
        # [BC, BK]
        b_q = tl.load(p_q, mask=m_qk, other=0.0)
        b_z = tl.load(p_z, mask=m_qk, other=0.0)
        b_q = (b_q * exp(b_zn[None, :] - b_z) * scale).to(b_q.dtype)
        # [BK, BC]
        b_k = tl.load(p_k, mask=(o_k[:, None] < K) & (o_kj[None, :] < T), other=0.0)
        b_k = exp(b_k - b_zn[:, None]).to(b_k.dtype)
        # [BC, BC]
        b_A = tl.dot(b_q, b_k, allow_tf32=False)
        tl.store(p_A, b_A.to(A.dtype.element_ty), mask=(o_q[:, None] < T) & (o_Aj[None, :] < BT))
    elif i_i == i_j:
        p_q = q + i_bh * T*K + o_q[:, None] * K + o_k[None, :]
        p_z = z + i_bh * T*K + o_q[:, None] * K + o_k[None, :]
        # [BC, BK]
        b_q = tl.load(p_q, mask=m_qk, other=0.0)
        b_z = tl.load(p_z, mask=m_qk, other=0.0)

        o_i = tl.arange(0, BC)
        o_A = (i_bh + i_k * n_bh) * T * BT + (i_t * BT + i_i * BC + tl.arange(0, BC)) * BT + i_j * BC
        m_A = (i_t * BT + i_i * BC + tl.arange(0, BC)) < T
        for j in range(0, BC):
            o_kj = (i_t * BT + i_j * BC + j) * K + o_k
            p_kj = k + i_bh * T*K + o_kj
            # [BK,]
            b_k = tl.load(p_kj, mask=o_kj < T*K, other=0.0).to(tl.float32)
            # [BC,]
            b_A = tl.sum(b_q * exp(b_k[None, :] - b_z) * scale, 1)
            b_A = tl.where(o_i >= j, b_A, 0.)
            tl.store(A + o_A + j, b_A.to(b_q.dtype), mask=m_A)


@triton.jit(do_not_specialize=['T', 'NT'])
def chunk_abc_fwd_kernel_V(
    q,
    v,
    z,
    h,
    o,
    A,
    scale,
    T,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NT,
):
    i_v, i_t = unflatten_program_id(tl.cdiv(V, BV))
    i_bh = tl.program_id(1).to(tl.int64)
    i_p = tl.maximum(i_t * BT - 1, 0)

    o_t = i_t * BT + tl.arange(0, BT)
    o_v = i_v * BV + tl.arange(0, BV)
    m_t = o_t < T
    m_tv = m_t[:, None] & (o_v[None, :] < V)
    b_o = tl.zeros([BT, BV], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_tk = m_t[:, None] & (o_k[None, :] < K)
        m_kv = (o_k[:, None] < K) & (o_v[None, :] < V)
        o_zp = i_p * K + o_k
        p_q = q + i_bh * T*K + o_t[:, None] * K + o_k[None, :]
        p_z = z + i_bh * T*K + o_t[:, None] * K + o_k[None, :]
        p_h = h + i_bh * NT*K*V + i_t * K * V + o_k[:, None] * V + o_v[None, :]
        p_zp = z + i_bh * T*K + o_zp

        # [BT, BK]
        b_q = tl.load(p_q, mask=m_tk, other=0.0)
        b_q = (b_q * scale).to(b_q.dtype)
        # [BT, BK]
        b_z = tl.load(p_z, mask=m_tk, other=0.0)
        # [BT, BK]
        b_zp = tl.load(p_zp, mask=o_zp < T*K, other=0.0)
        b_q = (b_q * exp(b_zp[None, :] - b_z)).to(b_q.dtype)
        # [BK, BV]
        b_h = tl.load(p_h, mask=m_kv, other=0.0)
        # works but dkw, owing to divine benevolence
        # [BT, BV]
        if i_k >= 0:
            b_o = tl.dot(b_q, b_h, b_o, allow_tf32=False)
    p_v = v + i_bh * T*V + o_t[:, None] * V + o_v[None, :]
    p_o = o + i_bh * T*V + o_t[:, None] * V + o_v[None, :]
    o_A = tl.arange(0, BT)
    m_AT = m_t[:, None] & (o_A[None, :] < BT)
    p_A = A + i_bh * T * BT + o_t[:, None] * BT + o_A[None, :]
    # [BT, BV]
    b_v = tl.load(p_v, mask=m_tv, other=0.0)
    # [BT, BT]
    b_A = tl.load(p_A, mask=m_AT, other=0.0)
    b_o = tl.dot(b_A.to(b_v.dtype), b_v, b_o, allow_tf32=False)
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_tv)


@triton.jit(do_not_specialize=['T', 'NT'])
def chunk_abc_bwd_kernel_dh(
    q,
    z,
    do,
    dh,
    scale,
    T,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NT,
    NORMK: tl.constexpr,
):
    i_k, i_v, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64), tl.program_id(2).to(tl.int64)

    o_k = i_k * BK + tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    m_kv = (o_k[:, None] < K) & (o_v[None, :] < V)
    b_dh = tl.zeros([BK, BV], dtype=tl.float32)
    b_zp = tl.full([BK if NORMK else BV], float('inf'), dtype=tl.float32)
    for i_t in range(NT - 1, -1, -1):
        i_p = tl.maximum(i_t * BT - 1, 0)
        o_t = i_t.to(tl.int64) * BT + tl.arange(0, BT)
        m_t = o_t < T
        m_kt = (o_k[:, None] < K) & m_t[None, :]
        m_tv = m_t[:, None] & (o_v[None, :] < V)
        p_q = q + i_bh * T*K + o_k[:, None] + o_t[None, :] * K
        p_do = do + i_bh * T*V + o_t[:, None] * V + o_v[None, :]
        p_dh = dh + i_bh * NT*K*V + i_t * K*V + o_k[:, None] * V + o_v[None, :]

        # [BK, BT]
        b_q = tl.load(p_q, mask=m_kt, other=0.0)
        b_q = (b_q * scale).to(b_q.dtype)
        # [BT, BV]
        b_do = tl.load(p_do, mask=m_tv, other=0.0)

        tl.store(p_dh, b_dh.to(p_dh.dtype.element_ty), mask=m_kv)
        if NORMK:
            o_zc = i_p.to(tl.int64) * K + o_k
            p_z = z + i_bh * T*K + o_k[:, None] + o_t[None, :] * K
            p_zc = z + i_bh * T*K + o_zc
            # [BK,]
            b_zc = tl.load(p_zc, mask=o_k < K, other=0.0)
            b_r, b_zp = exp(b_zc - b_zp), b_zc
            # [BK, BT]
            b_z = tl.load(p_z, mask=m_kt, other=float('inf'))
            b_q = (b_q * exp(b_zc[:, None] - b_z)).to(b_q.dtype)
            # [BK, BV]
            b_dh = b_dh * b_r[:, None]
        else:
            o_zc = i_p.to(tl.int64) * V + o_v
            p_z = z + i_bh * T*V + o_t[:, None] * V + o_v[None, :]
            p_zc = z + i_bh * T*V + o_zc
            # [BV,]
            b_zc = tl.load(p_zc, mask=o_v < V, other=0.0)
            b_r, b_zp = exp(b_zc - b_zp), b_zc
            # [BT, BV]
            b_z = tl.load(p_z, mask=m_tv, other=float('inf'))
            b_do = (b_do * exp(b_zc[None, :] - b_z)).to(b_do.dtype)
            # [BK, BV]
            b_dh = b_dh * b_r[None, :]
        # [BK, BV]
        b_dh = tl.dot(b_q, b_do, b_dh, allow_tf32=False)


@triton.jit(do_not_specialize=['T', 'NT'])
def chunk_abc_bwd_kernel_V(
    k,
    v,
    z,
    h,
    A,
    do,
    dh,
    dq,
    dk,
    dv,
    dA,
    scale,
    T,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NT,
):
    i_k, i_t = unflatten_program_id(tl.cdiv(K, BK))
    i_bh = tl.program_id(1).to(tl.int64)
    i_p = tl.maximum(i_t * BT - 1, 0)
    n_bh = tl.num_programs(1).to(tl.int64)

    o_t = i_t * BT + tl.arange(0, BT)
    o_k = i_k * BK + tl.arange(0, BK)
    m_t = o_t < T
    m_tk = m_t[:, None] & (o_k[None, :] < K)
    o_zc = (tl.minimum(i_t * BT + BT, T) - 1).to(tl.int64) * K + o_k
    o_A = tl.arange(0, BT)
    m_AT = (o_A[:, None] < BT) & m_t[None, :]
    p_k = k + i_bh * T*K + o_t[:, None] * K + o_k[None, :]
    p_zc = z + i_bh * T*K + o_zc
    p_A = A + i_bh * T * BT + o_A[:, None] + o_t[None, :] * BT

    # [BK,]
    b_zc = tl.load(p_zc, mask=o_k < K, other=0.0)
    # [BT, BK]
    b_k = tl.load(p_k, mask=m_tk, other=0.0)
    b_k = exp(b_k - b_zc[None, :]).to(b_k.dtype)
    # [BT, BT]
    b_A = tl.load(p_A, mask=m_AT, other=0.0)

    b_dq = tl.zeros([BT, BK], dtype=tl.float32)
    b_dk = tl.zeros([BT, BK], dtype=tl.float32)
    b_dA = tl.zeros([BT, BT], dtype=tl.float32)
    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_tv = m_t[:, None] & (o_v[None, :] < V)
        m_h = (o_v[:, None] < V) & (o_k[None, :] < K)
        m_kv = (o_k[:, None] < K) & (o_v[None, :] < V)
        p_v = v + i_bh * T*V + o_t[:, None] * V + o_v[None, :]
        p_h = h + i_bh * NT*K*V + i_t * V * K + o_v[:, None] + o_k[None, :] * V
        p_do = do + i_bh * T*V + o_t[:, None] * V + o_v[None, :]
        p_dh = dh + i_bh * NT*K*V + i_t * K*V + o_k[:, None] * V + o_v[None, :]
        p_dv = dv + (i_k*n_bh+i_bh) * T*V + o_t[:, None] * V + o_v[None, :]

        # [BT, BV]
        b_v = tl.load(p_v, mask=m_tv, other=0.0)
        # [BV, BK]
        b_h = tl.load(p_h, mask=m_h, other=0.0)
        # [BT, BV]
        b_do = tl.load(p_do, mask=m_tv, other=0.0)
        # [BK, BV]
        b_dh = tl.load(p_dh, mask=m_kv, other=0.0)

        # [BT, BV]
        b_dv = tl.dot(b_k, b_dh, allow_tf32=False)
        if i_k == 0:
            b_dv = tl.dot(b_A.to(b_do.dtype), b_do, b_dv, allow_tf32=False)
        b_do = (b_do * scale).to(b_do.dtype)
        tl.store(p_dv, b_dv.to(p_dv.dtype.element_ty), mask=m_tv)
        # [BT, BT]
        b_dA = tl.dot(b_do, tl.trans(b_v), b_dA, allow_tf32=False)
        # [BT, BK]
        b_dq = tl.dot(b_do, b_h, b_dq, allow_tf32=False)
        # [BT, BK]
        b_dk = tl.dot(b_v, tl.trans(b_dh), b_dk, allow_tf32=False)
    o_zp = i_p * K + o_k
    p_z = z + i_bh * T*K + o_t[:, None] * K + o_k[None, :]
    p_zp = z + i_bh * T*K + o_zp
    # [BK,]
    b_zp = tl.load(p_zp, mask=o_k < K, other=0.0)
    # [BT, BK]
    b_z = tl.load(p_z, mask=m_tk, other=float('inf'))
    b_z = exp(b_zp[None, :] - b_z)
    # [BT, BK]
    b_dq = b_dq * b_z
    b_dk = b_dk * b_k

    p_dq = dq + i_bh * T*K + o_t[:, None] * K + o_k[None, :]
    p_dk = dk + i_bh * T*K + o_t[:, None] * K + o_k[None, :]
    p_dA = dA + i_bh * T * BT + o_t[:, None] * BT + o_A[None, :]
    tl.store(p_dq, b_dq.to(p_dq.dtype.element_ty), mask=m_tk)
    tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), mask=m_tk)

    o_i = tl.arange(0, BT)
    m_s = o_i[:, None] >= o_i[None, :]
    # [BT, BT]
    b_dA = tl.where(m_s, b_dA, 0.).to(b_k.dtype)
    if i_k == 0:
        tl.store(p_dA, b_dA.to(p_dA.dtype.element_ty), mask=m_t[:, None] & (o_A[None, :] < BT))


@triton.jit(do_not_specialize=['T'])
def chunk_abc_bwd_kernel_intra_V(
    q,
    k,
    z,
    dA,
    dq,
    dk,
    T,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    NC: tl.constexpr,
):
    NK = tl.cdiv(K, BK)
    i_k, i_c, i_bh = tl.program_id(0).to(tl.int64) % NK, tl.program_id(0).to(tl.int64) // NK, tl.program_id(1).to(tl.int64)
    i_t, i_i = i_c // NC, i_c % NC

    o_r = i_t * BT + i_i * BC + tl.arange(0, BC)
    o_k = i_k * BK + tl.arange(0, BK)
    m_rk = (o_r[:, None] < T) & (o_k[None, :] < K)
    o_zn = (i_t * BT + i_i * BC) * K + o_k
    p_z = z + i_bh * T*K + o_r[:, None] * K + o_k[None, :]
    p_zn = z + i_bh * T*K + o_zn
    # [BK,]
    b_zn = tl.load(p_zn, mask=(i_t * BT + i_i * BC < T) & (o_k < K), other=0.0)
    # [BC, BK]
    b_z = tl.load(p_z, mask=m_rk, other=0.0)
    b_zq = exp(b_zn[None, :] - b_z)
    b_dq = tl.zeros([BC, BK], dtype=tl.float32)
    for i_j in range(0, i_i):
        o_j = i_t * BT + i_j * BC + tl.arange(0, BC)
        o_dAj = i_j * BC + tl.arange(0, BC)
        m_jk = (o_j[:, None] < T) & (o_k[None, :] < K)
        m_dA = (o_r[:, None] < T) & (o_dAj[None, :] < BT)
        p_k = k + i_bh * T*K + o_j[:, None] * K + o_k[None, :]
        p_dA = dA + i_bh * T * BT + o_r[:, None] * BT + o_dAj[None, :]
        # [BC, BK]
        b_k = tl.load(p_k, mask=m_jk, other=0.0)
        b_kz = exp(b_k - b_zn[None, :]).to(b_k.dtype)
        # [BC, BC]
        b_dA = tl.load(p_dA, mask=m_dA, other=0.0)
        # [BC, BK]
        b_dq = tl.dot(b_dA, b_kz, b_dq, allow_tf32=False)
    b_dq *= b_zq

    o_i = tl.arange(0, BC)
    o_dA = i_bh * T * BT + (i_t * BT + i_i * BC + tl.arange(0, BC)) * BT + i_i * BC
    m_dA = (i_t * BT + i_i * BC + tl.arange(0, BC)) < T
    for j in range(0, BC):
        o_kj = (i_t * BT + i_i * BC + j) * K + o_k
        p_kj = k + i_bh * T*K + o_kj
        # [BC,]
        b_dA = tl.load(dA + o_dA + j, mask=m_dA, other=0)
        # [BK,]
        b_kj = tl.load(p_kj, mask=(i_t * BT + i_i * BC + j < T) & (o_k < K), other=0.0).to(tl.float32)
        # [BC, BK]
        m_i = o_i[:, None] >= j
        # [BC, BK]
        b_dq += tl.where(m_i, b_dA[:, None] * exp(b_kj[None, :] - b_z), 0.)
    p_dq = dq + i_bh * T*K + o_r[:, None] * K + o_k[None, :]
    tl.store(p_dq, b_dq.to(p_dq.dtype.element_ty), mask=m_rk)

    tl.debug_barrier()
    o_zn = (tl.minimum(i_t * BT + i_i * BC + BC, T) - 1).to(tl.int64) * K + o_k
    p_k = k + i_bh * T*K + o_r[:, None] * K + o_k[None, :]
    p_zn = z + i_bh * T*K + o_zn
    # [BK,]
    b_zn = tl.load(p_zn, mask=o_k < K, other=0.0)
    # [BC, BK]
    b_k = tl.load(p_k, mask=m_rk, other=0.0)
    b_kz = exp(b_k - b_zn[None, :])
    b_dk = tl.zeros([BC, BK], dtype=tl.float32)
    for i_j in range(i_i + 1, NC):
        o_j = i_t * BT + i_j * BC + tl.arange(0, BC)
        o_dAi = i_i * BC + tl.arange(0, BC)
        m_jk = (o_j[:, None] < T) & (o_k[None, :] < K)
        m_dA2 = (o_j[:, None] < T) & (o_dAi[None, :] < BT)
        p_q = q + i_bh * T*K + o_j[:, None] * K + o_k[None, :]
        p_z = z + i_bh * T*K + o_j[:, None] * K + o_k[None, :]
        p_dA = dA + i_bh * T * BT + o_j[:, None] * BT + o_dAi[None, :]
        # [BC, BK]
        b_q = tl.load(p_q, mask=m_jk, other=0.0)
        b_z = tl.load(p_z, mask=m_jk, other=float('inf'))
        b_qz = (b_q * exp(b_zn[None, :] - b_z)).to(b_q.dtype)
        # [BC, BC]
        b_dA = tl.load(p_dA, mask=m_dA2, other=0.0)
        # [BC, BK]
        b_dk = tl.dot(tl.trans(b_dA), b_qz, b_dk, allow_tf32=False)
    b_dk *= b_kz

    o_dA = i_bh * T * BT + (i_t * BT + i_i * BC) * BT + i_i * BC + tl.arange(0, BC)
    for j in range(0, BC):
        m_j = (i_t * BT + i_i * BC + j) < T
        o_qj = (i_t * BT + i_i * BC + j) * K + o_k
        p_qj = q + i_bh * T*K + o_qj
        p_zj = z + i_bh * T*K + o_qj
        # [BC,]
        b_dA = tl.load(dA + o_dA + j * BT, mask=m_j, other=0)
        # [BK,]
        b_qj = tl.load(p_qj, mask=m_j & (o_k < K), other=0.0).to(tl.float32)
        b_zj = tl.load(p_zj, mask=m_j & (o_k < K), other=float('inf')).to(tl.float32)
        # [BC, BK]
        m_i = o_i[:, None] <= j
        b_dk += tl.where(m_i, b_dA[:, None] * b_qj[None, :] * exp(b_k - b_zj[None, :]), 0.)
    p_dk = dk + i_bh * T*K + o_r[:, None] * K + o_k[None, :]
    tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), mask=m_rk)


@triton.jit(do_not_specialize=['T'])
def chunk_abc_bwd_kernel_intra_K(
    v,
    z,
    do,
    dA,
    scale,
    T,
    V: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BV: tl.constexpr,
    NC: tl.constexpr,
):
    NV = tl.cdiv(V, BV)
    i_v, i_c, i_bh = tl.program_id(0).to(tl.int64) % NV, tl.program_id(0).to(tl.int64) // NV, tl.program_id(1).to(tl.int64)
    i_t, i_i, i_j = i_c // (NC * NC), (i_c % (NC * NC)) // NC, (i_c % (NC * NC)) % NC
    n_bh = tl.num_programs(1).to(tl.int64)

    o_r = i_t * BT + i_i * BC + tl.arange(0, BC)
    o_v = i_v * BV + tl.arange(0, BV)
    m_rv = (o_r[:, None] < T) & (o_v[None, :] < V)
    if i_i > i_j:
        o_kj = i_t * BT + i_j * BC + tl.arange(0, BC)
        o_Aj = i_j * BC + tl.arange(0, BC)
        o_zn = (i_t * BT + i_i * BC) * V + o_v
        p_v = v + i_bh * T*V + o_v[:, None] + o_kj[None, :] * V
        p_z = z + i_bh * T*V + o_r[:, None] * V + o_v[None, :]
        p_zn = z + i_bh * T*V + o_zn
        p_do = do + i_bh * T*V + o_r[:, None] * V + o_v[None, :]
        p_dA = dA+(i_bh+i_v*n_bh)*T*BT + o_r[:, None] * BT + o_Aj[None, :]
        # [BV,]
        b_zn = tl.load(p_zn, mask=(i_t * BT + i_i * BC < T) & (o_v < V), other=0.0)
        # [BC, BV]
        b_z = tl.load(p_z, mask=m_rv, other=0.0)
        b_do = tl.load(p_do, mask=m_rv, other=0.0)
        b_do = (b_do * exp(b_zn[None, :] - b_z) * scale).to(b_do.dtype)
        # [BV, BC]
        b_v = tl.load(p_v, mask=(o_v[:, None] < V) & (o_kj[None, :] < T), other=0.0)
        b_v = exp(b_v - b_zn[:, None]).to(b_v.dtype)
        # [BC, BC]
        b_dA = tl.dot(b_do, b_v, allow_tf32=False)
        tl.store(p_dA, b_dA.to(dA.dtype.element_ty), mask=(o_r[:, None] < T) & (o_Aj[None, :] < BT))
    elif i_i == i_j:
        p_z = z + i_bh * T*V + o_r[:, None] * V + o_v[None, :]
        p_do = do + i_bh * T*V + o_r[:, None] * V + o_v[None, :]
        # [BC, BV]
        b_z = tl.load(p_z, mask=m_rv, other=0.0)
        b_do = tl.load(p_do, mask=m_rv, other=0.0) * scale

        o_i = tl.arange(0, BC)
        o_A = (i_bh + i_v * n_bh) * T * BT + (i_t * BT + i_i * BC + tl.arange(0, BC)) * BT + i_j * BC
        m_A = (i_t * BT + i_i * BC + tl.arange(0, BC)) < T
        for j in range(0, BC):
            o_vj = (i_t * BT + i_j * BC + j) * V + o_v
            p_vj = v + i_bh * T*V + o_vj
            # [BV,]
            b_v = tl.load(p_vj, mask=(i_t * BT + i_j * BC + j < T) & (o_v < V), other=0.0).to(tl.float32)
            # [BC,]
            b_dA = tl.sum(b_do * exp(b_v[None, :] - b_z), 1)
            b_dA = tl.where(o_i >= j, b_dA, 0)
            tl.store(dA + o_A + j, b_dA.to(b_do.dtype), mask=m_A)


@triton.jit(do_not_specialize=['T', 'NT'])
def chunk_abc_bwd_kernel_K(
    q,
    k,
    v,
    z,
    h,
    A,
    do,
    dh,
    dq,
    dk,
    dv,
    dA,
    scale,
    T,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NT,
):
    i_k, i_t = unflatten_program_id(tl.cdiv(K, BK))
    i_bh = tl.program_id(1).to(tl.int64)
    i_p = tl.maximum(i_t * BT - 1, 0)
    n_bh = tl.num_programs(1).to(tl.int64)

    o_i = tl.arange(0, BT)
    m_s = o_i[:, None] >= o_i[None, :]

    o_t = i_t * BT + tl.arange(0, BT)
    o_k = i_k * BK + tl.arange(0, BK)
    m_t = o_t < T
    m_tk = m_t[:, None] & (o_k[None, :] < K)
    o_A = tl.arange(0, BT)
    m_AT = m_t[:, None] & (o_A[None, :] < BT)
    p_q = q + i_bh * T*K + o_t[:, None] * K + o_k[None, :]
    p_k = k + i_bh * T*K + o_t[:, None] * K + o_k[None, :]
    p_A = A + (i_k*n_bh+i_bh) * T * BT + o_t[:, None] * BT + o_A[None, :]

    # [BT, BK]
    b_q = tl.load(p_q, mask=m_tk, other=0.0)
    b_k = tl.load(p_k, mask=m_tk, other=0.0)
    # [BT, BT]
    b_A = tl.dot((b_q * scale).to(b_q.dtype), tl.trans(b_k), allow_tf32=False)
    b_A = tl.where(m_s, b_A, 0.)
    tl.store(p_A, b_A.to(p_A.dtype.element_ty), mask=m_AT)

    b_dq = tl.zeros([BT, BK], dtype=tl.float32)
    b_dk = tl.zeros([BT, BK], dtype=tl.float32)
    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_tv = m_t[:, None] & (o_v[None, :] < V)
        m_h = (o_v[:, None] < V) & (o_k[None, :] < K)
        m_kv = (o_k[:, None] < K) & (o_v[None, :] < V)
        o_zp = i_p * V + o_v
        o_zc = (tl.minimum(i_t * BT + BT, T) - 1).to(tl.int64) * V + o_v
        p_v = v + i_bh * T*V + o_t[:, None] * V + o_v[None, :]
        p_z = z + i_bh * T*V + o_t[:, None] * V + o_v[None, :]
        p_zp = z + i_bh * T*V + o_zp
        p_zc = z + i_bh * T*V + o_zc
        p_h = h + i_bh * NT*K*V + i_t * K*V + o_v[:, None] + o_k[None, :] * V

        p_do = do + i_bh * T*V + o_t[:, None] * V + o_v[None, :]
        p_dh = dh + i_bh * NT*K*V + i_t * K*V + o_k[:, None] * V + o_v[None, :]
        p_dv = dv + (i_k*n_bh+i_bh) * T*V + o_t[:, None] * V + o_v[None, :]

        # [BV,]
        b_zp = tl.load(p_zp, mask=o_v < V, other=0.0)
        b_zc = tl.load(p_zc, mask=o_v < V, other=0.0)
        # [BT, BV]
        b_v = tl.load(p_v, mask=m_tv, other=0.0)
        b_v = exp(b_v - b_zc[None, :]).to(b_v.dtype)
        b_z = tl.load(p_z, mask=m_tv, other=float('inf'))
        b_z = exp(b_zp[None, :] - b_z)
        # [BV, BK]
        b_h = tl.load(p_h, mask=m_h, other=0.0)
        # [BT, BV]
        b_do = tl.load(p_do, mask=m_tv, other=0.0)
        b_do = (b_do * b_z * scale).to(b_do.dtype)
        # [BK, BV]
        b_dh = tl.load(p_dh, mask=m_kv, other=0.0)

        # [BT, BK]
        b_dq = tl.dot(b_do, b_h, b_dq, allow_tf32=False)
        b_dk = tl.dot(b_v, tl.trans(b_dh), b_dk, allow_tf32=False)
        # [BT, BV]
        b_dv = b_v * tl.dot(b_k, b_dh, allow_tf32=False)
        tl.store(p_dv, b_dv.to(p_dv.dtype.element_ty), mask=m_tv)
    p_dA = dA + i_bh * T * BT + o_t[:, None] * BT + o_A[None, :]
    # [BT, BT]
    b_dA = tl.load(p_dA, mask=m_AT, other=0.0)
    # [BT, BK]
    b_dq = tl.dot(b_dA, b_k, b_dq, allow_tf32=False)
    b_dk = tl.dot(tl.trans(b_dA).to(b_k.dtype), b_q, b_dk, allow_tf32=False)

    p_dq = dq + i_bh * T*K + o_t[:, None] * K + o_k[None, :]
    p_dk = dk + i_bh * T*K + o_t[:, None] * K + o_k[None, :]
    tl.store(p_dq, b_dq.to(p_dq.dtype.element_ty), mask=m_tk)
    tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), mask=m_tk)


@triton.jit(do_not_specialize=['T'])
def chunk_abc_bwd_kernel_intra_KV(
    v,
    z,
    A,
    do,
    dv,
    T,
    V: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BV: tl.constexpr,
    NC: tl.constexpr,
):
    NV = tl.cdiv(V, BV)
    i_v, i_c, i_bh = tl.program_id(0).to(tl.int64) % NV, tl.program_id(0).to(tl.int64) // NV, tl.program_id(1).to(tl.int64)
    i_t, i_i = i_c // NC, i_c % NC

    o_r = i_t * BT + i_i * BC + tl.arange(0, BC)
    o_v = i_v * BV + tl.arange(0, BV)
    m_rv = (o_r[:, None] < T) & (o_v[None, :] < V)
    o_zn = (tl.minimum(i_t * BT + i_i * BC + BC, T) - 1).to(tl.int64) * V + o_v
    p_v = v + i_bh * T*V + o_r[:, None] * V + o_v[None, :]
    p_zn = z + i_bh * T*V + o_zn
    # [BV,]
    b_zn = tl.load(p_zn, mask=o_v < V, other=0.0)
    # [BC, BV]
    b_v = tl.load(p_v, mask=m_rv, other=0.0)
    b_dv = tl.zeros([BC, BV], dtype=tl.float32)
    for i_j in range(i_i + 1, NC):
        o_j = i_t * BT + i_j * BC + tl.arange(0, BC)
        o_Ai = i_i * BC + tl.arange(0, BC)
        m_jv = (o_j[:, None] < T) & (o_v[None, :] < V)
        m_A = (o_Ai[:, None] < BT) & (o_j[None, :] < T)
        p_z = z + i_bh * T*V + o_j[:, None] * V + o_v[None, :]
        p_A = A + i_bh * T * BT + o_Ai[:, None] + o_j[None, :] * BT
        p_do = do + i_bh * T*V + o_j[:, None] * V + o_v[None, :]
        # [BC, BV]
        b_z = tl.load(p_z, mask=m_jv, other=float('inf'))
        b_do = tl.load(p_do, mask=m_jv, other=0.0)
        b_do = (b_do * exp(b_zn[None, :] - b_z)).to(b_do.dtype)
        # [BC, BC]
        b_A = tl.load(p_A, mask=m_A, other=0.0)
        b_dv = tl.dot(b_A, b_do, b_dv, allow_tf32=False)
    b_dv *= exp(b_v - b_zn[None, :])

    o_i = tl.arange(0, BC)
    for j in range(0, BC):
        m_j = (i_t * BT + i_i * BC + j) < T
        o_vj = (i_t * BT + i_i * BC + j) * V + o_v
        o_Aj = (i_t * BT + i_i * BC + j) * BT + i_i * BC + tl.arange(0, BC)
        p_zj = z + i_bh * T*V + o_vj
        p_Aj = A + i_bh * T * BT + o_Aj
        p_doj = do + i_bh * T*V + o_vj
        # [BC,]
        b_A = tl.load(p_Aj, mask=o_Aj < T*BT, other=0.0)
        # [BV,]
        b_z = tl.load(p_zj, mask=m_j & (o_v < V), other=float('inf'))
        b_do = tl.load(p_doj, mask=m_j & (o_v < V), other=0.0)
        # [BC, BV]
        m_i = o_i[:, None] <= j
        b_dv += tl.where(m_i, exp(b_v - b_z[None, :]) * b_A[:, None] * b_do[None, :], 0.)
    p_dv = dv + i_bh * T*V + o_r[:, None] * V + o_v[None, :]
    tl.store(p_dv, b_dv.to(p_dv.dtype.element_ty), mask=m_rv)


@triton.jit(do_not_specialize=['T', 'NT'])
def chunk_abc_bwd_kernel_rcum_inter(
    s,
    z,
    ss,
    doo,
    T,
    S: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
    NT,
):
    i_m, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)

    o_s = i_m * BS + tl.arange(0, BS)
    b_sp = tl.zeros([BS], dtype=tl.float32)
    b_zp = tl.full([BS], float('inf'), dtype=tl.float32)
    for i_t in range(NT - 1, -1, -1):
        o_t = i_t.to(tl.int64) * BT + tl.arange(0, BT)
        m_ts = (o_t[:, None] < T) & (o_s[None, :] < S)
        o_zc = i_t.to(tl.int64) * BT * S + o_s
        p_s = s + i_bh * T*S + o_t[:, None] * S + o_s[None, :]
        p_z = z + i_bh * T*S + o_t[:, None] * S + o_s[None, :]
        p_zc = z + i_bh * T*S + o_zc
        p_ss = ss + i_bh * T*S + o_t[:, None] * S + o_s[None, :]
        p_doo = doo + i_bh * T*S + o_t[:, None] * S + o_s[None, :]
        # [BS,]
        b_zc = tl.load(p_zc, mask=o_s < S, other=0.0)
        # [BT, BS]
        b_s = tl.load(p_s, mask=m_ts, other=0.0)
        b_z = tl.load(p_z, mask=m_ts, other=float('inf'))
        b_ss = tl.load(p_ss, mask=m_ts, other=0.0)

        b_doo = exp(b_s - b_zp[None, :]) * b_sp[None, :]
        tl.store(p_doo, b_doo.to(p_doo.dtype.element_ty), mask=m_ts)
        # [BS,]
        b_sp = b_sp * exp(b_zc - b_zp) + tl.sum(b_ss * exp(b_zc[None, :] - b_z), 0)
        b_zp = b_zc


@triton.jit(do_not_specialize=['T'])
def chunk_abc_bwd_kernel_rcum_intra(
    s,
    z,
    ss,
    doo,
    T,
    S: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BS: tl.constexpr,
    NC: tl.constexpr,
):
    NS = tl.cdiv(S, BS)
    i_s, i_c, i_bh = tl.program_id(0).to(tl.int64) % NS, tl.program_id(0).to(tl.int64) // NS, tl.program_id(1).to(tl.int64)
    i_t, i_i = i_c // NC, i_c % NC

    o_i = tl.arange(0, BC)
    m_o = tl.full([BC, BC], 1., dtype=tl.float32)

    o_r = i_t * BT + i_i * BC + tl.arange(0, BC)
    o_s = i_s * BS + tl.arange(0, BS)
    m_rs = (o_r[:, None] < T) & (o_s[None, :] < S)
    o_zn = (tl.minimum(i_t * BT + i_i * BC + BC, T) - 1).to(tl.int64) * S + o_s
    p_s = s + i_bh * T*S + o_r[:, None] * S + o_s[None, :]
    p_zn = z + i_bh * T*S + o_zn
    p_doo = doo + i_bh * T*S + o_r[:, None] * S + o_s[None, :]
    # [BC, BS]
    b_s = tl.load(p_s, mask=m_rs, other=0.0)
    # [BS,]
    b_zn = tl.load(p_zn, mask=o_s < S, other=0.0)

    b_doo = tl.zeros([BC, BS], dtype=tl.float32)
    for i_j in range(i_i + 1, NC):
        o_j = i_t * BT + i_j * BC + tl.arange(0, BC)
        m_js = (o_j[:, None] < T) & (o_s[None, :] < S)
        p_z = z + i_bh * T*S + o_j[:, None] * S + o_s[None, :]
        p_ss = ss + i_bh * T*S + o_j[:, None] * S + o_s[None, :]
        # [BC, BS]
        b_z = tl.load(p_z, mask=m_js, other=float('inf'))
        b_ss = tl.load(p_ss, mask=m_js, other=0.0)
        # [BC, BS]
        b_doo += b_ss * exp(b_zn[None, :] - b_z)
    b_doo = exp(b_s - b_zn[None, :]) * tl.dot(m_o.to(b_s.dtype), b_doo.to(b_s.dtype), allow_tf32=False)

    for j in range(0, BC):
        m_j = (i_t * BT + i_i * BC + j) < T
        o_sj = (i_t * BT + i_i * BC + j) * S + o_s
        p_zj = z + i_bh * T*S + o_sj
        p_ssj = ss + i_bh * T*S + o_sj
        # [BS,]
        b_z = tl.load(p_zj, mask=m_j & (o_s < S), other=float('inf'))
        b_ss = tl.load(p_ssj, mask=m_j & (o_s < S), other=0.0)
        # [BC, BS]
        m_i = o_i[:, None] <= j
        b_doo += tl.where(m_i, exp(b_s - b_z[None, :]) * b_ss[None, :], 0.)
    b_doo += tl.load(p_doo, mask=m_rs, other=0.0)
    tl.store(p_doo, b_doo.to(p_doo.dtype.element_ty), mask=m_rs)


class ChunkABCFunction(torch.autograd.Function):

    @staticmethod
    @input_guard
    def forward(ctx, q, k, v, s, initial_state, output_final_state, output_normalizer):
        B, H, T, K, V, M = *q.shape, v.shape[-1], s.shape[-1]
        BT, BC = 64, 16
        BK = min(64, triton.next_power_of_2(K))
        BV = min(64, triton.next_power_of_2(V))
        BM = min(64, triton.next_power_of_2(M))
        NT, NC = triton.cdiv(T, BT), triton.cdiv(BT, BC)
        NV, NM = triton.cdiv(V, BV), triton.cdiv(M, BM)
        z0 = initial_state[2].contiguous() if initial_state is not None and len(initial_state) == 3 else None
        num_warps = 4 if BK == 64 else 2
        num_stages = 1

        def fwd_pre(s, B, H, T, S):
            # keep cumulative normalizer in fp32
            z = torch.empty_like(s, dtype=torch.float)
            grid = (B * H,)
            logcumsumexp_fwd_kernel[grid](
                s, z, z0,
                T=T, S=S,
            )
            return z

        def fwd_inner(q, k, v, z, B, H, T, K, V, BT, BK, BV, NT, normk=False, h0=None, ht=None):
            NK, NV = triton.cdiv(K, BK), triton.cdiv(V, BV)
            h = q.new_empty(B, H, NT * K, V)
            grid = (NV, NK, B * H)
            chunk_abc_fwd_kernel_h[grid](
                k, v, z, z0, h, h0, ht,
                T=T, K=K, V=V, BT=BT, BK=BK, BV=BV, NT=NT,
                NORMK=normk,
                USE_INITIAL_STATE=h0 is not None,
                STORE_FINAL_STATE=ht is not None,
                num_warps=num_warps,
                num_stages=num_stages,
            )
            return h

        final_state = None
        if output_final_state:
            final_state = (q.new_empty(B, H, K, M, dtype=torch.float),
                           q.new_empty(B, H, M, V, dtype=torch.float))

        z = fwd_pre(s, B, H, T, M)
        if output_normalizer:
            # a view would keep the entire prefill allocation alive during decode.
            final_state += (z[:, :, -1].unsqueeze(1).clone(memory_format=torch.contiguous_format),)
        scale = K ** -0.5
        hk = fwd_inner(
            q=q, k=k, v=s, z=z,
            B=B, H=H, T=T, K=K, V=M, BT=BT, BK=BK, BV=BM, NT=NT,
            normk=False,
            h0=initial_state[0] if initial_state is not None else None,
            ht=final_state[0] if final_state is not None else None,
        )
        ok1 = torch.empty_like(s)
        Ak = q.new_empty(B, H, T, BT)
        grid = (NM * NT, B * H)
        chunk_abc_fwd_kernel_K[grid](
            q, k, z, hk, ok1, Ak,
            scale=scale,
            T=T, K=K, V=M, BT=BT, BK=BK, BV=BM, NT=NT,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        ok0 = torch.empty_like(s)
        grid = (NM * NT * NC, B * H)
        chunk_abc_fwd_kernel_intra_K[grid](
            s, z, ok0, Ak,
            T=T, V=M, BT=BT, BC=BC, BV=BM, NC=NC,
            num_warps=2,
            num_stages=num_stages,
        )
        ok = ok0.add_(ok1)

        scale = 1.
        # p is kept in fp32 for safe softmax backward
        p = softmax_fwd(ok, dtype=torch.float)
        qv = p.to(q.dtype)

        scale = 1.
        hv = fwd_inner(
            q=qv, k=s, v=v, z=z,
            B=B, H=H, T=T, K=M, V=V, BT=BT, BK=BM, BV=BV, NT=NT,
            normk=True,
            h0=initial_state[1] if initial_state is not None else None,
            ht=final_state[1] if final_state is not None else None,
        )
        Av = q.new_zeros(NM, B, H, T, BT)
        grid = (NM * NT * NC * NC, B * H)
        chunk_abc_fwd_kernel_intra_V[grid](
            qv, s, z, Av,
            scale=scale,
            T=T, K=M, BT=BT, BC=BC, BK=BM, NC=NC,
            num_warps=2,
            num_stages=num_stages,
        )
        Av = Av.sum(0)
        ov = torch.empty_like(v)
        grid = (NV * NT, B * H)
        chunk_abc_fwd_kernel_V[grid](
            qv, v, z, hv, ov, Av,
            scale=scale,
            T=T,
            K=M,
            V=V,
            BT=BT,
            BK=BM,
            BV=BV,
            NT=NT,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        ctx.save_for_backward(q, k, v, s, z, ok, p, hk, hv, Av)
        ctx.BT = BT
        return ov, final_state

    @staticmethod
    @input_guard
    def backward(ctx, dov, dht=None):
        q, k, v, s, z, ok, p, hk, hv, Av = ctx.saved_tensors
        B, H, T, K, V, M = *q.shape, v.shape[-1], s.shape[-1]
        BT, BC = ctx.BT, 16
        BK = min(64, triton.next_power_of_2(K))
        BV = min(64, triton.next_power_of_2(V))
        BM = min(64, triton.next_power_of_2(M))
        NT, NC = triton.cdiv(T, BT), triton.cdiv(BT, BC)
        NK, NM = triton.cdiv(K, BK), triton.cdiv(M, BM)
        num_warps = 4 if BK == 64 else 2
        num_stages = 1

        def bwd_inner(q, z, do, B, H, T, K, V, BT, BK, BV, NT, scale, normk=False):
            NK, NV = triton.cdiv(K, BK), triton.cdiv(V, BV)
            dh = q.new_empty(B, H, NT * K, V)
            grid = (NK, NV, B * H)
            chunk_abc_bwd_kernel_dh[grid](
                q, z, do, dh,
                scale=scale,
                T=T, K=K, V=V, BT=BT, BK=BK, BV=BV, NT=NT,
                NORMK=normk,
                num_warps=num_warps,
                num_stages=num_stages,
            )
            return dh

        def bwd_post(s, z, ss, B, H, T, S, BT, BC, BS, NT, NC, NS):
            doo = torch.empty_like(s)
            grid = (NS, B * H)
            chunk_abc_bwd_kernel_rcum_inter[grid](
                s, z, ss, doo,
                T=T, S=S, BT=BT, BS=BS, NT=NT,
                num_warps=num_warps,
                num_stages=num_stages,
            )
            grid = (NS * NT * NC, B * H)
            chunk_abc_bwd_kernel_rcum_intra[grid](
                s, z, ss, doo,
                T=T, S=S, BT=BT, BC=BC, BS=BS, NC=NC,
                num_warps=num_warps,
                num_stages=num_stages,
            )
            return doo

        scale = 1.
        qv = p.to(q.dtype)
        dhv = bwd_inner(
            qv, z, dov,
            B=B, H=H, T=T, K=M, V=V, BT=BT, BK=BM, BV=BV, NT=NT,
            scale=scale,
            normk=True,
        )
        dp1 = torch.empty_like(p)
        dsv1 = torch.empty_like(s, dtype=torch.float)
        dv = v.new_empty(NM, *v.shape)
        dAv = q.new_zeros(B, H, T, BT)
        grid = (NM * NT, B * H)
        chunk_abc_bwd_kernel_V[grid](
            s, v, z, hv, Av, dov, dhv, dp1, dsv1, dv, dAv,
            scale=scale,
            T=T, K=M, V=V, BT=BT, BK=BM, BV=BV, NT=NT,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        dv = dv.sum(0)
        dp0 = torch.empty_like(p)
        dsv0 = s.new_zeros(s.shape, dtype=torch.float)
        grid = (NM * NT * NC, B * H)
        chunk_abc_bwd_kernel_intra_V[grid](
            qv, s, z, dAv, dp0, dsv0,
            T=T, K=M, BT=BT, BC=BC, BK=BM, NC=NC,
            num_warps=2,
            num_stages=num_stages,
        )
        dp = dp1.add_(dp0)
        dsv = dsv1.add_(dsv0)

        # softmax gradient, equivalent to:
        # dok = p * (dp - (p * dp).sum(-1, True))
        dok = softmax_bwd(p, dp, dtype=ok.dtype)

        scale = K ** -0.5
        dhk = bwd_inner(
            q, z, dok,
            B=B, H=H, T=T, K=K, V=M, BT=BT, BK=BK, BV=BM, NT=NT,
            scale=scale,
            normk=False,
        )
        dAk = q.new_zeros(NM, B, H, T, BT)
        grid = (NM * NT * NC * NC, B * H)
        chunk_abc_bwd_kernel_intra_K[grid](
            s, z, dok, dAk,
            scale=scale,
            T=T, V=M, BT=BT, BC=BC, BV=BM, NC=NC,
            num_warps=2,
            num_stages=num_stages,
        )
        dAk = dAk.sum(0)

        Ak = q.new_zeros(NK, B, H, T, BT)
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dsk1 = s.new_empty(NK, *s.shape, dtype=torch.float)
        grid = (NK * NT, B * H)
        chunk_abc_bwd_kernel_K[grid](
            q, k, s, z, hk, Ak, dok, dhk, dq, dk, dsk1, dAk,
            scale=scale,
            T=T, K=K, V=M, BT=BT, BK=BK, BV=BM, NT=NT,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        Ak = Ak.sum(0)
        dsk1 = dsk1.sum(0)
        dsk0 = torch.empty_like(s, dtype=torch.float)
        grid = (NM * NT * NC, B * H)
        chunk_abc_bwd_kernel_intra_KV[grid](
            s, z, Ak, dok, dsk0,
            T=T, V=M, BT=BT, BC=BC, BV=BM, NC=NC,
            num_warps=2,
            num_stages=num_stages,
        )
        ds = dsv.add_(dsk1.add_(dsk0))
        ds -= bwd_post(s, z, ok * dok + p * dp, B, H, T, M, BT, BC, BM, NT, NC, NM)
        ds = ds.to(s.dtype)
        return dq, dk, dv, ds, None, None, None


@torch.compiler.disable
@dispatch
def chunk_abc(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    s: torch.Tensor,
    initial_state: tuple[torch.Tensor, ...] | None = None,
    output_final_state: bool = False,
    *,
    output_normalizer: bool = False,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...] | None]:
    r"""
    Args:
        q (torch.Tensor):
            queries of shape `[B, T, H, K]`.
        k (torch.Tensor):
            keys of shape `[B, T, H, K]`.
        v (torch.Tensor):
            values of shape `[B, T, H, V]`.
        s (torch.Tensor):
            slot representations of shape `[B, T, H, M]`.
        initial_state (Optional[Tuple[torch.Tensor, ...]]):
            Initial states of shape `[B, H, K, M]` and `[B, H, M, V]`. Default: `None`.
            For inference across calls, pass the three tensors returned with `output_normalizer=True`.
            Gradients through the cache are unsupported.
        output_final_state (Optional[bool]):
            Whether to output the final state of shape `[B, H, K, M]` and `[B, H, M, V]`. Default: `False`.
        output_normalizer (bool):
            Append the FP32 slot log-normalizer of shape `[B, 1, H, M]`. Default: `False`.
            Requires `output_final_state=True`. The default two tensors alone cannot recover a prefix's total weight.

    Returns:
        o (torch.Tensor):
            Outputs of shape `[B, T, H, V]`.
        final_state (tuple):
            `(hk, hv)` or `(hk, hv, z)` if `output_final_state=True`, else `None`.
    """
    if output_normalizer and not output_final_state:
        raise ValueError("output_normalizer requires output_final_state=True.")
    if initial_state is not None and len(initial_state) not in (2, 3):
        raise ValueError("Expected (hk, hv) or (hk, hv, z) for initial_state.")
    if initial_state is not None and len(initial_state) == 3:
        z0 = initial_state[2]
        if z0.shape != (s.shape[0], 1, *s.shape[2:]) or z0.dtype != torch.float32 or z0.device != s.device:
            raise ValueError("Expected an FP32 log-normalizer of shape [B, 1, H, M] on the same device as s.")
    q, k, v, s = map(lambda x: x.transpose(1, 2), (q, k, v, s))
    o, final_state = ChunkABCFunction.apply(q, k, v, s, initial_state, output_final_state, output_normalizer)
    o = o.transpose(1, 2)
    return o, final_state
