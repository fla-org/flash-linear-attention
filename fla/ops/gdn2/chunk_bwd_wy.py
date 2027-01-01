# Copyright (c) 2023-2027, Songlin Yang, Yu Zhang, Zhiyuan Li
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
from fla.ops.utils.op import exp2
from fla.utils import IS_NVIDIA_HOPPER, IS_NVIDIA_SM100, autotune_cache_kwargs, check_shared_mem

NUM_WARPS_WY = [2, 4] if IS_NVIDIA_HOPPER else [2, 4, 8]


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({'BK': BK, 'BV': BV}, num_warps=num_warps, num_stages=num_stages)
        for BK in ([32, 64, 128] if check_shared_mem('ampere') else ([32, 64] if check_shared_mem() else [16, 32]))
        for BV in ([64, 128] if check_shared_mem('ampere') else [16, 32])
        for num_warps in NUM_WARPS_WY
        for num_stages in [2, 3, 4]
        if not (IS_NVIDIA_HOPPER and BK == 32 and num_warps == 4)
        if not (IS_NVIDIA_SM100 and BK == 32 and num_warps != 2)
        if not (BK == 128 and (num_warps < 4 or num_stages > 3 or (BV == 128 and num_stages > 2)))
    ],
    # NOTE: H is excluded on purpose -- it only scales the grid (NT, B * H) and
    # strides addressing, so it does not shape the work the BK/BV sweep tunes.
    key=['BT', 'K', 'V', 'STATE_V_FIRST'],
    prune_configs_by={
        'early_config_prune': lambda configs, nargs, **kwargs: [
            c for c in configs
            if c.kwargs['BK'] <= max(
                min(cfg.kwargs['BK'] for cfg in configs),
                triton.next_power_of_2({**(nargs or {}), **kwargs}['K']),
            )
            and c.kwargs['BV'] <= max(
                min(cfg.kwargs['BV'] for cfg in configs),
                triton.next_power_of_2({**(nargs or {}), **kwargs}['V']),
            )
        ],
    },
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_gdn2_bwd_kernel_wy_dqkg(
    q,
    k,
    v,
    v_new,
    g,
    b,
    w_gate,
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
    dw,
    dA,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_tg = i_t
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = (eos - bos).to(tl.int32)
    else:
        NT = tl.cdiv(T, BT)
        i_tg = (i_b * NT + i_t).to(tl.int64)
        bos, eos = (i_b * T).to(tl.int64), (i_b * T + T).to(tl.int64)

    o_t = i_t * BT + tl.arange(0, BT)
    o_A = tl.arange(0, BT)
    m_t = o_t < T
    m_last = (o_t == min(T, i_t * BT + BT) - 1)
    m_A = m_t[:, None] & (o_A[None, :] < BT)

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    v += (bos * H + i_h) * V
    v_new += (bos * H + i_h) * V
    g += (bos * H + i_h) * K
    b += (bos * H + i_h) * K
    w_gate += (bos * H + i_h) * V
    A += (bos * H + i_h) * BT
    h += (i_tg * H + i_h) * K * V
    do += (bos * H + i_h) * V
    dh += (i_tg * H + i_h) * K * V
    dq += (bos * H + i_h) * K
    dk += (bos * H + i_h) * K
    dv += (bos * H + i_h) * V
    dv2 += (bos * H + i_h) * V
    dg += (bos * H + i_h) * K
    db += (bos * H + i_h) * K
    dw += (bos * H + i_h) * V
    dA += (bos * H + i_h) * BT

    p_A = A + o_t[:, None] * (H * BT) + o_A[None, :]
    b_A = tl.load(p_A, mask=m_A, other=0.0)
    b_A = tl.trans(b_A).to(dv.dtype.element_ty)

    if V <= BV:
        o_v = tl.arange(0, BV)
        m_v = o_v < V
        m_tv = m_t[:, None] & m_v[None, :]
        p_v = v + o_t[:, None] * (H * V) + o_v[None, :]
        p_v_new = v_new + o_t[:, None] * (H * V) + o_v[None, :]
        p_wg = w_gate + o_t[:, None] * (H * V) + o_v[None, :]
        p_dv = dv + o_t[:, None] * (H * V) + o_v[None, :]
        p_dv2 = dv2 + o_t[:, None] * (H * V) + o_v[None, :]
        p_dw_gate = dw + o_t[:, None] * (H * V) + o_v[None, :]
        # [BT, BV]
        b_v = tl.load(p_v, mask=m_tv, other=0.0)
        b_v_new = tl.load(p_v_new, mask=m_tv, other=0.0)
        b_wg = tl.load(p_wg, mask=m_tv, other=0.0)
        b_dv = tl.load(p_dv, mask=m_tv, other=0.0)

        b_dvb = tl.dot(b_A, b_dv)
        b_dv2 = b_dvb * b_wg
        b_dw_gate = b_dvb * b_v
        tl.store(p_dv2, b_dv2.to(p_dv2.dtype.element_ty), mask=m_tv)
        tl.store(p_dw_gate, b_dw_gate.to(p_dw_gate.dtype.element_ty), mask=m_tv)
        b_dvb = b_dvb.to(b_v_new.dtype)
        b_dA = tl.dot(b_dvb, tl.trans(b_v_new))
    else:
        b_dA = tl.zeros([BT, BT], dtype=tl.float32)
        for i_v in range(tl.cdiv(V, BV)):
            o_v = i_v * BV + tl.arange(0, BV)
            m_v = o_v < V
            m_tv = m_t[:, None] & m_v[None, :]
            p_v = v + o_t[:, None] * (H * V) + o_v[None, :]
            p_v_new = v_new + o_t[:, None] * (H * V) + o_v[None, :]
            p_wg = w_gate + o_t[:, None] * (H * V) + o_v[None, :]
            p_dv = dv + o_t[:, None] * (H * V) + o_v[None, :]
            p_dv2 = dv2 + o_t[:, None] * (H * V) + o_v[None, :]
            p_dw_gate = dw + o_t[:, None] * (H * V) + o_v[None, :]
            # [BT, BV]
            b_v = tl.load(p_v, mask=m_tv, other=0.0)
            b_v_new = tl.load(p_v_new, mask=m_tv, other=0.0)
            b_wg = tl.load(p_wg, mask=m_tv, other=0.0)
            b_dv = tl.load(p_dv, mask=m_tv, other=0.0)

            b_dvb = tl.dot(b_A, b_dv)
            b_dv2 = b_dvb * b_wg
            b_dw_gate = b_dvb * b_v
            tl.store(p_dv2, b_dv2.to(p_dv2.dtype.element_ty), mask=m_tv)
            tl.store(p_dw_gate, b_dw_gate.to(p_dw_gate.dtype.element_ty), mask=m_tv)
            b_dvb = b_dvb.to(b_v_new.dtype)
            b_dA = tl.dot(b_dvb, tl.trans(b_v_new), b_dA)

    b_dA = tl.where((o_t[:, None] > o_t[None, :]) & (m_t[:, None] & m_t), -b_dA, 0.0)
    p_dA = dA + o_t[:, None] * (H * BT) + o_A[None, :]
    tl.store(p_dA, b_dA.to(p_dA.dtype.element_ty), mask=m_A)
    if V <= BV:
        p_do = do + o_t[:, None] * (H * V) + o_v[None, :]
        b_do = tl.load(p_do, mask=m_tv, other=0.0)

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
            b_dw_flow = tl.zeros([BT, BK], dtype=tl.float32)
            b_dgk = tl.zeros([BK], dtype=tl.float32)

            for i_v in range(tl.cdiv(V, BV)):
                o_v = i_v * BV + tl.arange(0, BV)
                m_v = o_v < V
                m_tv = m_t[:, None] & m_v[None, :]
                p_v_new = v_new + o_t[:, None] * (H * V) + o_v[None, :]
                p_do = do + o_t[:, None] * (H * V) + o_v[None, :]
                p_dv = dv + o_t[:, None] * (H * V) + o_v[None, :]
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
                    b_dw_flow = tl.dot(b_dv.to(b_v_new.dtype), b_h.to(b_v_new.dtype), b_dw_flow)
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
                    b_dw_flow = tl.dot(b_dv.to(b_v_new.dtype), b_ht.to(b_v_new.dtype), b_dw_flow)
                    b_dk = tl.dot(b_v_new, b_dht.to(b_v_new.dtype), b_dk)

            b_dkgb = tl.dot(b_A, b_dw_flow.to(b_A.dtype))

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
        p_g = g + o_t[:, None] * (H * K) + o_k[None, :]
        p_b = b + o_t[:, None] * (H * K) + o_k[None, :]
        p_gn = g + (min(T, i_t * BT + BT) - 1).to(tl.int64) * H * K + o_k
        b_q = tl.load(p_q, mask=m_tk, other=0.0)
        b_k = tl.load(p_k, mask=m_tk, other=0.0)
        b_g = tl.load(p_g, mask=m_tk, other=0.0).to(tl.float32)
        b_b = tl.load(p_b, mask=m_tk, other=0.0)
        b_gn = tl.load(p_gn, mask=m_k, other=0.0).to(tl.float32)

        b_gk_exp = exp2(b_g)
        b_dq = b_dq * b_gk_exp * scale
        p_dq = dq + o_t[:, None] * (H * K) + o_k[None, :]
        tl.store(p_dq, b_dq.to(p_dq.dtype.element_ty), mask=m_tk)

        b_dg = b_q * b_dq
        b_dk = b_dk * tl.where(m_t[:, None], exp2(b_gn[None, :] - b_g), 0.0)
        b_kdk = b_k * b_dk
        b_dgk = b_dgk * exp2(b_gn) + tl.sum(b_kdk, axis=0)
        b_dg = b_dg - b_kdk + m_last[:, None] * b_dgk

        b_kg = b_k * b_gk_exp
        p_db = db + o_t[:, None] * (H * K) + o_k[None, :]
        tl.store(p_db, (-b_dkgb * b_kg).to(p_db.dtype.element_ty), mask=m_tk)

        b_dg = b_dg - b_kg * b_dkgb * b_b
        p_dg = dg + o_t[:, None] * (H * K) + o_k[None, :]
        tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), mask=m_tk)

        b_dk = b_dk - b_dkgb * (b_gk_exp * b_b)
        p_dk = dk + o_t[:, None] * (H * K) + o_k[None, :]
        tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), mask=m_tk)


@dispatch
def chunk_gdn2_bwd_wy_dqkg(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    v_new: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    w_gate: torch.Tensor,
    A: torch.Tensor,
    h: torch.Tensor,
    do: torch.Tensor,
    dh: torch.Tensor,
    dv: torch.Tensor,
    scale: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    state_v_first: bool = False,
):
    """Fused WY backward producing dq, dk, dv, db (K-dim), dw (V-dim), dg, and dA.

    The implicit-adjoint dA formulation relies on ``v_new = A @ (w_gate * v - (b * exp2(g) * k) @ h)``,
    and zero-initialized upper-triangular entries of ``A`` (as produced by ``chunk_gdn2_fwd_intra``).
    ``dw`` is returned in ``w_gate.dtype`` (matching ``dv2``, consumed by ``ChunkGDN2Function.backward``).
    """
    B, T, H, K, V = *k.shape, v.shape[-1]
    BT = chunk_size

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    dq = torch.empty_like(q, dtype=torch.float32)
    dk = torch.empty_like(k, dtype=torch.float32)
    dv2 = torch.empty_like(v)
    dg = torch.empty_like(g, dtype=torch.float32)
    db = torch.empty_like(b, dtype=torch.float32)
    dw = torch.empty_like(w_gate)
    dA = torch.empty_like(A, dtype=torch.float32)

    grid = (NT, B * H)
    chunk_gdn2_bwd_kernel_wy_dqkg[grid](
        q=q,
        k=k,
        v=v,
        v_new=v_new,
        g=g,
        b=b,
        w_gate=w_gate,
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
        dw=dw,
        dA=dA,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
        STATE_V_FIRST=state_v_first,
    )
    dv = dv2
    return dq, dk, dv, db, dw, dg, dA
