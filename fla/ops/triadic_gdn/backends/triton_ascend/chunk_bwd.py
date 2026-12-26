# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Triadic GDN chunk backward adapted for triton-ascend on Ascend NPU.

The dhu and gate kernels load clamped addresses unmasked and select on the
predicate (see ``safe_load``); the inter and intra kernels are reused from the
base module unchanged.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from fla.backends import TritonAscendBackend, register
from fla.ops.triadic_gdn.backends.triton_ascend.chunk_fwd import (
    _tail_pad_indices,
    _varlen_pad_indices,
    clamp_rows,
    safe_load,
    select_state_tiles,
)
from fla.ops.triadic_gdn.chunk_bwd import (
    chunk_triadic_gdn_bwd,
    chunk_triadic_gdn_bwd_kernel_inter,
    chunk_triadic_gdn_bwd_kernel_intra,
)
from fla.ops.triadic_gdn.chunk_fwd import chunk_triadic_gdn_fwd_h, get_state_block_size
from fla.ops.utils import prepare_chunk_indices, prepare_chunk_offsets
from fla.ops.utils.op import exp
from fla.utils import is_ascend_950


@triton.heuristics({
    'USE_FINAL_STATE_GRADIENT': lambda args: args['dht'] is not None,
    'USE_INITIAL_STATE': lambda args: args['dh0'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.jit(do_not_specialize=['T'])
def chunk_triadic_gdn_bwd_kernel_dhu(
    q,
    k,
    k2,
    q2,
    g,
    beta,
    Ai,
    Aqk,
    do,
    dx,
    dh,
    dht,
    dh0,
    cu_seqlens,
    chunk_offsets,
    scale,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    E: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    NK: tl.constexpr,
    BV: tl.constexpr,
    BT_MAIN: tl.constexpr,
    CHUNK_RANGE: tl.constexpr,
    CLAMP: tl.constexpr,
    USE_FINAL_STATE_GRADIENT: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    SAFE_LOAD: tl.constexpr,
):
    """
    Runs the state gradient recurrence backwards over the chunks of one value block of one head,
    keeping the value block of all `E` slices in registers.

    `dh` receives the gradient of the state after each chunk, and `dx` the gradient of
    `beta * v - sum_e (beta * k2_e * exp(g_e)) * (k @ S_e)`, the right-hand side of the UT transform.
    Every tile is transposed so that the narrow value block is the M dimension of each `tl.dot`.
    """
    i_v, i_nh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_n, i_h = i_nh // H, i_nh % H
    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        NT = tl.cdiv(T, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int64)
    else:
        bos, eos = i_n * T, i_n * T + T
        NT = tl.cdiv(T, BT)
        # dh is laid out in BT_MAIN chunks regardless of the launch's BT
        boh = i_n * tl.cdiv(T, BT_MAIN)

    o_i = tl.arange(0, BT)
    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V

    # one transposed [BV, BK] state gradient tile per (slice, key block)
    b_dhs = ()
    for i_e in tl.static_range(E):
        for i_b in tl.static_range(NK):
            o_kb = i_b * BK + tl.arange(0, BK)
            m_hb = m_v[:, None] & (o_kb < K)[None, :]
            p_h = o_kb[None, :] * V + o_v[:, None]
            if USE_FINAL_STATE_GRADIENT:
                b_s = safe_load(dht + (i_nh * E + i_e) * K*V + p_h, m_hb, SAFE_LOAD).to(tl.float32)
            else:
                b_s = tl.zeros([BV, BK], dtype=tl.float32)
            b_dhs = b_dhs + (b_s,)

    # full chunks run unclamped at BT_MAIN; the tail launch walks back from the
    # end at a narrower BT (dividing BT_MAIN, so the chunk numbering and the
    # stored A columns stay aligned) and carries the row clamp
    if CHUNK_RANGE == 1:
        lo, hi = 0, T // BT_MAIN
    else:
        base = (T // BT_MAIN) * BT_MAIN
        lo, hi = base // BT, NT
    for i_t in range(hi - 1, lo - 1, -1):
        o_t = i_t * BT + o_i
        m_t = o_t < T
        if CLAMP:
            # tail-launch safety: point tail rows at a real token so the row
            # pointer never leaves the tensor; the select still drops the value
            o_t = clamp_rows(o_t, T)
        m_vt = m_v[:, None] & m_t[None, :]
        p_vt = (bos + o_t[None, :]) * H*V + i_h * V + o_v[:, None]
        # A columns are stored relative to the BT_MAIN chunk start; a narrower
        # tail BT spans several of them inside one stored chunk
        a0 = (i_t * BT) % BT_MAIN
        p_A = (bos + o_t[:, None]) * H*BT_MAIN + i_h * BT_MAIN + (a0 + o_i)[None, :]
        p_e = (bos + o_t) * H*E + i_h * E
        p_last = (bos + tl.minimum(i_t * BT + BT, T) - 1) * H*E + i_h * E
        # [BV, BT]
        b_do = safe_load(do + p_vt, m_vt, SAFE_LOAD)
        b_beta = safe_load(beta + (bos + o_t) * H + i_h, m_t, SAFE_LOAD).to(tl.float32)

        # du = Aqk^T @ do + sum_e (k2_e * exp(g_last_e - g_e)) * (k @ dS_e),
        # accumulated one key block at a time
        b_du = tl.dot(b_do, safe_load(Aqk + p_A, m_t[:, None], SAFE_LOAD).to(b_do.dtype))
        for i_b in tl.static_range(NK):
            o_kb = i_b * BK + tl.arange(0, BK)
            m_kb = o_kb < K
            p_kt = (bos + o_t[None, :]) * H*K + i_h * K + o_kb[:, None]
            b_kt = safe_load(k + p_kt, m_kb[:, None] & m_t[None, :], SAFE_LOAD)
            for i_e in tl.static_range(E):
                b_dhb = b_dhs[i_e * NK + i_b].to(b_kt.dtype)
                # chunk-end state gradients live at BT_MAIN boundaries (or the
                # sequence end); walking back at a narrower tail BT writes the
                # boundary chunk's gradient from its last sub-chunk
                if (i_t + 1) * BT >= T or i_t * BT % BT_MAIN == BT_MAIN - BT:
                    p_h = o_kb[None, :] * V + o_v[:, None]
                    tl.store(dh + (((boh + i_t * BT // BT_MAIN) * H + i_h) * E + i_e) * K*V + p_h,
                             b_dhb.to(dh.dtype.element_ty), mask=m_v[:, None] & m_kb[None, :])
                b_k2 = safe_load(k2 + p_e + i_e, m_t, SAFE_LOAD).to(tl.float32)
                b_g = safe_load(g + p_e + i_e, m_t, SAFE_LOAD).to(tl.float32)
                b_g_last = tl.load(g + p_last + i_e).to(tl.float32)
                b_du += (b_k2 * exp(b_g_last - b_g))[None, :] * tl.dot(b_dhb, b_kt)
        b_dx = tl.dot(b_du.to(b_kt.dtype), safe_load(Ai + p_A, m_t[:, None], SAFE_LOAD))
        tl.store(dx + p_vt, b_dx.to(dx.dtype.element_ty), mask=m_vt)

        # dS_e <- exp(g_last_e) * dS_e + scale * q^T @ (q2_e * exp(g_e) * do)
        #          - k^T @ (beta * k2_e * exp(g_e) * dx), one key block at a time
        b_new = ()
        for i_e in tl.static_range(E):
            b_k2 = safe_load(k2 + p_e + i_e, m_t, SAFE_LOAD).to(tl.float32)
            b_q2 = safe_load(q2 + p_e + i_e, m_t, SAFE_LOAD).to(tl.float32)
            b_g = safe_load(g + p_e + i_e, m_t, SAFE_LOAD).to(tl.float32)
            b_g_last = tl.load(g + p_last + i_e).to(tl.float32)
            b_do_q = ((scale * b_q2 * exp(b_g))[None, :] * b_do).to(b_kt.dtype)
            b_dx_k = ((b_beta * b_k2 * exp(b_g))[None, :] * b_dx).to(b_kt.dtype)
            for i_b in tl.static_range(NK):
                o_kb = i_b * BK + tl.arange(0, BK)
                m_kb = o_kb < K
                p_qk = (bos + o_t[:, None]) * H*K + i_h * K + o_kb[None, :]
                b_q = safe_load(q + p_qk, m_t[:, None] & m_kb[None, :], SAFE_LOAD)
                b_k = safe_load(k + p_qk, m_t[:, None] & m_kb[None, :], SAFE_LOAD)
                b_dh = b_dhs[i_e * NK + i_b] * exp(b_g_last)
                b_dh += tl.dot(b_do_q, b_q)
                b_dh -= tl.dot(b_dx_k, b_k)
                b_new = b_new + (b_dh,)
        b_dhs = b_new

    if USE_INITIAL_STATE:
        for i_e in tl.static_range(E):
            for i_b in tl.static_range(NK):
                o_kb = i_b * BK + tl.arange(0, BK)
                p_h = o_kb[None, :] * V + o_v[:, None]
                tl.store(dh0 + (i_nh * E + i_e) * K*V + p_h,
                         b_dhs[i_e * NK + i_b].to(dh0.dtype.element_ty),
                         mask=m_v[:, None] & (o_kb < K)[None, :])


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.jit(do_not_specialize=['T'])
def chunk_triadic_gdn_bwd_kernel_gate(
    q2,
    k2,
    g,
    beta,
    dR,
    dRq,
    qs,
    ks,
    kd,
    ss,
    dq2,
    dk2,
    dg,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    TG,
    NTG,
    H: tl.constexpr,
    E: tl.constexpr,
    NK: tl.constexpr,
    BT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    SAFE_LOAD: tl.constexpr,
):
    """
    Gradients of one slice's second key, second query and gate within a chunk.

    Combines the gradients of `R` and `Rq` with the state reductions of the inter kernel, and writes `dg` after
    the reverse cumulative sum over the chunk that undoes the chunk-local cumsum of the forward pass.
    """
    i_e, i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64), tl.program_id(2).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_tg = i_t
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int64), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        i_tg = i_b * tl.cdiv(T, BT) + i_t
        bos, eos = i_b * T, i_b * T + T

    o_i = tl.arange(0, BT)
    o_t = i_t * BT + o_i
    m_t = o_t < T
    m_A = (o_i[:, None] >= o_i[None, :]) & m_t[:, None] & m_t[None, :]
    i_last = tl.minimum(i_t * BT + BT, T) - 1 - i_t * BT
    p_e = (bos + o_t) * H*E + i_h * E + i_e
    p_A = (bos + o_t[:, None]) * H*BT + i_h * BT + o_i[None, :]

    b_k2 = safe_load(k2 + p_e, m_t, SAFE_LOAD).to(tl.float32)
    b_q2 = safe_load(q2 + p_e, m_t, SAFE_LOAD).to(tl.float32)
    b_g = safe_load(g + p_e, m_t, SAFE_LOAD).to(tl.float32)
    b_g_last = tl.load(g + (bos + i_t * BT + i_last) * H*E + i_h * E + i_e).to(tl.float32)
    b_beta = safe_load(beta + (bos + o_t) * H + i_h, m_t, SAFE_LOAD).to(tl.float32)

    # terms of R = sum_e k2_e k2_e^T * D_e and Rq = sum_e q2_e k2_e^T * D_e, with D_e[i, j] = exp(g_e[i] - g_e[j])
    b_d = tl.where(m_A, exp(tl.where(m_A, b_g[:, None] - b_g[None, :], 0)), 0)
    b_tR = safe_load(dR + p_A, m_t[:, None], SAFE_LOAD) * b_d
    b_tRq = safe_load(dRq + p_A, m_t[:, None], SAFE_LOAD) * b_d
    b_dk2 = tl.sum(b_tR * b_k2[None, :], 1) + tl.sum(b_tR * b_k2[:, None], 0) + tl.sum(b_tRq * b_q2[:, None], 0)
    b_dq2 = tl.sum(b_tRq * b_k2[None, :], 1)
    b_tR *= b_k2[:, None] * b_k2[None, :]
    b_tRq *= b_q2[:, None] * b_k2[None, :]
    b_dg = tl.sum(b_tR + b_tRq, 1) - tl.sum(b_tR + b_tRq, 0)

    # terms through the chunk-start state and the chunk-end state gradient
    b_qs = tl.zeros([BT], dtype=tl.float32)
    b_ks = tl.zeros([BT], dtype=tl.float32)
    b_kd = tl.zeros([BT], dtype=tl.float32)
    b_ss = tl.zeros([1], dtype=tl.float32)
    for i_k in range(NK):
        p_r = ((i_k * TG + bos + o_t) * H + i_h) * E + i_e
        b_qs += safe_load(qs + p_r, m_t, SAFE_LOAD)
        b_ks += safe_load(ks + p_r, m_t, SAFE_LOAD)
        b_kd += safe_load(kd + p_r, m_t, SAFE_LOAD)
        b_ss += tl.load(ss + ((i_k * NTG + i_tg) * H + i_h) * E + i_e + tl.zeros([1], dtype=tl.int64))
    b_w = b_k2 * exp(b_g_last - b_g)
    b_dq2 += scale * exp(b_g) * b_qs
    b_dk2 += exp(b_g_last - b_g) * b_kd - b_beta * exp(b_g) * b_ks
    b_dg += scale * b_q2 * exp(b_g) * b_qs - b_beta * b_k2 * exp(b_g) * b_ks - b_w * b_kd
    b_dg += tl.where(o_i == i_last, tl.sum(exp(b_g_last) * b_ss, 0) + tl.sum(b_w * b_kd, 0), 0)
    # undo the chunk-local cumsum
    b_dg = tl.sum(b_dg, 0) - tl.cumsum(b_dg, 0) + b_dg

    tl.store(dk2 + p_e, b_dk2.to(dk2.dtype.element_ty), mask=m_t)
    tl.store(dq2 + p_e, b_dq2.to(dq2.dtype.element_ty), mask=m_t)
    tl.store(dg + p_e, b_dg.to(dg.dtype.element_ty), mask=m_t)


@register(chunk_triadic_gdn_bwd, backend=TritonAscendBackend)
def chunk_triadic_gdn_bwd_npu(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k2: torch.Tensor,
    q2: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    Ai: torch.Tensor,
    Aqk: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None,
    do: torch.Tensor,
    dht: torch.Tensor | None,
    h: torch.Tensor | None = None,
    u: torch.Tensor | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 64,
):
    B, T, H, K, V, E = *k.shape, v.shape[-1], k2.shape[-1]
    BT = chunk_size
    if cu_seqlens is None:
        N, NT, chunk_offsets = B, triton.cdiv(T, BT), None
    else:
        N, NT, chunk_offsets = len(cu_seqlens) - 1, len(chunk_indices), prepare_chunk_offsets(cu_seqlens, BT)
    if h is None:
        _, h, u, _ = chunk_triadic_gdn_fwd_h(
            k=k,
            v=v,
            k2=k2,
            g=g,
            beta=beta,
            Ai=Ai,
            initial_state=initial_state,
            save_states=True,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=chunk_size,
        )

    # on 950 ragged launches, pad the sequence to a chunk multiple so every
    # kernel runs the aligned path (see _tail_pad_indices in chunk_fwd)
    restore = None
    if is_ascend_950 and cu_seqlens is None:
        pad_info = _tail_pad_indices(T, BT, k.device)
        if pad_info is not None:
            gather, valid, restore, T = pad_info
            q = q.index_select(1, gather)
            k = k.index_select(1, gather)
            v = v.index_select(1, gather)
            g = g.index_select(1, gather)
            Ai = Ai.index_select(1, gather)
            Aqk = Aqk.index_select(1, gather)
            beta = beta.index_select(1, gather)
            k2 = k2.index_select(1, gather)
            q2 = q2.index_select(1, gather)
            do = do.index_select(1, gather)
            u = u.index_select(1, gather) if u is not None else None
            beta[:, ~valid] = 0
            k2[:, ~valid] = 0
            q2[:, ~valid] = 0
            do[:, ~valid] = 0
            k[:, ~valid] = 0
            v[:, ~valid] = 0
            Ai[:, ~valid] = 0
            if Aqk is not None:
                Aqk[:, ~valid] = 0
            if u is not None:
                u[:, ~valid] = 0
    elif is_ascend_950 and not torch.npu.is_current_stream_capturing():
        pad_info = _varlen_pad_indices(tuple(cu_seqlens.cpu().tolist()), BT, k.device)
        if pad_info is not None:
            gather, valid, restore, cu_seqlens = pad_info
            # every new_empty(B, T, ...) below must follow the padded length
            T = int(cu_seqlens[-1])
            chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
            q = q.index_select(1, gather)
            k = k.index_select(1, gather)
            v = v.index_select(1, gather)
            g = g.index_select(1, gather)
            Ai = Ai.index_select(1, gather)
            Aqk = Aqk.index_select(1, gather)
            beta = beta.index_select(1, gather)
            k2 = k2.index_select(1, gather)
            q2 = q2.index_select(1, gather)
            do = do.index_select(1, gather)
            u = u.index_select(1, gather) if u is not None else None
            beta[:, ~valid] = 0
            k2[:, ~valid] = 0
            q2[:, ~valid] = 0
            do[:, ~valid] = 0
            k[:, ~valid] = 0
            v[:, ~valid] = 0
            Ai[:, ~valid] = 0
            if Aqk is not None:
                Aqk[:, ~valid] = 0
            if u is not None:
                u[:, ~valid] = 0

    dh = torch.empty_like(h)
    dx = torch.empty_like(v)
    dh0 = torch.empty_like(initial_state, dtype=torch.float32) if initial_state is not None else None
    varlen = cu_seqlens is not None
    # after padding every sequence is a whole number of chunks, so the tail
    # launch only exists for the unpadded stream-capturing corner case
    need_tail = T % BT != 0

    if need_tail:
        # tail launch walks back from the end at a narrower BT (dividing
        # BT_MAIN, so the stored A tiles and the chunk numbering stay aligned)
        # and carries the row clamp; the boundary state gradient hands over to
        # the main launch through dh_tail -> dht
        BT_TAIL = min(BT, 32)
        BV_t, num_warps_t = get_state_block_size(K, E)
        BK_t, NK_t, BV_t = select_state_tiles(E, K, V, T, BT_TAIL, varlen, BV_t, k.element_size(), clamped=True)
        SAFE_TAIL = is_ascend_950 and (varlen or T % BT_TAIL != 0 or K % BK_t != 0 or V % BV_t != 0)
        dh_tail = torch.empty_like(dh0) if dh0 is not None else q.new_empty(N, H, E, K, V, dtype=torch.float32)
        chunk_triadic_gdn_bwd_kernel_dhu[(triton.cdiv(V, BV_t), N * H)](
            q=q,
            k=k,
            k2=k2,
            q2=q2,
            g=g,
            beta=beta,
            Ai=Ai,
            Aqk=Aqk,
            do=do,
            dx=dx,
            dh=dh,
            dht=dht,
            dh0=dh_tail,
            cu_seqlens=cu_seqlens,
            chunk_offsets=chunk_offsets,
            scale=scale,
            T=T,
            H=H,
            K=K,
            V=V,
            E=E,
            BT=BT_TAIL,
            BK=BK_t,
            NK=NK_t,
            BV=BV_t,
            BT_MAIN=BT,
            CHUNK_RANGE=2,
            CLAMP=True,
            SAFE_LOAD=SAFE_TAIL,
            num_warps=num_warps_t,
            num_stages=2,
        )
    else:
        dh_tail = dht

    # main launch: the full chunks only, every row valid, no row clamp
    BV, num_warps = get_state_block_size(K, E)
    BK, NK, BV = select_state_tiles(E, K, V, T, BT, varlen, BV, k.element_size(), clamped=False)
    SAFE = is_ascend_950 and (K % BK != 0 or V % BV != 0)
    chunk_triadic_gdn_bwd_kernel_dhu[(triton.cdiv(V, BV), N * H)](
        q=q,
        k=k,
        k2=k2,
        q2=q2,
        g=g,
        beta=beta,
        Ai=Ai,
        Aqk=Aqk,
        do=do,
        dx=dx,
        dh=dh,
        dht=dh_tail,
        dh0=dh0,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        scale=scale,
        T=T,
        H=H,
        K=K,
        V=V,
        E=E,
        BT=BT,
        BK=BK,
        NK=NK,
        BV=BV,
        BT_MAIN=BT,
        CHUNK_RANGE=1,
        CLAMP=False,
        SAFE_LOAD=SAFE,
        num_warps=num_warps,
        num_stages=2,
    )

    # tl.dot needs every tile dim to be at least 16
    BK = max(16, min(64, triton.next_power_of_2(K)))
    NK = triton.cdiv(K, BK)
    dq = torch.empty_like(q, dtype=torch.float32)
    dk = torch.empty_like(k, dtype=torch.float32)
    qs = q.new_empty(NK, B, T, H, E, dtype=torch.float32)
    ks = torch.empty_like(qs)
    kd = torch.empty_like(qs)
    ss = q.new_empty(NK, B * NT if cu_seqlens is None else NT, H, E, dtype=torch.float32)
    chunk_triadic_gdn_bwd_kernel_inter[(NK, NT, B * H)](
        q=q,
        k=k,
        k2=k2,
        q2=q2,
        g=g,
        beta=beta,
        u=u,
        do=do,
        dx=dx,
        h=h,
        dh=dh,
        dq=dq,
        dk=dk,
        qs=qs,
        ks=ks,
        kd=kd,
        ss=ss,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
        scale=scale,
        T=T,
        TG=B * T,
        NTG=ss.shape[1],
        H=H,
        K=K,
        V=V,
        E=E,
        BT=BT,
        BK=BK,
        BV=max(16, triton.next_power_of_2(V)),
        num_warps=8,
    )

    dv = torch.empty_like(v)
    dbeta = torch.empty_like(beta, dtype=torch.float32)
    dR = q.new_empty(B, T, H, BT, dtype=torch.float32)
    dRq = torch.empty_like(dR)
    chunk_triadic_gdn_bwd_kernel_intra[(NT, B * H)](
        q=q,
        k=k,
        v=v,
        k2=k2,
        q2=q2,
        g=g,
        beta=beta,
        u=u,
        do=do,
        dx=dx,
        dq=dq,
        dk=dk,
        dv=dv,
        dbeta=dbeta,
        dR=dR,
        dRq=dRq,
        ks=ks,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        T=T,
        TG=B * T,
        H=H,
        K=K,
        V=V,
        E=E,
        NK=NK,
        BT=BT,
        BC=16,
        BK=BK,
        BV=max(16, min(64, triton.next_power_of_2(V))),
        BE=max(16, triton.next_power_of_2(E)),
        num_warps=8,
        num_stages=1,
    )

    SAFE_LOAD = is_ascend_950 and (cu_seqlens is not None or T % BT != 0)
    dk2 = torch.empty_like(k2, dtype=torch.float32)
    dq2 = torch.empty_like(q2, dtype=torch.float32)
    dg = torch.empty_like(g, dtype=torch.float32)
    chunk_triadic_gdn_bwd_kernel_gate[(E, NT, B * H)](
        q2=q2,
        k2=k2,
        g=g,
        beta=beta,
        dR=dR,
        dRq=dRq,
        qs=qs,
        ks=ks,
        kd=kd,
        ss=ss,
        dq2=dq2,
        dk2=dk2,
        dg=dg,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        T=T,
        TG=B * T,
        NTG=ss.shape[1],
        H=H,
        E=E,
        NK=NK,
        BT=BT,
        SAFE_LOAD=SAFE_LOAD,
        num_warps=4,
    )
    if restore is not None:
        dq = dq.index_select(1, restore)
        dk = dk.index_select(1, restore)
        dv = dv.index_select(1, restore)
        dk2 = dk2.index_select(1, restore)
        dq2 = dq2.index_select(1, restore)
        dg = dg.index_select(1, restore)
        dbeta = dbeta.index_select(1, restore)
    return dq, dk, dv, dk2, dq2, dg, dbeta, dh0
