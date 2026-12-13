# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Backward WY-representation kernels adapted for triton-ascend on Ascend NPU."""

from __future__ import annotations

from functools import partial

import torch
import triton
import triton.language as tl

from fla.backends import TritonAscendBackend, register
from fla.ops.common.backends.triton_ascend.chunk_delta_h import (
    _pad_dense_tail_tokens,
    add_token_rows,
    chunk_token_rows,
    clamp_token_rows,
    mload,
    mstore,
    need_dma_mask,
    time_axis_needs_mask,
)
from fla.ops.common.backends.triton_ascend.chunk_o import chunk_bwd_dqkwg_npu, sum_chunk_gradients
from fla.ops.common.chunk_o import chunk_bwd_dqkwg
from fla.ops.gated_delta_rule.backends.triton_ascend.chunk_fwd_wy import (
    allocate_time_buffer,
    get_gate_base,
    get_row_ptr,
    get_wy_block_size,
    launch_wy_core_full_tail,
    launch_wy_core_grid,
    launch_wy_kernel,
    launch_wy_kernel_full_tail,
    prepare_beta_input,
    prepare_gate_input,
)
from fla.ops.gated_delta_rule.chunk_bwd_wy import (
    chunk_gated_delta_rule_bwd_wy,
    chunk_gated_delta_rule_bwd_wy_dqkg,
)
from fla.ops.utils import prepare_chunk_indices
from fla.ops.utils.op import exp2
from fla.ops.utils.triton_ascend.addressing import load_chunk_indices
from fla.utils import ascend_compile_kwargs, ascend_disable_dynamiccv

# finalize_k / a2 keep a conservative 4.5x slab (BK=256 overflows 192KB UB);
# kv reuses K/V slabs in-place so 2.25x allows BK=BV=256 to compile.
PREPARE_BWD_K_MEM_MULT = 4.5
PREPARE_BWD_KV_MEM_MULT = 2.25
MAX_TILE_BWD = 128
MAX_TILE_BWD_KV = 256


@triton.jit
def wy_load(ptr, mask, MASK_DMA: tl.constexpr, SAFE_DMA: tl.constexpr):
    if SAFE_DMA:
        # Masked DMA can leave Cube lanes uninitialized. Clamp addresses before the unconditional load.
        return tl.where(mask, tl.load(ptr), 0)
    return mload(ptr, mask, MASK_DMA)


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.jit(do_not_specialize=['T', 'B', 'task_num', 'num_core'])
def chunk_gated_delta_rule_bwd_kernel_wy_kv_npu(
    k, v, beta, g, A, dw, du, dA, dk, dv, db, dg,
    cu_seqlens, chunk_indices, T, B,
    task_num, num_core,
    H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    BT: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr,
    USE_G: tl.constexpr, IS_VARLEN: tl.constexpr,
    G_T_CONTIG: tl.constexpr, BETA_T_CONTIG: tl.constexpr,
    DG_T_CONTIG: tl.constexpr, DB_T_CONTIG: tl.constexpr,
    G_EXP_PRECOMP: tl.constexpr, MASK_DMA: tl.constexpr,
    SAFE_DMA: tl.constexpr = False,
    USE_GRAPH: tl.constexpr = False,
):
    """K/V backward stage on a 1D Cube core-grid.

    Flatten (chunk, head) tasks so large NT·B·HV does not host-split at
    ASCEND_MAX_GRID_DIM. Rebind local pointers every task iteration.
    """
    T_seq = T
    core_id = tl.program_id(0)
    for task_id in tl.range(core_id, task_num, num_core):
        i_t_o = task_id // (B * HV)
        i_bh = task_id % (B * HV)
        i_b, i_h = i_bh // HV, i_bh % HV
        is_valid = True
        if IS_VARLEN:
            if USE_GRAPH:
                i_n, i_t = load_chunk_indices(chunk_indices, i_t_o)
                is_valid = i_n >= 0
            else:
                i_n, i_t = tl.load(chunk_indices + i_t_o * 2).to(tl.int32), tl.load(
                    chunk_indices + i_t_o * 2 + 1
                ).to(tl.int32)
        if is_valid:
            if IS_VARLEN:
                bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(
                    cu_seqlens + i_n + 1
                ).to(tl.int64)
                T = (eos - bos).to(tl.int32)
            else:
                i_t = i_t_o
                bos = tl.cast(i_b, tl.int64) * T_seq

            if not MASK_DMA:
                row_base, o_t, m_t = chunk_token_rows(i_t, T, BT)
            else:
                row_base = tl.cast(0, tl.int64)
                o_t = tl.cast(i_t, tl.int64) * BT + tl.arange(0, BT)
                m_t = (o_t >= 0) & (o_t < T)
            o_read_t = clamp_token_rows(o_t, T) if SAFE_DMA else o_t
            o_i = tl.arange(0, BT)
            if BETA_T_CONTIG:
                beta_ptr = get_gate_base(beta, bos, i_b, i_h, T_seq, HV, IS_VARLEN)
                p_b = get_row_ptr(beta_ptr, row_base, o_read_t, True, HV, not MASK_DMA)
            else:
                p_b = add_token_rows(beta + (bos * HV + i_h), row_base, o_read_t, HV, not MASK_DMA)
            if DB_T_CONTIG:
                db_ptr = get_gate_base(db, bos, i_b, i_h, T_seq, HV, IS_VARLEN)
                p_db = get_row_ptr(db_ptr, row_base, o_t, True, HV, not MASK_DMA)
            else:
                p_db = add_token_rows(db + (bos * HV + i_h), row_base, o_t, HV, not MASK_DMA)
            # A is stored with stride-1 on the row axis. Load the contiguous
            # transpose and flip it in UB; a stride-(HV*BT) gather is much slower.
            # The BT axis is a full tile; only T can run past the sequence.
            m_p_AT = m_t[:, None]
            p_A = add_token_rows(
                A + (bos * HV + i_h) * BT, row_base, o_read_t[:, None], HV * BT, not MASK_DMA,
            ) + o_i[None, :]

            b_b = wy_load(p_b, m_t, MASK_DMA, SAFE_DMA).to(tl.float32)
            b_db = tl.zeros([BT], dtype=tl.float32)
            b_dA = tl.zeros([BT, BT], dtype=tl.float32)
            m_A = m_p_AT & m_t[None, :] if SAFE_DMA else m_p_AT
            b_A = tl.trans(wy_load(p_A, m_A, MASK_DMA, SAFE_DMA)).to(tl.float32)

            if USE_G:
                if G_T_CONTIG:
                    g_ptr = get_gate_base(g, bos, i_b, i_h, T_seq, HV, IS_VARLEN)
                    p_g = get_row_ptr(g_ptr, row_base, o_read_t, True, HV, not MASK_DMA)
                else:
                    p_g = add_token_rows(g + (bos * HV + i_h), row_base, o_read_t, HV, not MASK_DMA)
                b_g = wy_load(p_g, m_t, MASK_DMA, SAFE_DMA).to(tl.float32)
                b_g_exp = b_g if G_EXP_PRECOMP else exp2(b_g)
                b_bg = b_b * b_g_exp
                b_dg = tl.zeros([BT], dtype=tl.float32)

            k_ptr = k + (bos * H + i_h // (HV // H)) * K
            dk_ptr = dk + (bos * HV + i_h) * K
            dw_ptr = dw + (bos * HV + i_h) * K
            for i_k in range(tl.cdiv(K, BK)):
                o_k = i_k * BK + tl.arange(0, BK)
                m_k = (o_k >= 0) & (o_k < K)
                m_p_k = m_t[:, None] & m_k[None, :]
                o_read_k = tl.minimum(o_k, K - 1) if SAFE_DMA else o_k
                p_k = add_token_rows(k_ptr, row_base, o_read_t[:, None], H * K, not MASK_DMA) + o_read_k[None, :]
                p_dk = add_token_rows(dk_ptr, row_base, o_t[:, None], HV * K, not MASK_DMA) + o_k[None, :]
                p_dw = add_token_rows(dw_ptr, row_base, o_read_t[:, None], HV * K, not MASK_DMA) + o_read_k[None, :]
                b_k = wy_load(p_k, m_p_k, MASK_DMA, SAFE_DMA)
                b_dw = wy_load(p_dw, m_p_k, MASK_DMA, SAFE_DMA)
                if USE_G:
                    b_kbg = (b_k.to(tl.float32) * b_bg[:, None]).to(b_k.dtype)
                else:
                    b_kbg = (b_k.to(tl.float32) * b_b[:, None]).to(b_k.dtype)
                # Explicit transpose, then dot. Nested tl.trans() inside tl.dot
                # miscompiles in this kernel on triton-ascend.
                b_kbg_T = tl.trans(b_kbg)
                b_dA = tl.dot(b_dw, b_kbg_T, b_dA, allow_tf32=False)
                b_dkbg = tl.dot(b_A.to(b_dw.dtype), b_dw, allow_tf32=False).to(tl.float32)
                if SAFE_DMA:
                    b_dkbg = tl.where(m_p_k, b_dkbg, 0)
                b_k_f = b_k.to(tl.float32)
                if USE_G:
                    b_dk = b_dkbg * b_bg[:, None]
                    b_db += b_g_exp * tl.sum(b_dkbg * b_k_f, 1)
                    b_dg += tl.sum(b_dkbg * b_kbg.to(tl.float32), 1)
                else:
                    b_dk = b_dkbg * b_b[:, None]
                    b_db += tl.sum(b_dkbg * b_k_f, 1)
                mstore(p_dk, b_dk.to(p_dk.dtype.element_ty), m_p_k, MASK_DMA)

            v_ptr = v + (bos * HV + i_h) * V
            dv_ptr = dv + (bos * HV + i_h) * V
            du_ptr = du + (bos * HV + i_h) * V
            for i_v in range(tl.cdiv(V, BV)):
                o_v = i_v * BV + tl.arange(0, BV)
                m_v = (o_v >= 0) & (o_v < V)
                m_p_v = m_t[:, None] & m_v[None, :]
                o_read_v = tl.minimum(o_v, V - 1) if SAFE_DMA else o_v
                p_v = add_token_rows(v_ptr, row_base, o_read_t[:, None], HV * V, not MASK_DMA) + o_read_v[None, :]
                p_dv = add_token_rows(dv_ptr, row_base, o_t[:, None], HV * V, not MASK_DMA) + o_v[None, :]
                p_du = add_token_rows(du_ptr, row_base, o_read_t[:, None], HV * V, not MASK_DMA) + o_read_v[None, :]
                b_v = wy_load(p_v, m_p_v, MASK_DMA, SAFE_DMA)
                b_du = wy_load(p_du, m_p_v, MASK_DMA, SAFE_DMA)
                b_vb = (b_v.to(tl.float32) * b_b[:, None]).to(b_v.dtype)
                b_vb_T = tl.trans(b_vb)
                b_dA = tl.dot(b_du, b_vb_T, b_dA, allow_tf32=False)
                b_dvb = tl.dot(b_A.to(b_du.dtype), b_du, allow_tf32=False).to(tl.float32)
                if SAFE_DMA:
                    b_dvb = tl.where(m_p_v, b_dvb, 0)
                b_v_f = b_v.to(tl.float32)
                b_dv = b_dvb * b_b[:, None]
                b_db += tl.sum(b_dvb * b_v_f, 1)
                mstore(p_dv, b_dv.to(p_dv.dtype.element_ty), m_p_v, MASK_DMA)

            p_dA = add_token_rows(
                dA + (bos * HV + i_h) * BT, row_base, o_t[:, None], HV * BT, not MASK_DMA,
            ) + o_i[None, :]
            mstore(p_dA, tl.trans(b_dA).to(p_dA.dtype.element_ty), m_p_AT, MASK_DMA)
            mstore(p_db, b_db.to(p_db.dtype.element_ty), m_t, MASK_DMA)
            if USE_G:
                if DG_T_CONTIG:
                    dg_ptr = get_gate_base(dg, bos, i_b, i_h, T_seq, HV, IS_VARLEN)
                    p_dg = get_row_ptr(dg_ptr, row_base, o_t, True, HV, not MASK_DMA)
                else:
                    p_dg = add_token_rows(dg + (bos * HV + i_h), row_base, o_t, HV, not MASK_DMA)
                mstore(p_dg, b_dg.to(p_dg.dtype.element_ty), m_t, MASK_DMA)


@triton.jit(do_not_specialize=['T'])
def chunk_gated_delta_rule_bwd_kernel_wy_da_mask_dot1_npu(
    A, dA_scr, dA_mid,
    cu_seqlens, chunk_indices, T,
    HV: tl.constexpr, BT: tl.constexpr,
    IS_VARLEN: tl.constexpr, MASK_DMA: tl.constexpr,
    NT_OFFSET: tl.constexpr, BH_OFFSET: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    i_t = tl.program_id(0) + NT_OFFSET
    i_bh = tl.program_id(1) + BH_OFFSET
    i_b, i_h = i_bh // HV, i_bh % HV
    if IS_VARLEN:
        if USE_GRAPH:
            i_n, i_t = load_chunk_indices(chunk_indices, i_t)
            if i_n < 0:
                return
        else:
            i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(
                chunk_indices + i_t * 2 + 1
            ).to(tl.int32)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(
            cu_seqlens + i_n + 1
        ).to(tl.int64)
        T = (eos - bos).to(tl.int32)
    else:
        bos = tl.cast(i_b, tl.int64) * T
        eos = bos + T

    # Same column-contiguous layout as da_dot2. Load the transpose and compute
    # (dA @ A)^T = A^T @ dA^T so the dot sees a stride-1 K axis.
    o_i = tl.arange(0, BT)
    base = (bos * HV + i_h) * BT
    if MASK_DMA:
        o_t = tl.cast(i_t, tl.int64) * BT + tl.arange(0, BT)
        m_t = o_t < T
        o_col = tl.minimum(o_t, tl.maximum(T - 1, 0))
        scale = tl.where(m_t, 1.0, 0.0)
        p_A = A + base + o_col[:, None] * (HV * BT) + o_i[None, :]
        p_in = dA_scr + base + o_col[:, None] * (HV * BT) + o_i[None, :]
        p_out = dA_mid + base + o_t[:, None] * (HV * BT) + o_i[None, :]
    else:
        row_base, o_t, m_t = chunk_token_rows(i_t, T, BT)
        p_A = add_token_rows(A + base, row_base, o_t[:, None], HV * BT, True) + o_i[None, :]
        p_in = add_token_rows(dA_scr + base, row_base, o_t[:, None], HV * BT, True) + o_i[None, :]
        p_out = add_token_rows(dA_mid + base, row_base, o_t[:, None], HV * BT, True) + o_i[None, :]
    b_AT = tl.load(p_A).to(tl.float32)
    b_dAT = tl.load(p_in).to(tl.float32)
    if MASK_DMA:
        b_AT = b_AT * scale[:, None]
        b_dAT = b_dAT * scale[:, None]
    m_T = (o_i[None, :] > o_i[:, None]) & (m_t[:, None] & m_t[None, :])
    b_dAT = tl.where(m_T, b_dAT, 0)
    b_outT = tl.dot(b_AT, b_dAT, allow_tf32=False)
    if MASK_DMA:
        tl.store(p_out, b_outT.to(p_out.dtype.element_ty), mask=m_t[:, None])
    else:
        tl.store(p_out, b_outT.to(p_out.dtype.element_ty))


@triton.jit(do_not_specialize=['T'])
def chunk_gated_delta_rule_bwd_kernel_wy_da_dot2_npu(
    A, dA_mid, dA_out,
    cu_seqlens, chunk_indices, T,
    HV: tl.constexpr, BT: tl.constexpr,
    IS_VARLEN: tl.constexpr, MASK_DMA: tl.constexpr,
    NT_OFFSET: tl.constexpr, BH_OFFSET: tl.constexpr,
    g=None, USE_G: tl.constexpr = False, G_T_CONTIG: tl.constexpr = False,
    USE_GRAPH: tl.constexpr = False,
):
    i_t = tl.program_id(0) + NT_OFFSET
    i_bh = tl.program_id(1) + BH_OFFSET
    i_b, i_h = i_bh // HV, i_bh % HV
    if IS_VARLEN:
        if USE_GRAPH:
            i_n, i_t = load_chunk_indices(chunk_indices, i_t)
            if i_n < 0:
                return
        else:
            i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = (eos - bos).to(tl.int32)
    else:
        bos = tl.cast(i_b, tl.int64) * T
        eos = bos + T

    # Memory layout is column-contiguous: logical[i, j] lives at i + j*(HV*BT).
    # Loading that tile with j as the last pointer axis is a stride-(HV*BT)
    # gather and makes this dot ~7x slower than the block-pointer version.
    # Load j as the contiguous axis (so the tile is the transpose) and compute
    # (A @ dA)^T = dA^T @ A^T, which stores back into the same layout.
    o_i = tl.arange(0, BT)
    base = (bos * HV + i_h) * BT
    if MASK_DMA:
        o_t = tl.cast(i_t, tl.int64) * BT + tl.arange(0, BT)
        m_t = o_t < T
        o_col = tl.minimum(o_t, tl.maximum(T - 1, 0))
        scale = tl.where(m_t, 1.0, 0.0)
        p_A = A + base + o_col[:, None] * (HV * BT) + o_i[None, :]
        p_in = dA_mid + base + o_col[:, None] * (HV * BT) + o_i[None, :]
        p_out = dA_out + base + o_t[:, None] * (HV * BT) + o_i[None, :]
    else:
        row_base, o_t, m_t = chunk_token_rows(i_t, T, BT)
        p_A = add_token_rows(A + base, row_base, o_t[:, None], HV * BT, True) + o_i[None, :]
        p_in = add_token_rows(dA_mid + base, row_base, o_t[:, None], HV * BT, True) + o_i[None, :]
        p_out = add_token_rows(dA_out + base, row_base, o_t[:, None], HV * BT, True) + o_i[None, :]
    b_AT = tl.load(p_A).to(tl.float32)
    b_dAT = tl.load(p_in).to(tl.float32)
    if MASK_DMA:
        b_AT = b_AT * scale[:, None]
        b_dAT = b_dAT * scale[:, None]
    b_outT = tl.dot(b_dAT, b_AT, allow_tf32=False)
    m_T = (o_i[None, :] > o_i[:, None]) & (m_t[:, None] & m_t[None, :])
    b_outT = tl.where(m_T, -b_outT, 0)
    if USE_G:
        tl.static_assert(not IS_VARLEN and not MASK_DMA)
        if G_T_CONTIG:
            g_ptr = get_gate_base(g, bos, i_b, i_h, T, HV, False)
            p_g = get_row_ptr(g_ptr, row_base, o_t, True, HV, True)
        else:
            p_g = add_token_rows(g + (bos * HV + i_h), row_base, o_t, HV, True)
        b_g = tl.load(p_g).to(tl.float32)
        # the accumulator is transposed, so the gate difference follows its column/row order.
        b_prod = b_outT * exp2(b_g[None, :] - b_g[:, None])
        b_outT = tl.where(b_prod == b_prod, b_prod, 0.0)
    if MASK_DMA:
        tl.store(p_out, b_outT.to(dA_out.dtype.element_ty), mask=m_t[:, None])
    else:
        tl.store(p_out, b_outT.to(dA_out.dtype.element_ty))


@triton.jit(do_not_specialize=['T'])
def chunk_gated_delta_rule_bwd_kernel_wy_da_gate_npu(
    g, dA_out,
    cu_seqlens, chunk_indices, T,
    HV: tl.constexpr, BT: tl.constexpr,
    IS_VARLEN: tl.constexpr, G_T_CONTIG: tl.constexpr,
    NT_OFFSET: tl.constexpr, BH_OFFSET: tl.constexpr,
    MASK_DMA: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    i_t = tl.program_id(0) + NT_OFFSET
    i_bh = tl.program_id(1) + BH_OFFSET
    i_b, i_h = i_bh // HV, i_bh % HV
    T_seq = T
    if IS_VARLEN:
        if USE_GRAPH:
            i_n, i_t = load_chunk_indices(chunk_indices, i_t)
            if i_n < 0:
                return
        else:
            i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(
                chunk_indices + i_t * 2 + 1
            ).to(tl.int32)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(
            cu_seqlens + i_n + 1
        ).to(tl.int64)
        T = (eos - bos).to(tl.int32)
    else:
        bos = tl.cast(i_b, tl.int64) * T

    o_i = tl.arange(0, BT)
    # Masked and aligned bodies stay in separate constexpr arms. Sharing them
    # pulls both DMA formulas into one compilation and overflows UB.
    if MASK_DMA:
        o_t = tl.cast(i_t, tl.int64) * BT + tl.arange(0, BT)
        m_t = o_t < T
        if G_T_CONTIG:
            g_ptr = get_gate_base(g, bos, i_b, i_h, T_seq, HV, IS_VARLEN)
            p_g = g_ptr + o_t
        else:
            p_g = g + (bos * HV + i_h) + o_t * HV
        if USE_GRAPH:
            # keep dot2's transposed layout through the gate update.
            m_dA = m_t[:, None]
            p_dA = dA_out + (bos * HV + i_h) * BT + o_t[:, None] * (HV * BT) + o_i[None, :]
        else:
            m_dA = m_t[None, :]
            p_dA = dA_out + (bos * HV + i_h) * BT + o_i[:, None] + o_t[None, :] * (HV * BT)
        b_g = tl.load(p_g, mask=m_t, other=0).to(tl.float32)
        b_dA = tl.load(p_dA, mask=m_dA, other=0).to(tl.float32)
        if USE_GRAPH:
            # dot2 stores the strict upper triangle in transposed order.
            m_valid = (o_i[None, :] > o_i[:, None]) & (m_t[:, None] & m_t[None, :])
            diff = tl.where(m_valid, b_g[None, :] - b_g[:, None], 0.0)
            b_dA = tl.where(m_valid, b_dA * exp2(diff), 0.0)
        else:
            b_prod = b_dA * exp2(b_g[:, None] - b_g[None, :])
            b_dA = tl.where(b_prod == b_prod, b_prod, 0.0)
        tl.store(p_dA, b_dA.to(p_dA.dtype.element_ty), mask=m_dA)
    else:
        row_base, o_t, m_t = chunk_token_rows(i_t, T, BT)
        if G_T_CONTIG:
            g_ptr = get_gate_base(g, bos, i_b, i_h, T_seq, HV, IS_VARLEN)
            p_g = (g_ptr + row_base) + o_t
        else:
            p_g = (g + (bos * HV + i_h) + row_base * HV) + o_t * HV
        p_dA = (
            dA_out + (bos * HV + i_h) * BT + row_base * (HV * BT)
        ) + o_t[None, :] * (HV * BT) + o_i[:, None]
        b_g = tl.load(p_g).to(tl.float32)
        b_dA = tl.load(p_dA).to(tl.float32)
        b_prod = b_dA * exp2(b_g[:, None] - b_g[None, :])
        b_dA = tl.where(b_prod == b_prod, b_prod, 0.0)
        tl.store(p_dA, b_dA.to(p_dA.dtype.element_ty))


@triton.jit
def _load_wy_da_tail(base, o_safe, o_i, m_t, STRIDE: tl.constexpr, USE_GRAPH: tl.constexpr):
    # keep clamped rows on the outer axis for contiguous graph loads.
    if USE_GRAPH:
        b_dA = tl.trans(tl.load(base + o_safe[:, None] * STRIDE + o_i[None, :]))
    else:
        b_dA = tl.load(base + o_i[:, None] + o_safe[None, :] * STRIDE)
    return tl.where(m_t[None, :], b_dA.to(tl.float32), 0)


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.jit(do_not_specialize=['T', 'B', 'task_num', 'num_core'])
def chunk_gated_delta_rule_bwd_kernel_wy_finalize_k_npu(
    k, beta, dA_out, dk, db,
    cu_seqlens, chunk_indices, T, B,
    task_num, num_core,
    H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr,
    BT: tl.constexpr, BK: tl.constexpr,
    IS_VARLEN: tl.constexpr, BETA_T_CONTIG: tl.constexpr, DB_T_CONTIG: tl.constexpr,
    MASK_DMA: tl.constexpr, MASK_T: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    T_seq = T
    core_id = tl.program_id(0)
    for task_id in tl.range(core_id, task_num, num_core):
        i_t_o = task_id // (B * HV)
        i_bh = task_id % (B * HV)
        i_b, i_h = i_bh // HV, i_bh % HV
        is_valid = True
        if IS_VARLEN:
            if USE_GRAPH:
                i_n, i_t = load_chunk_indices(chunk_indices, i_t_o)
                is_valid = i_n >= 0
            else:
                i_n, i_t = tl.load(chunk_indices + i_t_o * 2).to(tl.int32), tl.load(
                    chunk_indices + i_t_o * 2 + 1
                ).to(tl.int32)
        if is_valid:
            if IS_VARLEN:
                bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(
                    cu_seqlens + i_n + 1
                ).to(tl.int64)
                T = (eos - bos).to(tl.int32)
            else:
                i_t = i_t_o
                bos = tl.cast(i_b, tl.int64) * T_seq

            o_i = tl.arange(0, BT)
            if BETA_T_CONTIG:
                beta_ptr = get_gate_base(beta, bos, i_b, i_h, T_seq, HV, IS_VARLEN)
            if DB_T_CONTIG:
                db_ptr = get_gate_base(db, bos, i_b, i_h, T_seq, HV, IS_VARLEN)

            # Ragged chunks: masked loads past T still issue the address and return
            # NaN. That lane sits on the dot reduction and poisons dk/db. Clamp the
            # index and drop it with a select — NaN * 0 stays NaN. Aligned chunks
            # keep int32 in-chunk rows so the DMA stays vectorized.
            if MASK_T:
                o_t = tl.cast(i_t, tl.int64) * BT + tl.arange(0, BT)
                m_t = (o_t >= 0) & (o_t < T)
                o_safe = tl.minimum(o_t, tl.maximum(tl.cast(T, tl.int64) - 1, 0))
                if BETA_T_CONTIG:
                    p_b = beta_ptr + (o_t if USE_GRAPH else o_safe)
                else:
                    p_b = beta + (bos * HV + i_h) + o_safe * HV
                if DB_T_CONTIG:
                    p_db = db_ptr + (o_t if USE_GRAPH else o_safe)
                else:
                    p_db = db + (bos * HV + i_h) + o_safe * HV
                p_dA = dA_out + (bos * HV + i_h) * BT
                b_b = tl.where(m_t, mload(p_b, m_t, USE_GRAPH).to(tl.float32), 0)
                b_db = tl.where(m_t, mload(p_db, m_t, USE_GRAPH).to(tl.float32), 0)
                b_dA = _load_wy_da_tail(p_dA, o_safe, o_i, m_t, HV * BT, USE_GRAPH)
            else:
                row_base, o_t, m_t = chunk_token_rows(i_t, T, BT)
                if BETA_T_CONTIG:
                    p_b = get_row_ptr(beta_ptr, row_base, o_t, True, HV, True)
                else:
                    p_b = add_token_rows(beta + (bos * HV + i_h), row_base, o_t, HV, True)
                if DB_T_CONTIG:
                    p_db = get_row_ptr(db_ptr, row_base, o_t, True, HV, True)
                else:
                    p_db = add_token_rows(db + (bos * HV + i_h), row_base, o_t, HV, True)
                p_dA = add_token_rows(
                    dA_out + (bos * HV + i_h) * BT, row_base, o_t[None, :], HV * BT, True,
                ) + o_i[:, None]
                b_b = mload(p_b, m_t, MASK_DMA).to(tl.float32)
                b_db = mload(p_db, m_t, MASK_DMA).to(tl.float32)
                b_dA = mload(p_dA, m_t[None, :], MASK_DMA).to(tl.float32)

            for i_k in range(tl.cdiv(K, BK)):
                o_k = i_k * BK + tl.arange(0, BK)
                m_k = (o_k >= 0) & (o_k < K)
                m_p_k = m_t[:, None] & m_k[None, :]
                if MASK_T:
                    p_k = k + (bos * H + i_h // (HV // H)) * K + o_safe[:, None] * (H * K) + o_k[None, :]
                    b_k = tl.where(m_t[:, None] & m_k[None, :], tl.load(p_k, mask=m_k[None, :], other=0).to(tl.float32), 0)
                else:
                    p_k = add_token_rows(
                        k + (bos * H + i_h // (HV // H)) * K, row_base, o_t[:, None], H * K, True,
                    ) + o_k[None, :]
                    b_k = mload(p_k, m_p_k, MASK_DMA).to(tl.float32)
                if MASK_T:
                    p_dk = dk + (bos * HV + i_h) * K + o_t[:, None] * (HV * K) + o_k[None, :]
                else:
                    p_dk = add_token_rows(
                        dk + (bos * HV + i_h) * K, row_base, o_t[:, None], HV * K, True,
                    ) + o_k[None, :]
                b_kb = b_k * b_b[:, None]
                b_dkb = tl.dot(b_dA, b_k, allow_tf32=False)
                b_dk = b_dkb * b_b[:, None] + tl.trans(tl.dot(tl.trans(b_kb), b_dA, allow_tf32=False))
                if MASK_T:
                    # Cube dots leave NaN in padded token rows. Drop them before the
                    # db reduction; a multiply would keep NaN (NaN * 0 stays NaN).
                    b_dkb = tl.where(m_t[:, None] & m_k[None, :], b_dkb, 0)
                    b_dk = tl.where(m_t[:, None] & m_k[None, :], b_dk, 0)
                    p_dk_in = dk + (bos * HV + i_h) * K + o_safe[:, None] * (HV * K) + o_k[None, :]
                    b_dk += tl.where(
                        m_t[:, None] & m_k[None, :],
                        tl.load(p_dk_in, mask=m_k[None, :], other=0).to(tl.float32),
                        0,
                    )
                else:
                    b_dk += mload(p_dk, m_p_k, MASK_DMA).to(tl.float32)
                b_db += tl.sum(b_dkb * b_k, 1)
                mstore(p_dk, b_dk.to(p_dk.dtype.element_ty), m_p_k, MASK_DMA)

            if MASK_T:
                b_db = tl.where(m_t, b_db, 0)
            mstore(p_db, b_db.to(p_db.dtype.element_ty), m_t, MASK_DMA)


@triton.jit(do_not_specialize=['T'])
def chunk_gated_delta_rule_bwd_kernel_wy_finalize_a2_dg_npu(
    k, beta, dA_out, dg, dg_out,
    cu_seqlens, chunk_indices, T,
    H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr,
    BT: tl.constexpr, BK: tl.constexpr,
    IS_VARLEN: tl.constexpr, BETA_T_CONTIG: tl.constexpr, DG_T_CONTIG: tl.constexpr,
    MASK_DMA: tl.constexpr, MASK_T: tl.constexpr,
    NT_OFFSET: tl.constexpr, BH_OFFSET: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    """Fuse A2 = (k k^T) * beta with an out-of-place update of dg.

    Launch with ``ascend_compile_kwargs()`` so BiShengIR 2.0 keeps one CV
    workspace slot. The 4-slot default overflows the 192KB UB.
    """
    i_t = tl.program_id(0) + NT_OFFSET
    i_bh = tl.program_id(1) + BH_OFFSET
    i_b, i_h = i_bh // HV, i_bh % HV
    T_seq = T
    if IS_VARLEN:
        if USE_GRAPH:
            i_n, i_t = load_chunk_indices(chunk_indices, i_t)
            if i_n < 0:
                return
        else:
            i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = (eos - bos).to(tl.int32)
    else:
        bos = tl.cast(i_b, tl.int64) * T

    o_i = tl.arange(0, BT)
    if BETA_T_CONTIG:
        beta_ptr = get_gate_base(beta, bos, i_b, i_h, T_seq, HV, IS_VARLEN)
    if DG_T_CONTIG:
        dg_ptr = get_gate_base(dg, bos, i_b, i_h, T_seq, HV, IS_VARLEN)
        dg_out_ptr = get_gate_base(dg_out, bos, i_b, i_h, T_seq, HV, IS_VARLEN)
    if MASK_T:
        o_t = tl.cast(i_t, tl.int64) * BT + tl.arange(0, BT)
        m_t = (o_t >= 0) & (o_t < T)
        o_safe = tl.minimum(o_t, tl.maximum(tl.cast(T, tl.int64) - 1, 0))
        if BETA_T_CONTIG:
            p_b = beta_ptr + (o_t if USE_GRAPH else o_safe)
        else:
            p_b = beta + (bos * HV + i_h) + o_safe * HV
        p_dA = dA_out + (bos * HV + i_h) * BT
        if DG_T_CONTIG:
            p_dg = dg_ptr + (o_t if USE_GRAPH else o_safe)
            p_dg_out = dg_out_ptr + (o_t if USE_GRAPH else o_safe)
        else:
            p_dg = dg + (bos * HV + i_h) + o_safe * HV
            p_dg_out = dg_out + (bos * HV + i_h) + o_safe * HV
        b_b = tl.where(m_t, mload(p_b, m_t, USE_GRAPH).to(tl.float32), 0)
    else:
        row_base, o_t, m_t = chunk_token_rows(i_t, T, BT)
        if BETA_T_CONTIG:
            p_b = get_row_ptr(beta_ptr, row_base, o_t, True, HV, True)
        else:
            p_b = add_token_rows(beta + (bos * HV + i_h), row_base, o_t, HV, True)
        p_dA = add_token_rows(
            dA_out + (bos * HV + i_h) * BT, row_base, o_t[None, :], HV * BT, True,
        ) + o_i[:, None]
        if DG_T_CONTIG:
            p_dg = get_row_ptr(dg_ptr, row_base, o_t, True, HV, True)
            p_dg_out = get_row_ptr(dg_out_ptr, row_base, o_t, True, HV, True)
        else:
            p_dg = add_token_rows(dg + (bos * HV + i_h), row_base, o_t, HV, True)
            p_dg_out = add_token_rows(dg_out + (bos * HV + i_h), row_base, o_t, HV, True)
        b_b = mload(p_b, m_t, MASK_DMA).to(tl.float32)
    b_A2 = tl.zeros([BT, BT], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = (o_k >= 0) & (o_k < K)
        if MASK_T:
            p_k = k + (bos * H + i_h // (HV // H)) * K + o_safe[:, None] * (H * K) + o_k[None, :]
            b_k = tl.where(m_t[:, None] & m_k[None, :], tl.load(p_k, mask=m_k[None, :], other=0).to(tl.float32), 0)
            b_A2 = tl.dot(b_k, tl.trans(b_k), b_A2, allow_tf32=False)
        else:
            m_p_k = m_t[:, None] & m_k[None, :]
            p_k = add_token_rows(
                k + (bos * H + i_h // (HV // H)) * K, row_base, o_t[:, None], H * K, True,
            ) + o_k[None, :]
            b_k = mload(p_k, m_p_k, MASK_DMA).to(tl.float32)
            b_A2 = tl.dot(b_k, tl.trans(b_k), b_A2, allow_tf32=False)
    if MASK_T:
        b_A2 = tl.where(m_t[:, None] & m_t[None, :], b_A2, 0)
    b_A2 *= b_b[:, None]
    if MASK_T:
        b_dA = _load_wy_da_tail(p_dA, o_safe, o_i, m_t, HV * BT, USE_GRAPH)
    else:
        b_dA = mload(p_dA, m_t[None, :], MASK_DMA).to(tl.float32)
    b_prod = b_dA * b_A2
    if MASK_T:
        # Both row and column sums run over the padded token axis.
        b_prod = tl.where(m_t[:, None] & m_t[None, :], b_prod, 0)
        b_dg = tl.where(m_t, mload(p_dg, m_t, USE_GRAPH).to(tl.float32), 0)
    else:
        b_dg = mload(p_dg, m_t, MASK_DMA).to(tl.float32)
    b_dg += tl.sum(b_prod, axis=1) - tl.sum(b_prod, axis=0)
    if MASK_T:
        b_dg = tl.where(m_t, b_dg, 0)
    mstore(p_dg_out, b_dg.to(p_dg_out.dtype.element_ty), m_t, MASK_DMA)


@register(chunk_gated_delta_rule_bwd_wy, backend=TritonAscendBackend)
def chunk_gated_delta_rule_bwd_wy_npu(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    dw: torch.Tensor,
    du: torch.Tensor,
    g: torch.Tensor | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    use_graph: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    B, T, H, K = k.shape
    HV, V = v.shape[2], v.shape[-1]
    BT = A.shape[-1]
    if cu_seqlens is None and T >= 8 * BT and T % BT:
        T_pad = triton.cdiv(T, BT) * BT
        dk, dv, db, dg = chunk_gated_delta_rule_bwd_wy_npu(
            k=_pad_dense_tail_tokens(k, T_pad),
            v=_pad_dense_tail_tokens(v, T_pad),
            beta=_pad_dense_tail_tokens(beta, T_pad),
            A=_pad_dense_tail_tokens(A, T_pad),
            dw=_pad_dense_tail_tokens(dw, T_pad),
            du=_pad_dense_tail_tokens(du, T_pad),
            g=_pad_dense_tail_tokens(g, T_pad, repeat_last=True),
        )
        dk, dv, db = (x[:, :T].contiguous() for x in (dk, dv, db))
        if dg is not None:
            dg_valid = dg[:, :T].contiguous()
            dg_valid[:, -1] += dg[:, T:].sum(1)
            dg = dg_valid
        return dk, dv, db, dg

    # Partial heads mask every BK/BV=128 load. Pad onto that tile (the aligned
    # D=128 kernel already fits) and slice dk/dv back.
    K_orig, V_orig = K, V
    if cu_seqlens is None and T % BT == 0:
        k_pad = triton.next_power_of_2(K)
        v_pad = triton.next_power_of_2(V)
        if k_pad <= 256 and v_pad <= 256 and (k_pad != K or v_pad != V):
            if k_pad != K:
                k = torch.nn.functional.pad(k, (0, k_pad - K))
                dw = torch.nn.functional.pad(dw, (0, k_pad - K))
            if v_pad != V:
                v = torch.nn.functional.pad(v, (0, v_pad - V))
                du = torch.nn.functional.pad(du, (0, v_pad - V))
            K, V = k_pad, v_pad
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    is_varlen = cu_seqlens is not None
    mask_time = use_graph or time_axis_needs_mask(T, BT, cu_seqlens)
    BK = get_wy_block_size(BT, K, PREPARE_BWD_KV_MEM_MULT, MAX_TILE_BWD_KV)
    BV = get_wy_block_size(BT, V, PREPARE_BWD_KV_MEM_MULT, MAX_TILE_BWD_KV)
    # MASK_T keeps the clamped index, the select, and a second dA. BK=128 then
    # asks for 246272 B. Aligned launches keep BK=128.
    fin_max = 64 if mask_time else MAX_TILE_BWD
    BK_FIN = get_wy_block_size(BT, K, PREPARE_BWD_K_MEM_MULT, fin_max)
    use_g = g is not None
    fuse_g = use_g and not is_varlen and not mask_time and BT == 64 and B > 0 and T > 0 and HV > 0

    dk = (k.new_zeros if use_graph else k.new_empty)(B, T, HV, K)
    dv = (torch.zeros_like if use_graph else torch.empty_like)(v)
    db, db_t_contig = allocate_time_buffer(B, T, HV, dtype=beta.dtype, device=k.device)
    beta_arg, beta_t_contig = prepare_beta_input(beta, HV)
    dg, dg_t_contig = None, False
    g_gate, g_t_contig = None, False
    g_k_arg = k
    g_exp_precomp = False
    if use_g:
        dg, dg_t_contig = allocate_time_buffer(B, T, HV, dtype=g.dtype, device=k.device)
        g_gate, g_t_contig = prepare_gate_input(g, HV)
        g_k_arg = g_gate
        if not is_varlen:
            g_k_arg = torch.exp2(g_gate.float()).to(g_gate.dtype)
            g_exp_precomp = True
    if use_graph:
        db.zero_()
        if dg is not None:
            dg.zero_()
    dg_arg = dg if use_g else beta
    dA_scr = torch.empty_like(A, dtype=torch.float32)
    dA_mid = torch.empty_like(A, dtype=torch.float32)
    if use_graph:
        # dot1 consumes every active scratch row before dot2 overwrites those same rows.
        dA_out = dA_scr
    elif fuse_g:
        # dot2 is the last reader of each independent full dA_mid tile.
        dA_out = dA_mid
    else:
        dA_out = torch.empty_like(A, dtype=torch.float32)

    mask_dma = use_graph or need_dma_mask(T, BT, K, BK, V, BV, is_varlen, cu_seqlens)
    mask_fin = use_graph or need_dma_mask(T, BT, K, BK_FIN, K, BK_FIN, is_varlen, cu_seqlens)
    base = dict(
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        BT=BT,
        IS_VARLEN=is_varlen,
        USE_GRAPH=use_graph,
    )
    core_base = dict(B=B, **base)
    task_num = NT * B * HV
    launch_wy_core_grid(
        chunk_gated_delta_rule_bwd_kernel_wy_kv_npu,
        task_num=task_num,
        kernel_kwargs=dict(
            **ascend_disable_dynamiccv(),
            k=k,
            v=v,
            beta=beta_arg,
            g=g_k_arg,
            A=A,
            dw=dw,
            du=du,
            dA=dA_scr,
            dk=dk,
            dv=dv,
            db=db,
            dg=dg_arg,
            H=H,
            HV=HV,
            K=K,
            V=V,
            BK=BK,
            BV=BV,
            USE_G=use_g,
            G_T_CONTIG=g_t_contig,
            BETA_T_CONTIG=beta_t_contig,
            DG_T_CONTIG=dg_t_contig,
            DB_T_CONTIG=db_t_contig,
            G_EXP_PRECOMP=g_exp_precomp,
            MASK_DMA=mask_dma,
            **core_base,
        ),
    )
    launch_wy_kernel(
        chunk_gated_delta_rule_bwd_kernel_wy_da_mask_dot1_npu,
        NT=NT,
        bh_total=B * HV,
        kernel_kwargs=dict(
            A=A,
            dA_scr=dA_scr,
            dA_mid=dA_mid,
            HV=HV,
            MASK_DMA=mask_time,
            **base,
        ),
    )
    launch_wy_kernel(
        chunk_gated_delta_rule_bwd_kernel_wy_da_dot2_npu,
        NT=NT,
        bh_total=B * HV,
        kernel_kwargs=dict(
            A=A,
            dA_mid=dA_mid,
            dA_out=dA_out,
            g=g_gate if fuse_g else None,
            USE_G=fuse_g,
            G_T_CONTIG=g_t_contig if fuse_g else False,
            HV=HV,
            MASK_DMA=mask_time,
            **base,
        ),
    )
    if use_g and not fuse_g:
        launch_wy_kernel(
            chunk_gated_delta_rule_bwd_kernel_wy_da_gate_npu,
            NT=NT,
            bh_total=B * HV,
            kernel_kwargs=dict(
                g=g_gate,
                dA_out=dA_out,
                HV=HV,
                G_T_CONTIG=g_t_contig,
                MASK_DMA=mask_time,
                **base,
            ),
        )
    launch_wy_core_full_tail(
        chunk_gated_delta_rule_bwd_kernel_wy_finalize_k_npu,
        task_num=task_num,
        kernel_kwargs=dict(
            **ascend_disable_dynamiccv(),
            k=k,
            beta=beta_arg,
            dA_out=dA_out,
            dk=dk,
            db=db,
            H=H,
            HV=HV,
            K=K,
            BK=BK_FIN,
            BETA_T_CONTIG=beta_t_contig,
            DB_T_CONTIG=db_t_contig,
            MASK_DMA=mask_fin,
            MASK_T=mask_time,
            **core_base,
        ),
        feature_mask=need_dma_mask(
            T, BT, K, BK_FIN, K, BK_FIN, is_varlen, cu_seqlens, time_dma=False,
        ),
    )
    if use_g:
        # Repeated writes of a tile must read its original gradient contribution.
        dg_out = (torch.zeros_like if use_graph else torch.empty_like)(dg)
        launch_wy_kernel_full_tail(
            chunk_gated_delta_rule_bwd_kernel_wy_finalize_a2_dg_npu,
            NT=NT,
            bh_total=B * HV,
            kernel_kwargs=dict(
                k=k,
                beta=beta_arg,
                dA_out=dA_out,
                dg=dg_arg,
                dg_out=dg_out,
                H=H,
                HV=HV,
                K=K,
                BK=BK_FIN,
                BETA_T_CONTIG=beta_t_contig,
                DG_T_CONTIG=dg_t_contig,
                MASK_DMA=mask_fin,
                MASK_T=mask_time,
                **base,
            ),
            feature_mask=need_dma_mask(
                T, BT, K, BK_FIN, K, BK_FIN, is_varlen, cu_seqlens, time_dma=False,
            ),
            compile_kwargs=ascend_compile_kwargs(),
        )
        dg = dg_out
    if H != HV:
        dk = dk.view(B, T, H, HV // H, K).sum(3)
    if K_orig != K:
        dk = dk[..., :K_orig].contiguous()
    if V_orig != V:
        dv = dv[..., :V_orig].contiguous()
    if db_t_contig:
        db = db.transpose(1, 2).contiguous()
    if use_g and dg_t_contig:
        dg = dg.transpose(1, 2).contiguous()
    return dk, dv, db, dg


@register(chunk_gated_delta_rule_bwd_wy_dqkg, backend=TritonAscendBackend)
def chunk_gated_delta_rule_bwd_wy_dqkg_npu(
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
    use_graph: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    B, T, _, K = k.shape
    HV = v.shape[2]
    bwd_dqkwg = chunk_bwd_dqkwg
    bwd_wy = chunk_gated_delta_rule_bwd_wy
    if use_graph:
        bwd_dqkwg = partial(chunk_bwd_dqkwg_npu, use_graph=True)
        bwd_wy = partial(chunk_gated_delta_rule_bwd_wy_npu, use_graph=True)
    dq, dk, dw, dg = bwd_dqkwg(
        q=q,
        k=k,
        v=v_new,
        do=do,
        h=h,
        dh=dh,
        # w only determines the shape of dw, and graph mode requires equal head counts.
        w=k if use_graph else k.new_empty(B, T, HV, K),
        g=g,
        dv=dv,
        scale=scale,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
    )
    dk2, dv2, db, dg2 = bwd_wy(
        k=k,
        v=v,
        beta=beta,
        A=A,
        dw=dw,
        du=dv,
        g=g,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    if use_graph:
        sum_chunk_gradients(dk, dk2)
        if dg is not None:
            sum_chunk_gradients(dg, dg2)
    else:
        dk.add_(dk2)
        if dg is not None:
            dg.add_(dg2)
    return dq, dk, dv2, db, dg
