# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""GDN-2 chunk backward kernels for triton-ascend."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from fla.backends import TritonAscendBackend, register
from fla.ops.common.backends.triton_ascend.chunk_delta_h import _pad_dense_tail_tokens, need_dma_mask
from fla.ops.gdn2.backends.triton_ascend.chunk_dense import use_dense_tiles
from fla.ops.gdn2.chunk_bwd_wy import chunk_gdn2_bwd_wy_dqkg
from fla.ops.kda.backends.triton_ascend.chunk_bwd import chunk_kda_bwd_kernel_wy_k_part_npu
from fla.ops.utils import prepare_chunk_indices, prepare_chunk_offsets
from fla.ops.utils.op import exp2
from fla.ops.utils.triton_ascend.addressing import mload, mstore
from fla.utils import ascend_compile_kwargs, input_guard, is_ascend_950
from fla.utils.ascend_ub_manager import compute_row_tile_block_size, get_npu_properties

SUB_CHUNK_SIZE = 16
BWD_MEM_MULT = 10.0
SAFETY_MARGIN = 0.80
FALLBACK_TILE = 16
MAX_TILE = 128


def get_bwd_tile(size: int, block_rows: int) -> int:
    return compute_row_tile_block_size(
        block_rows,
        size,
        BWD_MEM_MULT,
        tiling_row=False,
        safety_margin=SAFETY_MARGIN,
        fallback=FALLBACK_TILE,
        min_block=16,
        max_block=min(MAX_TILE, triton.next_power_of_2(size)),
    )


def prepare_time_contiguous_input(x: torch.Tensor, num_heads: int, *, transpose: bool = True) -> tuple[torch.Tensor, bool]:
    if num_heads == 1 or not transpose:
        return x, False
    return x.transpose(1, 2).contiguous(), True


@triton.jit(do_not_specialize=['T', 'task_num', 'num_core', 'BH'])
def chunk_gdn2_bwd_kernel_wy_v_part_npu(
    v,
    w_gate,
    A,
    dv,
    dv2,
    dw,
    dA_acc,
    cu_seqlens,
    chunk_indices,
    T,
    BH,
    task_num,
    num_core,
    H: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    T_CONTIG: tl.constexpr,
    ALIGNED: tl.constexpr,
):
    core_id = tl.program_id(0)
    T_seq = T

    for task_id in tl.range(core_id, task_num, num_core):
        i_t = task_id // BH
        i_bh = task_id % BH
        i_b, i_h = i_bh // H, i_bh % H

        if IS_VARLEN:
            i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(
                chunk_indices + i_t * 2 + 1,
            ).to(tl.int32)
            bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
            T = (eos - bos).to(tl.int32)
        else:
            bos = tl.cast(i_b, tl.int64) * T

        if T_CONTIG:
            if IS_VARLEN:
                head_off = tl.cast(i_h, tl.int64) * T_seq
                v_ptr = v + (head_off + bos) * V
                w_ptr = w_gate + (head_off + bos) * V
                dv_ptr = dv + (head_off + bos) * V
                A_ptr = A + (head_off + bos) * BT
            else:
                head_off = (tl.cast(i_b, tl.int64) * H + i_h) * T_seq
                v_ptr = v + head_off * V
                w_ptr = w_gate + head_off * V
                dv_ptr = dv + head_off * V
                A_ptr = A + head_off * BT
            value_stride_t = V
            a_stride_t = BT
        else:
            v_ptr = v + (bos * H + i_h) * V
            w_ptr = w_gate + (bos * H + i_h) * V
            dv_ptr = dv + (bos * H + i_h) * V
            A_ptr = A + (bos * H + i_h) * BT
            value_stride_t = H * V
            a_stride_t = H * BT

        dv2_ptr = dv2 + (bos * H + i_h) * V
        dw_ptr = dw + (bos * H + i_h) * V
        dA_ptr = dA_acc + (bos * H + i_h) * BT
        o_i = tl.arange(0, BT)
        m_i = (o_i >= 0) & (o_i < tl.minimum(BT, T - i_t * BT))
        o_t = tl.cast(i_t, tl.int64) * BT + tl.arange(0, BT)
        m_t = (o_t >= 0) & (o_t < T)
        m_p_A = m_i[:, None] & m_t[None, :]
        p_A = A_ptr + o_i[:, None] + o_t[None, :] * a_stride_t
        if ALIGNED:
            b_A = tl.trans(tl.load(A_ptr + o_t[:, None] * a_stride_t + o_i[None, :]))
        else:
            b_A = tl.load(p_A, mask=m_p_A, other=0)
        # Masked loads still return NaN past the sequence. Those lanes sit on
        # the token reduction and poison valid dv rows.
        if not ALIGNED and (IS_VARLEN or T % BT != 0):
            b_A = tl.where(m_p_A, b_A, 0)
        b_dA = tl.zeros([BT, BT], dtype=tl.float32)

        # Launch BV stays at _get_tile. A full [BT, 128] fp32 v*w product,
        # its transpose, and the varlen selects ask for 1703936 bits against
        # the 192 KiB UB, and ascend_compile_kwargs does not lower that peak.
        # Narrow only this dot to 64-wide V slices.
        DOT_BV: tl.constexpr = 64 if BV > 64 else BV
        # Keep the slice loop intact. Unrolling both slices puts every tile
        # in one block and the UB peak goes up, not down.
        for i_v in tl.range(tl.cdiv(V, BV), loop_unroll_factor=1):
            for i_s in tl.range(BV // DOT_BV, loop_unroll_factor=1):
                o_v = i_v * BV + i_s * DOT_BV + tl.arange(0, DOT_BV)
                m_v = (o_v >= 0) & (o_v < V)
                m_p_v = m_t[:, None] & m_v[None, :]
                p_v = v_ptr + o_t[:, None] * value_stride_t + o_v[None, :]
                p_w = w_ptr + o_t[:, None] * value_stride_t + o_v[None, :]
                p_dv = dv_ptr + o_t[:, None] * value_stride_t + o_v[None, :]
                b_v = mload(p_v, m_p_v, not ALIGNED)
                b_w = mload(p_w, m_p_v, not ALIGNED)
                b_dv = mload(p_dv, m_p_v, not ALIGNED)
                if not ALIGNED and (IS_VARLEN or T % BT != 0):
                    b_v = tl.where(m_p_v, b_v, 0)
                    b_w = tl.where(m_p_v, b_w, 0)
                    b_dv = tl.where(m_p_v, b_dv, 0)
                b_dvb = tl.dot(b_A.to(tl.float32), b_dv.to(tl.float32), allow_tf32=False)

                p_dv2 = dv2_ptr + o_t[:, None] * (H * V) + o_v[None, :]
                p_dw = dw_ptr + o_t[:, None] * (H * V) + o_v[None, :]
                mstore(p_dv2, (b_dvb * b_w).to(p_dv2.dtype.element_ty), m_p_v, not ALIGNED)
                mstore(p_dw, (b_dvb * b_v).to(p_dw.dtype.element_ty), m_p_v, not ALIGNED)

                b_dA = tl.dot(
                    b_dv.to(tl.float32),
                    tl.trans(b_v.to(tl.float32) * b_w.to(tl.float32)),
                    b_dA,
                    allow_tf32=False,
                )

        m_p_dA = m_t[:, None] & m_i[None, :]
        p_dA = dA_ptr + o_t[:, None] * (H * BT) + o_i[None, :]
        mstore(p_dA, b_dA.to(p_dA.dtype.element_ty), m_p_dA, not ALIGNED)


@triton.jit(do_not_specialize=['T', 'task_num', 'num_core', 'BH'])
def chunk_gdn2_bwd_kernel_wy_gate_dw_npu(
    h,
    dv,
    gate_dw,
    cu_seqlens,
    chunk_indices,
    chunk_offsets,
    T,
    BH,
    task_num,
    num_core,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    G_T_CONTIG: tl.constexpr,
    K_OFFSET: tl.constexpr,
):
    """Contract dv against h into ``gate_dw``.

    Kept apart from the epilogue: together they ask for 1703936 bits against
    1572864, and ``ascend_compile_kwargs`` does not lower that peak.
    """
    i_k = K_OFFSET
    core_id = tl.program_id(0)
    T_seq = T

    for task_id in tl.range(core_id, task_num, num_core):
        i_t = task_id // BH
        i_bh = task_id % BH
        i_b, i_h = i_bh // H, i_bh % H

        if IS_VARLEN:
            i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(
                chunk_indices + i_t * 2 + 1,
            ).to(tl.int32)
            bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
            T = (eos - bos).to(tl.int32)
            i_tg = tl.load(chunk_offsets + i_n).to(tl.int64) + tl.cast(i_t, tl.int64)
        else:
            i_tg = tl.cast(i_b, tl.int64) * tl.cdiv(T, BT) + i_t
            bos = tl.cast(i_b, tl.int64) * T

        if G_T_CONTIG:
            if IS_VARLEN:
                head_off = tl.cast(i_h, tl.int64) * T_seq + bos
            else:
                head_off = (tl.cast(i_b, tl.int64) * H + i_h) * T_seq
            dv_ptr = dv + head_off * V
            dv_stride_t = V
        else:
            dv_ptr = dv + (bos * H + i_h) * V
            dv_stride_t = H * V

        h_ptr = h + (i_tg * H + i_h) * K * V
        dw_ptr = gate_dw + (bos * H + i_h) * K

        b_dw = tl.zeros([BT, BK], dtype=tl.float32)
        for i_v in range(tl.cdiv(V, BV)):
            o_t = tl.cast(i_t, tl.int64) * BT + tl.arange(0, BT)
            m_t = (o_t >= 0) & (o_t < T)
            o_v = i_v * BV + tl.arange(0, BV)
            m_v = (o_v >= 0) & (o_v < V)
            m_p_dv = m_t[:, None] & m_v[None, :]
            p_dv = dv_ptr + o_t[:, None] * dv_stride_t + o_v[None, :]
            if STATE_V_FIRST:
                o_k = i_k * BK + tl.arange(0, BK)
                m_k = (o_k >= 0) & (o_k < K)
                m_p_h = m_v[:, None] & m_k[None, :]
                p_h = h_ptr + o_v[:, None] * K + o_k[None, :]
                b_h = tl.load(p_h, mask=m_p_h, other=0)
            else:
                # [K, V] keeps V contiguous; a strided [V, K] load overflows UB.
                o_k = i_k * BK + tl.arange(0, BK)
                m_k = (o_k >= 0) & (o_k < K)
                m_p_h = m_k[:, None] & m_v[None, :]
                p_h = h_ptr + o_k[:, None] * V + o_v[None, :]
                b_h = tl.load(p_h, mask=m_p_h, other=0)
            # Padding lanes of a masked load are NaN and sit on the dot's
            # reduction or cube-tile axis. Drop them before the dot.
            if K % BK != 0 or V % BV != 0:
                b_h = tl.where(m_p_h, b_h, 0)
            if not STATE_V_FIRST:
                b_h = tl.trans(b_h)
            b_dv = tl.load(p_dv, mask=m_p_dv, other=0)
            if IS_VARLEN:
                b_dv = tl.where(m_p_dv, b_dv, 0)
            b_dw += tl.dot(b_dv, b_h.to(b_dv.dtype), allow_tf32=False)

        o_t = tl.cast(i_t, tl.int64) * BT + tl.arange(0, BT)
        m_t = (o_t >= 0) & (o_t < T)
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = (o_k >= 0) & (o_k < K)
        if K % BK != 0:
            b_dw = tl.where(m_k[None, :], b_dw, 0)
        if IS_VARLEN:
            b_dw = tl.where(m_t[:, None], b_dw, 0)
        p_dw = dw_ptr + o_t[:, None] * (H * K) + o_k[None, :]
        tl.store(p_dw, b_dw, mask=m_t[:, None] & m_k[None, :])


@triton.jit(do_not_specialize=['T', 'task_num', 'num_core', 'BH'])
def chunk_gdn2_bwd_kernel_wy_gate_da_npu(
    k,
    g,
    b,
    A,
    gate_dw,
    dA_acc,
    cu_seqlens,
    chunk_indices,
    T,
    BH,
    task_num,
    num_core,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    K_T_CONTIG: tl.constexpr,
    G_T_CONTIG: tl.constexpr,
    K_OFFSET: tl.constexpr,
):
    """dA update from gate_dw. Used when the fused epilogue does not fit in UB."""
    i_k = K_OFFSET
    core_id = tl.program_id(0)
    T_seq = T
    dot_ty = A.dtype.element_ty

    for task_id in tl.range(core_id, task_num, num_core):
        i_t = task_id // BH
        i_bh = task_id % BH
        i_b, i_h = i_bh // H, i_bh % H

        if IS_VARLEN:
            i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(
                chunk_indices + i_t * 2 + 1,
            ).to(tl.int32)
            bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
            T = (eos - bos).to(tl.int32)
        else:
            bos = tl.cast(i_b, tl.int64) * T

        if K_T_CONTIG:
            if IS_VARLEN:
                k_ptr = k + (tl.cast(i_h, tl.int64) * T_seq + bos) * K
            else:
                k_ptr = k + (tl.cast(i_b, tl.int64) * H + i_h) * T_seq * K
            k_stride_t = K
        else:
            k_ptr = k + (bos * H + i_h) * K
            k_stride_t = H * K

        if G_T_CONTIG:
            if IS_VARLEN:
                head_off = tl.cast(i_h, tl.int64) * T_seq + bos
            else:
                head_off = (tl.cast(i_b, tl.int64) * H + i_h) * T_seq
            g_ptr = g + head_off * K
            b_ptr = b + head_off * K
            g_stride_t = K
        else:
            g_ptr = g + (bos * H + i_h) * K
            b_ptr = b + (bos * H + i_h) * K
            g_stride_t = H * K

        dA_ptr = dA_acc + (bos * H + i_h) * BT
        dw_ptr = gate_dw + (bos * H + i_h) * K
        o_t = tl.cast(i_t, tl.int64) * BT + tl.arange(0, BT)
        m_t = (o_t >= 0) & (o_t < T)
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = (o_k >= 0) & (o_k < K)
        m_p_k = m_t[:, None] & m_k[None, :]
        b_k = tl.load(k_ptr + o_t[:, None] * k_stride_t + o_k[None, :], mask=m_p_k, other=0)
        b_g = tl.load(g_ptr + o_t[:, None] * g_stride_t + o_k[None, :], mask=m_p_k, other=0).to(tl.float32)
        b_b = tl.load(b_ptr + o_t[:, None] * g_stride_t + o_k[None, :], mask=m_p_k, other=0)
        b_dw = tl.load(dw_ptr + o_t[:, None] * (H * K) + o_k[None, :], mask=m_p_k, other=0)
        b_g = exp2(b_g)
        b_k = (b_k * b_g * b_b).to(dot_ty)
        b_dw = (-b_dw).to(dot_ty)
        if K % BK != 0:
            b_dw = tl.where(m_k[None, :], b_dw, 0)
            b_k = tl.where(m_k[None, :], b_k, 0)
        if IS_VARLEN:
            b_dw = tl.where(m_t[:, None], b_dw, 0)
            b_k = tl.where(m_t[:, None], b_k, 0)
        o_i = tl.arange(0, BT)
        m_i = (o_i >= 0) & (o_i < BT)
        m_p_dA = m_t[:, None] & m_i[None, :]
        p_dA = dA_ptr + o_t[:, None] * (H * BT) + o_i[None, :]
        b_dA = tl.load(p_dA, mask=m_p_dA, other=0).to(tl.float32)
        b_dA += tl.dot(b_dw, tl.trans(b_k), allow_tf32=False)
        tl.store(p_dA, b_dA.to(p_dA.dtype.element_ty), mask=m_p_dA)


@triton.jit(do_not_specialize=['T', 'task_num', 'num_core', 'BH'])
def chunk_gdn2_bwd_kernel_wy_gate_dkgb_npu(
    A,
    gate_dw,
    gate_dkgb,
    cu_seqlens,
    chunk_indices,
    T,
    BH,
    task_num,
    num_core,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    G_T_CONTIG: tl.constexpr,
    K_OFFSET: tl.constexpr,
):
    """``dkgb = A @ (-dw)`` alone. The fused epilogue is one tile over UB at BK=128."""
    i_k = K_OFFSET
    core_id = tl.program_id(0)
    T_seq = T

    for task_id in tl.range(core_id, task_num, num_core):
        i_t = task_id // BH
        i_bh = task_id % BH
        i_b, i_h = i_bh // H, i_bh % H

        if IS_VARLEN:
            i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(
                chunk_indices + i_t * 2 + 1,
            ).to(tl.int32)
            bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
            T = (eos - bos).to(tl.int32)
        else:
            bos = tl.cast(i_b, tl.int64) * T

        if G_T_CONTIG:
            if IS_VARLEN:
                head_off = tl.cast(i_h, tl.int64) * T_seq + bos
            else:
                head_off = (tl.cast(i_b, tl.int64) * H + i_h) * T_seq
            A_ptr = A + head_off * BT
            a_stride_t = BT
        else:
            A_ptr = A + (bos * H + i_h) * BT
            a_stride_t = H * BT

        dw_ptr = gate_dw + (bos * H + i_h) * K
        out_ptr = gate_dkgb + (bos * H + i_h) * K
        o_t = tl.cast(i_t, tl.int64) * BT + tl.arange(0, BT)
        m_t = (o_t >= 0) & (o_t < T)
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = (o_k >= 0) & (o_k < K)
        o_i = tl.arange(0, BT)
        m_i = (o_i >= 0) & (o_i < BT)
        b_A = tl.load(A_ptr + o_i[:, None] + o_t[None, :] * a_stride_t, mask=m_i[:, None] & m_t[None, :], other=0)
        b_dw = tl.load(dw_ptr + o_t[:, None] * (H * K) + o_k[None, :], mask=m_t[:, None] & m_k[None, :], other=0)
        b_dw = -b_dw.to(b_A.dtype)
        if K % BK != 0:
            b_dw = tl.where(m_k[None, :], b_dw, 0)
        if IS_VARLEN:
            b_dw = tl.where(m_t[:, None], b_dw, 0)
            b_A = tl.where(m_t[None, :], b_A, 0)
        b_dkgb = tl.dot(b_A, b_dw, allow_tf32=False)
        if K % BK != 0:
            b_dkgb = tl.where(m_k[None, :], b_dkgb, 0)
        if IS_VARLEN:
            b_dkgb = tl.where(m_t[:, None], b_dkgb, 0)
        tl.store(out_ptr + o_t[:, None] * (H * K) + o_k[None, :], b_dkgb, mask=m_t[:, None] & m_k[None, :])


@triton.jit(do_not_specialize=['T', 'task_num', 'num_core', 'BH'])
def chunk_gdn2_bwd_kernel_wy_gate_elem_npu(
    k,
    g,
    b,
    gate_dkgb,
    db,
    dg,
    dk,
    cu_seqlens,
    chunk_indices,
    T,
    BH,
    task_num,
    num_core,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    K_T_CONTIG: tl.constexpr,
    G_T_CONTIG: tl.constexpr,
    K_OFFSET: tl.constexpr,
):
    i_k = K_OFFSET
    core_id = tl.program_id(0)
    T_seq = T

    for task_id in tl.range(core_id, task_num, num_core):
        i_t = task_id // BH
        i_bh = task_id % BH
        i_b, i_h = i_bh // H, i_bh % H

        if IS_VARLEN:
            i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(
                chunk_indices + i_t * 2 + 1,
            ).to(tl.int32)
            bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
            T = (eos - bos).to(tl.int32)
        else:
            bos = tl.cast(i_b, tl.int64) * T

        if K_T_CONTIG:
            if IS_VARLEN:
                k_ptr = k + (tl.cast(i_h, tl.int64) * T_seq + bos) * K
            else:
                k_ptr = k + (tl.cast(i_b, tl.int64) * H + i_h) * T_seq * K
            k_stride_t = K
        else:
            k_ptr = k + (bos * H + i_h) * K
            k_stride_t = H * K

        if G_T_CONTIG:
            if IS_VARLEN:
                head_off = tl.cast(i_h, tl.int64) * T_seq + bos
            else:
                head_off = (tl.cast(i_b, tl.int64) * H + i_h) * T_seq
            g_ptr = g + head_off * K
            b_ptr = b + head_off * K
            g_stride_t = K
        else:
            g_ptr = g + (bos * H + i_h) * K
            b_ptr = b + (bos * H + i_h) * K
            g_stride_t = H * K

        base = (bos * H + i_h) * K
        o_t = tl.cast(i_t, tl.int64) * BT + tl.arange(0, BT)
        m_t = (o_t >= 0) & (o_t < T)
        db_ptr = db + base
        dk_ptr = dk + base
        dg_ptr = dg + base
        # BK=128 keeps nine [BT, BK] fp32 tiles live (2359296 bits). The host
        # tile stays BK; this loop just narrows the elementwise body.
        DOT_BK: tl.constexpr = 64 if BK > 64 else BK
        for i_s in tl.range(BK // DOT_BK, loop_unroll_factor=1):
            o_k = i_k * BK + i_s * DOT_BK + tl.arange(0, DOT_BK)
            m_k = (o_k >= 0) & (o_k < K)
            m_p_k = m_t[:, None] & m_k[None, :]
            b_k = tl.load(k_ptr + o_t[:, None] * k_stride_t + o_k[None, :], mask=m_p_k, other=0)
            b_g = tl.load(g_ptr + o_t[:, None] * g_stride_t + o_k[None, :], mask=m_p_k, other=0).to(tl.float32)
            b_b = tl.load(b_ptr + o_t[:, None] * g_stride_t + o_k[None, :], mask=m_p_k, other=0)
            b_dkgb = tl.load(gate_dkgb + base + o_t[:, None] * (H * K) + o_k[None, :], mask=m_p_k, other=0)
            b_g = exp2(b_g)
            b_k = b_k * b_g
            if K % BK != 0:
                b_k = tl.where(m_k[None, :], b_k, 0)
                b_g = tl.where(m_k[None, :], b_g, 0)
                b_b = tl.where(m_k[None, :], b_b, 0)
                b_dkgb = tl.where(m_k[None, :], b_dkgb, 0)
            if IS_VARLEN:
                b_k = tl.where(m_t[:, None], b_k, 0)
                b_g = tl.where(m_t[:, None], b_g, 0)
                b_b = tl.where(m_t[:, None], b_b, 0)
                b_dkgb = tl.where(m_t[:, None], b_dkgb, 0)

            tl.store(db_ptr + o_t[:, None] * (H * K) + o_k[None, :], (b_dkgb * b_k).to(db.dtype.element_ty), mask=m_p_k)
            b_dk = tl.load(dk_ptr + o_t[:, None] * (H * K) + o_k[None, :], mask=m_p_k, other=0).to(tl.float32)
            tl.store(dk_ptr + o_t[:, None] * (H * K) + o_k[None, :],
                     (b_dk + b_dkgb * b_g * b_b).to(dk.dtype.element_ty), mask=m_p_k)
            b_dg = tl.load(dg_ptr + o_t[:, None] * (H * K) + o_k[None, :], mask=m_p_k, other=0).to(tl.float32)
            tl.store(dg_ptr + o_t[:, None] * (H * K) + o_k[None, :],
                     (b_dg + b_k * b_dkgb * b_b).to(dg.dtype.element_ty), mask=m_p_k)


@triton.jit(do_not_specialize=['T', 'task_num', 'num_core', 'BH'])
def chunk_gdn2_bwd_kernel_wy_gate_part_npu(
    k,
    g,
    b,
    A,
    gate_dw,
    dA_acc,
    db,
    dg,
    dk,
    cu_seqlens,
    chunk_indices,
    T,
    BH,
    task_num,
    num_core,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    K_T_CONTIG: tl.constexpr,
    G_T_CONTIG: tl.constexpr,
    MASK_A_NAN: tl.constexpr,
    K_OFFSET: tl.constexpr,
    ALIGNED: tl.constexpr,
):
    i_k = K_OFFSET
    core_id = tl.program_id(0)
    T_seq = T

    for task_id in tl.range(core_id, task_num, num_core):
        i_t = task_id // BH
        i_bh = task_id % BH
        i_b, i_h = i_bh // H, i_bh % H

        if IS_VARLEN:
            i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(
                chunk_indices + i_t * 2 + 1,
            ).to(tl.int32)
            bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
            T = (eos - bos).to(tl.int32)
        else:
            bos = tl.cast(i_b, tl.int64) * T

        if K_T_CONTIG:
            if IS_VARLEN:
                k_ptr = k + (tl.cast(i_h, tl.int64) * T_seq + bos) * K
            else:
                k_ptr = k + (tl.cast(i_b, tl.int64) * H + i_h) * T_seq * K
            k_stride_t = K
        else:
            k_ptr = k + (bos * H + i_h) * K
            k_stride_t = H * K

        if G_T_CONTIG:
            if IS_VARLEN:
                head_off = tl.cast(i_h, tl.int64) * T_seq + bos
            else:
                head_off = (tl.cast(i_b, tl.int64) * H + i_h) * T_seq
            g_ptr = g + head_off * K
            b_ptr = b + head_off * K
            A_ptr = A + head_off * BT
            g_stride_t = K
            a_stride_t = BT
        else:
            g_ptr = g + (bos * H + i_h) * K
            b_ptr = b + (bos * H + i_h) * K
            A_ptr = A + (bos * H + i_h) * BT
            g_stride_t = H * K
            a_stride_t = H * BT

        dA_ptr = dA_acc + (bos * H + i_h) * BT
        db_ptr = db + (bos * H + i_h) * K
        dg_ptr = dg + (bos * H + i_h) * K
        dk_ptr = dk + (bos * H + i_h) * K
        dw_ptr = gate_dw + (bos * H + i_h) * K

        o_t = tl.cast(i_t, tl.int64) * BT + tl.arange(0, BT)
        m_t = (o_t >= 0) & (o_t < T)
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = (o_k >= 0) & (o_k < K)
        m_p_k = m_t[:, None] & m_k[None, :]
        p_k = k_ptr + o_t[:, None] * k_stride_t + o_k[None, :]
        p_g = g_ptr + o_t[:, None] * g_stride_t + o_k[None, :]
        p_b = b_ptr + o_t[:, None] * g_stride_t + o_k[None, :]
        p_dw = dw_ptr + o_t[:, None] * (H * K) + o_k[None, :]
        o_i = tl.arange(0, BT)
        m_i = (o_i >= 0) & (o_i < BT)
        m_p_A = m_i[:, None] & m_t[None, :]
        p_A = A_ptr + o_i[:, None] + o_t[None, :] * a_stride_t
        b_k = mload(p_k, m_p_k, not ALIGNED)
        b_g = mload(p_g, m_p_k, not ALIGNED).to(tl.float32)
        b_b = mload(p_b, m_p_k, not ALIGNED)
        if ALIGNED:
            b_A = tl.trans(tl.load(A_ptr + o_t[:, None] * a_stride_t + o_i[None, :]))
        else:
            b_A = tl.load(p_A, mask=m_p_A, other=0)
        if MASK_A_NAN:
            b_A = tl.where(m_p_A, b_A, 0)
        b_dw = mload(p_dw, m_p_k, not ALIGNED)
        b_gk_exp = exp2(b_g)
        b_kg = b_k * b_gk_exp
        if K % BK != 0:
            b_dw = tl.where(m_k[None, :], -b_dw.to(b_A.dtype), 0)
            b_kg = tl.where(m_k[None, :], b_kg, 0)
            b_gk_exp = tl.where(m_k[None, :], b_gk_exp, 0)
            b_b = tl.where(m_k[None, :], b_b, 0)
        else:
            b_dw = -b_dw.to(b_A.dtype)
        b_dkgb = tl.dot(b_A, b_dw, allow_tf32=False)
        if K % BK != 0:
            b_dkgb = tl.where(m_k[None, :], b_dkgb, 0)

        m_p_dA = m_t[:, None] & m_i[None, :]
        p_dA = dA_ptr + o_t[:, None] * (H * BT) + o_i[None, :]
        b_dA = mload(p_dA, m_p_dA, not ALIGNED).to(tl.float32)
        b_dA += tl.dot(b_dw, tl.trans((b_kg * b_b).to(b_A.dtype)), allow_tf32=False)
        mstore(p_dA, b_dA.to(p_dA.dtype.element_ty), m_p_dA, not ALIGNED)

        p_db = db_ptr + o_t[:, None] * (H * K) + o_k[None, :]
        mstore(p_db, (b_dkgb * b_kg).to(p_db.dtype.element_ty), m_p_k, not ALIGNED)

        p_dk = dk_ptr + o_t[:, None] * (H * K) + o_k[None, :]
        b_dk = mload(p_dk, m_p_k, not ALIGNED).to(tl.float32)
        b_dk += b_dkgb * b_gk_exp * b_b
        mstore(p_dk, b_dk.to(p_dk.dtype.element_ty), m_p_k, not ALIGNED)

        p_dg = dg_ptr + o_t[:, None] * (H * K) + o_k[None, :]
        b_dg = mload(p_dg, m_p_k, not ALIGNED).to(tl.float32)
        b_dg += b_kg * b_dkgb * b_b
        mstore(p_dg, b_dg.to(p_dg.dtype.element_ty), m_p_k, not ALIGNED)


@triton.jit(do_not_specialize=['T', 'task_num', 'num_core', 'BH', 'NT_OFFSET'])
def chunk_gdn2_bwd_kernel_wy_dA_finalize_npu(
    A,
    dA_acc,
    dA,
    cu_seqlens,
    chunk_indices,
    T,
    BH,
    task_num,
    num_core,
    NT_OFFSET,
    H: tl.constexpr,
    BT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    A_T_CONTIG: tl.constexpr,
    TAIL_MODE: tl.constexpr,
    MASK_A_NAN: tl.constexpr,
    ALIGNED: tl.constexpr,
):
    core_id = tl.program_id(0)
    T_seq = T

    for task_id in tl.range(core_id, task_num, num_core):
        i_t = NT_OFFSET + task_id // BH
        i_bh = task_id % BH
        i_b, i_h = i_bh // H, i_bh % H

        if IS_VARLEN:
            i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(
                chunk_indices + i_t * 2 + 1,
            ).to(tl.int32)
            bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
            T = (eos - bos).to(tl.int32)
        else:
            bos = tl.cast(i_b, tl.int64) * T

        if A_T_CONTIG:
            if IS_VARLEN:
                A_ptr = A + (tl.cast(i_h, tl.int64) * T_seq + bos) * BT
            else:
                A_ptr = A + (tl.cast(i_b, tl.int64) * H + i_h) * T_seq * BT
            a_stride_t = BT
        else:
            A_ptr = A + (bos * H + i_h) * BT
            a_stride_t = H * BT

        dA_acc_ptr = dA_acc + (bos * H + i_h) * BT
        dA_ptr = dA + (bos * H + i_h) * BT
        o_i = tl.arange(0, BT)
        m_i = (o_i >= 0) & (o_i < BT)
        o_t_2 = tl.cast(i_t, tl.int64) * BT + tl.arange(0, BT)
        m_t_2 = (o_t_2 >= 0) & (o_t_2 < T)
        m_p_A = m_i[:, None] & m_t_2[None, :]
        p_A = A_ptr + o_i[:, None] + o_t_2[None, :] * a_stride_t
        m_p_dA_acc = m_t_2[:, None] & m_i[None, :]
        p_dA_acc = dA_acc_ptr + o_t_2[:, None] * (H * BT) + o_i[None, :]
        p_dA = dA_ptr + o_t_2[:, None] * (H * BT) + o_i[None, :]

        o_t = tl.cast(i_t, tl.int64) * BT + tl.arange(0, BT)
        if TAIL_MODE == 0:
            if ALIGNED:
                b_A = tl.trans(tl.load(A_ptr + o_t_2[:, None] * a_stride_t + o_i[None, :]))
                m_A = o_i[:, None] > o_i[None, :]
            else:
                b_A = tl.load(p_A)
                m_A = o_t[:, None] > o_t[None, :]
            b_dA = tl.load(p_dA_acc).to(tl.float32)
        else:
            b_A = tl.load(p_A, mask=m_p_A, other=0)
            b_dA = tl.load(p_dA_acc, mask=m_p_dA_acc, other=0).to(tl.float32)
            m_t = o_t < T
            if MASK_A_NAN:
                # Mask both token axes before dot so padded columns cannot propagate NaNs.
                b_A = tl.where(m_t[:, None] & m_t[None, :], b_A, 0)
            m_A = (o_t[:, None] > o_t[None, :]) & (m_t[:, None] & m_t[None, :])

        b_dA = tl.where(m_A, b_dA, 0)
        b_mid = tl.dot(b_dA.to(b_A.dtype), b_A, allow_tf32=False)
        b_fin = tl.dot(b_A, b_mid.to(b_A.dtype), allow_tf32=False)
        b_fin = tl.where(m_A, -b_fin, 0)
        if TAIL_MODE == 0:
            tl.store(p_dA, b_fin.to(p_dA.dtype.element_ty))
        else:
            tl.store(p_dA, b_fin.to(p_dA.dtype.element_ty), mask=m_p_dA_acc)


@triton.jit(do_not_specialize=['tasks'])
def chunk_gdn2_bwd_kernel_dense_state_npu(
    q, k, g, v_new, h, do, dh, dv, dq, dk, dg, gate_dw, scale, tasks,
    H: tl.constexpr, K: tl.constexpr, V: tl.constexpr, BT: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr,
):
    rows = tl.arange(0, BT)
    cols = tl.arange(0, BK)
    for task in tl.range(tl.program_id(0), tasks, tl.num_programs(0)):
        tile = tl.cast(task, tl.int64)
        i = tile // (K // BK)
        head = (i // H) * BT * H + i % H
        lane = (tile % (K // BK)) * BK
        k_start = head * K + lane
        h_start = i * (K * V) + lane * V
        b_dq = tl.zeros((BT, BK), tl.float32)
        b_dk = tl.zeros((BT, BK), tl.float32)
        b_dw = tl.zeros((BT, BK), tl.float32)
        cross = tl.zeros((BK,), tl.float32)
        # Reuse a single state pair across the three contractions and the gate reduction.
        for j in tl.range(0, V // BV, loop_unroll_factor=1):
            vs = j * BV + tl.arange(0, BV)
            o_h = h_start + cols[:, None] * V + vs[None, :]
            o_v = head * V + rows[:, None] * (H * V) + vs[None, :]
            b_h = tl.load(h + o_h).to(tl.float32)
            b_dh = tl.load(dh + o_h).to(tl.float32)
            cross += tl.sum(b_h * b_dh, axis=1)
            b_do = tl.load(do + o_v).to(tl.float32)
            b_dq = tl.dot(b_do, tl.trans(b_h), b_dq, allow_tf32=False)
            b_dv = tl.load(dv + o_v).to(tl.float32)
            b_dw = tl.dot(b_dv, tl.trans(b_h), b_dw, allow_tf32=False)
            b_v = tl.load(v_new + o_v).to(tl.float32)
            b_dk = tl.dot(b_v, tl.trans(b_dh), b_dk, allow_tf32=False)
        o_x = k_start + rows[:, None] * (H * K) + cols[None, :]
        tl.store(gate_dw + o_x, b_dw)
        b_g = tl.load(g + o_x).to(tl.float32)
        b_gn = tl.load(g + k_start + (BT - 1) * H * K + cols).to(tl.float32)
        b_dk *= exp2(b_gn[None, :] - b_g)
        b_dq *= exp2(b_g) * scale
        tl.store(dk + o_x, b_dk)
        tl.store(dq + o_x, b_dq)
        b_kdk = tl.load(k + o_x).to(tl.float32) * b_dk
        b_dg = -b_kdk + tl.load(q + o_x).to(tl.float32) * b_dq
        last = cross * exp2(b_gn) + tl.sum(b_kdk, axis=0)
        tl.store(dg + o_x, b_dg + tl.where(rows[:, None] == BT - 1, last[None, :], 0.0))


@triton.jit(do_not_specialize=['tasks'])
def chunk_gdn2_bwd_kernel_dense_gate_npu(
    k, g, b, A, gate_dw, dA, db, dg, dk, tasks, H: tl.constexpr, K: tl.constexpr, BT: tl.constexpr, BK: tl.constexpr,
):
    rows = tl.arange(0, BT)
    cols = tl.arange(0, BK)
    for task in tl.range(tl.program_id(0), tasks, tl.num_programs(0)):
        i = tl.cast(task, tl.int64)
        head = (i // H) * BT * H + i % H
        o_a = head * BT + rows[:, None] * (H * BT) + rows[None, :]
        b_A = tl.trans(tl.load(A + o_a))
        # The value gradient wrote the partial dA for this whole tile. Accumulate each
        # key slice here, then overwrite the partial only after the inverse gradient.
        acc = tl.load(dA + o_a)
        for part in tl.range(0, K // BK, loop_unroll_factor=1):
            start = head * K + part * BK
            o_x = start + rows[:, None] * (H * K) + cols[None, :]
            b_dw = -tl.load(gate_dw + o_x)
            b_dkgb = tl.dot(b_A, b_dw, allow_tf32=False)
            b_gate = exp2(tl.load(g + o_x))
            b_k = tl.load(k + o_x).to(tl.float32)
            b_b = tl.load(b + o_x).to(tl.float32)
            b_kg = b_k * b_gate
            acc += tl.dot(b_dw, tl.trans(b_kg * b_b), allow_tf32=False)
            tl.store(db + o_x, b_dkgb * b_kg)
            tl.store(dk + o_x, tl.load(dk + o_x) + b_dkgb * b_gate * b_b)
            tl.store(dg + o_x, tl.load(dg + o_x) + b_kg * b_dkgb * b_b)
        lower = rows[:, None] > rows[None, :]
        mid = tl.dot(tl.where(lower, acc, 0.0), b_A, allow_tf32=False)
        final = tl.dot(b_A, mid, allow_tf32=False)
        tl.store(dA + o_a, tl.where(lower, -final, 0.0))


def chunk_gdn2_bwd_wy_dqkg_verifier(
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
) -> tuple[bool, str | None]:
    del scale, state_v_first
    if chunk_size != 64:
        return False, f"GDN-2 Ascend backward requires chunk_size=64, got {chunk_size}"
    float_tensors = (q, k, v, v_new, g, b, w_gate, A, h, do, dh, dv)
    tensors = (*float_tensors, *(t for t in (cu_seqlens, chunk_indices) if t is not None))
    if any(t.device.type != 'npu' for t in tensors):
        return False, 'GDN-2 Ascend backward requires NPU tensors'
    supported = (torch.float16, torch.bfloat16, torch.float32)
    if any(t.dtype not in supported for t in float_tensors):
        return False, 'GDN-2 Ascend backward received an unsupported dtype'
    return True, None


@register(chunk_gdn2_bwd_wy_dqkg, backend=TritonAscendBackend, verifier=chunk_gdn2_bwd_wy_dqkg_verifier)
@input_guard
def chunk_gdn2_bwd_wy_dqkg_npu(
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
    B, T, H, K, V = *k.shape, v.shape[-1]
    BT = chunk_size
    if BT % SUB_CHUNK_SIZE != 0:
        raise ValueError(f'GDN-2 Ascend bwd requires chunk_size % {SUB_CHUNK_SIZE} == 0, got {BT}')
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    if (
        cu_seqlens is None
        and T >= 4 * BT
        and T % BT
        and triton.next_power_of_2(K) == K
        and triton.next_power_of_2(V) == V
    ):
        T_pad = triton.cdiv(T, BT) * BT
        dq, dk, dv2, db, dw, dg, dA = chunk_gdn2_bwd_wy_dqkg_npu(
            q=_pad_dense_tail_tokens(q, T_pad),
            k=_pad_dense_tail_tokens(k, T_pad),
            v=_pad_dense_tail_tokens(v, T_pad),
            v_new=_pad_dense_tail_tokens(v_new, T_pad),
            g=_pad_dense_tail_tokens(g, T_pad, repeat_last=True),
            b=_pad_dense_tail_tokens(b, T_pad),
            w_gate=_pad_dense_tail_tokens(w_gate, T_pad),
            A=_pad_dense_tail_tokens(A, T_pad),
            h=h,
            do=_pad_dense_tail_tokens(do, T_pad),
            dh=dh,
            dv=_pad_dense_tail_tokens(dv, T_pad),
            scale=scale,
            chunk_size=BT,
            state_v_first=state_v_first,
        )
        dq, dk, dv2, db, dw, dA = (
            x[:, :T].contiguous() for x in (dq, dk, dv2, db, dw, dA)
        )
        dg_valid = dg[:, :T].contiguous()
        dg_valid[:, -1] += dg[:, T:].sum(1)
        return dq, dk, dv2, db, dw, dg_valid, dA

    dq = g.new_empty(B, T, H, K, dtype=torch.float)
    dk = g.new_empty(B, T, H, K, dtype=torch.float)
    dg = torch.empty_like(g, dtype=torch.float)
    db = torch.empty_like(b, dtype=torch.float)
    dA = torch.empty_like(A, dtype=torch.float)

    bc_k = min(32, BT)
    BK = get_bwd_tile(K, block_rows=bc_k)
    # Odd half-precision K tails use a smaller fused gate tile to stay within UB.
    if K % 64 and k.dtype in (torch.float16, torch.bfloat16):
        BK = min(BK, 32)
    BV = get_bwd_tile(V, block_rows=bc_k)
    compile_kwargs = ascend_compile_kwargs()
    # three Vector slots can exceed UB for wide v_part, BK=64 fused gate, and bulk dA_finalize.
    single_slot_kwargs = {**compile_kwargs, 'buf_slot_num_of_veccore': 1} if is_ascend_950 else compile_kwargs
    NK = triton.cdiv(K, BK)
    is_varlen = cu_seqlens is not None
    chunk_offsets = prepare_chunk_offsets(cu_seqlens, BT) if is_varlen else g.new_zeros(1, dtype=torch.int64)
    bh_total = B * H
    task_num = NT * bh_total
    num_core = get_npu_properties()['num_vectorcore']
    channel_tiles = max(NK, triton.cdiv(V, BV))
    # A full token tile lets Cube read A in row order and transpose it locally.
    # This avoids seven head-major copies and the masked DMA path.
    aligned = (
        use_dense_tiles(k, cu_seqlens) and not state_v_first
        and (K == V == BK == BV == 32 or (BK == 64 and V % 64 == 0 and 64 <= V <= 256))
        and K % BK == 0 and V % BV == 0
        and all(x.dtype == torch.bfloat16 for x in (q, v, b, w_gate, do))
        and all(x.dtype == torch.float32 for x in (g, A, v_new, h, dh, dv))
    )
    # Both value-side gradients are complete here. Round once at the final store.
    dv_dtype = v.dtype if aligned or dv.dtype != torch.float32 else torch.float32
    dv2 = torch.empty(v.shape, device=v.device, dtype=dv_dtype)
    dw = torch.empty_like(w_gate, dtype=w_gate.dtype if aligned else torch.float32)
    dA_acc = dA if aligned else torch.zeros(B, T, H, BT, dtype=torch.float, device=A.device)
    transpose_inputs = not aligned and (is_ascend_950 or not is_varlen or task_num * channel_tiles > num_core)

    v_arg, t_contig = prepare_time_contiguous_input(v, H, transpose=transpose_inputs)
    w_arg = prepare_time_contiguous_input(w_gate, H, transpose=transpose_inputs)[0]
    A_arg = prepare_time_contiguous_input(A, H, transpose=transpose_inputs)[0]
    dv_arg = prepare_time_contiguous_input(dv, H, transpose=transpose_inputs)[0]
    v_part_compile_kwargs = single_slot_kwargs if BV >= 64 else compile_kwargs
    chunk_gdn2_bwd_kernel_wy_v_part_npu[(num_core,)](
        v=v_arg,
        w_gate=w_arg,
        A=A_arg,
        dv=dv_arg,
        dv2=dv2,
        dw=dw,
        dA_acc=dA_acc,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        BH=bh_total,
        task_num=task_num,
        num_core=num_core,
        H=H,
        V=V,
        BT=BT,
        BV=BV,
        IS_VARLEN=is_varlen,
        T_CONTIG=t_contig,
        ALIGNED=aligned,
        **v_part_compile_kwargs,
    )

    mask_dma = need_dma_mask(T, BT, K, BK, V, BV, is_varlen, cu_seqlens) or BT % bc_k != 0
    gate_dw = torch.empty(B, T, H, K, dtype=torch.float32, device=k.device)
    if aligned:
        cores = get_npu_properties()['num_aicore']
        chunk_gdn2_bwd_kernel_dense_state_npu[(cores,)](
            q, k, g, v_new, h, do, dh, dv, dq, dk, dg, gate_dw, scale, task_num * NK,
            H, K, V, BT, BK, min(V, 64), **ascend_compile_kwargs(),
        )
        chunk_gdn2_bwd_kernel_dense_gate_npu[(cores,)](
            k, g, b, A, gate_dw, dA, db, dg, dk, task_num, H, K, BT, BK,
            **ascend_compile_kwargs(workspace_multibuffer=2),
        )
        return dq, dk, dv2, db, dw, dg, dA

    k_part_kwargs = dict(
        q=q,
        k=k,
        v_new=v_new,
        g=g,
        h=h,
        do=do,
        dh=dh,
        dq=dq,
        dk=dk,
        dg=dg,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
        scale=scale,
        T=T,
        BH=bh_total,
        task_num=task_num,
        num_core=num_core,
        H=H,
        HV=H,
        K=K,
        V=V,
        BT=BT,
        BC=BT if aligned else bc_k,
        BK=BK,
        BV=128 if aligned and V % 128 == 0 else BV,
        STATE_V_FIRST=state_v_first,
        IS_VARLEN=is_varlen,
        MASK_DMA=mask_dma,
        FP32_H=h.dtype == torch.float32,
    )
    for k_off in range(NK):
        k_part_kwargs['K_OFFSET'] = k_off
        chunk_kda_bwd_kernel_wy_k_part_npu[(num_core,)](**k_part_kwargs, **ascend_compile_kwargs())

    k_arg, k_t_contig = prepare_time_contiguous_input(k, H, transpose=transpose_inputs)
    g_arg, g_t_contig = prepare_time_contiguous_input(g, H, transpose=transpose_inputs)
    b_arg = prepare_time_contiguous_input(b, H, transpose=transpose_inputs)[0]
    # full reduction tiles avoid an unsupported L1-to-L1 padding copy on Ascend 950.
    gate_dw_bv = {24: 8, 48: 16}.get(V, BV) if is_ascend_950 else BV
    dw_kwargs = dict(
        h=h,
        dv=dv_arg,
        gate_dw=gate_dw,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
        T=T,
        BH=bh_total,
        task_num=task_num,
        num_core=num_core,
        H=H,
        K=K,
        V=V,
        BT=BT,
        BK=BK,
        BV=gate_dw_bv,
        STATE_V_FIRST=state_v_first,
        IS_VARLEN=is_varlen,
        G_T_CONTIG=g_t_contig,
    )
    da_kwargs = dict(
        k=k_arg,
        g=g_arg,
        b=b_arg,
        A=A_arg,
        gate_dw=gate_dw,
        dA_acc=dA_acc,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        BH=bh_total,
        task_num=task_num,
        num_core=num_core,
        H=H,
        K=K,
        BT=BT,
        BK=BK,
        IS_VARLEN=is_varlen,
        K_T_CONTIG=k_t_contig,
        G_T_CONTIG=g_t_contig,
    )
    mask_a_nan = is_varlen or (T % BT != 0)
    gate_kwargs = dict(
        k=k_arg,
        g=g_arg,
        b=b_arg,
        A=A_arg,
        gate_dw=gate_dw,
        dA_acc=dA_acc,
        db=db,
        dg=dg,
        dk=dk,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        BH=bh_total,
        task_num=task_num,
        num_core=num_core,
        H=H,
        K=K,
        BT=BT,
        BK=BK,
        IS_VARLEN=is_varlen,
        K_T_CONTIG=k_t_contig,
        G_T_CONTIG=g_t_contig,
        MASK_A_NAN=mask_a_nan,
        ALIGNED=aligned,
    )
    # fp32 keeps [BT, BK] tiles at full width and overflows the 192KiB UB budget
    # at BK=64. Larger half-precision tiles also need the split path; BK=32
    # handles a partial K tile in the fused kernel with explicit lane masks.
    split_gate = BK > 64 or (BK > 32 and K % BK != 0) or k.dtype == torch.float32
    if split_gate:
        gate_dkgb = torch.empty(B, T, H, K, dtype=torch.float32, device=k.device)
        dkgb_kwargs = dict(
            A=A_arg,
            gate_dw=gate_dw,
            gate_dkgb=gate_dkgb,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            T=T,
            BH=bh_total,
            task_num=task_num,
            num_core=num_core,
            H=H,
            K=K,
            BT=BT,
            BK=BK,
            IS_VARLEN=is_varlen,
            G_T_CONTIG=g_t_contig,
        )
        elem_kwargs = dict(
            k=k_arg,
            g=g_arg,
            b=b_arg,
            gate_dkgb=gate_dkgb,
            db=db,
            dg=dg,
            dk=dk,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            T=T,
            BH=bh_total,
            task_num=task_num,
            num_core=num_core,
            H=H,
            K=K,
            BT=BT,
            BK=BK,
            IS_VARLEN=is_varlen,
            K_T_CONTIG=k_t_contig,
            G_T_CONTIG=g_t_contig,
        )
    gate_part_compile_kwargs = single_slot_kwargs if BK == 64 else compile_kwargs
    for k_off in range(NK):
        dw_kwargs['K_OFFSET'] = k_off
        chunk_gdn2_bwd_kernel_wy_gate_dw_npu[(num_core,)](**dw_kwargs, **compile_kwargs)
        if split_gate:
            dkgb_kwargs['K_OFFSET'] = k_off
            da_kwargs['K_OFFSET'] = k_off
            elem_kwargs['K_OFFSET'] = k_off
            chunk_gdn2_bwd_kernel_wy_gate_dkgb_npu[(num_core,)](**dkgb_kwargs, **compile_kwargs)
            chunk_gdn2_bwd_kernel_wy_gate_da_npu[(num_core,)](**da_kwargs, **compile_kwargs)
            chunk_gdn2_bwd_kernel_wy_gate_elem_npu[(num_core,)](**elem_kwargs, **compile_kwargs)
        else:
            gate_kwargs['K_OFFSET'] = k_off
            chunk_gdn2_bwd_kernel_wy_gate_part_npu[(num_core,)](**gate_kwargs, **gate_part_compile_kwargs)

    finalize_kwargs = dict(
        A=A_arg,
        dA_acc=dA_acc,
        dA=dA,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        BH=bh_total,
        num_core=num_core,
        H=H,
        BT=BT,
        IS_VARLEN=is_varlen,
        A_T_CONTIG=t_contig,
        ALIGNED=aligned,
        MASK_A_NAN=mask_a_nan and not is_ascend_950,
    )
    if is_varlen:
        finalize_kwargs['task_num'] = NT * bh_total
        finalize_kwargs['NT_OFFSET'] = 0
        finalize_kwargs['TAIL_MODE'] = 1
        chunk_gdn2_bwd_kernel_wy_dA_finalize_npu[(num_core,)](**finalize_kwargs, **compile_kwargs)
    else:
        n_bulk = NT if T % BT == 0 else max(NT - 1, 0)
        if n_bulk > 0:
            finalize_kwargs['task_num'] = n_bulk * bh_total
            finalize_kwargs['NT_OFFSET'] = 0
            finalize_kwargs['TAIL_MODE'] = 0
            chunk_gdn2_bwd_kernel_wy_dA_finalize_npu[(num_core,)](**finalize_kwargs, **single_slot_kwargs)
        if T % BT != 0 and NT > 0:
            finalize_kwargs['task_num'] = bh_total
            finalize_kwargs['NT_OFFSET'] = n_bulk
            finalize_kwargs['TAIL_MODE'] = 1
            chunk_gdn2_bwd_kernel_wy_dA_finalize_npu[(num_core,)](**finalize_kwargs, **compile_kwargs)
    return dq, dk, dv2, db, dw, dg, dA
