# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Ascend output gradients for un-gated chunk attention."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from fla.ops.utils import prepare_chunk_indices
from fla.utils import input_guard
from fla.utils.ascend_ub_manager import (
    compute_row_tile_block_size,
    get_npu_properties,
    launch_grid_chunked,
)

from .ascend_limits import SAFETY_MARGIN as _SAFETY_MARGIN
from .ascend_limits import ub_budget_bytes
from .utils import exp2

_BC_CANDIDATES = (32, 16)
_O_MEM_MULT = 6.0
_FALLBACK_BK = 16
_FALLBACK_BV = 16
_MAX_BK = 64
_MAX_BV = 64
_FULL_BT_BK_CANDIDATES = (64, 32, 16)
_FULL_BT_BV_CANDIDATES = (64, 32, 16)
_DV_FULL_BK_CANDIDATES = (128, 64, 32, 16)
_DV_FULL_BV_CANDIDATES = (128, 64, 32, 16)
# Peak UB estimate for the bwd_dv_local n_sub==2 path; see ascend_limits.py
# for the per-SoC budget and its environment overrides.
_UB_BYTES = ub_budget_bytes()


def _get_bk(K: int, BC: int) -> int:
    # Same degradation as `_chunk_h_tile_size`: BK=64 overflows the UB budget for
    # K>128 on Ascend and surfaces as MTE DDR OOB / aicore exception (507015).
    cap = 32 if K > 128 else _MAX_BK
    return compute_row_tile_block_size(
        BC,
        K,
        _O_MEM_MULT,
        tiling_row=False,
        safety_margin=_SAFETY_MARGIN,
        fallback=_FALLBACK_BK,
        min_block=16,
        max_block=min(cap, triton.next_power_of_2(K)),
    )


def _get_bv(V: int, BC: int) -> int:
    cap = 32 if V > 128 else _MAX_BV
    return compute_row_tile_block_size(
        BC,
        V,
        _O_MEM_MULT,
        tiling_row=False,
        safety_margin=_SAFETY_MARGIN,
        fallback=_FALLBACK_BV,
        min_block=16,
        max_block=min(cap, triton.next_power_of_2(V)),
    )


def _get_bc(BT: int, K: int, V: int) -> int:
    """Pick the largest causal sub-block that keeps bwd_dv_local under UB."""
    ub_budget = _UB_BYTES
    for BC in _BC_CANDIDATES:
        if BT % BC != 0:
            continue
        BK = _get_bk(K, BC)
        BV = _get_bv(V, BC)
        n_sub = BT // BC
        peak_bytes = (
            n_sub * BC * BC * 4 + 2 * BC * BV * 2 + 2 * BC * BK * 2 + 2 * BC * 4
        )
        if peak_bytes <= ub_budget:
            return BC
    return 16


def _dv_full_peak_bytes(BT: int, BK: int, BV: int) -> int:
    """Phased peak UB for CUDA-style full-BT dv_local (A once, then V-loop).

    K-loop: A[BT,BT] fp32 + k/q bf16 + one tl.dot workspace.
    V-loop: A_pristine + lhs copy (tl.dot clobbers) + do bf16 + dv fp32.
    """
    kloop = BT * BT * 4 + BT * BK * 2 * 2 + BT * max(BT, BK) * 4
    vloop = BT * BT * 4 * 2 + BT * BV * 2 + BT * BV * 4
    return max(kloop, vloop)


def _get_dv_full_tiles(BT: int, K: int, V: int) -> tuple[int, int] | None:
    """Return (BK, BV) for full-BT dv_local, or None if it cannot fit UB."""
    ub_budget = _UB_BYTES
    k_cap = min(128, triton.next_power_of_2(K))
    v_cap = min(128, triton.next_power_of_2(V))
    for BK in _DV_FULL_BK_CANDIDATES:
        if k_cap < BK:
            continue
        for BV in _DV_FULL_BV_CANDIDATES:
            if v_cap < BV:
                continue
            if _dv_full_peak_bytes(BT, BK, BV) <= ub_budget:
                return BK, BV
    return None


# --- chunk_bwd_dv inter-chunk state term (k^T @ dh) -------------------------
# The local causal term `A @ do` is produced by the already-ported
# `chunk_bwd_dv_local_npu`; only the state contribution is new, so it only has
# to fit `k[BT,BK] + dh[BK,BV] + dv[BT,BV]` per slab.
_DV_STATE_BK_CANDIDATES = (64, 32, 16)
_DV_STATE_BV_CANDIDATES = (64, 32, 16)


def _dv_state_peak_bytes(BT: int, BK: int, BV: int) -> int:
    """Peak UB for the `k^T @ dh` state contribution of chunk_bwd_dv."""
    return (
        BT * BK * 2  # k tile (fp16/bf16)
        + BK * BV * 4  # dh tile (fp32)
        + BT * BV * 4  # dv accumulator (fp32)
        + BT * max(BK, BV) * 4  # tl.dot workspace
        + BT * 4  # gate ratio
    )


def _get_dv_state_tiles(BT: int, K: int, V: int) -> tuple[int, int]:
    """Return (BK, BV) for the chunk_bwd_dv state kernel; 16x16 is the floor."""
    ub_budget = _UB_BYTES
    k_cap = max(16, min(128, triton.next_power_of_2(K)))
    v_cap = max(16, min(128, triton.next_power_of_2(V)))
    bk_list = [bk for bk in _DV_STATE_BK_CANDIDATES if bk <= k_cap] or [16]
    bv_list = [bv for bv in _DV_STATE_BV_CANDIDATES if bv <= v_cap] or [16]
    for BK in bk_list:
        for BV in bv_list:
            if _dv_state_peak_bytes(BT, BK, BV) <= ub_budget:
                return BK, BV
    return 16, 16


def _dqk_full_peak_bytes(BT: int, BK: int, BV: int) -> int:
    """Peak storage across the score, state and gradient phases."""
    ds_pass = BT * BT * 4 + BT * BV * 2 * 2 + BT * BV * 2 + BT * max(BT, BV) * 4
    k_vloop = (
        BT * BT * 2
        + BT * BK * 4 * 2
        + BT * BV * 2 * 2
        + BV * BK * 2 * 2
        + BT * max(BK, BV) * 4
    )
    epilogue = BT * BT * 2 * 2 + BT * BK * 4 * 2 + BT * BK * 2 * 2 + BT * 4
    return max(ds_pass, k_vloop, epilogue)


def _get_dqk_full_tiles(
    BT: int, K: int, V: int
) -> tuple[int, int] | None:
    """Return (BK, BV) for the full-BT dqk path, or None if it cannot fit UB."""
    ub_budget = _UB_BYTES
    k_cap = min(_MAX_BK, triton.next_power_of_2(K))
    v_cap = min(_MAX_BV, triton.next_power_of_2(V))
    for BK in _FULL_BT_BK_CANDIDATES:
        if k_cap < BK:
            continue
        for BV in _FULL_BT_BV_CANDIDATES:
            if v_cap < BV:
                continue
            if _dqk_full_peak_bytes(BT, BK, BV) <= ub_budget:
                return BK, BV
    return None


def _g_npu_arg(g: torch.Tensor | None, HV: int) -> tuple[torch.Tensor | None, bool]:
    """Transpose g to [B, HV, T] when HV>1 for contiguous token-axis loads."""
    if g is None or HV == 1:
        return g, False
    return g.transpose(1, 2).contiguous(), True


@triton.jit
def _g_contig_base(g, bos, i_b, i_h, T_seq, HV, IS_VARLEN: tl.constexpr):
    if IS_VARLEN:
        return g + bos + i_h * T_seq
    return g + tl.cast(i_b, tl.int64) * HV * T_seq + i_h * T_seq


@triton.jit
def _g_block_ptr(g_base, T, offset, BC, G_T_CONTIG: tl.constexpr, HV: tl.constexpr):
    o_t = offset + tl.arange(0, BC)
    if G_T_CONTIG:
        return g_base + o_t, o_t < T
    return g_base + o_t * HV, o_t < T


@triton.jit(do_not_specialize=["T", "task_num", "num_core"])
def chunk_bwd_kernel_dv_local_full_npu(
    q,
    k,
    g,
    g_gamma,
    do,
    dv,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    task_num,
    num_core,
    B: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_G_GAMMA: tl.constexpr,
    G_T_CONTIG: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """CUDA-style full-BT dv_local on a 1D Cube core-grid.

    A[BT,BT] once per (chunk, head), then V-loop A @ do. Flatten tasks so
    large NT·B·HV does not host-split at ASCEND_MAX_GRID_DIM. Rebind local
    pointers every task — do not in-place += kernel args.
    """
    core_id = tl.program_id(0)
    bh = B * HV
    for task_id in tl.range(core_id, task_num, num_core):
        i_t = task_id // bh
        i_bh = task_id % bh
        i_b, i_h = i_bh // HV, i_bh % HV
        T_seq = T
        T_cur = T

        if IS_VARLEN:
            i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(
                chunk_indices + i_t * 2 + 1
            ).to(tl.int32)
            bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(
                cu_seqlens + i_n + 1
            ).to(tl.int64)
            T_cur = (eos - bos).to(tl.int32)
        else:
            bos = tl.cast(i_b, tl.int64) * T_seq

        q_ptr = q + (bos * H + i_h // (HV // H)) * K
        k_ptr = k + (bos * H + i_h // (HV // H)) * K
        do_ptr = do + (bos * HV + i_h) * V
        dv_ptr = dv + (bos * HV + i_h) * V

        if USE_G:
            if G_T_CONTIG:
                g_base = _g_contig_base(g, bos, i_b, i_h, T_seq, HV, IS_VARLEN)
            else:
                g_base = g + bos * HV + i_h
            p_g, m_g = _g_block_ptr(g_base, T_cur, i_t * BT, BT, G_T_CONTIG, HV)
            b_g = tl.load(p_g, mask=m_g, other=0)
        if USE_G_GAMMA:
            b_gamma = tl.load(g_gamma + i_h)
            b_g = b_gamma * (tl.arange(0, BT) + 1)

        o_t = i_t * BT + tl.arange(0, BT)
        m_t = o_t < T_cur
        b_A = tl.zeros([BT, BT], dtype=tl.float32)
        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            p_k = k_ptr + o_t[:, None] * (H * K) + o_k[None, :]
            p_q = q_ptr + o_k[:, None] + o_t[None, :] * (H * K)
            b_k = tl.load(p_k, mask=m_t[:, None] & m_k[None, :], other=0)
            b_q = tl.load(p_q, mask=m_k[:, None] & m_t[None, :], other=0)
            b_A += tl.dot(b_k, b_q, allow_tf32=False) * scale
        if USE_G or USE_G_GAMMA:
            b_A *= exp2(b_g[None, :] - b_g[:, None])

        m_A = (o_t[:, None] <= o_t[None, :]) & (m_t[:, None] & m_t)
        b_A = tl.where(m_A, b_A, 0)
        b_A_pristine = b_A + 0.0

        for i_v in range(tl.cdiv(V, BV)):
            o_v = i_v * BV + tl.arange(0, BV)
            m_v = o_v < V
            p_do = do_ptr + o_t[:, None] * (HV * V) + o_v[None, :]
            p_dv = dv_ptr + o_t[:, None] * (HV * V) + o_v[None, :]
            b_do = tl.load(p_do, mask=m_t[:, None] & m_v[None, :], other=0)
            b_A_i = b_A_pristine + 0.0
            b_dv = tl.dot(b_A_i.to(b_do.dtype), b_do, allow_tf32=False)
            tl.store(p_dv, b_dv.to(p_dv.dtype.element_ty), mask=m_t[:, None] & m_v[None, :])


@triton.jit(do_not_specialize=['T', 'NT_OFFSET', 'BH_OFFSET'])
def chunk_bwd_kernel_dv_local_npu(
    q,
    k,
    g,
    g_gamma,
    do,
    dv,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_G_GAMMA: tl.constexpr,
    G_T_CONTIG: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    NT_OFFSET,
    BH_OFFSET,
):
    i_t = tl.program_id(0).to(tl.int64) + NT_OFFSET
    i_bh = tl.program_id(1).to(tl.int64) + BH_OFFSET
    i_b, i_h = i_bh // HV, i_bh % HV
    T_seq = T

    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(
            chunk_indices + i_t * 2 + 1
        ).to(tl.int32)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(
            cu_seqlens + i_n + 1
        ).to(tl.int64)
        T = (eos - bos).to(tl.int32)
    else:
        bos = tl.cast(i_b, tl.int64) * T

    q += (bos * H + i_h // (HV // H)) * K
    k += (bos * H + i_h // (HV // H)) * K
    do += (bos * HV + i_h) * V
    dv += (bos * HV + i_h) * V

    if G_T_CONTIG:
        g_base = _g_contig_base(g, bos, i_b, i_h, T_seq, HV, IS_VARLEN)
    else:
        g += bos * HV + i_h
        g_base = g

    o_i = tl.arange(0, BC)
    n_sub = BT // BC
    if USE_G_GAMMA:
        b_gamma = tl.load(g_gamma + i_h)

    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V
        if n_sub == 2:
            i_tc0 = i_t * BT
            i_tc1 = i_t * BT + BC
            r0 = i_tc0 + o_i
            r1 = i_tc1 + o_i
            m0 = r0 < T
            m1 = r1 < T
            b_dv0 = tl.zeros([BC, BV], dtype=tl.float32)
            b_dv1 = tl.zeros([BC, BV], dtype=tl.float32)

            if USE_G:
                p_g0, m_g0 = _g_block_ptr(g_base, T, i_tc0, BC, G_T_CONTIG, HV)
                p_g1, m_g1 = _g_block_ptr(g_base, T, i_tc1, BC, G_T_CONTIG, HV)
                b_g0 = tl.load(p_g0, mask=m_g0, other=0)
                b_g1 = tl.load(p_g1, mask=m_g1, other=0)
            if USE_G_GAMMA:
                b_g0 = b_gamma * (o_i + 1).to(tl.float32)
                b_g1 = b_gamma * (BC + o_i + 1).to(tl.float32)

            b_A00 = tl.zeros([BC, BC], dtype=tl.float32)
            b_A01 = tl.zeros([BC, BC], dtype=tl.float32)
            b_A11 = tl.zeros([BC, BC], dtype=tl.float32)
            for i_k in range(tl.cdiv(K, BK)):
                o_k = i_k * BK + tl.arange(0, BK)
                m_k = o_k < K
                p_k0 = k + r0[:, None] * (H * K) + o_k[None, :]
                p_k1 = k + r1[:, None] * (H * K) + o_k[None, :]
                b_k0 = tl.load(p_k0, mask=m0[:, None] & m_k[None, :], other=0)
                b_k1 = tl.load(p_k1, mask=m1[:, None] & m_k[None, :], other=0)
                p_q0 = q + o_k[:, None] + r0[None, :] * (H * K)
                p_q1 = q + o_k[:, None] + r1[None, :] * (H * K)
                b_q0 = tl.load(p_q0, mask=m_k[:, None] & m0[None, :], other=0)
                b_q1 = tl.load(p_q1, mask=m_k[:, None] & m1[None, :], other=0)
                b_k0_c = b_k0 + 0.0
                b_A00 += tl.dot(b_k0, b_q0, allow_tf32=False) * scale
                b_A01 += tl.dot(b_k0_c, b_q1, allow_tf32=False) * scale
                b_A11 += tl.dot(b_k1, b_q1, allow_tf32=False) * scale

            if USE_G or USE_G_GAMMA:
                b_A00 = b_A00 * exp2(b_g0[None, :] - b_g0[:, None])
                b_A01 = b_A01 * exp2(b_g1[None, :] - b_g0[:, None])
                b_A11 = b_A11 * exp2(b_g1[None, :] - b_g1[:, None])
            m00 = (o_i[:, None] <= o_i[None, :]) & (m0[:, None] & m0)
            m01 = m0[:, None] & m1
            m11 = (o_i[:, None] <= o_i[None, :]) & (m1[:, None] & m1)
            b_A00 = tl.where(m00, b_A00, 0)
            b_A01 = tl.where(m01, b_A01, 0)
            b_A11 = tl.where(m11, b_A11, 0)

            p_do0 = do + r0[:, None] * (HV * V) + o_v[None, :]
            p_do1 = do + r1[:, None] * (HV * V) + o_v[None, :]
            b_do0 = tl.load(p_do0, mask=m0[:, None] & m_v[None, :], other=0)
            b_do1 = tl.load(p_do1, mask=m1[:, None] & m_v[None, :], other=0)
            b_dv0 = tl.dot(b_A00.to(b_do0.dtype), b_do0, b_dv0, allow_tf32=False)
            b_dv0 = tl.dot(b_A01.to(b_do1.dtype), b_do1, b_dv0, allow_tf32=False)
            b_dv1 = tl.dot(b_A11.to(b_do1.dtype), b_do1, b_dv1, allow_tf32=False)

            p_dv0 = dv + r0[:, None] * (HV * V) + o_v[None, :]
            p_dv1 = dv + r1[:, None] * (HV * V) + o_v[None, :]
            tl.store(p_dv0, b_dv0.to(p_dv0.dtype.element_ty), mask=m0[:, None] & m_v[None, :])
            tl.store(p_dv1, b_dv1.to(p_dv1.dtype.element_ty), mask=m1[:, None] & m_v[None, :])
        else:
            for r in range(n_sub):
                i_tc_r = i_t * BT + r * BC
                r_r = i_tc_r + o_i
                m_r = r_r < T
                b_dv = tl.zeros([BC, BV], dtype=tl.float32)

                if USE_G:
                    p_gr, m_gr = _g_block_ptr(g_base, T, i_tc_r, BC, G_T_CONTIG, HV)
                    b_g_r = tl.load(p_gr, mask=m_gr, other=0)
                if USE_G_GAMMA:
                    b_g_r = b_gamma * (r * BC + o_i + 1).to(tl.float32)

                for c in range(r, n_sub):
                    i_tc_c = i_t * BT + c * BC
                    r_c = i_tc_c + o_i
                    m_c = r_c < T
                    b_A = tl.zeros([BC, BC], dtype=tl.float32)
                    for i_k in range(tl.cdiv(K, BK)):
                        o_k = i_k * BK + tl.arange(0, BK)
                        m_k = o_k < K
                        p_k = k + r_r[:, None] * (H * K) + o_k[None, :]
                        p_q = q + o_k[:, None] + r_c[None, :] * (H * K)
                        b_k = tl.load(p_k, mask=m_r[:, None] & m_k[None, :], other=0)
                        b_q = tl.load(p_q, mask=m_k[:, None] & m_c[None, :], other=0)
                        b_A += tl.dot(b_k, b_q, allow_tf32=False) * scale

                    if USE_G:
                        p_gc, m_gc = _g_block_ptr(g_base, T, i_tc_c, BC, G_T_CONTIG, HV)
                        b_g_c = tl.load(p_gc, mask=m_gc, other=0)
                        b_A = b_A * exp2(b_g_c[None, :] - b_g_r[:, None])
                    if USE_G_GAMMA:
                        b_g_c = b_gamma * (c * BC + o_i + 1).to(tl.float32)
                        b_A = b_A * exp2(b_g_c[None, :] - b_g_r[:, None])

                    if r == c:
                        m_blk = (o_i[:, None] <= o_i[None, :]) & (m_r[:, None] & m_r)
                    else:
                        m_blk = m_r[:, None] & m_c
                    b_A = tl.where(m_blk, b_A, 0)

                    p_doc = do + r_c[:, None] * (HV * V) + o_v[None, :]
                    b_doc = tl.load(p_doc, mask=m_c[:, None] & m_v[None, :], other=0)
                    b_dv = tl.dot(b_A.to(b_doc.dtype), b_doc, b_dv, allow_tf32=False)

                p_dv = dv + r_r[:, None] * (HV * V) + o_v[None, :]
                tl.store(p_dv, b_dv.to(p_dv.dtype.element_ty), mask=m_r[:, None] & m_v[None, :])


@triton.jit(do_not_specialize=["T", "task_num", "num_core"])
def chunk_bwd_kernel_dv_state_npu(
    k,
    g,
    g_gamma,
    dh,
    dv,
    cu_seqlens,
    chunk_indices,
    T,
    task_num,
    num_core,
    B: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_G_GAMMA: tl.constexpr,
    G_T_CONTIG: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """Add the inter-chunk state contribution `k^T @ dh` onto `dv` in place.

    Upstream `chunk_bwd_kernel_dv` computes `b_dv = sum_k b_k @ b_dh` (state)
    and then `b_dv = tl.dot(b_A, b_do, b_dv)` (local). This kernel reproduces
    only the first factor and accumulates onto the `A @ do` result written by
    `chunk_bwd_dv_local_npu`, mirroring the Ascend `..._bwd_kernel_dhu` pattern
    (`b_dv = dot(b_k, b_dh); b_dv *= gate; b_dv += dv`). The gate is
    `exp2(g_last_chunk - g_t)`, exactly upstream's `exp2(-b_g + b_g_last)`.

    Tasks are flattened over a 1D Cube core-grid (same shape as
    `chunk_bwd_kernel_dv_local_full_npu`): `task_id = i_t_global * (B*HV) +
    i_bh`, so `i_t_global` is directly the row of the packed `dh` buffer and
    never needs a host-side chunk slice (which would lose the global ordinal).
    """
    core_id = tl.program_id(0)
    bh = B * HV
    T_max = T
    for task_id in tl.range(core_id, task_num, num_core):
        i_t_global = task_id // bh
        i_bh = task_id % bh
        i_b, i_h = i_bh // HV, i_bh % HV
        T_seq = T_max
        if IS_VARLEN:
            # `i_t_global` is the packed/global chunk ordinal; `i_t` becomes the
            # chunk index local to the sequence.
            i_tg = i_t_global.to(tl.int64)
            i_n = tl.load(chunk_indices + i_t_global * 2).to(tl.int32)
            i_t = tl.load(chunk_indices + i_t_global * 2 + 1).to(tl.int32)
            bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(
                cu_seqlens + i_n + 1
            ).to(tl.int64)
            T_cur = (eos - bos).to(tl.int32)
        else:
            i_t = i_t_global
            i_tg = (tl.cast(i_b, tl.int64) * tl.cdiv(T_max, BT) + i_t_global).to(
                tl.int64
            )
            bos = tl.cast(i_b, tl.int64) * T_max
            T_cur = T_max

        k_base = k + (bos * H + i_h // (HV // H)) * K
        dv_base = dv + (bos * HV + i_h) * V
        dh_base = dh + (i_tg * HV + i_h) * K * V

        o_t = i_t * BT + tl.arange(0, BT)
        m_t = o_t < T_cur

        if USE_G:
            if G_T_CONTIG:
                g_base = _g_contig_base(g, bos, i_b, i_h, T_seq, HV, IS_VARLEN)
            else:
                g_base = g + bos * HV + i_h
            p_g, m_g = _g_block_ptr(g_base, T_cur, i_t * BT, BT, G_T_CONTIG, HV)
            b_g = tl.load(p_g, mask=m_g, other=0).to(tl.float32)
            last_idx = min((i_t + 1) * BT, T_cur) - 1
            if G_T_CONTIG:
                b_g_last = tl.load(g_base + last_idx).to(tl.float32)
            else:
                b_g_last = tl.load(g_base + last_idx * HV).to(tl.float32)
            b_ratio = tl.where(m_t, exp2(b_g_last - b_g), 0.0)
        elif USE_G_GAMMA:
            b_gamma = tl.load(g_gamma + i_h).to(tl.float32)
            b_ratio = tl.where(
                m_t,
                exp2(
                    b_gamma
                    * (min(BT, T_cur - i_t * BT) - (tl.arange(0, BT) + 1)).to(
                        tl.float32
                    )
                ),
                0.0,
            )

        for i_v in range(tl.cdiv(V, BV)):
            v_start = i_v * BV
            o_v = v_start + tl.arange(0, BV)
            m_v = o_v < V
            b_dv = tl.zeros([BT, BV], dtype=tl.float32)
            for i_k in range(tl.cdiv(K, BK)):
                k_start = i_k * BK
                o_k = k_start + tl.arange(0, BK)
                m_k = o_k < K
                p_k = k_base + o_t[:, None] * (H * K) + o_k[None, :]
                b_k = tl.load(p_k, mask=m_t[:, None] & m_k[None, :], other=0)
                if STATE_V_FIRST:
                    p_dh = dh_base + o_v[:, None] * K + o_k[None, :]
                    b_dh = tl.load(p_dh, mask=m_v[:, None] & m_k[None, :], other=0)
                    b_dv = tl.dot(
                        b_k, tl.trans(b_dh).to(b_k.dtype), b_dv, allow_tf32=False
                    )
                else:
                    p_dh = dh_base + o_k[:, None] * V + o_v[None, :]
                    b_dh = tl.load(p_dh, mask=m_k[:, None] & m_v[None, :], other=0)
                    b_dv = tl.dot(b_k, b_dh.to(b_k.dtype), b_dv, allow_tf32=False)
            if USE_G or USE_G_GAMMA:
                b_dv *= b_ratio[:, None]
            p_dv = dv_base + o_t[:, None] * (HV * V) + o_v[None, :]
            b_dv += tl.load(p_dv, mask=m_t[:, None] & m_v[None, :], other=0)
            tl.store(p_dv, b_dv.to(p_dv.dtype.element_ty), mask=m_t[:, None] & m_v[None, :])


@triton.jit(do_not_specialize=['T', 'K_OFFSET', 'NT_OFFSET', 'BH_OFFSET'])
def chunk_bwd_kernel_dqk_npu(
    q,
    k,
    v,
    h,
    do,
    dh,
    dq,
    dk,
    dk_f32,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    K_OFFSET,
    NT_OFFSET,
    BH_OFFSET,
):
    """Share the score gradient between the query and key updates for each causal sub-block."""
    i_k = tl.program_id(0).to(tl.int64) + K_OFFSET
    i_t = tl.program_id(1).to(tl.int64) + NT_OFFSET
    i_bh = tl.program_id(2).to(tl.int64) + BH_OFFSET
    i_b, i_h = i_bh // HV, i_bh % HV

    if IS_VARLEN:
        i_tg = i_t
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(
            chunk_indices + i_t * 2 + 1
        ).to(tl.int32)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(
            cu_seqlens + i_n + 1
        ).to(tl.int64)
        T = (eos - bos).to(tl.int32)
    else:
        NT = tl.cdiv(T, BT)
        i_tg = tl.cast(i_b, tl.int64) * NT + i_t
        bos = tl.cast(i_b, tl.int64) * T

    v += (bos * HV + i_h) * V
    do += (bos * HV + i_h) * V
    h += (tl.cast(i_tg, tl.int64) * HV + i_h) * K * V
    dh += (tl.cast(i_tg, tl.int64) * HV + i_h) * K * V
    q += (bos * H + i_h // (HV // H)) * K
    k += (bos * H + i_h // (HV // H)) * K
    dq += (bos * HV + i_h) * K
    dk += (bos * HV + i_h) * K
    dk_f32 += (bos * HV + i_h) * K

    o_i = tl.arange(0, BC)
    n_sub = BT // BC
    o_k = i_k * BK + tl.arange(0, BK)
    m_k = o_k < K

    tl.debug_barrier()

    # accumulate ds.T @ q across causal sub-blocks
    for c0 in range(n_sub):
        i_tc = i_t * BT + c0 * BC
        r_c = i_tc + o_i
        m_c = r_c < T
        p_zk = dk_f32 + r_c[:, None] * (HV * K) + o_k[None, :]
        tl.store(p_zk, tl.zeros([BC, BK], dtype=tl.float32), mask=m_c[:, None] & m_k[None, :])

    for r in range(n_sub):
        i_tc_r = i_t * BT + r * BC
        r_r = i_tc_r + o_i
        m_r = r_r < T
        b_dq_r = tl.zeros([BC, BK], dtype=tl.float32)
        for i_v in range(tl.cdiv(V, BV)):
            o_v = i_v * BV + tl.arange(0, BV)
            m_v = o_v < V
            p_do_r = do + r_r[:, None] * (HV * V) + o_v[None, :]
            p_h = h + o_v[:, None] + o_k[None, :] * V
            b_do_r = tl.load(p_do_r, mask=m_r[:, None] & m_v[None, :], other=0)
            b_h = tl.load(p_h, mask=m_v[:, None] & m_k[None, :], other=0)
            b_dq_r = tl.dot(b_do_r, b_h.to(b_do_r.dtype), b_dq_r, allow_tf32=False)

        p_q_r = q + r_r[:, None] * (H * K) + o_k[None, :]
        b_q_r = tl.load(p_q_r, mask=m_r[:, None] & m_k[None, :], other=0)

        for c in range(r + 1):
            i_tc_c = i_t * BT + c * BC
            r_c = i_tc_c + o_i
            m_c = r_c < T
            b_ds = tl.zeros([BC, BC], dtype=tl.float32)
            for i_v in range(tl.cdiv(V, BV)):
                o_v = i_v * BV + tl.arange(0, BV)
                m_v = o_v < V
                p_do_r2 = do + r_r[:, None] * (HV * V) + o_v[None, :]
                p_v_c = v + r_c[:, None] * (HV * V) + o_v[None, :]
                b_do_r2 = tl.load(p_do_r2, mask=m_r[:, None] & m_v[None, :], other=0)
                b_v_c = tl.load(p_v_c, mask=m_c[:, None] & m_v[None, :], other=0)
                b_ds = tl.dot(b_do_r2, tl.trans(b_v_c), b_ds, allow_tf32=False)

            if r == c:
                m_blk = (o_i[:, None] >= o_i[None, :]) & (m_r[:, None] & m_c)
            else:
                m_blk = m_r[:, None] & m_c
            p_k_c = k + r_c[:, None] * (H * K) + o_k[None, :]
            b_k_c = tl.load(p_k_c, mask=m_c[:, None] & m_k[None, :], other=0)
            b_ds = tl.where(m_blk, b_ds, 0).to(b_k_c.dtype)
            b_ds_c = b_ds + 0.0
            b_dq_r = tl.dot(b_ds, b_k_c, b_dq_r, allow_tf32=False)

            p_dk_acc = dk_f32 + r_c[:, None] * (HV * K) + o_k[None, :]
            b_dk_acc = tl.load(p_dk_acc, mask=m_c[:, None] & m_k[None, :], other=0)
            b_ds_dk = tl.dot(tl.trans(b_ds_c), b_q_r, allow_tf32=False)
            b_ds_dk = b_ds_dk * scale
            b_dk_acc += b_ds_dk
            tl.store(p_dk_acc, b_dk_acc, mask=m_c[:, None] & m_k[None, :])

        b_dq_r *= scale

        p_dq_r = dq + r_r[:, None] * (HV * K) + o_k[None, :]
        tl.store(p_dq_r, b_dq_r.to(p_dq_r.dtype.element_ty), mask=m_r[:, None] & m_k[None, :])

    # add the state contribution to the accumulated intra-chunk gradient
    for c in range(n_sub):
        i_tc_c = i_t * BT + c * BC
        r_c = i_tc_c + o_i
        m_c = r_c < T
        b_dk_c = tl.zeros([BC, BK], dtype=tl.float32)
        for i_v in range(tl.cdiv(V, BV)):
            o_v = i_v * BV + tl.arange(0, BV)
            m_v = o_v < V
            p_v = v + r_c[:, None] * (HV * V) + o_v[None, :]
            p_dh = dh + o_v[:, None] + o_k[None, :] * V
            b_v = tl.load(p_v, mask=m_c[:, None] & m_v[None, :], other=0)
            b_dh = tl.load(p_dh, mask=m_v[:, None] & m_k[None, :], other=0)
            b_dk_c = tl.dot(
                b_v.to(tl.float32), b_dh.to(tl.float32), b_dk_c, allow_tf32=False
            )

        p_dk_acc = dk_f32 + r_c[:, None] * (HV * K) + o_k[None, :]
        b_dk_c += tl.load(p_dk_acc, mask=m_c[:, None] & m_k[None, :], other=0)
        p_dk_c = dk + r_c[:, None] * (HV * K) + o_k[None, :]
        tl.store(p_dk_c, b_dk_c.to(p_dk_c.dtype.element_ty), mask=m_c[:, None] & m_k[None, :])


@triton.jit(do_not_specialize=["T", "task_num", "num_core"])
def chunk_bwd_kernel_dqk_full_npu(
    q,
    k,
    v,
    h,
    do,
    dh,
    dq,
    dk,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    task_num,
    num_core,
    B: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """Each Cube core walks a subset of the flattened chunk and head pairs."""
    core_id = tl.program_id(0)
    bh = B * HV
    for task_id in tl.range(core_id, task_num, num_core):
        i_t = task_id // bh
        i_bh = task_id % bh
        i_b, i_h = i_bh // HV, i_bh % HV
        T_seq = T
        T_cur = T

        if IS_VARLEN:
            i_tg = i_t
            i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(
                chunk_indices + i_t * 2 + 1
            ).to(tl.int32)
            bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(
                cu_seqlens + i_n + 1
            ).to(tl.int64)
            T_cur = (eos - bos).to(tl.int32)
        else:
            NT = tl.cdiv(T_seq, BT)
            i_tg = tl.cast(i_b, tl.int64) * NT + i_t
            bos = tl.cast(i_b, tl.int64) * T_seq

        v_ptr = v + (bos * HV + i_h) * V
        do_ptr = do + (bos * HV + i_h) * V
        h_ptr = h + (tl.cast(i_tg, tl.int64) * HV + i_h) * K * V
        dh_ptr = dh + (tl.cast(i_tg, tl.int64) * HV + i_h) * K * V
        q_ptr = q + (bos * H + i_h // (HV // H)) * K
        k_ptr = k + (bos * H + i_h // (HV // H)) * K
        dq_ptr = dq + (bos * HV + i_h) * K
        dk_ptr = dk + (bos * HV + i_h) * K

        o_t = i_t * BT + tl.arange(0, BT)
        m_t = o_t < T_cur
        m_A = (o_t[:, None] >= o_t[None, :]) & (m_t[:, None] & m_t)

        b_ds = tl.zeros([BT, BT], dtype=tl.float32)
        for i_v in range(tl.cdiv(V, BV)):
            o_v = i_v * BV + tl.arange(0, BV)
            m_v = o_v < V
            p_v = v_ptr + o_t[:, None] * (HV * V) + o_v[None, :]
            p_do = do_ptr + o_t[:, None] * (HV * V) + o_v[None, :]
            b_v = tl.load(p_v, mask=m_t[:, None] & m_v[None, :], other=0)
            b_do = tl.load(p_do, mask=m_t[:, None] & m_v[None, :], other=0)
            b_ds = tl.dot(b_do, tl.trans(b_v), b_ds, allow_tf32=False)

        b_ds = b_ds * m_A.to(tl.float32) * scale
        b_ds_keep = b_ds.to(q.dtype.element_ty)

        for i_k in range(tl.cdiv(K, BK)):
            b_dq = tl.zeros([BT, BK], dtype=tl.float32)
            b_dk = tl.zeros([BT, BK], dtype=tl.float32)

            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            for i_v in range(tl.cdiv(V, BV)):
                o_v = i_v * BV + tl.arange(0, BV)
                m_v = o_v < V
                p_v = v_ptr + o_t[:, None] * (HV * V) + o_v[None, :]
                p_do = do_ptr + o_t[:, None] * (HV * V) + o_v[None, :]
                p_h = h_ptr + o_v[:, None] + o_k[None, :] * V
                p_dh = dh_ptr + o_v[:, None] + o_k[None, :] * V
                b_v = tl.load(p_v, mask=m_t[:, None] & m_v[None, :], other=0)
                b_do = tl.load(p_do, mask=m_t[:, None] & m_v[None, :], other=0)
                b_h = tl.load(p_h, mask=m_v[:, None] & m_k[None, :], other=0)
                b_dh = tl.load(p_dh, mask=m_v[:, None] & m_k[None, :], other=0)
                b_dq = tl.dot(b_do, b_h.to(b_do.dtype), b_dq, allow_tf32=False)
                b_dk = tl.dot(b_v, b_dh.to(b_v.dtype), b_dk, allow_tf32=False)

            p_q = q_ptr + o_t[:, None] * (H * K) + o_k[None, :]
            p_k = k_ptr + o_t[:, None] * (H * K) + o_k[None, :]
            b_q = tl.load(p_q, mask=m_t[:, None] & m_k[None, :], other=0)
            b_k = tl.load(p_k, mask=m_t[:, None] & m_k[None, :], other=0)

            b_ds_lhs = b_ds_keep + 0.0
            b_ds_rhs = b_ds_keep + 0.0
            b_dq = b_dq * scale + tl.dot(b_ds_lhs, b_k, allow_tf32=False)
            b_dk = tl.dot(tl.trans(b_ds_rhs), b_q, b_dk, allow_tf32=False)

            p_dq = dq_ptr + o_t[:, None] * (HV * K) + o_k[None, :]
            p_dk = dk_ptr + o_t[:, None] * (HV * K) + o_k[None, :]
            tl.store(p_dq, b_dq.to(p_dq.dtype.element_ty), mask=m_t[:, None] & m_k[None, :])
            tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), mask=m_t[:, None] & m_k[None, :])


@input_guard
def chunk_bwd_dv_local_npu(
    q: torch.Tensor,
    k: torch.Tensor,
    do: torch.Tensor,
    g: torch.Tensor | None = None,
    g_gamma: torch.Tensor | None = None,
    A: torch.Tensor | None = None,
    scale: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    dv_out: torch.Tensor | None = None,
) -> torch.Tensor:
    B, T, H, K, V, HV = *k.shape, do.shape[-1], do.shape[2]
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    if scale is None:
        scale = k.shape[-1] ** -0.5

    use_g = g is not None
    use_g_gamma = g_gamma is not None
    full_tiles = _get_dv_full_tiles(BT, K, V)
    use_full = full_tiles is not None
    if use_full:
        BK, BV = full_tiles
        bwd_kernel = chunk_bwd_kernel_dv_local_full_npu
    else:
        BC = _get_bc(BT, K, V)
        BK = _get_bk(K, BC)
        BV = _get_bv(V, BC)
        bwd_kernel = chunk_bwd_kernel_dv_local_npu
    if not use_g and not use_g_gamma and not use_full:
        g_arg = torch.zeros(B, T, HV, dtype=torch.float32, device=q.device)
        use_g = True
        g_t_contig = False
    elif use_g:
        g_arg, g_t_contig = _g_npu_arg(g, HV)
    else:
        g_arg = q
        g_t_contig = False

    dv = torch.empty_like(do) if dv_out is None else dv_out
    kernel_kwargs = {
        "q": q,
        "k": k,
        "g": g_arg,
        "g_gamma": g_gamma,
        "do": do,
        "dv": dv,
        "cu_seqlens": cu_seqlens,
        "chunk_indices": chunk_indices,
        "scale": scale,
        "T": T,
        "H": H,
        "HV": HV,
        "K": K,
        "V": V,
        "BT": BT,
        "BK": BK,
        "BV": BV,
        "USE_G": use_g,
        "USE_G_GAMMA": use_g_gamma,
        "G_T_CONTIG": g_t_contig,
        "IS_VARLEN": cu_seqlens is not None,
    }
    if use_full:
        kernel_kwargs["B"] = B
        num_core = get_npu_properties()["num_aicore"]
        kernel_kwargs["task_num"] = NT * B * HV
        kernel_kwargs["num_core"] = num_core
        bwd_kernel[(num_core,)](**kernel_kwargs)
    else:
        kernel_kwargs["BC"] = BC
        launch_grid_chunked(
            bwd_kernel,
            (NT, B * HV),
            offset_keys=('NT_OFFSET', 'BH_OFFSET'),
            kernel_kwargs=kernel_kwargs,
        )
    return dv


@input_guard
def chunk_bwd_dv_npu(
    q: torch.Tensor,
    k: torch.Tensor,
    do: torch.Tensor,
    dh: torch.Tensor,
    g: torch.Tensor | None = None,
    g_gamma: torch.Tensor | None = None,
    scale: float | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
) -> torch.Tensor:
    """Ascend dispatch target for `chunk_bwd_dv`.

    Decomposes upstream `chunk_bwd_kernel_dv` into

        dv = (A @ do)  +  exp2(g_last - g_t) * (k^T @ dh)

    The first term is the already-ported `chunk_bwd_dv_local_npu` (full-BT or
    sub-block causal path); the second is the small `chunk_bwd_kernel_dv_state_npu`
    K-reduction. The split keeps the UB-heavy causal `A` path on its validated
    tiling instead of adding a second monolithic kernel.
    """
    B, T, H, K, V, HV = *k.shape, do.shape[-1], do.shape[2]
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    if scale is None:
        scale = K**-0.5

    # 1) local causal contribution  A @ do, accumulated in fp32 so the state
    #    term below does not round twice (upstream keeps dv in one fp32 acc).
    dv = torch.empty(B, T, HV, V, dtype=torch.float32, device=do.device)
    dv = chunk_bwd_dv_local_npu(
        q=q,
        k=k,
        do=do,
        g=g,
        g_gamma=g_gamma,
        A=None,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
        dv_out=dv,
    )

    # 2) inter-chunk state contribution  exp2(g_last - g_t) * (k^T @ dh)
    use_g = g is not None
    use_g_gamma = g_gamma is not None
    if use_g:
        g_arg, g_t_contig = _g_npu_arg(g, HV)
    else:
        g_arg, g_t_contig = q, False
    BK, BV = _get_dv_state_tiles(BT, K, V)
    num_core = get_npu_properties()["num_aicore"]
    chunk_bwd_kernel_dv_state_npu[(num_core,)](
        k=k,
        g=g_arg,
        g_gamma=g_gamma,
        dh=dh,
        dv=dv,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        task_num=NT * B * HV,
        num_core=num_core,
        B=B,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BT=BT,
        BK=BK,
        BV=BV,
        USE_G=use_g,
        USE_G_GAMMA=use_g_gamma,
        G_T_CONTIG=g_t_contig,
        STATE_V_FIRST=state_v_first,
        IS_VARLEN=cu_seqlens is not None,
    )
    return dv.to(do.dtype)


@input_guard
def chunk_bwd_dqk_npu(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    do: torch.Tensor,
    h: torch.Tensor,
    dh: torch.Tensor,
    scale: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, H, K, V, HV = *k.shape, v.shape[-1], v.shape[2]
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    if scale is None:
        scale = K**-0.5

    # wide power-of-two heads overflow the sub-block kernel on Ascend, while
    # partial head tiles need its masked dk accumulation.
    full_tiles = _get_dqk_full_tiles(BT, K, V)
    pow2_head = triton.next_power_of_2(K) == K and triton.next_power_of_2(V) == V
    bc_kernel_faults = pow2_head and H == HV and K >= 128 and V >= 128
    use_full = full_tiles is not None and bc_kernel_faults
    if use_full:
        BK, BV = full_tiles
        dqk_kernel = chunk_bwd_kernel_dqk_full_npu
    else:
        BC = _get_bc(BT, K, V)
        # The BC kernel forms `tl.dot(ds[BC, BC], k[BC, BK])`: the reduction
        # extent of the left operand is BC while the right operand spans BK.
        # On Ascend the masked 16-bit dot miscomputes the tail of the BK>BC
        # right-hand operand (dq comes back NaN for every k >= BC), so keep the
        # K/V tiles inside the causal sub-block width.
        BK = min(_get_bk(K, BC), BC)
        BV = min(_get_bv(V, BC), BC)
        dqk_kernel = chunk_bwd_kernel_dqk_npu
        # the first sub-block adds its contribution to this accumulator.
        dk_f32 = torch.zeros(B, T, HV, K, dtype=torch.float32, device=q.device)
    NK = triton.cdiv(K, BK)
    dq = q.new_empty(B, T, HV, K)
    dk = k.new_empty(B, T, HV, K)

    dqk_kwargs = {
        "q": q,
        "k": k,
        "v": v,
        "h": h,
        "do": do,
        "dh": dh,
        "dq": dq,
        "dk": dk,
        "cu_seqlens": cu_seqlens,
        "chunk_indices": chunk_indices,
        "scale": scale,
        "T": T,
        "H": H,
        "HV": HV,
        "K": K,
        "V": V,
        "BT": BT,
        "BK": BK,
        "BV": BV,
        "IS_VARLEN": cu_seqlens is not None,
    }
    if use_full:
        dqk_kwargs["B"] = B
        num_core = get_npu_properties()["num_aicore"]
        dqk_kwargs["task_num"] = NT * B * HV
        dqk_kwargs["num_core"] = num_core
        dqk_kernel[(num_core,)](**dqk_kwargs)
    else:
        dqk_kwargs["dk_f32"] = dk_f32
        dqk_kwargs["BC"] = BC
        launch_grid_chunked(
            dqk_kernel,
            (NK, NT, B * HV),
            offset_keys=('K_OFFSET', 'NT_OFFSET', 'BH_OFFSET'),
            kernel_kwargs=dqk_kwargs,
        )

    if H != HV:
        dq = dq.view(B, T, H, HV // H, K).sum(3)
        dk = dk.view(B, T, H, HV // H, K).sum(3)
    return dq, dk
