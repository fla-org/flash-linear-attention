# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""GDN-2 backward intra kernels for triton-ascend."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from fla.backends import TritonAscendBackend, register
from fla.ops.gdn2.backends.triton_ascend.chunk_dense import DENSE_GATE_SHIFT, can_factor_dense
from fla.ops.gdn2.chunk_bwd_intra import chunk_gdn2_bwd_intra
from fla.ops.utils import prepare_chunk_indices
from fla.ops.utils.constant import RCP_LN2
from fla.ops.utils.op import exp2
from fla.utils import ascend_compile_kwargs, get_device_arch, input_guard, is_ascend_950
from fla.utils.ascend_ub_manager import (
    compute_row_tile_block_size,
    get_npu_properties,
    get_ub_manager,
)

SUB_CHUNK_SIZE = 16


def _get_bwd_bk(K: int, *, wide: bool = False) -> int:
    ub = get_ub_manager().ub_capacity_bytes
    # full dense tiles avoid live masks, leaving 25% headroom in the 192 KiB UB at BK64.
    if wide and K % 64 == 0 and ub >= 192 * 1024 and get_device_arch().lower().startswith(('ascend910b', 'ascend910_93')):
        return 64
    # budget dot operands and masks at 72 fp32 BC*BK equivalents, with 25% headroom.
    if ub * 0.75 < SUB_CHUNK_SIZE * 16 * 4 * 72:
        raise ValueError('GDN-2 Ascend bwd intra requires at least 96 KiB UB')
    return compute_row_tile_block_size(
        SUB_CHUNK_SIZE,
        K,
        72.0,
        tiling_row=False,
        safety_margin=0.75,
        fallback=16,
        min_block=16,
        max_block=max(16, min(32, triton.next_power_of_2(K))),
    )


def chunk_gdn2_bwd_intra_verifier(
    q: torch.Tensor,
    k: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    dAqk: torch.Tensor,
    dAkk: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    db: torch.Tensor,
    dg: torch.Tensor,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 64,
    safe_gate: bool = False,
    lower_bound: float | None = None,
) -> tuple[bool, str | None]:
    if chunk_size != 64:
        return False, 'GDN-2 Ascend bwd intra requires chunk_size=64'
    floats = (q, k, g, b, dAqk, dAkk, dq, dk, db, dg)
    indices = tuple(t for t in (cu_seqlens, chunk_indices) if t is not None)
    if any(t.device.type != 'npu' or t.device != k.device for t in (*floats, *indices)):
        return False, 'GDN-2 Ascend bwd intra requires tensors on the same NPU device'
    if any(t.dtype not in (torch.float16, torch.bfloat16, torch.float32) for t in floats):
        return False, 'GDN-2 Ascend bwd intra received an unsupported dtype'
    if any(t.ndim != 4 for t in floats) or any(t.shape != k.shape for t in (q, g, b, dq, dk, db, dg)):
        return False, 'GDN-2 Ascend bwd intra requires matching rank-4 input and gradient shapes'
    if dAqk.shape != dAkk.shape or dAqk.shape != (*k.shape[:3], chunk_size):
        return False, 'GDN-2 Ascend bwd intra requires dAqk/dAkk shaped [B, T, H, 64]'
    if not 1 <= k.shape[-1] <= 256:
        return False, 'GDN-2 Ascend bwd intra requires 1 <= K <= 256'
    if cu_seqlens is not None and (k.shape[0] != 1 or cu_seqlens.ndim != 1):
        return False, 'GDN-2 Ascend bwd intra requires batch size 1 and rank-1 cu_seqlens'
    if chunk_indices is not None and (chunk_indices.ndim != 2 or chunk_indices.shape[-1] != 2):
        return False, 'GDN-2 Ascend bwd intra requires chunk_indices shaped [NT, 2]'
    if any(t.dtype not in (torch.int32, torch.int64) for t in indices):
        return False, 'GDN-2 Ascend bwd intra requires int32 or int64 sequence indices'
    if is_ascend_950:
        return False, 'Ascend 950 uses the default GDN-2 intra backward kernel'
    try:
        _get_bwd_bk(k.shape[-1])
    except ValueError as error:
        return False, str(error)
    return True, None


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
    'IS_ALIGNED': lambda args: args['cu_seqlens'] is None and args['T'] % args['BT'] == 0 and args['K'] % args['BK'] == 0,
})
@triton.jit(do_not_specialize=['B', 'T', 'NT_TOTAL', 'task_num', 'num_core'])
def chunk_gdn2_bwd_kernel_intra_npu(
    q,
    k,
    g,
    b,
    dAqk,
    dAkk,
    dq,
    dq2,
    dk,
    dk2,
    dg,
    dg2,
    db,
    cu_seqlens,
    chunk_indices,
    B,
    T,
    NT_TOTAL,
    task_num,
    num_core,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    SAFE_GATE: tl.constexpr,
    GATE_SHIFT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    IS_ALIGNED: tl.constexpr,
):
    UNROLL: tl.constexpr = 2 if IS_ALIGNED else None
    NC = tl.cdiv(BT, BC)
    T_seq = tl.cast(T, tl.int64)
    nt_total = tl.cast(NT_TOTAL, tl.int64)
    bh_total = tl.cast(B, tl.int64) * H
    core_id = tl.program_id(0).to(tl.int64)

    for tid in tl.range(core_id, tl.cast(task_num, tl.int64), tl.cast(num_core, tl.int64)):
        task_id = tl.cast(tid, tl.int64)
        i_bh = task_id % bh_total
        rem = task_id // bh_total
        i_t_o = rem % nt_total
        rem = rem // nt_total
        i_i = rem % NC
        i_k = rem // NC
        i_b, i_h = i_bh // H, i_bh % H

        if IS_VARLEN:
            i_n = tl.load(chunk_indices + i_t_o * 2).to(tl.int64)
            i_t = tl.load(chunk_indices + i_t_o * 2 + 1).to(tl.int64)
            bos = tl.load(cu_seqlens + i_n).to(tl.int64)
            eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
            T_cur = (eos - bos).to(tl.int64)
        else:
            i_t = i_t_o
            bos = tl.cast(i_b, tl.int64) * T_seq
            T_cur = T_seq

        i_t64 = tl.cast(i_t, tl.int64)
        i_i64 = tl.cast(i_i, tl.int64)
        i_k64 = tl.cast(i_k, tl.int64)
        nc_cur = NC if IS_ALIGNED else min(NC, tl.cdiv(tl.cast(T_cur, tl.int64) - i_t64 * BT, BC))
        if i_i < nc_cur:
            i_ti = i_t64 * BT + i_i64 * BC
            o_i = tl.arange(0, BC)
            o_i64 = tl.cast(o_i, tl.int64)
            o_k64 = i_k64 * BK + tl.cast(tl.arange(0, BK), tl.int64)
            o_c = i_ti + o_i64
            m_row = tl.full((BC,), True, tl.int1) if IS_ALIGNED else o_c < T_cur
            m_k = tl.full((BK,), True, tl.int1) if IS_ALIGNED else o_k64 < K
            m_ik = m_row[:, None] & m_k[None, :]
            a_row = i_i64 * BC + o_i64

            head_k = (bos * H + i_h) * K
            head_A = (bos * H + i_h) * BT
            q_l = q + head_k
            k_l = k + head_k
            g_l = g + head_k
            b_l = b + head_k
            dAqk_l = dAqk + head_A
            dAkk_l = dAkk + head_A
            dq_l = dq + head_k
            dq2_l = dq2 + head_k
            dk_l = dk + head_k
            dk2_l = dk2 + head_k
            dg_l = dg + head_k
            dg2_l = dg2 + head_k
            db_l = db + head_k

            p_g = g_l + o_c[:, None] * (H * K) + o_k64[None, :]
            p_b = b_l + o_c[:, None] * (H * K) + o_k64[None, :]
            p_q = q_l + o_c[:, None] * (H * K) + o_k64[None, :]
            p_k = k_l + o_c[:, None] * (H * K) + o_k64[None, :]
            b_g = tl.load(p_g, mask=m_ik, other=0.0).to(tl.float32)
            b_b = tl.load(p_b, mask=m_ik, other=0.0)
            b_q = tl.load(p_q, mask=m_ik, other=0.0)
            b_k = tl.load(p_k, mask=m_ik, other=0.0)

            b_dq2 = tl.zeros([BC, BK], dtype=tl.float32)
            b_dk2 = tl.zeros([BC, BK], dtype=tl.float32)

            # the diagonal has zero gate derivative. Keep it out of both sums to avoid cancellation under strong decay.
            p_diag = dAqk_l + o_c * (H * BT) + a_row
            b_diag = tl.load(p_diag, mask=m_row, other=0.0).to(tl.float32)[:, None]

            if i_i > 0:
                p_gn = g_l + i_ti * (H * K) + o_k64
                b_gn = tl.load(p_gn, mask=m_k, other=0.0).to(tl.float32)[None, :]
                for i_j in range(0, i_i):
                    i_j64 = tl.cast(i_j, tl.int64)
                    row_j = i_t64 * BT + i_j64 * BC
                    o_j = row_j + o_i64
                    m_row_j = tl.full((BC,), True, tl.int1) if IS_ALIGNED else o_j < T_cur
                    m_jk = m_row_j[:, None] & m_k[None, :]
                    p_kj = k_l + o_j[:, None] * (H * K) + o_k64[None, :]
                    p_gkj = g_l + o_j[:, None] * (H * K) + o_k64[None, :]
                    b_kj = tl.load(p_kj, mask=m_jk, other=0.0)
                    b_gkj = tl.load(p_gkj, mask=m_jk, other=0.0).to(tl.float32)
                    b_gate = tl.where(m_jk, b_gn - b_gkj, 0.0)
                    b_kg = tl.where(m_jk, b_kj * exp2(b_gate), 0.0)

                    m_dA = tl.full((BC, BC), True, tl.int1) if IS_ALIGNED else m_row[:, None] & (
                        (i_j64 * BC + o_i64)[None, :] < BT)
                    p_dAqk = dAqk_l + o_c[:, None] * (H * BT) + (i_j64 * BC + o_i64)[None, :]
                    p_dAkk = dAkk_l + o_c[:, None] * (H * BT) + (i_j64 * BC + o_i64)[None, :]
                    b_dAqk = tl.load(p_dAqk, mask=m_dA, other=0.0).to(tl.float32)
                    b_dAkk = tl.load(p_dAkk, mask=m_dA, other=0.0).to(tl.float32)
                    b_dq2 = tl.dot(b_dAqk, b_kg, b_dq2, allow_tf32=False)
                    b_dk2 = tl.dot(b_dAkk, b_kg, b_dk2, allow_tf32=False)
                b_gate = tl.where(m_ik, b_g - b_gn, 0.0)
                b_gate_to_row = tl.where(m_ik, exp2(b_gate), 0.0)
                b_dq2 *= b_gate_to_row
                b_dk2 *= b_gate_to_row

            if SAFE_GATE:
                b_gm = tl.load(g_l + i_ti * (H * K) + o_k64, mask=m_k, other=0.0).to(tl.float32)[None, :]
                b_gm -= 0.5 * (BC - 1) * GATE_SHIFT
                m_dA = tl.full((BC, BC), True, tl.int1) if IS_ALIGNED else m_row[:, None] & (
                    (i_i64 * BC + o_i64)[None, :] < BT)
                p_dAqk = dAqk_l + o_c[:, None] * (H * BT) + (i_i64 * BC + o_i64)[None, :]
                p_dAkk = dAkk_l + o_c[:, None] * (H * BT) + (i_i64 * BC + o_i64)[None, :]
                b_dAqk = tl.load(p_dAqk, mask=m_dA, other=0.0).to(tl.float32)
                b_dAkk = tl.load(p_dAkk, mask=m_dA, other=0.0).to(tl.float32)
                m_causal = (o_i[:, None] > o_i[None, :]) & m_row[:, None] & m_row[None, :]
                b_dAqk = tl.where(m_causal, b_dAqk, 0.0)
                b_dAkk = tl.where(m_causal, b_dAkk, 0.0)
                b_gate = tl.where(m_row[:, None], b_g - b_gm, 0.0)
                b_gate_pos = tl.where(m_row[:, None], exp2(b_gate), 0.0)
                b_gate_neg = tl.where(m_row[:, None], exp2(-b_gate), 0.0)
                b_k_exp = b_k * b_gate_neg
                b_dq2 += tl.dot(b_dAqk, b_k_exp, allow_tf32=False) * b_gate_pos
                b_dk2 += tl.dot(b_dAkk, b_k_exp, allow_tf32=False) * b_gate_pos
            else:
                n_rows = BC if IS_ALIGNED else min(BC, T_cur - i_ti)
                for j in tl.range(0, n_rows, loop_unroll_factor=UNROLL):
                    j64 = tl.cast(j, tl.int64)
                    p_dAqk = dAqk_l + o_c * (H * BT) + i_i64 * BC + j64
                    p_dAkk = dAkk_l + o_c * (H * BT) + i_i64 * BC + j64
                    b_dAqk = tl.load(p_dAqk, mask=m_row, other=0.0).to(tl.float32)
                    b_dAkk = tl.load(p_dAkk, mask=m_row, other=0.0).to(tl.float32)
                    row_j = i_ti + j
                    b_kj = tl.load(k_l + row_j * (H * K) + o_k64, mask=m_k, other=0.0).to(tl.float32)
                    b_gkj = tl.load(g_l + row_j * (H * K) + o_k64, mask=m_k, other=0.0).to(tl.float32)
                    m_causal = (o_i[:, None] > j) & m_ik
                    b_gate_delta = tl.where(m_causal, b_g - b_gkj[None, :], 0.0)
                    b_gate = tl.where(m_causal, exp2(b_gate_delta), 0.0)
                    b_dq2 += b_dAqk[:, None] * b_kj[None, :] * b_gate
                    b_dk2 += b_dAkk[:, None] * b_kj[None, :] * b_gate

            b_db = b_dk2 * b_k
            b_dk2 *= b_b
            b_dg2 = b_q * b_dq2

            p_dq = dq_l + o_c[:, None] * (H * K) + o_k64[None, :]
            p_dq2 = dq2_l + o_c[:, None] * (H * K) + o_k64[None, :]
            p_db = db_l + o_c[:, None] * (H * K) + o_k64[None, :]
            b_dq2 += b_diag * b_k
            b_dq2 += tl.load(p_dq, mask=m_ik, other=0.0).to(tl.float32)
            b_db += tl.load(p_db, mask=m_ik, other=0.0).to(tl.float32)
            tl.store(p_dq2, b_dq2.to(p_dq2.dtype.element_ty), mask=m_ik)
            tl.store(p_db, b_db.to(p_db.dtype.element_ty), mask=m_ik)

            # preserve the fence used by the default kernel before the future-token phase.
            tl.debug_barrier()
            b_dkt = tl.zeros([BC, BK], dtype=tl.float32)

            if i_i < nc_cur - 1:
                last = min(i_ti + BC, T_cur) - 1
                b_gn = tl.load(g_l + last * (H * K) + o_k64, mask=m_k, other=0.0).to(tl.float32)[None, :]
                for i_j in range(i_i + 1, nc_cur):
                    row_j = i_t64 * BT + tl.cast(i_j, tl.int64) * BC
                    o_j = row_j + o_i64
                    m_row_j = tl.full((BC,), True, tl.int1) if IS_ALIGNED else o_j < T_cur
                    m_jk = m_row_j[:, None] & m_k[None, :]
                    p_qj = q_l + o_j[:, None] * (H * K) + o_k64[None, :]
                    p_kj = k_l + o_j[:, None] * (H * K) + o_k64[None, :]
                    p_gkj = g_l + o_j[:, None] * (H * K) + o_k64[None, :]
                    p_bj = b_l + o_j[:, None] * (H * K) + o_k64[None, :]
                    b_qj = tl.load(p_qj, mask=m_jk, other=0.0)
                    b_kj = tl.load(p_kj, mask=m_jk, other=0.0)
                    b_gkj = tl.load(p_gkj, mask=m_jk, other=0.0).to(tl.float32)
                    b_bj = tl.load(p_bj, mask=m_jk, other=0.0)

                    m_dA = tl.full((BC, BC), True, tl.int1) if IS_ALIGNED else (a_row[:, None] < BT) & m_row_j[None, :]
                    p_dAqk = dAqk_l + o_j[None, :] * (H * BT) + a_row[:, None]
                    p_dAkk = dAkk_l + o_j[None, :] * (H * BT) + a_row[:, None]
                    b_dAqk = tl.load(p_dAqk, mask=m_dA, other=0.0).to(tl.float32)
                    b_dAkk = tl.load(p_dAkk, mask=m_dA, other=0.0).to(tl.float32)
                    b_gate_delta = tl.where(m_jk, b_gkj - b_gn, 0.0)
                    b_gate = tl.where(m_jk, exp2(b_gate_delta), 0.0)
                    b_qg = b_qj * b_gate
                    b_kbg = b_kj * b_bj * b_gate
                    b_dkt = tl.dot(b_dAqk, b_qg, b_dkt, allow_tf32=False)
                    b_dkt = tl.dot(b_dAkk, b_kbg, b_dkt, allow_tf32=False)
                b_gate = tl.where(m_ik, b_gn - b_g, 0.0)
                b_dkt *= tl.where(m_ik, exp2(b_gate), 0.0)

            if SAFE_GATE:
                b_gm = tl.load(g_l + i_ti * (H * K) + o_k64, mask=m_k, other=0.0).to(tl.float32)[None, :]
                b_gm -= 0.5 * (BC - 1) * GATE_SHIFT
                b_col = i_ti + o_i64
                m_dA = tl.full((BC, BC), True, tl.int1) if IS_ALIGNED else (a_row[:, None] < BT) & (b_col[None, :] < T_cur)
                p_dAqk = dAqk_l + b_col[None, :] * (H * BT) + a_row[:, None]
                p_dAkk = dAkk_l + b_col[None, :] * (H * BT) + a_row[:, None]
                b_dAqk = tl.load(p_dAqk, mask=m_dA, other=0.0).to(tl.float32)
                b_dAkk = tl.load(p_dAkk, mask=m_dA, other=0.0).to(tl.float32)
                m_causal = (o_i[:, None] < o_i[None, :]) & m_row[:, None] & m_row[None, :]
                b_dAqk = tl.where(m_causal, b_dAqk, 0.0)
                b_dAkk = tl.where(m_causal, b_dAkk, 0.0)
                b_gate = tl.where(m_row[:, None], b_g - b_gm, 0.0)
                b_gate_pos = tl.where(m_row[:, None], exp2(b_gate), 0.0)
                b_gate_neg = tl.where(m_row[:, None], exp2(-b_gate), 0.0)
                b_q_exp = b_q * b_gate_pos
                b_kb_exp = b_k * b_b * b_gate_pos
                b_dkt += tl.dot(b_dAqk, b_q_exp, allow_tf32=False) * b_gate_neg
                b_dkt += tl.dot(b_dAkk, b_kb_exp, allow_tf32=False) * b_gate_neg
            else:
                n_rows = BC if IS_ALIGNED else min(BC, T_cur - i_ti)
                for j in tl.range(0, n_rows, loop_unroll_factor=UNROLL):
                    row_j = i_ti + j
                    p_dAqk = dAqk_l + row_j * (H * BT) + i_i64 * BC + o_i64
                    p_dAkk = dAkk_l + row_j * (H * BT) + i_i64 * BC + o_i64
                    b_dAqk = tl.load(p_dAqk).to(tl.float32)
                    b_dAkk = tl.load(p_dAkk).to(tl.float32)
                    b_qj = tl.load(q_l + row_j * (H * K) + o_k64, mask=m_k, other=0.0).to(tl.float32)
                    b_kj = tl.load(k_l + row_j * (H * K) + o_k64, mask=m_k, other=0.0).to(tl.float32)
                    b_bj = tl.load(b_l + row_j * (H * K) + o_k64, mask=m_k, other=0.0).to(tl.float32)
                    b_gkj = tl.load(g_l + row_j * (H * K) + o_k64, mask=m_k, other=0.0).to(tl.float32)
                    m_causal = (o_i[:, None] < j) & m_ik
                    b_gate_delta = tl.where(m_causal, b_gkj[None, :] - b_g, 0.0)
                    b_gate = tl.where(m_causal, exp2(b_gate_delta), 0.0)
                    b_dkt += b_dAqk[:, None] * b_qj[None, :] * b_gate
                    b_dkt += b_dAkk[:, None] * b_kj[None, :] * b_bj[None, :] * b_gate

            p_dk = dk_l + o_c[:, None] * (H * K) + o_k64[None, :]
            p_dk2 = dk2_l + o_c[:, None] * (H * K) + o_k64[None, :]
            p_dg = dg_l + o_c[:, None] * (H * K) + o_k64[None, :]
            p_dg2 = dg2_l + o_c[:, None] * (H * K) + o_k64[None, :]
            b_dg2 += (b_dk2 - b_dkt) * b_k
            b_dg2 += tl.load(p_dg, mask=m_ik, other=0.0).to(tl.float32)
            b_dk2 += b_diag * b_q
            b_dk2 += tl.load(p_dk, mask=m_ik, other=0.0).to(tl.float32)
            b_dk2 += b_dkt
            tl.store(p_dk2, b_dk2.to(p_dk2.dtype.element_ty), mask=m_ik)
            tl.store(p_dg2, b_dg2.to(p_dg2.dtype.element_ty), mask=m_ik)


@triton.jit(do_not_specialize=['tasks'])
def chunk_gdn2_bwd_kernel_dense_npu(
    q, k, g, b, dAqk, dAkk, dq, dk, db, dg, dq2, dk2, db2, dg2, tasks,
    H: tl.constexpr, K: tl.constexpr, BT: tl.constexpr, BK: tl.constexpr,
):
    o_t = tl.arange(0, BT)
    o_k = tl.arange(0, BK)
    for task in tl.range(tl.program_id(0), tasks, tl.num_programs(0)):
        i = tl.cast(task, tl.int64) // (K // BK)
        i_base = (i // H) * BT * H + i % H
        i_lane = (task % (K // BK)) * BK
        i_start = i_base * K + i_lane
        o_x = o_t[:, None] * (H * K) + o_k[None, :]
        o_a = o_t[:, None] * (H * BT) + o_t[None, :]
        b_g = tl.load(g + i_start + o_x).to(tl.float32)
        b_pos = exp2(b_g) * (2.0 ** DENSE_GATE_SHIFT)
        b_neg = exp2(-b_g) * (2.0 ** -DENSE_GATE_SHIFT)
        b_k = tl.load(k + i_start + o_x).to(tl.float32)
        b_b = tl.load(b + i_start + o_x).to(tl.float32)
        b_q = tl.load(q + i_start + o_x).to(tl.float32)
        # only dq and dk depend on the diagonal, which would otherwise round differently in the two dots.
        p_aq = dAqk + i_base * BT
        o_diag = tl.cast(o_t, tl.int64) * (H * BT + 1)
        b_diag = tl.load(p_aq + o_diag).to(tl.float32)[:, None]
        b_aq = tl.load(p_aq + o_a).to(tl.float32)
        b_aq = tl.where(o_t[:, None] > o_t[None, :], b_aq, 0.0)
        b_ak = tl.load(dAkk + i_base * BT + o_a).to(tl.float32)
        b_kg = b_k * b_neg
        b_dq = tl.dot(b_aq, b_kg, allow_tf32=False) * b_pos
        b_dkb = tl.dot(b_ak, b_kg, allow_tf32=False) * b_pos
        b_dq_out = b_dq + b_diag * b_k + tl.load(dq + i_start + o_x)
        tl.store(dq2 + i_start + o_x, b_dq_out.to(dq2.dtype.element_ty))
        tl.store(db2 + i_start + o_x, (b_dkb * b_k + tl.load(db + i_start + o_x)).to(db2.dtype.element_ty))
        b_dkt = tl.dot(tl.trans(b_aq), b_q * b_pos, allow_tf32=False)
        b_dkt = tl.dot(tl.trans(b_ak), b_k * b_b * b_pos, b_dkt, allow_tf32=False) * b_neg
        b_dg = b_q * b_dq + (b_dkb * b_b - b_dkt) * b_k
        tl.store(dg2 + i_start + o_x, b_dg + tl.load(dg + i_start + o_x))
        b_dk_out = b_dkb * b_b + b_diag * b_q + tl.load(dk + i_start + o_x) + b_dkt
        tl.store(dk2 + i_start + o_x, b_dk_out.to(dk2.dtype.element_ty))


@register(chunk_gdn2_bwd_intra, backend=TritonAscendBackend, verifier=chunk_gdn2_bwd_intra_verifier)
@input_guard
def chunk_gdn2_bwd_intra_npu(
    q: torch.Tensor,
    k: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    dAqk: torch.Tensor,
    dAkk: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    db: torch.Tensor,
    dg: torch.Tensor,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 64,
    safe_gate: bool = False,
    lower_bound: float | None = None,
):
    B, T, H, K = k.shape
    BT = chunk_size
    if BT != 64:
        raise ValueError(f'GDN-2 Ascend bwd intra requires chunk_size=64, got {BT}')
    if not 1 <= K <= 256:
        raise ValueError(f'GDN-2 Ascend bwd intra requires 1 <= K <= 256, got K={K}')
    if cu_seqlens is not None and B != 1:
        raise ValueError('GDN-2 Ascend bwd intra requires batch size 1 for packed sequences')
    BC = SUB_CHUNK_SIZE

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    NC = triton.cdiv(BT, BC)
    num_core = get_npu_properties()['num_aicore']
    # keep narrow slabs when widening would leave cores idle.
    wide = cu_seqlens is None and T % BT == 0 and not safe_gate and num_core <= B * H * NT * NC * (K // 64)
    BK = _get_bwd_bk(K, wide=wide)
    NK = triton.cdiv(K, BK)

    dq2 = torch.empty_like(q)
    dk2 = torch.empty_like(k)
    dg2 = torch.empty_like(dg, dtype=torch.float32)
    if can_factor_dense(q, k, g, b, cu_seqlens, safe_gate, dAqk, dAkk):
        db2 = torch.empty_like(b)
        slab = min(64, K)
        chunk_gdn2_bwd_kernel_dense_npu[(num_core,)](
            q, k, g, b, dAqk, dAkk, dq, dk, db, dg, dq2, dk2, db2, dg2, NT * B * H * (K // slab),
            H, K, BT, slab, **ascend_compile_kwargs(),
        )
        return dq2, dk2, db2, dg2
    task_num = NK * NC * NT * B * H
    chunk_gdn2_bwd_kernel_intra_npu[(num_core,)](
        q=q,
        k=k,
        g=g,
        b=b,
        dAqk=dAqk,
        dAkk=dAkk,
        dq=dq,
        dq2=dq2,
        dk=dk,
        dk2=dk2,
        dg=dg,
        dg2=dg2,
        db=db,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        B=B,
        T=T,
        NT_TOTAL=NT,
        task_num=task_num,
        num_core=num_core,
        H=H,
        K=K,
        BT=BT,
        BC=BC,
        BK=BK,
        SAFE_GATE=safe_gate,
        GATE_SHIFT=(-lower_bound if lower_bound is not None else 2.) * RCP_LN2,
        **ascend_compile_kwargs(),
    )
    return dq2, dk2, db, dg2
