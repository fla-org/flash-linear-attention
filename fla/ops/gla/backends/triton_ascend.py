# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""GLA chunk kernels for triton-ascend on Ascend NPU."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from fla.backends import TritonAscendBackend, register
from fla.ops.gla.chunk import (
    chunk_gla_bwd_dA,
    chunk_gla_bwd_dqk_intra,
    chunk_gla_bwd_dqkg,
    chunk_gla_bwd_dv,
    chunk_gla_fwd_intra_gk,
    chunk_gla_fwd_o_gk,
)
from fla.ops.utils import prepare_chunk_indices
from fla.ops.utils.op import exp2
from fla.ops.utils.triton_ascend.addressing import clamp_token_rows
from fla.utils import (
    IS_ASCEND_950PR,
    ascend_compile_kwargs,
    ascend_disable_dynamiccv,
    autotune_cache_kwargs,
    input_guard,
)
from fla.utils.ascend_ub_manager import (
    compute_row_tile_block_size,
    get_npu_properties,
    launch_grid_chunked,
)
from fla.utils.env import TRITON_ASCEND_LEGACY_DYNAMIC_CV

MAX_HEAD_DIM = 512
SUB_CHUNK_SIZE = 16
FWD_O_BV = 128
MAX_BWD_BLOCK_SIZE = 64
FALLBACK_BLOCK_SIZE = 16
SAFETY_MARGIN = 0.80

# disable auto-multi-buffer on inter and K>256 intra-A split/merge launches
GLA_COMPILE_KWARGS = ascend_compile_kwargs()
# legacy DynamicCV compilation stalls on 950PR; newer builds retain compiler defaults.
# https://github.com/triton-lang/triton-ascend/issues/3809
GLA_DQK_INTRA_COMPILE_KWARGS = (
    ascend_disable_dynamiccv() if IS_ASCEND_950PR and TRITON_ASCEND_LEGACY_DYNAMIC_CV else None
)


def _prune_fwd_o_configs(configs, nargs, **kwargs):
    args = {**(nargs or {}), **kwargs}
    K = args['K']
    max_bk = max(32, triton.next_power_of_2(K))
    configs = [config for config in configs if config.kwargs['BK'] <= max_bk]
    if K >= 128:
        configs = [config for config in configs if config.kwargs['BK'] >= 64]
    return configs


def verify_head_dims(K: int, V: int | None = None) -> tuple[bool, str | None]:
    if K > MAX_HEAD_DIM:
        return False, f'NPU GLA supports K<={MAX_HEAD_DIM}, got K={K}'
    if V is not None and V > MAX_HEAD_DIM:
        return False, f'NPU GLA supports V<={MAX_HEAD_DIM}, got V={V}'
    return True, None


def get_fwd_bk(K: int) -> int:
    return compute_row_tile_block_size(
        row_dim=SUB_CHUNK_SIZE,
        fixed_dim=K,
        memory_multiplier=6.0,
        tiling_row=False,
        safety_margin=SAFETY_MARGIN,
        fallback=FALLBACK_BLOCK_SIZE,
        min_block=16,
        max_block=min(64, max(16, triton.next_power_of_2(K))),
    )


def get_bwd_bk(K: int) -> int:
    return compute_row_tile_block_size(
        row_dim=SUB_CHUNK_SIZE,
        fixed_dim=K,
        memory_multiplier=8.0,
        tiling_row=False,
        safety_margin=SAFETY_MARGIN,
        fallback=FALLBACK_BLOCK_SIZE,
        min_block=16,
        max_block=min(MAX_BWD_BLOCK_SIZE, max(16, triton.next_power_of_2(K))),
    )


def get_bwd_bv(V: int) -> int:
    return compute_row_tile_block_size(
        row_dim=64,
        fixed_dim=V,
        memory_multiplier=8.0,
        tiling_row=False,
        safety_margin=SAFETY_MARGIN,
        fallback=FALLBACK_BLOCK_SIZE,
        min_block=16,
        max_block=min(MAX_BWD_BLOCK_SIZE, max(16, triton.next_power_of_2(V))),
    )


@triton.heuristics({'IS_VARLEN': lambda args: args['cu_seqlens'] is not None})
@triton.jit(do_not_specialize=['T', 'NT_OFFSET', 'NC_OFFSET', 'BH_OFFSET'])
def chunk_gla_fwd_A_kernel_intra_sub_inter_npu(
    q, k, g, A, cu_seqlens, chunk_indices, scale, T,
    H: tl.constexpr, K: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr, BK: tl.constexpr, NC: tl.constexpr,
    IS_VARLEN: tl.constexpr, NT_OFFSET, NC_OFFSET, BH_OFFSET,
):
    i_t = tl.program_id(0).to(tl.int64) + NT_OFFSET
    i_c = tl.program_id(1) + NC_OFFSET
    i_bh = tl.program_id(2).to(tl.int64) + BH_OFFSET
    i_b, i_h = i_bh // H, i_bh % H
    i_i, i_j = i_c // NC, i_c % NC
    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos = tl.cast(i_b, tl.int64) * T
        eos = bos + T

    if i_t * BT + i_i * BC >= T:
        return
    if i_i <= i_j:
        return

    b_A = tl.zeros([BC, BC], dtype=tl.float32)
    o_i = i_t * BT + i_i * BC + tl.arange(0, BC)
    o_j = i_t * BT + i_j * BC + tl.arange(0, BC)
    m_i = o_i < T
    m_j = o_j < T
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        m_qk = m_i[:, None] & m_k[None, :]
        m_kj = m_k[:, None] & m_j[None, :]

        p_q = q + (bos * H + i_h) * K + o_i[:, None] * (H * K) + o_k[None, :]
        p_g = g + (bos * H + i_h) * K + o_i[:, None] * (H * K) + o_k[None, :]
        p_k = k + (bos * H + i_h) * K + o_k[:, None] + o_j[None, :] * (H * K)
        p_gk = g + (bos * H + i_h) * K + o_k[:, None] + o_j[None, :] * (H * K)
        p_gn = g + (bos + i_t * BT + i_i * BC) * H * K + i_h * K + o_k

        b_gn = tl.load(p_gn, mask=m_k, other=0).to(tl.float32)
        b_q = tl.load(p_q, mask=m_qk, other=0.0).to(tl.float32)
        b_g = tl.load(p_g, mask=m_qk, other=0.0).to(tl.float32)
        # keep padded feature lanes zero after gate scaling.
        b_qg = tl.where(m_qk, b_q * exp2(b_g - b_gn[None, :]) * scale, 0.)
        b_k = tl.load(p_k, mask=m_kj, other=0.0).to(tl.float32)
        b_gk = tl.load(p_gk, mask=m_kj, other=0.0).to(tl.float32)
        b_kg = tl.where(m_kj, b_k * exp2(b_gn[:, None] - b_gk), 0.)
        b_A = tl.dot(b_qg, b_kg, b_A, allow_tf32=False)

    o_jA = i_j * BC + tl.arange(0, BC)
    m_A = m_i[:, None] & (o_jA[None, :] < BT)
    p_A = A + (bos * H + i_h) * BT + o_i[:, None] * (H * BT) + o_jA[None, :]
    tl.store(p_A, b_A.to(A.dtype.element_ty), mask=m_A)


@triton.heuristics({'IS_VARLEN': lambda args: args['cu_seqlens'] is not None})
@triton.jit(do_not_specialize=['T', 'NT_OFFSET', 'NC_OFFSET', 'BH_OFFSET'])
def chunk_gla_fwd_A_kernel_intra_sub_intra_npu(
    q, k, g, A, cu_seqlens, chunk_indices, scale, T,
    H: tl.constexpr, K: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr, BK: tl.constexpr,
    IS_VARLEN: tl.constexpr, NT_OFFSET, NC_OFFSET, BH_OFFSET,
):
    i_t = tl.program_id(0).to(tl.int64) + NT_OFFSET
    i_i = tl.program_id(1) + NC_OFFSET
    i_bh = tl.program_id(2).to(tl.int64) + BH_OFFSET
    i_b, i_h = i_bh // H, i_bh % H
    i_j = i_i
    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos = tl.cast(i_b, tl.int64) * T
        eos = bos + T

    if i_t * BT + i_i * BC >= T:
        return

    o_i = tl.arange(0, BC)
    o_k = tl.arange(0, BK)
    o_A = (i_t * BT + i_i * BC + tl.arange(0, BC)) * H * BT + i_j * BC
    m_k = o_k < K
    m_A = (i_t * BT + i_i * BC + tl.arange(0, BC)) < T

    p_q_base = q + (bos * H + i_h) * K
    p_k_base = k + (bos * H + i_h) * K
    p_g_base = g + (bos * H + i_h) * K
    p_A_base = A + (bos * H + i_h) * BT

    o_c = i_t * BT + i_i * BC + tl.arange(0, BC)
    m_qk = m_A[:, None] & m_k[None, :]
    b_q = tl.load(p_q_base + o_c[:, None] * (H * K) + o_k[None, :], mask=m_qk, other=0.0).to(tl.float32)
    b_g = tl.load(p_g_base + o_c[:, None] * (H * K) + o_k[None, :], mask=m_qk, other=0.0).to(tl.float32)

    # intra diagonal: fixed tl.static_range(BC) with a per-j active mask
    max_j = min(BC, T - i_t * BT - i_i * BC)
    for j in tl.static_range(BC):
        active = j < max_j
        b_k = tl.load(p_k_base + (i_t * BT + i_j * BC + j) * H * K + o_k, mask=m_k & active, other=0).to(tl.float32)
        b_gk = tl.load(p_g_base + (i_t * BT + i_j * BC + j) * H * K + o_k, mask=m_k & active, other=0).to(tl.float32)
        b_Aj = tl.sum(b_q * b_k[None, :] * exp2(b_g - b_gk[None, :]), 1) * scale
        tl.store(p_A_base + o_A + j, b_Aj, mask=m_A & active)

    tl.debug_barrier()
    # zero entries above the causal diagonal in the BC×BC block
    b_zero = tl.zeros([BC, BC], dtype=tl.float32)
    tl.store(p_A_base + o_A[:, None] + o_i, b_zero, mask=m_A[:, None] & (o_i[:, None] < o_i))


@triton.heuristics({'IS_VARLEN': lambda args: args['cu_seqlens'] is not None})
@triton.jit(do_not_specialize=['T', 'NK_OFFSET', 'NTNC_OFFSET', 'BH_OFFSET'])
def chunk_gla_fwd_A_kernel_intra_sub_intra_split_npu(
    q, k, g, A, cu_seqlens, chunk_indices, scale, T,
    B: tl.constexpr, H: tl.constexpr, K: tl.constexpr,
    BT: tl.constexpr, BC: tl.constexpr, BK: tl.constexpr, NC: tl.constexpr,
    IS_VARLEN: tl.constexpr, NK_OFFSET, NTNC_OFFSET, BH_OFFSET,
):
    i_k = tl.program_id(0) + NK_OFFSET
    i_tc = tl.program_id(1) + NTNC_OFFSET
    i_bh = tl.program_id(2).to(tl.int64) + BH_OFFSET
    i_b, i_h = i_bh // H, i_bh % H
    i_t, i_i = (i_tc // NC).to(tl.int64), i_tc % NC
    i_j = i_i
    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        total_tokens = T
        T = eos - bos
    else:
        bos = tl.cast(i_b, tl.int64) * T
        eos = bos + T
        total_tokens = B * T

    if i_t * BT + i_i * BC >= T:
        return

    o_i = tl.arange(0, BC)
    o_k = i_k * BK + tl.arange(0, BK)
    o_A = (i_t * BT + i_i * BC + tl.arange(0, BC)) * H * BC
    m_k = o_k < K
    m_A = (i_t * BT + i_i * BC + tl.arange(0, BC)) < T

    p_q_base = q + (bos * H + i_h) * K
    p_k_base = k + (bos * H + i_h) * K
    p_g_base = g + (bos * H + i_h) * K
    p_A_base = A + ((i_k * total_tokens + bos) * H + i_h) * BC

    o_c = i_t * BT + i_i * BC + tl.arange(0, BC)
    m_qk = m_A[:, None] & m_k[None, :]
    b_q = tl.load(p_q_base + o_c[:, None] * (H * K) + o_k[None, :], mask=m_qk, other=0.0).to(tl.float32)
    b_g = tl.load(p_g_base + o_c[:, None] * (H * K) + o_k[None, :], mask=m_qk, other=0.0).to(tl.float32)

    max_j = min(BC, T - i_t * BT - i_i * BC)
    for j in tl.static_range(BC):
        active = j < max_j
        b_k = tl.load(p_k_base + (i_t * BT + i_j * BC + j) * H * K + o_k, mask=m_k & active, other=0).to(tl.float32)
        b_gk = tl.load(p_g_base + (i_t * BT + i_j * BC + j) * H * K + o_k, mask=m_k & active, other=0).to(tl.float32)
        b_Aj = tl.sum(b_q * b_k[None, :] * exp2(b_g - b_gk[None, :]), 1) * scale
        tl.store(p_A_base + o_A + j, b_Aj, mask=m_A & active)

    tl.debug_barrier()
    b_zero = tl.zeros([BC, BC], dtype=tl.float32)
    tl.store(p_A_base + o_A[:, None] + o_i, b_zero, mask=m_A[:, None] & (o_i[:, None] < o_i))


@triton.heuristics({'IS_VARLEN': lambda args: args['cu_seqlens'] is not None})
@triton.jit(do_not_specialize=['T', 'NT_OFFSET', 'NC_OFFSET', 'BH_OFFSET'])
def chunk_gla_fwd_A_kernel_intra_sub_intra_merge_npu(
    A, A2, cu_seqlens, chunk_indices, T,
    B: tl.constexpr, H: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr, NK: tl.constexpr,
    IS_VARLEN: tl.constexpr, NT_OFFSET, NC_OFFSET, BH_OFFSET,
):
    i_t = tl.program_id(0).to(tl.int64) + NT_OFFSET
    i_c = tl.program_id(1) + NC_OFFSET
    i_bh = tl.program_id(2).to(tl.int64) + BH_OFFSET
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        total_tokens = T
        T = eos - bos
    else:
        bos = tl.cast(i_b, tl.int64) * T
        eos = bos + T
        total_tokens = B * T

    if i_t * BT + i_c * BC >= T:
        return

    b_A = tl.zeros([BC, BC], dtype=tl.float32)
    o_c = i_t * BT + i_c * BC + tl.arange(0, BC)
    o_i = tl.arange(0, BC)
    m_c = o_c < T
    m_A = m_c[:, None] & (o_i[None, :] < BC)
    m_A2 = m_c[:, None] & ((i_c * BC + o_i)[None, :] < BT)
    for i_k in range(0, NK):
        p_A = A + (i_k * total_tokens + bos) * H * BC + i_h * BC + o_c[:, None] * (H * BC) + o_i[None, :]
        b_A += tl.load(p_A, mask=m_A, other=0.0).to(tl.float32)
    p_A2 = A2 + (bos * H + i_h) * BT + o_c[:, None] * (H * BT) + (i_c * BC + o_i)[None, :]
    tl.store(p_A2, b_A.to(A2.dtype.element_ty), mask=m_A2)


@triton.autotune(
    configs=[
        triton.Config({'BK': 128}),
        triton.Config({'BK': 64}),
        triton.Config({'BK': 32}),
    ],
    key=['H', 'HV', 'K', 'V', 'IS_VARLEN', 'STATE_V_FIRST'],
    prune_configs_by={'early_config_prune': _prune_fwd_o_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T', 'total_chunks', 'task_num', 'num_core'])
def chunk_gla_fwd_kernel_o_npu(
    q, v, g, h, o, A, cu_seqlens, chunk_indices, scale, T,
    H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    BT: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr,
    total_chunks, task_num, num_core,
    STATE_V_FIRST: tl.constexpr, IS_VARLEN: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    core_id = tl.program_id(0)
    total_chunks_i64 = total_chunks.to(tl.int64)
    h_t_step = total_chunks_i64 * HV
    for task_id in tl.range(core_id, task_num, num_core):
        i_v = (task_id // h_t_step).to(tl.int32)
        remainder = task_id % h_t_step
        i_hv = (remainder // total_chunks_i64).to(tl.int32)
        global_t = (remainder % total_chunks_i64).to(tl.int32)
        i_h = i_hv // (HV // H)
        T_cur = T

        is_valid = True
        if IS_VARLEN:
            i_n = tl.load(chunk_indices + global_t * 2).to(tl.int32)
            i_t = tl.load(chunk_indices + global_t * 2 + 1).to(tl.int32)
            if USE_GRAPH:
                # graph padding uses [-1, 0]; exclude it before sequence-dependent memory accesses.
                is_valid = i_n >= 0
        # skip only this task: returning would drop later valid tasks assigned to this core.
        if is_valid:
            if IS_VARLEN:
                bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
                T_cur = (eos - bos).to(tl.int32)
                i_tg = global_t.to(tl.int64)
            else:
                NT = tl.cdiv(T, BT)
                i_b = global_t // NT
                i_t = (global_t % NT).to(tl.int32)
                bos = tl.cast(i_b, tl.int64) * T
                i_tg = global_t.to(tl.int64)

            p_q_base = q + (bos * H + i_h) * K
            p_g_base = g + (bos * HV + i_hv) * K
            p_v_base = v + (bos * HV + i_hv) * V
            p_o_base = o + (bos * HV + i_hv) * V
            p_h_base = h + (i_tg * HV + i_hv) * K * V
            p_A_base = A + (bos * HV + i_hv) * BT

            o_t = i_t * BT + tl.arange(0, BT)
            o_bt = tl.arange(0, BT)
            o_v = i_v * BV + tl.arange(0, BV)
            m_v = o_v < V
            m_t = o_t < T_cur
            b_o = tl.zeros([BT, BV], dtype=tl.float32)
            for i_k in range(tl.cdiv(K, BK)):
                o_k = i_k * BK + tl.arange(0, BK)
                m_k = o_k < K
                m_tk = m_t[:, None] & m_k[None, :]
                b_q = tl.load(
                    p_q_base + o_t[:, None] * (H * K) + o_k[None, :],
                    mask=m_tk,
                    other=0.0,
                )
                b_g = tl.load(
                    p_g_base + o_t[:, None] * (HV * K) + o_k[None, :],
                    mask=m_tk,
                    other=0.0,
                ).to(tl.float32)
                if STATE_V_FIRST:
                    m_vk = (o_v[:, None] < V) & m_k[None, :]
                    b_h = tl.load(
                        p_h_base + o_v[:, None] * K + o_k[None, :],
                        mask=m_vk,
                        other=0.0,
                    )
                else:
                    m_kv = m_k[:, None] & (o_v[None, :] < V)
                    b_h = tl.load(
                        p_h_base + o_k[:, None] * V + o_v[None, :],
                        mask=m_kv,
                        other=0.0,
                    )
                # fold scale into the operand: an elementwise op on the accumulator
                # between the two dots forces a fixpipe round-trip through UB
                b_qg = (b_q * exp2(b_g) * scale).to(b_q.dtype)
                if STATE_V_FIRST:
                    b_o = tl.dot(b_qg, tl.trans(b_h).to(b_qg.dtype), b_o)
                else:
                    b_o = tl.dot(b_qg, b_h.to(b_qg.dtype), b_o)

            m_tv = m_t[:, None] & m_v[None, :]
            b_A = tl.load(
                p_A_base + o_t[:, None] * (HV * BT) + o_bt[None, :],
                mask=m_t[:, None] & (o_bt[None, :] < T_cur),
                other=0.0,
            )
            m_s = o_bt[:, None] >= o_bt[None, :]
            b_A = tl.where(m_s & (m_t[:, None] & m_t[None, :]), b_A, 0.0)
            b_v = tl.load(
                p_v_base + o_t[:, None] * (HV * V) + o_v[None, :],
                mask=m_tv,
                other=0.0,
            )
            b_o = tl.dot(b_A.to(b_v.dtype), b_v, b_o)
            tl.store(
                p_o_base + o_t[:, None] * (HV * V) + o_v[None, :],
                b_o.to(o.dtype.element_ty),
                mask=m_tv,
            )


@triton.heuristics({'IS_VARLEN': lambda args: args['cu_seqlens'] is not None})
@triton.jit(do_not_specialize=['T', 'A_OFFSET', 'NT_OFFSET', 'BH_OFFSET'])
def chunk_gla_bwd_kernel_intra_npu(
    q, k, g, dA, dq, dk, cu_seqlens, chunk_indices, T,
    H: tl.constexpr, K: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr, BK: tl.constexpr, NC: tl.constexpr,
    IS_VARLEN: tl.constexpr, A_OFFSET, NT_OFFSET, BH_OFFSET,
):
    i_kc = tl.program_id(0) + A_OFFSET
    i_t = tl.program_id(1).to(tl.int64) + NT_OFFSET
    i_bh = tl.program_id(2).to(tl.int64) + BH_OFFSET
    i_b, i_h = i_bh // H, i_bh % H
    i_k, i_i = i_kc // NC, i_kc % NC
    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    else:
        bos = tl.cast(i_b, tl.int64) * T
        eos = bos + T
    T = eos - bos
    if i_t * BT + i_i * BC >= T:
        return

    o_k = i_k * BK + tl.arange(0, BK)
    m_k = o_k < K
    o_c = i_t * BT + i_i * BC + tl.arange(0, BC)
    m_c = o_c < T
    m_ck = m_c[:, None] & m_k[None, :]
    b_g = tl.load(g + (bos * H + i_h) * K + o_c[:, None] * (H * K) + o_k[None, :], mask=m_ck, other=0.0).to(tl.float32)

    b_dq = tl.zeros([BC, BK], dtype=tl.float32)
    if i_i > 0:
        p_gn = g + (bos + i_t * BT + i_i * BC) * H * K + i_h * K + o_k
        b_gn = tl.load(p_gn, mask=m_k, other=0).to(tl.float32)
        for i_j in range(0, i_i):
            o_j = i_t * BT + i_j * BC + tl.arange(0, BC)
            o_jA = i_j * BC + tl.arange(0, BC)
            m_jk = (o_j[:, None] < T) & m_k[None, :]
            m_da = m_c[:, None] & (o_jA[None, :] < BT)
            b_k = tl.load(k + (bos * H + i_h) * K + o_j[:, None] * (H * K) + o_k[None, :], mask=m_jk, other=0.0).to(tl.float32)
            b_gk = tl.load(
                g + (bos * H + i_h) * K + o_j[:, None] * (H * K) + o_k[None, :],
                mask=m_jk,
                other=0.0,
            ).to(tl.float32)
            b_kg = b_k * exp2(b_gn[None, :] - b_gk)
            b_dA = tl.load(
                dA + (bos * H + i_h) * BT + o_c[:, None] * (H * BT) + o_jA[None, :],
                mask=m_da,
                other=0.0,
            ).to(tl.float32)
            b_dq = tl.dot(b_dA, b_kg, b_dq, allow_tf32=False)
        b_dq *= exp2(b_g - b_gn[None, :])

    o_i = tl.arange(0, BC)
    m_dA = (i_t * BT + i_i * BC + tl.arange(0, BC)) < T
    o_dA = bos * H * BT + (i_t * BT + i_i * BC + tl.arange(0, BC)) * H * BT + i_h * BT + i_i * BC
    max_j = min(BC, T - i_t * BT - i_i * BC)
    for j in tl.static_range(BC):
        active = j < max_j
        b_dAj = tl.load(dA + o_dA + j, mask=m_dA & active, other=0).to(tl.float32)
        b_kj = tl.load(k + (bos + i_t * BT + i_i * BC + j) * H * K + i_h * K + o_k, mask=m_k & active, other=0).to(tl.float32)
        b_gkj = tl.load(g + (bos + i_t * BT + i_i * BC + j) * H * K + i_h * K + o_k, mask=m_k & active, other=0).to(tl.float32)
        m_i = o_i[:, None] >= j
        b_dq += tl.where(m_i & active, b_dAj[:, None] * b_kj[None, :] * exp2(b_g - b_gkj[None, :]), 0.)

    tl.store(dq + (bos * H + i_h) * K + o_c[:, None] * (H * K) + o_k[None, :], b_dq.to(dq.dtype.element_ty), mask=m_ck)

    tl.debug_barrier()
    b_dk = tl.zeros([BC, BK], dtype=tl.float32)
    NC_eff = min(NC, tl.cdiv(T - i_t * BT, BC))
    if i_i < NC_eff - 1:
        p_gn2 = g + (bos + min(i_t * BT + i_i * BC + BC, T) - 1) * H * K + i_h * K + o_k
        b_gn2 = tl.load(p_gn2, mask=m_k, other=0).to(tl.float32)
        for i_j in range(i_i + 1, NC_eff):
            o_j = i_t * BT + i_j * BC + o_i
            o_iA = i_i * BC + tl.arange(0, BC)
            m_j = o_j < T
            m_jk = m_j[:, None] & m_k[None, :]
            m_da = (o_iA[:, None] < BT) & m_j[None, :]
            b_q = tl.load(q + (bos * H + i_h) * K + o_j[:, None] * (H * K) + o_k[None, :], mask=m_jk, other=0.0).to(tl.float32)
            b_gq = tl.load(
                g + (bos * H + i_h) * K + o_j[:, None] * (H * K) + o_k[None, :],
                mask=m_jk,
                other=0.0,
            ).to(tl.float32)
            b_qg = b_q * tl.where(m_j[:, None], exp2(b_gq - b_gn2[None, :]), 0)
            b_dA = tl.load(
                dA + (bos * H + i_h) * BT + o_iA[:, None] + o_j[None, :] * (H * BT),
                mask=m_da,
                other=0.0,
            ).to(tl.float32)
            b_dk = tl.dot(b_dA, b_qg, b_dk, allow_tf32=False)
        b_dk *= exp2(b_gn2[None, :] - b_g)

    o_dA2 = bos * H * BT + (i_t * BT + i_i * BC) * H * BT + i_h * BT + i_i * BC + tl.arange(0, BC)
    for j in tl.static_range(BC):
        active = j < max_j
        b_dAj = tl.load(dA + o_dA2 + j * H * BT, mask=active, other=0).to(tl.float32)
        b_qj = tl.load(q + (bos + i_t * BT + i_i * BC + j) * H * K + i_h * K + o_k, mask=m_k & active, other=0).to(tl.float32)
        b_gqj = tl.load(g + (bos + i_t * BT + i_i * BC + j) * H * K + i_h * K + o_k, mask=m_k & active, other=0).to(tl.float32)
        m_i = o_i[:, None] <= j
        b_dk += tl.where(m_i & active, b_dAj[:, None] * b_qj[None, :] * exp2(b_gqj[None, :] - b_g), 0.)

    tl.store(dk + (bos * H + i_h) * K + o_c[:, None] * (H * K) + o_k[None, :], b_dk.to(dk.dtype.element_ty), mask=m_ck)


@triton.heuristics({'IS_VARLEN': lambda args: args['cu_seqlens'] is not None})
@triton.jit(do_not_specialize=['T', 'NT_OFFSET', 'BH_OFFSET'])
def chunk_gla_bwd_kernel_dA_npu(
    v, do, dA, cu_seqlens, chunk_indices, scale, T,
    H: tl.constexpr, V: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr,
    IS_VARLEN: tl.constexpr, NT_OFFSET, BH_OFFSET,
):
    i_t = tl.program_id(0).to(tl.int64) + NT_OFFSET
    i_bh = tl.program_id(1).to(tl.int64) + BH_OFFSET
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    else:
        bos = tl.cast(i_b, tl.int64) * T
        eos = bos + T
    T = eos - bos

    if i_t * BT >= T:
        return

    b_dA = tl.zeros([BT, BT], dtype=tl.float32)
    o_t = i_t * BT + tl.arange(0, BT)
    o_i = tl.arange(0, BT)
    m_t = o_t < T
    m_A = m_t[:, None] & (o_i[None, :] < BT)
    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V
        m_tv = m_t[:, None] & m_v[None, :]
        m_vt = m_v[:, None] & m_t[None, :]
        b_do = tl.load(do + (bos * H + i_h) * V + o_t[:, None] * (H * V) + o_v[None, :], mask=m_tv, other=0.0).to(tl.float32)
        b_v = tl.load(v + (bos * H + i_h) * V + o_v[:, None] + o_t[None, :] * (H * V), mask=m_vt, other=0.0).to(tl.float32)
        b_dA = tl.dot(b_do, b_v, b_dA, allow_tf32=False)

    m_s = tl.arange(0, BT)[:, None] >= tl.arange(0, BT)[None, :]
    b_dA = tl.where(m_s, b_dA * scale, 0.)
    p_dA = dA + (bos * H + i_h) * BT + o_t[:, None] * (H * BT) + o_i[None, :]
    tl.store(p_dA, b_dA.to(p_dA.dtype.element_ty), mask=m_A)


@triton.heuristics({'IS_VARLEN': lambda args: args['cu_seqlens'] is not None})
@triton.jit(do_not_specialize=['T', 'A_OFFSET', 'NT_OFFSET', 'BH_OFFSET'])
def chunk_gla_bwd_kernel_dv_npu(
    k, g, A, do, dh, dv, cu_seqlens, chunk_indices, T,
    H: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    BT: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr,
    IS_VARLEN: tl.constexpr, STATE_V_FIRST: tl.constexpr,
    A_OFFSET, NT_OFFSET, BH_OFFSET,
):
    i_v = tl.program_id(0) + A_OFFSET
    i_t = tl.program_id(1).to(tl.int64) + NT_OFFSET
    i_bh = tl.program_id(2).to(tl.int64) + BH_OFFSET
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_tg = i_t
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        NT = tl.cdiv(T, BT)
        i_tg = tl.cast(i_b, tl.int64) * NT + i_t
        bos = tl.cast(i_b, tl.int64) * T
        eos = bos + T

    if i_t * BT >= T:
        return

    o_t = i_t * BT + tl.arange(0, BT)
    o_v = i_v * BV + tl.arange(0, BV)
    o_i = tl.arange(0, BT)
    m_t = o_t < T
    m_v = o_v < V
    m_A = (o_i[:, None] < BT) & m_t[None, :]
    m_tv = m_t[:, None] & m_v[None, :]
    o_load_t = clamp_token_rows(o_t, T)
    b_A = tl.load(A + (bos * H + i_h) * BT + o_i[:, None] + o_load_t[None, :] * (H * BT), mask=m_A, other=0.0).to(tl.float32)
    b_do = tl.load(do + (bos * H + i_h) * V + o_load_t[:, None] * (H * V) + o_v[None, :], mask=m_tv, other=0.0).to(tl.float32)
    b_A = tl.where(tl.arange(0, BT)[:, None] <= tl.arange(0, BT)[None, :], b_A, 0.)
    b_dv = tl.dot(b_A, b_do, allow_tf32=False)

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        m_tk = m_t[:, None] & m_k[None, :]
        m_kvd = m_k[:, None] & m_v[None, :]
        b_k = tl.load(k + (bos * H + i_h) * K + o_load_t[:, None] * (H * K) +
                      o_k[None, :], mask=m_tk, other=0.0).to(tl.float32)
        b_gk = tl.load(g + (bos * H + i_h) * K + o_load_t[:, None] *
                       (H * K) + o_k[None, :], mask=m_tk, other=0.0).to(tl.float32)
        b_gn = tl.load(g + (bos + min(i_t * BT + BT, T) - 1) * H * K + i_h * K + o_k, mask=m_k, other=0).to(tl.float32)
        if STATE_V_FIRST:
            b_dh = tl.load(
                dh + (i_tg * H + i_h) * K * V + o_k[:, None] + o_v[None, :] * K,
                mask=m_kvd,
                other=0.0,
            ).to(tl.float32)
        else:
            b_dh = tl.load(
                dh + (i_tg * H + i_h) * K * V + o_k[:, None] * V + o_v[None, :],
                mask=m_kvd,
                other=0.0,
            ).to(tl.float32)
        b_k = b_k * exp2(b_gn[None, :] - b_gk)
        b_dv = tl.dot(b_k, b_dh, b_dv, allow_tf32=False)

    tl.store(dv + (bos * H + i_h) * V + o_t[:, None] * (H * V) + o_v[None, :], b_dv.to(dv.dtype.element_ty), mask=m_tv)


@triton.heuristics({'IS_VARLEN': lambda args: args['cu_seqlens'] is not None})
@triton.jit(do_not_specialize=['T', 'A_OFFSET', 'NT_OFFSET', 'BH_OFFSET'])
def chunk_gla_bwd_kernel_inter_npu(
    q, k, v, g, h, do, dh, dq, dk, dq2, dk2, dg,
    cu_seqlens, chunk_indices, scale, T,
    H: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    BT: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr,
    IS_VARLEN: tl.constexpr, STATE_V_FIRST: tl.constexpr,
    A_OFFSET, NT_OFFSET, BH_OFFSET,
):
    i_k = tl.program_id(0) + A_OFFSET
    i_t = tl.program_id(1).to(tl.int64) + NT_OFFSET
    i_bh = tl.program_id(2).to(tl.int64) + BH_OFFSET
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_tg = i_t
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        NT = tl.cdiv(T, BT)
        i_tg = tl.cast(i_b, tl.int64) * NT + i_t
        bos = tl.cast(i_b, tl.int64) * T
        eos = bos + T

    if i_t * BT >= T:
        return

    o_k = i_k * BK + tl.arange(0, BK)
    m_k = o_k < K
    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    m_tk = m_t[:, None] & m_k[None, :]
    o_load_t = clamp_token_rows(o_t, T)

    p_q_base = q + (bos * H + i_h) * K
    p_k_base = k + (bos * H + i_h) * K
    p_v_base = v + (bos * H + i_h) * V
    p_g_base = g + (bos * H + i_h) * K
    p_h_base = h + (i_tg * H + i_h) * K * V
    p_do_base = do + (bos * H + i_h) * V
    p_dh_base = dh + (i_tg * H + i_h) * K * V
    p_dq_base = dq + (bos * H + i_h) * K
    p_dk_base = dk + (bos * H + i_h) * K
    p_dq2_base = dq2 + (bos * H + i_h) * K
    p_dk2_base = dk2 + (bos * H + i_h) * K
    p_dg_base = dg + (bos * H + i_h) * K

    b_gk = tl.load(p_g_base + o_load_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0).to(tl.float32)
    b_gn = tl.load(p_g_base + (min(T, i_t * BT + BT) - 1) * H * K + o_k, mask=m_k, other=0).to(tl.float32)
    b_dq = tl.zeros([BT, BK], dtype=tl.float32)
    b_dk = tl.zeros([BT, BK], dtype=tl.float32)
    b_dgk = tl.zeros([BK], dtype=tl.float32)

    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V
        m_tv = m_t[:, None] & m_v[None, :]
        m_vk = m_v[:, None] & m_k[None, :]
        b_v = tl.load(p_v_base + o_load_t[:, None] * (H * V) + o_v[None, :], mask=m_tv, other=0.0).to(tl.float32)
        b_do = tl.load(p_do_base + o_load_t[:, None] * (H * V) + o_v[None, :], mask=m_tv, other=0.0).to(tl.float32)
        if STATE_V_FIRST:
            b_h = tl.load(p_h_base + o_v[:, None] * K + o_k[None, :], mask=m_vk, other=0.0).to(tl.float32)
            b_dh = tl.load(p_dh_base + o_v[:, None] * K + o_k[None, :], mask=m_vk, other=0.0).to(tl.float32)
        else:
            b_h = tl.load(p_h_base + o_v[:, None] + o_k[None, :] * V, mask=m_vk, other=0.0).to(tl.float32)
            b_dh = tl.load(p_dh_base + o_v[:, None] + o_k[None, :] * V, mask=m_vk, other=0.0).to(tl.float32)
        # Ascend's transposed DMA padding can otherwise enter the gate reduction.
        b_dgk += tl.sum(tl.where(m_vk, b_h * b_dh, 0.), axis=0)
        b_dq = tl.dot(b_do, b_h, b_dq, allow_tf32=False)
        b_dk = tl.dot(b_v, b_dh, b_dk, allow_tf32=False)

    b_dgk *= exp2(b_gn)
    b_dq *= scale
    b_dq = b_dq * exp2(b_gk)
    b_dk = b_dk * exp2(b_gn[None, :] - b_gk)
    b_q = tl.load(p_q_base + o_load_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0).to(tl.float32)
    b_k = tl.load(p_k_base + o_load_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0).to(tl.float32)
    b_dgk += tl.sum(tl.where(m_tk, b_dk * b_k, 0.), axis=0)
    b_dq += tl.load(p_dq_base + o_load_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0).to(tl.float32)
    b_dk += tl.load(p_dk_base + o_load_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0).to(tl.float32)
    b_dg = tl.where(m_tk, b_q * b_dq - b_k * b_dk, 0.)
    b_dg = b_dg - tl.cumsum(b_dg, axis=0) + tl.sum(b_dg, axis=0)[None, :] + b_dgk[None, :]
    tl.store(p_dq2_base + o_t[:, None] * (H * K) + o_k[None, :], b_dq.to(dq2.dtype.element_ty), mask=m_tk)
    tl.store(p_dk2_base + o_t[:, None] * (H * K) + o_k[None, :], b_dk.to(dk2.dtype.element_ty), mask=m_tk)
    tl.store(p_dg_base + o_t[:, None] * (H * K) + o_k[None, :], b_dg.to(dg.dtype.element_ty), mask=m_tk)


def chunk_gla_fwd_intra_gk_verifier(q, k, *args, **kwargs):
    return verify_head_dims(K=k.shape[-1])


@register(chunk_gla_fwd_intra_gk, backend=TritonAscendBackend, verifier=chunk_gla_fwd_intra_gk_verifier)
@input_guard
def chunk_gla_fwd_intra_gk_npu(
    q: torch.Tensor,
    k: torch.Tensor,
    g: torch.Tensor,
    scale: float,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
):
    B, T, H, K = k.shape
    BT = chunk_size

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens=cu_seqlens, chunk_size=chunk_size)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    BC = min(SUB_CHUNK_SIZE, BT)
    NC = triton.cdiv(BT, BC)
    BK_inter = get_fwd_bk(K=K)

    A = q.new_zeros(B, T, H, BT, dtype=torch.float)
    kernel_kwargs = dict(
        q=q,
        k=k,
        g=g,
        A=A,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        T=T,
        H=H,
        K=K,
        BT=BT,
        BC=BC,
        NT_OFFSET=0,
        NC_OFFSET=0,
        BH_OFFSET=0,
    )
    launch_grid_chunked(
        kernel=chunk_gla_fwd_A_kernel_intra_sub_inter_npu,
        grid=(NT, NC * NC, B * H),
        offset_keys=('NT_OFFSET', 'NC_OFFSET', 'BH_OFFSET'),
        kernel_kwargs={**kernel_kwargs, 'BK': BK_inter, 'NC': NC},
    )
    if K <= 256:
        BK_diag = max(triton.next_power_of_2(K), 16)
        launch_grid_chunked(
            kernel=chunk_gla_fwd_A_kernel_intra_sub_intra_npu,
            grid=(NT, NC, B * H),
            offset_keys=('NT_OFFSET', 'NC_OFFSET', 'BH_OFFSET'),
            kernel_kwargs={**kernel_kwargs, 'BK': BK_diag},
        )
    else:
        BK = min(128, triton.next_power_of_2(K))
        NK = triton.cdiv(K, BK)
        A_intra = q.new_zeros(NK, B, T, H, BC, dtype=torch.float)
        split_kwargs = dict(
            q=q,
            k=k,
            g=g,
            A=A_intra,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            scale=scale,
            T=T,
            B=B,
            H=H,
            K=K,
            BT=BT,
            BC=BC,
            BK=BK,
            NC=NC,
            NK_OFFSET=0,
            NTNC_OFFSET=0,
            BH_OFFSET=0,
        )
        launch_grid_chunked(
            kernel=chunk_gla_fwd_A_kernel_intra_sub_intra_split_npu,
            grid=(NK, NT * NC, B * H),
            offset_keys=('NK_OFFSET', 'NTNC_OFFSET', 'BH_OFFSET'),
            kernel_kwargs=split_kwargs,
            quanta=(1, NC, 1),
            compile_kwargs=GLA_COMPILE_KWARGS,
        )
        merge_kwargs = dict(
            A=A_intra,
            A2=A,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            T=T,
            B=B,
            H=H,
            BT=BT,
            BC=BC,
            NK=NK,
            NT_OFFSET=0,
            NC_OFFSET=0,
            BH_OFFSET=0,
        )
        launch_grid_chunked(
            kernel=chunk_gla_fwd_A_kernel_intra_sub_intra_merge_npu,
            grid=(NT, NC, B * H),
            offset_keys=('NT_OFFSET', 'NC_OFFSET', 'BH_OFFSET'),
            kernel_kwargs=merge_kwargs,
            compile_kwargs=GLA_COMPILE_KWARGS,
        )
    return A


def chunk_gla_fwd_o_gk_verifier(q, v, *args, **kwargs):
    return verify_head_dims(K=q.shape[-1], V=v.shape[-1])


@register(chunk_gla_fwd_o_gk, backend=TritonAscendBackend, verifier=chunk_gla_fwd_o_gk_verifier)
@input_guard
def chunk_gla_fwd_o_gk_npu(
    q: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    A: torch.Tensor,
    h: torch.Tensor,
    scale: float,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    use_graph: bool = False,
):
    B, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[-1]
    BT = chunk_size

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens=cu_seqlens, chunk_size=chunk_size)
    if cu_seqlens is None:
        total_chunks = B * triton.cdiv(T, BT)
    else:
        total_chunks = len(chunk_indices)

    o = torch.zeros_like(v)
    BV = min(FWD_O_BV, triton.next_power_of_2(V))
    NV = triton.cdiv(V, BV)
    num_core = get_npu_properties()['num_aicore']
    task_num = NV * HV * total_chunks
    chunk_gla_fwd_kernel_o_npu[(num_core,)](
        q=q,
        v=v,
        g=g,
        h=h,
        o=o,
        A=A,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        T=T,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BT=BT,
        BV=BV,
        total_chunks=total_chunks,
        task_num=task_num,
        num_core=num_core,
        STATE_V_FIRST=state_v_first,
        IS_VARLEN=cu_seqlens is not None,
        USE_GRAPH=use_graph,
    )
    return o


def chunk_gla_bwd_dA_verifier(v, do, *args, **kwargs):
    return verify_head_dims(K=v.shape[-1])


@register(chunk_gla_bwd_dA, backend=TritonAscendBackend, verifier=chunk_gla_bwd_dA_verifier)
@input_guard
def chunk_gla_bwd_dA_npu(
    v: torch.Tensor,
    do: torch.Tensor,
    scale: float,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
):
    B, T, H, V = v.shape
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens=cu_seqlens, chunk_size=chunk_size)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    BV = get_bwd_bv(V=V)
    dA = v.new_zeros(B, T, H, BT, dtype=torch.float)
    launch_grid_chunked(
        kernel=chunk_gla_bwd_kernel_dA_npu,
        grid=(NT, B * H),
        offset_keys=('NT_OFFSET', 'BH_OFFSET'),
        kernel_kwargs=dict(
            v=v,
            do=do,
            dA=dA,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            scale=scale,
            T=T,
            H=H,
            V=V,
            BT=BT,
            BV=BV,
            NT_OFFSET=0,
            BH_OFFSET=0,
        ),
    )
    return dA


def chunk_gla_bwd_dv_verifier(k, g, A, do, dh, *args, **kwargs):
    return verify_head_dims(K=k.shape[-1], V=do.shape[-1])


@register(chunk_gla_bwd_dv, backend=TritonAscendBackend, verifier=chunk_gla_bwd_dv_verifier)
@input_guard
def chunk_gla_bwd_dv_npu(
    k: torch.Tensor,
    g: torch.Tensor,
    A: torch.Tensor,
    do: torch.Tensor,
    dh: torch.Tensor,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
):
    B, T, H, K = k.shape
    V = do.shape[-1]
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens=cu_seqlens, chunk_size=chunk_size)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    BK, BV = get_bwd_bk(K=K), get_bwd_bv(V=V)
    dv = torch.zeros_like(do)
    launch_grid_chunked(
        kernel=chunk_gla_bwd_kernel_dv_npu,
        grid=(triton.cdiv(V, BV), NT, B * H),
        offset_keys=('A_OFFSET', 'NT_OFFSET', 'BH_OFFSET'),
        kernel_kwargs=dict(
            k=k,
            g=g,
            A=A,
            do=do,
            dh=dh,
            dv=dv,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            T=T,
            H=H,
            K=K,
            V=V,
            BT=BT,
            BK=BK,
            BV=BV,
            STATE_V_FIRST=state_v_first,
            A_OFFSET=0,
            NT_OFFSET=0,
            BH_OFFSET=0,
        ),
    )
    return dv


def chunk_gla_bwd_dqk_intra_verifier(q, k, *args, **kwargs):
    return verify_head_dims(K=k.shape[-1])


@register(chunk_gla_bwd_dqk_intra, backend=TritonAscendBackend, verifier=chunk_gla_bwd_dqk_intra_verifier)
@input_guard
def chunk_gla_bwd_dqk_intra_npu(
    q: torch.Tensor,
    k: torch.Tensor,
    g: torch.Tensor,
    dA: torch.Tensor,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
):
    B, T, H, K = q.shape
    BT = chunk_size
    BC = min(SUB_CHUNK_SIZE, BT)
    BK = get_bwd_bk(K=K)
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens=cu_seqlens, chunk_size=chunk_size)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    NC = triton.cdiv(BT, BC)
    NK = triton.cdiv(K, BK)
    dq = torch.zeros_like(q, dtype=torch.float)
    dk = torch.zeros_like(k, dtype=torch.float)
    launch_grid_chunked(
        kernel=chunk_gla_bwd_kernel_intra_npu,
        grid=(NK * NC, NT, B * H),
        offset_keys=('A_OFFSET', 'NT_OFFSET', 'BH_OFFSET'),
        compile_kwargs=GLA_DQK_INTRA_COMPILE_KWARGS,
        kernel_kwargs=dict(
            q=q,
            k=k,
            g=g,
            dA=dA,
            dq=dq,
            dk=dk,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            T=T,
            H=H,
            K=K,
            BT=BT,
            BC=BC,
            BK=BK,
            NC=NC,
            A_OFFSET=0,
            NT_OFFSET=0,
            BH_OFFSET=0,
        ),
    )
    return dq, dk


def chunk_gla_bwd_dqkg_verifier(q, k, v, *args, **kwargs):
    return verify_head_dims(K=k.shape[-1], V=v.shape[-1])


@register(chunk_gla_bwd_dqkg, backend=TritonAscendBackend, verifier=chunk_gla_bwd_dqkg_verifier)
@input_guard
def chunk_gla_bwd_dqkg_npu(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    h: torch.Tensor,
    g: torch.Tensor,
    do: torch.Tensor,
    dh: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    scale: float | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
):
    B, T, H, K = k.shape
    V = v.shape[-1]
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens=cu_seqlens, chunk_size=chunk_size)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    BK, BV = get_bwd_bk(K=K), get_bwd_bv(V=V)
    dg = torch.zeros_like(g)
    dq2 = torch.zeros_like(dq)
    dk2 = torch.zeros_like(dk)
    launch_grid_chunked(
        kernel=chunk_gla_bwd_kernel_inter_npu,
        grid=(triton.cdiv(K, BK), NT, B * H),
        offset_keys=('A_OFFSET', 'NT_OFFSET', 'BH_OFFSET'),
        kernel_kwargs=dict(
            q=q,
            k=k,
            v=v,
            g=g,
            h=h,
            do=do,
            dh=dh,
            dq=dq,
            dk=dk,
            dq2=dq2,
            dk2=dk2,
            dg=dg,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            scale=scale,
            T=T,
            H=H,
            K=K,
            V=V,
            BT=BT,
            BK=BK,
            BV=BV,
            STATE_V_FIRST=state_v_first,
            A_OFFSET=0,
            NT_OFFSET=0,
            BH_OFFSET=0,
        ),
        compile_kwargs=GLA_COMPILE_KWARGS,
    )
    return dq2, dk2, dg
