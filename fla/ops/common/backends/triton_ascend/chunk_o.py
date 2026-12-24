# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Ascend kernels for chunk outputs and their gradients."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from fla.backends import TritonAscendBackend, register
from fla.ops.common.backends.triton_ascend.chunk_delta_h import (
    _pad_dense_tail_tokens,
    need_dma_mask,
    time_axis_needs_mask,
)
from fla.ops.common.chunk_o import chunk_bwd_dqkwg, chunk_bwd_dv, chunk_bwd_dv_local, chunk_fwd_o
from fla.ops.utils import prepare_chunk_indices, prepare_chunk_offsets
from fla.ops.utils.cache import fla_cache_autotune
from fla.ops.utils.index import ensure_cu_seqlens_cpu, partition_chunk_indices_full_tail
from fla.ops.utils.op import exp2
from fla.ops.utils.triton_ascend.addressing import chunk_token_rows, clamp_token_rows, mload, mstore
from fla.utils import (
    ascend_compile_kwargs,
    ascend_disable_dynamiccv,
    autotune_cache_kwargs,
    input_guard,
    is_ascend_950,
)
from fla.utils.ascend_ub_manager import (
    ASCEND_LAUNCH_BLOCK_BUDGET,
    ASCEND_MAX_GRID_DIM,
    compute_row_tile_block_size,
    get_npu_properties,
    get_ub_manager,
    iter_axis_launch_chunks,
    launch_grid_chunked,
)

_BC_CANDIDATES = (32, 16)
_O_MEM_MULT = 6.0
_SAFETY_MARGIN = 0.80
_FALLBACK_BK = 16
_FALLBACK_BV = 16
_MAX_BK = 64
_MAX_BV = 64
_FULL_BT_BK_CANDIDATES = (64, 32, 16)
_FULL_BT_BV_CANDIDATES = (64, 32, 16)
_DV_FULL_BK_CANDIDATES = (128, 64, 32, 16)
_DV_FULL_BV_CANDIDATES = (128, 64, 32, 16)
# peak UB estimate for bwd_dv_local n_sub==2 path (192 KiB on typical Ascend cores).
_UB_BYTES = 196608


def _get_bk(K: int, BC: int, max_block: int = _MAX_BK) -> int:
    return compute_row_tile_block_size(
        row_dim=BC,
        fixed_dim=K,
        memory_multiplier=_O_MEM_MULT,
        tiling_row=False,
        safety_margin=_SAFETY_MARGIN,
        fallback=_FALLBACK_BK,
        min_block=16,
        max_block=min(max_block, triton.next_power_of_2(K)),
    )


def _get_bv(V: int, BC: int) -> int:
    return compute_row_tile_block_size(
        row_dim=BC,
        fixed_dim=V,
        memory_multiplier=_O_MEM_MULT,
        tiling_row=False,
        safety_margin=_SAFETY_MARGIN,
        fallback=_FALLBACK_BV,
        min_block=16,
        max_block=min(_MAX_BV, triton.next_power_of_2(V)),
    )


def _get_bc(BT: int, K: int, V: int) -> int:
    """Pick the largest causal sub-block that keeps bwd_dv_local under UB."""
    ub_budget = int(_UB_BYTES * _SAFETY_MARGIN)
    for BC in _BC_CANDIDATES:
        if BT % BC != 0:
            continue
        BK = _get_bk(K=K, BC=BC)
        BV = _get_bv(V=V, BC=BC)
        n_sub = BT // BC
        peak_bytes = n_sub * BC * BC * 4 + 2 * BC * BV * 2 + 2 * BC * BK * 2 + 2 * BC * 4
        if peak_bytes <= ub_budget:
            return BC
    return 16


def _dv_full_peak_bytes(BT: int, BK: int, BV: int) -> int:
    """Conservative peak UB estimate across key/value passes."""
    kloop = BT * BT * 4 + BT * BK * 2 * 2 + BT * max(BT, BK) * 4
    vloop = BT * BT * 4 * 2 + BT * BV * 2 + BT * BV * 4
    return max(kloop, vloop)


def _get_dv_full_tiles(BT: int, K: int, V: int) -> tuple[int, int] | None:
    """Return (BK, BV) for full-BT dv_local, or None if it cannot fit UB."""
    ub_budget = int(_UB_BYTES * _SAFETY_MARGIN)
    k_cap = min(128, triton.next_power_of_2(K))
    v_cap = min(128, triton.next_power_of_2(V))
    for BK in _DV_FULL_BK_CANDIDATES:
        if k_cap < BK:
            continue
        for BV in _DV_FULL_BV_CANDIDATES:
            if v_cap < BV:
                continue
            if _dv_full_peak_bytes(BT=BT, BK=BK, BV=BV) <= ub_budget:
                return BK, BV
    return None


def _dqkwg_full_peak_bytes(BT: int, BK: int, BV: int, use_dw: bool) -> int:
    """Peak UB across score, key/value, and epilogue passes, excluding the separate h/dh reduction."""
    ds_pass = BT * BT * 4 + BT * BV * 2 * 2 + BT * BV * 2 + BT * max(BT, BV) * 4
    k_vloop = (
        BT * BT * 2
        + BT * BK * 4 * (3 if use_dw else 2)
        + BT * BV * 2 * (3 if use_dw else 2)
        + BV * BK * 2 * 2
        + BT * max(BK, BV) * 4
    )
    epilogue = BT * BT * 2 * 2 + BT * BK * 4 * 2 + BT * BK * 2 * 2 + BT * 4
    return max(ds_pass, k_vloop, epilogue)


def _get_dqkwg_full_tiles(
    BT: int,
    K: int,
    V: int,
    use_dw: bool,
    allow_wide_key_tiles: bool = False,
) -> tuple[int, int] | None:
    """Return (BK, BV) for the full-BT dqkwg path, or None if it cannot fit UB."""
    ub_budget = int(_UB_BYTES * _SAFETY_MARGIN)
    k_cap = min(_MAX_BK, triton.next_power_of_2(K))
    v_cap = min(_MAX_BV, triton.next_power_of_2(V))
    for BK in _FULL_BT_BK_CANDIDATES:
        if k_cap < BK:
            continue
        for BV in _FULL_BT_BV_CANDIDATES:
            if v_cap < BV:
                continue
            if _dqkwg_full_peak_bytes(BT=BT, BK=BK, BV=BV, use_dw=use_dw) <= ub_budget:
                if allow_wide_key_tiles and 128 <= K <= 256 and V <= 256:
                    capacity = get_ub_manager().ub_capacity_bytes
                    wide_peak = _dqkwg_full_peak_bytes(BT=BT, BK=128, BV=BV, use_dw=use_dw)
                    if capacity > _UB_BYTES and wide_peak <= int(capacity * _SAFETY_MARGIN):
                        return 128, BV
                return BK, BV
    return None


def _use_portable_lowering() -> bool:
    """Whether the current target requires conservative dot lowering."""
    return is_ascend_950


_HDH_BK_CANDIDATES = (256, 128, 64, 32, 16)
_HDH_BV_CANDIDATES = (256, 128, 64, 32, 16)


def _get_hdh_tiles(K: int, V: int) -> tuple[int, int]:
    """Tiles for the Vector-only Frobenius <h, dh> kernel.

    A 64-wide tile compiles for head dims <= 64. Wider heads lower the
    fp32 reduction through a cube workspace and overflow UB unless both
    tiles stay at 32.
    """
    ub_budget = int(_UB_BYTES * _SAFETY_MARGIN)
    dim_cap = 32 if max(K, V) > 64 else 64
    k_cap = min(dim_cap, triton.next_power_of_2(K))
    v_cap = min(dim_cap, triton.next_power_of_2(V))
    for BK in _HDH_BK_CANDIDATES:
        if k_cap < BK:
            continue
        for BV in _HDH_BV_CANDIDATES:
            if v_cap < BV:
                continue
            peak = 2 * BK * BV * 2 + BK * BV * 4 + BK * 4
            if peak <= ub_budget:
                return BK, BV
    return 16, 16


def _varlen_chunk_passes(cu_seqlens, chunk_indices, chunk_size):
    if torch.npu.is_current_stream_capturing():
        return [(chunk_indices, True)]
    cu_seqlens_cpu = ensure_cu_seqlens_cpu(cu_seqlens)
    full, tail = partition_chunk_indices_full_tail(chunk_indices, cu_seqlens_cpu, chunk_size)
    return [(indices, is_tail) for indices, is_tail in ((full, False), (tail, True)) if indices is not None]


def _chunk_o_mask_dma_heuristic(args) -> bool:
    return need_dma_mask(
        args['T'], args['BT'], args['K'], args['BK'], args['V'], args['BV'],
        args['cu_seqlens'] is not None, args['cu_seqlens'], time_dma=args['TIME_TAIL'],
    )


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
def _g_row_ptr(g_base, T, offset, BC, G_T_CONTIG: tl.constexpr, HV: tl.constexpr):
    # ``offset`` stays int32. Adding it to ``arange`` as int64 scalarizes the vector.
    if G_T_CONTIG:
        o_t = offset + tl.arange(0, BC)
        return g_base + o_t
    o_t = offset + tl.arange(0, BC)
    return g_base + o_t * HV


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "USE_G_GAMMA": lambda args: args["g_gamma"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        "MASK_DMA": _chunk_o_mask_dma_heuristic,
    }
)
@triton.jit(do_not_specialize=["T", "total_chunks", "task_num", "num_core", "H", "HV", "K", "V", "N"])
def chunk_o_fwd_kernel(
    q,
    k,
    v,
    h,
    g,
    g_gamma,
    o,
    cu_seqlens,
    chunk_indices,
    chunk_offsets,
    scale,
    T,
    H,
    HV,
    K,
    V,
    N,
    total_chunks,
    task_num,
    num_core,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_G_GAMMA: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    TIME_TAIL: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    MASK_DMA: tl.constexpr,
):
    core_id = tl.program_id(0)
    h_t_step = HV * total_chunks
    for task_id in tl.range(core_id, task_num, num_core):
        i_v = task_id // h_t_step
        remainder = task_id % h_t_step
        i_h = remainder // total_chunks
        global_t = remainder % total_chunks
        T_cur = T

        if IS_VARLEN:
            i_n, i_t = tl.load(chunk_indices + global_t * 2).to(tl.int32), tl.load(
                chunk_indices + global_t * 2 + 1,
            ).to(tl.int32)
            bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
            T_cur = (eos - bos).to(tl.int32)
            i_tg = tl.load(chunk_offsets + i_n).to(tl.int64) + tl.cast(i_t, tl.int64)
        else:
            NT = tl.cdiv(T, BT)
            i_n = global_t // NT
            i_t = global_t % NT
            bos = tl.cast(i_n, tl.int64) * T
            i_tg = global_t

        # local pointers avoid accumulating offsets across tasks.
        q_ptr = q + (bos * H + i_h // (HV // H)) * K
        k_ptr = k + (bos * H + i_h // (HV // H)) * K
        v_ptr = v + (bos * HV + i_h) * V
        o_ptr = o + (bos * HV + i_h) * V
        h_base = h + (tl.cast(i_tg, tl.int64) * HV + i_h) * K * V

        b_o = tl.zeros([BT, BV], dtype=tl.float32)
        b_A = tl.zeros([BT, BT], dtype=tl.float32)
        row_base, rows, m_rows = chunk_token_rows(i_t, T_cur, BT)
        stride_qk = H * K
        stride_v = HV * V

        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = (o_k >= 0) & (o_k < K)
            m_p_q = m_rows[:, None] & m_k[None, :]
            p_q = q_ptr + row_base * stride_qk + rows[:, None] * stride_qk + o_k[None, :]
            m_p_k = m_k[:, None] & m_rows[None, :]
            p_k = k_ptr + row_base * stride_qk + o_k[:, None] + rows[None, :] * stride_qk
            if STATE_V_FIRST:
                o_v = i_v * BV + tl.arange(0, BV)
                m_v = (o_v >= 0) & (o_v < V)
                m_p_h = m_v[:, None] & m_k[None, :]
                p_h = h_base + o_v[:, None] * K + o_k[None, :]
            else:
                o_v = i_v * BV + tl.arange(0, BV)
                m_v = (o_v >= 0) & (o_v < V)
                m_p_h = m_k[:, None] & m_v[None, :]
                p_h = h_base + o_k[:, None] * V + o_v[None, :]
            # [BT, BK]
            b_q = mload(p_q, m_p_q, MASK_DMA)
            # [BK, BT]
            b_k = mload(p_k, m_p_k, MASK_DMA)
            # [BK, BV]
            b_h = mload(p_h, m_p_h, MASK_DMA)

            # [BT, BK] @ [BK, BV] -> [BT, BV]
            if STATE_V_FIRST:
                b_o = tl.dot(b_q, tl.trans(b_h), b_o)
            else:
                b_o = tl.dot(b_q, b_h, b_o)
            # [BT, BK] @ [BK, BT] -> [BT, BT]
            b_A = tl.dot(b_q, b_k, b_A)

        if USE_G:
            # g is transposed to [B, HV, T] for contiguous token loads.
            if IS_VARLEN:
                g_ptr = g + bos + i_h * T
            else:
                g_ptr = g + tl.cast(i_n, tl.int64) * HV * T + i_h * T
            p_g = g_ptr + row_base + rows
            b_g = mload(p_g, m_rows, MASK_DMA)

            b_o = b_o * exp2(b_g)[:, None]
            b_A = b_A * exp2(b_g[:, None] - b_g[None, :])
        if USE_G_GAMMA:
            b_gamma = tl.load(g_gamma + i_h)
            b_g = b_gamma * (tl.arange(0, BT) + 1)
            b_o = b_o * exp2(b_g)[:, None]
            b_A = b_A * exp2(b_g[:, None] - b_g[None, :])

        m_A = (rows[:, None] >= rows[None, :]) & (m_rows[:, None] & m_rows)
        b_A = tl.where(m_A, b_A, 0)

        o_v = i_v * BV + tl.arange(0, BV)
        m_v = (o_v >= 0) & (o_v < V)
        m_p_v = m_rows[:, None] & m_v[None, :]
        p_v = v_ptr + row_base * stride_v + rows[:, None] * stride_v + o_v[None, :]
        p_o = o_ptr + row_base * stride_v + rows[:, None] * stride_v + o_v[None, :]

        b_v = mload(p_v, m_p_v, MASK_DMA)
        # to fix mma -> mma layout conversion
        # already solved by triton v3.2 or higher
        b_o = b_o * scale + tl.dot((b_A * scale).to(b_v.dtype), b_v)
        mstore(p_o, b_o.to(p_o.dtype.element_ty), m_p_v, MASK_DMA)


@register(chunk_fwd_o, backend=TritonAscendBackend)
@input_guard
def chunk_fwd_o_npu(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    h: torch.Tensor,
    g: torch.Tensor | None = None,
    g_gamma: torch.Tensor | None = None,
    scale: float | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    use_graph: bool = False,
) -> torch.Tensor:
    B, T, H, K, V, HV = *q.shape, v.shape[-1], v.shape[2]
    BT = chunk_size
    if scale is None:
        scale = k.shape[-1] ** -0.5

    if cu_seqlens is None and T >= 8 * BT and T % BT:
        T_pad = triton.cdiv(T, BT) * BT
        o = chunk_fwd_o_npu(
            q=_pad_dense_tail_tokens(q, T_pad),
            k=_pad_dense_tail_tokens(k, T_pad),
            v=_pad_dense_tail_tokens(v, T_pad),
            h=h,
            g=_pad_dense_tail_tokens(g, T_pad, repeat_last=True),
            g_gamma=g_gamma,
            scale=scale,
            state_v_first=state_v_first,
            chunk_size=BT,
            chunk_indices=chunk_indices,
        )
        return o[:, :T].contiguous()

    # Partial K/V makes every autotuned BK=128 load masked. That image overflows
    # the 192KiB UB (D=100 asks for 280960 B). Pad onto the power-of-two tile the
    # aligned kernel already compiles, then slice the output back.
    V_orig = V
    if cu_seqlens is None and T % BT == 0:
        k_pad = triton.next_power_of_2(K)
        v_pad = triton.next_power_of_2(V)
        if k_pad <= 256 and v_pad <= 256 and (k_pad != K or v_pad != V):
            if k_pad != K:
                q = torch.nn.functional.pad(q, (0, k_pad - K))
                k = torch.nn.functional.pad(k, (0, k_pad - K))
            if v_pad != V:
                v = torch.nn.functional.pad(v, (0, v_pad - V))
            if state_v_first:
                h = torch.nn.functional.pad(h, (0, k_pad - h.shape[-1], 0, v_pad - h.shape[-2]))
            else:
                h = torch.nn.functional.pad(h, (0, v_pad - h.shape[-1], 0, k_pad - h.shape[-2]))
            K, V = k_pad, v_pad

    o = torch.empty_like(v)
    if cu_seqlens is None:
        N, chunk_offsets = B, None
        NT = triton.cdiv(T, BT)
        total_chunks = N * NT
        passes = [(chunk_indices, T % BT != 0)]
    else:
        if chunk_indices is None:
            chunk_indices = prepare_chunk_indices(cu_seqlens=cu_seqlens, chunk_size=BT)
        N, chunk_offsets = len(cu_seqlens) - 1, prepare_chunk_offsets(cu_seqlens=cu_seqlens, chunk_size=BT)
        total_chunks = len(chunk_indices)
        if torch.npu.is_current_stream_capturing():
            passes = [(chunk_indices, True)]
        else:
            passes = _varlen_chunk_passes(cu_seqlens, chunk_indices, BT)

    # Prefer a V tile that divides V so aligned launches can drop the DMA mask.
    BV = 128 if V % 128 == 0 else min(128, triton.next_power_of_2(V))
    while BV > 16 and V % BV != 0:
        BV //= 2
    NV = triton.cdiv(V, BV)
    num_core = get_npu_properties()["num_aicore"]
    # wider aligned tiles reduce repeated K-loop loads; masked launches retain the smaller UB footprint.
    wide_key_tiles = (
        is_ascend_950
        and q.dtype in (torch.float16, torch.bfloat16)
        and cu_seqlens is None
        and BT == 64
        and T % BT == 0
        and K % 128 == 0
        and V % 128 == 0
    )
    BK = _get_bk(K=K, BC=BT, max_block=128 if wide_key_tiles else _MAX_BK)
    if g is not None:
        g = g.transpose(1, 2).contiguous()
    for pass_indices, time_tail in passes:
        pass_total_chunks = len(pass_indices) if cu_seqlens is not None else total_chunks
        pass_task_num = NV * HV * pass_total_chunks
        pass_num_core = min(num_core, max(1, pass_task_num))
        chunk_o_fwd_kernel[(pass_num_core,)](
            q=q,
            k=k,
            v=v,
            h=h,
            g=g,
            g_gamma=g_gamma,
            o=o,
            cu_seqlens=cu_seqlens,
            chunk_indices=pass_indices,
            chunk_offsets=chunk_offsets,
            scale=scale,
            T=T,
            H=H,
            HV=HV,
            K=K,
            V=V,
            N=N,
            total_chunks=pass_total_chunks,
            task_num=pass_task_num,
            num_core=pass_num_core,
            BT=BT,
            BK=BK,
            BV=BV,
            STATE_V_FIRST=state_v_first,
            TIME_TAIL=time_tail,
            enable_ubuf_saving=True,
            unit_flag=True,
            **ascend_compile_kwargs(),
        )
    if V_orig != V:
        o = o[..., :V_orig].contiguous()
    return o


def _launch_bwd_3d_kernel(kernel, *, nk: int, nt: int, bh_total: int, kernel_kwargs: dict) -> None:
    kernel_kwargs.update(ascend_disable_dynamiccv())
    # keep chunk_indices unsliced so NT_OFFSET addresses both chunk_indices and packed h/dh rows
    for k_idx in range(nk):
        kernel_kwargs['K_OFFSET'] = k_idx
        for nt_off, nt_len in iter_axis_launch_chunks(axis_size=nt, other_grid_product=bh_total, max_grid=ASCEND_MAX_GRID_DIM):
            kernel_kwargs['NT_OFFSET'] = nt_off
            for bh_off, bh_len in iter_axis_launch_chunks(
                axis_size=bh_total,
                other_grid_product=nt_len,
                max_grid=ASCEND_MAX_GRID_DIM,
            ):
                kernel_kwargs['BH_OFFSET'] = bh_off
                kernel[(1, nt_len, bh_len)](**kernel_kwargs)


@triton.jit(do_not_specialize=['T', 'task_num', 'num_core', 'scale'])
def chunk_dv_local_bwd_kernel_full(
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
    MASK_DMA: tl.constexpr,
):
    """Compute full-chunk value gradients on a persistent Cube grid.

    A fixed grid avoids host splits at ASCEND_MAX_GRID_DIM.
    Local pointers must be reset for each task.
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
            i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
            bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
            T_cur = (eos - bos).to(tl.int32)
        else:
            bos = tl.cast(i_b, tl.int64) * T_seq

        q_ptr = q + (bos * H + i_h // (HV // H)) * K
        k_ptr = k + (bos * H + i_h // (HV // H)) * K
        do_ptr = do + (bos * HV + i_h) * V
        dv_ptr = dv + (bos * HV + i_h) * V

        # Masked tiles keep one int64 offset. The int32 64x64 mask does not
        # fit in UB next to the DMA predicates. Aligned tiles stay int32.
        if not MASK_DMA:
            row_base, rows, m_rows = chunk_token_rows(i_t, T_cur, BT)
        else:
            row_base, rows_local, m_rows = chunk_token_rows(i_t, T_cur, BT)
            rows = clamp_token_rows(row_base + rows_local, T_cur)
            row_base = tl.cast(0, tl.int64)
        stride_qk = H * K
        stride_v = HV * V
        if USE_G:
            if G_T_CONTIG:
                g_base = _g_contig_base(g=g, bos=bos, i_b=i_b, i_h=i_h, T_seq=T_seq, HV=HV, IS_VARLEN=IS_VARLEN)
            else:
                g_base = g + bos * HV + i_h
            p_g = _g_row_ptr(g_base, T_cur, i_t * BT, BT, G_T_CONTIG, HV)
            b_g = mload(p_g, m_rows, MASK_DMA)
        if USE_G_GAMMA:
            b_gamma = tl.load(g_gamma + i_h)
            b_g = b_gamma * (tl.arange(0, BT) + 1)

        b_A = tl.zeros([BT, BT], dtype=tl.float32)
        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = (o_k >= 0) & (o_k < K)
            m_p_k = m_rows[:, None] & m_k[None, :]
            p_k = k_ptr + row_base * stride_qk + rows[:, None] * stride_qk + o_k[None, :]
            m_p_q = m_k[:, None] & m_rows[None, :]
            p_q = q_ptr + row_base * stride_qk + o_k[:, None] + rows[None, :] * stride_qk
            b_k = mload(p_k, m_p_k, MASK_DMA)
            b_q = mload(p_q, m_p_q, MASK_DMA)
            b_A += tl.dot(b_k, b_q, allow_tf32=False) * scale
        if USE_G or USE_G_GAMMA:
            b_A *= exp2(b_g[None, :] - b_g[:, None])

        m_A = (rows[:, None] <= rows[None, :]) & (m_rows[:, None] & m_rows)
        b_A = tl.where(m_A, b_A, 0)

        for i_v in range(tl.cdiv(V, BV)):
            o_v = i_v * BV + tl.arange(0, BV)
            m_v = (o_v >= 0) & (o_v < V)
            m_p_do = m_rows[:, None] & m_v[None, :]
            p_do = do_ptr + row_base * stride_v + rows[:, None] * stride_v + o_v[None, :]
            p_dv = dv_ptr + row_base * stride_v + rows[:, None] * stride_v + o_v[None, :]
            b_do = mload(p_do, m_p_do, MASK_DMA)
            b_dv = tl.dot(b_A.to(b_do.dtype), b_do, allow_tf32=False)
            mstore(p_dv, b_dv.to(p_dv.dtype.element_ty), m_p_do, MASK_DMA)


@triton.jit(do_not_specialize=['T'])
def chunk_dv_local_bwd_kernel(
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
    NT_OFFSET: tl.constexpr,
    BH_OFFSET: tl.constexpr,
):
    i_t = tl.program_id(0) + NT_OFFSET
    i_bh = tl.program_id(1) + BH_OFFSET
    i_b, i_h = i_bh // HV, i_bh % HV
    T_seq = T

    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = (eos - bos).to(tl.int32)
    else:
        bos = tl.cast(i_b, tl.int64) * T

    q += (bos * H + i_h // (HV // H)) * K
    k += (bos * H + i_h // (HV // H)) * K
    do += (bos * HV + i_h) * V
    dv += (bos * HV + i_h) * V

    if G_T_CONTIG:
        g_base = _g_contig_base(g=g, bos=bos, i_b=i_b, i_h=i_h, T_seq=T_seq, HV=HV, IS_VARLEN=IS_VARLEN)
    else:
        g += bos * HV + i_h
        g_base = g

    o_i = tl.arange(0, BC)
    n_sub = BT // BC
    if USE_G_GAMMA:
        b_gamma = tl.load(g_gamma + i_h)

    for i_v in range(tl.cdiv(V, BV)):
        if n_sub == 2:
            i_tc0 = tl.cast(i_t, tl.int64) * BT
            i_tc1 = tl.cast(i_t, tl.int64) * BT + BC
            m0 = (i_tc0 + o_i) < T
            m1 = (i_tc1 + o_i) < T
            b_dv0 = tl.zeros([BC, BV], dtype=tl.float32)
            b_dv1 = tl.zeros([BC, BV], dtype=tl.float32)

            if USE_G:
                o_t = i_tc0 + tl.arange(0, BC)
                m_t = (o_t >= 0) & (o_t < T)
                p_g0 = _g_row_ptr(g_base, T, i_tc0, BC, G_T_CONTIG, HV)
                o_t_2 = i_tc1 + tl.arange(0, BC)
                m_t_2 = (o_t_2 >= 0) & (o_t_2 < T)
                p_g1 = _g_row_ptr(g_base, T, i_tc1, BC, G_T_CONTIG, HV)
                b_g0 = tl.load(p_g0, mask=m_t, other=0)
                b_g1 = tl.load(p_g1, mask=m_t_2, other=0)
            if USE_G_GAMMA:
                b_g0 = b_gamma * (o_i + 1).to(tl.float32)
                b_g1 = b_gamma * (BC + o_i + 1).to(tl.float32)

            b_A00 = tl.zeros([BC, BC], dtype=tl.float32)
            b_A01 = tl.zeros([BC, BC], dtype=tl.float32)
            b_A11 = tl.zeros([BC, BC], dtype=tl.float32)
            for i_k in range(tl.cdiv(K, BK)):
                o_t = i_tc0 + tl.arange(0, BC)
                m_t = (o_t >= 0) & (o_t < T)
                o_k = i_k * BK + tl.arange(0, BK)
                m_k = (o_k >= 0) & (o_k < K)
                m_p_k0 = m_t[:, None] & m_k[None, :]
                p_k0 = k + o_t[:, None] * (H * K) + o_k[None, :]
                o_t_2 = i_tc1 + tl.arange(0, BC)
                m_t_2 = (o_t_2 >= 0) & (o_t_2 < T)
                m_p_k1 = m_t_2[:, None] & m_k[None, :]
                p_k1 = k + o_t_2[:, None] * (H * K) + o_k[None, :]
                b_k0 = tl.load(p_k0, mask=m_p_k0, other=0)
                b_k1 = tl.load(p_k1, mask=m_p_k1, other=0)
                m_p_q0 = m_k[:, None] & m_t[None, :]
                p_q0 = q + o_k[:, None] + o_t[None, :] * (H * K)
                m_p_q1 = m_k[:, None] & m_t_2[None, :]
                p_q1 = q + o_k[:, None] + o_t_2[None, :] * (H * K)
                b_q0 = tl.load(p_q0, mask=m_p_q0, other=0)
                b_q1 = tl.load(p_q1, mask=m_p_q1, other=0)
                b_A00 += tl.dot(b_k0, b_q0, allow_tf32=False) * scale
                b_A01 += tl.dot(b_k0, b_q1, allow_tf32=False) * scale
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

            o_t = i_tc0 + tl.arange(0, BC)
            m_t = (o_t >= 0) & (o_t < T)
            o_v = i_v * BV + tl.arange(0, BV)
            m_v = (o_v >= 0) & (o_v < V)
            m_p_do0 = m_t[:, None] & m_v[None, :]
            p_do0 = do + o_t[:, None] * (HV * V) + o_v[None, :]
            o_t_2 = i_tc1 + tl.arange(0, BC)
            m_t_2 = (o_t_2 >= 0) & (o_t_2 < T)
            m_p_do1 = m_t_2[:, None] & m_v[None, :]
            p_do1 = do + o_t_2[:, None] * (HV * V) + o_v[None, :]
            b_do0 = tl.load(p_do0, mask=m_p_do0, other=0)
            b_do1 = tl.load(p_do1, mask=m_p_do1, other=0)
            b_dv0 = tl.dot(b_A00.to(b_do0.dtype), b_do0, b_dv0, allow_tf32=False)
            b_dv0 = tl.dot(b_A01.to(b_do1.dtype), b_do1, b_dv0, allow_tf32=False)
            b_dv1 = tl.dot(b_A11.to(b_do1.dtype), b_do1, b_dv1, allow_tf32=False)

            p_dv0 = dv + o_t[:, None] * (HV * V) + o_v[None, :]
            p_dv1 = dv + o_t_2[:, None] * (HV * V) + o_v[None, :]
            tl.store(p_dv0, b_dv0.to(p_dv0.dtype.element_ty), mask=m_p_do0)
            tl.store(p_dv1, b_dv1.to(p_dv1.dtype.element_ty), mask=m_p_do1)
        else:
            for r in range(n_sub):
                i_tc_r = tl.cast(i_t, tl.int64) * BT + r * BC
                m_r = (i_tc_r + o_i) < T
                b_dv = tl.zeros([BC, BV], dtype=tl.float32)

                if USE_G:
                    o_t = i_tc_r + tl.arange(0, BC)
                    m_t = (o_t >= 0) & (o_t < T)
                    p_gr = _g_row_ptr(g_base, T, i_tc_r, BC, G_T_CONTIG, HV)
                    b_g_r = tl.load(p_gr, mask=m_t, other=0)
                if USE_G_GAMMA:
                    b_g_r = b_gamma * (r * BC + o_i + 1).to(tl.float32)

                for c in range(r, n_sub):
                    i_tc_c = tl.cast(i_t, tl.int64) * BT + c * BC
                    m_c = (i_tc_c + o_i) < T
                    b_A = tl.zeros([BC, BC], dtype=tl.float32)
                    for i_k in range(tl.cdiv(K, BK)):
                        o_t = i_tc_r + tl.arange(0, BC)
                        m_t = (o_t >= 0) & (o_t < T)
                        o_k = i_k * BK + tl.arange(0, BK)
                        m_k = (o_k >= 0) & (o_k < K)
                        m_p_k = m_t[:, None] & m_k[None, :]
                        p_k = k + o_t[:, None] * (H * K) + o_k[None, :]
                        o_t_2 = i_tc_c + tl.arange(0, BC)
                        m_t_2 = (o_t_2 >= 0) & (o_t_2 < T)
                        m_p_q = m_k[:, None] & m_t_2[None, :]
                        p_q = q + o_k[:, None] + o_t_2[None, :] * (H * K)
                        b_k = tl.load(p_k, mask=m_p_k, other=0)
                        b_q = tl.load(p_q, mask=m_p_q, other=0)
                        b_A += tl.dot(b_k, b_q, allow_tf32=False) * scale

                    if USE_G:
                        o_t = i_tc_c + tl.arange(0, BC)
                        m_t = (o_t >= 0) & (o_t < T)
                        p_gc = _g_row_ptr(g_base, T, i_tc_c, BC, G_T_CONTIG, HV)
                        b_g_c = tl.load(p_gc, mask=m_t, other=0)
                        b_A = b_A * exp2(b_g_c[None, :] - b_g_r[:, None])
                    if USE_G_GAMMA:
                        b_g_c = b_gamma * (c * BC + o_i + 1).to(tl.float32)
                        b_A = b_A * exp2(b_g_c[None, :] - b_g_r[:, None])

                    if r == c:
                        m_blk = (o_i[:, None] <= o_i[None, :]) & (m_r[:, None] & m_r)
                    else:
                        m_blk = m_r[:, None] & m_c
                    b_A = tl.where(m_blk, b_A, 0)

                    o_t = i_tc_c + tl.arange(0, BC)
                    m_t = (o_t >= 0) & (o_t < T)
                    o_v = i_v * BV + tl.arange(0, BV)
                    m_v = (o_v >= 0) & (o_v < V)
                    m_p_doc = m_t[:, None] & m_v[None, :]
                    p_doc = do + o_t[:, None] * (HV * V) + o_v[None, :]
                    b_doc = tl.load(p_doc, mask=m_p_doc, other=0)
                    b_dv = tl.dot(b_A.to(b_doc.dtype), b_doc, b_dv, allow_tf32=False)

                o_t = i_tc_r + tl.arange(0, BC)
                m_t = (o_t >= 0) & (o_t < T)
                o_v = i_v * BV + tl.arange(0, BV)
                m_v = (o_v >= 0) & (o_v < V)
                m_p_dv = m_t[:, None] & m_v[None, :]
                p_dv = dv + o_t[:, None] * (HV * V) + o_v[None, :]
                tl.store(p_dv, b_dv.to(p_dv.dtype.element_ty), mask=m_p_dv)


@triton.jit(do_not_specialize=['T'])
def chunk_dqkwg_bwd_kernel(
    q,
    k,
    v,
    g,
    g_gamma,
    h,
    do,
    dh,
    dq,
    dk,
    dq_f32,
    dk_f32,
    dw,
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
    USE_DW: tl.constexpr,
    G_T_CONTIG: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    K_OFFSET: tl.constexpr,
    NT_OFFSET: tl.constexpr,
    BH_OFFSET: tl.constexpr,
):
    """BC-tiled dq/dk/dw with fused ds: each (r,c) block computes do@v.T once for both grads."""
    i_k = tl.program_id(0) + K_OFFSET
    i_t = tl.program_id(1) + NT_OFFSET
    i_bh = tl.program_id(2) + BH_OFFSET
    i_b, i_h = i_bh // HV, i_bh % HV
    T_seq = T

    if IS_VARLEN:
        i_tg = i_t
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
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
    dq_f32 += (bos * HV + i_h) * K
    dk_f32 += (bos * HV + i_h) * K

    if USE_DW:
        dw += (bos * HV + i_h) * K
        dv += (bos * HV + i_h) * V

    if USE_G:
        if G_T_CONTIG:
            g_base = _g_contig_base(g=g, bos=bos, i_b=i_b, i_h=i_h, T_seq=T_seq, HV=HV, IS_VARLEN=IS_VARLEN)
        else:
            g += bos * HV + i_h
            g_base = g

    o_i = tl.arange(0, BC)
    n_sub = BT // BC
    row_base, rows_bt, m_t_bt = chunk_token_rows(i_t, T, BT)

    if USE_G:
        last_idx = min(row_base + BT, T) - 1
        if G_T_CONTIG:
            b_g_last = tl.load(g_base + last_idx).to(tl.float32)
        else:
            b_g_last = tl.load(g + tl.cast(last_idx, tl.int64) * HV).to(tl.float32)
    if USE_G_GAMMA:
        b_gamma = tl.load(g_gamma + i_h)
        b_g_last = b_gamma * min(BT, T - row_base)

    # dw = -dv @ h  (independent of ds)
    if USE_DW:
        b_dw = tl.zeros([BT, BK], dtype=tl.float32)
        for i_v in range(tl.cdiv(V, BV)):
            if STATE_V_FIRST:
                o_v = i_v * BV + tl.arange(0, BV)
                m_v = (o_v >= 0) & (o_v < V)
                o_k = i_k * BK + tl.arange(0, BK)
                m_k = (o_k >= 0) & (o_k < K)
                m_p_h = m_v[:, None] & m_k[None, :]
                p_h = h + o_v[:, None] * K + o_k[None, :]
            else:
                o_v = i_v * BV + tl.arange(0, BV)
                m_v = (o_v >= 0) & (o_v < V)
                o_k = i_k * BK + tl.arange(0, BK)
                m_k = (o_k >= 0) & (o_k < K)
                m_p_h = m_v[:, None] & m_k[None, :]
                p_h = h + o_v[:, None] + o_k[None, :] * V
            o_v = i_v * BV + tl.arange(0, BV)
            m_v = (o_v >= 0) & (o_v < V)
            m_p_dv = m_t_bt[:, None] & m_v[None, :]
            p_dv = dv + row_base * (HV * V) + rows_bt[:, None] * (HV * V) + o_v[None, :]
            b_h = tl.load(p_h, mask=m_p_h, other=0)
            b_dv = tl.load(p_dv, mask=m_p_dv, other=0)
            b_dw = tl.dot(b_dv.to(b_h.dtype), b_h.to(b_h.dtype), b_dw, allow_tf32=False)
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = (o_k >= 0) & (o_k < K)
        m_p_dw = m_t_bt[:, None] & m_k[None, :]
        p_dw = dw + row_base * (HV * K) + rows_bt[:, None] * (HV * K) + o_k[None, :]
        tl.store(p_dw, -b_dw.to(p_dw.dtype.element_ty), mask=m_p_dw)

    tl.debug_barrier()

    # zero dk scratch because the fused intra path accumulates ds.T@q into it.
    for c0 in range(n_sub):
        i_tc = tl.cast(i_t, tl.int64) * BT + c0 * BC
        o_t = i_tc + tl.arange(0, BC)
        m_t = (o_t >= 0) & (o_t < T)
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = (o_k >= 0) & (o_k < K)
        m_p_zk = m_t[:, None] & m_k[None, :]
        p_zk = dk_f32 + o_t[:, None] * (HV * K) + o_k[None, :]
        tl.store(p_zk, tl.zeros([BC, BK], dtype=tl.float32), mask=m_p_zk)

    # share ds between dq and dk for each (r, c) block.
    for r in range(n_sub):
        i_tc_r = tl.cast(i_t, tl.int64) * BT + r * BC
        m_r = (i_tc_r + o_i) < T
        b_dq_r = tl.zeros([BC, BK], dtype=tl.float32)
        for i_v in range(tl.cdiv(V, BV)):
            o_t = i_tc_r + tl.arange(0, BC)
            m_t = (o_t >= 0) & (o_t < T)
            o_v = i_v * BV + tl.arange(0, BV)
            m_v = (o_v >= 0) & (o_v < V)
            m_p_do_r = m_t[:, None] & m_v[None, :]
            p_do_r = do + o_t[:, None] * (HV * V) + o_v[None, :]
            if STATE_V_FIRST:
                o_k = i_k * BK + tl.arange(0, BK)
                m_k = (o_k >= 0) & (o_k < K)
                m_p_h = m_v[:, None] & m_k[None, :]
                p_h = h + o_v[:, None] * K + o_k[None, :]
            else:
                o_k = i_k * BK + tl.arange(0, BK)
                m_k = (o_k >= 0) & (o_k < K)
                m_p_h = m_v[:, None] & m_k[None, :]
                p_h = h + o_v[:, None] + o_k[None, :] * V
            b_do_r = tl.load(p_do_r, mask=m_p_do_r, other=0)
            b_h = tl.load(p_h, mask=m_p_h, other=0)
            b_dq_r = tl.dot(b_do_r, b_h.to(b_do_r.dtype), b_dq_r, allow_tf32=False)

        if USE_G:
            o_t = i_tc_r + tl.arange(0, BC)
            m_t = (o_t >= 0) & (o_t < T)
            p_gr = _g_row_ptr(g_base, T, i_tc_r, BC, G_T_CONTIG, HV)
            b_gr = tl.load(p_gr, mask=m_t, other=0).to(tl.float32)
            b_dq_r = b_dq_r * exp2(b_gr)[:, None] * scale
        elif USE_G_GAMMA:
            b_gr = b_gamma * (r * BC + o_i + 1).to(tl.float32)
            b_dq_r = b_dq_r * exp2(b_gr)[:, None] * scale
        else:
            b_dq_r = b_dq_r * scale

        o_t = i_tc_r + tl.arange(0, BC)
        m_t = (o_t >= 0) & (o_t < T)
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = (o_k >= 0) & (o_k < K)
        m_p_q_r = m_t[:, None] & m_k[None, :]
        p_q_r = q + o_t[:, None] * (H * K) + o_k[None, :]
        b_q_r = tl.load(p_q_r, mask=m_p_q_r, other=0)

        for c in range(r + 1):
            i_tc_c = tl.cast(i_t, tl.int64) * BT + c * BC
            m_c = (i_tc_c + o_i) < T
            b_ds = tl.zeros([BC, BC], dtype=tl.float32)
            for i_v in range(tl.cdiv(V, BV)):
                o_v = i_v * BV + tl.arange(0, BV)
                m_v = (o_v >= 0) & (o_v < V)
                m_p_do_r2 = m_t[:, None] & m_v[None, :]
                p_do_r2 = do + o_t[:, None] * (HV * V) + o_v[None, :]
                o_t_2 = i_tc_c + tl.arange(0, BC)
                m_t_2 = (o_t_2 >= 0) & (o_t_2 < T)
                m_p_v_c = m_t_2[:, None] & m_v[None, :]
                p_v_c = v + o_t_2[:, None] * (HV * V) + o_v[None, :]
                b_do_r2 = tl.load(p_do_r2, mask=m_p_do_r2, other=0)
                b_v_c = tl.load(p_v_c, mask=m_p_v_c, other=0)
                b_ds = tl.dot(b_do_r2, tl.trans(b_v_c), b_ds, allow_tf32=False)

            if USE_G:
                o_t_2 = i_tc_c + tl.arange(0, BC)
                m_t_2 = (o_t_2 >= 0) & (o_t_2 < T)
                p_gc = _g_row_ptr(g_base, T, i_tc_c, BC, G_T_CONTIG, HV)
                b_gc = tl.load(p_gc, mask=m_t_2, other=0).to(tl.float32)
                b_ds = b_ds * exp2(b_gr[:, None] - b_gc[None, :]) * scale
            elif USE_G_GAMMA:
                b_gc = b_gamma * (c * BC + o_i + 1).to(tl.float32)
                b_ds = b_ds * exp2(b_gr[:, None] - b_gc[None, :]) * scale
            else:
                b_ds = b_ds * scale

            if r == c:
                m_blk = (o_i[:, None] >= o_i[None, :]) & (m_r[:, None] & m_c)
            else:
                m_blk = m_r[:, None] & m_c
            o_t_2 = i_tc_c + tl.arange(0, BC)
            m_t_2 = (o_t_2 >= 0) & (o_t_2 < T)
            m_p_k_c = m_t_2[:, None] & m_k[None, :]
            p_k_c = k + o_t_2[:, None] * (H * K) + o_k[None, :]
            b_k_c = tl.load(p_k_c, mask=m_p_k_c, other=0)
            b_ds = tl.where(m_blk, b_ds, 0).to(b_k_c.dtype)
            b_dq_r = tl.dot(b_ds, b_k_c, b_dq_r, allow_tf32=False)

            p_dk_acc = dk_f32 + o_t_2[:, None] * (HV * K) + o_k[None, :]
            b_dk_acc = tl.load(p_dk_acc, mask=m_p_k_c, other=0)
            b_ds_dk = tl.dot(tl.trans(b_ds), b_q_r, allow_tf32=False)
            b_dk_acc += b_ds_dk
            tl.store(p_dk_acc, b_dk_acc, mask=m_p_k_c)

        p_dq_r = dq + o_t[:, None] * (HV * K) + o_k[None, :]
        p_dq_f32_r = dq_f32 + o_t[:, None] * (HV * K) + o_k[None, :]
        tl.store(p_dq_r, b_dq_r.to(p_dq_r.dtype.element_ty), mask=m_p_q_r)
        tl.store(p_dq_f32_r, b_dq_r, mask=m_p_q_r)

    # combine gated inter (v@dh) and fused intra contributions to dk.
    for c in range(n_sub):
        i_tc_c = tl.cast(i_t, tl.int64) * BT + c * BC
        m_c = (i_tc_c + o_i) < T
        b_dk_c = tl.zeros([BC, BK], dtype=tl.float32)
        for i_v in range(tl.cdiv(V, BV)):
            o_t = i_tc_c + tl.arange(0, BC)
            m_t = (o_t >= 0) & (o_t < T)
            o_v = i_v * BV + tl.arange(0, BV)
            m_v = (o_v >= 0) & (o_v < V)
            m_p_v = m_t[:, None] & m_v[None, :]
            p_v = v + o_t[:, None] * (HV * V) + o_v[None, :]
            if STATE_V_FIRST:
                o_k = i_k * BK + tl.arange(0, BK)
                m_k = (o_k >= 0) & (o_k < K)
                m_p_dh = m_v[:, None] & m_k[None, :]
                p_dh = dh + o_v[:, None] * K + o_k[None, :]
            else:
                o_k = i_k * BK + tl.arange(0, BK)
                m_k = (o_k >= 0) & (o_k < K)
                m_p_dh = m_v[:, None] & m_k[None, :]
                p_dh = dh + o_v[:, None] + o_k[None, :] * V
            b_v = tl.load(p_v, mask=m_p_v, other=0)
            b_dh = tl.load(p_dh, mask=m_p_dh, other=0)
            b_dk_c = tl.dot(b_v.to(tl.float32), b_dh.to(tl.float32), b_dk_c, allow_tf32=False)

        if USE_G:
            o_t = i_tc_c + tl.arange(0, BC)
            m_t = (o_t >= 0) & (o_t < T)
            p_gc = _g_row_ptr(g_base, T, i_tc_c, BC, G_T_CONTIG, HV)
            b_gc = tl.load(p_gc, mask=m_t, other=0).to(tl.float32)
            b_dk_c = b_dk_c * tl.where(m_c, exp2(-b_gc + b_g_last), 0)[:, None]
        elif USE_G_GAMMA:
            b_gc = b_gamma * (c * BC + o_i + 1).to(tl.float32)
            b_dk_c = b_dk_c * tl.where(m_c, exp2(-b_gc + b_g_last), 0)[:, None]

        o_t = i_tc_c + tl.arange(0, BC)
        m_t = (o_t >= 0) & (o_t < T)
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = (o_k >= 0) & (o_k < K)
        m_p_dk_acc = m_t[:, None] & m_k[None, :]
        p_dk_acc = dk_f32 + o_t[:, None] * (HV * K) + o_k[None, :]
        b_dk_c += tl.load(p_dk_acc, mask=m_p_dk_acc, other=0)
        p_dk_c = dk + o_t[:, None] * (HV * K) + o_k[None, :]
        tl.store(p_dk_c, b_dk_c.to(p_dk_c.dtype.element_ty), mask=m_p_dk_acc)
        tl.store(p_dk_acc, b_dk_c, mask=m_p_dk_acc)


@triton.jit(do_not_specialize=['T', 'task_num', 'num_core'])
def chunk_dqkwg_bwd_kernel_full(
    q,
    k,
    v,
    g,
    g_gamma,
    h,
    do,
    dh,
    dq,
    dk,
    dw,
    dv,
    dg,
    cu_seqlens,
    chunk_offsets,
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
    USE_DW: tl.constexpr,
    G_T_CONTIG: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    MASK_DMA: tl.constexpr,
):
    """CUDA-style full-BT dq/dk/dw[/dg row-sums], 1D Cube core-grid.

    Flatten (chunk, head) into task_id; each Cube core walks the list.
    Avoids 2D grid mapping onto 24 AIC and host-splits at 65535.
    Rebind local pointers every task — do not in-place += kernel args.
    Frobenius <h, dh> for last-token dg is `chunk_bwd_kernel_dg_hdh_npu`.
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
            i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
            i_tg = tl.load(chunk_offsets + i_n).to(tl.int64) + tl.cast(i_t, tl.int64)
            bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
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
        if USE_DW:
            dw_ptr = dw + (bos * HV + i_h) * K
            dv_ptr = dv + (bos * HV + i_h) * V

        row_base, rows, m_rows = chunk_token_rows(i_t, T_cur, BT)
        stride_qk = H * K
        stride_v = HV * V
        stride_hk = HV * K
        if USE_G:
            dg_head = dg + bos * HV + i_h
            last_idx = min(row_base + BT, T_cur) - 1
            if G_T_CONTIG:
                g_base = _g_contig_base(g=g, bos=bos, i_b=i_b, i_h=i_h, T_seq=T_seq, HV=HV, IS_VARLEN=IS_VARLEN)
                b_g_last = tl.load(g_base + last_idx).to(tl.float32)
            else:
                g_base = g + bos * HV + i_h
                b_g_last = tl.load(g_base + last_idx * HV).to(tl.float32)
            p_g = _g_row_ptr(g_base, T_cur, i_t * BT, BT, G_T_CONTIG, HV)
            b_g = mload(p_g, m_rows, MASK_DMA).to(tl.float32)
        if USE_G_GAMMA:
            b_gamma = tl.load(g_gamma + i_h)
            b_g = b_gamma * (tl.arange(0, BT) + 1).to(tl.float32)
            b_g_last = b_gamma * min(BT, T_cur - i_t * BT)

        m_A = (rows[:, None] >= rows[None, :]) & (m_rows[:, None] & m_rows)

        b_ds = tl.zeros([BT, BT], dtype=tl.float32)
        for i_v in range(tl.cdiv(V, BV)):
            o_v = i_v * BV + tl.arange(0, BV)
            m_v = (o_v >= 0) & (o_v < V)
            m_p_v = m_rows[:, None] & m_v[None, :]
            p_v = v_ptr + row_base * stride_v + rows[:, None] * stride_v + o_v[None, :]
            p_do = do_ptr + row_base * stride_v + rows[:, None] * stride_v + o_v[None, :]
            b_v = mload(p_v, m_p_v, MASK_DMA)
            b_do = mload(p_do, m_p_v, MASK_DMA)
            b_ds = tl.dot(b_do, tl.trans(b_v), b_ds, allow_tf32=False)

        if USE_G or USE_G_GAMMA:
            b_ds = tl.where(m_A, b_ds * exp2(b_g[:, None] - b_g[None, :]), 0) * scale
        else:
            b_ds = b_ds * m_A.to(tl.float32) * scale
        b_ds_keep = b_ds.to(q.dtype.element_ty)

        for i_k in range(tl.cdiv(K, BK)):
            b_dq = tl.zeros([BT, BK], dtype=tl.float32)
            b_dk = tl.zeros([BT, BK], dtype=tl.float32)
            if USE_DW:
                b_dw = tl.zeros([BT, BK], dtype=tl.float32)

            for i_v in range(tl.cdiv(V, BV)):
                o_v = i_v * BV + tl.arange(0, BV)
                m_v = (o_v >= 0) & (o_v < V)
                m_p_v = m_rows[:, None] & m_v[None, :]
                p_v = v_ptr + row_base * stride_v + rows[:, None] * stride_v + o_v[None, :]
                p_do = do_ptr + row_base * stride_v + rows[:, None] * stride_v + o_v[None, :]
                if STATE_V_FIRST:
                    o_k = i_k * BK + tl.arange(0, BK)
                    m_k = (o_k >= 0) & (o_k < K)
                    m_p_h = m_v[:, None] & m_k[None, :]
                    p_h = h_ptr + o_v[:, None] * K + o_k[None, :]
                    p_dh = dh_ptr + o_v[:, None] * K + o_k[None, :]
                else:
                    o_k = i_k * BK + tl.arange(0, BK)
                    m_k = (o_k >= 0) & (o_k < K)
                    m_p_h = m_v[:, None] & m_k[None, :]
                    p_h = h_ptr + o_v[:, None] + o_k[None, :] * V
                    p_dh = dh_ptr + o_v[:, None] + o_k[None, :] * V
                b_v = mload(p_v, m_p_v, MASK_DMA)
                b_do = mload(p_do, m_p_v, MASK_DMA)
                b_h = mload(p_h, m_p_h, MASK_DMA)
                b_dh = mload(p_dh, m_p_h, MASK_DMA)
                b_dq = tl.dot(b_do, b_h.to(b_do.dtype), b_dq, allow_tf32=False)
                b_dk = tl.dot(b_v, b_dh.to(b_v.dtype), b_dk, allow_tf32=False)
                if USE_DW:
                    p_dv = dv_ptr + row_base * stride_v + rows[:, None] * stride_v + o_v[None, :]
                    b_dv = mload(p_dv, m_p_v, MASK_DMA)
                    b_dw = tl.dot(b_dv.to(b_h.dtype), b_h.to(b_h.dtype), b_dw, allow_tf32=False)

            if USE_DW:
                o_k = i_k * BK + tl.arange(0, BK)
                m_k = (o_k >= 0) & (o_k < K)
                m_p_dw = m_rows[:, None] & m_k[None, :]
                p_dw = dw_ptr + row_base * stride_hk + rows[:, None] * stride_hk + o_k[None, :]
                mstore(p_dw, -b_dw.to(p_dw.dtype.element_ty), m_p_dw, MASK_DMA)

            o_k = i_k * BK + tl.arange(0, BK)
            m_k = (o_k >= 0) & (o_k < K)
            m_p_q = m_rows[:, None] & m_k[None, :]
            p_q = q_ptr + row_base * stride_qk + rows[:, None] * stride_qk + o_k[None, :]
            p_k = k_ptr + row_base * stride_qk + rows[:, None] * stride_qk + o_k[None, :]
            b_q = mload(p_q, m_p_q, MASK_DMA)
            b_k = mload(p_k, m_p_q, MASK_DMA)

            if USE_G or USE_G_GAMMA:
                b_dq = b_dq * exp2(b_g)[:, None] * scale
                b_dk = b_dk * tl.where(m_rows, exp2(-b_g + b_g_last), 0)[:, None]
                if USE_G:
                    # Padding lanes of the [BT, BK] tile are outside K and can be NaN.
                    # They are masked out of dk, but a raw sum would still poison dg.
                    b_dk_m = tl.where(m_p_q, b_dk, 0)
                    b_k_m = tl.where(m_p_q, b_k.to(tl.float32), 0)
                    b_dg_last = tl.sum(b_dk_m * b_k_m)
                b_dq = tl.dot(b_ds_keep, b_k, b_dq, allow_tf32=False)
                b_dk = tl.dot(tl.trans(b_ds_keep), b_q, b_dk, allow_tf32=False)
            else:
                b_dq = b_dq * scale + tl.dot(b_ds_keep, b_k, allow_tf32=False)
                b_dk = tl.dot(tl.trans(b_ds_keep), b_q, b_dk, allow_tf32=False)

            p_dq = dq_ptr + row_base * stride_hk + rows[:, None] * stride_hk + o_k[None, :]
            p_dk = dk_ptr + row_base * stride_hk + rows[:, None] * stride_hk + o_k[None, :]
            mstore(p_dq, b_dq.to(p_dq.dtype.element_ty), m_p_q, MASK_DMA)
            mstore(p_dk, b_dk.to(p_dk.dtype.element_ty), m_p_q, MASK_DMA)
            if USE_G:
                b_q_f = tl.where(m_p_q, b_q.to(tl.float32), 0)
                b_k_f = tl.where(m_p_q, b_k.to(tl.float32), 0)
                b_dg = tl.sum(tl.where(m_p_q, b_dq, 0) * b_q_f, axis=1) - tl.sum(tl.where(m_p_q, b_dk, 0) * b_k_f, axis=1)
                m_before_last = rows < (min(BT, T_cur - i_t * BT) - 1)
                b_dg = tl.where(m_before_last, b_dg, b_dg + b_dg_last)
                dg_k = dg_head + tl.cast(i_k, tl.int64) * tl.cast(B, tl.int64) * tl.cast(T_seq, tl.int64) * HV
                p_dg = (dg_k + row_base * HV) + rows * HV
                mstore(p_dg, b_dg.to(p_dg.dtype.element_ty), m_rows, MASK_DMA)


@triton.jit(do_not_specialize=['T', 'task_num', 'num_core'])
def chunk_dg_bwd_kernel_hdh(
    h,
    dh,
    g,
    dg,
    cu_seqlens,
    chunk_indices,
    T,
    task_num,
    num_core,
    B: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    G_T_CONTIG: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    MASK_DMA: tl.constexpr,
):
    """Compute the final-token gate contribution from h and dh on vector cores.

    A separate vector kernel avoids the scalarized fp32 reduction in mixed Cube kernels.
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
            i_tg = i_t
            i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
            bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
            T_cur = (eos - bos).to(tl.int32)
        else:
            NT = tl.cdiv(T_seq, BT)
            i_tg = tl.cast(i_b, tl.int64) * NT + i_t
            bos = tl.cast(i_b, tl.int64) * T_seq

        h_ptr = h + (tl.cast(i_tg, tl.int64) * HV + i_h) * K * V
        dh_ptr = dh + (tl.cast(i_tg, tl.int64) * HV + i_h) * K * V
        last_idx = min(tl.cast(i_t, tl.int64) * BT + BT, T_cur) - 1
        if G_T_CONTIG:
            g_base = _g_contig_base(g=g, bos=bos, i_b=i_b, i_h=i_h, T_seq=T_seq, HV=HV, IS_VARLEN=IS_VARLEN)
            b_g_last = tl.load(g_base + last_idx).to(tl.float32)
        else:
            g_base = g + bos * HV + i_h
            b_g_last = tl.load(g_base + tl.cast(last_idx, tl.int64) * HV).to(tl.float32)

        if STATE_V_FIRST:
            b_acc = tl.zeros((BV, BK), tl.float32)
        else:
            b_acc = tl.zeros((BK, BV), tl.float32)
        for i_k in range(tl.cdiv(K, BK)):
            for i_v in range(tl.cdiv(V, BV)):
                if STATE_V_FIRST:
                    o_v = i_v * BV + tl.arange(0, BV)
                    m_v = (o_v >= 0) & (o_v < V)
                    o_k = i_k * BK + tl.arange(0, BK)
                    m_k = (o_k >= 0) & (o_k < K)
                    m_p_h = m_v[:, None] & m_k[None, :]
                    p_h = h_ptr + o_v[:, None] * K + o_k[None, :]
                    p_dh = dh_ptr + o_v[:, None] * K + o_k[None, :]
                else:
                    o_v = i_v * BV + tl.arange(0, BV)
                    m_v = (o_v >= 0) & (o_v < V)
                    o_k = i_k * BK + tl.arange(0, BK)
                    m_k = (o_k >= 0) & (o_k < K)
                    # Sum is layout-invariant; load the V-contiguous [BK, BV] tile.
                    m_p_h = m_k[:, None] & m_v[None, :]
                    p_h = h_ptr + o_k[:, None] * V + o_v[None, :]
                    p_dh = dh_ptr + o_k[:, None] * V + o_v[None, :]
                b_h = mload(p_h, m_p_h, MASK_DMA).to(tl.float32)
                b_dh = mload(p_dh, m_p_h, MASK_DMA).to(tl.float32)
                if MASK_DMA:
                    b_h = tl.where(m_p_h, b_h, 0)
                    b_dh = tl.where(m_p_h, b_dh, 0)
                b_acc += b_h * b_dh
        acc = tl.sum(b_acc)

        dg_ptr = dg + bos * HV + i_h
        p_last = dg_ptr + tl.cast(last_idx, tl.int64) * HV
        tl.store(p_last, tl.load(p_last) + acc * exp2(b_g_last))


@triton.jit(do_not_specialize=['T'])
def chunk_dg_bwd_kernel(
    q,
    k,
    v,
    g,
    h,
    dh,
    dq_f32,
    dk_f32,
    dg,
    cu_seqlens,
    chunk_indices,
    B: tl.constexpr,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    G_T_CONTIG: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    K_OFFSET: tl.constexpr,
    NT_OFFSET: tl.constexpr,
    BH_OFFSET: tl.constexpr,
):
    """dg kernel: b_dg_last + sum(dq*q) - sum(dk*k) from fp32 scratch."""
    i_k = tl.program_id(0) + K_OFFSET
    i_t = tl.program_id(1) + NT_OFFSET
    i_bh = tl.program_id(2) + BH_OFFSET
    i_b, i_h = i_bh // HV, i_bh % HV
    T_seq = T

    n_tokens = B * T
    if IS_VARLEN:
        i_tg = i_t
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = (eos - bos).to(tl.int32)
    else:
        NT = tl.cdiv(T, BT)
        i_tg = tl.cast(i_b, tl.int64) * NT + i_t
        bos = tl.cast(i_b, tl.int64) * T

    v += (bos * HV + i_h) * V
    h += (tl.cast(i_tg, tl.int64) * HV + i_h) * K * V
    dh += (tl.cast(i_tg, tl.int64) * HV + i_h) * K * V
    q += (bos * H + i_h // (HV // H)) * K
    k += (bos * H + i_h // (HV // H)) * K
    dq_f32 += (bos * HV + i_h) * K
    dk_f32 += (bos * HV + i_h) * K
    dg += i_k * n_tokens * HV
    dg += bos * HV + i_h
    if G_T_CONTIG:
        g_base = _g_contig_base(g=g, bos=bos, i_b=i_b, i_h=i_h, T_seq=T_seq, HV=HV, IS_VARLEN=IS_VARLEN)
    else:
        g += bos * HV + i_h
        g_base = g

    o_i = tl.arange(0, BC)
    n_sub = BT // BC
    last_idx = min(tl.cast(i_t, tl.int64) * BT + BT, T) - 1
    if G_T_CONTIG:
        b_g_last = tl.load(g_base + last_idx).to(tl.float32)
    else:
        b_g_last = tl.load(g + tl.cast(last_idx, tl.int64) * HV).to(tl.float32)

    b_dg_last = 0.0
    for i_v in range(tl.cdiv(V, BV)):
        if STATE_V_FIRST:
            o_v = i_v * BV + tl.arange(0, BV)
            m_v = (o_v >= 0) & (o_v < V)
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = (o_k >= 0) & (o_k < K)
            m_p_h = m_v[:, None] & m_k[None, :]
            p_h = h + o_v[:, None] * K + o_k[None, :]
            p_dh = dh + o_v[:, None] * K + o_k[None, :]
        else:
            o_v = i_v * BV + tl.arange(0, BV)
            m_v = (o_v >= 0) & (o_v < V)
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = (o_k >= 0) & (o_k < K)
            m_p_h = m_v[:, None] & m_k[None, :]
            p_h = h + o_v[:, None] + o_k[None, :] * V
            p_dh = dh + o_v[:, None] + o_k[None, :] * V
        b_h = tl.load(p_h, mask=m_p_h, other=0)
        b_dh = tl.load(p_dh, mask=m_p_h, other=0)
        # Strided K lanes past the head still read as NaN. other=0 does not
        # clear them, and a raw sum poisons the last-token gate gradient.
        b_h = tl.where(m_p_h, b_h, 0)
        b_dh = tl.where(m_p_h, b_dh, 0)
        b_dg_last += tl.sum(b_h.to(tl.float32) * b_dh.to(tl.float32))

    b_dg_last *= exp2(b_g_last)

    for c in range(n_sub):
        i_tc_c = tl.cast(i_t, tl.int64) * BT + c * BC
        m_c = (i_tc_c + o_i) < T
        b_dk_pre = tl.zeros([BC, BK], dtype=tl.float32)
        for i_v in range(tl.cdiv(V, BV)):
            o_t = i_tc_c + tl.arange(0, BC)
            m_t = (o_t >= 0) & (o_t < T)
            o_v = i_v * BV + tl.arange(0, BV)
            m_v = (o_v >= 0) & (o_v < V)
            m_p_v = m_t[:, None] & m_v[None, :]
            p_v = v + o_t[:, None] * (HV * V) + o_v[None, :]
            if STATE_V_FIRST:
                o_k = i_k * BK + tl.arange(0, BK)
                m_k = (o_k >= 0) & (o_k < K)
                m_p_dh = m_v[:, None] & m_k[None, :]
                p_dh = dh + o_v[:, None] * K + o_k[None, :]
            else:
                o_k = i_k * BK + tl.arange(0, BK)
                m_k = (o_k >= 0) & (o_k < K)
                m_p_dh = m_v[:, None] & m_k[None, :]
                p_dh = dh + o_v[:, None] + o_k[None, :] * V
            b_v = tl.load(p_v, mask=m_p_v, other=0)
            b_dh = tl.load(p_dh, mask=m_p_dh, other=0)
            b_dh = tl.where(m_p_dh, b_dh, 0)
            b_dk_pre = tl.dot(b_v.to(tl.float32), b_dh.to(tl.float32), b_dk_pre, allow_tf32=False)

        o_t = i_tc_c + tl.arange(0, BC)
        m_t = (o_t >= 0) & (o_t < T)
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = (o_k >= 0) & (o_k < K)
        m_p_k_c = m_t[:, None] & m_k[None, :]
        p_k_c = k + o_t[:, None] * (H * K) + o_k[None, :]
        b_k_c = tl.load(p_k_c, mask=m_p_k_c, other=0)
        p_gc = _g_row_ptr(g_base, T, i_tc_c, BC, G_T_CONTIG, HV)
        b_gc = tl.load(p_gc, mask=m_t, other=0).to(tl.float32)
        b_dk_pre = b_dk_pre * tl.where(m_c, exp2(-b_gc + b_g_last), 0)[:, None]
        # Same NaN lanes as the h/dh sum: drop them before the K reduction.
        b_dk_pre = tl.where(m_p_k_c, b_dk_pre, 0)
        b_k_f = tl.where(m_p_k_c, b_k_c.to(tl.float32), 0)
        b_dg_last += tl.sum(b_dk_pre * b_k_f)

    for r in range(n_sub):
        i_tc_r = tl.cast(i_t, tl.int64) * BT + r * BC
        o_t = i_tc_r + tl.arange(0, BC)
        m_t = (o_t >= 0) & (o_t < T)
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = (o_k >= 0) & (o_k < K)
        m_p_dq_r = m_t[:, None] & m_k[None, :]
        p_dq_r = dq_f32 + o_t[:, None] * (HV * K) + o_k[None, :]
        p_dk_r = dk_f32 + o_t[:, None] * (HV * K) + o_k[None, :]
        p_q_r = q + o_t[:, None] * (H * K) + o_k[None, :]
        p_k_r = k + o_t[:, None] * (H * K) + o_k[None, :]
        b_dq_r = tl.load(p_dq_r, mask=m_p_dq_r, other=0)
        b_dk_r = tl.load(p_dk_r, mask=m_p_dq_r, other=0)
        b_q_r = tl.load(p_q_r, mask=m_p_dq_r, other=0).to(tl.float32)
        b_k_r = tl.load(p_k_r, mask=m_p_dq_r, other=0).to(tl.float32)
        b_dq_r = tl.where(m_p_dq_r, b_dq_r, 0)
        b_dk_r = tl.where(m_p_dq_r, b_dk_r, 0)
        b_q_r = tl.where(m_p_dq_r, b_q_r, 0)
        b_k_r = tl.where(m_p_dq_r, b_k_r, 0)
        b_dg_r = tl.sum(b_dq_r * b_q_r, axis=1) - tl.sum(b_dk_r * b_k_r, axis=1)
        o_row = i_tc_r + o_i
        b_dg_r = tl.where(o_row < last_idx, b_dg_r, b_dg_r + b_dg_last)
        p_dg_r = dg + o_t * HV
        tl.store(p_dg_r, b_dg_r.to(p_dg_r.dtype.element_ty), mask=m_t)


@register(chunk_bwd_dv_local, backend=TritonAscendBackend)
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
) -> torch.Tensor:
    B, T, H, K, V, HV = *k.shape, do.shape[-1], do.shape[2]
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens=cu_seqlens, chunk_size=BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    if scale is None:
        scale = k.shape[-1] ** -0.5
    # Keep scale a runtime fp32. A Python int is specialized into the dot.
    scale = float(scale)
    if cu_seqlens is None and T >= 8 * BT and T % BT:
        T_pad = triton.cdiv(T, BT) * BT
        dv = chunk_bwd_dv_local_npu(
            q=_pad_dense_tail_tokens(q, T_pad),
            k=_pad_dense_tail_tokens(k, T_pad),
            do=_pad_dense_tail_tokens(do, T_pad),
            g=_pad_dense_tail_tokens(g, T_pad, repeat_last=True),
            g_gamma=g_gamma,
            A=_pad_dense_tail_tokens(A, T_pad),
            scale=scale,
            chunk_size=BT,
            chunk_indices=chunk_indices,
        )
        return dv[:, :T].contiguous()
    # Keep the selector's BK/BV. Zero-pad a ragged head onto that tile so the
    # unmasked kernel runs, then slice dv back to the caller's V.
    V_orig = V
    if cu_seqlens is None and T % BT == 0:
        k_pad = triton.next_power_of_2(K)
        v_pad = triton.next_power_of_2(V)
        if k_pad <= 256 and v_pad <= 256 and (k_pad != K or v_pad != V):
            if k_pad != K:
                q = torch.nn.functional.pad(q, (0, k_pad - K))
                k = torch.nn.functional.pad(k, (0, k_pad - K))
            if v_pad != V:
                do = torch.nn.functional.pad(do, (0, v_pad - V))
            K, V = k_pad, v_pad

    use_g = g is not None
    use_g_gamma = g_gamma is not None
    masked_launch = time_axis_needs_mask(T, BT, cu_seqlens)
    full_tiles = _get_dv_full_tiles(BT=BT, K=K, V=V)
    if masked_launch and max(K, V) > 64 and full_tiles is not None:
        full_tiles = min(full_tiles[0], 32), min(full_tiles[1], 32)
    use_full = full_tiles is not None
    if use_full:
        BK, BV = full_tiles
        bwd_kernel = chunk_dv_local_bwd_kernel_full
    else:
        BC = _get_bc(BT=BT, K=K, V=V)
        BK = _get_bk(K=K, BC=BC)
        BV = _get_bv(V=V, BC=BC)
        bwd_kernel = chunk_dv_local_bwd_kernel
    if not use_g and not use_g_gamma and not use_full:
        g_arg = torch.zeros(B, T, HV, dtype=torch.float32, device=q.device)
        use_g = True
        g_t_contig = False
    elif use_g:
        g_arg, g_t_contig = _g_npu_arg(g=g, HV=HV)
    else:
        g_arg = q
        g_t_contig = False

    dv = torch.empty_like(do)
    kernel_kwargs = {
        'q': q,
        'k': k,
        'g': g_arg,
        'g_gamma': g_gamma,
        'do': do,
        'dv': dv,
        'cu_seqlens': cu_seqlens,
        'chunk_indices': chunk_indices,
        'scale': scale,
        'T': T,
        'H': H,
        'HV': HV,
        'K': K,
        'V': V,
        'BT': BT,
        'BK': BK,
        'BV': BV,
        'USE_G': use_g,
        'USE_G_GAMMA': use_g_gamma,
        'G_T_CONTIG': g_t_contig,
        'IS_VARLEN': cu_seqlens is not None,
    }
    if use_full:
        num_core = get_npu_properties()["num_aicore"]
        if cu_seqlens is not None and not torch.npu.is_current_stream_capturing():
            passes = _varlen_chunk_passes(cu_seqlens, chunk_indices, BT)
        else:
            passes = [(chunk_indices, cu_seqlens is not None or T % BT != 0)]
        for pass_indices, time_tail in passes:
            pass_chunks = len(pass_indices) if cu_seqlens is not None else NT
            pass_task_num = pass_chunks * B * HV
            pass_num_core = min(num_core, max(1, pass_task_num))
            pass_kwargs = {
                **kernel_kwargs,
                'chunk_indices': pass_indices,
                'MASK_DMA': need_dma_mask(
                    T, BT, K, BK, V, BV, cu_seqlens is not None, cu_seqlens, time_dma=time_tail,
                ),
                'B': B,
                'task_num': pass_task_num,
                'num_core': pass_num_core,
            }
            bwd_kernel[(pass_num_core,)](**pass_kwargs, **ascend_compile_kwargs())
    else:
        kernel_kwargs.update(BC=BC, NT_OFFSET=0, BH_OFFSET=0)
        launch_grid_chunked(
            kernel=bwd_kernel,
            grid=(NT, B * HV),
            offset_keys=('NT_OFFSET', 'BH_OFFSET'),
            kernel_kwargs=kernel_kwargs,
            budget=ASCEND_MAX_GRID_DIM,
        )
    if V_orig != V:
        dv = dv[..., :V_orig].contiguous()
    return dv


@triton.jit(do_not_specialize=['T', 'tasks', 'dense_len'])
def _dqkwg_two_stage(
    q, k, v, do, dv, h, dh, g, dq, dk, dw, dg, ds, partial,
    cu, indices, offsets, scale, T, tasks, dense_len,
    H: tl.constexpr, HV: tl.constexpr, BT: tl.constexpr, D: tl.constexpr,
    V_FIRST: tl.constexpr, TAIL: tl.constexpr, FIRST: tl.constexpr,
):
    """Compute dw and gated scores first, then reuse the scores for dq and dk."""
    rows = tl.arange(0, BT)
    cols = tl.arange(0, D)
    state = cols[:, None] * D + cols[None, :]
    for task in tl.range(tl.program_id(0), tasks, tl.num_programs(0)):
        chunk, head = task // HV, task % HV
        if cu is not None:
            seq = tl.load(indices + 2 * chunk).to(tl.int32)
            local = tl.load(indices + 2 * chunk + 1).to(tl.int32)
            start = tl.load(cu + seq).to(tl.int64) + local * BT
            end = tl.load(cu + seq + 1).to(tl.int64)
            chunk = tl.load(offsets + seq).to(tl.int64) + local
        elif TAIL:
            batch, local = chunk // tl.cdiv(dense_len, BT), chunk % tl.cdiv(dense_len, BT)
            start = batch.to(tl.int64) * dense_len + local * BT
            end = (batch + 1) * dense_len
        else:
            start = chunk.to(tl.int64) * BT
            end = start + BT
        gate = head * T + start
        valid = rows < (end - start).to(tl.int32)
        mask = valid[:, None] & (cols[None, :] < D)
        token = start + rows[:, None]
        off = (token * HV + head) * D + cols[None, :]
        idx = chunk.to(tl.int64) * HV + head
        p_state = idx * D * D + state
        p_ds = ds + task.to(tl.int64) * BT * BT + rows[:, None] * BT + rows[None, :]
        # Each chunk-head stores BT key contributions and D state contributions.
        p_last = partial + idx * (BT + D)
        gates = mload(g + gate + rows, valid, TAIL).to(tl.float32)
        b_h = tl.load(h + p_state)
        if not V_FIRST:
            b_h = tl.trans(b_h)
        if FIRST:
            b_dw = tl.dot(mload(dv + off, mask, TAIL), b_h)
            mstore(dw + off, -b_dw.to(dw.dtype.element_ty), mask, TAIL)
            b_do = mload(do + off, mask, TAIL)
            b_v = mload(v + off, mask, TAIL)
            score = tl.dot(b_do, tl.trans(b_v))
            # Combining boolean masks at BT=16 gives VAND a misaligned 16-byte UB stride on A3.
            causal_rows = tl.where(valid, rows, -1) if TAIL else rows
            causal = causal_rows[:, None] >= rows[None, :]
            score = tl.where(causal, score * exp2(gates[:, None] - gates[None, :]), 0) * scale
            tl.store(p_ds, score.to(ds.dtype.element_ty))
            for part in range(D // BT):
                r = part * BT + rows
                pos = idx * D * D + r[:, None] * D + cols[None, :]
                prod = tl.load(h + pos).to(tl.float32) * tl.load(dh + pos).to(tl.float32)
                tl.store(p_last + BT + r, tl.sum(prod, axis=1))
        else:
            qoff = (token * H + head // (HV // H)) * D + cols[None, :]
            # Write grouped heads in separate planes for a contiguous pairwise sum.
            grad = tl.cast(head % (HV // H), tl.int64) * T * H * D + qoff
            b_q = mload(q + qoff, mask, TAIL)
            b_k = mload(k + qoff, mask, TAIL)
            b_ds = tl.load(p_ds)
            b_do = mload(do + off, mask, TAIL)
            b_dq = tl.dot(b_do, b_h) * exp2(gates)[:, None] * scale
            b_dq = tl.dot(b_ds, b_k, b_dq)
            mstore(dq + grad, b_dq.to(dq.dtype.element_ty), mask, TAIL)
            dgq = tl.sum(b_dq * b_q.to(tl.float32), axis=1)

            length = min(end - start, BT) if TAIL else BT
            last = tl.load(g + gate + length - 1).to(tl.float32)
            b_v = mload(v + off, mask, TAIL)
            b_dh = tl.load(dh + p_state)
            b_dk = tl.dot(b_v, b_dh if V_FIRST else tl.trans(b_dh)) * exp2(last - gates)[:, None]
            tl.store(p_last + rows, tl.sum(b_dk * b_k.to(tl.float32), axis=1))
            b_dk = tl.dot(tl.trans(b_ds), b_q, b_dk)
            mstore(dk + grad, b_dk.to(dk.dtype.element_ty), mask, TAIL)
            mstore(dg + gate + rows, dgq - tl.sum(b_dk * b_k.to(tl.float32), axis=1), valid, TAIL)


@triton.jit(do_not_specialize=['T', 'dense_len'])
def _finish_dg(
    partial, dg, g, cu, indices, T, dense_len,
    HV: tl.constexpr, BT: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr,
):
    """Reduce the BT-wide row sums on Vector cores, outside the mixed kernel."""
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    p = partial + idx[:, None] * (BT + D) + tl.arange(0, BT)[None, :]
    dk_last = tl.sum(tl.load(p), axis=1)
    hdh = tl.sum(tl.load(p + BT), axis=1)
    for part in tl.static_range(1, D // BT):
        hdh += tl.sum(tl.load(p + (part + 1) * BT), axis=1)
    chunk = idx // HV
    if cu is not None:
        seq = tl.load(indices + 2 * chunk)
        local = tl.load(indices + 2 * chunk + 1)
        end = tl.minimum(tl.load(cu + seq) + (local + 1) * BT, tl.load(cu + seq + 1))
        last = idx % HV * T + end - 1
    elif dense_len is not None:
        nt = tl.cdiv(dense_len, BT)
        end = chunk // nt * dense_len + tl.minimum((chunk % nt + 1) * BT, dense_len)
        last = idx % HV * T + end - 1
    else:
        last = idx % HV * T + (chunk + 1) * BT - 1
    tl.store(dg + last, tl.load(dg + last) + dk_last + hdh * exp2(tl.load(g + last)))


@register(chunk_bwd_dqkwg, backend=TritonAscendBackend)
@input_guard
def chunk_bwd_dqkwg_npu(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    do: torch.Tensor,
    h: torch.Tensor,
    dh: torch.Tensor,
    w: torch.Tensor | None = None,
    g: torch.Tensor | None = None,
    g_gamma: torch.Tensor | None = None,
    dv: torch.Tensor | None = None,
    scale: float | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    B, T, H, K, V, HV = *k.shape, v.shape[-1], v.shape[2]
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens=cu_seqlens, chunk_size=BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    if scale is None:
        scale = K ** -0.5
    scale = float(scale)
    # Avoid extra launches for small workloads on A3. The Vector
    # reduction needs a power-of-two block that divides the task count.
    tasks = B * NT * HV
    block = min(32, tasks & -tasks)
    dense_len = T if cu_seqlens is None and T % BT else None
    passes = None
    if (
        16 <= BT <= 64 and triton.next_power_of_2(BT) == BT
        and K == V and BT <= K <= 128 and triton.next_power_of_2(K) == K and HV % H == 0
        and B * T * HV >= 16384 and tasks > 0 and tasks // block <= ASCEND_MAX_GRID_DIM
        and not is_ascend_950 and not torch.npu.is_current_stream_capturing()
        and g is not None and g_gamma is None and w is not None and dv is not None
        and all(x.dtype == torch.bfloat16 for x in (q, k, v, do, h, dh, dv, w))
    ):
        if cu_seqlens is not None:
            passes = _varlen_chunk_passes(cu_seqlens, chunk_indices, BT)
        else:
            passes = [(None, dense_len is not None)]
    # Avoid reading sentinel entries in padded chunk schedules.
    if passes and (cu_seqlens is None or sum(len(indices) for indices, _ in passes) == NT):
        gates = g.reshape(B * T, HV).T.contiguous()
        dq, dk, dw = (torch.empty_like(v) for _ in range(3))
        dg = torch.empty_like(gates, dtype=torch.float32)
        partial = dg.new_empty(tasks, BT + K)
        offsets = prepare_chunk_offsets(cu_seqlens, BT) if cu_seqlens is not None else None
        cores = get_npu_properties()['num_aicore']
        for indices, tail in passes:
            count = len(indices) * HV if indices is not None else tasks
            ds = q.new_empty(count, BT, BT)
            for first in (True, False):
                _dqkwg_two_stage[(min(count, cores),)](
                    q, k, v, do, dv, h, dh, gates, dq, dk, dw, dg, ds, partial,
                    cu_seqlens, indices, offsets, scale, B * T, count, dense_len,
                    H, HV, BT, K, state_v_first, tail, first,
                    enable_ubuf_saving=False, unit_flag=True, enable_preload=True,
                )
            del ds
        # Aligned sequences have the same terminal positions as one dense sequence.
        tails = cu_seqlens if any(tail for _, tail in passes) else None
        _finish_dg[(tasks // block,)](partial, dg, gates, tails, chunk_indices, B * T, dense_len, HV, BT, K, block)
        if HV == 2 * H:
            dq = torch.add(*dq.view(2, B, T, H, K).unbind(0))
            dk = torch.add(*dk.view(2, B, T, H, K).unbind(0))
        elif HV != H:
            dq = dq.view(HV // H, B, T, H, K).sum(0)
            dk = dk.view(HV // H, B, T, H, K).sum(0)
        return dq, dk, dw, dg.T.contiguous().view(B, T, HV)

    # Same pad as dv_local: a ragged head would mask the BK/BV already chosen
    # for the aligned power-of-two case. Slice dq/dk/dw back after the launch.
    K_orig = K
    if cu_seqlens is None and T % BT == 0:
        k_pad = triton.next_power_of_2(K)
        v_pad = triton.next_power_of_2(V)
        if k_pad <= 256 and v_pad <= 256 and (k_pad != K or v_pad != V):
            if k_pad != K:
                q = torch.nn.functional.pad(q, (0, k_pad - K))
                k = torch.nn.functional.pad(k, (0, k_pad - K))
                if w is not None:
                    w = torch.nn.functional.pad(w, (0, k_pad - K))
            if v_pad != V:
                v = torch.nn.functional.pad(v, (0, v_pad - V))
                do = torch.nn.functional.pad(do, (0, v_pad - V))
                if dv is not None:
                    dv = torch.nn.functional.pad(dv, (0, v_pad - V))
            if state_v_first:
                h = torch.nn.functional.pad(h, (0, k_pad - h.shape[-1], 0, v_pad - h.shape[-2]))
                dh = torch.nn.functional.pad(dh, (0, k_pad - dh.shape[-1], 0, v_pad - dh.shape[-2]))
            else:
                h = torch.nn.functional.pad(h, (0, v_pad - h.shape[-1], 0, k_pad - h.shape[-2]))
                dh = torch.nn.functional.pad(dh, (0, v_pad - dh.shape[-1], 0, k_pad - dh.shape[-2]))
            K, V = k_pad, v_pad

    use_dw = w is not None
    # ungated full-BT fails on a Cube-to-Cube tl.trans copy; gated paths flush ds through vector exp2.
    use_portable_lowering = g is None and g_gamma is not None and _use_portable_lowering()
    masked_launch = time_axis_needs_mask(T, BT, cu_seqlens)
    # wider tiles require the unmasked, uniform 16-bit live set.
    allow_wide_key_tiles = (
        K >= 128
        and BT == 64
        and not masked_launch
        and g is not None
        and g_gamma is None
        and q.dtype in (torch.float16, torch.bfloat16)
        and all(tensor is None or tensor.dtype == q.dtype for tensor in (k, v, do, h, dh, w, dv))
    )
    full_tiles = None if use_portable_lowering else _get_dqkwg_full_tiles(
        BT=BT, K=K, V=V, use_dw=use_dw, allow_wide_key_tiles=allow_wide_key_tiles,
    )
    if not use_portable_lowering and masked_launch and max(K, V) > 64 and full_tiles is not None:
        full_tiles = min(full_tiles[0], 32), min(full_tiles[1], 32)
    use_full = full_tiles is not None and (g is not None or g_gamma is not None)
    if use_full:
        BK, BV = full_tiles
        # gamma and masked loads keep extra buffers beyond the unmasked scalar-gate estimate.
        if g_gamma is not None:
            BK, BV = min(BK, 32), min(BV, 32)
        elif need_dma_mask(T, BT, K, BK, V, BV, cu_seqlens is not None, cu_seqlens):
            BV = min(BV, 32)
        dqkwg_kernel = chunk_dqkwg_bwd_kernel_full
    else:
        BC = _get_bc(BT=BT, K=K, V=V)
        BK = _get_bk(K=K, BC=BC)
        BV = _get_bv(V=V, BC=BC)
        if use_portable_lowering:
            BV = min(BV, 32)
        dqkwg_kernel = chunk_dqkwg_bwd_kernel
        dq_f32 = torch.empty(B, T, HV, K, dtype=torch.float32, device=q.device)
        dk_f32 = torch.empty(B, T, HV, K, dtype=torch.float32, device=q.device)
    NK = triton.cdiv(K, BK)
    if g is not None:
        g_arg, g_t_contig = _g_npu_arg(g=g, HV=HV)
    else:
        g_arg = q
        g_t_contig = False
    dq = q.new_empty(B, T, HV, K)
    dk = k.new_empty(B, T, HV, K)
    dg = torch.empty(NK, *g.shape, dtype=torch.float32, device=g.device) if g is not None else None
    dw = torch.empty_like(w) if use_dw else None

    dqkwg_kwargs = {
        'q': q,
        'k': k,
        'v': v,
        'g': g_arg,
        'g_gamma': g_gamma,
        'h': h,
        'do': do,
        'dh': dh,
        'dq': dq,
        'dk': dk,
        'dw': dw,
        'dv': dv,
        'cu_seqlens': cu_seqlens,
        'chunk_indices': chunk_indices,
        'scale': scale,
        'T': T,
        'H': H,
        'HV': HV,
        'K': K,
        'V': V,
        'BT': BT,
        'BK': BK,
        'BV': BV,
        'USE_G': g is not None,
        'USE_G_GAMMA': g_gamma is not None,
        'USE_DW': use_dw,
        'G_T_CONTIG': g_t_contig,
        'STATE_V_FIRST': state_v_first,
        'IS_VARLEN': cu_seqlens is not None,
    }
    if use_full:
        dqkwg_kwargs['dg'] = dg if dg is not None else dq
        dqkwg_kwargs['B'] = B
        num_core = get_npu_properties()["num_aicore"]
        if cu_seqlens is not None:
            dqkwg_kwargs['chunk_offsets'] = prepare_chunk_offsets(cu_seqlens, BT)
            if not torch.npu.is_current_stream_capturing():
                passes = _varlen_chunk_passes(cu_seqlens, chunk_indices, BT)
            else:
                passes = [(chunk_indices, True)]
        else:
            dqkwg_kwargs['chunk_offsets'] = None
            passes = [(chunk_indices, T % BT != 0)]
        for pass_indices, time_tail in passes:
            pass_chunks = len(pass_indices) if cu_seqlens is not None else NT
            pass_task_num = pass_chunks * B * HV
            pass_num_core = min(num_core, max(1, pass_task_num))
            pass_kwargs = {
                **dqkwg_kwargs,
                'chunk_indices': pass_indices,
                'MASK_DMA': need_dma_mask(
                    T, BT, K, BK, V, BV, cu_seqlens is not None, cu_seqlens, time_dma=time_tail,
                ),
                'task_num': pass_task_num,
                'num_core': pass_num_core,
            }
            dqkwg_kernel[(pass_num_core,)](**pass_kwargs)
    else:
        dqkwg_kwargs['dq_f32'] = dq_f32
        dqkwg_kwargs['dk_f32'] = dk_f32
        dqkwg_kwargs['BC'] = BC
        dqkwg_kwargs['K_OFFSET'] = 0
        dqkwg_kwargs['NT_OFFSET'] = 0
        dqkwg_kwargs['BH_OFFSET'] = 0
        _launch_bwd_3d_kernel(kernel=dqkwg_kernel, nk=NK, nt=NT, bh_total=B * HV, kernel_kwargs=dqkwg_kwargs)

    if dg is not None and not use_full:
        _launch_bwd_3d_kernel(
            kernel=chunk_dg_bwd_kernel,
            nk=NK,
            nt=NT,
            bh_total=B * HV,
            kernel_kwargs={
                'q': q,
                'k': k,
                'v': v,
                'g': g_arg,
                'h': h,
                'dh': dh,
                'dq_f32': dq_f32,
                'dk_f32': dk_f32,
                'dg': dg,
                'cu_seqlens': cu_seqlens,
                'chunk_indices': chunk_indices,
                'B': B,
                'T': T,
                'H': H,
                'HV': HV,
                'K': K,
                'V': V,
                'BT': BT,
                'BC': BC,
                'BK': BK,
                'BV': BV,
                'G_T_CONTIG': g_t_contig,
                'STATE_V_FIRST': state_v_first,
                'IS_VARLEN': cu_seqlens is not None,
                'K_OFFSET': 0,
                'NT_OFFSET': 0,
                'BH_OFFSET': 0,
            },
        )

    if H != HV:
        dq = dq.view(B, T, H, HV // H, K).sum(3)
        dk = dk.view(B, T, H, HV // H, K).sum(3)
    if dg is not None:
        dg = dg.sum(0)
        if use_full:
            hdh_bk, hdh_bv = _get_hdh_tiles(K=K, V=V)
            num_vec = get_npu_properties()["num_vectorcore"]
            chunk_dg_bwd_kernel_hdh[(num_vec,)](
                h=h,
                dh=dh,
                g=g_arg,
                dg=dg,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                T=T,
                task_num=NT * B * HV,
                num_core=num_vec,
                B=B,
                HV=HV,
                K=K,
                V=V,
                BT=BT,
                BK=hdh_bk,
                BV=hdh_bv,
                G_T_CONTIG=g_t_contig,
                STATE_V_FIRST=state_v_first,
                IS_VARLEN=cu_seqlens is not None,
                MASK_DMA=need_dma_mask(T, BT, K, hdh_bk, V, hdh_bv, cu_seqlens is not None, cu_seqlens),
            )
    if K_orig != K:
        dq = dq[..., :K_orig].contiguous()
        dk = dk[..., :K_orig].contiguous()
        if dw is not None:
            dw = dw[..., :K_orig].contiguous()
    return dq, dk, dw, dg


@triton.heuristics({
    'USE_G': lambda args: args['g'] is not None,
    'USE_G_GAMMA': lambda args: args['g_gamma'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
    # AutoBlockify miscompiles only the fp32 g_gamma dot. 16-bit specializations keep the pass.
    'FP32_OUT': lambda args: args['do'].dtype == torch.float32,
})
@fla_cache_autotune(
    configs=[triton.Config({})],
    key=['H', 'HV', 'K', 'V', 'BT', 'BK', 'BV', 'USE_G', 'USE_G_GAMMA', 'FP32_OUT', 'STATE_V_FIRST'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T', 'PID_OFFSET', 'BH_OFFSET'])
def chunk_bwd_kernel_dv_npu(
    q,
    k,
    g,
    g_gamma,
    do,
    dv,
    dh,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_G_GAMMA: tl.constexpr,
    FP32_OUT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    PID_OFFSET,
    BH_OFFSET,
):
    pid = tl.cast(tl.program_id(0), tl.int64) + PID_OFFSET
    NV = tl.cdiv(V, BV)
    i_v, i_t = pid % NV, pid // NV
    i_bh = tl.cast(tl.program_id(1), tl.int64) + BH_OFFSET
    i_b, i_h = i_bh // HV, i_bh % HV
    if IS_VARLEN:
        i_tg = i_t
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        NT = tl.cdiv(T, BT)
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos = tl.cast(i_b, tl.int64) * T
        eos = bos + T

    b_dv = tl.zeros([BT, BV], dtype=tl.float32)

    q += (bos * H + i_h // (HV // H)) * K
    k += (bos * H + i_h // (HV // H)) * K
    do += (bos * HV + i_h) * V
    dv += (bos * HV + i_h) * V
    dh += (i_tg * HV + i_h).to(tl.int64) * K*V

    row_base, rows, m_t = chunk_token_rows(i_t, T, BT)
    o_v = i_v * BV + tl.arange(0, BV)
    b_A = tl.zeros([BT, BT], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        p_k = k + row_base * (H * K) + rows[:, None] * (H * K) + o_k[None, :]
        p_q = q + row_base * (H * K) + o_k[:, None] + rows[None, :] * (H * K)
        b_q = tl.load(p_q, mask=m_k[:, None] & m_t[None, :], other=0.0)
        b_k = tl.load(p_k, mask=m_t[:, None] & m_k[None, :], other=0.0)
        b_A = tl.dot(b_k, b_q, b_A)
        if STATE_V_FIRST:
            p_dh = dh + o_v[:, None] * K + o_k[None, :]
            b_dh = tl.trans(tl.load(p_dh, mask=(o_v[:, None] < V) & m_k[None, :], other=0.0))
        else:
            p_dh = dh + o_k[:, None] * V + o_v[None, :]
            b_dh = tl.load(p_dh, mask=m_k[:, None] & (o_v[None, :] < V), other=0.0)
        b_dv = tl.dot(b_k, b_dh.to(b_k.dtype), b_dv)

    if USE_G:
        g += bos * HV + i_h
        p_g = g + row_base * HV + rows * HV
        b_g = tl.load(p_g, mask=m_t, other=0.0)
        b_g_last = tl.load(g + tl.cast(min(row_base + BT, T) - 1, tl.int64) * HV)
    if USE_G_GAMMA:
        # The fp32 dot is miscompiled when AutoBlockify stores a 32x32 UB tile into a 32x16 GM slot.
        # A volatile load disables that pass for this specialization only. 16-bit outputs compile with it on.
        if FP32_OUT:
            b_gamma = tl.load(g_gamma + i_h, volatile=True)
        else:
            b_gamma = tl.load(g_gamma + i_h)
        b_g = b_gamma * (tl.arange(0, BT) + 1)
        b_g_last = b_gamma * min(BT, T - row_base)

    m_A = (rows[:, None] <= rows[None, :]) & (m_t[:, None] & m_t)
    if USE_G or USE_G_GAMMA:
        b_A = tl.where(m_A, b_A * exp2(b_g[None, :] - b_g[:, None]) * scale, 0).to(do.dtype.element_ty)
        b_dv *= tl.where(m_t, exp2(-b_g + b_g_last), 0)[:, None]
    else:
        b_A = tl.where(m_A, b_A * scale, 0).to(do.dtype.element_ty)
    p_do = do + row_base * (HV * V) + rows[:, None] * (HV * V) + o_v[None, :]
    p_dv = dv + row_base * (HV * V) + rows[:, None] * (HV * V) + o_v[None, :]
    b_do = tl.load(p_do, mask=m_t[:, None] & (o_v < V)[None, :], other=0.0)
    b_dv = tl.dot(b_A.to(b_do.dtype), b_do, b_dv)
    tl.store(p_dv, b_dv.to(p_dv.dtype.element_ty), mask=m_t[:, None] & (o_v < V)[None, :])


@register(chunk_bwd_dv, backend=TritonAscendBackend)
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
    B, T, H, K, V, HV = *k.shape, do.shape[-1], do.shape[2]
    if q.dtype in (torch.float16, torch.bfloat16):
        # Triton miscompiles masked K-tail iterations into OOB shared-memory access for 16-bit odd K/V (IMA)
        assert K % 2 == 0 and V % 2 == 0, f"chunk_bwd_dv requires even K and V for {q.dtype}, got K={K}, V={V}"
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    BK = min(max(triton.next_power_of_2(K), 16), 32)
    BV = min(max(triton.next_power_of_2(V), 16), 32)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    NV = triton.cdiv(V, BV)
    if scale is None:
        scale = k.shape[-1] ** -0.5

    dv = torch.empty_like(do)
    grid = (NV * NT, B * HV)
    dv_kwargs = dict(
        q=q,
        k=k,
        g=g,
        g_gamma=g_gamma,
        do=do,
        dv=dv,
        dh=dh,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        T=T,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BT=BT,
        BK=BK,
        BV=BV,
        STATE_V_FIRST=state_v_first,
        PID_OFFSET=0,
        BH_OFFSET=0,
    )
    compile_kwargs = ascend_compile_kwargs(
        blacklist_auto_blockify=True) if g_gamma is not None and q.dtype == torch.float32 else {}
    if grid[0] * grid[1] > ASCEND_LAUNCH_BLOCK_BUDGET:
        launch_grid_chunked(
            kernel=chunk_bwd_kernel_dv_npu,
            grid=grid,
            offset_keys=('PID_OFFSET', 'BH_OFFSET'),
            kernel_kwargs=dv_kwargs,
            compile_kwargs=compile_kwargs,
        )
    else:
        chunk_bwd_kernel_dv_npu[grid](**dv_kwargs, **compile_kwargs)
    return dv
