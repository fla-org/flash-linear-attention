# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from __future__ import annotations

import torch
import triton
import triton.language as tl

from fla.backends import TritonAscendBackend, register
from fla.ops.utils.cumsum import chunk_global_cumsum, chunk_local_cumsum
from fla.ops.utils.index import prepare_chunk_indices
from fla.utils import get_multiprocessor_count, input_guard
from fla.utils.ascend_ub_manager import (
    ASCEND_MAX_GRID_DIM,
    compute_grid_limited_tile_size,
    compute_row_tile_block_size,
    compute_ub_block_size,
    iter_axis_launch_chunks,
    max_grid_axis_chunks,
)

_NUM_WARPS = 4
# peak live fp32 tiles: b_s, b_o (and b_z / partial sums for vector/global).
_CUMSUM_SCALAR_MEM_MULT = 3.0
# b_s, b_c, b_z, plus tl.cumsum multi-buffer on [BT, BS] tiles.
_CUMSUM_VECTOR_MEM_MULT = 8.0
_CUMSUM_SAFETY_MARGIN = 0.85
_FALLBACK_BT_GLOBAL = 32
_FALLBACK_BS_LOCAL = 32
_FALLBACK_BS_GLOBAL = 16
_MAX_BT_GLOBAL = 256


def _get_global_scalar_bt(T: int) -> int:
    """UB-safe time chunk size for global scalar cumsum."""
    desired = min(triton.next_power_of_2(T), _MAX_BT_GLOBAL)
    return compute_ub_block_size(
        T,
        _CUMSUM_SCALAR_MEM_MULT,
        safety_margin=_CUMSUM_SAFETY_MARGIN,
        dtype_size=4,
        fallback=_FALLBACK_BT_GLOBAL,
        desired=desired,
    )


def _get_vector_bs(BT: int, S: int, *, fallback: int, max_block: int | None = None) -> int:
    """UB-safe feature tile size for vector cumsum with fixed time chunk BT."""
    return compute_row_tile_block_size(
        BT,
        S,
        _CUMSUM_VECTOR_MEM_MULT,
        tiling_row=False,
        safety_margin=_CUMSUM_SAFETY_MARGIN,
        dtype_size=4,
        fallback=fallback,
        min_block=1,
        max_block=max_block,
    )


def _get_global_vector_tile_config(T: int, S: int) -> tuple[int, int]:
    """UB-safe (BT, BS) for global vector cumsum."""
    bs_cap = min(_FALLBACK_BS_GLOBAL, triton.next_power_of_2(S))
    BS = _get_vector_bs(
        _FALLBACK_BT_GLOBAL,
        S,
        fallback=_FALLBACK_BS_GLOBAL,
        max_block=bs_cap,
    )
    BT = compute_row_tile_block_size(
        T,
        BS,
        _CUMSUM_VECTOR_MEM_MULT,
        tiling_row=True,
        safety_margin=_CUMSUM_SAFETY_MARGIN,
        dtype_size=4,
        fallback=_FALLBACK_BT_GLOBAL,
        min_block=1,
        max_block=_FALLBACK_BT_GLOBAL,
    )
    BS = _get_vector_bs(BT, S, fallback=_FALLBACK_BS_GLOBAL, max_block=bs_cap)
    return BT, BS


def _launch_local_cumsum_vector(
    *,
    g_org,
    g,
    scale,
    cu_seqlens,
    chunk_indices,
    T,
    B,
    H,
    S,
    BT,
    BS,
    NT,
    reverse,
    use_graph=False,
    min_value=None,
):
    bh_total = B * H
    ns = triton.cdiv(S, BS)
    kernel_kwargs = dict(
        s=g_org,
        o=g,
        scale=scale,
        min_value=min_value,
        cu_seqlens=cu_seqlens,
        T=T,
        B=B,
        H=H,
        S=S,
        BT=BT,
        BS=BS,
        REVERSE=reverse,
        USE_GRAPH=use_graph,
        num_warps=_NUM_WARPS,
    )
    max_nt = max_grid_axis_chunks(NT, ns * bh_total, max_grid=ASCEND_MAX_GRID_DIM)
    for nt_off in range(0, NT, max_nt):
        nt_len = min(max_nt, NT - nt_off)
        if cu_seqlens is not None:
            kernel_kwargs['chunk_indices'] = chunk_indices[nt_off:nt_off + nt_len]
            kernel_kwargs['NT_OFFSET'] = 0
        else:
            kernel_kwargs['chunk_indices'] = chunk_indices
            kernel_kwargs['NT_OFFSET'] = nt_off
        max_bh = max_grid_axis_chunks(bh_total, ns * nt_len, max_grid=ASCEND_MAX_GRID_DIM)
        for bh_off in range(0, bh_total, max_bh):
            bh_len = min(max_bh, bh_total - bh_off)
            kernel_kwargs['BH_OFFSET'] = bh_off
            chunk_local_cumsum_vector_kernel_npu[(ns, nt_len, bh_len)](**kernel_kwargs)


@triton.heuristics({
    'HAS_SCALE': lambda args: args['scale'] is not None,
    'HAS_MIN': lambda args: args['min_value'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.jit(do_not_specialize=['T', 'B', 'task_num', 'num_core'])
def chunk_local_cumsum_scalar_kernel_npu(
    s,
    o,
    scale,
    min_value,
    cu_seqlens,
    chunk_indices,
    T,
    B,
    task_num,
    num_core,
    H: tl.constexpr,
    BT: tl.constexpr,
    REVERSE: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_MIN: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    core_id = tl.program_id(0)
    T = T.to(tl.int64)
    for tid in tl.range(core_id, task_num, num_core):
        task_id = tid.to(tl.int64)
        i_t = task_id // (B * H)
        i_bh = task_id % (B * H)
        i_b, i_h = i_bh // H, i_bh % H

        is_valid = True
        if IS_VARLEN:
            i_n, i_t = (
                tl.load(chunk_indices + i_t * 2).to(tl.int64),
                tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64),
            )
            if USE_GRAPH:
                # graph padding uses [-1, 0]; exclude it before sequence-dependent memory accesses.
                is_valid = i_n >= 0
        # skip only this task: returning would drop later valid tasks assigned to this core.
        if is_valid:
            if IS_VARLEN:
                bos, eos = (
                    tl.load(cu_seqlens + i_n).to(tl.int64),
                    tl.load(cu_seqlens + i_n + 1).to(tl.int64),
                )
                T = eos - bos
            else:
                bos = tl.cast(i_b, tl.int64) * T
                eos = bos + T

            o_t = tl.cast(i_t, tl.int64) * BT + tl.arange(0, BT)
            m_t = o_t < T
            p_s = s + bos * H + i_h + o_t * H
            p_o = o + bos * H + i_h + o_t * H
            # [BT]
            b_s = tl.load(p_s, mask=m_t, other=0.0).to(tl.float32)
            if HAS_MIN:
                b_s = tl.maximum(b_s, min_value)
            b_o = tl.cumsum(b_s, axis=0, reverse=REVERSE)
            if HAS_SCALE:
                b_o *= scale
            tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_t)
    return


@triton.heuristics({
    'HAS_SCALE': lambda args: args['scale'] is not None,
    'HAS_MIN': lambda args: args['min_value'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.jit(do_not_specialize=['T'])
def chunk_local_cumsum_vector_kernel_npu(
    s,
    o,
    scale,
    min_value,
    cu_seqlens,
    chunk_indices,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    S: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
    REVERSE: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_MIN: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    NT_OFFSET: tl.constexpr,
    BH_OFFSET: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    i_s, i_t, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_t += NT_OFFSET
    i_bh += BH_OFFSET
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
        if USE_GRAPH and i_n < 0:
            return
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = (eos - bos).to(tl.int32)
    else:
        bos = tl.cast(i_b, tl.int64) * T
        eos = bos + T

    o_t = tl.cast(i_t, tl.int64) * BT + tl.arange(0, BT)
    m_t = (o_t >= 0) & (o_t < T)
    o_s = i_s * BS + tl.arange(0, BS)
    m_s = (o_s >= 0) & (o_s < S)
    m_p_s = m_t[:, None] & m_s[None, :]
    p_s = s + (bos * H + i_h) * S + o_t[:, None] * (H*S) + o_s[None, :]
    p_o = o + (bos * H + i_h) * S + o_t[:, None] * (H*S) + o_s[None, :]
    b_s = tl.load(p_s, mask=m_p_s, other=0).to(tl.float32)
    if HAS_MIN:
        b_s = tl.maximum(b_s, min_value)
    if REVERSE:
        b_o = tl.cumsum(b_s, axis=0, reverse=True)
    else:
        b_o = tl.cumsum(b_s, axis=0)
    if HAS_SCALE:
        b_o *= scale
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_p_s)


@triton.heuristics({
    'HAS_SCALE': lambda args: args['scale'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.jit(do_not_specialize=['T'])
def chunk_global_cumsum_scalar_kernel_npu(
    s,
    o,
    scale,
    cu_seqlens,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    BT: tl.constexpr,
    REVERSE: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    BH_OFFSET: tl.constexpr,
):
    i_nh = tl.program_id(0) + BH_OFFSET
    i_n, i_h = i_nh // H, i_nh % H
    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = (eos - bos).to(tl.int32)
    else:
        bos = tl.cast(i_n, tl.int64) * T
        eos = bos + T

    b_z = tl.zeros([], dtype=tl.float32)
    NT = tl.cdiv(T, BT)
    for i_c in range(NT):
        i_t = NT - 1 - i_c if REVERSE else i_c
        o_t = tl.cast(i_t, tl.int64) * BT + tl.arange(0, BT)
        m_t = (o_t >= 0) & (o_t < T)
        p_s = s + bos*H + i_h + o_t * H
        p_o = o + bos*H + i_h + o_t * H
        b_s = tl.load(p_s, mask=m_t, other=0).to(tl.float32)
        if REVERSE:
            b_o = tl.cumsum(b_s, axis=0, reverse=True)
        else:
            b_o = tl.cumsum(b_s, axis=0)
        b_ss = tl.sum(b_s, 0)
        b_o += b_z
        if i_c >= 0:
            b_z += b_ss
        if HAS_SCALE:
            b_o *= scale
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_t)


@triton.heuristics({
    'HAS_SCALE': lambda args: args['scale'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.jit(do_not_specialize=['T'])
def chunk_global_cumsum_vector_kernel_npu(
    s,
    o,
    scale,
    cu_seqlens,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    S: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
    REVERSE: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    BH_OFFSET: tl.constexpr,
):
    i_s, i_nh = tl.program_id(0), tl.program_id(1) + BH_OFFSET
    i_n, i_h = i_nh // H, i_nh % H
    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = (eos - bos).to(tl.int32)
    else:
        bos = tl.cast(i_n, tl.int64) * T
        eos = bos + T

    b_z = tl.zeros([BS], dtype=tl.float32)
    NT = tl.cdiv(T, BT)
    for i_c in range(NT):
        i_t = NT - 1 - i_c if REVERSE else i_c
        o_t = tl.cast(i_t, tl.int64) * BT + tl.arange(0, BT)
        m_t = (o_t >= 0) & (o_t < T)
        o_s = i_s * BS + tl.arange(0, BS)
        m_s = (o_s >= 0) & (o_s < S)
        m_p_s = m_t[:, None] & m_s[None, :]
        p_s = s + (bos * H + i_h) * S + o_t[:, None] * (H*S) + o_s[None, :]
        p_o = o + (bos * H + i_h) * S + o_t[:, None] * (H*S) + o_s[None, :]
        b_s = tl.load(p_s, mask=m_p_s, other=0).to(tl.float32)
        if REVERSE:
            b_c = b_z[None, :] + tl.cumsum(b_s, axis=0, reverse=True)
        else:
            b_c = b_z[None, :] + tl.cumsum(b_s, axis=0)
        if HAS_SCALE:
            b_c *= scale
        tl.store(p_o, b_c.to(p_o.dtype.element_ty), mask=m_p_s)
        b_z += tl.sum(b_s, 0)


def chunk_local_cumsum_scalar_npu(
    g: torch.Tensor,
    chunk_size: int,
    reverse: bool = False,
    scale: float | None = None,
    cu_seqlens: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = torch.float,
    chunk_indices: torch.LongTensor | None = None,
    use_graph: bool = False,
    min_value: float | None = None,
    **kwargs,
) -> torch.Tensor:
    if 'head_first' in kwargs:
        raise DeprecationWarning(
            "head_first has been removed. Inputs must be in `[B, T, H, ...]` format.",
        )
    B, T, H = g.shape
    assert chunk_size == 2**(chunk_size.bit_length()-1), "chunk_size must be a power of 2"
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
    num_blocks = len(chunk_indices) if cu_seqlens is not None else triton.cdiv(T, chunk_size)
    # graph padding must stay zero because kda_gate_bwd reduces over all rows.
    g_org, g = g, (torch.zeros_like if use_graph else torch.empty_like)(g, dtype=output_dtype or g.dtype)

    num_core = get_multiprocessor_count()
    task_num = num_blocks * B * H
    grid = (num_core,)
    chunk_local_cumsum_scalar_kernel_npu[grid](
        s=g_org,
        o=g,
        scale=scale,
        min_value=min_value,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        B=B,
        task_num=task_num,
        num_core=num_core,
        H=H,
        BT=chunk_size,
        REVERSE=reverse,
        USE_GRAPH=use_graph,
    )
    return g


def chunk_local_cumsum_vector_npu(
    g: torch.Tensor,
    chunk_size: int,
    reverse: bool = False,
    scale: float | None = None,
    cu_seqlens: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = torch.float,
    chunk_indices: torch.LongTensor | None = None,
    use_graph: bool = False,
    min_value: float | None = None,
    **kwargs,
) -> torch.Tensor:
    if 'head_first' in kwargs:
        raise DeprecationWarning(
            "head_first has been removed. Inputs must be in `[B, T, H, ...]` format.",
        )
    B, T, H, S = g.shape
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    assert chunk_size == 2**(chunk_size.bit_length()-1), "chunk_size must be a power of 2"

    BS = _get_vector_bs(BT, S, fallback=_FALLBACK_BS_LOCAL)
    BS = compute_grid_limited_tile_size(
        S,
        NT * B * H,
        BS,
        max_grid=ASCEND_MAX_GRID_DIM,
    )
    # graph padding must stay zero because kda_gate_bwd reduces over all rows.
    g_org, g = g, (torch.zeros_like if use_graph else torch.empty_like)(g, dtype=output_dtype or g.dtype)
    _launch_local_cumsum_vector(
        g_org=g_org,
        g=g,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        B=B,
        H=H,
        S=S,
        BT=BT,
        BS=BS,
        NT=NT,
        reverse=reverse,
        use_graph=use_graph,
        min_value=min_value,
    )
    return g


@input_guard
def chunk_global_cumsum_scalar_npu(
    s: torch.Tensor,
    reverse: bool = False,
    cu_seqlens: torch.Tensor | None = None,
    scale: float | None = None,
    output_dtype: torch.dtype | None = torch.float,
    **kwargs,
) -> torch.Tensor:
    if 'head_first' in kwargs:
        raise DeprecationWarning(
            "head_first has been removed. Inputs must be in `[B, T, H, ...]` format.",
        )
    B, T, H = s.shape
    N = len(cu_seqlens) - 1 if cu_seqlens is not None else B

    BT = _get_global_scalar_bt(T)
    z = torch.empty_like(s, dtype=output_dtype or s.dtype)
    bh_total = N * H
    kernel_kwargs = dict(
        s=s,
        o=z,
        scale=scale,
        cu_seqlens=cu_seqlens,
        T=T,
        B=B,
        H=H,
        BT=BT,
        REVERSE=reverse,
        num_warps=_NUM_WARPS,
    )
    for bh_off, bh_len in iter_axis_launch_chunks(bh_total, 1, max_grid=ASCEND_MAX_GRID_DIM):
        kernel_kwargs['BH_OFFSET'] = bh_off
        chunk_global_cumsum_scalar_kernel_npu[(bh_len,)](**kernel_kwargs)
    return z


@input_guard
def chunk_global_cumsum_vector_npu(
    s: torch.Tensor,
    reverse: bool = False,
    cu_seqlens: torch.Tensor | None = None,
    scale: float | None = None,
    output_dtype: torch.dtype | None = torch.float,
    **kwargs,
) -> torch.Tensor:
    if 'head_first' in kwargs:
        raise DeprecationWarning(
            "head_first has been removed. Inputs must be in `[B, T, H, ...]` format.",
        )
    B, T, H, S = s.shape
    N = len(cu_seqlens) - 1 if cu_seqlens is not None else B
    BT, BS = _get_global_vector_tile_config(T, S)
    BS = compute_grid_limited_tile_size(
        S,
        N * H,
        BS,
        max_grid=ASCEND_MAX_GRID_DIM,
    )
    ns = triton.cdiv(S, BS)

    z = torch.empty_like(s, dtype=output_dtype or s.dtype)
    bh_total = N * H
    kernel_kwargs = dict(
        s=s,
        o=z,
        scale=scale,
        cu_seqlens=cu_seqlens,
        T=T,
        B=B,
        H=H,
        S=S,
        BT=BT,
        BS=BS,
        REVERSE=reverse,
        num_warps=_NUM_WARPS,
    )
    max_bh = max_grid_axis_chunks(bh_total, ns, max_grid=ASCEND_MAX_GRID_DIM)
    for bh_off in range(0, bh_total, max_bh):
        bh_len = min(max_bh, bh_total - bh_off)
        kernel_kwargs['BH_OFFSET'] = bh_off
        chunk_global_cumsum_vector_kernel_npu[(ns, bh_len)](**kernel_kwargs)
    return z


@register(chunk_global_cumsum, backend=TritonAscendBackend)
@input_guard
def chunk_global_cumsum_npu(
    s: torch.Tensor,
    reverse: bool = False,
    cu_seqlens: torch.Tensor | None = None,
    scale: float | None = None,
    output_dtype: torch.dtype | None = torch.float,
    **kwargs,
) -> torch.Tensor:
    if 'head_first' in kwargs:
        raise DeprecationWarning(
            "head_first has been removed. Inputs must be in `[B, T, H, ...]` format.",
        )
    if cu_seqlens is not None:
        assert s.shape[0] == 1, "Only batch size 1 is supported when cu_seqlens are provided"
    if len(s.shape) == 3:
        return chunk_global_cumsum_scalar_npu(
            s=s,
            reverse=reverse,
            cu_seqlens=cu_seqlens,
            scale=scale,
            output_dtype=output_dtype,
        )
    if len(s.shape) == 4:
        return chunk_global_cumsum_vector_npu(
            s=s,
            reverse=reverse,
            cu_seqlens=cu_seqlens,
            scale=scale,
            output_dtype=output_dtype,
        )
    raise ValueError(
        f"Unsupported input shape {s.shape}, "
        f"which should be [B, T, H] or [B, T, H, D]",
    )


@register(chunk_local_cumsum, backend=TritonAscendBackend)
@input_guard
def chunk_local_cumsum_npu(
    g: torch.Tensor,
    chunk_size: int,
    reverse: bool = False,
    scale: float | None = None,
    cu_seqlens: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = torch.float,
    chunk_indices: torch.LongTensor | None = None,
    use_graph: bool = False,
    min_value: float | None = None,
    **kwargs,
) -> torch.Tensor:
    if 'head_first' in kwargs:
        raise DeprecationWarning(
            "head_first has been removed. Inputs must be in `[B, T, H, ...]` format.",
        )
    if cu_seqlens is not None:
        assert g.shape[0] == 1, "Only batch size 1 is supported when cu_seqlens are provided"
    if len(g.shape) == 3:
        return chunk_local_cumsum_scalar_npu(
            g=g,
            chunk_size=chunk_size,
            reverse=reverse,
            scale=scale,
            cu_seqlens=cu_seqlens,
            output_dtype=output_dtype,
            chunk_indices=chunk_indices,
            use_graph=use_graph,
            min_value=min_value,
        )
    if len(g.shape) == 4:
        return chunk_local_cumsum_vector_npu(
            g=g,
            chunk_size=chunk_size,
            reverse=reverse,
            scale=scale,
            cu_seqlens=cu_seqlens,
            output_dtype=output_dtype,
            chunk_indices=chunk_indices,
            use_graph=use_graph,
            min_value=min_value,
        )
    raise ValueError(
        f"Unsupported input shape {g.shape}, "
        f"which should be (B, T, H) or (B, T, H, D)",
    )
