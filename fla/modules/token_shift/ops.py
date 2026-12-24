# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from fla.ops.utils import prepare_chunk_indices
from fla.ops.utils.cache import fla_cache_autotune
from fla.utils import IS_AMD, IS_NPU, autotune_cache_kwargs, input_guard

if TYPE_CHECKING:
    from fla.ops.cp import FLACPContext

NUM_WARPS = [2, 4, 8, 16] if IS_AMD else [2, 4, 8, 16, 32]
# cap grid size (< 65535) and UB usage (<= 192 KB) on Ascend
BD_LIST = [64, 128] if IS_NPU else [32, 64, 128, 256]


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
    'USE_CACHE': lambda args: args['cache'] is not None,
    'STORE_CACHE': lambda args: args['cache_out'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({'BD': BD}, num_warps=num_warps)
        for BD in BD_LIST
        for num_warps in NUM_WARPS
    ],
    key=['D'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T', 'NT'])
def token_shift_fwd_kernel(
    x,
    y,
    cu_seqlens,
    chunk_indices,
    cache,
    cache_out,
    T,
    NT,
    D: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_CACHE: tl.constexpr,
    STORE_CACHE: tl.constexpr,
):
    i_d, i_t, i_b = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64), tl.program_id(2).to(tl.int64)

    if STORE_CACHE:
        # Sequences without a chunk never reach the store guarded by the last chunk, so
        # programs past the NT chunk columns carry the previous cache of an empty
        # sequence through instead (#2278).
        if i_t >= NT:
            t_len = 0
            if IS_VARLEN:
                i_n = i_t - NT
                bos = tl.load(cu_seqlens + i_n).to(tl.int64)
                eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
                t_len = eos - bos
            else:
                i_n = i_b
                t_len = T
            if t_len == 0:
                o_d = i_d * BD + tl.arange(0, BD).to(tl.int64)
                m_d = o_d < D
                p_cache_out = cache_out + i_n * D + o_d
                if USE_CACHE:
                    b_cache = tl.load(cache + i_n * D + o_d, mask=m_d, other=0)
                    tl.store(p_cache_out, b_cache.to(p_cache_out.dtype.element_ty), mask=m_d)
                else:
                    tl.store(p_cache_out, tl.zeros([BD], dtype=p_cache_out.dtype.element_ty), mask=m_d)
            return

    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int64)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        i_n = i_b
        bos = i_b * T

    o_t = i_t * BT + tl.arange(0, BT).to(tl.int64)
    o_d = i_d * BD + tl.arange(0, BD).to(tl.int64)
    m_t = o_t < T
    m_d = o_d < D
    m_x = m_t[:, None] & m_d[None, :]

    p_x = x + (bos + o_t[:, None]) * D + o_d[None, :]
    b_x = tl.load(p_x, mask=m_x, other=0)

    o_prev = o_t - 1
    m_prev = (o_prev >= 0) & m_t
    p_prev = x + (bos + o_prev[:, None]) * D + o_d[None, :]
    b_prev = tl.load(p_prev, mask=m_prev[:, None] & m_d[None, :], other=0)

    if USE_CACHE:
        if i_t == 0:
            p_cache = cache + i_n * D + o_d
            b_cache = tl.load(p_cache, mask=m_d, other=0).to(b_x.dtype)
            b_prev = tl.where((o_t == 0)[:, None], b_cache[None, :], b_prev)

    b_y = b_prev - b_x
    p_y = y + (bos + o_t[:, None]) * D + o_d[None, :]
    tl.store(p_y, b_y.to(p_y.dtype.element_ty), mask=m_x)

    if STORE_CACHE:
        if (i_t + 1) * BT >= T:
            p_last = x + (bos + T - 1) * D + o_d
            b_last = tl.load(p_last, mask=m_d, other=0)
            p_cache_out = cache_out + i_n * D + o_d
            tl.store(p_cache_out, b_last.to(p_cache_out.dtype.element_ty), mask=m_d)


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
    'USE_DCACHE_OUT': lambda args: args['dcache_out'] is not None,
    'STORE_DCACHE': lambda args: args['dcache'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({'BD': BD}, num_warps=num_warps)
        for BD in BD_LIST
        for num_warps in NUM_WARPS
    ],
    key=['D'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T', 'NT'])
def token_shift_bwd_kernel(
    dy,
    dx,
    cu_seqlens,
    chunk_indices,
    dcache_out,
    dcache,
    T,
    NT,
    D: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_DCACHE_OUT: tl.constexpr,
    STORE_DCACHE: tl.constexpr,
):
    i_d, i_t, i_b = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64), tl.program_id(2).to(tl.int64)

    if STORE_DCACHE:
        # The gradient of an empty sequence's cache is its incoming gradient; programs
        # past the NT chunk columns carry it through instead of leaving it unwritten
        # (#2278).
        if i_t >= NT:
            t_len = 0
            if IS_VARLEN:
                i_n = i_t - NT
                bos = tl.load(cu_seqlens + i_n).to(tl.int64)
                eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
                t_len = eos - bos
            else:
                i_n = i_b
                t_len = T
            if t_len == 0:
                o_d = i_d * BD + tl.arange(0, BD).to(tl.int64)
                m_d = o_d < D
                p_dcache = dcache + i_n * D + o_d
                if USE_DCACHE_OUT:
                    b_dcache_out = tl.load(dcache_out + i_n * D + o_d, mask=m_d, other=0)
                    tl.store(p_dcache, b_dcache_out.to(p_dcache.dtype.element_ty), mask=m_d)
                else:
                    tl.store(p_dcache, tl.zeros([BD], dtype=p_dcache.dtype.element_ty), mask=m_d)
            return

    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int64)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        i_n = i_b
        bos = i_b * T

    o_t = i_t * BT + tl.arange(0, BT).to(tl.int64)
    o_d = i_d * BD + tl.arange(0, BD).to(tl.int64)
    m_t = o_t < T
    m_d = o_d < D
    m_x = m_t[:, None] & m_d[None, :]

    p_dy = dy + (bos + o_t[:, None]) * D + o_d[None, :]
    b_dy = tl.load(p_dy, mask=m_x, other=0)

    o_next = o_t + 1
    m_next = o_next < T
    p_next = dy + (bos + o_next[:, None]) * D + o_d[None, :]
    b_next = tl.load(p_next, mask=m_next[:, None] & m_d[None, :], other=0)

    if USE_DCACHE_OUT:
        if (i_t + 1) * BT >= T:
            p_dcache_out = dcache_out + i_n * D + o_d
            b_dcache_out = tl.load(p_dcache_out, mask=m_d, other=0).to(b_dy.dtype)
            b_next = tl.where((o_t == T - 1)[:, None], b_dcache_out[None, :], b_next)

    b_dx = b_next - b_dy
    p_dx = dx + (bos + o_t[:, None]) * D + o_d[None, :]
    tl.store(p_dx, b_dx.to(p_dx.dtype.element_ty), mask=m_x)

    if STORE_DCACHE:
        if i_t == 0:
            p_first = dy + bos * D + o_d
            b_first = tl.load(p_first, mask=m_d, other=0)
            p_dcache = dcache + i_n * D + o_d
            tl.store(p_dcache, b_first.to(p_dcache.dtype.element_ty), mask=m_d)


def token_shift_fwd(
    x: torch.Tensor,
    cu_seqlens: torch.LongTensor | None = None,
    cache: torch.Tensor | None = None,
    output_cache: bool = False,
    cu_seqlens_cpu: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    B, T, D = x.shape
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    BT = chunk_size
    if cu_seqlens is not None and chunk_indices is None:
        chunk_indices = prepare_chunk_indices(cu_seqlens=cu_seqlens, chunk_size=BT, cu_seqlens_cpu=cu_seqlens_cpu)
    NT = len(chunk_indices) if cu_seqlens is not None else triton.cdiv(T, BT)

    y = torch.empty_like(x)
    cache_out = None
    if output_cache:
        if cu_seqlens is None:
            cache_out = torch.empty((N, D), device=x.device, dtype=x.dtype)
        elif cache is not None:
            # an empty sequence launches no chunk, so its cache passes through unchanged
            cache_out = cache.to(x.dtype, copy=True)
        else:
            cache_out = x.new_zeros(N, D)

    def grid(meta) -> tuple[int, ...]:
        # The columns past NT carry the cache of empty sequences through (#2278). A dense
        # batch is empty only when T == 0, which the host knows, so its calls add one
        # column instead of B no-op ones on the single-token decode path.
        passthrough = N if cu_seqlens is not None else int(T == 0)
        return (triton.cdiv(D, meta['BD']), NT + (passthrough if cache_out is not None else 0), B)

    token_shift_fwd_kernel[grid](
        x=x,
        y=y,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        cache=cache,
        cache_out=cache_out,
        T=T,
        NT=NT,
        D=D,
        BT=BT,
    )
    return y, cache_out


def token_shift_bwd(
    dy: torch.Tensor,
    dcache_out: torch.Tensor | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    output_dcache: bool = False,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    B, T, D = dy.shape
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    BT = chunk_size
    if cu_seqlens is not None and chunk_indices is None:
        chunk_indices = prepare_chunk_indices(cu_seqlens=cu_seqlens, chunk_size=BT, cu_seqlens_cpu=cu_seqlens_cpu)
    NT = len(chunk_indices) if cu_seqlens is not None else triton.cdiv(T, BT)

    dx = torch.empty_like(dy)
    dcache = None
    if output_dcache:
        if cu_seqlens is None:
            dcache = torch.empty((N, D), device=dy.device, dtype=dy.dtype)
        elif dcache_out is not None:
            # an empty sequence passes its cache straight to cache_out
            dcache = dcache_out.to(dy.dtype, copy=True)
        else:
            dcache = dy.new_zeros(N, D)

    def grid(meta) -> tuple[int, ...]:
        # The columns past NT carry the cache gradient of empty sequences through (#2278);
        # a dense batch needs them only when T == 0 (see the forward grid).
        passthrough = N if cu_seqlens is not None else int(T == 0)
        return (triton.cdiv(D, meta['BD']), NT + (passthrough if dcache is not None else 0), B)

    token_shift_bwd_kernel[grid](
        dy=dy,
        dx=dx,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        dcache_out=dcache_out,
        dcache=dcache,
        T=T,
        NT=NT,
        D=D,
        BT=BT,
    )
    return dx, dcache


class TokenShift(torch.autograd.Function):

    @staticmethod
    @input_guard
    def forward(
        ctx,
        x: torch.Tensor,
        cu_seqlens: torch.LongTensor | None = None,
        cache: torch.Tensor | None = None,
        output_cache: bool = False,
        chunk_indices: torch.LongTensor | None = None,
        cu_seqlens_cpu: torch.LongTensor | None = None,
        chunk_size: int = 64,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if cu_seqlens is not None and chunk_indices is None:
            chunk_indices = prepare_chunk_indices(
                cu_seqlens=cu_seqlens,
                chunk_size=chunk_size,
                cu_seqlens_cpu=cu_seqlens_cpu,
            )
        y, cache_out = token_shift_fwd(
            x=x,
            cu_seqlens=cu_seqlens,
            cache=cache,
            output_cache=output_cache,
            cu_seqlens_cpu=cu_seqlens_cpu,
            chunk_indices=chunk_indices,
            chunk_size=chunk_size,
        )
        ctx.cu_seqlens = cu_seqlens
        ctx.cu_seqlens_cpu = cu_seqlens_cpu
        ctx.chunk_indices = chunk_indices
        ctx.chunk_size = chunk_size
        ctx.output_dcache = cache is not None
        return y, cache_out

    @staticmethod
    @input_guard
    def backward(
        ctx,
        dy: torch.Tensor,
        dcache_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, None, torch.Tensor | None, None, None, None, None]:
        dx, dcache = token_shift_bwd(
            dy=dy,
            dcache_out=dcache_out,
            cu_seqlens=ctx.cu_seqlens,
            cu_seqlens_cpu=ctx.cu_seqlens_cpu,
            chunk_indices=ctx.chunk_indices,
            output_dcache=ctx.output_dcache,
            chunk_size=ctx.chunk_size,
        )
        return dx, None, dcache, None, None, None, None


@torch.compiler.disable
def token_shift(
    x: torch.Tensor,
    cu_seqlens: torch.LongTensor | None = None,
    cache: torch.Tensor | None = None,
    output_cache: bool = False,
    chunk_indices: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
    cp_context: FLACPContext | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Compute token shift (`x_{t-1} - x_t`) using Triton kernels.

    Args:
        x (torch.Tensor):
            Input tensor of shape `[B, T, D]`, or `[1, T, D]` when `cu_seqlens` is provided.
        cu_seqlens (torch.LongTensor, Optional):
            Cumulative sequence lengths of shape `[N + 1]` for packed variable-length inputs. Default: `None`.
        cache (torch.Tensor, Optional):
            Previous token cache of shape `[N, D]` used as `x_{-1}` for each sequence. Default: `None`.
        output_cache (bool, Optional):
            Whether to also return the last token `[N, D]` of each sequence. Default: `False`.
        chunk_indices (torch.LongTensor, Optional):
            Precomputed chunk indices for variable-length sequences. Default: `None`.
        cu_seqlens_cpu (torch.LongTensor, Optional):
            CPU copy of `cu_seqlens` to avoid a device-to-host transfer. Default: `None`.
        cp_context (FLACPContext, Optional):
            Context-parallel metadata; dispatches to `token_shift_cp` (incompatible with `cache` or `output_cache=True`).
            Default: `None`.

    Returns:
        torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
            Shifted delta tensor of shape `[B, T, D]`, or `(delta, cache_out)` when `output_cache=True`.
    """
    if cp_context is not None:
        if cache is not None:
            raise ValueError("`cache` is not supported for CP.")
        if output_cache:
            raise ValueError("`output_cache=True` is not supported for CP.")
        from fla.modules.token_shift.cp import token_shift_cp

        return token_shift_cp(
            x=x,
            cp_context=cp_context,
            chunk_indices=chunk_indices,
        )

    if cu_seqlens is not None:
        if x.ndim != 3 or x.shape[0] != 1:
            raise ValueError(f"Expected input shape [1, T, D] when `cu_seqlens` is provided, got {tuple(x.shape)}.")

    y, cache_out = TokenShift.apply(x, cu_seqlens, cache, output_cache, chunk_indices, cu_seqlens_cpu)
    if output_cache:
        return y, cache_out
    return y
