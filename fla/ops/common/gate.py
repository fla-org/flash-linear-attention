# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

# Shared gate helpers reused across delta-rule family ops (KDA, GDN, GDN2, ...).

import torch
import triton
import triton.language as tl

from fla.backends import dispatch
from fla.ops.utils.cache import fla_cache_autotune
from fla.ops.utils.cumsum import chunk_local_cumsum
from fla.ops.utils.index import prepare_chunk_indices
from fla.ops.utils.op import exp, unflatten_program_id
from fla.ops.utils.softplus import softplus
from fla.utils import autocast_custom_bwd, autocast_custom_fwd, autotune_cache_kwargs, check_shared_mem, input_guard

BS_LIST = [32, 64] if check_shared_mem() else [16, 32]


@triton.jit
def fused_beta_sigmoid_fwd_kernel(
    x,
    y,
    scale,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
    mask = offs < n_elements
    b_x = tl.load(x + offs, mask=mask, other=0).to(tl.float32)
    b_y = scale * tl.sigmoid(b_x)
    tl.store(y + offs, b_y.to(y.dtype.element_ty), mask=mask)


@triton.jit
def fused_beta_sigmoid_bwd_kernel(
    x,
    dy,
    dx,
    scale,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
    mask = offs < n_elements
    b_x = tl.load(x + offs, mask=mask, other=0).to(tl.float32)
    b_dy = tl.load(dy + offs, mask=mask, other=0).to(tl.float32)
    # avoid cancellation in 1 - sigmoid(x) when the gate saturates
    b_r = tl.exp(-tl.abs(b_x))
    b_inv = 1.0 / (1.0 + b_r)
    b_dx = b_dy * scale * b_r * (b_inv * b_inv)
    tl.store(dx + offs, b_dx.to(dx.dtype.element_ty), mask=mask)


_BETA_SIGMOID_BLOCK_SIZE = 2048
_BETA_SIGMOID_NUM_WARPS = 8


@dispatch
def fused_beta_sigmoid_fwd(x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    y = torch.empty_like(x, dtype=torch.float32)
    n_elements = x.numel()
    grid = (triton.cdiv(n_elements, _BETA_SIGMOID_BLOCK_SIZE),)
    fused_beta_sigmoid_fwd_kernel[grid](
        x,
        y,
        scale,
        n_elements,
        BLOCK_SIZE=_BETA_SIGMOID_BLOCK_SIZE,
        num_warps=_BETA_SIGMOID_NUM_WARPS,
    )
    return y


@dispatch
def fused_beta_sigmoid_bwd(x: torch.Tensor, dy: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    dx = torch.empty_like(x)
    n_elements = x.numel()
    grid = (triton.cdiv(n_elements, _BETA_SIGMOID_BLOCK_SIZE),)
    fused_beta_sigmoid_bwd_kernel[grid](
        x,
        dy,
        dx,
        scale,
        n_elements,
        BLOCK_SIZE=_BETA_SIGMOID_BLOCK_SIZE,
        num_warps=_BETA_SIGMOID_NUM_WARPS,
    )
    return dx


class BetaSigmoidFunction(torch.autograd.Function):
    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(ctx, x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
        y = fused_beta_sigmoid_fwd(x, scale)
        ctx.save_for_backward(x)
        ctx.scale = scale
        return y

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx, dy: torch.Tensor):
        (x,) = ctx.saved_tensors
        dx = fused_beta_sigmoid_bwd(x, dy, ctx.scale)
        return dx.type_as(x), None


def fused_beta_sigmoid(x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    return BetaSigmoidFunction.apply(x, scale)


@triton.heuristics({
    'USE_A': lambda args: args['A_log'] is not None,
    'USE_BIAS': lambda args: args['dt_bias'] is not None,
    'USE_SCALE': lambda args: args['scale'] is not None,
    'USE_LOWER_BOUND': lambda args: args['lower_bound'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({}, num_warps=num_warps)
        for num_warps in [1, 2, 4, 8]
    ],
    key=['H', 'BT', 'IS_VARLEN', 'REVERSE', 'USE_LOWER_BOUND'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_gate_cumsum_fwd_scalar_kernel(
    g,
    A_log,
    dt_bias,
    o,
    scale,
    cu_seqlens,
    chunk_indices,
    lower_bound,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    BT: tl.constexpr,
    REVERSE: tl.constexpr,
    USE_A: tl.constexpr,
    USE_BIAS: tl.constexpr,
    USE_SCALE: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    i_bh, i_t = unflatten_program_id(B * H)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        if USE_GRAPH and i_n < 0:
            return
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    # reverse load/store indices so reverse cumsum reuses the faster forward tl.cumsum path
    if REVERSE:
        o_t = i_t * BT + (BT - 1 - tl.arange(0, BT))
    else:
        o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    p_g = g + bos * H + i_h + o_t * H
    p_o = o + bos * H + i_h + o_t * H

    # [BT]
    b_g = tl.load(p_g, mask=m_t, other=0.0).to(tl.float32)
    if USE_BIAS:
        b_g = b_g + tl.load(dt_bias + i_h).to(tl.float32)
    if USE_A:
        b_A = exp(tl.load(A_log + i_h).to(tl.float32))
    else:
        b_A = 1.0
    if not USE_LOWER_BOUND:
        b_gate = -b_A * softplus(b_g)
    else:
        b_gate = lower_bound * tl.sigmoid(b_A * b_g)
    if REVERSE:
        b_gate = tl.where(m_t, b_gate, 0.0)

    b_o = tl.cumsum(b_gate, axis=0)
    if USE_SCALE:
        b_o *= scale
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_t)


@triton.heuristics({
    'USE_A': lambda args: args['A_log'] is not None,
    'USE_BIAS': lambda args: args['dt_bias'] is not None,
    'USE_SCALE': lambda args: args['scale'] is not None,
    'USE_LOWER_BOUND': lambda args: args['lower_bound'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({'BS': BS}, num_warps=num_warps)
        for BS in BS_LIST
        for num_warps in [2, 4, 8]
    ],
    key=['H', 'S', 'BT', 'IS_VARLEN', 'REVERSE', 'USE_LOWER_BOUND'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_gate_cumsum_fwd_vector_kernel(
    g,
    A_log,
    dt_bias,
    o,
    scale,
    cu_seqlens,
    chunk_indices,
    lower_bound,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    S: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
    REVERSE: tl.constexpr,
    USE_A: tl.constexpr,
    USE_BIAS: tl.constexpr,
    USE_SCALE: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    i_s, i_bh, i_t = unflatten_program_id(tl.cdiv(S, BS), B * H)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        if USE_GRAPH and i_n < 0:
            return
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    if REVERSE:
        o_t = i_t * BT + (BT - 1 - tl.arange(0, BT))
    else:
        o_t = i_t * BT + tl.arange(0, BT)
    o_s = i_s * BS + tl.arange(0, BS)
    m_s = (o_t[:, None] < T) & (o_s[None, :] < S)
    p_g = g + (bos * H + i_h) * S + o_t[:, None] * (H * S) + o_s[None, :]
    p_o = o + (bos * H + i_h) * S + o_t[:, None] * (H * S) + o_s[None, :]

    # [BT, BS]
    b_g = tl.load(p_g, mask=m_s, other=0.0).to(tl.float32)
    if USE_BIAS:
        b_bias = tl.load(dt_bias + i_h * S + o_s, mask=o_s < S, other=0.0).to(tl.float32)
        b_g = b_g + b_bias[None, :]
    if USE_A:
        b_A = exp(tl.load(A_log + i_h).to(tl.float32))
    else:
        b_A = 1.0
    if not USE_LOWER_BOUND:
        b_gate = -b_A * softplus(b_g)
    else:
        b_gate = lower_bound * tl.sigmoid(b_A * b_g)
    if REVERSE:
        b_gate = tl.where(m_s, b_gate, 0.0)

    b_o = tl.cumsum(b_gate, axis=0)
    if USE_SCALE:
        b_o *= scale
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_s)


@triton.heuristics({
    'USE_A': lambda args: args['A_log'] is not None,
    'USE_BIAS': lambda args: args['dt_bias'] is not None,
    'USE_SCALE': lambda args: args['scale'] is not None,
    'USE_LOWER_BOUND': lambda args: args['lower_bound'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({}, num_warps=num_warps)
        for num_warps in [1, 2, 4, 8]
    ],
    key=['H', 'BT', 'IS_VARLEN', 'REVERSE', 'USE_LOWER_BOUND'],
    reset_to_zero=['dA', 'dbias'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_gate_cumsum_bwd_scalar_kernel(
    dyg,
    g,
    A_log,
    dt_bias,
    dg,
    dA,
    dbias,
    scale,
    cu_seqlens,
    chunk_indices,
    lower_bound,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    BT: tl.constexpr,
    REVERSE: tl.constexpr,
    USE_A: tl.constexpr,
    USE_BIAS: tl.constexpr,
    USE_SCALE: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    i_bh, i_t = unflatten_program_id(B * H)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        if USE_GRAPH and i_n < 0:
            return
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    if REVERSE:
        o_t = i_t * BT + (BT - 1 - tl.arange(0, BT))
    else:
        o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    p_dyg = dyg + bos * H + i_h + o_t * H
    p_g = g + bos * H + i_h + o_t * H
    p_dg = dg + bos * H + i_h + o_t * H

    # [BT]
    b_dyg = tl.load(p_dyg, mask=m_t, other=0.0).to(tl.float32)
    b_dyg = tl.cumsum(b_dyg, axis=0)
    if USE_SCALE:
        b_dyg *= scale
    b_dyg = tl.where(m_t, b_dyg, 0.0)

    b_g = tl.load(p_g, mask=m_t, other=0.0).to(tl.float32)
    if USE_BIAS:
        b_g = b_g + tl.load(dt_bias + i_h).to(tl.float32)
    if USE_A:
        b_A = exp(tl.load(A_log + i_h).to(tl.float32))
    else:
        b_A = 1.0
    if not USE_LOWER_BOUND:
        b_dg = -b_A * (b_dyg * tl.sigmoid(b_g))
        if USE_A:
            b_dA = tl.sum(b_dyg * (-b_A * softplus(b_g)), 0)
    else:
        b_inner = b_A * b_g
        # avoid cancellation in 1 - sigmoid(z) when the bounded gate saturates
        b_r = tl.exp(-tl.abs(b_inner))
        b_inv = 1.0 / (1.0 + b_r)
        b_dsig = b_r * (b_inv * b_inv)
        b_dg = b_dyg * (lower_bound * b_dsig) * b_A
        if USE_A:
            b_dA = tl.sum(b_dg * b_g, 0)

    tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), mask=m_t)
    if USE_A:
        tl.atomic_add(dA + i_h, b_dA)
    if USE_BIAS:
        tl.atomic_add(dbias + i_h, tl.sum(b_dg, 0))


@triton.heuristics({
    'USE_A': lambda args: args['A_log'] is not None,
    'USE_BIAS': lambda args: args['dt_bias'] is not None,
    'USE_SCALE': lambda args: args['scale'] is not None,
    'USE_LOWER_BOUND': lambda args: args['lower_bound'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({}, num_warps=num_warps)
        for num_warps in [1, 2, 4]
    ],
    key=['H', 'S', 'BT', 'BS', 'IS_VARLEN', 'REVERSE', 'USE_LOWER_BOUND'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_gate_cumsum_bwd_vector_kernel(
    dyg,
    g,
    A_log,
    dt_bias,
    dg,
    dA,
    dbias,
    scale,
    cu_seqlens,
    chunk_indices,
    lower_bound,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    S: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
    REVERSE: tl.constexpr,
    USE_A: tl.constexpr,
    USE_BIAS: tl.constexpr,
    USE_SCALE: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    i_s, i_bh, i_t = unflatten_program_id(tl.cdiv(S, BS), B * H)
    i_b, i_h = i_bh // H, i_bh % H
    o_s = i_s * BS + tl.arange(0, BS)
    if IS_VARLEN:
        i_tg = i_t
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        if USE_GRAPH and i_n < 0:
            if USE_A:
                tl.store(dA + (i_tg * tl.cdiv(S, BS) + i_s) * H + i_h, 0.0)
            if USE_BIAS:
                tl.store(dbias + (i_tg * H + i_h) * S + o_s, tl.zeros([BS], dtype=tl.float32), mask=o_s < S)
            return
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        i_tg = i_b * tl.cdiv(T, BT) + i_t
        bos, eos = i_b * T, i_b * T + T

    if REVERSE:
        o_t = i_t * BT + (BT - 1 - tl.arange(0, BT))
    else:
        o_t = i_t * BT + tl.arange(0, BT)
    m_s = (o_t[:, None] < T) & (o_s[None, :] < S)
    p_dyg = dyg + (bos * H + i_h) * S + o_t[:, None] * (H * S) + o_s[None, :]
    p_g = g + (bos * H + i_h) * S + o_t[:, None] * (H * S) + o_s[None, :]
    p_dg = dg + (bos * H + i_h) * S + o_t[:, None] * (H * S) + o_s[None, :]

    # [BT, BS]
    b_dyg = tl.load(p_dyg, mask=m_s, other=0.0).to(tl.float32)
    b_dyg = tl.cumsum(b_dyg, axis=0)
    if USE_SCALE:
        b_dyg *= scale
    b_dyg = tl.where(m_s, b_dyg, 0.0)

    b_g = tl.load(p_g, mask=m_s, other=0.0).to(tl.float32)
    if USE_BIAS:
        b_bias = tl.load(dt_bias + i_h * S + o_s, mask=o_s < S, other=0.0).to(tl.float32)
        b_g = b_g + b_bias[None, :]
    if USE_A:
        b_A = exp(tl.load(A_log + i_h).to(tl.float32))
    else:
        b_A = 1.0
    if not USE_LOWER_BOUND:
        b_dg = -b_A * (b_dyg * tl.sigmoid(b_g))
        if USE_A:
            b_dA = tl.sum(b_dyg * (-b_A * softplus(b_g)))
    else:
        b_inner = b_A * b_g
        # avoid cancellation in 1 - sigmoid(z) when the bounded gate saturates
        b_r = tl.exp(-tl.abs(b_inner))
        b_inv = 1.0 / (1.0 + b_r)
        b_dsig = b_r * (b_inv * b_inv)
        b_dg = b_dyg * (lower_bound * b_dsig) * b_A
        if USE_A:
            b_dA = tl.sum(b_dg * b_g)

    tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), mask=m_s)
    if USE_A:
        tl.store(dA + (i_tg * tl.cdiv(S, BS) + i_s) * H + i_h, b_dA)
    if USE_BIAS:
        tl.store(dbias + (i_tg * H + i_h) * S + o_s, tl.sum(b_dg, 0), mask=o_s < S)


@input_guard
@dispatch
def chunk_gate_cumsum_fwd(
    g: torch.Tensor,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    chunk_size: int = 64,
    scale: float | None = None,
    lower_bound: float | None = None,
    reverse: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    output_dtype: torch.dtype | None = torch.float,
    use_gate: bool = True,
    use_graph: bool = False,
) -> torch.Tensor:
    r"""
    Fused gate activation and chunk-local cumulative sum for `[B, T, H]` or `[B, T, H, S]` inputs.
    Delegates to `chunk_local_cumsum` when `use_gate=False`.
    """
    if not use_gate:
        return chunk_local_cumsum(
            g=g,
            chunk_size=chunk_size,
            reverse=reverse,
            scale=scale,
            cu_seqlens=cu_seqlens,
            output_dtype=output_dtype,
            chunk_indices=chunk_indices,
            use_graph=use_graph,
        )
    if cu_seqlens is not None:
        assert g.shape[0] == 1, "Only batch size 1 is supported when cu_seqlens are provided"
    assert chunk_size == 2 ** (chunk_size.bit_length() - 1), "chunk_size must be a power of 2"
    if g.ndim not in (3, 4):
        raise ValueError(f"Unsupported input shape {g.shape}, expected (B, T, H) or (B, T, H, S)")

    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    B, T, H = g.shape[:3]
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    o = (torch.zeros_like if use_graph else torch.empty_like)(g, dtype=output_dtype or g.dtype)
    if NT == 0:
        return o

    if g.ndim == 3:
        chunk_gate_cumsum_fwd_scalar_kernel[(B * H * NT,)](
            g=g,
            A_log=A_log,
            dt_bias=dt_bias,
            o=o,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            lower_bound=lower_bound,
            T=T,
            B=B,
            H=H,
            BT=BT,
            REVERSE=reverse,
            USE_GRAPH=use_graph,
        )
    else:
        S = g.shape[3]

        def grid(meta):
            return (triton.cdiv(meta['S'], meta['BS']) * B * H * NT,)

        chunk_gate_cumsum_fwd_vector_kernel[grid](
            g=g,
            A_log=A_log,
            dt_bias=dt_bias,
            o=o,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            lower_bound=lower_bound,
            T=T,
            B=B,
            H=H,
            S=S,
            BT=BT,
            REVERSE=reverse,
            USE_GRAPH=use_graph,
        )
    return o


@input_guard
@dispatch
def chunk_gate_cumsum_bwd(
    dg: torch.Tensor,
    g: torch.Tensor | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    chunk_size: int = 64,
    scale: float | None = None,
    lower_bound: float | None = None,
    reverse: bool = True,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    output_dtype: torch.dtype | None = None,
    use_gate: bool = True,
    use_graph: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    r"""
    Fused chunk-local cumulative sum and gate backward for `[B, T, H]` or `[B, T, H, S]` inputs.
    Delegates to `chunk_local_cumsum` and returns `(dg, None, None)` when `use_gate=False`.
    """
    if not use_gate:
        dg_out = chunk_local_cumsum(
            g=dg,
            chunk_size=chunk_size,
            reverse=reverse,
            scale=scale,
            cu_seqlens=cu_seqlens,
            output_dtype=output_dtype if output_dtype is not None else torch.float,
            chunk_indices=chunk_indices,
            use_graph=use_graph,
        )
        return dg_out, None, None
    if g is None:
        raise ValueError("`g` must be provided when `use_gate=True`.")
    if g.shape != dg.shape:
        raise ValueError(f"Shape mismatch between `g` {g.shape} and `dg` {dg.shape}.")
    if cu_seqlens is not None:
        assert dg.shape[0] == 1, "Only batch size 1 is supported when cu_seqlens are provided"
    assert chunk_size == 2 ** (chunk_size.bit_length() - 1), "chunk_size must be a power of 2"
    if dg.ndim not in (3, 4):
        raise ValueError(f"Unsupported input shape {dg.shape}, expected (B, T, H) or (B, T, H, S)")

    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    B, T, H = dg.shape[:3]
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    dg_out = (torch.zeros_like if use_graph else torch.empty_like)(g, dtype=output_dtype or g.dtype)
    if NT == 0:
        dA = torch.zeros_like(A_log) if A_log is not None else None
        dbias = torch.zeros_like(dt_bias) if dt_bias is not None else None
        return dg_out, dA, dbias

    if dg.ndim == 3:
        if A_log is not None and dt_bias is not None:
            dAb = torch.zeros((2, H), dtype=torch.float32, device=dg.device)
            dA_buf, dbias_buf = dAb[0], dAb[1]
        else:
            dA_buf = torch.zeros((H,), dtype=torch.float32, device=dg.device) if A_log is not None else None
            dbias_buf = torch.zeros((H,), dtype=torch.float32, device=dg.device) if dt_bias is not None else None
        chunk_gate_cumsum_bwd_scalar_kernel[(B * H * NT,)](
            dyg=dg,
            g=g,
            A_log=A_log,
            dt_bias=dt_bias,
            dg=dg_out,
            dA=dA_buf,
            dbias=dbias_buf,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            lower_bound=lower_bound,
            T=T,
            B=B,
            H=H,
            BT=BT,
            REVERSE=reverse,
            USE_GRAPH=use_graph,
        )
        dA = dA_buf.view_as(A_log).type_as(A_log) if A_log is not None else None
        dbias = dbias_buf.view_as(dt_bias).to(dt_bias) if dt_bias is not None else None
        return dg_out, dA, dbias
    else:
        S = dg.shape[3]
        # BS=16 keeps register pressure low at num_warps=1 while staying 32B-sector aligned
        BS = 16 if S <= 256 else 32
        NS = triton.cdiv(S, BS)
        dA = dg.new_empty(B * NT * NS, H, dtype=torch.float32) if A_log is not None else None
        dbias = dg.new_empty(B * NT, H * S, dtype=torch.float32) if dt_bias is not None else None
        chunk_gate_cumsum_bwd_vector_kernel[(NS * B * H * NT,)](
            dyg=dg,
            g=g,
            A_log=A_log,
            dt_bias=dt_bias,
            dg=dg_out,
            dA=dA,
            dbias=dbias,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            lower_bound=lower_bound,
            T=T,
            B=B,
            H=H,
            S=S,
            BT=BT,
            BS=BS,
            REVERSE=reverse,
            USE_GRAPH=use_graph,
        )

    dA = dA.sum(0).view_as(A_log).type_as(A_log) if A_log is not None else None
    dbias = dbias.sum(0).view_as(dt_bias).to(dt_bias) if dt_bias is not None else None
    return dg_out, dA, dbias
