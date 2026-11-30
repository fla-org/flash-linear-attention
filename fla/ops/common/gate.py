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
from fla.ops.utils.op import exp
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
    b_y = tl.sigmoid(b_x)
    b_dx = b_dy * scale * b_y * (1.0 - b_y)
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
    'HAS_A': lambda args: args['A_log'] is not None,
    'HAS_BIAS': lambda args: args['dt_bias'] is not None,
    'HAS_SCALE': lambda args: args['scale'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
    'USE_LOWER_BOUND': lambda args: args['lower_bound'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({}, num_warps=num_warps)
        for num_warps in [1, 2, 4, 8]
    ],
    key=['H', 'BT', 'IS_VARLEN', 'REVERSE', 'USE_LOWER_BOUND'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T', 'NT'])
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
    NT,
    H: tl.constexpr,
    BT: tl.constexpr,
    REVERSE: tl.constexpr,
    HAS_A: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    pid = tl.program_id(0).to(tl.int64)
    NT_64 = NT.to(tl.int64)
    i_t = pid % NT_64
    i_bh = pid // NT_64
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

    # Reversing the load/store row indices lets reverse cumsum reuse the faster forward tl.cumsum path.
    if REVERSE:
        o_t = i_t * BT + (BT - 1 - tl.arange(0, BT))
    else:
        o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    p_g = g + bos * H + i_h + o_t * H
    p_o = o + bos * H + i_h + o_t * H

    b_g = tl.load(p_g, mask=m_t, other=0.0).to(tl.float32)
    if HAS_BIAS:
        b_g = b_g + tl.load(dt_bias + i_h).to(tl.float32)
    b_A = tl.load(A_log + i_h).to(tl.float32) if HAS_A else 1.0
    if not USE_LOWER_BOUND:
        b_gate = -(exp(b_A) if HAS_A else b_A) * softplus(b_g)
    else:
        b_gate = lower_bound * tl.sigmoid((exp(b_A) if HAS_A else b_A) * b_g)
    if REVERSE:
        b_gate = tl.where(m_t, b_gate, 0.0)

    b_o = tl.cumsum(b_gate, axis=0)
    if HAS_SCALE:
        b_o *= scale
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_t)


@triton.heuristics({
    'HAS_A': lambda args: args['A_log'] is not None,
    'HAS_BIAS': lambda args: args['dt_bias'] is not None,
    'HAS_SCALE': lambda args: args['scale'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
    'USE_LOWER_BOUND': lambda args: args['lower_bound'] is not None,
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
@triton.jit(do_not_specialize=['T', 'NT'])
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
    NT,
    H: tl.constexpr,
    S: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
    REVERSE: tl.constexpr,
    HAS_A: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    NS: tl.constexpr = (S + BS - 1) // BS
    pid = tl.program_id(0).to(tl.int64)
    NT_64 = NT.to(tl.int64)
    i_s = pid % NS
    pid_t_bh = pid // NS
    i_t = pid_t_bh % NT_64
    i_bh = pid_t_bh // NT_64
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

    b_g = tl.load(p_g, mask=m_s, other=0.0).to(tl.float32)
    if HAS_BIAS:
        b_bias = tl.load(dt_bias + i_h * S + o_s, mask=o_s < S, other=0.0).to(tl.float32)
        b_g = b_g + b_bias[None, :]

    b_A = tl.load(A_log + i_h).to(tl.float32) if HAS_A else 1.0
    if not USE_LOWER_BOUND:
        b_gate = -(exp(b_A) if HAS_A else b_A) * softplus(b_g)
    else:
        b_gate = lower_bound * tl.sigmoid((exp(b_A) if HAS_A else b_A) * b_g)
    if REVERSE:
        b_gate = tl.where(m_s, b_gate, 0.0)

    b_o = tl.cumsum(b_gate, axis=0)
    if HAS_SCALE:
        b_o *= scale
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_s)


@triton.heuristics({
    'HAS_A': lambda args: args['A_log'] is not None,
    'HAS_BIAS': lambda args: args['dt_bias'] is not None,
    'HAS_SCALE': lambda args: args['scale'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
    'USE_LOWER_BOUND': lambda args: args['lower_bound'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({}, num_warps=num_warps)
        for num_warps in [1, 2, 4, 8]
    ],
    key=['H', 'BT', 'IS_VARLEN', 'REVERSE', 'USE_LOWER_BOUND'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T', 'NT'])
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
    NT,
    H: tl.constexpr,
    BT: tl.constexpr,
    REVERSE: tl.constexpr,
    HAS_A: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    pid = tl.program_id(0).to(tl.int64)
    NT_64 = NT.to(tl.int64)
    i_t_idx = pid % NT_64
    i_bh = pid // NT_64
    i_b, i_h = i_bh // H, i_bh % H
    i_bt = i_b * NT_64 + i_t_idx
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t_idx * 2).to(tl.int32)
        if USE_GRAPH and i_n < 0:
            if HAS_A:
                tl.store(dA + i_bt * H + i_h, 0.0)
            if HAS_BIAS:
                tl.store(dbias + i_bt * H + i_h, 0.0)
            return
        i_t = tl.load(chunk_indices + i_t_idx * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        i_t = i_t_idx
        bos, eos = i_b * T, i_b * T + T

    if REVERSE:
        o_t = i_t * BT + (BT - 1 - tl.arange(0, BT))
    else:
        o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    p_dyg = dyg + bos * H + i_h + o_t * H
    p_g = g + bos * H + i_h + o_t * H
    p_dg = dg + bos * H + i_h + o_t * H

    b_dyg = tl.load(p_dyg, mask=m_t, other=0.0).to(tl.float32)
    b_dyg = tl.cumsum(b_dyg, axis=0)
    if HAS_SCALE:
        b_dyg *= scale
    b_dyg = tl.where(m_t, b_dyg, 0.0)

    b_g = tl.load(p_g, mask=m_t, other=0.0).to(tl.float32)
    if HAS_BIAS:
        b_g = b_g + tl.load(dt_bias + i_h).to(tl.float32)

    b_A = tl.load(A_log + i_h).to(tl.float32) if HAS_A else 1.0
    if not USE_LOWER_BOUND:
        b_neg_A = -(exp(b_A) if HAS_A else b_A)
        b_yg = b_neg_A * softplus(b_g)
        b_dg = b_neg_A * (b_dyg * tl.sigmoid(b_g))
        b_dg = tl.where(m_t, b_dg, 0.0)
        b_dA = tl.sum(tl.where(m_t, b_dyg * b_yg, 0.0), 0) if HAS_A else 0.0
    else:
        b_exp_A = exp(b_A) if HAS_A else b_A
        b_inner = b_exp_A * b_g
        # avoid cancellation in 1 - sigmoid(z) when the bounded gate saturates
        b_r = tl.exp(-tl.abs(b_inner))
        b_inv = 1.0 / (1.0 + b_r)
        b_dsig = b_r * (b_inv * b_inv)
        b_dg = b_dyg * (lower_bound * b_dsig) * b_exp_A
        b_dg = tl.where(m_t, b_dg, 0.0)
        b_dA = tl.sum(tl.where(m_t, b_dg * b_g, 0.0), 0) if HAS_A else 0.0

    tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), mask=m_t)
    if HAS_A:
        tl.store(dA + i_bt * H + i_h, b_dA)
    if HAS_BIAS:
        b_dbias = tl.sum(b_dg, 0)
        tl.store(dbias + i_bt * H + i_h, b_dbias)


@triton.heuristics({
    'HAS_A': lambda args: args['A_log'] is not None,
    'HAS_BIAS': lambda args: args['dt_bias'] is not None,
    'HAS_SCALE': lambda args: args['scale'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
    'USE_LOWER_BOUND': lambda args: args['lower_bound'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({}, num_warps=num_warps)
        for num_warps in [1, 2, 4]
    ],
    key=['H', 'S', 'BT', 'BS', 'IS_VARLEN', 'REVERSE', 'USE_LOWER_BOUND'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T', 'NT'])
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
    NT,
    H: tl.constexpr,
    S: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
    REVERSE: tl.constexpr,
    HAS_A: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    NS: tl.constexpr = (S + BS - 1) // BS
    pid = tl.program_id(0).to(tl.int64)
    NT_64 = NT.to(tl.int64)
    i_s = pid % NS
    pid_t_bh = pid // NS
    i_t_idx = pid_t_bh % NT_64
    i_bh = pid_t_bh // NT_64
    i_b, i_h = i_bh // H, i_bh % H
    i_bt = i_b * NT_64 + i_t_idx
    o_s = i_s * BS + tl.arange(0, BS)
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t_idx * 2).to(tl.int32)
        if USE_GRAPH and i_n < 0:
            if HAS_A:
                tl.store(dA + (i_bt * NS + i_s) * H + i_h, 0.0)
            if HAS_BIAS:
                tl.store(dbias + (i_bt * H + i_h) * S + o_s, tl.zeros([BS], dtype=tl.float32), mask=o_s < S)
            return
        i_t = tl.load(chunk_indices + i_t_idx * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        i_t = i_t_idx
        bos, eos = i_b * T, i_b * T + T

    if REVERSE:
        o_t = i_t * BT + (BT - 1 - tl.arange(0, BT))
    else:
        o_t = i_t * BT + tl.arange(0, BT)
    m_s = (o_t[:, None] < T) & (o_s[None, :] < S)
    p_dyg = dyg + (bos * H + i_h) * S + o_t[:, None] * (H * S) + o_s[None, :]
    p_g = g + (bos * H + i_h) * S + o_t[:, None] * (H * S) + o_s[None, :]
    p_dg = dg + (bos * H + i_h) * S + o_t[:, None] * (H * S) + o_s[None, :]

    b_dyg = tl.load(p_dyg, mask=m_s, other=0.0).to(tl.float32)
    b_dyg = tl.cumsum(b_dyg, axis=0)
    if HAS_SCALE:
        b_dyg *= scale
    b_dyg = tl.where(m_s, b_dyg, 0.0)

    b_g = tl.load(p_g, mask=m_s, other=0.0).to(tl.float32)
    if HAS_BIAS:
        b_g = b_g + tl.load(dt_bias + i_h * S + o_s, mask=o_s < S, other=0.0).to(tl.float32)[None, :]

    b_A = tl.load(A_log + i_h).to(tl.float32) if HAS_A else 1.0
    if not USE_LOWER_BOUND:
        b_neg_A = -(exp(b_A) if HAS_A else b_A)
        b_yg = b_neg_A * softplus(b_g)
        b_dg = b_neg_A * (b_dyg * tl.sigmoid(b_g))
        b_dg = tl.where(m_s, b_dg, 0.0)
        b_dA = tl.sum(tl.where(m_s, b_dyg * b_yg, 0.0)) if HAS_A else 0.0
    else:
        b_exp_A = exp(b_A) if HAS_A else b_A
        b_inner = b_exp_A * b_g
        # avoid cancellation in 1 - sigmoid(z) when the bounded gate saturates
        b_r = tl.exp(-tl.abs(b_inner))
        b_inv = 1.0 / (1.0 + b_r)
        b_dsig = b_r * (b_inv * b_inv)
        b_dg = b_dyg * (lower_bound * b_dsig) * b_exp_A
        b_dg = tl.where(m_s, b_dg, 0.0)
        b_dA = tl.sum(tl.where(m_s, b_dg * b_g, 0.0)) if HAS_A else 0.0

    tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), mask=m_s)
    if HAS_A:
        tl.store(dA + (i_bt * NS + i_s) * H + i_h, b_dA)
    if HAS_BIAS:
        b_dbias = tl.sum(b_dg, 0)
        tl.store(dbias + (i_bt * H + i_h) * S + o_s, b_dbias, mask=o_s < S)


@input_guard
@dispatch
def chunk_gate_cumsum_fwd(
    g: torch.Tensor,
    chunk_size: int,
    scale: float | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    lower_bound: float | None = None,
    reverse: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    output_dtype: torch.dtype | None = torch.float,
    use_gate: bool = True,
    use_graph: bool = False,
) -> torch.Tensor:
    """Fused gate activation and chunk-local cumulative sum for 3D ``[B, T, H]`` or 4D ``[B, T, H, K]`` inputs.

    When ``use_gate=False``, delegates directly to :func:`chunk_local_cumsum`.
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
        raise ValueError(f"Unsupported input shape {g.shape}, expected (B, T, H) or (B, T, H, D)")

    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    B, T, H = g.shape[:3]
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    o = torch.empty_like(g, dtype=output_dtype or g.dtype)
    if NT == 0:
        return o

    if g.ndim == 3:
        grid = (NT * B * H,)
        chunk_gate_cumsum_fwd_scalar_kernel[grid](
            g=g,
            A_log=A_log,
            dt_bias=dt_bias,
            o=o,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            lower_bound=lower_bound,
            T=T,
            NT=NT,
            H=H,
            BT=BT,
            REVERSE=reverse,
            USE_GRAPH=use_graph,
        )
    else:
        S = g.shape[3]

        def grid(meta):
            return (triton.cdiv(S, meta['BS']) * NT * B * H,)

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
            NT=NT,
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
    chunk_size: int,
    g: torch.Tensor | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    lower_bound: float | None = None,
    scale: float | None = None,
    reverse: bool = True,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    output_dtype: torch.dtype | None = None,
    use_gate: bool = True,
    use_graph: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Fused chunk-local cumulative sum and gate backward for 3D ``[B, T, H]`` or 4D ``[B, T, H, K]`` inputs.

    When ``use_gate=False``, delegates directly to :func:`chunk_local_cumsum` and returns ``(dg, None, None)``.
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
        raise ValueError("`g` (pre-activation gate input) must be provided when `use_gate=True`.")
    if g.shape != dg.shape:
        raise ValueError(f"Shape mismatch between `g` {g.shape} and `dg` {dg.shape}.")
    if cu_seqlens is not None:
        assert dg.shape[0] == 1, "Only batch size 1 is supported when cu_seqlens are provided"
    assert chunk_size == 2 ** (chunk_size.bit_length() - 1), "chunk_size must be a power of 2"
    if dg.ndim not in (3, 4):
        raise ValueError(f"Unsupported input shape {dg.shape}, expected (B, T, H) or (B, T, H, D)")

    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    B, T, H = dg.shape[:3]
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    dg_out = torch.empty_like(g, dtype=output_dtype or g.dtype)
    if NT == 0:
        dA = torch.zeros_like(A_log) if A_log is not None else None
        dbias = torch.zeros_like(dt_bias) if dt_bias is not None else None
        return dg_out, dA, dbias

    if dg.ndim == 3:
        dA = dg.new_empty(B * NT, H, dtype=torch.float32) if A_log is not None else None
        dbias = dg.new_empty(B * NT, H, dtype=torch.float32) if dt_bias is not None else None
        grid = (NT * B * H,)
        chunk_gate_cumsum_bwd_scalar_kernel[grid](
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
            NT=NT,
            H=H,
            BT=BT,
            REVERSE=reverse,
            USE_GRAPH=use_graph,
        )
    else:
        S = dg.shape[3]
        # BS=16 avoids register pressure and inter-warp reductions at num_warps=1 while staying sector-aligned.
        BS = 16 if S <= 256 else 32
        NS = triton.cdiv(S, BS)
        dA = dg.new_empty(B * NT * NS, H, dtype=torch.float32) if A_log is not None else None
        dbias = dg.new_empty(B * NT, H * S, dtype=torch.float32) if dt_bias is not None else None
        grid = (NS * NT * B * H,)
        chunk_gate_cumsum_bwd_vector_kernel[grid](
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
            NT=NT,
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


class ChunkGateCumsumFunction(torch.autograd.Function):
    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(
        ctx,
        g: torch.Tensor,
        A_log: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        chunk_size: int,
        scale: float | None = None,
        lower_bound: float | None = None,
        reverse: bool = False,
        cu_seqlens: torch.LongTensor | None = None,
        chunk_indices: torch.LongTensor | None = None,
        output_dtype: torch.dtype | None = torch.float,
        use_gate: bool = True,
        use_graph: bool = False,
    ) -> torch.Tensor:
        o = chunk_gate_cumsum_fwd(
            g=g,
            chunk_size=chunk_size,
            scale=scale,
            A_log=A_log,
            dt_bias=dt_bias,
            lower_bound=lower_bound,
            reverse=reverse,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            output_dtype=output_dtype,
            use_gate=use_gate,
            use_graph=use_graph,
        )
        ctx.save_for_backward(g if use_gate else None, A_log, dt_bias, cu_seqlens, chunk_indices)
        ctx.chunk_size = chunk_size
        ctx.scale = scale
        ctx.lower_bound = lower_bound
        ctx.reverse = reverse
        ctx.use_gate = use_gate
        ctx.use_graph = use_graph
        ctx.g_dtype = g.dtype
        return o

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx, dy: torch.Tensor):
        g, A_log, dt_bias, cu_seqlens, chunk_indices = ctx.saved_tensors
        dg, dA, dbias = chunk_gate_cumsum_bwd(
            dg=dy,
            chunk_size=ctx.chunk_size,
            g=g,
            A_log=A_log,
            dt_bias=dt_bias,
            lower_bound=ctx.lower_bound,
            scale=ctx.scale,
            reverse=not ctx.reverse,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            output_dtype=ctx.g_dtype,
            use_gate=ctx.use_gate,
            use_graph=ctx.use_graph,
        )
        return dg, dA, dbias, None, None, None, None, None, None, None, None, None


@torch.compiler.disable
def chunk_gate_cumsum(
    g: torch.Tensor,
    chunk_size: int,
    scale: float | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    lower_bound: float | None = None,
    reverse: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    output_dtype: torch.dtype | None = torch.float,
    use_gate: bool = True,
    use_graph: bool = False,
) -> torch.Tensor:
    return ChunkGateCumsumFunction.apply(
        g,
        A_log,
        dt_bias,
        chunk_size,
        scale,
        lower_bound,
        reverse,
        cu_seqlens,
        chunk_indices,
        output_dtype,
        use_gate,
        use_graph,
    )
