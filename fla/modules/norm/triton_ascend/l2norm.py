# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""L2 normalization kernels adapted for triton-ascend on Ascend NPU."""

import torch
import triton
import triton.language as tl

from fla.backends import TritonAscendBackend, register
from fla.modules.norm.l2norm import l2norm, l2norm_bwd, l2norm_fwd
from fla.utils import autocast_custom_bwd, autocast_custom_fwd, input_guard, is_ascend_950
from fla.utils.ascend_ub_manager import (
    ASCEND_MAX_GRID_DIM,
    compute_row_tile_block_size,
    compute_ub_block_size,
    iter_axis_launch_chunks,
)

# peak live fp32 tiles relative to [BT, BD].
# forward keeps ~b_x/b_y and direct backward keeps b_y/b_dy/b_dx plus reduction temps.
# calibrated multipliers avoid UB overflow under Ascend multi-buffering;
# backward overflows at BT=128, BD=128, while BT=64 is safe.
_FWD_MEM_MULT = 2.0
_BWD_MEM_MULT = 4.0
# The branch keeps extra tiles live. Limit rows without shrinking the supported feature width.
_INPUT_BWD_MEM_MULT = 11.0 if is_ascend_950 else 8.0
_UB_SAFETY_MARGIN = 0.85
# legacy byte cap when UB capacity cannot be detected (65536 // fp32).
_FALLBACK_MAX_BD = 65536 // 4
# cap row tile to keep compile variants small and match the CUDA BT list.
_MAX_BT = 128


def _get_l2norm_tiles(D: int, is_forward: bool, from_input: bool = False) -> tuple[int, int]:
    """Return (BD, BT) under UB constraints. BT may be 1 for large D."""
    memory_multiplier = _FWD_MEM_MULT if is_forward else _BWD_MEM_MULT
    BD = compute_ub_block_size(
        dim_size=D,
        memory_multiplier=memory_multiplier,
        safety_margin=_UB_SAFETY_MARGIN,
        fallback=_FALLBACK_MAX_BD,
        desired=triton.next_power_of_2(D),
    )
    if D > BD:
        raise RuntimeError(
            f"L2Norm feature dim {D} exceeds UB-safe block size {BD}. "
            "Column-tiled kernels are not yet implemented for this size."
        )
    if from_input:
        memory_multiplier = _INPUT_BWD_MEM_MULT
    # large synthetic row dim so BT is limited by UB, not by a host-side T guess.
    BT = compute_row_tile_block_size(
        row_dim=1 << 20,
        fixed_dim=BD,
        memory_multiplier=memory_multiplier,
        tiling_row=True,
        safety_margin=_UB_SAFETY_MARGIN,
        fallback=16,
        min_block=1,
        max_block=_MAX_BT,
    )
    return BD, BT


@triton.jit(do_not_specialize=['T'])
def l2norm_fwd_kernel(x, y, rstd, eps, T, T_OFFSET, D: tl.constexpr, BD: tl.constexpr, BT: tl.constexpr, LOWP: tl.constexpr):
    i_t = tl.program_id(0) + T_OFFSET
    rows = tl.cast(i_t, tl.int64) * BT + tl.arange(0, BT)
    cols = tl.arange(0, BD)
    mask = (rows[:, None] < T) & (cols[None, :] < D)

    b_x = tl.load(x + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    b_var = tl.sum(b_x * b_x, 1) + eps
    b_rstd = 1 / tl.sqrt(b_var)
    if LOWP:
        b_y = b_x / tl.sqrt(b_var)[:, None]
    else:
        b_y = b_x * b_rstd[:, None]

    tl.store(y + rows[:, None] * D + cols[None, :], b_y.to(y.dtype.element_ty), mask=mask)
    tl.store(rstd + rows, b_rstd.to(rstd.dtype.element_ty), mask=rows < T)


@triton.jit(do_not_specialize=['T'])
def l2norm_bwd_kernel(y, rstd, dy, dx, T, T_OFFSET, D: tl.constexpr, BD: tl.constexpr, BT: tl.constexpr, LOWP: tl.constexpr):
    i_t = tl.program_id(0) + T_OFFSET
    rows = tl.cast(i_t, tl.int64) * BT + tl.arange(0, BT)
    cols = tl.arange(0, BD)
    mask = (rows[:, None] < T) & (cols[None, :] < D)

    b_y = tl.load(y + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    b_rstd = tl.load(rstd + rows, mask=rows < T, other=0.0).to(tl.float32)
    b_dy = tl.load(dy + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    if LOWP:
        # Each bf16 op rounds. Folding them into one fp32 expression misses the
        # reference VJP by another ~0.2%.
        b_n = (1 / b_rstd).to(y.dtype.element_ty)
        b_dy = b_dy.to(y.dtype.element_ty)
        b_q = (b_y * b_n.to(tl.float32)[:, None]).to(y.dtype.element_ty)
        b_dot = tl.sum(b_dy.to(tl.float32) * b_q.to(tl.float32), 1).to(y.dtype.element_ty)
        b_n3 = b_n * b_n * b_n
        b_div = (b_dy.to(tl.float32) / b_n.to(tl.float32)[:, None]).to(y.dtype.element_ty)
        b_term = (
            b_q.to(tl.float32) * b_dot.to(tl.float32)[:, None] / b_n3.to(tl.float32)[:, None]
        ).to(y.dtype.element_ty)
        b_dx = (b_div.to(tl.float32) - b_term.to(tl.float32)).to(y.dtype.element_ty).to(tl.float32)
    else:
        b_dx = b_dy * b_rstd[:, None] - tl.sum(b_dy * b_y, 1)[:, None] * b_y * b_rstd[:, None]
    tl.store(dx + rows[:, None] * D + cols[None, :], b_dx.to(dx.dtype.element_ty), mask=mask)


@triton.jit
def _round_high(value, DROP_BITS: tl.constexpr):
    bits = value.to(tl.int32, bitcast=True)
    return ((bits + (1 << (DROP_BITS - 1))) & (-1 << DROP_BITS)).to(tl.float32, bitcast=True)


@triton.jit
def _refine_projection(b_v, b_dy, b_rstd, b_finite, eps, BT: tl.constexpr, UNROLL: tl.constexpr, DTYPE: tl.constexpr):
    # Reserve exponent headroom for the dot product when the gradient sum of squares overflowed.
    b_rescale = tl.where(b_finite, 1., 1024.)
    b_dy *= tl.where(b_finite, 1., 2.**-10)[:, None]
    b_radial = eps * (b_rstd * b_rstd)
    # power-of-two scaling preserves the input significand and zeros rows whose forward sum overflowed.
    b_scale = _round_high(b_rstd, 23)
    b_v *= b_scale[:, None]
    b_ratio = b_rstd / tl.where(b_scale > 0., b_scale, 1.)
    b_weight = b_ratio * b_ratio

    # reserve enough bits in each product for the input significand including the implicit leading bit.
    SPLIT: tl.constexpr = tl.float32 == DTYPE
    DROP_BITS: tl.constexpr = min(12, DTYPE.fp_mantissa_width + 1)
    if SPLIT:
        b_hi = _round_high(b_v, 12)
        b_lo = b_v - b_hi
    b_residual = b_dy
    b_coeff = tl.full((BT,), 0., tl.float32)
    STEPS: tl.constexpr = 4 if SPLIT else 3
    for _ in tl.range(STEPS, loop_unroll_factor=STEPS if UNROLL else 1):
        b_offset = _round_high(tl.sum(b_residual * b_v, 1) * b_weight, DROP_BITS)
        if SPLIT:
            b_residual = (b_residual - b_hi * b_offset[:, None]) - b_lo * b_offset[:, None]
        else:
            b_residual -= b_v * b_offset[:, None]
        b_coeff += b_offset

    # add the radial term after the projection so it survives cancellation in the residual.
    b_correction = tl.sum(b_residual * b_v, 1) * b_weight
    b_tangent = b_residual - b_v * b_correction[:, None]
    b_dx = (b_tangent + b_v * (b_radial * b_coeff)[:, None]) * (b_rstd * b_rescale)[:, None]
    return b_dx


@triton.jit
def _load_bwd_inputs(x, rstd, dy, o_x, o_t, m_x, T):
    b_v = tl.load(x + o_x, mask=m_x, other=0.0).to(tl.float32)
    b_rstd = tl.load(rstd + o_t, mask=o_t < T, other=0.0).to(tl.float32)
    b_dy = tl.load(dy + o_x, mask=m_x, other=0.0).to(tl.float32)
    return b_v, b_rstd, b_dy


@triton.jit(do_not_specialize=['T'])
def l2norm_bwd_kernel_from_input(
    x, rstd, dy, dx, eps, T, T_OFFSET, D: tl.constexpr, BD: tl.constexpr, BT: tl.constexpr, UNROLL: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64) + T_OFFSET
    o_t = i_t * BT + tl.arange(0, BT)
    o_d = tl.arange(0, BD)
    m_x = (o_t[:, None] < T) & (o_d[None, :] < D)
    o_x = o_t[:, None] * D + o_d[None, :]

    b_v, b_rstd, b_dy = _load_bwd_inputs(x, rstd, dy, o_x, o_t, m_x, T)
    b_y = b_v * b_rstd[:, None]
    b_dot = tl.sum(b_dy * b_y, 1)
    b_sq = tl.sum(b_dy * b_dy, 1)
    # For r = dy - dot * y, <dy, r> = ||dy||^2 - dot^2. Use one projection only
    # when at least half the gradient norm is guaranteed to survive in exact arithmetic.
    b_finite = b_sq < float('inf')
    b_safe = ((b_dot * b_dot < 0.5 * b_sq) | (b_dot == 0.)) & b_finite
    # Wide rows use one row per program. Keeping inputs live across the branch overflows UB.
    if tl.max(tl.where(b_safe, 0., 1.), 0) > 0.:
        if BD > 4096:
            b_v, b_rstd, b_dy = _load_bwd_inputs(x, rstd, dy, o_x, o_t, m_x, T)
        b_dx = _refine_projection(b_v, b_dy, b_rstd, b_finite, eps, BT, UNROLL, x.dtype.element_ty)
        if BD <= 4096:
            # Keep ordinary rows independent of neighboring rows that need refinement.
            b_dx = tl.where(b_safe[:, None], (b_dy - b_y * b_dot[:, None]) * b_rstd[:, None], b_dx)
    else:
        if BD > 4096:
            b_v, b_rstd, b_dy = _load_bwd_inputs(x, rstd, dy, o_x, o_t, m_x, T)
            b_y = b_v * b_rstd[:, None]
        b_dx = (b_dy - b_y * b_dot[:, None]) * b_rstd[:, None]
    tl.store(dx + o_x, b_dx.to(dx.dtype.element_ty), mask=m_x)


def _launch_l2norm_fwd_kernel(
    x: torch.Tensor,
    y: torch.Tensor,
    rstd: torch.Tensor,
    eps: float,
    T: int,
    D: int,
    BD: int,
    BT: int,
):
    NT = triton.cdiv(T, BT)
    # the forward follows the fp32-accumulating reference (F.normalize(x.float())):
    # torch_npu's bf16-input F.normalize rounds the norm to bf16 and differs by
    # 1 bf16 ulp, so the LOWP norm-rounding branch must stay off here. The
    # backward keeps its own dtype-driven LOWP VJP mimic below.
    lowp = False
    for nt_off, nt_len in iter_axis_launch_chunks(axis_size=NT, other_grid_product=1, max_grid=ASCEND_MAX_GRID_DIM):
        l2norm_fwd_kernel[(nt_len,)](
            x=x, y=y, rstd=rstd, eps=eps, T=T, T_OFFSET=nt_off, D=D, BD=BD, BT=BT, LOWP=lowp,
        )


def _launch_l2norm_bwd_kernel(
    y: torch.Tensor,
    rstd: torch.Tensor,
    dy: torch.Tensor,
    dx: torch.Tensor,
    T: int,
    D: int,
    BD: int,
    BT: int,
):
    NT = triton.cdiv(T, BT)
    lowp = y.dtype != torch.float32
    for nt_off, nt_len in iter_axis_launch_chunks(axis_size=NT, other_grid_product=1, max_grid=ASCEND_MAX_GRID_DIM):
        l2norm_bwd_kernel[(nt_len,)](
            y=y, rstd=rstd, dy=dy, dx=dx, T=T, T_OFFSET=nt_off, D=D, BD=BD, BT=BT, LOWP=lowp,
        )


@register(l2norm_fwd, backend=TritonAscendBackend)
def l2norm_fwd_npu(x: torch.Tensor, eps: float = 1e-6, output_dtype: torch.dtype | None = None):
    x_shape_og = x.shape
    x = x.reshape(-1, x.shape[-1]).contiguous()
    if output_dtype is None:
        y = torch.empty_like(x)
    else:
        y = torch.empty_like(x, dtype=output_dtype)
    assert y.stride(-1) == 1
    T, D = x.shape[0], x.shape[-1]

    BD, BT = _get_l2norm_tiles(D=D, is_forward=True)
    rstd = torch.empty((T,), dtype=torch.float32, device=x.device)
    _launch_l2norm_fwd_kernel(x=x, y=y, rstd=rstd, eps=eps, T=T, D=D, BD=BD, BT=BT)
    return y.view(x_shape_og), rstd.view(x_shape_og[:-1])


@register(l2norm_bwd, backend=TritonAscendBackend)
def l2norm_bwd_npu(y: torch.Tensor, rstd: torch.Tensor, dy: torch.Tensor, eps: float = 1e-6):
    # epsilon is already included in the saved inverse norms.
    del eps
    y_shape_og = y.shape
    assert dy.shape == y.shape
    y = y.reshape(-1, y.shape[-1]).contiguous()
    dy = dy.reshape(-1, dy.shape[-1]).contiguous()
    rstd = rstd.reshape(-1).contiguous()
    dx = torch.empty_like(y)
    T, D = y.shape[0], y.shape[-1]
    assert rstd.numel() == T

    BD, BT = _get_l2norm_tiles(D=D, is_forward=False)
    _launch_l2norm_bwd_kernel(y=y, rstd=rstd, dy=dy, dx=dx, T=T, D=D, BD=BD, BT=BT)
    return dx.view(y_shape_og)


def _l2norm_bwd_from_input(x: torch.Tensor, rstd: torch.Tensor, dy: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x, rstd, dy = x.contiguous(), rstd.contiguous(), dy.contiguous()
    T, D = rstd.numel(), x.shape[-1]
    BD, BT = _get_l2norm_tiles(D=D, is_forward=False, from_input=True)
    NT = triton.cdiv(T, BT)
    dx = torch.empty_like(x)
    # Unrolling can break fusion or overflow UB on A5 (https://github.com/fla-org/flash-linear-attention/pull/2138).
    unroll = not (is_ascend_950 and BD > 4096)
    for nt_off, nt_len in iter_axis_launch_chunks(axis_size=NT, other_grid_product=1, max_grid=ASCEND_MAX_GRID_DIM):
        l2norm_bwd_kernel_from_input[(nt_len,)](
            x=x,
            rstd=rstd,
            dy=dy,
            dx=dx,
            eps=eps,
            T=T,
            T_OFFSET=nt_off,
            D=D,
            BD=BD,
            BT=BT,
            UNROLL=unroll,
        )
    return dx


class _L2NormFunction(torch.autograd.Function):
    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(ctx, x, eps, output_dtype):
        y, rstd = l2norm_fwd_npu(x=x, eps=eps, output_dtype=output_dtype)
        # the rounded output can lose both the original direction and the epsilon contribution.
        ctx.save_for_backward(x, rstd)
        ctx.eps = eps
        return y

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx, dy):
        x, rstd = ctx.saved_tensors
        dx = _l2norm_bwd_from_input(x=x, rstd=rstd, dy=dy, eps=ctx.eps)
        return dx, None, None


@register(l2norm, backend=TritonAscendBackend)
def l2norm_npu(x: torch.Tensor, eps: float = 1e-6, output_dtype: torch.dtype | None = None) -> torch.Tensor:
    return _L2NormFunction.apply(x, eps, output_dtype)
