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

# keep the single-row budget separate from the number of rows in a tile.
_FWD_MEM_MULT = 2.0
_BWD_MEM_MULT = 4.0
# On Ascend 950, the split FP32 projection needs 322.5 KiB for a 64 x 128
# tile under multibuffering, just over ten FP32 tiles. A single wide row still fits.
_ASCEND_950_FP32_BWD_MEM_MULT = 11.0
_UB_SAFETY_MARGIN = 0.85
# legacy byte cap when UB capacity cannot be detected (65536 // fp32).
_FALLBACK_MAX_BD = 65536 // 4
# cap row tile to keep compile variants small and match the CUDA BT list.
_MAX_BT = 128


def _get_l2norm_tiles(D: int, is_forward: bool, *, fp32_from_input: bool = False) -> tuple[int, int]:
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
    if is_ascend_950 and fp32_from_input:
        memory_multiplier = _ASCEND_950_FP32_BWD_MEM_MULT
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


@triton.jit
def _round_high(value, DROP_BITS: tl.constexpr):
    bits = value.to(tl.int32, bitcast=True)
    return ((bits + (1 << (DROP_BITS - 1))) & (-1 << DROP_BITS)).to(tl.float32, bitcast=True)


@triton.jit
def _l2norm_bwd_from_input(b_x, b_dy, b_rstd, eps, DTYPE: tl.constexpr):
    # split products to fit the 24 significant bits of FP32.
    DROP_BITS: tl.constexpr = 11 if tl.float16 == DTYPE else (8 if tl.bfloat16 == DTYPE else 12)
    if tl.float32 == DTYPE:
        b_x_hi = _round_high(b_x, 12)
        b_x_lo = b_x - b_x_hi

    b_inv_sq = b_rstd * b_rstd
    b_residual = b_dy
    b_coeff = tl.full((b_rstd.shape[0],), 0., tl.float32)
    # a first subtraction can leave a parallel component larger than the epsilon gradient.
    for step in tl.static_range(2):
        b_offset = tl.sum(b_residual * b_x, 1) * b_inv_sq
        if step == 0 and tl.float32 == DTYPE:
            # refine the initial coefficient before subtracting a nearly parallel product.
            b_error = b_residual - b_x * b_offset[:, None]
            b_offset += tl.sum(b_error * b_x, 1) * b_inv_sq
        b_hi = _round_high(b_offset, DROP_BITS)
        b_lo = b_offset - b_hi
        if tl.float32 == DTYPE:
            b_residual = b_residual - b_x_hi * b_hi[:, None]
            b_residual -= b_x_lo * b_hi[:, None]
            b_residual -= b_x_hi * b_lo[:, None]
            b_residual -= b_x_lo * b_lo[:, None]
        else:
            b_residual = (b_residual - b_x * b_hi[:, None]) - b_x * b_lo[:, None]
        b_coeff += b_offset

    # for r = dy - c*x, dx = s * (r - x*s²*(dot(x, r) - eps*c)), with s = rstd.
    b_correction = (tl.sum(b_residual * b_x, 1) - eps * b_coeff) * b_inv_sq
    return (b_residual - b_x * b_correction[:, None]) * b_rstd[:, None]


@triton.jit(do_not_specialize=['T'])
def l2norm_bwd_kernel(
    y, rstd, dy, dx, eps, T, T_OFFSET, D: tl.constexpr, BD: tl.constexpr, BT: tl.constexpr, FROM_INPUT: tl.constexpr,
):
    i_t = tl.program_id(0) + T_OFFSET
    rows = tl.cast(i_t, tl.int64) * BT + tl.arange(0, BT)
    cols = tl.arange(0, BD)
    mask = (rows[:, None] < T) & (cols[None, :] < D)

    b_y = tl.load(y + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    b_rstd = tl.load(rstd + rows, mask=rows < T, other=0.0).to(tl.float32)
    b_dy = tl.load(dy + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    if FROM_INPUT:
        b_dx = _l2norm_bwd_from_input(b_y, b_dy, b_rstd, eps, y.dtype.element_ty)
    elif y.dtype.element_ty == tl.float16:
        # restore the squared length 1 - eps * rstd² lost when rounding y. Zero rows have no projection.
        b_inv_sq = b_rstd * b_rstd
        b_norm_sq = tl.sum(b_y * b_y, 1)
        b_weight = tl.maximum(0., 1. - eps * b_inv_sq) / tl.where(b_norm_sq > 0., b_norm_sq, 1.)
        b_coeff = _round_high(tl.sum(b_dy * b_y, 1) * b_weight, 11)
        b_residual = b_dy - b_y * b_coeff[:, None]
        b_correction = tl.sum(b_residual * b_y, 1) * b_weight - eps * b_coeff * b_inv_sq
        b_dx = (b_residual - b_y * b_correction[:, None]) * b_rstd[:, None]
    elif y.dtype.element_ty == tl.bfloat16:
        # folding the BF16 rounding steps into one FP32 expression misses the reference VJP by another ~0.2%.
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
    # 1 bf16 ulp, so the LOWP norm-rounding branch must stay off here.
    lowp = False
    for nt_off, nt_len in iter_axis_launch_chunks(axis_size=NT, other_grid_product=1, max_grid=ASCEND_MAX_GRID_DIM):
        l2norm_fwd_kernel[(nt_len,)](
            x=x, y=y, rstd=rstd, eps=eps, T=T, T_OFFSET=nt_off, D=D, BD=BD, BT=BT, LOWP=lowp,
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
    return _l2norm_bwd(y, rstd, dy, eps, from_input=False)


def _l2norm_bwd(source: torch.Tensor, rstd: torch.Tensor, dy: torch.Tensor, eps: float, from_input: bool):
    assert dy.shape == source.shape
    y = source.reshape(-1, source.shape[-1]).contiguous()
    dy = dy.reshape(-1, dy.shape[-1]).contiguous()
    rstd = rstd.reshape(-1).contiguous()
    dx = torch.empty_like(y)
    T, D = y.shape
    assert rstd.numel() == T

    BD, BT = _get_l2norm_tiles(D=D, is_forward=False, fp32_from_input=from_input and source.dtype == torch.float32)
    NT = triton.cdiv(T, BT)
    for nt_off, nt_len in iter_axis_launch_chunks(axis_size=NT, other_grid_product=1, max_grid=ASCEND_MAX_GRID_DIM):
        l2norm_bwd_kernel[(nt_len,)](
            y=y,
            rstd=rstd,
            dy=dy,
            dx=dx,
            eps=eps,
            T=T,
            T_OFFSET=nt_off,
            D=D,
            BD=BD,
            BT=BT,
            FROM_INPUT=from_input,
        )
    return dx.view(source.shape)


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
        return _l2norm_bwd(x, rstd, dy, ctx.eps, from_input=True), None, None


@register(l2norm, backend=TritonAscendBackend)
def l2norm_npu(x: torch.Tensor, eps: float = 1e-6, output_dtype: torch.dtype | None = None) -> torch.Tensor:
    return _L2NormFunction.apply(x, eps, output_dtype)
