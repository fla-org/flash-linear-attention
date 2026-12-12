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
from fla.modules.norm.l2norm import l2norm_bwd, l2norm_fwd
from fla.utils.ascend_ub_manager import (
    ASCEND_MAX_GRID_DIM,
    compute_row_tile_block_size,
    compute_ub_block_size,
    iter_axis_launch_chunks,
)

# peak live fp32 tiles relative to [BT, BD].
# forward keeps ~b_x/b_y; backward keeps b_y/b_dy/b_dx plus reduction temps.
# calibrated multipliers avoid UB overflow under Ascend multi-buffering;
# backward overflows at BT=128, BD=128, while BT=64 is safe.
_FWD_MEM_MULT = 2.0
_BWD_MEM_MULT = 4.0
_UB_SAFETY_MARGIN = 0.85
# legacy byte cap when UB capacity cannot be detected (65536 // fp32).
_FALLBACK_MAX_BD = 65536 // 4
# cap row tile to keep compile variants small and match the CUDA BT list.
_MAX_BT = 128


def _get_l2norm_tiles(D: int, is_forward: bool) -> tuple[int, int]:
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
