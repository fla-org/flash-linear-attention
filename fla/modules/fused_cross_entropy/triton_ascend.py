# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Fused cross-entropy kernels adapted for triton-ascend on Huawei NPU."""

import torch
import triton
import triton.language as tl
from triton.language.math import tanh

from fla.backends import TritonAscendBackend, register
from fla.modules.fused_cross_entropy.ops import cross_entropy_loss
from fla.ops.utils.op import exp, log
from fla.utils import input_guard
from fla.utils.ascend_ub_manager import ASCEND_MAX_GRID_DIM, compute_vocab_block_size, iter_axis_launch_chunks

# cross-entropy fwd/bwd peak fp32 buffers along vocab dimension.
_CE_FWD_MEM_MULT = 8.0
_CE_BWD_MEM_MULT = 12.0


@triton.heuristics({"HAS_SMOOTHING": lambda args: args["label_smoothing"] > 0.0})
@triton.jit
def cross_entropy_fwd_kernel(
    loss_ptr,
    lse_ptr,
    z_loss_ptr,
    logits_ptr,
    labels_ptr,
    label_smoothing,
    logit_scale,
    lse_square_scale,
    logit_softcapping: tl.constexpr,
    ignore_index,
    total_classes,
    class_start_idx,
    n_cols,
    n_rows,
    logits_row_stride,
    ROW_OFFSET,
    BLOCK_SIZE: tl.constexpr,
    HAS_SMOOTHING: tl.constexpr,
    HAS_SOFTCAPPING: tl.constexpr,
    SPLIT: tl.constexpr,
):
    row_idx = tl.program_id(0)
    abs_row_idx = row_idx + ROW_OFFSET
    col_block_idx = tl.program_id(1)
    logits_ptr = logits_ptr + tl.cast(row_idx, tl.int64) * logits_row_stride
    col_offsets = col_block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    label_idx = tl.load(labels_ptr + row_idx)
    logits = tl.load(logits_ptr + col_offsets, mask=col_offsets < n_cols, other=-float("inf"))
    logits = logits.to(tl.float32) * logit_scale
    if HAS_SOFTCAPPING:
        logits = logit_softcapping * tanh(logits / logit_softcapping)
    # Non-positive scale and tanh turn the -inf padding into NaN or a finite value,
    # which leaks into the online logsumexp on a partial vocab tile.
    logits = tl.where(col_offsets < n_cols, logits, -float("inf"))
    max_logits = tl.max(logits, 0)
    if HAS_SMOOTHING:
        sum_logits = tl.sum(tl.where(col_offsets < n_cols, logits, 0.0), 0)
    max_safe = tl.where(max_logits == -float("inf"), 0.0, max_logits)
    lse = tl.where(
        max_logits == -float("inf"),
        -float("inf"),
        log(tl.sum(exp(logits - max_safe), 0)) + max_logits,
    )
    tl.store(lse_ptr + col_block_idx * n_rows + abs_row_idx, lse)
    if label_idx == ignore_index:
        loss = 0.0
        z_loss = 0.0
    else:
        label_idx -= class_start_idx
        if label_idx >= col_block_idx * BLOCK_SIZE and label_idx < min(n_cols, (col_block_idx + 1) * BLOCK_SIZE):
            logits_label = tl.load(logits_ptr + label_idx).to(tl.float32) * logit_scale
            if HAS_SOFTCAPPING:
                logits_label = logit_softcapping * tanh(logits_label / logit_softcapping)
            if HAS_SMOOTHING:
                loss = (
                    (lse if not SPLIT else 0.0)
                    - label_smoothing * sum_logits / total_classes
                    - (1 - label_smoothing) * logits_label
                )
            else:
                loss = (lse if not SPLIT else 0.0) - logits_label
        else:
            if HAS_SMOOTHING:
                loss = label_smoothing * ((lse if not SPLIT else 0.0) - sum_logits / total_classes)
            else:
                loss = 0.0
        if not SPLIT:
            z_loss = lse_square_scale * lse * lse
            loss += z_loss
        else:
            z_loss = 0.0
    tl.store(loss_ptr + col_block_idx * n_rows + abs_row_idx, loss)
    if not SPLIT:
        tl.store(z_loss_ptr + col_block_idx * n_rows + abs_row_idx, z_loss)


@triton.heuristics({"HAS_SMOOTHING": lambda args: args["label_smoothing"] > 0.0})
@triton.jit
def cross_entropy_bwd_kernel(
    dlogits_ptr,
    dloss_ptr,
    logits_ptr,
    lse_ptr,
    labels_ptr,
    label_smoothing,
    logit_scale,
    lse_square_scale,
    logit_softcapping: tl.constexpr,
    ignore_index,
    total_classes,
    class_start_idx,
    n_cols,
    logits_row_stride,
    dlogits_row_stride,
    dloss_row_stride,
    ROW_OFFSET,
    BLOCK_SIZE: tl.constexpr,
    HAS_SMOOTHING: tl.constexpr,
    HAS_SOFTCAPPING: tl.constexpr,
):
    row_idx = tl.program_id(0)
    abs_row_idx = row_idx + ROW_OFFSET
    col_block_idx = tl.program_id(1)
    logits_ptr = logits_ptr + tl.cast(row_idx, tl.int64) * logits_row_stride
    dlogits_ptr = dlogits_ptr + tl.cast(row_idx, tl.int64) * dlogits_row_stride
    col_offsets = col_block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    label_idx = tl.load(labels_ptr + row_idx)
    if label_idx == ignore_index:
        tl.store(
            dlogits_ptr + col_offsets,
            tl.zeros((BLOCK_SIZE,), dtype=tl.float32),
            mask=col_offsets < n_cols,
        )
        return
    dloss = tl.load(dloss_ptr + abs_row_idx * dloss_row_stride)
    logits = tl.load(logits_ptr + col_offsets, mask=col_offsets < n_cols, other=-float("inf")).to(tl.float32) * logit_scale
    if HAS_SOFTCAPPING:
        t = tanh(logits / logit_softcapping)
        logits = logit_softcapping * t
    lse = tl.load(lse_ptr + abs_row_idx)
    probs = exp(logits - lse)
    probs += 2.0 * lse_square_scale * lse * probs
    label_idx -= class_start_idx
    if HAS_SMOOTHING:
        smooth_negative = label_smoothing / total_classes
        probs = tl.where(col_offsets == label_idx, probs - (1 - label_smoothing), probs) - smooth_negative
    else:
        probs = tl.where(col_offsets == label_idx, probs - 1.0, probs)
    if HAS_SOFTCAPPING:
        probs = probs * (1.0 - t * t)
    tl.store(dlogits_ptr + col_offsets, (dloss * logit_scale) * probs, mask=col_offsets < n_cols)


def _npu_block_size(n_cols: int, n_rows: int, is_backward: bool = False) -> tuple[int, int]:
    memory_multiplier = _CE_BWD_MEM_MULT if is_backward else _CE_FWD_MEM_MULT
    block_size = compute_vocab_block_size(vocab_size=n_cols, num_rows=n_rows, memory_multiplier=memory_multiplier)
    num_warps = 2 if block_size <= 2048 else 4
    return block_size, num_warps


def _launch_cross_entropy_fwd(
    losses,
    lse,
    z_losses,
    logits,
    target,
    *,
    label_smoothing,
    logit_scale,
    lse_square_scale,
    softcap_val,
    ignore_index,
    total_classes,
    class_start_idx,
    n_cols,
    n_rows,
    logits_stride,
    BLOCK_SIZE,
    has_softcapping,
    num_warps,
    split,
):
    n_splits = triton.cdiv(n_cols, BLOCK_SIZE)
    for row_off, row_len in iter_axis_launch_chunks(
        axis_size=n_rows,
        other_grid_product=n_splits,
        max_grid=ASCEND_MAX_GRID_DIM,
    ):
        cross_entropy_fwd_kernel[(row_len, n_splits)](
            loss_ptr=losses,
            lse_ptr=lse,
            z_loss_ptr=z_losses,
            logits_ptr=logits[row_off:row_off + row_len],
            labels_ptr=target[row_off:row_off + row_len],
            label_smoothing=label_smoothing,
            logit_scale=logit_scale,
            lse_square_scale=lse_square_scale,
            logit_softcapping=softcap_val,
            ignore_index=ignore_index,
            total_classes=total_classes,
            class_start_idx=class_start_idx,
            n_cols=n_cols,
            n_rows=n_rows,
            logits_row_stride=logits_stride,
            ROW_OFFSET=row_off,
            BLOCK_SIZE=BLOCK_SIZE,
            HAS_SOFTCAPPING=has_softcapping,
            num_warps=num_warps,
            SPLIT=split,
        )


def _launch_cross_entropy_bwd(
    dlogits,
    grad_losses,
    logits,
    lse,
    target,
    *,
    label_smoothing,
    logit_scale,
    lse_square_scale,
    softcap_val,
    ignore_index,
    total_classes,
    class_start_idx,
    n_cols,
    n_rows,
    logits_stride,
    dlogits_stride,
    grad_losses_stride,
    BLOCK_SIZE,
    has_softcapping,
    num_warps,
):
    n_splits = triton.cdiv(n_cols, BLOCK_SIZE)
    for row_off, row_len in iter_axis_launch_chunks(
        axis_size=n_rows,
        other_grid_product=n_splits,
        max_grid=ASCEND_MAX_GRID_DIM,
    ):
        cross_entropy_bwd_kernel[(row_len, n_splits)](
            dlogits_ptr=dlogits[row_off:row_off + row_len],
            dloss_ptr=grad_losses,
            logits_ptr=logits[row_off:row_off + row_len],
            lse_ptr=lse,
            labels_ptr=target[row_off:row_off + row_len],
            label_smoothing=label_smoothing,
            logit_scale=logit_scale,
            lse_square_scale=lse_square_scale,
            logit_softcapping=softcap_val,
            ignore_index=ignore_index,
            total_classes=total_classes,
            class_start_idx=class_start_idx,
            n_cols=n_cols,
            logits_row_stride=logits_stride,
            dlogits_row_stride=dlogits_stride,
            dloss_row_stride=grad_losses_stride,
            ROW_OFFSET=row_off,
            BLOCK_SIZE=BLOCK_SIZE,
            HAS_SOFTCAPPING=has_softcapping,
            num_warps=num_warps,
        )


def fused_cross_entropy_forward_npu(
    logits: torch.Tensor,
    target: torch.Tensor,
    label_smoothing: float = 0.0,
    logit_scale: float = 1.0,
    lse_square_scale: float = 0.0,
    logit_softcapping: float | None = None,
    ignore_index: int = -100,
    process_group=None,
):
    n_rows, n_cols = logits.shape
    assert target.shape == (n_rows,)
    world_size = 1 if process_group is None else torch.distributed.get_world_size(process_group)
    total_classes = world_size * n_cols
    rank = 0 if process_group is None else torch.distributed.get_rank(process_group)
    class_start_idx = rank * n_cols
    if n_rows == 0:
        losses = torch.empty(0, dtype=torch.float, device=logits.device)
        z_losses = torch.empty(0, dtype=torch.float, device=logits.device)
        lse = torch.empty(0, dtype=torch.float, device=logits.device)
        return losses, z_losses, lse, total_classes, class_start_idx

    if logits.stride(-1) != 1:
        logits = logits.contiguous()

    MAX_BLOCK_SIZE = 64 * 1024
    BLOCK_SIZE, num_warps = _npu_block_size(n_cols=n_cols, n_rows=n_rows)
    has_softcapping = logit_softcapping is not None
    softcap_val = float(logit_softcapping) if has_softcapping else 0.0
    n_splits = (n_cols + BLOCK_SIZE - 1) // BLOCK_SIZE
    split = world_size > 1 or n_cols > MAX_BLOCK_SIZE or n_splits > 1
    loss_shape = (n_splits, n_rows) if n_splits > 1 else (n_rows,)
    losses = torch.empty(*loss_shape, dtype=torch.float, device=logits.device)
    lse = torch.empty(*loss_shape, dtype=torch.float, device=logits.device)
    z_losses = torch.empty(*loss_shape, dtype=torch.float, device=logits.device)

    _launch_cross_entropy_fwd(
        losses=losses,
        lse=lse,
        z_losses=z_losses,
        logits=logits,
        target=target,
        label_smoothing=label_smoothing,
        logit_scale=logit_scale,
        lse_square_scale=lse_square_scale,
        softcap_val=softcap_val,
        ignore_index=ignore_index,
        total_classes=total_classes,
        class_start_idx=class_start_idx,
        n_cols=n_cols,
        n_rows=n_rows,
        logits_stride=logits.stride(0),
        BLOCK_SIZE=BLOCK_SIZE,
        has_softcapping=has_softcapping,
        num_warps=num_warps,
        split=split,
    )

    if split:
        if n_splits > 1:
            lse = torch.logsumexp(lse, dim=0)
            losses = losses.sum(dim=0)
        if world_size > 1:
            lse_allgather = torch.empty(world_size, n_rows, dtype=lse.dtype, device=lse.device)
            torch.distributed.all_gather_into_tensor(lse_allgather, lse, group=process_group)
            handle_losses = torch.distributed.all_reduce(
                losses,
                op=torch.distributed.ReduceOp.SUM,
                group=process_group,
                async_op=True,
            )
            lse = torch.logsumexp(lse_allgather, dim=0)
            handle_losses.wait()
        losses += lse
        if lse_square_scale != 0.0:
            z_losses = lse_square_scale * lse.square()
            z_losses.masked_fill_(target == ignore_index, 0.0)
            losses += z_losses
        else:
            z_losses = torch.zeros_like(losses)
        losses.masked_fill_(target == ignore_index, 0.0)

    return losses, z_losses, lse, total_classes, class_start_idx


def fused_cross_entropy_backward_npu(
    dlogits: torch.Tensor,
    grad_losses: torch.Tensor,
    logits: torch.Tensor,
    lse: torch.Tensor,
    target: torch.Tensor,
    label_smoothing: float,
    logit_scale: float,
    lse_square_scale: float,
    logit_softcapping: float | None,
    ignore_index: int,
    total_classes: int,
    class_start_idx: int,
) -> torch.Tensor:
    n_rows, n_cols = logits.shape
    if n_rows == 0:
        return dlogits
    BLOCK_SIZE, num_warps = _npu_block_size(n_cols=n_cols, n_rows=n_rows, is_backward=True)
    has_softcapping = logit_softcapping is not None
    softcap_val = float(logit_softcapping) if has_softcapping else 0.0

    _launch_cross_entropy_bwd(
        dlogits=dlogits,
        grad_losses=grad_losses,
        logits=logits,
        lse=lse,
        target=target,
        label_smoothing=label_smoothing,
        logit_scale=logit_scale,
        lse_square_scale=lse_square_scale,
        softcap_val=softcap_val,
        ignore_index=ignore_index,
        total_classes=total_classes,
        class_start_idx=class_start_idx,
        n_cols=n_cols,
        n_rows=n_rows,
        logits_stride=logits.stride(0),
        dlogits_stride=dlogits.stride(0),
        grad_losses_stride=grad_losses.stride(0),
        BLOCK_SIZE=BLOCK_SIZE,
        has_softcapping=has_softcapping,
        num_warps=num_warps,
    )
    return dlogits


class CrossEntropyLossFunctionNPU(torch.autograd.Function):

    @staticmethod
    @input_guard
    def forward(
        ctx,
        logits,
        target,
        label_smoothing=0.0,
        logit_scale=1.0,
        lse_square_scale=0.0,
        logit_softcapping=None,
        ignore_index=-100,
        inplace_backward=False,
        process_group=None,
    ):
        losses, z_losses, lse, total_classes, class_start_idx = fused_cross_entropy_forward_npu(
            logits=logits,
            target=target,
            label_smoothing=label_smoothing,
            logit_scale=logit_scale,
            lse_square_scale=lse_square_scale,
            logit_softcapping=logit_softcapping,
            ignore_index=ignore_index,
            process_group=process_group,
        )
        ctx.save_for_backward(logits, lse, target)
        ctx.mark_non_differentiable(z_losses)
        ctx.label_smoothing = label_smoothing
        ctx.logit_scale = logit_scale
        ctx.lse_square_scale = lse_square_scale
        ctx.logit_softcapping = logit_softcapping
        ctx.ignore_index = ignore_index
        ctx.total_classes = total_classes
        ctx.class_start_idx = class_start_idx
        ctx.inplace_backward = inplace_backward

        return losses, z_losses

    @staticmethod
    @input_guard
    def backward(ctx, grad_losses, grad_z_losses):
        del grad_z_losses

        logits, lse, target = ctx.saved_tensors
        dlogits = logits if ctx.inplace_backward else torch.empty_like(logits)
        fused_cross_entropy_backward_npu(
            dlogits=dlogits,
            grad_losses=grad_losses,
            logits=logits,
            lse=lse,
            target=target,
            label_smoothing=ctx.label_smoothing,
            logit_scale=ctx.logit_scale,
            lse_square_scale=ctx.lse_square_scale,
            logit_softcapping=ctx.logit_softcapping,
            ignore_index=ctx.ignore_index,
            total_classes=ctx.total_classes,
            class_start_idx=ctx.class_start_idx,
        )
        return dlogits, None, None, None, None, None, None, None, None, None


@register(cross_entropy_loss, backend=TritonAscendBackend)
def cross_entropy_loss_npu(
    logits: torch.Tensor,
    target: torch.Tensor,
    label_smoothing: float = 0.0,
    logit_scale: float = 1.0,
    lse_square_scale: float = 0.0,
    logit_softcapping: float | None = None,
    ignore_index: int = -100,
    inplace_backward: bool = False,
    process_group=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    return CrossEntropyLossFunctionNPU.apply(
        logits,
        target,
        label_smoothing,
        logit_scale,
        lse_square_scale,
        logit_softcapping,
        ignore_index,
        inplace_backward,
        process_group,
    )
