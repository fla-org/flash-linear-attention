# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""GRPO loss kernels adapted for triton-ascend on Huawei NPU."""

import torch
import triton
import triton.language as tl

from fla.backends import TritonAscendBackend, register
from fla.modules.grpo.ops import fused_grpo_loss
from fla.ops.utils.op import exp, expm1, log
from fla.utils import input_guard
from fla.utils.ascend_ub_manager import ASCEND_MAX_GRID_DIM, compute_vocab_block_size, iter_axis_launch_chunks

# conservative multiplier covers both GRPO forward softmax and backward gradients.
_GRPO_MEM_MULT = 8.0
STATIC_WARPS = 2


def _npu_vocab_block_size(vocab_size: int, num_rows: int) -> int:
    return compute_vocab_block_size(vocab_size=vocab_size, num_rows=num_rows, memory_multiplier=_GRPO_MEM_MULT)


@triton.jit
def grpo_fwd_kernel(
    logits_ptr,
    ref_logp_ptr,
    input_ids_ptr,
    advantages_ptr,
    completion_mask_ptr,
    loss_ptr,
    lse_ptr,
    beta,
    save_kl: tl.constexpr,
    has_beta: tl.constexpr,
    B,
    M,
    N,
    L,
    start_idx,
    BLOCK_SIZE: tl.constexpr,
    ROW_OFFSET: tl.constexpr,
):
    row_idx = tl.program_id(0) + ROW_OFFSET

    off_b = row_idx // L
    N = tl.cast(N, tl.int64)

    loss_ptr += row_idx

    completion_mask_ptr += row_idx
    not_skip = tl.load(completion_mask_ptr).to(tl.int1)
    if not_skip == 1:
        ref_logp_ptr += row_idx
        lse_ptr += row_idx
        advantages_ptr += off_b
        logits_ptr += N * (row_idx + off_b)
        input_ids_ptr += row_idx + (off_b + 1) * start_idx
        base_cols = tl.arange(0, BLOCK_SIZE)

        m_i = -float("inf")
        l_i = 0.0
        for start_n in tl.range(0, N, BLOCK_SIZE):
            cols = start_n + base_cols
            mask = cols < N
            logits = tl.load(logits_ptr + cols, mask=mask, other=-float('inf')).to(tl.float32)
            m_ij = tl.max(logits)
            new_m_i = tl.maximum(m_i, m_ij)
            new_m_safe = tl.where(new_m_i == -float("inf"), 0.0, new_m_i)
            l_i = tl.where(
                new_m_i == -float("inf"),
                0.0,
                l_i * exp(m_i - new_m_safe) + tl.sum(exp(logits - new_m_safe)),
            )
            m_i = new_m_i
        lse = tl.where(m_i == -float("inf"), -float("inf"), log(l_i) + m_i)

        advantage = tl.load(advantages_ptr).to(tl.float32)
        if has_beta or save_kl:
            idx = tl.load(input_ids_ptr)
            x = tl.load(logits_ptr + idx).to(tl.float32)
            ref_logp = tl.load(ref_logp_ptr)
            logp = x - lse
            diff = ref_logp - logp
            kl = expm1(diff) - diff
        if has_beta:
            loss = kl * beta - advantage
        else:
            loss = -advantage

        tl.store(loss_ptr, loss.to(loss_ptr.dtype.element_ty))
        tl.store(lse_ptr, lse.to(lse_ptr.dtype.element_ty))
        if save_kl:
            tl.store(loss_ptr + M, kl.to(loss_ptr.dtype.element_ty))
    else:
        tl.store(loss_ptr, 0.0)
        if save_kl:
            tl.store(loss_ptr + M, 0.0)


@triton.jit
def grpo_bwd_kernel(
    dloss_ptr,
    dlogits_ptr,
    logits_ptr,
    ref_logp_ptr,
    input_ids_ptr,
    advantages_ptr,
    completion_mask_ptr,
    lse_ptr,
    beta,
    save_kl: tl.constexpr,
    has_beta: tl.constexpr,
    B,
    N,
    L,
    start_idx,
    BLOCK_SIZE: tl.constexpr,
    ROW_OFFSET: tl.constexpr,
):
    row_idx = tl.program_id(0) + ROW_OFFSET
    off_b = row_idx // L

    N = tl.cast(N, tl.int64)

    dlogits_ptr += N * (row_idx + off_b)
    base_cols = tl.arange(0, BLOCK_SIZE)
    completion_mask_ptr += row_idx
    not_skip = tl.load(completion_mask_ptr).to(tl.int1)

    if not_skip == 1:
        lse_ptr += row_idx
        dloss_ptr += row_idx
        advantages_ptr += off_b
        ref_logp_ptr += row_idx
        logits_ptr += N * (row_idx + off_b)
        input_ids_ptr += row_idx + (off_b + 1) * start_idx
        dloss = tl.load(dloss_ptr).to(tl.float32)
        lse = tl.load(lse_ptr).to(tl.float32)
        idx = tl.load(input_ids_ptr)
        advantage = tl.load(advantages_ptr).to(tl.float32)
        if has_beta or save_kl:
            x = tl.load(logits_ptr + idx).to(tl.float32)
            ref_logp = tl.load(ref_logp_ptr)
            logp = x - lse

        if has_beta:
            dlogp = (beta * (-expm1(ref_logp - logp)) - advantage) * dloss
        else:
            dlogp = -advantage * dloss
        if save_kl:
            dkl = tl.load(dloss_ptr + tl.cast(B, tl.int64) * L).to(tl.float32)
            if dkl != 0.0:
                dlogp += -expm1(ref_logp - logp) * dkl

        for start_n in tl.range(0, N, BLOCK_SIZE):
            cols = start_n + base_cols
            mask = cols < N
            logits = tl.load(logits_ptr + cols, mask=mask, other=-float('inf')).to(tl.float32)
            probs = exp(logits - lse)
            dlogits = tl.where(cols == idx, 1 - probs, -probs) * dlogp

            tl.store(dlogits_ptr + cols, dlogits.to(dlogits_ptr.dtype.element_ty), mask=mask)
    else:
        dlogits = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        for start_n in tl.range(0, N, BLOCK_SIZE):
            cols = start_n + base_cols
            mask = cols < N

            tl.store(dlogits_ptr + cols, dlogits.to(dlogits_ptr.dtype.element_ty), mask=mask)


class GrpoLossNPU(torch.autograd.Function):

    @input_guard
    @staticmethod
    def forward(ctx, logits, ref_logp, input_ids, advantages, beta, completion_mask, save_kl, inplace=True):
        ctx.input_shape = logits.shape
        B, L_ADD_1, N = ctx.input_shape
        L = L_ADD_1 - 1
        M = B * L
        input_ids_start_index = input_ids.size(1) - L
        block_size = _npu_vocab_block_size(vocab_size=N, num_rows=M)

        if not save_kl:
            loss = torch.empty(B, L, device=logits.device, dtype=torch.float32)
        else:
            loss = torch.empty(B * 2, L, device=logits.device, dtype=torch.float32)

        lse = torch.empty(B, L, device=logits.device, dtype=torch.float32)

        if completion_mask is None:
            completion_mask = torch.ones(B, L, device=logits.device, dtype=torch.int32)
        else:
            loss[:B].masked_fill_(completion_mask.logical_not(), 0.0)

        has_beta = not (isinstance(beta, int | float) and beta == 0)
        for row_off, row_len in iter_axis_launch_chunks(axis_size=M, other_grid_product=1, max_grid=ASCEND_MAX_GRID_DIM):
            grpo_fwd_kernel[(row_len,)](
                logits_ptr=logits,
                ref_logp_ptr=ref_logp,
                input_ids_ptr=input_ids,
                advantages_ptr=advantages,
                completion_mask_ptr=completion_mask,
                loss_ptr=loss,
                lse_ptr=lse,
                beta=beta,
                save_kl=save_kl,
                has_beta=has_beta,
                B=B,
                M=M,
                N=N,
                L=L,
                start_idx=input_ids_start_index,
                BLOCK_SIZE=block_size,
                ROW_OFFSET=row_off,
                num_warps=STATIC_WARPS,
            )
        ctx.beta = beta
        ctx.has_beta = has_beta
        ctx.save_for_backward(lse, logits, input_ids, advantages, completion_mask)
        ctx.ref_logp = ref_logp
        ctx.inplace = inplace
        ctx.block_size = block_size
        return loss

    @input_guard
    @staticmethod
    def backward(ctx, dloss):
        lse, logits, input_ids, advantages, completion_mask = ctx.saved_tensors
        inplace = ctx.inplace
        B, L_ADD_1, N = ctx.input_shape
        L = L_ADD_1 - 1
        M = B * L
        block_size = ctx.block_size

        input_ids_start_index = input_ids.size(1) - L

        dlogits = logits if inplace else torch.empty_like(logits)

        for row_off, row_len in iter_axis_launch_chunks(axis_size=M, other_grid_product=1, max_grid=ASCEND_MAX_GRID_DIM):
            grpo_bwd_kernel[(row_len,)](
                dloss_ptr=dloss,
                dlogits_ptr=dlogits,
                logits_ptr=logits,
                ref_logp_ptr=ctx.ref_logp,
                input_ids_ptr=input_ids,
                advantages_ptr=advantages,
                completion_mask_ptr=completion_mask,
                lse_ptr=lse,
                beta=ctx.beta,
                save_kl=dloss.shape[0] == 2 * B,
                has_beta=ctx.has_beta,
                B=B,
                N=N,
                L=L,
                start_idx=input_ids_start_index,
                BLOCK_SIZE=block_size,
                ROW_OFFSET=row_off,
                num_warps=STATIC_WARPS,
            )
        dlogits[:, -1, :].fill_(0.0)
        return dlogits.view(*ctx.input_shape), None, None, None, None, None, None, None


@register(fused_grpo_loss, backend=TritonAscendBackend)
def fused_grpo_loss_npu(
    logits,
    ref_logp,
    input_ids,
    advantages,
    beta=0.1,
    completion_mask=None,
    save_kl=False,
    inplace=False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    out = GrpoLossNPU.apply(logits, ref_logp, input_ids, advantages, beta, completion_mask, save_kl, inplace)
    if not save_kl:
        return out
    return out.chunk(2, axis=0)
