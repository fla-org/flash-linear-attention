# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from fla.backends import dispatch
from fla.ops.utils.op import exp, log
from fla.utils import IS_AMD, input_guard

# the hard limit of TRITON_MAX_TENSOR_NUMEL is 1048576
# https://github.com/triton-lang/triton/blob/ba42a5c68fd0505f8c42f4202d53be0f8d9a5fe0/python/triton/language/core.py#L19
# however, setting limit as 65536 as in LayerNorm tutorial is faster because of less register spilling
# the optimal maximum block size depends on your hardware, your kernel, and your dtype
MAX_FUSED_SIZE = 65536 // 2
STATIC_WARPS = 32 if not IS_AMD else 16


@triton.jit(do_not_specialize=['N'])
def kl_div_kernel(
    logits,
    target_logits,
    loss,
    s_logits,
    s_loss,
    reduction: tl.constexpr,
    N,
    V: tl.constexpr,
    BV: tl.constexpr,
):
    # https://github.com/triton-lang/triton/issues/1058
    # If N*V is too large, i_n * stride will overflow out of int32, so we convert to int64
    i_n = tl.program_id(0).to(tl.int64)

    logits += i_n * s_logits
    target_logits += i_n * s_logits

    # running maxima and exponential sums for student and teacher logits.
    sm = float('-inf')
    tm = float('-inf')
    sd, td = 0.0, 0.0

    NV = tl.cdiv(V, BV)
    for iv in range(0, NV):
        o_x = iv * BV + tl.arange(0, BV)
        b_sl = tl.load(logits + o_x, mask=o_x < V, other=float('-inf')).to(tl.float32)
        b_sm = tl.max(b_sl)
        m_new = tl.maximum(sm, b_sm)
        sd = tl.where(m_new == float('-inf'), 0.0, sd * exp(sm - m_new) + tl.sum(exp(b_sl - m_new)))
        sm = m_new
        b_tl = tl.load(target_logits + o_x, mask=o_x < V, other=float('-inf')).to(tl.float32)
        b_tm = tl.max(b_tl)
        m_new = tl.maximum(tm, b_tm)
        td = tl.where(m_new == float('-inf'), 0.0, td * exp(tm - m_new) + tl.sum(exp(b_tl - m_new)))
        tm = m_new

    b_loss = 0.
    # KL(y_true || y) = exp(y_true) * (log(y_true) - log(y))
    for iv in range(0, NV):
        o_x = iv * BV + tl.arange(0, BV)
        b_sl = tl.load(logits + o_x, mask=o_x < V, other=float('-inf')).to(tl.float32)
        b_tl = tl.load(target_logits + o_x, mask=o_x < V, other=float('-inf')).to(tl.float32)
        b_sp_log = b_sl - sm - log(sd)
        b_tp_log = b_tl - tm - log(td)
        b_sp = exp(b_sp_log)
        b_tp = exp(b_tp_log)
        b_kl = tl.where((o_x < V) & (b_tp > 0.0), b_tp * (b_tp_log - b_sp_log), 0.0)
        b_dl = -b_tp + b_sp
        b_loss += tl.sum(b_kl)
        tl.store(logits + o_x, b_dl.to(logits.dtype.element_ty), mask=o_x < V)

    # Normalize the loss by the number of elements if reduction is 'batchmean'
    if reduction == 'batchmean':
        b_loss = b_loss / N

    tl.store(loss + i_n * s_loss, b_loss)


@triton.jit
def elementwise_mul_kernel(
    x,
    out,
    g,
    scale,
    N,
    B: tl.constexpr,
    INPLACE: tl.constexpr,
):

    i_x = tl.program_id(0).to(tl.int64)
    o_x = i_x * B + tl.arange(0, B)

    b_g = tl.load(g).to(tl.float32) * scale
    if INPLACE and b_g == 1.0:
        return
    b_x = tl.load(x + o_x, mask=o_x < N).to(tl.float32)
    tl.store(out + o_x, (b_x * b_g).to(out.dtype.element_ty), mask=o_x < N)


@dispatch
def fused_kl_div_fwd(
    x: torch.Tensor,
    target_x: torch.Tensor,
    weight: torch.Tensor,
    target_weight: torch.Tensor,
    reduction: str = 'batchmean',
    accumulate_grad_in_fp32: bool = True,
    use_dx: bool = True,
    use_dw: bool = True,
    defer_grad_scale: bool = False,
):
    device = x.device

    # ideally, we would like to achieve the same memory consumption as [N, H],
    # so the expected chunk size should be:
    # NC = ceil(V / H)
    # C = ceil(N / NC)
    # for ex: N = 4096*4, V = 32000, H = 4096 ==> NC = 8, C = ceil(N / NC) = 2048
    N, H, V = *x.shape, weight.shape[0]
    grad_dtype = torch.float32 if accumulate_grad_in_fp32 else weight.dtype
    if N == 0:
        loss = x.new_zeros((), dtype=torch.float32)
        dx = torch.zeros_like(x, device=device) if use_dx else None
        dw = (
            torch.zeros_like(weight, device=device, dtype=grad_dtype if defer_grad_scale else weight.dtype)
            if use_dw
            else None
        )
        return loss, dx, dw
    BV = min(MAX_FUSED_SIZE, triton.next_power_of_2(V))
    # TODO: in real cases, we may need to limit the number of chunks NC to
    # ensure the precisions of accumulated gradients
    NC = min(8, triton.cdiv(V, H))
    C = triton.next_power_of_2(triton.cdiv(N, NC))
    NC = triton.cdiv(N, C)

    scale_batch = reduction == 'batchmean' and N > 0
    # Keep per-logit gradients unscaled in c_sl so fp16 values do not underflow to zero before GEMM.
    dw_fwd_scale = (1.0 / math.sqrt(N)) if (scale_batch and defer_grad_scale and not accumulate_grad_in_fp32) else 1.0

    dx = torch.empty_like(x, device=device) if use_dx else None
    dw = torch.empty_like(weight, device=device, dtype=grad_dtype) if use_dw else None
    loss = torch.empty(N, dtype=torch.float32, device=device)

    for ic in range(NC):
        start, end = ic * C, min((ic + 1) * C, N)
        # [C, N]
        c_sx = x[start:end]
        c_tx = target_x[start:end]
        # [C, V]
        c_sl = F.linear(c_sx, weight)
        c_tl = F.linear(c_tx, target_weight)
        if dw is not None and c_sx.dtype != grad_dtype:
            c_sx = c_sx.to(dtype=grad_dtype)

        c_loss = loss[start:end]

        # Here we calculate the gradient of c_sx in place so we can save memory.
        kl_div_kernel[(c_sx.shape[0],)](
            logits=c_sl,
            target_logits=c_tl,
            loss=c_loss,
            s_logits=c_sl.stride(-2),
            s_loss=c_loss.stride(-1),
            reduction=reduction,
            N=N,
            V=V,
            BV=BV,
            num_warps=STATIC_WARPS,
        )

        # gradient of logits is computed in-place by the above triton kernel and is of shape: C x V
        # thus dx[start: end] should be of shape: C x H
        # [C, H]
        if dx is not None:
            c_dx = torch.mm(c_sl, weight)
            if scale_batch and not defer_grad_scale:
                c_dx = (c_dx.float() / N).to(x.dtype)
            dx[start:end] = c_dx

        if dw is not None:
            torch.addmm(
                input=dw,
                mat1=c_sl.t().to(dtype=grad_dtype),
                mat2=c_sx,
                beta=0 if ic == 0 else 1,
                alpha=dw_fwd_scale,
                out=dw,
            )

    loss = loss.sum()
    if dw is not None and not defer_grad_scale:
        if scale_batch:
            dw = dw.float() / N if dw.dtype != torch.float32 else dw / N
        dw = dw.to(weight)
    return loss, dx, dw


@dispatch
def fused_kl_div_bwd(
    do: torch.Tensor,
    dx: torch.Tensor | None,
    dw: torch.Tensor | None,
    dx_scale: float = 1.0,
    dw_scale: float = 1.0,
    dw_dtype: torch.dtype | None = None,
    inplace: bool = True,
):
    # callers holding saved_tensors pass inplace=False so repeated backward calls do not overwrite grad
    outputs = []
    for grad, scale, target_dtype in ((dx, dx_scale, None), (dw, dw_scale, dw_dtype)):
        if grad is None:
            outputs.append(None)
            continue
        N, H = grad.shape
        use_inplace = inplace and (target_dtype is None or grad.dtype == target_dtype)
        out = grad if use_inplace else torch.empty_like(grad, dtype=target_dtype)
        if grad.numel() > 0:
            B = min(MAX_FUSED_SIZE, triton.next_power_of_2(H))
            elementwise_mul_kernel[(triton.cdiv(N * H, B),)](
                x=grad,
                out=out,
                g=do,
                scale=scale,
                N=N * H,
                B=B,
                INPLACE=use_inplace,
                num_warps=STATIC_WARPS,
            )
        outputs.append(out)

    return outputs[0], outputs[1]


class FusedKLDivLossFunction(torch.autograd.Function):

    @staticmethod
    @input_guard
    def forward(
        ctx,
        x: torch.Tensor,
        target_x: torch.Tensor,
        weight: torch.Tensor,
        target_weight: torch.Tensor,
        reduction: str,
        accumulate_grad_in_fp32: bool,
        grad_enabled: bool,
    ):
        loss, dx, dw = fused_kl_div_fwd(
            x=x,
            target_x=target_x,
            weight=weight,
            target_weight=target_weight,
            reduction=reduction,
            accumulate_grad_in_fp32=accumulate_grad_in_fp32,
            use_dx=grad_enabled and ctx.needs_input_grad[0],
            use_dw=grad_enabled and ctx.needs_input_grad[2],
            defer_grad_scale=True,
        )
        N = x.shape[0]
        scale_batch = reduction == 'batchmean' and N > 0
        ctx.dx_scale = (1.0 / N) if scale_batch else 1.0
        ctx.dw_scale = (1.0 / N if accumulate_grad_in_fp32 else 1.0 / math.sqrt(N)) if scale_batch else 1.0
        ctx.dw_dtype = weight.dtype
        ctx.save_for_backward(dx, dw)
        return loss

    @staticmethod
    @input_guard
    def backward(ctx, do):
        dx, dw = ctx.saved_tensors
        dx, dw = fused_kl_div_bwd(
            do=do,
            dx=dx,
            dw=dw,
            dx_scale=ctx.dx_scale,
            dw_scale=ctx.dw_scale,
            dw_dtype=ctx.dw_dtype,
            inplace=False,
        )
        return dx, None, dw, None, None, None, None


def fused_kl_div_loss(
    x: torch.Tensor,
    target_x: torch.Tensor,
    weight: torch.Tensor,
    target_weight: torch.Tensor,
    reduction: str = 'batchmean',
    accumulate_grad_in_fp32: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Args:
        x (torch.Tensor):
            Tensor of shape `[batch_size * seq_len, hidden_size]`.
        target_x (torch.Tensor):
            Frozen teacher input tensor of shape `[batch_size * seq_len, hidden_size]`.
            Must not require gradients.
        weight (torch.Tensor):
            Tensor of shape `[vocab_size, hidden_size]`.
        target_weight (torch.Tensor):
            Frozen teacher weight tensor of shape `[vocab_size, hidden_size]`.
            Must not require gradients.
        reduction (str, Optional):
            Specifies the reduction to apply to the output: 'batchmean'. Default: 'batchmean'.
        accumulate_grad_in_fp32 (bool, Optional):
            Whether to accumulate the student weight gradient in fp32 before casting it back to `weight.dtype`.
            Default: `True`.

    Returns:
        loss (torch.Tensor):
            Scalar KL divergence loss.
    """
    if target_x.requires_grad or target_weight.requires_grad:
        raise RuntimeError(
            "FusedKLDivLoss treats target_x and target_weight as a frozen teacher and does not compute "
            "gradients for them. Detach target_x/target_weight before calling FusedKLDivLoss, or use "
            "torch.nn.functional.kl_div if teacher gradients are required."
        )
    return FusedKLDivLossFunction.apply(
        x,
        target_x,
        weight,
        target_weight,
        reduction,
        accumulate_grad_in_fp32,
        torch.is_grad_enabled(),
    )


class FusedKLDivLoss(nn.Module):

    def __init__(self, reduction: str = 'batchmean', accumulate_grad_in_fp32: bool = True):
        """
        Args:
            reduction (str, Optional):
                Specifies the reduction to apply to the output: 'batchmean'. Default: 'batchmean'.
            accumulate_grad_in_fp32 (bool, Optional):
                Whether to accumulate the student weight gradient in fp32 before casting it back to `weight.dtype`.
                Default: `True`.

        Note:
            FusedKLDivLoss only computes gradients for `x` and `weight`;
            `target_x` and `target_weight` are treated as frozen teacher tensors and must not require gradients.
        """
        super().__init__()

        assert reduction in ['batchmean'], f"reduction: {reduction} is not supported"

        self.reduction = reduction
        self.accumulate_grad_in_fp32 = accumulate_grad_in_fp32

    def forward(self, x: torch.Tensor, target_x: torch.Tensor, weight: torch.Tensor, target_weight: torch.Tensor):
        """
        Args:
            x (torch.Tensor):
                Tensor of shape `[batch_size * seq_len, hidden_size]`.
            target_x (torch.Tensor):
                Frozen teacher input tensor of shape `[batch_size * seq_len, hidden_size]`.
                Must not require gradients.
            weight (torch.Tensor):
                Tensor of shape `[vocab_size, hidden_size]`.
            target_weight (torch.Tensor):
                Frozen teacher weight tensor of shape `[vocab_size, hidden_size]`.
                Must not require gradients.

        Returns:
            loss (torch.Tensor):
                Scalar KL divergence loss.
        """
        loss = fused_kl_div_loss(
            x=x,
            target_x=target_x,
            weight=weight,
            target_weight=target_weight,
            reduction=self.reduction,
            accumulate_grad_in_fp32=self.accumulate_grad_in_fp32,
        )
        return loss
