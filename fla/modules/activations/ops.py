# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Fused activation kernels.

The kernels address their inputs through the row stride instead of assuming a fully contiguous buffer.
An inner-contiguous input — such as one half of ``x.chunk(2, dim=-1)`` — is therefore read in place,
avoiding the ``.contiguous()`` copy and memory traffic that a flat element-wise kernel would require on every call.

Outputs keep the input shape and own their storage, preserving in-place use of standalone activations.
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra import libdevice

from fla.backends import dispatch
from fla.ops.utils.op import exp, log
from fla.utils import IS_AMD, IS_INTEL, IS_NPU, autocast_custom_bwd, autocast_custom_fwd, autotune_cache_kwargs, input_guard


def _activation_autotune_configs():
    """Return autotune configs scaled to the device's scratch-space budget."""
    if IS_INTEL:
        # Intel/XPU has a smaller per-thread scratch space (PTSS) limit; smaller
        # block sizes and warp counts avoid register spilling on larger D.
        bs_list = [512, 1024]
        nw_list = [1, 2, 4, 8]
    elif IS_AMD:
        bs_list = [512, 1024, 2048, 4096, 8192]
        nw_list = [1, 2, 4, 8, 16]
    else:
        bs_list = [512, 1024, 2048, 4096, 8192]
        nw_list = [1, 2, 4, 8, 16, 32]
    return [triton.Config({'B': bs}, num_warps=nw) for bs in bs_list for nw in nw_list]


def prepare_input(x: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Return an input and its row stride, copying only layouts the kernels cannot address."""
    if x.ndim == 0:
        return x, 1
    shape = x.shape
    D = shape[-1]
    # compiled kernels use dense rows to avoid symbolic stride arguments
    if torch.compiler.is_compiling():
        return x.contiguous(), D
    if x.is_contiguous():
        return x, D
    strides = x.stride()
    if D > 1 and strides[-1] != 1:
        return x.contiguous(), D
    row_stride, expected_stride = None, None
    for dim in range(len(shape) - 2, -1, -1):
        size, stride = shape[dim], strides[dim]
        if size == 1:
            continue
        if row_stride is None:
            row_stride = stride
        elif stride != expected_stride:
            return x.contiguous(), D
        expected_stride = stride * size
    return x, row_stride if row_stride is not None else D


def alloc_output(x: torch.Tensor, contiguous: bool = False) -> torch.Tensor:
    if contiguous:
        return x.new_empty(x.shape)
    return torch.empty_like(x, memory_format=torch.contiguous_format)


@triton.autotune(configs=_activation_autotune_configs(), key=['D'], **autotune_cache_kwargs)
@triton.jit(do_not_specialize=['T'])
def sigmoid_fwd_kernel(x, y, stride_x_row, stride_y_row, T, D: tl.constexpr, B: tl.constexpr):
    i_n = tl.program_id(0).to(tl.int64)
    offs = i_n * B + tl.arange(0, B)
    mask = offs < T
    row = offs // D
    col = offs % D
    b_x = tl.load(x + row * stride_x_row + col, mask=mask, other=0.).to(tl.float32)
    b_y = tl.sigmoid(b_x)
    tl.store(y + row * stride_y_row + col, b_y.to(y.dtype.element_ty), mask=mask)


@triton.autotune(configs=_activation_autotune_configs(), key=['D'], **autotune_cache_kwargs)
@triton.jit(do_not_specialize=['T'])
def sigmoid_bwd_kernel(x, dy, dx, stride_x_row, stride_dy_row, stride_dx_row, T, D: tl.constexpr, B: tl.constexpr):
    i_n = tl.program_id(0).to(tl.int64)
    offs = i_n * B + tl.arange(0, B)
    mask = offs < T
    row = offs // D
    col = offs % D
    b_x = tl.load(x + row * stride_x_row + col, mask=mask, other=0.).to(tl.float32)
    b_dy = tl.load(dy + row * stride_dy_row + col, mask=mask, other=0.).to(tl.float32)
    # avoid cancellation in 1 - sigmoid(x) when the input saturates
    b_r = tl.exp(-tl.abs(b_x))
    b_inv = 1.0 / (1.0 + b_r)
    b_dx = b_dy * b_r * (b_inv * b_inv)
    tl.store(dx + row * stride_dx_row + col, b_dx.to(dx.dtype.element_ty), mask=mask)


@dispatch
def sigmoid_fwd(x: torch.Tensor, output_contiguous: bool = False) -> torch.Tensor:
    x, stride_x_row = prepare_input(x=x)
    T, D = x.numel(), x.shape[-1] if x.ndim else 1
    y = alloc_output(x=x, contiguous=output_contiguous)
    if T == 0:
        return y
    sigmoid_fwd_kernel[lambda meta: (triton.cdiv(T, meta['B']),)](
        x=x,
        y=y,
        stride_x_row=stride_x_row,
        stride_y_row=D,
        T=T,
        D=D,
    )
    return y


@dispatch
def sigmoid_bwd(x: torch.Tensor, dy: torch.Tensor, output_contiguous: bool = False) -> torch.Tensor:
    x, stride_x_row = prepare_input(x=x)
    dy, stride_dy_row = prepare_input(x=dy)
    T, D = x.numel(), x.shape[-1] if x.ndim else 1
    dx = alloc_output(x=x, contiguous=output_contiguous)
    if T == 0:
        return dx
    sigmoid_bwd_kernel[lambda meta: (triton.cdiv(T, meta['B']),)](
        x=x,
        dy=dy,
        dx=dx,
        stride_x_row=stride_x_row,
        stride_dy_row=stride_dy_row,
        stride_dx_row=D,
        T=T,
        D=D,
    )
    return dx


class SigmoidFunction(torch.autograd.Function):

    @staticmethod
    @input_guard(no_guard_contiguous=True)
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return sigmoid_fwd(x=x)

    @staticmethod
    @input_guard(no_guard_contiguous=True)
    def backward(ctx, dout):
        x, = ctx.saved_tensors
        return sigmoid_bwd(x=x, dy=dout)


sigmoid = SigmoidFunction.apply


@triton.autotune(configs=_activation_autotune_configs(), key=['D'], **autotune_cache_kwargs)
@triton.jit(do_not_specialize=['T'])
def elu_p1_fwd_kernel(x, y, stride_x_row, stride_y_row, T, D: tl.constexpr, B: tl.constexpr):
    i_n = tl.program_id(0).to(tl.int64)
    offs = i_n * B + tl.arange(0, B)
    mask = offs < T
    row = offs // D
    col = offs % D
    b_x = tl.load(x + row * stride_x_row + col, mask=mask, other=0.).to(tl.float32)
    # libdevice preserves representable subnormal exponentials
    b_y = tl.where(b_x >= 0, b_x + 1., libdevice.exp(tl.minimum(b_x, 0.)))
    tl.store(y + row * stride_y_row + col, b_y.to(y.dtype.element_ty), mask=mask)


@triton.autotune(configs=_activation_autotune_configs(), key=['D'], **autotune_cache_kwargs)
@triton.jit(do_not_specialize=['T'])
def elu_p1_bwd_kernel(x, dy, dx, stride_x_row, stride_dy_row, stride_dx_row, T, D: tl.constexpr, B: tl.constexpr):
    i_n = tl.program_id(0).to(tl.int64)
    offs = i_n * B + tl.arange(0, B)
    mask = offs < T
    row = offs // D
    col = offs % D
    b_x = tl.load(x + row * stride_x_row + col, mask=mask, other=0.).to(tl.float32)
    b_dy = tl.load(dy + row * stride_dy_row + col, mask=mask, other=0.).to(tl.float32)
    b_dx = b_dy * libdevice.exp(tl.minimum(b_x, 0.))
    tl.store(dx + row * stride_dx_row + col, b_dx.to(dx.dtype.element_ty), mask=mask)


@dispatch
def elu_p1_fwd(x: torch.Tensor) -> torch.Tensor:
    x, stride_x_row = prepare_input(x=x)
    T, D = x.numel(), x.shape[-1] if x.ndim else 1
    y = alloc_output(x=x)
    if T > 0:
        elu_p1_fwd_kernel[lambda meta: (triton.cdiv(T, meta['B']),)](
            x=x,
            y=y,
            stride_x_row=stride_x_row,
            stride_y_row=D,
            T=T,
            D=D,
        )
    return y


@dispatch
def elu_p1_bwd(x: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
    x, stride_x_row = prepare_input(x=x)
    dy, stride_dy_row = prepare_input(x=dy)
    T, D = x.numel(), x.shape[-1] if x.ndim else 1
    dx = alloc_output(x=x)
    if T > 0:
        elu_p1_bwd_kernel[lambda meta: (triton.cdiv(T, meta['B']),)](
            x=x,
            dy=dy,
            dx=dx,
            stride_x_row=stride_x_row,
            stride_dy_row=stride_dy_row,
            stride_dx_row=D,
            T=T,
            D=D,
        )
    return dx


class ELUPlusOneFunction(torch.autograd.Function):

    @staticmethod
    @input_guard(no_guard_contiguous=True)
    @autocast_custom_fwd
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return elu_p1_fwd(x=x)

    @staticmethod
    @input_guard(no_guard_contiguous=True)
    @autocast_custom_bwd
    def backward(ctx, dout):
        x, = ctx.saved_tensors
        return elu_p1_bwd(x=x, dy=dout)


def elu_p1(x: torch.Tensor) -> torch.Tensor:
    """Compute ELU + 1 without cancellation in the negative branch."""
    # triton-ascend 3.2.2 does not implement libdevice.exp
    if IS_NPU or x.device.type == 'cpu' or x.dtype == torch.float64:
        return torch.where(x >= 0, x + 1, x.clamp_max(0).exp()).to(x.dtype)
    return ELUPlusOneFunction.apply(x)


@triton.jit
def _logsigmoid_value(x):
    z = exp(-tl.abs(x))
    denom = 1. + z
    # Compensate for the part of z rounded away by 1 + z, including when denom is exactly 1.
    log1p_z = log(denom) + (z - (denom - 1.)) / denom
    return tl.minimum(0., x) - log1p_z


@triton.jit
def _logsigmoid_backward(x, dy, temperature):
    z = exp(-tl.abs(x))
    return dy * tl.where(x > 0., z, 1.) / (1. + z) / temperature


@triton.autotune(configs=_activation_autotune_configs(), key=['D'], **autotune_cache_kwargs)
@triton.jit(do_not_specialize=['T'])
def logsigmoid_fwd_kernel(x, y, stride_x_row, stride_y_row, temperature, T, D: tl.constexpr, B: tl.constexpr):
    i_n = tl.program_id(0).to(tl.int64)
    offs = i_n * B + tl.arange(0, B)
    mask = offs < T
    row = offs // D
    col = offs % D
    b_x = tl.load(x + row * stride_x_row + col, mask=mask, other=0.).to(tl.float32)
    b_y = _logsigmoid_value(b_x) / temperature
    tl.store(y + row * stride_y_row + col, b_y.to(y.dtype.element_ty), mask=mask)


@triton.autotune(configs=_activation_autotune_configs(), key=['D'], **autotune_cache_kwargs)
@triton.jit(do_not_specialize=['T'])
def logsigmoid_bwd_kernel(
    x,
    dy,
    dx,
    stride_x_row,
    stride_dy_row,
    stride_dx_row,
    temperature,
    T,
    D: tl.constexpr,
    B: tl.constexpr,
):
    i_n = tl.program_id(0).to(tl.int64)
    offs = i_n * B + tl.arange(0, B)
    mask = offs < T
    row = offs // D
    col = offs % D
    b_x = tl.load(x + row * stride_x_row + col, mask=mask, other=0.).to(tl.float32)
    b_dy = tl.load(dy + row * stride_dy_row + col, mask=mask, other=0.).to(tl.float32)
    b_dx = _logsigmoid_backward(b_x, b_dy, temperature)
    tl.store(dx + row * stride_dx_row + col, b_dx.to(dx.dtype.element_ty), mask=mask)


@dispatch
def logsigmoid_fwd(x: torch.Tensor, temperature: float = 1., output_contiguous: bool = False) -> torch.Tensor:
    x, stride_x_row = prepare_input(x=x)
    T, D = x.numel(), x.shape[-1] if x.ndim else 1
    y = alloc_output(x=x, contiguous=output_contiguous)
    if T == 0:
        return y
    logsigmoid_fwd_kernel[lambda meta: (triton.cdiv(T, meta['B']),)](
        x=x,
        y=y,
        stride_x_row=stride_x_row,
        stride_y_row=D,
        temperature=temperature,
        T=T,
        D=D,
    )
    return y


@dispatch
def logsigmoid_bwd(
    x: torch.Tensor,
    dy: torch.Tensor,
    temperature: float = 1.,
    output_contiguous: bool = False,
) -> torch.Tensor:
    x, stride_x_row = prepare_input(x=x)
    dy, stride_dy_row = prepare_input(x=dy)
    T, D = x.numel(), x.shape[-1] if x.ndim else 1
    dx = alloc_output(x=x, contiguous=output_contiguous)
    if T == 0:
        return dx
    logsigmoid_bwd_kernel[lambda meta: (triton.cdiv(T, meta['B']),)](
        x=x,
        dy=dy,
        dx=dx,
        stride_x_row=stride_x_row,
        stride_dy_row=stride_dy_row,
        stride_dx_row=D,
        temperature=temperature,
        T=T,
        D=D,
    )
    return dx


class LogSigmoidFunction(torch.autograd.Function):

    @staticmethod
    @input_guard(no_guard_contiguous=True)
    def forward(ctx, x, temperature):
        ctx.save_for_backward(x)
        ctx.temperature = temperature
        return logsigmoid_fwd(x=x, temperature=temperature)

    @staticmethod
    @input_guard(no_guard_contiguous=True)
    def backward(ctx, dy):
        x, = ctx.saved_tensors
        return logsigmoid_bwd(x=x, dy=dy, temperature=ctx.temperature), None


def logsigmoid(x: torch.Tensor, temperature: float = 1.) -> torch.Tensor:
    return LogSigmoidFunction.apply(x, temperature)


@triton.autotune(configs=_activation_autotune_configs(), key=['D'], **autotune_cache_kwargs)
@triton.jit(do_not_specialize=['T'])
def swish_fwd_kernel(x, y, stride_x_row, stride_y_row, T, D: tl.constexpr, B: tl.constexpr):
    i_n = tl.program_id(0).to(tl.int64)
    offs = i_n * B + tl.arange(0, B)
    mask = offs < T
    row = offs // D
    col = offs % D
    b_x = tl.load(x + row * stride_x_row + col, mask=mask, other=0.).to(tl.float32)
    b_y = b_x * tl.sigmoid(b_x)
    tl.store(y + row * stride_y_row + col, b_y.to(y.dtype.element_ty), mask=mask)


@triton.autotune(configs=_activation_autotune_configs(), key=['D'], **autotune_cache_kwargs)
@triton.jit(do_not_specialize=['T'])
def swish_bwd_kernel(x, dy, dx, stride_x_row, stride_dy_row, stride_dx_row, T, D: tl.constexpr, B: tl.constexpr):
    i_n = tl.program_id(0).to(tl.int64)
    offs = i_n * B + tl.arange(0, B)
    mask = offs < T
    row = offs // D
    col = offs % D
    b_x = tl.load(x + row * stride_x_row + col, mask=mask, other=0.).to(tl.float32)
    b_dy = tl.load(dy + row * stride_dy_row + col, mask=mask, other=0.).to(tl.float32)
    b_s = tl.sigmoid(b_x)
    b_dx = b_dy * b_s * (1.0 + b_x * (1.0 - b_s))
    tl.store(dx + row * stride_dx_row + col, b_dx.to(dx.dtype.element_ty), mask=mask)


@dispatch
def swish_fwd(x: torch.Tensor, output_contiguous: bool = False) -> torch.Tensor:
    x, stride_x_row = prepare_input(x=x)
    T, D = x.numel(), x.shape[-1] if x.ndim else 1
    y = alloc_output(x=x, contiguous=output_contiguous)
    if T == 0:
        return y
    swish_fwd_kernel[lambda meta: (triton.cdiv(T, meta['B']),)](
        x=x,
        y=y,
        stride_x_row=stride_x_row,
        stride_y_row=D,
        T=T,
        D=D,
    )
    return y


@dispatch
def swish_bwd(x: torch.Tensor, dy: torch.Tensor, output_contiguous: bool = False) -> torch.Tensor:
    x, stride_x_row = prepare_input(x=x)
    dy, stride_dy_row = prepare_input(x=dy)
    T, D = x.numel(), x.shape[-1] if x.ndim else 1
    dx = alloc_output(x=x, contiguous=output_contiguous)
    if T == 0:
        return dx
    swish_bwd_kernel[lambda meta: (triton.cdiv(T, meta['B']),)](
        x=x,
        dy=dy,
        dx=dx,
        stride_x_row=stride_x_row,
        stride_dy_row=stride_dy_row,
        stride_dx_row=D,
        T=T,
        D=D,
    )
    return dx


class SwishFunction(torch.autograd.Function):

    @staticmethod
    @input_guard(no_guard_contiguous=True)
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return swish_fwd(x=x)

    @staticmethod
    @input_guard(no_guard_contiguous=True)
    def backward(ctx, dout):
        x, = ctx.saved_tensors
        return swish_bwd(x=x, dy=dout)


swish = SwishFunction.apply

# 1/sqrt(2*pi)-> 0.3989423
# 1/sqrt(2)   -> 0.70710678
# sqrt(2/pi)  -> 0.79788456


# use the tanh GELU approximation.
@torch.compile
def bias_gelu(y, bias):
    x = bias + y
    return (x * 0.5 * (1.0 + torch.tanh(0.79788456 * x * (1 + 0.044715 * x * x)))).to(dtype=y.dtype)


@torch.compile
def bias_gelu_bwd(g, y, bias):
    """Inputs have shape [B, D] and bias has shape [D]."""
    x = bias + y
    tanh_out = torch.tanh(0.79788456 * x * (1 + 0.044715 * x * x))
    # sqrt(2/pi) * 3 * 0.044715 -> 0.1070322243
    ff = 0.5 * x * ((1 - tanh_out * tanh_out) * (0.79788456 + 0.1070322243 * x * x)) + 0.5 * (1 + tanh_out)
    grad_y = ff * g
    return grad_y.to(dtype=y.dtype), grad_y.sum(dim=(0), dtype=bias.dtype)


class GeLUFunction(torch.autograd.Function):

    @staticmethod
    def forward(ctx, input, bias):
        ctx.save_for_backward(input, bias)
        return bias_gelu(y=input, bias=bias)

    @staticmethod
    def backward(ctx, grad_output):
        input, bias = ctx.saved_tensors
        return bias_gelu_bwd(g=grad_output, y=input, bias=bias)


bias_gelu_impl = GeLUFunction.apply


# use the tanh GELU approximation.
@torch.compile
def gelu_fwd(x):
    return (x * 0.5 * (1.0 + torch.tanh(0.79788456 * x * (1 + 0.044715 * x * x)))).to(dtype=x.dtype)


@torch.compile
def gelu_bwd(g, x):
    tanh_out = torch.tanh(0.79788456 * x * (1 + 0.044715 * x * x))
    # sqrt(2/pi) * 3 * 0.044715 -> 0.1070322243
    ff = 0.5 * x * ((1 - tanh_out * tanh_out) * (0.79788456 + 0.1070322243 * x * x)) + 0.5 * (1 + tanh_out)
    return (ff * g).to(dtype=x.dtype)


class FastGeLUFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)
        return gelu_fwd(x=input)

    @staticmethod
    def backward(ctx, grad_output):
        (input,) = ctx.saved_tensors
        tmp = gelu_bwd(g=grad_output, x=input)
        return tmp


fast_gelu_impl = FastGeLUFunction.apply


@torch.compile
def relu_bwd(g, x):
    return torch.where(x >= 0, g, 0.0).to(dtype=x.dtype)


@torch.compile
def sqrelu_fwd(x):
    r = F.relu(x.float())
    return (r * r).to(dtype=x.dtype)


@torch.compile
def sqrelu_bwd(g, x):
    return (2.0 * g * F.relu(x.float())).to(dtype=x.dtype)


class SquaredReLUFunction(torch.autograd.Function):

    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)
        return sqrelu_fwd(x=input)

    @staticmethod
    def backward(ctx, grad_output):
        input, = ctx.saved_tensors
        return sqrelu_bwd(g=grad_output, x=input)


sqrelu = SquaredReLUFunction.apply


@triton.autotune(configs=_activation_autotune_configs(), key=['D'], **autotune_cache_kwargs)
@triton.jit(do_not_specialize=['T'])
def swiglu_fwd_kernel(x, y, z, stride_x_row, stride_y_row, stride_z_row, T, D: tl.constexpr, B: tl.constexpr):
    i_n = tl.program_id(0).to(tl.int64)
    offs = i_n * B + tl.arange(0, B)
    mask = offs < T
    row = offs // D
    col = offs % D
    b_x = tl.load(x + row * stride_x_row + col, mask=mask, other=0.).to(tl.float32)
    b_y = tl.load(y + row * stride_y_row + col, mask=mask, other=0.).to(tl.float32)
    b_z = b_x * tl.sigmoid(b_x) * b_y
    tl.store(z + row * stride_z_row + col, b_z.to(z.dtype.element_ty), mask=mask)


@triton.heuristics({'HAS_WEIGHT': lambda args: args['z'] is not None})
@triton.autotune(configs=_activation_autotune_configs(), key=['D'], **autotune_cache_kwargs)
@triton.jit(do_not_specialize=['T'])
def swiglu_fwdbwd_kernel(
    x,
    y,
    g,
    dx,
    dy,
    z,
    stride_x_row,
    stride_y_row,
    stride_g_row,
    stride_dx_row,
    stride_dy_row,
    stride_z_row,
    T,
    D: tl.constexpr,
    B: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
):
    i_n = tl.program_id(0).to(tl.int64)
    offs = i_n * B + tl.arange(0, B)
    mask = offs < T
    row = offs // D
    col = offs % D
    b_x = tl.load(x + row * stride_x_row + col, mask=mask, other=0.).to(tl.float32)
    b_y = tl.load(y + row * stride_y_row + col, mask=mask, other=0.).to(tl.float32)
    b_g = tl.load(g + row * stride_g_row + col, mask=mask, other=0.).to(tl.float32)

    b_s = tl.sigmoid(b_x)
    b_xs = b_x * b_s
    b_dx = b_g * b_s * (1.0 + b_x * (1.0 - b_s)) * b_y
    b_dy = b_g * b_xs

    tl.store(dx + row * stride_dx_row + col, b_dx.to(dx.dtype.element_ty), mask=mask)
    tl.store(dy + row * stride_dy_row + col, b_dy.to(dy.dtype.element_ty), mask=mask)
    if HAS_WEIGHT:
        b_z = b_xs * b_y
        tl.store(z + row * stride_z_row + col, b_z.to(z.dtype.element_ty), mask=mask)


@dispatch
def swiglu_fwd(x: torch.Tensor, y: torch.Tensor, output_contiguous: bool = False) -> torch.Tensor:
    assert x.shape == y.shape, f"swiglu_fwd: shape mismatch x={x.shape} y={y.shape}"
    x, stride_x_row = prepare_input(x=x)
    y, stride_y_row = prepare_input(x=y)
    T, D = x.numel(), x.shape[-1] if x.ndim else 1
    z = alloc_output(x=x, contiguous=output_contiguous)
    if T == 0:
        return z
    swiglu_fwd_kernel[lambda meta: (triton.cdiv(T, meta['B']),)](
        x=x,
        y=y,
        z=z,
        stride_x_row=stride_x_row,
        stride_y_row=stride_y_row,
        stride_z_row=D,
        T=T,
        D=D,
    )
    return z


@dispatch
def swiglu_fwdbwd(
    x: torch.Tensor,
    y: torch.Tensor,
    g: torch.Tensor,
    use_weight: bool = False,
    output_contiguous: bool = False,
):
    assert x.shape == y.shape == g.shape, f"swiglu_fwdbwd: shape mismatch x={x.shape} y={y.shape} g={g.shape}"
    x, stride_x_row = prepare_input(x=x)
    y, stride_y_row = prepare_input(x=y)
    g, stride_g_row = prepare_input(x=g)
    T, D = x.numel(), x.shape[-1] if x.ndim else 1
    dx = alloc_output(x=x, contiguous=output_contiguous)
    dy = alloc_output(x=y, contiguous=output_contiguous)
    if use_weight:
        z = alloc_output(x=x, contiguous=output_contiguous)
    else:
        z = None
    if T == 0:
        return (dx, dy, z) if use_weight else (dx, dy)
    swiglu_fwdbwd_kernel[lambda meta: (triton.cdiv(T, meta['B']),)](
        x=x,
        y=y,
        g=g,
        dx=dx,
        dy=dy,
        z=z,
        stride_x_row=stride_x_row,
        stride_y_row=stride_y_row,
        stride_g_row=stride_g_row,
        stride_dx_row=D,
        stride_dy_row=D,
        stride_z_row=D if z is not None else 0,
        T=T,
        D=D,
    )
    if use_weight:
        return dx, dy, z
    return dx, dy


class SwiGLUFunction(torch.autograd.Function):
    r"""
    Swish-Gated Linear Unit (SwiGLU) function.

    .. math::
        \text{SwiGLU}(x, y) = swish(x) * y = \frac{x}{1 + \exp(-x)} * y
    """

    @staticmethod
    @input_guard(no_guard_contiguous=True)
    def forward(ctx, x, y):
        ctx.save_for_backward(x, y)
        return swiglu_fwd(x=x, y=y)

    @staticmethod
    @input_guard(no_guard_contiguous=True)
    def backward(ctx, dout):
        x, y = ctx.saved_tensors
        return swiglu_fwdbwd(x=x, y=y, g=dout)


class SwiGLULinearFunction(torch.autograd.Function):
    r"""
    Swish-Gated Linear Unit (SwiGLU) function followed by a linear transformation.

    .. math::
        \text{SwiGLULinear}(x, y, W, b) = (swish(x) * y) W + b

    This simple wrap discards the intermediate results of SwiGLU(x, y) to save memory.
    """

    @staticmethod
    @input_guard(no_guard_contiguous=True)
    @autocast_custom_fwd
    def forward(ctx, x, y, weight, bias):
        z = swiglu_fwd(x=x, y=y, output_contiguous=True)
        out = F.linear(z, weight, bias)
        ctx.save_for_backward(x, y, weight)
        return out

    @staticmethod
    @input_guard(no_guard_contiguous=True)
    @autocast_custom_bwd
    def backward(ctx, dout, *args):
        x, y, weight = ctx.saved_tensors
        dout = dout.reshape(-1, dout.shape[-1])
        dx = dy = dlinear_weight = None
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            dz = F.linear(dout, weight.t()).view_as(x)
            if ctx.needs_input_grad[2]:
                dx, dy, z = swiglu_fwdbwd(x=x, y=y, g=dz, use_weight=True, output_contiguous=True)
            else:
                dx, dy = swiglu_fwdbwd(x=x, y=y, g=dz, output_contiguous=True)
        elif ctx.needs_input_grad[2]:
            z = swiglu_fwd(x=x, y=y, output_contiguous=True)
        if ctx.needs_input_grad[2]:
            dlinear_weight = torch.einsum("bo,bi->oi", dout, z.reshape(-1, z.shape[-1]))
        dlinear_bias = dout.sum(0) if ctx.needs_input_grad[3] else None
        return dx, dy, dlinear_weight, dlinear_bias


swiglu = SwiGLUFunction.apply


@dispatch
def swiglu_linear(x, y, weight, bias):
    return SwiGLULinearFunction.apply(x, y, weight, bias)


@triton.autotune(configs=_activation_autotune_configs(), key=['D'], **autotune_cache_kwargs)
@triton.jit(do_not_specialize=['T'])
def sigmoidglu_fwd_kernel(x, y, z, stride_x_row, stride_y_row, stride_z_row, T, D: tl.constexpr, B: tl.constexpr):
    i_n = tl.program_id(0).to(tl.int64)
    offs = i_n * B + tl.arange(0, B)
    mask = offs < T
    row = offs // D
    col = offs % D
    b_x = tl.load(x + row * stride_x_row + col, mask=mask, other=0.).to(tl.float32)
    b_y = tl.load(y + row * stride_y_row + col, mask=mask, other=0.).to(tl.float32)
    b_z = tl.sigmoid(b_x) * b_y
    tl.store(z + row * stride_z_row + col, b_z.to(z.dtype.element_ty), mask=mask)


@triton.heuristics({'HAS_WEIGHT': lambda args: args['z'] is not None})
@triton.autotune(configs=_activation_autotune_configs(), key=['D'], **autotune_cache_kwargs)
@triton.jit(do_not_specialize=['T'])
def sigmoidglu_fwdbwd_kernel(
    x,
    y,
    g,
    dx,
    dy,
    z,
    stride_x_row,
    stride_y_row,
    stride_g_row,
    stride_dx_row,
    stride_dy_row,
    stride_z_row,
    T,
    D: tl.constexpr,
    B: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
):
    i_n = tl.program_id(0).to(tl.int64)
    offs = i_n * B + tl.arange(0, B)
    mask = offs < T
    row = offs // D
    col = offs % D
    b_x = tl.load(x + row * stride_x_row + col, mask=mask, other=0.).to(tl.float32)
    b_y = tl.load(y + row * stride_y_row + col, mask=mask, other=0.).to(tl.float32)
    b_g = tl.load(g + row * stride_g_row + col, mask=mask, other=0.).to(tl.float32)

    b_s = tl.sigmoid(b_x)
    # avoid cancellation in 1 - sigmoid(x) when the gate saturates
    b_r = tl.exp(-tl.abs(b_x))
    b_inv = 1.0 / (1.0 + b_r)
    b_dx = b_g * b_r * (b_inv * b_inv) * b_y
    b_dy = b_g * b_s

    tl.store(dx + row * stride_dx_row + col, b_dx.to(dx.dtype.element_ty), mask=mask)
    tl.store(dy + row * stride_dy_row + col, b_dy.to(dy.dtype.element_ty), mask=mask)
    if HAS_WEIGHT:
        b_z = b_s * b_y
        tl.store(z + row * stride_z_row + col, b_z.to(z.dtype.element_ty), mask=mask)


@torch.compiler.disable
def sigmoidglu_fwd(x: torch.Tensor, y: torch.Tensor, output_contiguous: bool = False) -> torch.Tensor:
    assert x.shape == y.shape, f"sigmoidglu_fwd: shape mismatch x={x.shape} y={y.shape}"
    x, stride_x_row = prepare_input(x=x)
    y, stride_y_row = prepare_input(x=y)
    T, D = x.numel(), x.shape[-1] if x.ndim else 1
    z = alloc_output(x=x, contiguous=output_contiguous)
    if T == 0:
        return z
    sigmoidglu_fwd_kernel[lambda meta: (triton.cdiv(T, meta['B']),)](
        x=x,
        y=y,
        z=z,
        stride_x_row=stride_x_row,
        stride_y_row=stride_y_row,
        stride_z_row=D,
        T=T,
        D=D,
    )
    return z


@torch.compiler.disable
def sigmoidglu_fwdbwd(
    x: torch.Tensor,
    y: torch.Tensor,
    g: torch.Tensor,
    use_weight: bool = False,
    output_contiguous: bool = False,
):
    assert x.shape == y.shape == g.shape, f"sigmoidglu_fwdbwd: shape mismatch x={x.shape} y={y.shape} g={g.shape}"
    x, stride_x_row = prepare_input(x=x)
    y, stride_y_row = prepare_input(x=y)
    g, stride_g_row = prepare_input(x=g)
    T, D = x.numel(), x.shape[-1] if x.ndim else 1
    dx = alloc_output(x=x, contiguous=output_contiguous)
    dy = alloc_output(x=y, contiguous=output_contiguous)
    if use_weight:
        z = alloc_output(x=x, contiguous=output_contiguous)
    else:
        z = None
    if T == 0:
        return (dx, dy, z) if use_weight else (dx, dy)
    sigmoidglu_fwdbwd_kernel[lambda meta: (triton.cdiv(T, meta['B']),)](
        x=x,
        y=y,
        g=g,
        dx=dx,
        dy=dy,
        z=z,
        stride_x_row=stride_x_row,
        stride_y_row=stride_y_row,
        stride_g_row=stride_g_row,
        stride_dx_row=D,
        stride_dy_row=D,
        stride_z_row=D if z is not None else 0,
        T=T,
        D=D,
    )
    if use_weight:
        return dx, dy, z
    return dx, dy


class SigmoidGLUFunction(torch.autograd.Function):
    r"""
    Sigmoid-Gated Linear Unit (SigmoidGLU) function.

    .. math::
        \text{SigmoidGLU}(x, y) = sigmoid(x) * y = \frac{1}{1 + \exp(-x)} * y
    """

    @staticmethod
    @input_guard(no_guard_contiguous=True)
    def forward(ctx, x, y):
        ctx.save_for_backward(x, y)
        return sigmoidglu_fwd(x=x, y=y)

    @staticmethod
    @input_guard(no_guard_contiguous=True)
    def backward(ctx, dout):
        x, y = ctx.saved_tensors
        return sigmoidglu_fwdbwd(x=x, y=y, g=dout)


class SigmoidGLULinearFunction(torch.autograd.Function):
    r"""
    Sigmoid-Gated Linear Unit (SigmoidGLU) function followed by a linear transformation.

    .. math::
        \text{SigmoidGLULinear}(x, y, W, b) = (sigmoid(x) * y) W + b

    This simple wrap discards the intermediate results of SigmoidGLU(x, y) to save memory.
    """

    @staticmethod
    @input_guard(no_guard_contiguous=True)
    @autocast_custom_fwd
    def forward(ctx, x, y, weight, bias):
        z = sigmoidglu_fwd(x=x, y=y, output_contiguous=True)
        out = F.linear(z, weight, bias)
        ctx.save_for_backward(x, y, weight)
        ctx.linear_bias_is_none = bias is None
        return out

    @staticmethod
    @input_guard(no_guard_contiguous=True)
    @autocast_custom_bwd
    def backward(ctx, dout, *args):
        x, y, weight = ctx.saved_tensors
        dout = dout.reshape(-1, dout.shape[-1])
        dz = F.linear(dout, weight.t()).view_as(x)
        dx, dy, z = sigmoidglu_fwdbwd(x=x, y=y, g=dz, use_weight=True, output_contiguous=True)
        dlinear_weight = torch.einsum("bo,bi->oi", dout, z.reshape(-1, z.shape[-1]))
        dlinear_bias = None if ctx.linear_bias_is_none else dout.sum(0)
        return dx, dy, dlinear_weight, dlinear_bias


sigmoidglu = SigmoidGLUFunction.apply


sigmoidglu_linear = SigmoidGLULinearFunction.apply


@triton.autotune(configs=_activation_autotune_configs(), key=['D'], **autotune_cache_kwargs)
@triton.jit(do_not_specialize=['T'])
def powglu_fwd_kernel(x, y, z, stride_x_row, stride_y_row, stride_z_row, m, T, D: tl.constexpr, B: tl.constexpr):
    i_n = tl.program_id(0).to(tl.int64)
    offs = i_n * B + tl.arange(0, B)
    mask = offs < T
    row = offs // D
    col = offs % D
    b_x = tl.load(x + row * stride_x_row + col, mask=mask, other=0.).to(tl.float32)
    b_y = tl.load(y + row * stride_y_row + col, mask=mask, other=0.).to(tl.float32)
    b_s = tl.sigmoid(b_x)
    b_pos = b_x > 0
    # feed only positive lanes to log/sqrt; masked lanes give x**p = 1 and are dropped by the where
    b_xp = tl.where(b_pos, b_x, 1.0)
    b_sqrt = tl.sqrt(b_xp)
    b_p = m / (b_sqrt + 1.0)
    b_pow = exp(b_p * log(b_xp))
    b_g = tl.where(b_pos, b_pow * b_s, b_x * b_s)
    b_z = b_g * b_y
    tl.store(z + row * stride_z_row + col, b_z.to(z.dtype.element_ty), mask=mask)


@triton.heuristics({'HAS_WEIGHT': lambda args: args['z'] is not None})
@triton.autotune(configs=_activation_autotune_configs(), key=['D'], **autotune_cache_kwargs)
@triton.jit(do_not_specialize=['T'])
def powglu_fwdbwd_kernel(
    x,
    y,
    g,
    dx,
    dy,
    z,
    stride_x_row,
    stride_y_row,
    stride_g_row,
    stride_dx_row,
    stride_dy_row,
    stride_z_row,
    m,
    T,
    D: tl.constexpr,
    B: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
):
    i_n = tl.program_id(0).to(tl.int64)
    offs = i_n * B + tl.arange(0, B)
    mask = offs < T
    row = offs // D
    col = offs % D
    b_x = tl.load(x + row * stride_x_row + col, mask=mask, other=0.).to(tl.float32)
    b_y = tl.load(y + row * stride_y_row + col, mask=mask, other=0.).to(tl.float32)
    b_g = tl.load(g + row * stride_g_row + col, mask=mask, other=0.).to(tl.float32)

    b_s = tl.sigmoid(b_x)
    b_pos = b_x > 0
    b_xp = tl.where(b_pos, b_x, 1.0)
    b_sqrt = tl.sqrt(b_xp)
    b_ln = log(b_xp)
    b_inv_sp1 = 1.0 / (b_sqrt + 1.0)
    b_p = m * b_inv_sp1
    b_pow = exp(b_p * b_ln)
    b_pow_m1 = exp((b_p - 1.0) * b_ln)

    b_gate_pos = b_pow * b_s
    # Factor 1/x into x^(p - 1) so subnormal inputs never divide by 0 or x:
    # d/dx (x^p) = x^(p - 1) * (p - m * sqrt(x) * ln(x) / (2 * (sqrt(x) + 1)^2))
    b_dpow_factor = b_p - 0.5 * b_p * (b_sqrt * b_inv_sp1) * b_ln
    b_dgate_pos = b_pow_m1 * b_s * b_dpow_factor + b_gate_pos * (1.0 - b_s)
    b_gate_neg = b_x * b_s
    b_dgate_neg = b_s * (1.0 + b_x * (1.0 - b_s))

    b_gate = tl.where(b_pos, b_gate_pos, b_gate_neg)
    b_dgate = tl.where(b_pos, b_dgate_pos, b_dgate_neg)

    b_dx = b_g * b_y * b_dgate
    b_dy = b_g * b_gate

    tl.store(dx + row * stride_dx_row + col, b_dx.to(dx.dtype.element_ty), mask=mask)
    tl.store(dy + row * stride_dy_row + col, b_dy.to(dy.dtype.element_ty), mask=mask)
    if HAS_WEIGHT:
        b_z = b_gate * b_y
        tl.store(z + row * stride_z_row + col, b_z.to(z.dtype.element_ty), mask=mask)


@dispatch
def powglu_fwd(x: torch.Tensor, y: torch.Tensor, power: float = 3.0, output_contiguous: bool = False) -> torch.Tensor:
    assert x.shape == y.shape, f"powglu_fwd: shape mismatch x={x.shape} y={y.shape}"
    x, stride_x_row = prepare_input(x=x)
    y, stride_y_row = prepare_input(x=y)
    T, D = x.numel(), x.shape[-1] if x.ndim else 1
    z = alloc_output(x=x, contiguous=output_contiguous)
    if T == 0:
        return z
    powglu_fwd_kernel[lambda meta: (triton.cdiv(T, meta['B']),)](
        x=x,
        y=y,
        z=z,
        stride_x_row=stride_x_row,
        stride_y_row=stride_y_row,
        stride_z_row=D,
        m=power,
        T=T,
        D=D,
    )
    return z


@dispatch
def powglu_fwdbwd(
    x: torch.Tensor,
    y: torch.Tensor,
    g: torch.Tensor,
    power: float = 3.0,
    use_weight: bool = False,
    output_contiguous: bool = False,
):
    assert x.shape == y.shape == g.shape, f"powglu_fwdbwd: shape mismatch x={x.shape} y={y.shape} g={g.shape}"
    x, stride_x_row = prepare_input(x=x)
    y, stride_y_row = prepare_input(x=y)
    g, stride_g_row = prepare_input(x=g)
    T, D = x.numel(), x.shape[-1] if x.ndim else 1
    dx = alloc_output(x=x, contiguous=output_contiguous)
    dy = alloc_output(x=y, contiguous=output_contiguous)
    if use_weight:
        z = alloc_output(x=x, contiguous=output_contiguous)
    else:
        z = None
    if T == 0:
        return (dx, dy, z) if use_weight else (dx, dy)
    powglu_fwdbwd_kernel[lambda meta: (triton.cdiv(T, meta['B']),)](
        x=x,
        y=y,
        g=g,
        dx=dx,
        dy=dy,
        z=z,
        stride_x_row=stride_x_row,
        stride_y_row=stride_y_row,
        stride_g_row=stride_g_row,
        stride_dx_row=D,
        stride_dy_row=D,
        stride_z_row=D if z is not None else 0,
        m=power,
        T=T,
        D=D,
    )
    if use_weight:
        return dx, dy, z
    return dx, dy


class PowGLUFunction(torch.autograd.Function):
    r"""
    Power-Gated Linear Unit (PowGLU) function.

    .. math::
        \text{PowGLU}(x, y) = g(x) * y,\quad
        g(x) = \begin{cases} x^{power/(\sqrt{x}+1)}\,\sigma(x) & x > 0 \\ x\,\sigma(x) & x \le 0 \end{cases}

    For ``x <= 0`` the gate reduces to swish, matching SwiGLU; for large ``x > 0`` it saturates instead of growing,
    replacing SwiGLU's quadratic amplification with bounded growth (Power Linear Unit, arXiv:2605.25704).
    """

    @staticmethod
    @input_guard(no_guard_contiguous=True)
    def forward(ctx, x, y, power):
        ctx.save_for_backward(x, y)
        ctx.power = power
        return powglu_fwd(x=x, y=y, power=power)

    @staticmethod
    @input_guard(no_guard_contiguous=True)
    def backward(ctx, dout):
        x, y = ctx.saved_tensors
        dx, dy = powglu_fwdbwd(x=x, y=y, g=dout, power=ctx.power)
        return dx, dy, None


class PowGLULinearFunction(torch.autograd.Function):
    r"""
    Power-Gated Linear Unit (PowGLU) function followed by a linear transformation.

    .. math::
        \text{PowGLULinear}(x, y, W, b) = (g(x) * y) W + b

    This simple wrap discards the intermediate results of PowGLU(x, y) to save memory.
    """

    @staticmethod
    @input_guard(no_guard_contiguous=True)
    @autocast_custom_fwd
    def forward(ctx, x, y, weight, bias, power):
        z = powglu_fwd(x=x, y=y, power=power, output_contiguous=True)
        out = F.linear(z, weight, bias)
        ctx.save_for_backward(x, y, weight)
        ctx.linear_bias_is_none = bias is None
        ctx.power = power
        return out

    @staticmethod
    @input_guard(no_guard_contiguous=True)
    @autocast_custom_bwd
    def backward(ctx, dout, *args):
        x, y, weight = ctx.saved_tensors
        dout = dout.reshape(-1, dout.shape[-1])
        dz = F.linear(dout, weight.t()).view_as(x)
        dx, dy, z = powglu_fwdbwd(x=x, y=y, g=dz, power=ctx.power, use_weight=True, output_contiguous=True)
        dlinear_weight = torch.einsum("bo,bi->oi", dout, z.reshape(-1, z.shape[-1]))
        dlinear_bias = None if ctx.linear_bias_is_none else dout.sum(0)
        return dx, dy, dlinear_weight, dlinear_bias, None


def powglu(x: torch.Tensor, y: torch.Tensor, power: float = 3.0) -> torch.Tensor:
    return PowGLUFunction.apply(x, y, power)


@dispatch
def powglu_linear(
    x: torch.Tensor,
    y: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    power: float = 3.0,
) -> torch.Tensor:
    return PowGLULinearFunction.apply(x, y, weight, bias, power)


ACT2FN = {
    'relu': F.relu,
    'sigmoid': sigmoid,
    'logsigmoid': logsigmoid,
    'silu': swish,
    'swish': swish,
    'sqrelu': sqrelu,
    'gelu': fast_gelu_impl,
    'bias_gelu': bias_gelu_impl,
}
