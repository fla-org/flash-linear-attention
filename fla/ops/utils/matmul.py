# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

# code adapted from
# https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html


import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

from fla.backends import dispatch
from fla.ops.utils.op import exp
from fla.utils import IS_NPU, autotune_cache_kwargs, input_guard

# Ascend NPU has a 192 KiB UB; larger (BM, BN) tiles overflow UB in fp32 addmm epilogues.
MATMUL_CONFIGS = [
    triton.Config({'BM': 64, 'BK': 32, 'BN': 32, 'G': 4}, num_stages=5, num_warps=2),
    triton.Config({'BM': 32, 'BK': 32, 'BN': 64, 'G': 4}, num_stages=5, num_warps=2),
] if IS_NPU else [
    triton.Config({'BM': 128, 'BK': 64, 'BN': 256, 'G': 4}, num_stages=3, num_warps=8),
    triton.Config({'BM': 64, 'BK': 32, 'BN': 256, 'G': 4}, num_stages=4, num_warps=4),
    triton.Config({'BM': 128, 'BK': 32, 'BN': 128, 'G': 4}, num_stages=4, num_warps=4),
    triton.Config({'BM': 128, 'BK': 32, 'BN': 64, 'G': 4}, num_stages=4, num_warps=4),
    triton.Config({'BM': 64, 'BK': 32, 'BN': 128, 'G': 4}, num_stages=4, num_warps=4),
    triton.Config({'BM': 128, 'BK': 32, 'BN': 32, 'G': 4}, num_stages=4, num_warps=4),
    triton.Config({'BM': 64, 'BK': 32, 'BN': 32, 'G': 4}, num_stages=5, num_warps=2),
    triton.Config({'BM': 32, 'BK': 32, 'BN': 64, 'G': 4}, num_stages=5, num_warps=2),
    # Good config for fp8 inputs.
    # triton.Config({'BM': 128, 'BK': 128, 'BN': 256, 'G': 4}, num_stages=3, num_warps=8),
    # triton.Config({'BM': 256, 'BK': 128, 'BN': 128, 'G': 4}, num_stages=3, num_warps=8),
    # triton.Config({'BM': 256, 'BK': 128, 'BN': 64, 'G': 4}, num_stages=4, num_warps=4),
    # triton.Config({'BM': 64, 'BK': 128, 'BN': 256, 'G': 4}, num_stages=4, num_warps=4),
    # triton.Config({'BM': 128, 'BK': 128, 'BN': 128, 'G': 4}, num_stages=4, num_warps=4),
    # triton.Config({'BM': 128, 'BK': 64, 'BN': 64, 'G': 4}, num_stages=4, num_warps=4),
    # triton.Config({'BM': 64, 'BK': 64, 'BN': 128, 'G': 4}, num_stages=4, num_warps=4),
    # triton.Config({'BM': 128, 'BK': 64, 'BN': 32, 'G': 4}, num_stages=4, num_warps=4)
]


# `triton.jit`'ed functions can be auto-tuned by using the `triton.autotune` decorator, which consumes:
#   - A list of `triton.Config` objects that define different configurations of
#       meta-parameters (e.g., `BM`) and compilation options (e.g., `num_warps`) to try
#   - An auto-tuning *key* whose change in values will trigger evaluation of all the
#       provided configs
@triton.heuristics({
    'HAS_ALPHA': lambda args: args['alpha'] is not None,
    'HAS_BETA': lambda args: args['beta'] is not None,
    'IS_ALPHA_TENSOR': lambda args: isinstance(args['alpha'], torch.Tensor),
    'IS_BETA_TENSOR': lambda args: isinstance(args['beta'], torch.Tensor),
    'HAS_INPUT_M': lambda args: args['stride_im'] != 0,
    'HAS_INPUT_N': lambda args: args['stride_in'] != 0,
})
@triton.autotune(
    configs=MATMUL_CONFIGS,
    key=['M', 'N', 'K'],
    **autotune_cache_kwargs,
)
@triton.jit
def matmul_kernel(
    # Pointers to matrices
    a,
    b,
    c,
    input,
    alpha,
    beta,
    # Matrix dimensions
    M,
    N,
    K,
    # The stride variables represent how much to increase the ptr by when moving by 1
    # element in a particular dimension. E.g. `s_am` is how much to increase `a`
    # by to get the element one row down (A has M rows).
    stride_ab, stride_am, stride_ak,  # a: batch, M, K
    stride_bk, stride_bn,             # b: K, N
    stride_cb, stride_cm, stride_cn,  # c: batch, M, N
    stride_ib, stride_im, stride_in,  # input: batch, M, N (broadcast strides)
    # Meta-parameters
    BM: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
    G: tl.constexpr,
    ACTIVATION: tl.constexpr,
    HAS_INPUT: tl.constexpr,
    HAS_INPUT_M: tl.constexpr,
    HAS_INPUT_N: tl.constexpr,
    HAS_ALPHA: tl.constexpr,
    HAS_BETA: tl.constexpr,
    IS_ALPHA_TENSOR: tl.constexpr,
    IS_BETA_TENSOR: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
):
    """Kernel for computing the matmul C = A x B.
    A has shape (M, K), B has shape (K, N) and C has shape (M, N)
    """
    # -----------------------------------------------------------
    # Map program ids `pid` to the block of C it should compute.
    # This is done in a grouped ordering to promote L2 data reuse.
    # See above `L2 Cache Optimizations` section for details.
    i_b, i_m, i_n = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64), tl.program_id(2).to(tl.int64)

    NM, NN = tl.num_programs(1).to(tl.int64), tl.num_programs(2).to(tl.int64)
    i_m, i_n = tl.swizzle2d(i_m, i_n, NM, NN, G)

    # ----------------------------------------------------------
    # Create pointers for the first blocks of A and B.
    # We will advance this pointer as we move in the K direction
    # and accumulate
    # `p_a` is a block of [BM, BK] pointers
    # `p_b` is a block of [BK, BN] pointers
    # See above `Pointer Arithmetic` section for details
    a_batch_ptr = a + i_b * stride_ab
    o_am = (i_m * BM + tl.arange(0, BM)) % M
    o_bn = (i_n * BN + tl.arange(0, BN)) % N
    o_k = tl.arange(0, BK)

    p_a = a_batch_ptr + (o_am[:, None] * stride_am + o_k[None, :] * stride_ak)
    p_b = b + (o_k[:, None] * stride_bk + o_bn[None, :] * stride_bn)

    b_acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        # Load the next block of A and B, generate a mask by checking the K dimension.
        # If it is out of bounds, set it to 0.
        b_a = tl.load(p_a, mask=o_k[None, :] < K - k * BK, other=0.0)
        b_b = tl.load(p_b, mask=o_k[:, None] < K - k * BK, other=0.0)
        # We accumulate along the K dimension.
        b_acc = tl.dot(b_a, b_b, acc=b_acc, allow_tf32=ALLOW_TF32)
        # Advance the ptrs to the next K block.
        p_a += BK * stride_ak
        p_b += BK * stride_bk

    o_cm = i_m * BM + tl.arange(0, BM)
    o_cn = i_n * BN + tl.arange(0, BN)
    mask = (o_cm[:, None] < M) & (o_cn[None, :] < N)

    b_c = b_acc
    # You can fuse arbitrary activation functions here
    # while the b_acc is still in FP32!
    if ACTIVATION == "leaky_relu":
        b_c = leaky_relu(b_c)
    elif ACTIVATION == "relu":
        b_c = relu(b_c)
    elif ACTIVATION == "sigmoid":
        b_c = sigmoid(b_c)
    elif ACTIVATION == "tanh":
        b_c = tanh(b_c)

    if HAS_ALPHA:
        b_alpha = tl.load(alpha).to(tl.float32) if IS_ALPHA_TENSOR else alpha
        if b_alpha == 0.0:
            b_c = tl.zeros((BM, BN), dtype=tl.float32)
        else:
            b_c *= b_alpha

    if HAS_INPUT:
        if HAS_BETA:
            b_beta = tl.load(beta).to(tl.float32) if IS_BETA_TENSOR else beta
            if b_beta != 0.0:
                b_c = _add_input_tile(
                    b_c, input, i_b, o_cm, o_cn, mask, M, N,
                    stride_ib, stride_im, stride_in, b_beta,
                    True, HAS_INPUT_M, HAS_INPUT_N,
                )
        else:
            b_c = _add_input_tile(
                b_c, input, i_b, o_cm, o_cn, mask, M, N,
                stride_ib, stride_im, stride_in, 1.0,
                False, HAS_INPUT_M, HAS_INPUT_N,
            )

    # -----------------------------------------------------------
    # Write back the block of the output matrix C with masks.
    c_batch_ptr = c + i_b * stride_cb
    p_c = c_batch_ptr + stride_cm * o_cm[:, None] + stride_cn * o_cn[None, :]
    tl.store(p_c, b_c.to(c.dtype.element_ty), mask=mask)


@triton.jit
def _add_input_tile(
    b_c,
    input,
    i_b,
    o_cm,
    o_cn,
    mask,
    M,
    N,
    stride_ib,
    stride_im,
    stride_in,
    b_beta,
    HAS_BETA: tl.constexpr,
    HAS_INPUT_M: tl.constexpr,
    HAS_INPUT_N: tl.constexpr,
):
    i_batch_ptr = input + i_b * stride_ib
    if HAS_INPUT_M and HAS_INPUT_N:
        p_i = i_batch_ptr + o_cm[:, None] * stride_im + o_cn[None, :] * stride_in
        b_i = tl.load(p_i, mask=mask, other=0.0).to(tl.float32)
    elif HAS_INPUT_M:
        p_i = i_batch_ptr + o_cm * stride_im
        b_i = tl.load(p_i, mask=o_cm < M, other=0.0).to(tl.float32)[:, None]
    elif HAS_INPUT_N:
        p_i = i_batch_ptr + o_cn * stride_in
        b_i = tl.load(p_i, mask=o_cn < N, other=0.0).to(tl.float32)[None, :]
    else:
        b_i = tl.load(i_batch_ptr).to(tl.float32)
    if HAS_BETA:
        b_i = b_i * b_beta
    return b_c + b_i


# We can fuse `leaky_relu` by providing it as an `ACTIVATION` meta-parameter in `matmul_kernel`.
@triton.jit
def leaky_relu(x):
    return tl.where(x >= 0, x, 0.01 * x)


@triton.jit
def sigmoid(x):
    # σ(x) = 1 / (1 + exp(-x))
    return 1.0 / (1.0 + exp(-x))


@triton.jit
def relu(x):
    # ReLU(x) = max(0, x)
    return tl.maximum(x, 0.0)


@input_guard
@dispatch
def matmul(a, b, activation=''):
    assert a.dim() in [2, 3], "a must be 2D or 3D"
    assert b.dim() == 2, "b must be 2D"
    assert a.shape[-1] == b.shape[0], f"Incompatible dimensions: A {a.shape}, B {b.shape}"

    if a.dim() == 2:
        a_dim = 2
        a = a.unsqueeze(0).contiguous()  # (1, M, K)
    else:
        a_dim = 3
    allow_tf32 = False if a.dtype == torch.float32 else True

    B, M, K = a.shape[0], a.shape[1], a.shape[2]
    K_b, N = b.shape
    assert K_b == K, f"Incompatible K dimension: A {K} vs B {K_b}"
    c = a.new_empty(B, M, N)

    def grid(meta): return (B, triton.cdiv(M, meta['BM']), triton.cdiv(N, meta['BN']))
    matmul_kernel[grid](
        a, b, c, None, None, None,
        M, N, K,
        a.stride(0), a.stride(1), a.stride(2),  # stride_ab, stride_am, stride_ak
        b.stride(0), b.stride(1),               # stride_bk, stride_bn (b.dim() == 2)
        c.stride(0), c.stride(1), c.stride(2),  # stride_cb, stride_cm, stride_cn
        0, 0, 0,                                # stride_ib, stride_im, stride_in
        ACTIVATION=activation,
        ALLOW_TF32=allow_tf32,
        HAS_INPUT=False,
    )
    return c.squeeze(0) if a_dim == 2 else c


@input_guard
@dispatch
def addmm(
    x: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    alpha: float | int | torch.Tensor | None = None,
    beta: float | int | torch.Tensor | None = None,
) -> torch.Tensor:
    assert a.dim() in [2, 3], "a must be 2D or 3D"
    assert b.dim() == 2, "b must be 2D"
    assert a.shape[-1] == b.shape[0], f"Incompatible dimensions: A {a.shape}, B {b.shape}"

    if a.dim() == 2:
        a_dim = 2
        a = a.unsqueeze(0).contiguous()  # (1, M, K)
    else:
        a_dim = 3
    allow_tf32 = False if a.dtype == torch.float32 else True

    B, M, K = a.shape[0], a.shape[1], a.shape[2]
    K_b, N = b.shape
    assert K_b == K, f"Incompatible K dimension: A {K} vs B {K_b}"

    # Validate broadcastability with PyTorch semantics (e.g. reject 3D x for 2D a).
    torch.broadcast_to(x, (M, N) if a_dim == 2 else (B, M, N))
    # Derive canonical contiguous strides with size-1 broadcast dims set to 0 so the
    # kernel uses scalar/1D loads instead of 2D zero-stride block loads (which fault on Ascend MTE).
    xb, xm, xn = (1,) * (3 - x.ndim) + x.shape
    stride_ib = xm * xn if xb > 1 else 0
    stride_im = xn if xm > 1 else 0
    stride_in = 1 if xn > 1 else 0

    if isinstance(alpha, torch.Tensor):
        assert alpha.numel() == 1, f"alpha must be a scalar tensor, got shape {alpha.shape}"
        if alpha.device.type == 'cpu':
            alpha = alpha.item()
        else:
            assert alpha.device == a.device, f"alpha device {alpha.device} != input device {a.device}"
    if isinstance(beta, torch.Tensor):
        assert beta.numel() == 1, f"beta must be a scalar tensor, got shape {beta.shape}"
        if beta.device.type == 'cpu':
            beta = beta.item()
        else:
            assert beta.device == a.device, f"beta device {beta.device} != input device {a.device}"

    c = a.new_empty(B, M, N)

    def grid(meta): return (B, triton.cdiv(M, meta['BM']), triton.cdiv(N, meta['BN']))
    matmul_kernel[grid](
        a, b, c, x, alpha, beta,
        M, N, K,
        a.stride(0), a.stride(1), a.stride(2),  # stride_ab, stride_am, stride_ak
        b.stride(0), b.stride(1),               # stride_bk, stride_bn (b.dim() == 2)
        c.stride(0), c.stride(1), c.stride(2),  # stride_cb, stride_cm, stride_cn
        stride_ib, stride_im, stride_in,        # stride_ib, stride_im, stride_in
        ACTIVATION=None,
        ALLOW_TF32=allow_tf32,
        HAS_INPUT=True,
    )
    return c.squeeze(0) if a_dim == 2 else c
