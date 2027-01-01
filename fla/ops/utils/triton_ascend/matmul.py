# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Ascend matmul/addmm: affine offsets + M/N masks (the stock `% M` wraps are
non-affine and BiShengIR scalarizes them - slow, and a K == 1 compile failure).
"""

from __future__ import annotations

from functools import cache

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

from fla.backends import TritonAscendBackend, register
from fla.ops.utils.matmul import addmm, leaky_relu, matmul, relu, sigmoid
from fla.utils import input_guard
from fla.utils.ascend_ub_manager import ASCEND_MAX_GRID_DIM, compute_row_tile_block_size, launch_grid_chunked

_SAFETY = 0.80
_MAX_BM = 128
_MAX_BK = 64
_MAX_BN = 256
_MIN_TILE = 16


@cache
def _get_tiles(M: int, N: int, K: int, elem: int) -> tuple[int, int, int]:
    """BM/BK fixed, BN from the ub_manager (`get_recurrent_bv` pattern):
    live set per BN column is BK*elem + 4*BM bytes of operands/accumulator.
    """
    bm = min(_MAX_BM, max(_MIN_TILE, triton.next_power_of_2(M)))
    bk = min(_MAX_BK, max(_MIN_TILE, triton.next_power_of_2(K)))
    bn = compute_row_tile_block_size(
        bm, N, bk / bm + 4.0 / elem,
        tiling_row=False,
        safety_margin=_SAFETY,
        dtype_size=elem,
        fallback=_MIN_TILE,
        min_block=_MIN_TILE,
        max_block=min(_MAX_BN, max(_MIN_TILE, triton.next_power_of_2(max(N, 1)))),
    )
    return bm, bk, bn


@triton.jit(do_not_specialize=["b_offset", "m_offset", "n_offset"])
def matmul_kernel_npu(
    a, b, c, input, alpha, beta,
    M, N, K,
    stride_ab, stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cb, stride_cm, stride_cn,
    stride_xb, stride_xm, stride_xn,
    NM, NN,
    b_offset, m_offset, n_offset,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
    G: tl.constexpr,
    ACTIVATION: tl.constexpr,
    HAS_INPUT: tl.constexpr,
    HAS_ALPHA: tl.constexpr,
    HAS_BETA: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
    BROADCAST_X_M: tl.constexpr = False,
):
    i_b = (tl.program_id(0) + b_offset).to(tl.int64)
    i_m = (tl.program_id(1) + m_offset).to(tl.int64)
    i_n = (tl.program_id(2) + n_offset).to(tl.int64)

    i_m, i_n = tl.swizzle2d(i_m, i_n, NM, NN, G)

    a_batch_ptr = a + i_b * stride_ab
    o_am = i_m * BM + tl.arange(0, BM)
    o_bn = i_n * BN + tl.arange(0, BN)
    o_k = tl.arange(0, BK)

    p_a = a_batch_ptr + (o_am[:, None] * stride_am + o_k[None, :] * stride_ak)
    p_b = b + (o_k[:, None] * stride_bk + o_bn[None, :] * stride_bn)

    mask_am = o_am[:, None] < M
    mask_bn = o_bn[None, :] < N

    b_acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        mask_k = o_k < K - k * BK
        b_a = tl.load(p_a, mask=mask_am & mask_k[None, :], other=0.0)
        b_b = tl.load(p_b, mask=mask_k[:, None] & mask_bn, other=0.0)
        b_acc = tl.dot(b_a, b_b, acc=b_acc, allow_tf32=ALLOW_TF32)
        p_a += BK * stride_ak
        p_b += BK * stride_bk

    o_cm = i_m * BM + tl.arange(0, BM)
    o_cn = i_n * BN + tl.arange(0, BN)
    mask = (o_cm[:, None] < M) & (o_cn[None, :] < N)

    b_c = b_acc
    if ACTIVATION == "leaky_relu":
        b_c = leaky_relu(b_c)
    elif ACTIVATION == "relu":
        b_c = relu(b_c)
    elif ACTIVATION == "sigmoid":
        b_c = sigmoid(b_c)
    elif ACTIVATION == "tanh":
        b_c = tanh(b_c)

    if HAS_ALPHA:
        b_c *= tl.load(alpha)

    if HAS_INPUT:
        p_i = input + i_b * stride_xb + (0 if BROADCAST_X_M else stride_xm * o_cm[:, None]) + stride_xn * o_cn[None, :]
        mask_p = (o_cn[None, :] < N) if BROADCAST_X_M else mask
        b_i = tl.load(p_i, mask=mask_p, other=0.0).to(tl.float32)
        if HAS_BETA:
            b_i *= tl.load(beta)
        b_c += b_i

    c_batch_ptr = c + i_b * stride_cb
    p_c = c_batch_ptr + stride_cm * o_cm[:, None] + stride_cn * o_cn[None, :]
    tl.store(p_c, b_c.to(c.dtype.element_ty), mask=mask)


def _launch(a, b, c, x, alpha, beta, activation, has_input):
    B, M, K = a.shape[0], a.shape[1], a.shape[2]
    N = b.shape[1]
    BM, BK, BN = _get_tiles(M, N, K, a.element_size())
    MT, NT = triton.cdiv(M, BM), triton.cdiv(N, BN)
    if has_input:
        x = x.expand(B, M, N)
        stride_xb, stride_xm, stride_xn = x.stride(0), x.stride(1), x.stride(2)
        broadcast_x_m = stride_xm == 0
    else:
        stride_xb = stride_xm = stride_xn = 0
        broadcast_x_m = False

    kernel_kwargs = dict(
        a=a, b=b, c=c, input=x, alpha=alpha, beta=beta,
        M=M, N=N, K=K,
        stride_ab=a.stride(0), stride_am=a.stride(1), stride_ak=a.stride(2),
        stride_bk=b.stride(0), stride_bn=b.stride(1),
        stride_cb=c.stride(0), stride_cm=c.stride(1), stride_cn=c.stride(2),
        stride_xb=stride_xb, stride_xm=stride_xm, stride_xn=stride_xn,
        NM=MT, NN=NT,
        b_offset=0, m_offset=0, n_offset=0,
        BM=BM, BK=BK, BN=BN, G=4,
        ACTIVATION=activation,
        ALLOW_TF32=a.dtype != torch.float32,
        HAS_INPUT=has_input,
        HAS_ALPHA=alpha is not None,
        HAS_BETA=beta is not None,
        BROADCAST_X_M=broadcast_x_m,
    )
    grid = (B, MT, NT)
    if B * MT * NT <= ASCEND_MAX_GRID_DIM:
        matmul_kernel_npu[grid](**kernel_kwargs)
    else:
        launch_grid_chunked(
            matmul_kernel_npu, grid,
            offset_keys=('b_offset', 'm_offset', 'n_offset'),
            kernel_kwargs=kernel_kwargs,
        )


@register(matmul, backend=TritonAscendBackend)
@input_guard
def matmul_npu(a, b, activation=''):
    assert a.dim() in [2, 3], "a must be 2D or 3D"
    assert b.dim() == 2, "b must be 2D"
    assert a.shape[-1] == b.shape[0], f"Incompatible dimensions: A {a.shape}, B {b.shape}"

    if a.dim() == 2:
        a_dim = 2
        a = a.unsqueeze(0).contiguous()  # (1, M, K)
    else:
        a_dim = 3

    B, M, K = a.shape[0], a.shape[1], a.shape[2]
    K_b, N = b.shape
    assert K_b == K, f"Incompatible K dimension: A {K} vs B {K_b}"
    c = a.new_empty(B, M, N)
    _launch(a, b, c, None, None, None, activation, False)
    return c.squeeze(0) if a_dim == 2 else c


@register(addmm, backend=TritonAscendBackend)
@input_guard
def addmm_npu(
    x: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    alpha: float | None = None,
    beta: float | None = None,
) -> torch.Tensor:
    assert a.dim() in [2, 3], "a must be 2D or 3D"
    assert b.dim() == 2, "b must be 2D"
    assert a.shape[-1] == b.shape[0], f"Incompatible dimensions: A {a.shape}, B {b.shape}"

    if a.dim() == 2:
        a_dim = 2
        a = a.unsqueeze(0).contiguous()  # (1, M, K)
    else:
        a_dim = 3

    B, M, K = a.shape[0], a.shape[1], a.shape[2]
    K_b, N = b.shape
    assert K_b == K, f"Incompatible K dimension: A {K} vs B {K_b}"
    assert x.dim() <= a_dim, f"Incompatible bias dimensions: x {x.shape} for output {(B, M, N)}"
    c = a.new_empty(B, M, N)
    _launch(a, b, c, x, alpha, beta, None, True)
    return c.squeeze(0) if a_dim == 2 else c
