# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
import triton
import triton.language as tl

from fla.utils import autotune_cache_kwargs

# below this input size, an eager backward step is usually bound by CPU launch time rather than by the GPU,
# and launching the Triton kernel costs more CPU time than `.sum(3)`.
# Measured on GH200, whose Grace CPU is slower per core than typical x86 hosts, so the crossover is likely lower elsewhere.
MIN_TRITON_BYTES = 64 * 1024 * 1024


@triton.autotune(
    configs=[
        triton.Config({'BN': BN}, num_warps=num_warps)
        for BN in [16, 32, 64]
        for num_warps in [4, 8]
    ],
    key=['G', 'K'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['N'])
def sum_grouped_heads_kernel(x, y, N, G: tl.constexpr, K: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    i_n, i_k = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    o_n = i_n * BN + tl.arange(0, BN)
    o_k = i_k * BK + tl.arange(0, BK)
    m_x = (o_n[:, None] < N) & (o_k[None, :] < K)

    # [BN, BK]
    b_y = tl.zeros([BN, BK], dtype=tl.float32)
    for i_g in tl.static_range(G):
        p_x = x + o_n[:, None] * (G * K) + i_g * K + o_k[None, :]
        b_y += tl.load(p_x, mask=m_x, other=0).to(tl.float32)
    tl.store(y + o_n[:, None] * K + o_k[None, :], b_y.to(y.dtype.element_ty), mask=m_x)


def sum_grouped_heads(x: torch.Tensor, H: int) -> torch.Tensor:
    """Sum each group of `HV // H` adjacent heads of `x`, mapping `[B, T, HV, K]` to `[B, T, H, K]`.

    Under grouped value attention, value head `i` reads query/key head `i // (HV // H)`,
    so this reduces per-value-head query/key gradients to the query/key heads.
    It accumulates in fp32 and rounds once to the dtype of `x`, as `x.view(B, T, H, HV // H, K).sum(3)` does.
    Inputs smaller than `MIN_TRITON_BYTES` use that `.sum(3)` directly, which is cheaper to launch.

    Args:
        x (torch.Tensor):
            Input of shape `[B, T, HV, K]`.
        H (int):
            Number of output heads. Must divide `HV`.

    Returns:
        torch.Tensor:
            Output of shape `[B, T, H, K]` with the dtype of `x`.
    """
    B, T, HV, K = x.shape
    if HV % H != 0:
        raise ValueError(f"HV ({HV}) must be divisible by H ({H})")
    G = HV // H
    x = x.contiguous()
    if x.numel() * x.element_size() < MIN_TRITON_BYTES:
        return x.view(B, T, H, G, K).sum(3)
    N = B * T * H
    y = x.new_empty(B, T, H, K)
    BK = min(triton.next_power_of_2(K), 256)
    sum_grouped_heads_kernel[lambda meta: (triton.cdiv(N, meta['BN']), triton.cdiv(K, BK))](x=x, y=y, N=N, G=G, K=K, BK=BK)
    return y
