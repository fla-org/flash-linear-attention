# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
import triton
import triton.language as tl

from fla.utils import autocast_custom_bwd, autocast_custom_fwd, input_guard
from fla.utils.ascend_ub_manager import ASCEND_MAX_GRID_DIM


def fits_single_tile(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> bool:
    # one time tile per head keeps the causal scores local and avoids layout copies
    return (
        32 <= q.shape[1] <= 128 and q.shape[-1] == 16
        and q.shape == k.shape == v.shape
        and 0 < q.shape[0] * q.shape[2] <= ASCEND_MAX_GRID_DIM
        and q.dtype in (torch.float16, torch.bfloat16)
        and q.dtype == k.dtype == v.dtype
    )


@triton.jit(do_not_specialize=["T"])
def based_fwd_kernel_single_tile(q, k, v, o, z, y, scale, T, H: tl.constexpr, BT: tl.constexpr):
    i_bh = tl.program_id(0).to(tl.int64)
    o_t = tl.arange(0, BT)
    o_row = (i_bh // H * T + o_t) * H + i_bh % H
    o_idx = o_row[:, None] * 16 + tl.arange(0, 16)[None, :]
    m_t = o_t < T
    b_q = tl.load(q + o_idx, m_t[:, None], other=0.0)
    b_k = tl.load(k + o_idx, m_t[:, None], other=0.0)
    b_v = tl.load(v + o_idx, m_t[:, None], other=0.0)
    b_s = tl.dot((b_q * scale).to(b_q.dtype), tl.trans(b_k), allow_tf32=False)
    b_a = tl.where(o_t[:, None] >= o_t[None, :], 1 + b_s + 0.5 * b_s * b_s, 0.0)
    b_z = tl.sum(b_a, axis=1) + 1e-6
    b_o = tl.dot(b_a.to(b_v.dtype), b_v, allow_tf32=False)
    tl.store(o + o_idx, b_o, m_t[:, None])
    tl.store(z + o_row, b_z, m_t)
    tl.store(y + o_idx, b_o / b_z[:, None], m_t[:, None])


@triton.jit(do_not_specialize=["T"])
def based_bwd_kernel_single_tile(q, k, v, o, z, dy, dq, dk, dv, scale, T, H: tl.constexpr, BT: tl.constexpr):
    i_bh = tl.program_id(0).to(tl.int64)
    o_t = tl.arange(0, BT)
    o_row = (i_bh // H * T + o_t) * H + i_bh % H
    o_idx = o_row[:, None] * 16 + tl.arange(0, 16)[None, :]
    m_t = o_t < T
    b_q = tl.load(q + o_idx, m_t[:, None], other=0.0)
    b_k = tl.load(k + o_idx, m_t[:, None], other=0.0)
    b_v = tl.load(v + o_idx, m_t[:, None], other=0.0)
    b_z = tl.load(z + o_row, m_t, other=1.0)
    b_o = tl.load(o + o_idx, m_t[:, None], other=0.0)
    b_dy = tl.load(dy + o_idx, m_t[:, None], other=0.0).to(tl.float32)
    # mask after conversion so padded rows cannot enter the key and value reductions
    b_do = tl.where(m_t[:, None], (b_dy / b_z[:, None]).to(b_q.dtype), 0.0)
    b_dz = -tl.sum(b_dy * ((b_o / b_z[:, None]) / b_z[:, None]), axis=1)
    m_s = (o_t[:, None] >= o_t[None, :]) & m_t[:, None]
    b_s = tl.dot((b_q * scale).to(b_q.dtype), tl.trans(b_k), allow_tf32=False)
    b_a = tl.where(m_s, 1 + b_s + 0.5 * b_s * b_s, 0.0)
    b_dv = tl.dot(tl.trans(b_a.to(b_q.dtype)), b_do, allow_tf32=False)
    tl.store(dv + o_idx, b_dv, m_t[:, None])
    b_ds = tl.dot(b_do, tl.trans(b_v), allow_tf32=False) + b_dz[:, None]
    b_ds = tl.where(m_s, b_ds * scale * (1 + b_s), 0.0).to(b_q.dtype)
    b_dq = tl.dot(b_ds, b_k, allow_tf32=False)
    b_dk = tl.dot(tl.trans(b_ds), b_q, allow_tf32=False)
    tl.store(dq + o_idx, b_dq, m_t[:, None])
    tl.store(dk + o_idx, b_dk, m_t[:, None])


class SingleTileBasedFunction(torch.autograd.Function):

    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(ctx, q, k, v, scale):
        b, t, h, _ = q.shape
        o = torch.empty_like(v, dtype=torch.float32)
        z = q.new_empty((b, t, h), dtype=torch.float32)
        y = torch.empty_like(v)
        ctx.bt = triton.next_power_of_2(t)
        based_fwd_kernel_single_tile[(b * h,)](q, k, v, o, z, y, scale, t, h, ctx.bt)
        ctx.save_for_backward(q, k, v, o, z)
        ctx.scale = scale
        return y

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx, dy):
        q, k, v, o, z = ctx.saved_tensors
        b, t, h, _ = q.shape
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        based_bwd_kernel_single_tile[(b * h,)](q, k, v, o, z, dy, dq, dk, dv, ctx.scale, t, h, ctx.bt)
        return dq, dk, dv, None
