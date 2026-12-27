# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from inspect import unwrap

import torch
import triton
import triton.language as tl

from fla.backends import TritonAscendBackend, register
from fla.ops.gla.backends.triton_ascend import get_bwd_bk, get_bwd_bv
from fla.ops.gla.chunk import chunk_gla_bwd_dA, chunk_gla_fwd_o_gk
from fla.ops.rwkv6.chunk import (
    chunk_rwkv6,
    chunk_rwkv6_bwd_dqk_intra,
    chunk_rwkv6_bwd_dqkgu,
    chunk_rwkv6_fwd_cumsum,
    chunk_rwkv6_fwd_intra,
)
from fla.ops.utils import prepare_chunk_indices, prepare_chunk_offsets
from fla.ops.utils.constant import RCP_LN2
from fla.ops.utils.op import exp2, unflatten_program_id
from fla.utils import autocast_custom_bwd, autocast_custom_fwd, input_guard, is_ascend_950

# Select the Triton intra-chunk implementation once, outside the TileLang dispatcher.
_chunk_rwkv6_fwd_intra = unwrap(chunk_rwkv6_fwd_intra)


@triton.jit(do_not_specialize=['T'])
def chunk_rwkv6_state_kernel(
    x, y, gi, ge, h, h0, ht, cu_seqlens, chunk_offsets, scale, T,
    H: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    BT: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr,
    REVERSE: tl.constexpr, MASK_TAIL: tl.constexpr,
):
    i_k, i_v, i_nh = unflatten_program_id(tl.cdiv(K, BK), tl.cdiv(V, BV))
    i_n, i_h = i_nh // H, i_nh % H
    if cu_seqlens is not None:
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        T = tl.load(cu_seqlens + i_n + 1).to(tl.int64) - bos
        boh = tl.load(chunk_offsets + i_n).to(tl.int64)
    else:
        bos = i_n * T
        boh = i_n * tl.cdiv(T, BT)

    o_k = i_k * BK + tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    o_kv = o_k[:, None] * V + o_v[None, :]
    m_kv = (o_k[:, None] < K) & (o_v[None, :] < V)
    if h0 is not None:
        b_h = tl.load(h0 + i_nh * K * V + o_kv, mask=m_kv, other=0.).to(tl.float32)
    else:
        b_h = tl.zeros([BK, BV], dtype=tl.float32)

    NT = tl.cdiv(T, BT)
    for i in range(NT):
        i_t = NT - 1 - i if REVERSE else i
        tl.store(h + ((boh + i_t) * H + i_h) * K * V + o_kv, b_h, mask=m_kv)

        o_t = i_t.to(tl.int64) * BT + tl.arange(0, BT)
        m_t = o_t < T
        m_kt = (o_k[:, None] < K) & m_t[None, :]
        m_tv = m_t[:, None] & (o_v[None, :] < V)
        o_th = (bos + o_t) * H + i_h
        o_kt = o_th[None, :] * K + o_k[:, None]
        b_x = tl.load(x + o_kt, mask=m_kt, other=0.)
        b_y = tl.load(y + o_th[:, None] * V + o_v[None, :], mask=m_tv, other=0.)
        last = bos + min((i_t + 1) * BT, T) - 1
        b_last = tl.load(gi + (last * H + i_h) * K + o_k, mask=o_k < K, other=0.)
        b_h *= exp2(b_last)[:, None]
        if REVERSE:
            # The query gate excludes the current token, while state decay includes it.
            b_ge = tl.load(ge + o_kt, mask=m_kt, other=0.)
            b_x = (b_x * exp2(b_ge) * scale).to(b_x.dtype)
        else:
            b_gi = tl.load(gi + o_kt, mask=m_kt, other=0.)
            b_x = b_x.to(tl.float32) * exp2(b_last[:, None] - b_gi)
            b_y = b_y.to(tl.float32)

        # Transpose/load fusion can read past the masked tail on Ascend 950 (triton-ascend#4000).
        if MASK_TAIL:
            b_x = tl.where(m_t[None, :], b_x, 0.)
            b_y = tl.where(m_t[:, None], b_y, 0.)
        b_h = tl.dot(b_x, b_y, b_h)

    if ht is not None:
        tl.store(ht + i_nh * K * V + o_kv, b_h, mask=m_kv)


@triton.jit(do_not_specialize=['T'])
def chunk_rwkv6_bwd_kernel_dv(
    k, gi, A, do, dh, dv, cu_seqlens, chunk_indices, T,
    H: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    BT: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr,
    MASK_TAIL: tl.constexpr,
):
    i_v, i_h, i_tg = unflatten_program_id(tl.cdiv(V, BV), H)
    if cu_seqlens is not None:
        i_n = tl.load(chunk_indices + i_tg * 2).to(tl.int64)
        i_t = tl.load(chunk_indices + i_tg * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        T = tl.load(cu_seqlens + i_n + 1).to(tl.int64) - bos
    else:
        NT = tl.cdiv(T, BT)
        bos = i_tg // NT * T
        i_t = i_tg % NT

    o_i = tl.arange(0, BT)
    o_t = i_t * BT + o_i
    o_v = i_v * BV + tl.arange(0, BV)
    m_t = o_t < T
    m_tv = m_t[:, None] & (o_v[None, :] < V)
    o_th = (bos + o_t) * H + i_h
    o_tv = o_th[:, None] * V + o_v[None, :]
    b_A = tl.load(A + o_i[:, None] + o_th[None, :] * BT, mask=m_t[None, :], other=0.)
    b_do = tl.load(do + o_tv, mask=m_tv, other=0.).to(tl.float32)
    m_A = o_i[:, None] <= o_i[None, :]
    if MASK_TAIL:
        # A is transposed, so its causal mask alone still admits padded columns.
        m_A = m_A & m_t[None, :]
        b_do = tl.where(m_t[:, None], b_do, 0.)
    b_A = tl.where(m_A, b_A, 0.)
    b_dv = tl.dot(b_A, b_do, allow_tf32=False)

    last = bos + min((i_t + 1) * BT, T) - 1
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_tk = m_t[:, None] & (o_k[None, :] < K)
        o_tk = o_th[:, None] * K + o_k[None, :]
        b_k = tl.load(k + o_tk, mask=m_tk, other=0.).to(tl.float32)
        b_gi = tl.load(gi + o_tk, mask=m_tk, other=0.)
        b_last = tl.load(gi + (last * H + i_h) * K + o_k, mask=o_k < K, other=0.)
        o_kv = ((i_tg * H + i_h) * K + o_k[:, None]) * V + o_v[None, :]
        b_dh = tl.load(dh + o_kv, mask=(o_k[:, None] < K) & (o_v[None, :] < V), other=0.)
        b_k *= exp2(b_last[None, :] - b_gi)
        b_dv = tl.dot(b_k, b_dh, b_dv, allow_tf32=False)
    tl.store(dv + o_tv, b_dv.to(dv.dtype.element_ty), mask=m_tv)


def _chunk_state(x, y, gi, ge, h0, output_final_state, scale, cu_seqlens, chunk_offsets, chunk_size, chunk_indices):
    B, T, H, K = x.shape
    V = y.shape[-1]
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    NT = triton.cdiv(T, chunk_size) if chunk_indices is None else len(chunk_indices)
    BK = BV = 32 if max(K, V) > 128 else 64
    h = x.new_empty(B, NT, H, K, V, dtype=torch.float)
    ht = x.new_empty(N, H, K, V, dtype=torch.float) if output_final_state else None
    grid = (triton.cdiv(K, BK) * triton.cdiv(V, BV) * N * H,)
    chunk_rwkv6_state_kernel[grid](
        x, y, gi, ge, h, h0, ht, cu_seqlens, chunk_offsets, scale, T,
        H=H, K=K, V=V, BT=chunk_size, BK=BK, BV=BV, REVERSE=ge is not None,
        MASK_TAIL=is_ascend_950,
    )
    return h, ht


class ChunkRWKV6FunctionNPU(torch.autograd.Function):

    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(ctx, q, k, v, g, u, scale, initial_state, output_final_state, cu_seqlens, cu_seqlens_cpu, chunk_size):
        indices = offsets = None
        if cu_seqlens is not None:
            indices = prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu)
            offsets = prepare_chunk_offsets(cu_seqlens, chunk_size)
        chunks = dict(cu_seqlens=cu_seqlens, chunk_size=chunk_size, chunk_indices=indices)
        gi, ge = chunk_rwkv6_fwd_cumsum(g, scale=RCP_LN2, **chunks)
        h, ht = _chunk_state(k, v, gi, None, initial_state, output_final_state, scale, chunk_offsets=offsets, **chunks)
        A = _chunk_rwkv6_fwd_intra(q, k, gi, ge, u, scale, **chunks)
        o = chunk_gla_fwd_o_gk(q, v, ge, A, h, scale, **chunks)
        ctx.save_for_backward(q, k, v, g, u, initial_state, A, cu_seqlens, indices, offsets)
        ctx.scale = scale
        ctx.chunk_size = chunk_size
        return o, ht

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx, do, dht):
        q, k, v, g, u, h0, A, cu_seqlens, indices, offsets = ctx.saved_tensors
        scale, BT = ctx.scale, ctx.chunk_size
        chunks = dict(cu_seqlens=cu_seqlens, chunk_size=BT, chunk_indices=indices)
        gi, ge = chunk_rwkv6_fwd_cumsum(g, scale=RCP_LN2, **chunks)
        h, _ = _chunk_state(k, v, gi, None, h0, False, scale, chunk_offsets=offsets, **chunks)
        dh, dh0 = _chunk_state(q, do, gi, ge, dht, h0 is not None, scale, chunk_offsets=offsets, **chunks)
        dA = chunk_gla_bwd_dA(v, do, scale, **chunks)
        B, T, H, K = k.shape
        V = v.shape[-1]
        BK, BV = get_bwd_bk(K), get_bwd_bv(V)
        dv = torch.empty_like(do)
        grid = (triton.cdiv(V, BV) * H * B * dh.shape[1],)
        chunk_rwkv6_bwd_kernel_dv[grid](
            k, gi, A, do, dh, dv, cu_seqlens, indices, T,
            H=H, K=K, V=V, BT=BT, BK=BK, BV=BV,
            MASK_TAIL=is_ascend_950,
        )
        dq, dk = chunk_rwkv6_bwd_dqk_intra(q, k, gi, ge, dA, **chunks)
        dq, dk, dg, du = chunk_rwkv6_bwd_dqkgu(q, k, v, h, g, gi, ge, u, do, dh, dA, dq, dk, scale, **chunks)
        return dq.to(q), dk.to(k), dv.to(v), dg.to(g), du.to(u), None, dh0, None, None, None, None


def chunk_rwkv6_verifier(r: torch.Tensor, *args, **kwargs) -> tuple[bool, str | None]:
    if r.device.type != 'npu':
        return False, 'input device is not NPU'
    return True, None


@register(chunk_rwkv6, backend=TritonAscendBackend, verifier=chunk_rwkv6_verifier)
def chunk_rwkv6_npu(
    r: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor]:
    if 'head_first' in kwargs:
        raise DeprecationWarning(
            "head_first has been removed. Inputs must be in `[B, T, H, ...]` format.",
        )
    chunk_size = kwargs.pop('chunk_size', None)
    if chunk_size is not None and chunk_size != 2 ** (chunk_size.bit_length() - 1):
        raise ValueError(f"`chunk_size` must be a power of 2, got {chunk_size}.")
    if cu_seqlens is not None:
        if r.shape[0] != 1:
            raise ValueError(
                f"The batch size is expected to be 1 rather than {r.shape[0]} when using `cu_seqlens`. "
                f"Please flatten variable-length inputs before processing.",
            )
        if initial_state is not None and initial_state.shape[0] != len(cu_seqlens) - 1:
            raise ValueError(
                f"The number of initial states is expected to be equal to the number of input sequences, "
                f"i.e., {len(cu_seqlens) - 1} rather than {initial_state.shape[0]}.",
            )
    if r.shape != k.shape or k.shape[:3] != v.shape[:3]:
        raise ValueError("Expected r and k to have the same shape and v to match their batch, time and head dimensions.")
    if scale is None:
        scale = r.shape[-1] ** -0.5
    return ChunkRWKV6FunctionNPU.apply(
        r, k, v, w, u, scale, initial_state, output_final_state,
        cu_seqlens, cu_seqlens_cpu, 64 if chunk_size is None else chunk_size,
    )
