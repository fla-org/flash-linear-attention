# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

# Copyright © 2026 Huawei Technologies Co., Ltd.
# Based on flash-linear-attention: https://github.com/fla-org/flash-linear-attention
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This file contains code copied from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li

"""Un-gated linear-attention chunk state scan for Ascend NPU.

Packed sequences reuse the dense state scan with independent initial states.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from fla.ops.common.backends.triton_ascend.chunk_h import chunk_fwd_h_npu, chunk_fwd_h_verifier
from fla.ops.utils.index import ensure_cu_seqlens_cpu, prepare_chunk_offsets
from fla.utils import TRITON_ABOVE_3_4_0
from fla.utils.ascend_ub_manager import launch_grid_chunked

from .chunk_h_ascend import chunk_state_scan
from .utils import normalize_chunk_size, zero_acc

# Keep the same conservative tile sizes as the validated FLA Ascend backend.
_BK = 64
_BV = 64


def _chunk_h_tile_size(K: int, V: int) -> tuple[int, int]:
    if K > 128 or V > 128:
        return 32, 32
    return _BK, _BV


@triton.jit(do_not_specialize=['T', 'K_OFFSET', 'V_OFFSET', 'NHT_OFFSET'])
def chunk_fwd_kernel_h_contrib(
    k,
    v,
    contribution,
    T,
    K_OFFSET,
    V_OFFSET,
    NHT_OFFSET,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    EVEN_T: tl.constexpr,
    SHIFT_TAIL: tl.constexpr,
):
    i_k = tl.program_id(0).to(tl.int64) + K_OFFSET
    i_v = tl.program_id(1).to(tl.int64) + V_OFFSET
    NT = tl.cdiv(T, BT)
    i_nt = tl.program_id(2).to(tl.int64) + NHT_OFFSET
    i_t = i_nt % NT
    i_nh = i_nt // NT
    i_n = i_nh // H
    i_h = i_nh % H
    bos = i_n * T

    o_k = i_k * BK + tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    # Clamped index variants.  Everything that is masked off still has to form a
    # valid address: the Ascend backend issues the transfer for the whole tile
    # and the masked lanes are folded with `other=0.0` afterwards, so pointing
    # them past the end of the tensor leaks out-of-range data into the
    # accumulator (seen as NaN in the fp16 final state for T < BT).
    o_k_s = o_k if K % BK == 0 else tl.minimum(o_k, K - 1)
    o_v_s = o_v if V % BV == 0 else tl.minimum(o_v, V - 1)

    if SHIFT_TAIL:
        # keep the last transfer in bounds without clamping individual row addresses
        start = i_t * BT
        o_t_s = tl.minimum(start, T - BT) + tl.arange(0, BT)
        m_t = o_t_s < T
    else:
        o_t = i_t * BT + tl.arange(0, BT)
        m_t = o_t < T
        o_t_s = o_t if EVEN_T else tl.minimum(o_t, T - 1)
    p_k = (
        k
        + (bos * H + i_h) * K
        + o_k_s[:, None].to(tl.int64)
        + o_t_s[None, :].to(tl.int64) * (H * K)
    )
    p_v = (
        v + (bos * H + i_h) * V + o_t_s[:, None].to(tl.int64) * (H * V) + o_v_s[None, :]
    )
    b_k = tl.load(
        p_k,
        mask=(o_k[:, None] < K) & m_t[None, :],
        other=0.0,
    ).to(tl.float32)
    b_v = tl.load(
        p_v,
        mask=m_t[:, None] & (o_v[None, :] < V),
        other=0.0,
    ).to(tl.float32)
    if SHIFT_TAIL:
        # Triton-Ascend 3.2 can drop valid FP32 rows when a prefix is masked in tl.load
        valid = o_t_s >= start
        b_k = tl.where(valid[None, :], b_k, 0.)
        b_v = tl.where(valid[:, None], b_v, 0.)
    b_h = zero_acc(BK, BV)
    b_h = tl.dot(b_k, b_v, b_h)

    p_c = (
        contribution
        + ((i_n * NT + i_t) * H + i_h) * K * V
        + o_k_s[:, None].to(tl.int64) * V
        + o_v_s[None, :]
    )
    tl.store(p_c, b_h, mask=(o_k[:, None] < K) & (o_v[None, :] < V))


def chunk_fwd_h(
    k: torch.Tensor,
    v: torch.Tensor,
    h0: torch.Tensor | None = None,
    output_final_state: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    states_in_fp32: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute per-chunk start states for un-gated linear attention.

    Args:
        k: keys of shape ``[B, T, H, K]``.
        v: values of shape ``[B, T, H, V]``.
        h0: optional initial state ``[N, H, K, V]``.
        output_final_state: whether to return the final state.
        cu_seqlens: cumulative sequence lengths for packed varlen input
            (``B`` must be 1 when provided).
        chunk_size: chunk length used for the scan and for the consumer
            ``chunk_fwd_o``.
        states_in_fp32: allocate ``h``/``ht`` in fp32 instead of ``k.dtype``.

    Returns:
        ``h`` of shape ``[B, NT, H, K, V]`` where ``NT = cdiv(T, chunk_size)``,
        and optional final state of shape ``[N, H, K, V]``.
    """
    k = k.contiguous()
    v = v.contiguous()
    if h0 is not None:
        h0 = h0.contiguous()
    B, T, H, K = k.shape
    BT = normalize_chunk_size(chunk_size)

    # Triton-Ascend 3.2 cannot lower the dynamic loop in the shared state scan.
    if TRITON_ABOVE_3_4_0 and 0 < T <= 16 * BT and chunk_fwd_h_verifier(k, v)[0]:
        return chunk_fwd_h_npu(
            k=k,
            v=v,
            h0=h0,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            chunk_size=BT,
            states_in_fp32=states_in_fp32,
        )

    offsets = None
    if cu_seqlens is not None:
        assert B == 1, "packed varlen chunk_fwd_h expects B=1"
        bounds = cu_seqlens.cpu() if TRITON_ABOVE_3_4_0 else ensure_cu_seqlens_cpu(cu_seqlens)
        offsets = prepare_chunk_offsets(bounds, BT)

    if not TRITON_ABOVE_3_4_0:
        result = chunk_state_scan(k, v, h0, output_final_state, cu_seqlens, offsets, BT, states_in_fp32)
        if result is not None:
            return result

    if cu_seqlens is not None:
        offsets = offsets.tolist()
        boundaries = bounds.tolist()
        N = len(cu_seqlens) - 1
        NS = offsets[-1]
        state_dtype = torch.float32 if states_in_fp32 else k.dtype
        h = k.new_zeros(B, NS, H, K, v.shape[-1], dtype=state_dtype)
        ht = (
            k.new_zeros(N, H, K, v.shape[-1], dtype=torch.float32)
            if output_final_state
            else None
        )
        for i_n in range(N):
            bos, eos = boundaries[i_n:i_n + 2]
            boh = offsets[i_n]
            n_i = offsets[i_n + 1] - boh
            if eos <= bos or n_i <= 0:
                if ht is not None and h0 is not None:
                    ht[i_n].copy_(h0[i_n])
                continue
            i_n_end = i_n + 1
            boh_end = boh + n_i
            h_i, ht_i = chunk_fwd_h(
                k=k[:, bos:eos],
                v=v[:, bos:eos],
                h0=None if h0 is None else h0[i_n:i_n_end],
                output_final_state=output_final_state,
                cu_seqlens=None,
                chunk_size=chunk_size,
                states_in_fp32=states_in_fp32,
            )
            h[:, boh:boh_end] = h_i
            if ht is not None:
                ht[i_n].copy_(ht_i[0])
        return h, ht

    N = B
    if T == 0:
        state_dtype = torch.float32 if states_in_fp32 else k.dtype
        h = k.new_zeros(B, 0, H, K, v.shape[-1], dtype=state_dtype)
        ht = None
        if output_final_state:
            ht = (
                h0.detach()
                .to(torch.float32)
                .clone(memory_format=torch.contiguous_format)
                if h0 is not None
                else k.new_zeros(B, H, K, v.shape[-1], dtype=torch.float32)
            )
        return h, ht

    NT = triton.cdiv(T, BT)
    state_dtype = torch.float32 if states_in_fp32 else k.dtype
    contribution = torch.empty(
        B, NT, H, K, v.shape[-1], device=k.device, dtype=torch.float32
    )

    BK, BV = _chunk_h_tile_size(K, v.shape[-1])
    grid = (triton.cdiv(K, BK), triton.cdiv(v.shape[-1], BV), N * H * NT)
    launch_grid_chunked(
        chunk_fwd_kernel_h_contrib,
        grid,
        offset_keys=('K_OFFSET', 'V_OFFSET', 'NHT_OFFSET'),
        kernel_kwargs=dict(
            k=k,
            v=v,
            contribution=contribution,
            T=T,
            H=H,
            K=K,
            V=v.shape[-1],
            BT=BT,
            BK=BK,
            BV=BV,
            EVEN_T=T % BT == 0,
            SHIFT_TAIL=not TRITON_ABOVE_3_4_0 and T >= BT and T % BT != 0,
        ),
        compile_kwargs=dict(multibuffer=False, enable_auto_bind_sub_block=False),
    )

    cumulative = torch.cumsum(contribution, dim=1)
    h = cumulative - contribution
    final_state = cumulative[:, -1]
    if h0 is not None:
        h0_fp32 = h0.detach().to(torch.float32)
        h = h + h0_fp32[:, None]
        final_state = final_state + h0_fp32
    h = h.to(state_dtype)
    return h, final_state if output_final_state else None
