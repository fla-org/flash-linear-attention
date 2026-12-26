# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Triadic GDN fused recurrent adapted for triton-ascend on Ascend NPU.

The base kernel keeps the state as one ``[BE, BK, BV]`` block, which maps well onto
GPU registers but costs 3-4 live state-sized buffers per step on the NPU UB and is
rejected by bishengir whenever the block reaches 16K fp32 values. This variant keeps
``E`` separate ``[BK, BV]`` tiles (the layout the chunk kernels already use), loads
the per-slice scalars individually, and accumulates the delta-rule correction over
``E`` explicitly, and the scalar decay factors out of the reductions so no decayed
copy of the state is ever materialized. The loop pipeline must stay disabled: with
``num_stages > 1`` bishengir multi-buffers the loop-carried tiles past the UB budget.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from fla.backends import TritonAscendBackend, register
from fla.ops.triadic_gdn.fused_recurrent import fused_recurrent_triadic_gdn_fwd
from fla.ops.utils.op import exp
from fla.utils.ascend_ub_manager import compute_row_tile_block_size

# includes the rebuilt state tuple carried across the time loop plus the per-slice
# temporaries, calibrated at BE*BK=4096 (2.09x measured) with the pipeline disabled.
TRIADIC_MEM_MULT = 2.2
SAFETY_MARGIN = 0.80


def get_recurrent_bv(E: int, K: int, V: int) -> int:
    bk_be = triton.next_power_of_2(E) * triton.next_power_of_2(K)
    return compute_row_tile_block_size(
        bk_be,
        V,
        TRIADIC_MEM_MULT,
        tiling_row=False,
        safety_margin=SAFETY_MARGIN,
        dtype_size=4,
        fallback=8,
        min_block=4,
        max_block=min(32, triton.next_power_of_2(V)),
    )


@triton.heuristics({
    'USE_INITIAL_STATE': lambda args: args['h0'] is not None,
    'STORE_FINAL_STATE': lambda args: args['ht'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.jit(do_not_specialize=['T'])
def fused_recurrent_triadic_gdn_fwd_kernel_npu(
    q,
    k,
    v,
    k2,
    q2,
    g,
    beta,
    o,
    h0,
    ht,
    cu_seqlens,
    scale,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    E: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    NV = tl.cdiv(V, BV)
    i_v, i_nh = pid % NV, pid // NV
    i_n, i_h = i_nh // H, i_nh % H

    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_n * T, i_n * T + T
    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)

    p_q = q + (bos * H + i_h) * K + o_k
    p_k = k + (bos * H + i_h) * K + o_k
    p_v = v + (bos * H + i_h) * V + o_v
    p_k2 = k2 + (bos * H + i_h) * E
    p_q2 = q2 + (bos * H + i_h) * E
    p_g = g + (bos * H + i_h) * E
    p_beta = beta + bos * H + i_h
    p_o = o + (bos * H + i_h) * V + o_v

    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_k[:, None] & mask_v[None, :]

    # one [BK, BV] state tile per slice
    b_hs = ()
    for i_e in tl.static_range(E):
        if USE_INITIAL_STATE:
            b_s = tl.load(
                h0 + (i_nh * E + i_e) * K*V + o_k[:, None] * V + o_v[None, :],
                mask=mask_h, other=0,
            ).to(tl.float32)
        else:
            b_s = tl.zeros([BK, BV], dtype=tl.float32)
        b_hs = b_hs + (b_s,)

    for _ in range(T):
        b_q = tl.load(p_q, mask=mask_k, other=0).to(tl.float32) * scale
        b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
        b_v = tl.load(p_v, mask=mask_v, other=0).to(tl.float32)
        b_beta = tl.load(p_beta).to(tl.float32)

        # the decay exp(g_e) is a scalar, so it factors out of the reduction: the
        # correction needs no decayed copy of any slice, and decay folds into the
        # rank-one update below, leaving a single rebuilt state tuple per step
        b_dv = tl.zeros([BV], dtype=tl.float32)
        for i_e in tl.static_range(E):
            b_ge = tl.load(p_g + i_e).to(tl.float32)
            b_k2e = tl.load(p_k2 + i_e).to(tl.float32)
            b_dv += exp(b_ge) * tl.sum(b_hs[i_e] * (b_k2e * b_k)[:, None], 0)
        b_v = b_beta * (b_v - b_dv)

        # fused decay + rank-one update, and output from the updated slices
        b_o = tl.zeros([BV], dtype=tl.float32)
        b_us = ()
        for i_e in tl.static_range(E):
            b_ge = tl.load(p_g + i_e).to(tl.float32)
            b_k2e = tl.load(p_k2 + i_e).to(tl.float32)
            b_q2e = tl.load(p_q2 + i_e).to(tl.float32)
            b_s = b_hs[i_e] * exp(b_ge) + (b_k2e * b_k)[:, None] * b_v[None, :]
            b_us = b_us + (b_s,)
            b_o += tl.sum(b_s * (b_q2e * b_q)[:, None], 0)
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)
        b_hs = b_us

        p_q += H*K
        p_k += H*K
        p_v += H*V
        p_k2 += H*E
        p_q2 += H*E
        p_g += H*E
        p_beta += H
        p_o += H*V

    if STORE_FINAL_STATE:
        for i_e in tl.static_range(E):
            tl.store(
                ht + (i_nh * E + i_e) * K*V + o_k[:, None] * V + o_v[None, :],
                b_hs[i_e].to(ht.dtype.element_ty), mask=mask_h,
            )


@register(fused_recurrent_triadic_gdn_fwd, backend=TritonAscendBackend)
def fused_recurrent_triadic_gdn_fwd_npu(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k2: torch.Tensor,
    q2: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    B, T, H, K, V, E = *k.shape, v.shape[-1], k2.shape[-1]
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    BE = triton.next_power_of_2(E)
    BK = triton.next_power_of_2(K)
    BV = get_recurrent_bv(E, K, V)
    NV = triton.cdiv(V, BV)

    o = torch.empty_like(v)
    final_state = q.new_empty(N, H, E, K, V, dtype=torch.float32) if output_final_state else None

    grid = (NV * N * H,)
    fused_recurrent_triadic_gdn_fwd_kernel_npu[grid](
        q=q,
        k=k,
        v=v,
        k2=k2,
        q2=q2,
        g=g,
        beta=beta,
        o=o,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        scale=scale,
        T=T,
        H=H,
        K=K,
        V=V,
        E=E,
        BK=BK,
        BV=BV,
        num_warps=min(8, max(4, BE * BK * BV // 4096)),
        # the pipelined loop multi-buffers the loop-carried tiles past the NPU UB budget
        num_stages=1,
    )
    return o, final_state
