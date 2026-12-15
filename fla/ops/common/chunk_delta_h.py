# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
import triton
import triton.language as tl

from fla.backends import dispatch
from fla.ops.utils import prepare_chunk_indices, prepare_chunk_offsets
from fla.ops.utils.cache import fla_cache_autotune
from fla.ops.utils.chunk_state import compact_chunk_state_gradient_index, compact_chunk_state_index
from fla.ops.utils.graph import get_static_buffer
from fla.ops.utils.op import exp2
from fla.utils import (
    IS_INTEL,
    IS_NVIDIA_BLACKWELL,
    IS_NVIDIA_HOPPER,
    TRITON_ABOVE_3_8_0,
    autotune_cache_kwargs,
    check_shared_mem,
)

NUM_WARPS = [2, 4] if IS_NVIDIA_HOPPER else [2, 4, 8, 16]

# Triton < 3.8 has a Blackwell tl.dot recurrence race in fwd_h (#945, triton#10590).
# Intel includes 16 warps in addition to the [2, 4, 8] non-Blackwell config space.
if IS_NVIDIA_BLACKWELL and not TRITON_ABOVE_3_8_0:
    GATED_DELTA_RULE_FWD_H_NUM_WARPS = [2]
elif IS_INTEL:
    GATED_DELTA_RULE_FWD_H_NUM_WARPS = [2, 4, 8, 16]
else:
    GATED_DELTA_RULE_FWD_H_NUM_WARPS = [2, 4, 8]


def _prune_fwd_h_configs(configs, named_args, **kwargs):
    args = {**named_args, **kwargs}
    max_bv = max(16, triton.next_power_of_2(args['V']))
    return [config for config in configs if config.kwargs['BV'] <= max_bv]


@triton.heuristics({
    'USE_G': lambda args: args['g'] is not None,
    'USE_GK': lambda args: args['gk'] is not None,
    'USE_INITIAL_STATE': lambda args: args['h0'] is not None,
    'STORE_FINAL_STATE': lambda args: args['ht'] is not None,
    'SAVE_NEW_VALUE': lambda args: args['v_new'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({'BV': BV}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in GATED_DELTA_RULE_FWD_H_NUM_WARPS
        for num_stages in ([2, 3, 4] if check_shared_mem('ampere') else [2, 1])
        for BV in ([16, 32, 64] if check_shared_mem('ada') else [16, 32])
    ],
    key=['H', 'HV', 'K', 'V', 'BT', 'USE_G', 'USE_GK', 'STATE_V_FIRST'],
    prune_configs_by={'early_config_prune': _prune_fwd_h_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_gated_delta_rule_fwd_kernel_h_blockdim64(
    k,
    v,
    w,
    v_new,
    g,
    gk,
    h,
    h0,
    ht,
    cu_seqlens,
    chunk_offsets,
    first_chunks,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    SAVE_NEW_VALUE: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_FIRST_INITIAL_STATE: tl.constexpr = False,
    COMPACT_H: tl.constexpr = False,
    H_CHUNKS: tl.constexpr = 0,
    COMPACT_FIRST_CHUNK: tl.constexpr = False,
):
    pid = tl.program_id(0).to(tl.int64)
    NV = tl.cdiv(V, BV)
    i_v, i_nh = pid % NV, (pid // NV).to(tl.int64)
    i_n, i_h = i_nh // HV, i_nh % HV
    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        NT = tl.cdiv(T, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int64)
    else:
        bos, eos = i_n * T, i_n * T + T
        NT = tl.cdiv(T, BT)
        boh = i_n * NT

    # [64, BV] accumulators; STATE_V_FIRST only flips HBM state layout to [V, K] at load/store boundaries
    b_h1 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 64:
        b_h2 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 128:
        b_h3 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 192:
        b_h4 = tl.zeros([64, BV], dtype=tl.float32)

    # calculate offset
    if COMPACT_H:
        h += i_h.to(tl.int64) * K*V
    else:
        h += (boh * HV + i_h).to(tl.int64) * K*V
    v += (bos * HV + i_h).to(tl.int64) * V
    k += (bos * H + i_h // (HV // H)).to(tl.int64) * K
    w += (bos * HV + i_h).to(tl.int64) * K
    if SAVE_NEW_VALUE:
        v_new += (bos * HV + i_h).to(tl.int64) * V
    if USE_G:
        g += (bos * HV + i_h).to(tl.int64)
    if USE_GK:
        gk += (bos * HV + i_h).to(tl.int64) * K

    if USE_INITIAL_STATE:
        if USE_FIRST_INITIAL_STATE:
            h0 = h0 + i_h * K*V
        else:
            h0 = h0 + i_nh * K*V
    if STORE_FINAL_STATE:
        ht = ht + i_nh * K*V

    # load initial state
    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    o_k1 = tl.arange(0, 64)
    m_k1 = o_k1 < K
    o_k2 = 64 + o_k1
    m_k2 = o_k2 < K
    o_k3 = 128 + o_k1
    m_k3 = o_k3 < K
    o_k4 = 192 + o_k1
    m_k4 = o_k4 < K
    if USE_INITIAL_STATE:
        if STATE_V_FIRST:
            p_h0_1 = h0 + o_v[:, None] * K + o_k1[None, :]
            m_h0_1 = m_v[:, None] & m_k1[None, :]
            if USE_FIRST_INITIAL_STATE:
                m_h0_1 = m_h0_1 & (i_n == 0)
            b_h1 += tl.trans(tl.load(p_h0_1, mask=m_h0_1, other=0.0)).to(tl.float32)
        else:
            p_h0_1 = h0 + o_k1[:, None] * V + o_v[None, :]
            m_h0_1 = m_k1[:, None] & m_v[None, :]
            if USE_FIRST_INITIAL_STATE:
                m_h0_1 = m_h0_1 & (i_n == 0)
            b_h1 += tl.load(p_h0_1, mask=m_h0_1, other=0.0).to(tl.float32)
        if K > 64:
            if STATE_V_FIRST:
                p_h0_2 = h0 + o_v[:, None] * K + o_k2[None, :]
                m_h0_2 = m_v[:, None] & m_k2[None, :]
                if USE_FIRST_INITIAL_STATE:
                    m_h0_2 = m_h0_2 & (i_n == 0)
                b_h2 += tl.trans(tl.load(p_h0_2, mask=m_h0_2, other=0.0)).to(tl.float32)
            else:
                p_h0_2 = h0 + o_k2[:, None] * V + o_v[None, :]
                m_h0_2 = m_k2[:, None] & m_v[None, :]
                if USE_FIRST_INITIAL_STATE:
                    m_h0_2 = m_h0_2 & (i_n == 0)
                b_h2 += tl.load(p_h0_2, mask=m_h0_2, other=0.0).to(tl.float32)
        if K > 128:
            if STATE_V_FIRST:
                p_h0_3 = h0 + o_v[:, None] * K + o_k3[None, :]
                m_h0_3 = m_v[:, None] & m_k3[None, :]
                if USE_FIRST_INITIAL_STATE:
                    m_h0_3 = m_h0_3 & (i_n == 0)
                b_h3 += tl.trans(tl.load(p_h0_3, mask=m_h0_3, other=0.0)).to(tl.float32)
            else:
                p_h0_3 = h0 + o_k3[:, None] * V + o_v[None, :]
                m_h0_3 = m_k3[:, None] & m_v[None, :]
                if USE_FIRST_INITIAL_STATE:
                    m_h0_3 = m_h0_3 & (i_n == 0)
                b_h3 += tl.load(p_h0_3, mask=m_h0_3, other=0.0).to(tl.float32)
        if K > 192:
            if STATE_V_FIRST:
                p_h0_4 = h0 + o_v[:, None] * K + o_k4[None, :]
                m_h0_4 = m_v[:, None] & m_k4[None, :]
                if USE_FIRST_INITIAL_STATE:
                    m_h0_4 = m_h0_4 & (i_n == 0)
                b_h4 += tl.trans(tl.load(p_h0_4, mask=m_h0_4, other=0.0)).to(tl.float32)
            else:
                p_h0_4 = h0 + o_k4[:, None] * V + o_v[None, :]
                m_h0_4 = m_k4[:, None] & m_v[None, :]
                if USE_FIRST_INITIAL_STATE:
                    m_h0_4 = m_h0_4 & (i_n == 0)
                b_h4 += tl.load(p_h0_4, mask=m_h0_4, other=0.0).to(tl.float32)

    # main recurrence
    for i_t in range(NT):
        i_t_int64 = i_t.to(tl.int64)
        o_t = i_t_int64 * BT + tl.arange(0, BT)
        store_h = True
        if COMPACT_H:
            if COMPACT_FIRST_CHUNK:
                # a subsequence that starts inside its document stores that first chunk as well
                i_t_int64 = bos.to(tl.int64) // BT + i_t_int64 - 1
                store_h = (i_t > 0) | (tl.load(first_chunks + i_n) != 0)
            else:
                i_t_int64 = compact_chunk_state_index(bos, i_t, i_n, H_CHUNKS, BT, USE_INITIAL_STATE)
                store_h = i_t_int64 >= 0
            i_t_int64 = tl.maximum(i_t_int64, 0)
        m_t = o_t < T
        if STATE_V_FIRST:
            p_h1 = h + i_t_int64 * HV*K*V + o_v[:, None] * K + o_k1[None, :]
            m_h1 = m_v[:, None] & m_k1[None, :]
            tl.store(p_h1, tl.trans(b_h1.to(p_h1.dtype.element_ty)), mask=m_h1 & store_h)
        else:
            p_h1 = h + i_t_int64 * HV*K*V + o_k1[:, None] * V + o_v[None, :]
            m_h1 = m_k1[:, None] & m_v[None, :]
            tl.store(p_h1, b_h1.to(p_h1.dtype.element_ty), mask=m_h1 & store_h)
        if K > 64:
            if STATE_V_FIRST:
                p_h2 = h + i_t_int64 * HV*K*V + o_v[:, None] * K + o_k2[None, :]
                m_h2 = m_v[:, None] & m_k2[None, :]
                tl.store(p_h2, tl.trans(b_h2.to(p_h2.dtype.element_ty)), mask=m_h2 & store_h)
            else:
                p_h2 = h + i_t_int64 * HV*K*V + o_k2[:, None] * V + o_v[None, :]
                m_h2 = m_k2[:, None] & m_v[None, :]
                tl.store(p_h2, b_h2.to(p_h2.dtype.element_ty), mask=m_h2 & store_h)
        if K > 128:
            if STATE_V_FIRST:
                p_h3 = h + i_t_int64 * HV*K*V + o_v[:, None] * K + o_k3[None, :]
                m_h3 = m_v[:, None] & m_k3[None, :]
                tl.store(p_h3, tl.trans(b_h3.to(p_h3.dtype.element_ty)), mask=m_h3 & store_h)
            else:
                p_h3 = h + i_t_int64 * HV*K*V + o_k3[:, None] * V + o_v[None, :]
                m_h3 = m_k3[:, None] & m_v[None, :]
                tl.store(p_h3, b_h3.to(p_h3.dtype.element_ty), mask=m_h3 & store_h)
        if K > 192:
            if STATE_V_FIRST:
                p_h4 = h + i_t_int64 * HV*K*V + o_v[:, None] * K + o_k4[None, :]
                m_h4 = m_v[:, None] & m_k4[None, :]
                tl.store(p_h4, tl.trans(b_h4.to(p_h4.dtype.element_ty)), mask=m_h4 & store_h)
            else:
                p_h4 = h + i_t_int64 * HV*K*V + o_k4[:, None] * V + o_v[None, :]
                m_h4 = m_k4[:, None] & m_v[None, :]
                tl.store(p_h4, b_h4.to(p_h4.dtype.element_ty), mask=m_h4 & store_h)

        p_w = w + o_t[:, None] * (HV*K) + o_k1[None, :]
        b_w = tl.load(p_w, mask=m_t[:, None] & m_k1[None, :], other=0.0)
        b_v = tl.dot(b_w, b_h1.to(b_w.dtype))
        if K > 64:
            p_w = w + o_t[:, None] * (HV*K) + o_k2[None, :]
            b_w = tl.load(p_w, mask=m_t[:, None] & m_k2[None, :], other=0.0)
            b_v = tl.dot(b_w, b_h2.to(b_w.dtype), b_v)
        if K > 128:
            p_w = w + o_t[:, None] * (HV*K) + o_k3[None, :]
            b_w = tl.load(p_w, mask=m_t[:, None] & m_k3[None, :], other=0.0)
            b_v = tl.dot(b_w, b_h3.to(b_w.dtype), b_v)
        if K > 192:
            p_w = w + o_t[:, None] * (HV*K) + o_k4[None, :]
            b_w = tl.load(p_w, mask=m_t[:, None] & m_k4[None, :], other=0.0)
            b_v = tl.dot(b_w, b_h4.to(b_w.dtype), b_v)
        p_v = v + o_t[:, None] * (HV*V) + o_v[None, :]
        b_v = tl.load(p_v, mask=m_t[:, None] & m_v[None, :], other=0.0) - b_v

        if SAVE_NEW_VALUE:
            p_v = v_new + o_t[:, None] * (HV*V) + o_v[None, :]
            tl.store(p_v, b_v.to(p_v.dtype.element_ty), mask=m_t[:, None] & m_v[None, :])

        last_idx = min((i_t + 1) * BT, T) - 1
        if USE_G:
            b_g_last = tl.load(g + last_idx.to(tl.int64) * HV).to(tl.float32)
            p_g = g + o_t * HV
            b_g = tl.load(p_g, mask=m_t, other=0.0).to(tl.float32)
            b_v = b_v * tl.where(m_t, exp2(b_g_last - b_g), 0)[:, None]
            b_g_last = exp2(b_g_last)
        if USE_GK:
            p_gk_last = gk + last_idx.to(tl.int64) * HV * K
        b_v = b_v.to(k.dtype.element_ty)

        # Interleave per-slice state decay with k loads so gate scaling overlaps key fetch latency
        p_k = k + o_k1[:, None] + o_t[None, :] * (H*K)
        b_k = tl.load(p_k, mask=m_k1[:, None] & m_t[None, :], other=0.0)
        if USE_G:
            b_h1 *= b_g_last
        if USE_GK:
            b_gk_last1 = tl.load(p_gk_last + o_k1, mask=m_k1, other=0.).to(tl.float32)
            b_h1 *= exp2(b_gk_last1)[:, None]
        b_h1 = tl.dot(b_k, b_v, b_h1)
        if K > 64:
            p_k = k + o_k2[:, None] + o_t[None, :] * (H*K)
            b_k = tl.load(p_k, mask=m_k2[:, None] & m_t[None, :], other=0.0)
            if USE_G:
                b_h2 *= b_g_last
            if USE_GK:
                b_gk_last2 = tl.load(p_gk_last + o_k2, mask=m_k2, other=0.).to(tl.float32)
                b_h2 *= exp2(b_gk_last2)[:, None]
            b_h2 = tl.dot(b_k, b_v, b_h2)
        if K > 128:
            p_k = k + o_k3[:, None] + o_t[None, :] * (H*K)
            b_k = tl.load(p_k, mask=m_k3[:, None] & m_t[None, :], other=0.0)
            if USE_G:
                b_h3 *= b_g_last
            if USE_GK:
                b_gk_last3 = tl.load(p_gk_last + o_k3, mask=m_k3, other=0.).to(tl.float32)
                b_h3 *= exp2(b_gk_last3)[:, None]
            b_h3 = tl.dot(b_k, b_v, b_h3)
        if K > 192:
            p_k = k + o_k4[:, None] + o_t[None, :] * (H*K)
            b_k = tl.load(p_k, mask=m_k4[:, None] & m_t[None, :], other=0.0)
            if USE_G:
                b_h4 *= b_g_last
            if USE_GK:
                b_gk_last4 = tl.load(p_gk_last + o_k4, mask=m_k4, other=0.).to(tl.float32)
                b_h4 *= exp2(b_gk_last4)[:, None]
            b_h4 = tl.dot(b_k, b_v, b_h4)

    if STORE_FINAL_STATE:
        if STATE_V_FIRST:
            p_ht = ht + o_v[:, None] * K + o_k1[None, :]
            m_ht = m_v[:, None] & m_k1[None, :]
            tl.store(p_ht, tl.trans(b_h1.to(p_ht.dtype.element_ty)), mask=m_ht)
        else:
            p_ht = ht + o_k1[:, None] * V + o_v[None, :]
            m_ht = m_k1[:, None] & m_v[None, :]
            tl.store(p_ht, b_h1.to(p_ht.dtype.element_ty), mask=m_ht)
        if K > 64:
            if STATE_V_FIRST:
                p_ht = ht + o_v[:, None] * K + o_k2[None, :]
                m_ht = m_v[:, None] & m_k2[None, :]
                tl.store(p_ht, tl.trans(b_h2.to(p_ht.dtype.element_ty)), mask=m_ht)
            else:
                p_ht = ht + o_k2[:, None] * V + o_v[None, :]
                m_ht = m_k2[:, None] & m_v[None, :]
                tl.store(p_ht, b_h2.to(p_ht.dtype.element_ty), mask=m_ht)
        if K > 128:
            if STATE_V_FIRST:
                p_ht = ht + o_v[:, None] * K + o_k3[None, :]
                m_ht = m_v[:, None] & m_k3[None, :]
                tl.store(p_ht, tl.trans(b_h3.to(p_ht.dtype.element_ty)), mask=m_ht)
            else:
                p_ht = ht + o_k3[:, None] * V + o_v[None, :]
                m_ht = m_k3[:, None] & m_v[None, :]
                tl.store(p_ht, b_h3.to(p_ht.dtype.element_ty), mask=m_ht)
        if K > 192:
            if STATE_V_FIRST:
                p_ht = ht + o_v[:, None] * K + o_k4[None, :]
                m_ht = m_v[:, None] & m_k4[None, :]
                tl.store(p_ht, tl.trans(b_h4.to(p_ht.dtype.element_ty)), mask=m_ht)
            else:
                p_ht = ht + o_k4[:, None] * V + o_v[None, :]
                m_ht = m_k4[:, None] & m_v[None, :]
                tl.store(p_ht, b_h4.to(p_ht.dtype.element_ty), mask=m_ht)


def _prune_bwd_dhu_configs(configs, named_args, **kwargs):
    args = {**named_args, **kwargs}
    # pipelining the loads of more than two fp32 key tiles exceeds Ampere's shared memory
    single_stage = not check_shared_mem('ampere') or (
        args['K'] > 128 and args['q'].dtype == torch.float32 and not check_shared_mem('hopper')
    )
    configs = [config for config in configs if (config.num_stages == 1) == single_stage]
    if IS_NVIDIA_BLACKWELL and args['K'] > 128:
        # exclude BV=64 with 4 warps and >=2 stages (hits ptxas-blackwell C7600 255-register limit)
        configs = [
            config for config in configs
            if not (config.kwargs['BV'] == 64 and config.num_warps == 4 and config.num_stages >= 2)
        ]
    return configs


@triton.heuristics({
    'USE_G': lambda args: args['g'] is not None,
    'USE_GK': lambda args: args['gk'] is not None,
    'USE_INITIAL_STATE': lambda args: args['dh0'] is not None,
    'USE_FINAL_STATE_GRADIENT': lambda args: args['dht'] is not None,
    'USE_LAST_FINAL_STATE_GRADIENT': lambda args: args['last_sequence_idx'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({'BV': BV}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [2, 4, 8]
        for num_stages in ([2, 3, 1] if check_shared_mem('ampere') else [1])
        for BV in ([32, 64] if check_shared_mem('ada') else [32])
    ],
    key=['H', 'HV', 'K', 'V', 'BT', 'USE_G', 'USE_GK', 'STATE_V_FIRST'],
    prune_configs_by={'early_config_prune': _prune_bwd_dhu_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64(
    q,
    k,
    w,
    g,
    gk,
    dht,
    dh0,
    do,
    dh,
    dv,
    dv2,
    cu_seqlens,
    chunk_offsets,
    last_sequence_idx,
    scale,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    USE_FINAL_STATE_GRADIENT: tl.constexpr,
    USE_LAST_FINAL_STATE_GRADIENT: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_FIRST_INITIAL_STATE: tl.constexpr = False,
    COMPACT_DH: tl.constexpr = False,
):
    pid = tl.program_id(0).to(tl.int64)
    NV = tl.cdiv(V, BV)
    i_v, i_nh = pid % NV, (pid // NV).to(tl.int64)
    i_n, i_h = i_nh // HV, i_nh % HV
    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        NT = tl.cdiv(T, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int64)
    else:
        bos, eos = i_n * T, i_n * T + T
        NT = tl.cdiv(T, BT)
        boh = i_n * NT

    # [64, BV] accumulators; STATE_V_FIRST only flips HBM state layout to [V, K] at load/store boundaries
    b_dh1 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 64:
        b_dh2 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 128:
        b_dh3 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 192:
        b_dh4 = tl.zeros([64, BV], dtype=tl.float32)

    # calculate offset
    q += (bos * H + i_h // (HV // H)).to(tl.int64) * K
    k += (bos * H + i_h // (HV // H)).to(tl.int64) * K
    w += (bos * HV + i_h).to(tl.int64) * K
    do += (bos * HV + i_h).to(tl.int64) * V
    dv += (bos * HV + i_h).to(tl.int64) * V
    dv2 += (bos * HV + i_h).to(tl.int64) * V
    if COMPACT_DH:
        dh += i_h.to(tl.int64) * K*V
    else:
        dh += (boh * HV + i_h).to(tl.int64) * K*V
    if USE_GK:
        gk += (bos * HV + i_h).to(tl.int64) * K

    if USE_INITIAL_STATE:
        if USE_FIRST_INITIAL_STATE:
            dh0 += i_h * K*V
        else:
            dh0 += i_nh * K*V
    if USE_FINAL_STATE_GRADIENT:
        if USE_LAST_FINAL_STATE_GRADIENT:
            dht += i_h * K*V
            read_dht = i_n == tl.load(last_sequence_idx)
        else:
            dht += i_nh * K*V
            read_dht = True

    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    o_k1 = tl.arange(0, 64)
    m_k1 = o_k1 < K
    o_k2 = 64 + o_k1
    m_k2 = o_k2 < K
    o_k3 = 128 + o_k1
    m_k3 = o_k3 < K
    o_k4 = 192 + o_k1
    m_k4 = o_k4 < K
    if USE_FINAL_STATE_GRADIENT:
        if STATE_V_FIRST:
            p_dht1 = dht + o_v[:, None] * K + o_k1[None, :]
            m_dht1 = m_v[:, None] & m_k1[None, :]
            b_dh1 += tl.trans(tl.load(p_dht1, mask=m_dht1 & read_dht, other=0.0)).to(tl.float32)
        else:
            p_dht1 = dht + o_k1[:, None] * V + o_v[None, :]
            m_dht1 = m_k1[:, None] & m_v[None, :]
            b_dh1 += tl.load(p_dht1, mask=m_dht1 & read_dht, other=0.0).to(tl.float32)
        if K > 64:
            if STATE_V_FIRST:
                p_dht2 = dht + o_v[:, None] * K + o_k2[None, :]
                m_dht2 = m_v[:, None] & m_k2[None, :]
                b_dh2 += tl.trans(tl.load(p_dht2, mask=m_dht2 & read_dht, other=0.0)).to(tl.float32)
            else:
                p_dht2 = dht + o_k2[:, None] * V + o_v[None, :]
                m_dht2 = m_k2[:, None] & m_v[None, :]
                b_dh2 += tl.load(p_dht2, mask=m_dht2 & read_dht, other=0.0).to(tl.float32)
        if K > 128:
            if STATE_V_FIRST:
                p_dht3 = dht + o_v[:, None] * K + o_k3[None, :]
                m_dht3 = m_v[:, None] & m_k3[None, :]
                b_dh3 += tl.trans(tl.load(p_dht3, mask=m_dht3 & read_dht, other=0.0)).to(tl.float32)
            else:
                p_dht3 = dht + o_k3[:, None] * V + o_v[None, :]
                m_dht3 = m_k3[:, None] & m_v[None, :]
                b_dh3 += tl.load(p_dht3, mask=m_dht3 & read_dht, other=0.0).to(tl.float32)
        if K > 192:
            if STATE_V_FIRST:
                p_dht4 = dht + o_v[:, None] * K + o_k4[None, :]
                m_dht4 = m_v[:, None] & m_k4[None, :]
                b_dh4 += tl.trans(tl.load(p_dht4, mask=m_dht4 & read_dht, other=0.0)).to(tl.float32)
            else:
                p_dht4 = dht + o_k4[:, None] * V + o_v[None, :]
                m_dht4 = m_k4[:, None] & m_v[None, :]
                b_dh4 += tl.load(p_dht4, mask=m_dht4 & read_dht, other=0.0).to(tl.float32)

    for i_t in range(NT - 1, -1, -1):
        i_t_int64 = i_t.to(tl.int64)
        o_t = i_t_int64 * BT + tl.arange(0, BT)
        store_dh = True
        if COMPACT_DH:
            i_t_int64 = compact_chunk_state_gradient_index(bos, eos, i_t, BT)
            store_dh = i_t_int64 >= 0
            i_t_int64 = tl.maximum(i_t_int64, 0)
        m_t = o_t < T
        if STATE_V_FIRST:
            p_dh1 = dh + i_t_int64*HV*K*V + o_v[:, None] * K + o_k1[None, :]
            m_dh1 = m_v[:, None] & m_k1[None, :]
            tl.store(p_dh1, tl.trans(b_dh1.to(p_dh1.dtype.element_ty)), mask=m_dh1 & store_dh)
        else:
            p_dh1 = dh + i_t_int64*HV*K*V + o_k1[:, None] * V + o_v[None, :]
            m_dh1 = m_k1[:, None] & m_v[None, :]
            tl.store(p_dh1, b_dh1.to(p_dh1.dtype.element_ty), mask=m_dh1 & store_dh)
        if K > 64:
            if STATE_V_FIRST:
                p_dh2 = dh + i_t_int64*HV*K*V + o_v[:, None] * K + o_k2[None, :]
                m_dh2 = m_v[:, None] & m_k2[None, :]
                tl.store(p_dh2, tl.trans(b_dh2.to(p_dh2.dtype.element_ty)), mask=m_dh2 & store_dh)
            else:
                p_dh2 = dh + i_t_int64*HV*K*V + o_k2[:, None] * V + o_v[None, :]
                m_dh2 = m_k2[:, None] & m_v[None, :]
                tl.store(p_dh2, b_dh2.to(p_dh2.dtype.element_ty), mask=m_dh2 & store_dh)
        if K > 128:
            if STATE_V_FIRST:
                p_dh3 = dh + i_t_int64*HV*K*V + o_v[:, None] * K + o_k3[None, :]
                m_dh3 = m_v[:, None] & m_k3[None, :]
                tl.store(p_dh3, tl.trans(b_dh3.to(p_dh3.dtype.element_ty)), mask=m_dh3 & store_dh)
            else:
                p_dh3 = dh + i_t_int64*HV*K*V + o_k3[:, None] * V + o_v[None, :]
                m_dh3 = m_k3[:, None] & m_v[None, :]
                tl.store(p_dh3, b_dh3.to(p_dh3.dtype.element_ty), mask=m_dh3 & store_dh)
        if K > 192:
            if STATE_V_FIRST:
                p_dh4 = dh + i_t_int64*HV*K*V + o_v[:, None] * K + o_k4[None, :]
                m_dh4 = m_v[:, None] & m_k4[None, :]
                tl.store(p_dh4, tl.trans(b_dh4.to(p_dh4.dtype.element_ty)), mask=m_dh4 & store_dh)
            else:
                p_dh4 = dh + i_t_int64*HV*K*V + o_k4[:, None] * V + o_v[None, :]
                m_dh4 = m_k4[:, None] & m_v[None, :]
                tl.store(p_dh4, b_dh4.to(p_dh4.dtype.element_ty), mask=m_dh4 & store_dh)

        last_idx = min((i_t + 1) * BT, T) - 1
        if USE_G:
            bg_last = tl.load(g + (bos + last_idx) * HV + i_h).to(tl.float32)
            p_g = g + bos * HV + i_h + o_t * HV
            b_g = tl.load(p_g, mask=m_t, other=0.0).to(tl.float32)
            bg_last_exp = exp2(bg_last)
            b_g_exp = exp2(b_g)
        p_dv = dv + o_t[:, None] * (HV*V) + o_v[None, :]
        p_dv2 = dv2 + o_t[:, None] * (HV*V) + o_v[None, :]
        p_do = do + o_t[:, None] * (HV*V) + o_v[None, :]

        b_do = tl.load(p_do, mask=m_t[:, None] & m_v[None, :], other=0.0)

        # Update dv
        p_k = k + o_t[:, None] * (H*K) + o_k1[None, :]
        b_k = tl.load(p_k, mask=m_t[:, None] & m_k1[None, :], other=0.0)
        if USE_GK:
            b_gk_last1 = tl.load(gk + last_idx * HV*K + o_k1, mask=m_k1, other=0.).to(tl.float32)
        b_dv = tl.dot(b_k, b_dh1.to(b_k.dtype))

        if K > 64:
            p_k = k + o_t[:, None] * (H*K) + o_k2[None, :]
            b_k = tl.load(p_k, mask=m_t[:, None] & m_k2[None, :], other=0.0)
            if USE_GK:
                b_gk_last2 = tl.load(gk + last_idx * HV*K + o_k2, mask=m_k2, other=0.).to(tl.float32)
            b_dv = tl.dot(b_k, b_dh2.to(b_k.dtype), b_dv)

        if K > 128:
            p_k = k + o_t[:, None] * (H*K) + o_k3[None, :]
            b_k = tl.load(p_k, mask=m_t[:, None] & m_k3[None, :], other=0.0)
            if USE_GK:
                b_gk_last3 = tl.load(gk + last_idx * HV*K + o_k3, mask=m_k3, other=0.).to(tl.float32)
            b_dv = tl.dot(b_k, b_dh3.to(b_k.dtype), b_dv)

        if K > 192:
            p_k = k + o_t[:, None] * (H*K) + o_k4[None, :]
            b_k = tl.load(p_k, mask=m_t[:, None] & m_k4[None, :], other=0.0)
            if USE_GK:
                b_gk_last4 = tl.load(gk + last_idx * HV*K + o_k4, mask=m_k4, other=0.).to(tl.float32)
            b_dv = tl.dot(b_k, b_dh4.to(b_k.dtype), b_dv)

        if USE_G:
            b_dv *= tl.where(m_t, exp2(bg_last - b_g), 0)[:, None]
        b_dv += tl.load(p_dv, mask=m_t[:, None] & m_v[None, :], other=0.0)

        tl.store(p_dv2, b_dv.to(p_dv.dtype.element_ty), mask=m_t[:, None] & m_v[None, :])
        # Update dh
        b_dv = -b_dv.to(w.dtype.element_ty)
        p_q = q + o_k1[:, None] + o_t[None, :] * (H*K)
        p_w = w + o_k1[:, None] + o_t[None, :] * (HV*K)
        b_q = tl.load(p_q, mask=m_k1[:, None] & m_t[None, :], other=0.0)
        b_w = tl.load(p_w, mask=m_k1[:, None] & m_t[None, :], other=0.0)
        if USE_G:
            b_dh1 *= bg_last_exp
            b_q = b_q * b_g_exp[None, :]
        if USE_GK:
            b_dh1 *= exp2(b_gk_last1)[:, None]
        b_dh1 = tl.dot(b_q, b_do.to(b_q.dtype)) * scale + tl.dot(b_w, b_dv, b_dh1)
        if K > 64:
            p_q = q + o_k2[:, None] + o_t[None, :] * (H*K)
            p_w = w + o_k2[:, None] + o_t[None, :] * (HV*K)
            b_q = tl.load(p_q, mask=m_k2[:, None] & m_t[None, :], other=0.0)
            b_w = tl.load(p_w, mask=m_k2[:, None] & m_t[None, :], other=0.0)
            if USE_G:
                b_dh2 *= bg_last_exp
                b_q = b_q * b_g_exp[None, :]
            if USE_GK:
                b_dh2 *= exp2(b_gk_last2)[:, None]
            b_dh2 = tl.dot(b_q, b_do.to(b_q.dtype)) * scale + tl.dot(b_w, b_dv, b_dh2)
        if K > 128:
            p_q = q + o_k3[:, None] + o_t[None, :] * (H*K)
            p_w = w + o_k3[:, None] + o_t[None, :] * (HV*K)
            b_q = tl.load(p_q, mask=m_k3[:, None] & m_t[None, :], other=0.0)
            b_w = tl.load(p_w, mask=m_k3[:, None] & m_t[None, :], other=0.0)
            if USE_G:
                b_dh3 *= bg_last_exp
                b_q = b_q * b_g_exp[None, :]
            if USE_GK:
                b_dh3 *= exp2(b_gk_last3)[:, None]
            b_dh3 = tl.dot(b_q, b_do.to(b_q.dtype)) * scale + tl.dot(b_w, b_dv, b_dh3)
        if K > 192:
            p_q = q + o_k4[:, None] + o_t[None, :] * (H*K)
            p_w = w + o_k4[:, None] + o_t[None, :] * (HV*K)
            b_q = tl.load(p_q, mask=m_k4[:, None] & m_t[None, :], other=0.0)
            b_w = tl.load(p_w, mask=m_k4[:, None] & m_t[None, :], other=0.0)
            if USE_G:
                b_dh4 *= bg_last_exp
                b_q = b_q * b_g_exp[None, :]
            if USE_GK:
                b_dh4 *= exp2(b_gk_last4)[:, None]
            b_dh4 = tl.dot(b_q, b_do.to(b_q.dtype)) * scale + tl.dot(b_w, b_dv, b_dh4)

    if USE_INITIAL_STATE:
        if STATE_V_FIRST:
            p_dh0 = dh0 + o_v[:, None] * K + o_k1[None, :]
            m_dh0 = m_v[:, None] & m_k1[None, :]
            if USE_FIRST_INITIAL_STATE:
                m_dh0 = m_dh0 & (i_n == 0)
            tl.store(p_dh0, tl.trans(b_dh1.to(p_dh0.dtype.element_ty)), mask=m_dh0)
        else:
            p_dh0 = dh0 + o_k1[:, None] * V + o_v[None, :]
            m_dh0 = m_k1[:, None] & m_v[None, :]
            if USE_FIRST_INITIAL_STATE:
                m_dh0 = m_dh0 & (i_n == 0)
            tl.store(p_dh0, b_dh1.to(p_dh0.dtype.element_ty), mask=m_dh0)
        if K > 64:
            if STATE_V_FIRST:
                p_dh1 = dh0 + o_v[:, None] * K + o_k2[None, :]
                m_dh1 = m_v[:, None] & m_k2[None, :]
                if USE_FIRST_INITIAL_STATE:
                    m_dh1 = m_dh1 & (i_n == 0)
                tl.store(p_dh1, tl.trans(b_dh2.to(p_dh1.dtype.element_ty)), mask=m_dh1)
            else:
                p_dh1 = dh0 + o_k2[:, None] * V + o_v[None, :]
                m_dh1 = m_k2[:, None] & m_v[None, :]
                if USE_FIRST_INITIAL_STATE:
                    m_dh1 = m_dh1 & (i_n == 0)
                tl.store(p_dh1, b_dh2.to(p_dh1.dtype.element_ty), mask=m_dh1)
        if K > 128:
            if STATE_V_FIRST:
                p_dh2 = dh0 + o_v[:, None] * K + o_k3[None, :]
                m_dh2 = m_v[:, None] & m_k3[None, :]
                if USE_FIRST_INITIAL_STATE:
                    m_dh2 = m_dh2 & (i_n == 0)
                tl.store(p_dh2, tl.trans(b_dh3.to(p_dh2.dtype.element_ty)), mask=m_dh2)
            else:
                p_dh2 = dh0 + o_k3[:, None] * V + o_v[None, :]
                m_dh2 = m_k3[:, None] & m_v[None, :]
                if USE_FIRST_INITIAL_STATE:
                    m_dh2 = m_dh2 & (i_n == 0)
                tl.store(p_dh2, b_dh3.to(p_dh2.dtype.element_ty), mask=m_dh2)
        if K > 192:
            if STATE_V_FIRST:
                p_dh3 = dh0 + o_v[:, None] * K + o_k4[None, :]
                m_dh3 = m_v[:, None] & m_k4[None, :]
                if USE_FIRST_INITIAL_STATE:
                    m_dh3 = m_dh3 & (i_n == 0)
                tl.store(p_dh3, tl.trans(b_dh4.to(p_dh3.dtype.element_ty)), mask=m_dh3)
            else:
                p_dh3 = dh0 + o_k4[:, None] * V + o_v[None, :]
                m_dh3 = m_k4[:, None] & m_v[None, :]
                if USE_FIRST_INITIAL_STATE:
                    m_dh3 = m_dh3 & (i_n == 0)
                tl.store(p_dh3, b_dh4.to(p_dh3.dtype.element_ty), mask=m_dh3)


@dispatch
def chunk_gated_delta_rule_fwd_h(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor | None = None,
    gk: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    chunk_size: int = 64,
    save_new_value: bool = True,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_offsets: torch.LongTensor | None = None,
    use_first_initial_state: bool = False,
    compact_h: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    B, T, H, K, V, HV = *k.shape, u.shape[-1], u.shape[2]
    BT = chunk_size

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
    # N: the actual number of sequences in the batch with either equal or variable lengths
    if cu_seqlens is None:
        N, NT, chunk_offsets = B, triton.cdiv(T, BT), None
    else:
        N, NT = len(cu_seqlens) - 1, len(chunk_indices)
        if chunk_offsets is None:
            chunk_offsets = prepare_chunk_offsets(cu_seqlens, BT)
    assert K <= 256, "current kernel does not support head dimension larger than 256."

    if compact_h:
        assert cu_seqlens is not None and (initial_state is None or use_first_initial_state)
    h_chunks = T // BT + int(initial_state is not None) if compact_h else NT
    if state_v_first:
        h = k.new_empty(B, h_chunks, HV, V, K)
        final_state = k.new_zeros(N, HV, V, K, dtype=torch.float32) if output_final_state else None
    else:
        h = k.new_empty(B, h_chunks, HV, K, V)
        final_state = k.new_zeros(N, HV, K, V, dtype=torch.float32) if output_final_state else None

    v_new = torch.empty_like(u) if save_new_value else None
    def grid(meta): return (triton.cdiv(V, meta['BV']) * N * HV,)
    chunk_gated_delta_rule_fwd_kernel_h_blockdim64[grid](
        k=k,
        v=u,
        w=w,
        v_new=v_new,
        g=g,
        gk=gk,
        h=h,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        first_chunks=None,
        T=T,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BT=BT,
        STATE_V_FIRST=state_v_first,
        USE_FIRST_INITIAL_STATE=use_first_initial_state,
        COMPACT_H=compact_h,
        H_CHUNKS=T // BT if compact_h else 0,
    )
    return h, v_new, final_state


@dispatch
def chunk_gated_delta_rule_bwd_dhu(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    do: torch.Tensor,
    dv: torch.Tensor,
    g: torch.Tensor | None = None,
    gk: torch.Tensor | None = None,
    h0: torch.Tensor | None = None,
    dht: torch.Tensor | None = None,
    scale: float | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    chunk_offsets: torch.LongTensor | None = None,
    use_graph: bool = False,
    last_sequence_idx: torch.Tensor | None = None,
    use_first_initial_state: bool = False,
    compact_dh: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, K, V, HV = *q.shape, do.shape[-1], do.shape[2]
    # N: the actual number of sequences in the batch with either equal or variable lengths
    BT = chunk_size
    assert K <= 256, "current kernel does not support head dimension being larger than 256."
    if last_sequence_idx is not None:
        if cu_seqlens is None or dht is None or dht.shape[0] != 1:
            raise ValueError("last_sequence_idx requires varlen metadata and a singleton dht buffer.")
    if compact_dh:
        assert cu_seqlens is not None

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
    if cu_seqlens is None:
        N, NT, chunk_offsets = B, triton.cdiv(T, BT), None
    else:
        N, NT = len(cu_seqlens) - 1, len(chunk_indices)
        if chunk_offsets is None:
            chunk_offsets = prepare_chunk_offsets(cu_seqlens, BT)

    dh_chunks = T // BT if compact_dh else NT
    if use_graph:
        if state_v_first:
            dh = get_static_buffer("dhu_dh_vf", (B, dh_chunks, HV, V, K), q.dtype, q.device)
        else:
            dh = get_static_buffer("dhu_dh", (B, dh_chunks, HV, K, V), q.dtype, q.device)
        dh0 = get_static_buffer("dhu_dh0", tuple(h0.shape), torch.float32, h0.device) if h0 is not None else None
        dv2 = get_static_buffer("dhu_dv2", tuple(dv.shape), dv.dtype, dv.device)
    else:
        if state_v_first:
            dh = q.new_empty(B, dh_chunks, HV, V, K)
        else:
            dh = q.new_empty(B, dh_chunks, HV, K, V)
        dh0 = torch.empty_like(h0, dtype=torch.float32) if h0 is not None else None
        dv2 = torch.empty_like(dv)

    def grid(meta): return (triton.cdiv(V, meta['BV']) * N * HV,)
    chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64[grid](
        q=q,
        k=k,
        w=w,
        g=g,
        gk=gk,
        dht=dht,
        dh0=dh0,
        do=do,
        dh=dh,
        dv=dv,
        dv2=dv2,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        last_sequence_idx=last_sequence_idx,
        scale=scale,
        T=T,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BT=BT,
        STATE_V_FIRST=state_v_first,
        USE_FIRST_INITIAL_STATE=use_first_initial_state,
        COMPACT_DH=compact_dh,
    )
    return dh, dh0, dv2
