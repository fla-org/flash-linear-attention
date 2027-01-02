# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
import triton
import triton.language as tl

from fla.ops.utils import prepare_chunk_indices, prepare_chunk_offsets
from fla.ops.utils.op import exp, unflatten_program_id
from fla.utils import IS_NVIDIA_BLACKWELL, autotune_cache_kwargs, check_shared_mem, is_nvidia_hopper

BKV_LIST = [64, 128] if check_shared_mem() else [32, 64]
NUM_WARPS = [2, 4] if is_nvidia_hopper else [2, 4, 8, 16]


def _prune_fwd_h_configs(configs, named_args, **kwargs):
    args = {**named_args, **kwargs}
    if check_shared_mem('hopper'):
        return configs
    v_is_fp32 = args['v'].dtype == torch.float32 or args['w'].dtype == torch.float32
    if args['V'] > 128:
        return [
            c for c in configs
            if (c.num_stages == 1 and c.kwargs['BK'] <= 16) or (not v_is_fp32 and c.kwargs['BK'] <= 16 and c.num_stages <= 2)
        ]
    if args['V'] > 64 and v_is_fp32:
        return [c for c in configs if c.num_stages == 1 or (c.kwargs['BK'] <= 32 and c.num_stages == 2)]
    return configs


def _prune_bwd_dhu_configs(configs, named_args, **kwargs):
    args = {**named_args, **kwargs}
    is_hopper = check_shared_mem('hopper')
    if args['V'] > 128:
        if is_hopper:
            if args['vg'].dtype == torch.float32:
                return [config for config in configs if config.num_stages == 1 and config.kwargs['BK'] <= 32]
        else:
            # four fp32 state tiles exceed Ada/Ampere shared memory (101 KB) when pipelined
            return [config for config in configs if config.num_stages == 1 and config.kwargs['BK'] <= 16]
    elif args['V'] > 64 and not is_hopper:
        # two fp32 state tiles + pipelined operands exceed Ada/Ampere shared memory (101 KB on SM89)
        return [config for config in configs if config.num_stages == 1 or (config.kwargs['BK'] <= 16 and config.num_stages == 2)]
    return [config for config in configs if config.num_stages > 1]


_FWD_H_NUM_STAGES = [2, 3, 4] if is_nvidia_hopper else [1, 2, 3, 4]
_FWD_H_BKS = [32, 64] if is_nvidia_hopper else [32, 64, 16]
_BWD_DHU_CONFIGS = [
    triton.Config({'BK': BK}, num_warps=num_warps, num_stages=num_stages)
    for num_warps in [2, 4]
    for num_stages in [4, 3, 2]
    for BK in [64, 32]
] + (
    []
    if is_nvidia_hopper
    else [
        triton.Config({'BK': BK}, num_warps=num_warps, num_stages=1)
        for num_warps in [2, 4]
        for BK in [64, 32, 16]
    ] + [
        triton.Config({'BK': 16}, num_warps=num_warps, num_stages=2)
        for num_warps in [2, 4]
    ]
)


@triton.heuristics({
    'USE_GV': lambda args: args['gv'] is not None,
    'USE_INITIAL_STATE': lambda args: args['h0'] is not None,
    'STORE_FINAL_STATE': lambda args: args['ht'] is not None,
    'SAVE_NEW_KEY': lambda args: args['k_new'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.autotune(
    configs=[
        triton.Config({'BK': BK}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [2, 4]
        for num_stages in _FWD_H_NUM_STAGES
        for BK in _FWD_H_BKS
    ],
    key=['H', 'K', 'V', 'BT'],
    prune_configs_by={'early_config_prune': _prune_fwd_h_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_oja_fwd_kernel_h_blockdim64(
    v,
    u,
    w,
    k_new,
    gv,
    h,
    h0,
    ht,
    cu_seqlens,
    chunk_offsets,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    USE_GV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    SAVE_NEW_KEY: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    DISABLE_PIPELINING: tl.constexpr = False,
):
    # (triton.cdiv(K, meta['BK']) * N * H,)
    i_k, i_nh = unflatten_program_id(tl.cdiv(K, BK))
    i_n, i_h = i_nh // H, i_nh % H
    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        NT = tl.cdiv(T, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int64)
    else:
        bos, eos = i_n * T, i_n * T + T
        NT = tl.cdiv(T, BT)
        boh = i_n * NT

    # [BK, BV]
    b_h1 = tl.zeros([BK, 64], dtype=tl.float32)
    if V > 64:
        b_h2 = tl.zeros([BK, 64], dtype=tl.float32)
    if V > 128:
        b_h3 = tl.zeros([BK, 64], dtype=tl.float32)
    if V > 192:
        b_h4 = tl.zeros([BK, 64], dtype=tl.float32)

    # calculate offset
    h += ((boh * H + i_h) * K*V).to(tl.int64)
    v += ((bos * H + i_h) * V).to(tl.int64)
    u += ((bos * H + i_h) * K).to(tl.int64)
    w += ((bos * H + i_h) * V).to(tl.int64)
    if SAVE_NEW_KEY:
        k_new += ((bos * H + i_h) * K).to(tl.int64)
    stride_v = H*V
    stride_h = H*K*V
    stride_k = H*K
    if USE_INITIAL_STATE:
        h0 = h0 + i_nh * K*V
    if STORE_FINAL_STATE:
        ht = ht + i_nh * K*V

    o_k = i_k * BK + tl.arange(0, BK)
    o_v1 = tl.arange(0, 64)
    # load initial state
    if USE_INITIAL_STATE:
        p_h0_1 = h0 + o_k[:, None] * V + o_v1[None, :]
        b_h1 += tl.load(p_h0_1, mask=(o_k[:, None] < K) & (o_v1[None, :] < V), other=0.0).to(tl.float32)
        if V > 64:
            p_h0_2 = h0 + o_k[:, None] * V + (64 + o_v1)[None, :]
            b_h2 += tl.load(p_h0_2, mask=(o_k[:, None] < K) & ((64 + o_v1)[None, :] < V), other=0.0).to(tl.float32)
        if V > 128:
            p_h0_3 = h0 + o_k[:, None] * V + (128 + o_v1)[None, :]
            b_h3 += tl.load(p_h0_3, mask=(o_k[:, None] < K) & ((128 + o_v1)[None, :] < V), other=0.0).to(tl.float32)
        if V > 192:
            p_h0_4 = h0 + o_k[:, None] * V + (192 + o_v1)[None, :]
            b_h4 += tl.load(p_h0_4, mask=(o_k[:, None] < K) & ((192 + o_v1)[None, :] < V), other=0.0).to(tl.float32)

    # disable pipelining for Blackwell's chained tensor-memory dots
    for i_t in tl.range(NT, num_stages=1 if DISABLE_PIPELINING else None):
        o_t = i_t.to(tl.int64) * BT + tl.arange(0, BT)
        m_t = o_t < T
        m_tk = m_t[:, None] & (o_k[None, :] < K)
        m_kv1 = (o_k[:, None] < K) & (o_v1[None, :] < V)
        p_h1 = h + i_t.to(tl.int64) * stride_h + o_k[:, None] * V + o_v1[None, :]
        tl.store(p_h1, b_h1.to(p_h1.dtype.element_ty), mask=m_kv1)
        if V > 64:
            p_h2 = h + i_t.to(tl.int64) * stride_h + o_k[:, None] * V + (64 + o_v1)[None, :]
            tl.store(p_h2, b_h2.to(p_h2.dtype.element_ty), mask=(o_k[:, None] < K) & ((64 + o_v1)[None, :] < V))
        if V > 128:
            p_h3 = h + i_t.to(tl.int64) * stride_h + o_k[:, None] * V + (128 + o_v1)[None, :]
            tl.store(p_h3, b_h3.to(p_h3.dtype.element_ty), mask=(o_k[:, None] < K) & ((128 + o_v1)[None, :] < V))
        if V > 192:
            p_h4 = h + i_t.to(tl.int64) * stride_h + o_k[:, None] * V + (192 + o_v1)[None, :]
            tl.store(p_h4, b_h4.to(p_h4.dtype.element_ty), mask=(o_k[:, None] < K) & ((192 + o_v1)[None, :] < V))

        p_w = w + o_t[:, None] * stride_v + o_v1[None, :]
        b_w = tl.load(p_w, mask=m_t[:, None] & (o_v1[None, :] < V), other=0.0)
        b_k = tl.dot(b_w, tl.trans(b_h1).to(b_w.dtype))  # BT BK
        if V > 64:
            p_w = w + o_t[:, None] * stride_v + (64 + o_v1)[None, :]
            b_w = tl.load(p_w, mask=m_t[:, None] & ((64 + o_v1)[None, :] < V), other=0.0)
            b_k = tl.dot(b_w, tl.trans(b_h2).to(b_w.dtype), b_k)
        if V > 128:
            p_w = w + o_t[:, None] * stride_v + (128 + o_v1)[None, :]
            b_w = tl.load(p_w, mask=m_t[:, None] & ((128 + o_v1)[None, :] < V), other=0.0)
            b_k = tl.dot(b_w, tl.trans(b_h3).to(b_w.dtype), b_k)
        if V > 192:
            p_w = w + o_t[:, None] * stride_v + (192 + o_v1)[None, :]
            b_w = tl.load(p_w, mask=m_t[:, None] & ((192 + o_v1)[None, :] < V), other=0.0)
            b_k = tl.dot(b_w, tl.trans(b_h4).to(b_w.dtype), b_k)

        p_u = u + o_t[:, None] * stride_k + o_k[None, :]
        b_k = tl.load(p_u, mask=m_tk, other=0.0) - b_k

        if SAVE_NEW_KEY:
            p_k = k_new + o_t[:, None] * stride_k + o_k[None, :]
            tl.store(p_k, b_k.to(p_k.dtype.element_ty), mask=m_tk)

        last_idx = min((i_t + 1) * BT, T) - 1

        if USE_GV:
            b_gk_last1 = tl.load(gv + (bos + last_idx) * H*V + i_h * V + o_v1, mask=(o_v1 < V), other=0.)
            b_h1 *= exp(b_gk_last1)[None, :]
            if V > 64:
                o_v2 = 64 + o_v1
                b_gk_last2 = tl.load(gv + (bos + last_idx) * H*V + i_h * V + o_v2, mask=(o_v2 < V), other=0.)
                b_h2 *= exp(b_gk_last2)[None, :]
            if V > 128:
                o_v3 = 128 + o_v1
                b_gk_last3 = tl.load(gv + (bos + last_idx) * H*V + i_h * V + o_v3, mask=(o_v3 < V), other=0.)
                b_h3 *= exp(b_gk_last3)[None, :]
            if V > 192:
                o_v4 = 192 + o_v1
                b_gk_last4 = tl.load(gv + (bos + last_idx) * H*V + i_h * V + o_v4, mask=(o_v4 < V), other=0.)
                b_h4 *= exp(b_gk_last4)[None, :]

        b_k = b_k.to(v.dtype.element_ty)  # BT BK

        p_v = v + o_t[:, None] * stride_v + o_v1[None, :]
        b_v = tl.load(p_v, mask=m_t[:, None] & (o_v1[None, :] < V), other=0.0)  # BT BV
        b_h1 = tl.dot(tl.trans(b_k), b_v, b_h1)
        if V > 64:
            p_v = v + o_t[:, None] * stride_v + (64 + o_v1)[None, :]
            b_v = tl.load(p_v, mask=m_t[:, None] & ((64 + o_v1)[None, :] < V), other=0.0)
            b_h2 = tl.dot(tl.trans(b_k), b_v, b_h2)
        if V > 128:
            p_v = v + o_t[:, None] * stride_v + (128 + o_v1)[None, :]
            b_v = tl.load(p_v, mask=m_t[:, None] & ((128 + o_v1)[None, :] < V), other=0.0)
            b_h3 = tl.dot(tl.trans(b_k), b_v, b_h3)
        if V > 192:
            p_v = v + o_t[:, None] * stride_v + (192 + o_v1)[None, :]
            b_v = tl.load(p_v, mask=m_t[:, None] & ((192 + o_v1)[None, :] < V), other=0.0)
            b_h4 = tl.dot(tl.trans(b_k), b_v, b_h4)
    # epilogue
    if STORE_FINAL_STATE:
        p_ht = ht + o_k[:, None] * V + o_v1[None, :]
        tl.store(p_ht, b_h1.to(p_ht.dtype.element_ty), mask=(o_k[:, None] < K) & (o_v1[None, :] < V))
        if V > 64:
            p_ht = ht + o_k[:, None] * V + (64 + o_v1)[None, :]
            tl.store(p_ht, b_h2.to(p_ht.dtype.element_ty), mask=(o_k[:, None] < K) & ((64 + o_v1)[None, :] < V))
        if V > 128:
            p_ht = ht + o_k[:, None] * V + (128 + o_v1)[None, :]
            tl.store(p_ht, b_h3.to(p_ht.dtype.element_ty), mask=(o_k[:, None] < K) & ((128 + o_v1)[None, :] < V))
        if V > 192:
            p_ht = ht + o_k[:, None] * V + (192 + o_v1)[None, :]
            tl.store(p_ht, b_h4.to(p_ht.dtype.element_ty), mask=(o_k[:, None] < K) & ((192 + o_v1)[None, :] < V))


def chunk_oja_fwd_h(
    v: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    gv: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    chunk_size: int = 64,
    save_new_key: bool = True,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    B, T, H, V, K = *v.shape, u.shape[-1]
    BT = chunk_size

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
    if cu_seqlens is None:
        N, NT, chunk_offsets = B, triton.cdiv(T, BT), None
    else:
        N, NT, chunk_offsets = len(cu_seqlens) - 1, len(chunk_indices), prepare_chunk_offsets(cu_seqlens, BT)
    assert V <= 256, "current kernel does not support head dimension larger than 256."

    h = v.new_empty(B, NT, H, K, V)
    final_state = v.new_empty(N, H, K, V, dtype=torch.float32) if output_final_state else None

    k_new = torch.empty_like(u) if save_new_key else None
    def grid(meta): return (triton.cdiv(K, meta['BK']) * N * H,)
    chunk_oja_fwd_kernel_h_blockdim64[grid](
        v=v,
        u=u,
        w=w,
        k_new=k_new,
        gv=gv,
        h=h,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
        DISABLE_PIPELINING=IS_NVIDIA_BLACKWELL and (v.dtype == torch.float32 or V > 64),
    )
    return h, k_new, final_state


@triton.heuristics({
    'USE_GV': lambda args: args['gv'] is not None,
    'USE_INITIAL_STATE': lambda args: args['dh0'] is not None,
    'USE_FINAL_STATE_GRADIENT': lambda args: args['dht'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.autotune(
    configs=_BWD_DHU_CONFIGS,
    key=['H', 'K', 'V', 'BT', 'USE_GV'],
    prune_configs_by={'early_config_prune': _prune_bwd_dhu_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_oja_bwd_kernel_dhu_blockdim64(
    q,
    vg,
    w,
    gv,
    dht,
    dh0,
    do,
    dh,
    dk,
    dk2,
    cu_seqlens,
    chunk_offsets,
    scale,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    USE_GV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    USE_FINAL_STATE_GRADIENT: tl.constexpr,
    IS_VARLEN: tl.constexpr
):
    i_k, i_nh = unflatten_program_id(tl.cdiv(K, BK))
    i_n, i_h = i_nh // H, i_nh % H
    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        NT = tl.cdiv(T, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int64)
    else:
        bos, eos = i_n * T, i_n * T + T
        NT = tl.cdiv(T, BT)
        boh = i_n * NT

    # [BK, BV]
    b_dh1 = tl.zeros([BK, 64], dtype=tl.float32)
    if V > 64:
        b_dh2 = tl.zeros([BK, 64], dtype=tl.float32)
    if V > 128:
        b_dh3 = tl.zeros([BK, 64], dtype=tl.float32)
    if V > 192:
        b_dh4 = tl.zeros([BK, 64], dtype=tl.float32)

    # calculate offset
    q += ((bos * H + i_h) * K).to(tl.int64)
    vg += ((bos * H + i_h) * V).to(tl.int64)
    w += ((bos * H + i_h) * V).to(tl.int64)
    do += ((bos * H + i_h) * V).to(tl.int64)
    dk += ((bos * H + i_h) * K).to(tl.int64)
    dk2 += ((bos * H + i_h) * K).to(tl.int64)
    dh += ((boh * H + i_h) * K*V).to(tl.int64)
    if USE_GV:
        gv += ((bos * H + i_h) * V).to(tl.int64)

    stride_v = H*V
    stride_h = H*K*V
    stride_k = H*K
    if USE_INITIAL_STATE:
        dh0 += i_nh * K*V
    if USE_FINAL_STATE_GRADIENT:
        dht += i_nh * K*V

    o_k = i_k * BK + tl.arange(0, BK)
    o_v1 = tl.arange(0, 64)
    m_kv1 = (o_k[:, None] < K) & (o_v1[None, :] < V)
    if USE_FINAL_STATE_GRADIENT:
        p_dht1 = dht + o_k[:, None] * V + o_v1[None, :]  # [BK, BV]
        b_dh1 += tl.load(p_dht1, mask=(o_k[:, None] < K) & (o_v1[None, :] < V), other=0.0)
        if V > 64:
            p_dht2 = dht + o_k[:, None] * V + (64 + o_v1)[None, :]
            b_dh2 += tl.load(p_dht2, mask=(o_k[:, None] < K) & ((64 + o_v1)[None, :] < V), other=0.0)
        if V > 128:
            p_dht3 = dht + o_k[:, None] * V + (128 + o_v1)[None, :]
            b_dh3 += tl.load(p_dht3, mask=(o_k[:, None] < K) & ((128 + o_v1)[None, :] < V), other=0.0)
        if V > 192:
            p_dht4 = dht + o_k[:, None] * V + (192 + o_v1)[None, :]
            b_dh4 += tl.load(p_dht4, mask=(o_k[:, None] < K) & ((192 + o_v1)[None, :] < V), other=0.0)

    for i_t in range(NT - 1, -1, -1):
        o_t = i_t.to(tl.int64) * BT + tl.arange(0, BT)
        m_t = o_t < T
        m_tk = m_t[:, None] & (o_k[None, :] < K)
        m_kv1 = (o_k[:, None] < K) & (o_v1[None, :] < V)
        m_tv1 = m_t[:, None] & (o_v1[None, :] < V)
        p_dh1 = dh + i_t.to(tl.int64)*stride_h + o_k[:, None] * V + o_v1[None, :]
        tl.store(p_dh1, b_dh1.to(p_dh1.dtype.element_ty), mask=m_kv1)
        if V > 64:
            p_dh2 = dh + i_t.to(tl.int64)*stride_h + o_k[:, None] * V + (64 + o_v1)[None, :]
            tl.store(p_dh2, b_dh2.to(p_dh2.dtype.element_ty), mask=(o_k[:, None] < K) & ((64 + o_v1)[None, :] < V))
        if V > 128:
            p_dh3 = dh + i_t.to(tl.int64)*stride_h + o_k[:, None] * V + (128 + o_v1)[None, :]
            tl.store(p_dh3, b_dh3.to(p_dh3.dtype.element_ty), mask=(o_k[:, None] < K) & ((128 + o_v1)[None, :] < V))
        if V > 192:
            p_dh4 = dh + i_t.to(tl.int64)*stride_h + o_k[:, None] * V + (192 + o_v1)[None, :]
            tl.store(p_dh4, b_dh4.to(p_dh4.dtype.element_ty), mask=(o_k[:, None] < K) & ((192 + o_v1)[None, :] < V))

        last_idx = min((i_t + 1) * BT, T) - 1

        # update dk_new in K tiles
        p_dk = dk + o_t[:, None] * stride_k + o_k[None, :]  # [BT, BK]
        p_dk2 = dk2 + o_t[:, None] * stride_k + o_k[None, :]  # [BT, BK]

        if V > 0:
            p_v = vg + o_t[:, None] * stride_v + o_v1[None, :]
            b_v = tl.load(p_v, mask=m_tv1, other=0.0)  # [BT, BV]
            b_dk = tl.dot(b_v, tl.trans(b_dh1).to(b_v.dtype))  # [BT, BV] @ [BV, BK] -> [BT, BK]

        if V > 64:
            p_v = vg + o_t[:, None] * stride_v + (64 + o_v1)[None, :]
            b_v = tl.load(p_v, mask=m_t[:, None] & ((64 + o_v1)[None, :] < V), other=0.0)
            b_dk = tl.dot(b_v, tl.trans(b_dh2).to(b_v.dtype), b_dk)

        if V > 128:
            p_v = vg + o_t[:, None] * stride_v + (128 + o_v1)[None, :]
            b_v = tl.load(p_v, mask=m_t[:, None] & ((128 + o_v1)[None, :] < V), other=0.0)
            b_dk = tl.dot(b_v, tl.trans(b_dh3).to(b_v.dtype), b_dk)

        if V > 192:
            p_v = vg + o_t[:, None] * stride_v + (192 + o_v1)[None, :]
            b_v = tl.load(p_v, mask=m_t[:, None] & ((192 + o_v1)[None, :] < V), other=0.0)
            b_dk = tl.dot(b_v, tl.trans(b_dh4).to(b_v.dtype), b_dk)

        b_dk += tl.load(p_dk, mask=m_tk, other=0.0)

        tl.store(p_dk2, b_dk.to(p_dk.dtype.element_ty), mask=m_tk)

        # update dh in K tiles across all V tiles; load q once and w/do for each V tile

        p_q = q + o_k[:, None] + o_t[None, :] * stride_k  # [BK, BT]
        b_q = tl.load(p_q, mask=(o_k[:, None] < K) & m_t[None, :], other=0.0)
        b_dk_t = tl.trans(b_dk).to(w.dtype.element_ty)

        if V > 0:
            p_do = do + o_t[:, None] * stride_v + o_v1[None, :]  # [BT, BV]
            b_do = tl.load(p_do, mask=m_tv1, other=0.0)
            p_w = w + o_t[:, None] * stride_v + o_v1[None, :]  # [BT, BV]
            b_w = tl.load(p_w, mask=m_tv1, other=0.0)
            p_gv = gv + o_t[:, None] * stride_v + o_v1[None, :]  # [BT, BV]
            b_gv = tl.load(p_gv, mask=m_tv1, other=0.0)
            if USE_GV:
                b_gv_last1 = tl.load(gv + last_idx.to(tl.int64) * H*V + o_v1, mask=(o_v1 < V), other=0.)
                b_dh1 *= exp(b_gv_last1[None, :])
                b_do *= exp(b_gv)
            b_dh1 += tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype)) * scale - tl.dot(b_dk_t, b_w)

        if V > 64:
            p_do = do + o_t[:, None] * stride_v + (64 + o_v1)[None, :]
            b_do = tl.load(p_do, mask=m_t[:, None] & ((64 + o_v1)[None, :] < V), other=0.0)
            p_w = w + o_t[:, None] * stride_v + (64 + o_v1)[None, :]  # [BT, BV]
            b_w = tl.load(p_w, mask=m_t[:, None] & ((64 + o_v1)[None, :] < V), other=0.0)
            p_gv = gv + o_t[:, None] * stride_v + (64 + o_v1)[None, :]  # [BT, BV]
            b_gv = tl.load(p_gv, mask=m_t[:, None] & ((64 + o_v1)[None, :] < V), other=0.0)
            if USE_GV:
                o_v2 = 64 + o_v1
                b_gv_last2 = tl.load(gv + last_idx.to(tl.int64) * H*V + o_v2, mask=(o_v2 < V), other=0.)
                b_dh2 *= exp(b_gv_last2[None, :])
                b_do *= exp(b_gv)
            b_dh2 += tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype)) * scale - tl.dot(b_dk_t, b_w)

        if V > 128:
            p_do = do + o_t[:, None] * stride_v + (128 + o_v1)[None, :]
            b_do = tl.load(p_do, mask=m_t[:, None] & ((128 + o_v1)[None, :] < V), other=0.0)
            p_w = w + o_t[:, None] * stride_v + (128 + o_v1)[None, :]  # [BT, BV]
            b_w = tl.load(p_w, mask=m_t[:, None] & ((128 + o_v1)[None, :] < V), other=0.0)
            p_gv = gv + o_t[:, None] * stride_v + (128 + o_v1)[None, :]  # [BT, BV]
            b_gv = tl.load(p_gv, mask=m_t[:, None] & ((128 + o_v1)[None, :] < V), other=0.0)
            if USE_GV:
                o_v3 = 128 + o_v1
                b_gv_last3 = tl.load(gv + last_idx.to(tl.int64) * H*V + o_v3, mask=(o_v3 < V), other=0.)
                b_dh3 *= exp(b_gv_last3[None, :])
                b_do *= exp(b_gv)
            b_dh3 += tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype)) * scale - tl.dot(b_dk_t, b_w)

        if V > 192:
            p_do = do + o_t[:, None] * stride_v + (192 + o_v1)[None, :]
            b_do = tl.load(p_do, mask=m_t[:, None] & ((192 + o_v1)[None, :] < V), other=0.0)
            p_w = w + o_t[:, None] * stride_v + (192 + o_v1)[None, :]  # [BT, BV]
            b_w = tl.load(p_w, mask=m_t[:, None] & ((192 + o_v1)[None, :] < V), other=0.0)
            p_gv = gv + o_t[:, None] * stride_v + (192 + o_v1)[None, :]  # [BT, BV]
            b_gv = tl.load(p_gv, mask=m_t[:, None] & ((192 + o_v1)[None, :] < V), other=0.0)
            if USE_GV:
                o_v4 = 192 + o_v1
                b_gv_last4 = tl.load(gv + last_idx.to(tl.int64) * H*V + o_v4, mask=(o_v4 < V), other=0.)
                b_dh4 *= exp(b_gv_last4[None, :])
                b_do *= exp(b_gv)
            b_dh4 += tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype)) * scale - tl.dot(b_dk_t, b_w)

    if USE_INITIAL_STATE:
        p_dh0 = dh0 + o_k[:, None] * V + o_v1[None, :]
        tl.store(p_dh0, b_dh1.to(p_dh0.dtype.element_ty), mask=m_kv1)
        if V > 64:
            p_dh1 = dh0 + o_k[:, None] * V + (64 + o_v1)[None, :]
            tl.store(p_dh1, b_dh2.to(p_dh1.dtype.element_ty), mask=(o_k[:, None] < K) & ((64 + o_v1)[None, :] < V))
        if V > 128:
            p_dh2 = dh0 + o_k[:, None] * V + (128 + o_v1)[None, :]
            tl.store(p_dh2, b_dh3.to(p_dh2.dtype.element_ty), mask=(o_k[:, None] < K) & ((128 + o_v1)[None, :] < V))
        if V > 192:
            p_dh3 = dh0 + o_k[:, None] * V + (192 + o_v1)[None, :]
            tl.store(p_dh3, b_dh4.to(p_dh3.dtype.element_ty), mask=(o_k[:, None] < K) & ((192 + o_v1)[None, :] < V))


def chunk_oja_bwd_dhu(
    q: torch.Tensor,
    vg: torch.Tensor,
    w: torch.Tensor,
    do: torch.Tensor,
    dk: torch.Tensor,
    gv: torch.Tensor | None = None,
    h0: torch.Tensor | None = None,
    dht: torch.Tensor | None = None,
    scale: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 64,
    states_in_fp32: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, K, V = *q.shape, do.shape[-1]
    BT = chunk_size
    assert K <= 256, "current kernel does not support head dimension being larger than 256."

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
    if cu_seqlens is None:
        N, NT, chunk_offsets = B, triton.cdiv(T, BT), None
    else:
        N, NT, chunk_offsets = len(cu_seqlens) - 1, len(chunk_indices), prepare_chunk_offsets(cu_seqlens, BT)

    dh = q.new_empty(B, NT, H, K, V, dtype=q.dtype if not states_in_fp32 else torch.float)
    dh0 = torch.empty_like(h0, dtype=torch.float32) if h0 is not None else None
    dk2 = torch.empty_like(dk)

    def grid(meta): return (triton.cdiv(K, meta['BK']) * N * H,)
    chunk_oja_bwd_kernel_dhu_blockdim64[grid](
        q=q,
        vg=vg,
        w=w,
        gv=gv,
        dht=dht,
        dh0=dh0,
        do=do,
        dh=dh,
        dk=dk,
        dk2=dk2,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        scale=scale,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
    )
    return dh, dh0, dk2


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None
})
@triton.autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [2, 4]
        for num_stages in [2, 3, 4]
    ],
    key=['BT'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_gsa_bwd_k_kernel_dqkvg(
    q,
    k,
    v,
    h,
    g,
    A,
    do,
    dh,
    dq,
    dk,
    dv,
    dg,
    dgv,
    dA,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    B: tl.constexpr,
    HQ: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NG: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_k, i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64), tl.program_id(2).to(tl.int64)
    i_b, i_hq = i_bh // HQ, i_bh % HQ
    i_h = i_hq // NG
    if IS_VARLEN:
        i_tg = i_t
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        all = T
        T = eos - bos
        NT = tl.cdiv(T, BT)
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos, eos = i_b * T, i_b * T + T
        all = B * T.to(tl.int64)

    o_i = tl.arange(0, BT)
    o_t = min(i_t * BT + BT, T)
    m_s = o_i[:, None] >= o_i[None, :]

    o_tt = i_t * BT + tl.arange(0, BT)
    o_k = i_k * BK + tl.arange(0, BK)
    m_t = o_tt < T
    m_tk = m_t[:, None] & (o_k[None, :] < K)
    o_A = tl.arange(0, BT)
    m_AT = m_t[:, None] & (o_A[None, :] < BT)
    p_q = q + (bos*HQ+i_hq) * K + o_tt[:, None] * (HQ*K) + o_k[None, :]
    p_k = k + (bos*H+i_h) * K + o_tt[:, None] * (H*K) + o_k[None, :]
    p_A = A + ((i_k*all+bos)*HQ+i_hq)*BT + o_tt[:, None] * (HQ*BT) + o_A[None, :]

    # [BT, BK]
    b_q = tl.load(p_q, mask=m_tk, other=0.0)
    b_k = tl.load(p_k, mask=m_tk, other=0.0)
    # [BT, BT]
    b_A = tl.dot((b_q * scale).to(b_q.dtype), tl.trans(b_k))
    b_A = tl.where(m_s, b_A, 0.)
    tl.store(p_A, b_A.to(p_A.dtype.element_ty), mask=m_AT)

    b_dq = tl.zeros([BT, BK], dtype=tl.float32)
    b_dk = tl.zeros([BT, BK], dtype=tl.float32)
    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_tv = m_t[:, None] & (o_v[None, :] < V)
        m_h = (o_v[:, None] < V) & (o_k[None, :] < K)
        m_kv = (o_k[:, None] < K) & (o_v[None, :] < V)
        p_v = v + (bos*H+i_h)*V + o_tt[:, None] * (H*V) + o_v[None, :]
        p_g = g + (bos*H+i_h)*V + o_tt[:, None] * (H*V) + o_v[None, :]
        p_gn = g + (bos + o_t - 1) * H*V + i_h * V + o_v
        p_do = do + (bos*HQ+i_hq)*V + o_tt[:, None] * (HQ*V) + o_v[None, :]
        p_dv = dv + ((i_k*all+bos)*HQ+i_hq)*V + o_tt[:, None] * (HQ*V) + o_v[None, :]
        p_dg = dg + (bos*HQ+i_hq)*V + o_tt[:, None] * (HQ*V) + o_v[None, :]
        p_dgv = dgv+((i_k*all+bos)*HQ+i_hq)*V + o_tt[:, None] * (HQ*V) + o_v[None, :]
        p_h = h + (i_tg * H + i_h) * K*V + o_v[:, None] + o_k[None, :] * V
        p_dh = dh + (i_tg * HQ + i_hq) * K*V + o_k[:, None] * V + o_v[None, :]
        m_v = o_v < V

        # [BV,]
        b_gn = tl.load(p_gn, mask=m_v, other=0)
        # [BT, BV]
        b_v = tl.load(p_v, mask=m_tv, other=0.0)
        b_g = tl.load(p_g, mask=m_tv, other=0.0)
        b_gv = exp(b_gn[None, :] - b_g)
        # [BV, BK]
        b_h = tl.load(p_h, mask=m_h, other=0.0)
        # [BT, BV]
        b_do = tl.load(p_do, mask=m_tv, other=0.0)
        b_do = (b_do * exp(b_g) * scale).to(b_do.dtype)
        # [BK, BV]
        b_dh = tl.load(p_dh, mask=m_kv, other=0.0)
        # [BV]
        b_dg = tl.sum(tl.trans(b_h) * b_dh, 0) * exp(b_gn)

        b_dh = b_dh.to(b_k.dtype)
        # [BT, BK]
        b_dq = tl.dot(b_do, b_h.to(b_k.dtype), b_dq)
        b_dk = tl.dot((b_v * b_gv).to(b_v.dtype), tl.trans(b_dh), b_dk)
        # [BT, BV]
        b_dv = tl.dot(b_k, b_dh) * b_gv
        # [BV]
        b_dg += tl.sum(b_dv * b_v, 0)

        if i_k == 0:
            b_dgv = tl.load(p_dg, mask=m_tv, other=0.0) + b_dg[None, :]
        else:
            b_dgv = tl.zeros([BT, BV], dtype=tl.float32) + b_dg[None, :]

        tl.store(p_dgv, b_dgv.to(p_dgv.dtype.element_ty), mask=m_tv)
        tl.store(p_dv, b_dv.to(p_dv.dtype.element_ty), mask=m_tv)
    p_dA = dA + (bos*HQ + i_hq) * BT + o_tt[:, None] * (HQ*BT) + o_A[None, :]
    p_dq = dq + (bos*HQ + i_hq) * K + o_tt[:, None] * (HQ*K) + o_k[None, :]
    p_dk = dk + (bos*HQ + i_hq) * K + o_tt[:, None] * (HQ*K) + o_k[None, :]
    # [BT, BT]
    b_dA = tl.load(p_dA, mask=m_AT, other=0.0)
    # [BT, BK]
    b_dq = tl.dot(b_dA, b_k, b_dq)
    b_dk = tl.dot(tl.trans(b_dA).to(b_k.dtype), b_q, b_dk)

    tl.store(p_dq, b_dq.to(p_dq.dtype.element_ty), mask=m_tk)
    tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), mask=m_tk)


@triton.heuristics({
    'USE_GV': lambda args: args['gv'] is not None,
    'HAVE_GK': lambda args: args['dgk'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in NUM_WARPS
        for num_stages in [2, 3, 4]
    ],
    key=['H', 'K', 'V', 'BT', 'BK', 'BV', 'USE_GV'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_oja_bwd_kernel_dvwg_h(
    k,
    v,
    gv,
    h,
    dh,
    dk,
    dw,
    dv,
    dgv_last,
    dgk,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_GV: tl.constexpr,
    HAVE_GK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_v, i_t = unflatten_program_id(tl.cdiv(V, BV))
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_tg = i_t
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        NT = tl.cdiv(T, BT)
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos, eos = i_b * T, i_b * T + T

    # offset calculation
    k += (bos * H + i_h) * K
    v += (bos * H + i_h) * V
    gv += (bos * H + i_h) * V
    h += (i_tg * H + i_h).to(tl.int64) * K*V
    dh += (i_tg * H + i_h).to(tl.int64) * K*V
    dk += (bos * H + i_h) * K
    dw += (bos * H + i_h) * V
    dv += (bos * H + i_h) * V
    dgv_last += (bos * H + i_h) * V

    b_dvg = tl.zeros([BT, BV], dtype=tl.float32)
    b_dw = tl.zeros([BT, BV], dtype=tl.float32)
    b_dgv_last = tl.zeros([BV,], dtype=tl.float32)

    o_t = i_t * BT + tl.arange(0, BT)
    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    m_tv = (o_t[:, None] < T) & (o_v[None, :] < V)
    if USE_GV:
        p_gn = gv + (min(T, i_t * BT + BT) - 1) * H*V + o_v
        p_gv = gv + o_t[:, None] * (H*V) + o_v[None, :]
        b_gn = tl.load(p_gn, mask=m_v, other=0)
        b_gv = tl.load(p_gv, mask=m_tv, other=0.0)

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_tk = (o_t[:, None] < T) & (o_k[None, :] < K)
        m_kv = (o_k[:, None] < K) & (o_v[None, :] < V)
        p_k = k + o_t[:, None] * (H*K) + o_k[None, :]
        p_dk = dk + o_t[:, None] * (H*K) + o_k[None, :]
        p_h = h + o_k[:, None] * V + o_v[None, :]
        p_dh = dh + o_k[:, None] * V + o_v[None, :]
        b_k = tl.load(p_k, mask=m_tk, other=0.0)  # BT BK
        b_dk = tl.load(p_dk, mask=m_tk, other=0.0)  # BT BK
        b_h = tl.load(p_h, mask=m_kv, other=0.0)  # BK BV
        b_dh = tl.load(p_dh, mask=m_kv, other=0.0)  # BK BV

        b_dvg = tl.dot(b_k, b_dh.to(b_k.dtype), b_dvg)  # BT BK @ BK BV -> BT BV
        b_dw = tl.dot(b_dk.to(b_k.dtype), b_h.to(b_k.dtype), b_dw)  # BT BK @ BK BV -> BT BV
        b_dgv_last += tl.sum(b_h.to(tl.float32) * b_dh.to(tl.float32) * exp(b_gn), axis=0)

    if USE_GV:
        b_dv = b_dvg * exp(b_gn[None, :] - b_gv)

    p_v = v + o_t[:, None] * (H*V) + o_v[None, :]
    p_dv = dv + o_t[:, None] * (H*V) + o_v[None, :]
    p_dw = dw + o_t[:, None] * (H*V) + o_v[None, :]
    p_dgv_last = dgv_last + o_t[:, None] * (H*V) + o_v[None, :]
    b_v = tl.load(p_v, mask=m_tv, other=0.0)

    b_dgv_last += tl.sum(b_dv * b_v, axis=0)

    # reserved for GSA2
    if HAVE_GK:
        dgk += (bos * H + i_h) * V
        p_dgk = dgk + o_t[:, None] * (H*V) + o_v[None, :]
        b_dgk = tl.load(p_dgk, mask=m_tv, other=0.0)
        b_dgv_last = b_dgk + b_dgv_last[None, :]
    else:
        b_dgv_last = tl.zeros([BT, BV], dtype=tl.float32) + b_dgv_last[None, :]

    tl.store(p_dv, b_dv.to(p_dv.dtype.element_ty), mask=m_tv)
    tl.store(p_dw, -b_dw.to(p_dw.dtype.element_ty), mask=m_tv)
    tl.store(p_dgv_last, b_dgv_last.to(p_dgv_last.dtype.element_ty), mask=m_tv)


def chunk_oja_bwd_dvwg_h(
    k: torch.Tensor,
    v: torch.Tensor,
    h: torch.Tensor,
    dh: torch.Tensor,
    dk: torch.Tensor,
    gv: torch.Tensor | None = None,
    dgk: torch.Tensor | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

    B, T, H, K, V = *k.shape, v.shape[-1]
    BT = min(chunk_size, max(16, triton.next_power_of_2(T)))
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    CONST_TILING = 64 if check_shared_mem() else 32
    BK = min(max(triton.next_power_of_2(K), 16), CONST_TILING)
    BV = min(max(triton.next_power_of_2(V), 16), CONST_TILING)
    NV = triton.cdiv(V, BV)
    dv = torch.empty_like(v, dtype=torch.float)
    dw = torch.empty_like(v)
    dgv_last = torch.empty_like(gv)

    grid = (NV * NT, B * H)
    chunk_oja_bwd_kernel_dvwg_h[grid](
        k=k,
        v=v,
        gv=gv,
        h=h,
        dh=dh,
        dw=dw,
        dk=dk,
        dv=dv,
        dgv_last=dgv_last,
        dgk=dgk,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
        BK=BK,
        BV=BV,
    )
    return dv, dw, dgv_last
