# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
import triton
import triton.language as tl

from fla.ops.cp.context import _check_cp_device
from fla.ops.utils.cache import fla_cache_autotune
from fla.ops.utils.op import unflatten_program_id
from fla.utils import IS_NPU, autotune_cache_kwargs, check_shared_mem

CP_DOT_PRECISION = tl.constexpr('ieee' if IS_NPU else 'tf32x3')

_MERGE_CONFIGS = [
    triton.Config({'BV': BV}, num_warps=num_warps, num_stages=num_stages)
    for num_warps in [2, 4]
    for num_stages in ([1, 2, 3, 4] if check_shared_mem('ampere') else [1])
    for BV in ([16, 32, 64] if check_shared_mem('ada') else [16, 32])
]


def _prune_cp_configs(configs, nargs, **kwargs):
    args = {**nargs, **kwargs}
    # wide TF32x3 states need single-stage candidates to fit shared memory
    if args['K'] <= 128 and any(config.num_stages > 1 for config in configs):
        return [config for config in configs if config.num_stages > 1]
    return configs


def _prune_merge_configs(configs, named_args, **kwargs):
    args = {**named_args, **kwargs}
    K, V = args['K'], args['V']
    max_bv = max(16, triton.next_power_of_2(V))
    if K > 128:
        max_bv = min(max_bv, 32)
    configs = [
        c for c in configs
        if c.kwargs['BV'] <= max_bv and not (K > 128 and c.kwargs['BV'] >= 32 and c.num_warps < 4)
    ]
    # wide K > 128 merge loops load up to 16 [64, 64] fp32 tiles and need single-stage buffering
    if K <= 128 and any(c.num_stages > 1 for c in configs):
        configs = [c for c in configs if c.num_stages > 1]
    elif K > 128 and any(c.num_stages == 1 for c in configs):
        configs = [c for c in configs if c.num_stages == 1]
    return configs


@triton.jit
def _merge_state_strip(
    hm,
    b_h1,
    b_h2,
    b_h3,
    b_h4,
    o_v,
    K: tl.constexpr,
    V: tl.constexpr,
    K0: tl.constexpr,
):
    o_k = K0 + tl.arange(0, 64)
    m_k = o_k < K
    m_v = o_v < V
    stride = V + K
    p_h = hm + o_k[:, None] * stride + o_v[None, :]
    b_acc = tl.load(p_h, mask=m_k[:, None] & m_v[None, :], other=0.0).to(tl.float32)

    p_m = hm + V + o_k[:, None] * stride
    o_c1 = tl.arange(0, 64)
    b_m = tl.load(p_m + o_c1[None, :], mask=m_k[:, None] & (o_c1 < K)[None, :], other=0.0).to(tl.float32)
    b_acc = tl.dot(b_m, b_h1, b_acc, input_precision=CP_DOT_PRECISION)
    if K > 64:
        o_c2 = 64 + o_c1
        b_m = tl.load(p_m + o_c2[None, :], mask=m_k[:, None] & (o_c2 < K)[None, :], other=0.0).to(tl.float32)
        b_acc = tl.dot(b_m, b_h2, b_acc, input_precision=CP_DOT_PRECISION)
    if K > 128:
        o_c3 = 128 + o_c1
        b_m = tl.load(p_m + o_c3[None, :], mask=m_k[:, None] & (o_c3 < K)[None, :], other=0.0).to(tl.float32)
        b_acc = tl.dot(b_m, b_h3, b_acc, input_precision=CP_DOT_PRECISION)
    if K > 192:
        o_c4 = 192 + o_c1
        b_m = tl.load(p_m + o_c4[None, :], mask=m_k[:, None] & (o_c4 < K)[None, :], other=0.0).to(tl.float32)
        b_acc = tl.dot(b_m, b_h4, b_acc, input_precision=CP_DOT_PRECISION)
    return b_acc


@triton.jit
def _store_state(
    h,
    b_h1,
    b_h2,
    b_h3,
    b_h4,
    o_v,
    K: tl.constexpr,
    V: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
):
    m_v = o_v < V
    o_k1 = tl.arange(0, 64)
    m_k1 = o_k1 < K
    if STATE_V_FIRST:
        p_h1 = h + o_v[:, None] * K + o_k1[None, :]
        tl.store(p_h1, tl.trans(b_h1.to(p_h1.dtype.element_ty)), mask=m_v[:, None] & m_k1[None, :])
    else:
        p_h1 = h + o_k1[:, None] * V + o_v[None, :]
        tl.store(p_h1, b_h1.to(p_h1.dtype.element_ty), mask=m_k1[:, None] & m_v[None, :])
    if K > 64:
        o_k2 = 64 + o_k1
        m_k2 = o_k2 < K
        if STATE_V_FIRST:
            p_h2 = h + o_v[:, None] * K + o_k2[None, :]
            tl.store(p_h2, tl.trans(b_h2.to(p_h2.dtype.element_ty)), mask=m_v[:, None] & m_k2[None, :])
        else:
            p_h2 = h + o_k2[:, None] * V + o_v[None, :]
            tl.store(p_h2, b_h2.to(p_h2.dtype.element_ty), mask=m_k2[:, None] & m_v[None, :])
    if K > 128:
        o_k3 = 128 + o_k1
        m_k3 = o_k3 < K
        if STATE_V_FIRST:
            p_h3 = h + o_v[:, None] * K + o_k3[None, :]
            tl.store(p_h3, tl.trans(b_h3.to(p_h3.dtype.element_ty)), mask=m_v[:, None] & m_k3[None, :])
        else:
            p_h3 = h + o_k3[:, None] * V + o_v[None, :]
            tl.store(p_h3, b_h3.to(p_h3.dtype.element_ty), mask=m_k3[:, None] & m_v[None, :])
    if K > 192:
        o_k4 = 192 + o_k1
        m_k4 = o_k4 < K
        if STATE_V_FIRST:
            p_h4 = h + o_v[:, None] * K + o_k4[None, :]
            tl.store(p_h4, tl.trans(b_h4.to(p_h4.dtype.element_ty)), mask=m_v[:, None] & m_k4[None, :])
        else:
            p_h4 = h + o_k4[:, None] * V + o_v[None, :]
            tl.store(p_h4, b_h4.to(p_h4.dtype.element_ty), mask=m_k4[:, None] & m_v[None, :])


@triton.heuristics({
    'USE_H_SEQ_IDX': lambda args: args['h_seq_idx'] is not None,
})
@fla_cache_autotune(
    configs=_MERGE_CONFIGS,
    key=['HV', 'K', 'V', 'STATE_V_FIRST'],
    prune_configs_by={'early_config_prune': _prune_merge_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['num_ranks', 'rank'])
def chunk_cp_merge_kernel(
    h,
    ag_hm,
    num_ranks,
    rank,
    h_seq_idx,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    FORWARD: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    USE_H_SEQ_IDX: tl.constexpr,
    NUM_RANKS_ON_DEVICE: tl.constexpr,
):
    """Compose gathered affine summaries across contributing ranks into one boundary state."""
    i_v, i_h = unflatten_program_id(tl.cdiv(V, BV))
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

    stride_hm = V + K
    stride_hm_r = HV * K * stride_hm
    if USE_H_SEQ_IDX:
        h += tl.load(h_seq_idx).to(tl.int64) * (HV * K * V)
    if NUM_RANKS_ON_DEVICE:
        NR = tl.load(num_ranks).to(tl.int64)
    else:
        NR = num_ranks.to(tl.int64)
    rank = rank.to(tl.int64)
    h += i_h * (K * V)
    ag_hm += i_h * (K * stride_hm)

    b_h1 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 64:
        b_h2 = tl.zeros([64, BV], dtype=tl.float32)
    else:
        b_h2 = None
    if K > 128:
        b_h3 = tl.zeros([64, BV], dtype=tl.float32)
    else:
        b_h3 = None
    if K > 192:
        b_h4 = tl.zeros([64, BV], dtype=tl.float32)
    else:
        b_h4 = None

    if NR > 0:
        # skip M @ 0 on the first contributing rank
        if FORWARD:
            i_r0 = rank - NR
        else:
            i_r0 = rank + NR
        p_hm = ag_hm + i_r0 * stride_hm_r
        p_h1 = p_hm + o_k1[:, None] * stride_hm + o_v[None, :]
        b_h1 = tl.load(p_h1, mask=m_k1[:, None] & m_v[None, :], other=0.0).to(tl.float32)
        if K > 64:
            p_h2 = p_hm + o_k2[:, None] * stride_hm + o_v[None, :]
            b_h2 = tl.load(p_h2, mask=m_k2[:, None] & m_v[None, :], other=0.0).to(tl.float32)
        if K > 128:
            p_h3 = p_hm + o_k3[:, None] * stride_hm + o_v[None, :]
            b_h3 = tl.load(p_h3, mask=m_k3[:, None] & m_v[None, :], other=0.0).to(tl.float32)
        if K > 192:
            p_h4 = p_hm + o_k4[:, None] * stride_hm + o_v[None, :]
            b_h4 = tl.load(p_h4, mask=m_k4[:, None] & m_v[None, :], other=0.0).to(tl.float32)

        for i_s in range(1, NR):
            if FORWARD:
                i_r = rank - NR + i_s
            else:
                i_r = rank + NR - i_s
            p_hm = ag_hm + i_r * stride_hm_r
            b_n1 = _merge_state_strip(hm=p_hm, b_h1=b_h1, b_h2=b_h2, b_h3=b_h3, b_h4=b_h4, o_v=o_v, K=K, V=V, K0=0)
            if K > 64:
                b_n2 = _merge_state_strip(hm=p_hm, b_h1=b_h1, b_h2=b_h2, b_h3=b_h3, b_h4=b_h4, o_v=o_v, K=K, V=V, K0=64)
            if K > 128:
                b_n3 = _merge_state_strip(hm=p_hm, b_h1=b_h1, b_h2=b_h2, b_h3=b_h3, b_h4=b_h4, o_v=o_v, K=K, V=V, K0=128)
            if K > 192:
                b_n4 = _merge_state_strip(hm=p_hm, b_h1=b_h1, b_h2=b_h2, b_h3=b_h3, b_h4=b_h4, o_v=o_v, K=K, V=V, K0=192)
            b_h1 = b_n1
            if K > 64:
                b_h2 = b_n2
            if K > 128:
                b_h3 = b_n3
            if K > 192:
                b_h4 = b_n4

    _store_state(h=h, b_h1=b_h1, b_h2=b_h2, b_h3=b_h3, b_h4=b_h4, o_v=o_v, K=K, V=V, STATE_V_FIRST=STATE_V_FIRST)


@triton.heuristics({
    'USE_INITIAL_STATE': lambda args: args['h0'] is not None,
})
@fla_cache_autotune(
    configs=_MERGE_CONFIGS,
    key=['HV', 'K', 'V', 'STATE_V_FIRST'],
    prune_configs_by={'early_config_prune': _prune_merge_configs},
    **autotune_cache_kwargs,
)
@triton.jit
def chunk_cp_intracard_merge_kernel(
    h,
    hm,
    seq_offsets,
    h0_seq_ids,
    h0,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
):
    """Prefix-compose intra-card subsequence summaries into incoming states for later subsequences."""
    i_v, i_h, i_n = unflatten_program_id(tl.cdiv(V, BV), HV)
    bos = tl.load(seq_offsets + i_n).to(tl.int64)
    eos = tl.load(seq_offsets + i_n + 1).to(tl.int64)
    NS = eos - bos
    if NS <= 0:
        return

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

    stride_hm = V + K
    stride_hm_n = HV * K * stride_hm
    stride_h_n = HV * K * V
    hm += i_h * (K * stride_hm)
    h += i_h * (K * V)

    if USE_INITIAL_STATE:
        i_n0 = tl.load(h0_seq_ids + i_n).to(tl.int64)
        p_h0 = h0 + (i_n0 * HV + i_h) * (K * V)
        if STATE_V_FIRST:
            p_h0_1 = p_h0 + o_v[:, None] * K + o_k1[None, :]
            b_h1 = tl.trans(tl.load(p_h0_1, mask=m_v[:, None] & m_k1[None, :], other=0.0)).to(tl.float32)
        else:
            p_h0_1 = p_h0 + o_k1[:, None] * V + o_v[None, :]
            b_h1 = tl.load(p_h0_1, mask=m_k1[:, None] & m_v[None, :], other=0.0).to(tl.float32)
        if K > 64:
            if STATE_V_FIRST:
                p_h0_2 = p_h0 + o_v[:, None] * K + o_k2[None, :]
                b_h2 = tl.trans(tl.load(p_h0_2, mask=m_v[:, None] & m_k2[None, :], other=0.0)).to(tl.float32)
            else:
                p_h0_2 = p_h0 + o_k2[:, None] * V + o_v[None, :]
                b_h2 = tl.load(p_h0_2, mask=m_k2[:, None] & m_v[None, :], other=0.0).to(tl.float32)
        else:
            b_h2 = None
        if K > 128:
            if STATE_V_FIRST:
                p_h0_3 = p_h0 + o_v[:, None] * K + o_k3[None, :]
                b_h3 = tl.trans(tl.load(p_h0_3, mask=m_v[:, None] & m_k3[None, :], other=0.0)).to(tl.float32)
            else:
                p_h0_3 = p_h0 + o_k3[:, None] * V + o_v[None, :]
                b_h3 = tl.load(p_h0_3, mask=m_k3[:, None] & m_v[None, :], other=0.0).to(tl.float32)
        else:
            b_h3 = None
        if K > 192:
            if STATE_V_FIRST:
                p_h0_4 = p_h0 + o_v[:, None] * K + o_k4[None, :]
                b_h4 = tl.trans(tl.load(p_h0_4, mask=m_v[:, None] & m_k4[None, :], other=0.0)).to(tl.float32)
            else:
                p_h0_4 = p_h0 + o_k4[:, None] * V + o_v[None, :]
                b_h4 = tl.load(p_h0_4, mask=m_k4[:, None] & m_v[None, :], other=0.0).to(tl.float32)
        else:
            b_h4 = None
        start = 0
    else:
        # skip M @ 0 on the first subsequence when no initial state is supplied
        p_hm = hm + bos * stride_hm_n
        p_h1 = p_hm + o_k1[:, None] * stride_hm + o_v[None, :]
        b_h1 = tl.load(p_h1, mask=m_k1[:, None] & m_v[None, :], other=0.0).to(tl.float32)
        if K > 64:
            p_h2 = p_hm + o_k2[:, None] * stride_hm + o_v[None, :]
            b_h2 = tl.load(p_h2, mask=m_k2[:, None] & m_v[None, :], other=0.0).to(tl.float32)
        else:
            b_h2 = None
        if K > 128:
            p_h3 = p_hm + o_k3[:, None] * stride_hm + o_v[None, :]
            b_h3 = tl.load(p_h3, mask=m_k3[:, None] & m_v[None, :], other=0.0).to(tl.float32)
        else:
            b_h3 = None
        if K > 192:
            p_h4 = p_hm + o_k4[:, None] * stride_hm + o_v[None, :]
            b_h4 = tl.load(p_h4, mask=m_k4[:, None] & m_v[None, :], other=0.0).to(tl.float32)
        else:
            b_h4 = None
        p_out = h + bos * stride_h_n
        _store_state(h=p_out, b_h1=b_h1, b_h2=b_h2, b_h3=b_h3, b_h4=b_h4, o_v=o_v, K=K, V=V, STATE_V_FIRST=STATE_V_FIRST)
        start = 1

    for i_s in range(start, NS):
        i_ns = bos + i_s
        p_hm = hm + i_ns * stride_hm_n
        b_n1 = _merge_state_strip(hm=p_hm, b_h1=b_h1, b_h2=b_h2, b_h3=b_h3, b_h4=b_h4, o_v=o_v, K=K, V=V, K0=0)
        if K > 64:
            b_n2 = _merge_state_strip(hm=p_hm, b_h1=b_h1, b_h2=b_h2, b_h3=b_h3, b_h4=b_h4, o_v=o_v, K=K, V=V, K0=64)
        if K > 128:
            b_n3 = _merge_state_strip(hm=p_hm, b_h1=b_h1, b_h2=b_h2, b_h3=b_h3, b_h4=b_h4, o_v=o_v, K=K, V=V, K0=128)
        if K > 192:
            b_n4 = _merge_state_strip(hm=p_hm, b_h1=b_h1, b_h2=b_h2, b_h3=b_h3, b_h4=b_h4, o_v=o_v, K=K, V=V, K0=192)
        b_h1 = b_n1
        if K > 64:
            b_h2 = b_n2
        if K > 128:
            b_h3 = b_n3
        if K > 192:
            b_h4 = b_n4
        p_out = h + i_ns * stride_h_n
        _store_state(h=p_out, b_h1=b_h1, b_h2=b_h2, b_h3=b_h3, b_h4=b_h4, o_v=o_v, K=K, V=V, STATE_V_FIRST=STATE_V_FIRST)


def chunk_cp_merge(
    h: torch.Tensor,
    ag_hm: torch.Tensor,
    num_ranks: int | torch.Tensor,
    rank: int,
    state_v_first: bool = False,
    forward: bool = True,
    h_seq_idx: torch.Tensor | None = None,
    use_graph: bool = False,
) -> None:
    """Merge gathered affine summaries into a rank's boundary state."""
    _check_cp_device(h.device)
    _, HV, K, VK = ag_hm.shape
    V = VK - K

    def grid(meta):
        return (triton.cdiv(V, meta['BV']) * HV,)

    chunk_cp_merge_kernel[grid](
        h=h,
        ag_hm=ag_hm,
        num_ranks=num_ranks,
        rank=rank,
        h_seq_idx=h_seq_idx,
        HV=HV,
        K=K,
        V=V,
        FORWARD=forward,
        STATE_V_FIRST=state_v_first,
        NUM_RANKS_ON_DEVICE=use_graph,
    )


def chunk_cp_intracard_merge(
    hm: torch.Tensor,
    seq_offsets: torch.Tensor,
    h0_seq_ids: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    state_v_first: bool = False,
) -> torch.Tensor:
    """Merge prefix summaries for split sequences into incoming states for later subsequences."""
    _check_cp_device(hm.device)
    num_prefixes, HV, K, VK = hm.shape
    V = VK - K
    shape = (num_prefixes, HV, V, K) if state_v_first else (num_prefixes, HV, K, V)
    h = hm.new_empty(shape, dtype=torch.float32)
    num_seqs = len(seq_offsets) - 1
    if num_prefixes == 0 or num_seqs == 0:
        return h
    if initial_state is not None:
        assert h0_seq_ids is not None, "h0_seq_ids is required when initial_state is provided"

    def grid(meta):
        return (triton.cdiv(V, meta['BV']) * HV * num_seqs,)

    chunk_cp_intracard_merge_kernel[grid](
        h=h,
        hm=hm,
        seq_offsets=seq_offsets,
        h0_seq_ids=h0_seq_ids,
        h0=initial_state,
        HV=HV,
        K=K,
        V=V,
        STATE_V_FIRST=state_v_first,
    )
    return h
