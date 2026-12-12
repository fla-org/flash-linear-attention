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
def _zero_state(K: tl.constexpr, BV: tl.constexpr):
    b_h1 = tl.zeros([64, BV], dtype=tl.float32)
    b_h2 = tl.zeros([64, BV], dtype=tl.float32) if K > 64 else 0
    b_h3 = tl.zeros([64, BV], dtype=tl.float32) if K > 128 else 0
    b_h4 = tl.zeros([64, BV], dtype=tl.float32) if K > 192 else 0
    return b_h1, b_h2, b_h3, b_h4


@triton.jit
def _load_state_strip(h, o_v, K: tl.constexpr, V: tl.constexpr, K0: tl.constexpr, STATE_V_FIRST: tl.constexpr):
    o_k = K0 + tl.arange(0, 64)
    m_k, m_v = o_k < K, o_v < V
    if STATE_V_FIRST:
        p_h = h + o_v[:, None] * K + o_k[None, :]
        return tl.trans(tl.load(p_h, mask=m_v[:, None] & m_k[None, :], other=0.0)).to(tl.float32)
    p_h = h + o_k[:, None] * V + o_v[None, :]
    return tl.load(p_h, mask=m_k[:, None] & m_v[None, :], other=0.0).to(tl.float32)


@triton.jit
def _load_state(h, o_v, K: tl.constexpr, V: tl.constexpr, STATE_V_FIRST: tl.constexpr):
    b_h1 = _load_state_strip(h, o_v, K, V, 0, STATE_V_FIRST)
    b_h2 = _load_state_strip(h, o_v, K, V, 64, STATE_V_FIRST) if K > 64 else 0
    b_h3 = _load_state_strip(h, o_v, K, V, 128, STATE_V_FIRST) if K > 128 else 0
    b_h4 = _load_state_strip(h, o_v, K, V, 192, STATE_V_FIRST) if K > 192 else 0
    return b_h1, b_h2, b_h3, b_h4


@triton.jit
def _store_state_strip(h, b_h, o_v, K: tl.constexpr, V: tl.constexpr, K0: tl.constexpr, STATE_V_FIRST: tl.constexpr):
    o_k = K0 + tl.arange(0, 64)
    m_k, m_v = o_k < K, o_v < V
    if STATE_V_FIRST:
        p_h = h + o_v[:, None] * K + o_k[None, :]
        tl.store(p_h, tl.trans(b_h.to(p_h.dtype.element_ty)), mask=m_v[:, None] & m_k[None, :])
    else:
        p_h = h + o_k[:, None] * V + o_v[None, :]
        tl.store(p_h, b_h.to(p_h.dtype.element_ty), mask=m_k[:, None] & m_v[None, :])


@triton.jit
def _store_state(h, b_h1, b_h2, b_h3, b_h4, o_v, K: tl.constexpr, V: tl.constexpr, STATE_V_FIRST: tl.constexpr):
    _store_state_strip(h, b_h1, o_v, K, V, 0, STATE_V_FIRST)
    if K > 64:
        _store_state_strip(h, b_h2, o_v, K, V, 64, STATE_V_FIRST)
    if K > 128:
        _store_state_strip(h, b_h3, o_v, K, V, 128, STATE_V_FIRST)
    if K > 192:
        _store_state_strip(h, b_h4, o_v, K, V, 192, STATE_V_FIRST)


@triton.jit
def _load_h_local_strip(hm, o_v, K: tl.constexpr, V: tl.constexpr, K0: tl.constexpr):
    o_k = K0 + tl.arange(0, 64)
    p_h = hm + o_k[:, None] * (V + K) + o_v[None, :]
    return tl.load(p_h, mask=(o_k < K)[:, None] & (o_v < V)[None, :], other=0.0).to(tl.float32)


@triton.jit
def _load_h_local(hm, o_v, K: tl.constexpr, V: tl.constexpr):
    b_h1 = _load_h_local_strip(hm, o_v, K, V, 0)
    b_h2 = _load_h_local_strip(hm, o_v, K, V, 64) if K > 64 else 0
    b_h3 = _load_h_local_strip(hm, o_v, K, V, 128) if K > 128 else 0
    b_h4 = _load_h_local_strip(hm, o_v, K, V, 192) if K > 192 else 0
    return b_h1, b_h2, b_h3, b_h4


@triton.jit
def _merge_state_strip(hm, b_h1, b_h2, b_h3, b_h4, o_v, K: tl.constexpr, V: tl.constexpr, K0: tl.constexpr):
    o_k = K0 + tl.arange(0, 64)
    m_k = o_k < K
    stride = V + K
    p_m = hm + V + o_k[:, None] * stride
    o_c = tl.arange(0, 64)
    b_m = tl.load(p_m + o_c[None, :], mask=m_k[:, None] & (o_c < K)[None, :], other=0.0).to(tl.float32)
    b_acc = tl.dot(b_m, b_h1, input_precision=CP_DOT_PRECISION)
    if K > 64:
        o_c2 = 64 + o_c
        b_m = tl.load(p_m + o_c2[None, :], mask=m_k[:, None] & (o_c2 < K)[None, :], other=0.0).to(tl.float32)
        b_acc = tl.dot(b_m, b_h2, b_acc, input_precision=CP_DOT_PRECISION)
    if K > 128:
        o_c3 = 128 + o_c
        b_m = tl.load(p_m + o_c3[None, :], mask=m_k[:, None] & (o_c3 < K)[None, :], other=0.0).to(tl.float32)
        b_acc = tl.dot(b_m, b_h3, b_acc, input_precision=CP_DOT_PRECISION)
    if K > 192:
        o_c4 = 192 + o_c
        b_m = tl.load(p_m + o_c4[None, :], mask=m_k[:, None] & (o_c4 < K)[None, :], other=0.0).to(tl.float32)
        b_acc = tl.dot(b_m, b_h4, b_acc, input_precision=CP_DOT_PRECISION)
    # add h_local after the dots so the yielded state stays in UB on Ascend NPU
    return b_acc + _load_h_local_strip(hm, o_v, K, V, K0)


@triton.jit
def _merge_state(hm, b_h1, b_h2, b_h3, b_h4, o_v, K: tl.constexpr, V: tl.constexpr):
    b_n1 = _merge_state_strip(hm, b_h1, b_h2, b_h3, b_h4, o_v, K, V, 0)
    b_n2 = _merge_state_strip(hm, b_h1, b_h2, b_h3, b_h4, o_v, K, V, 64) if K > 64 else 0
    b_n3 = _merge_state_strip(hm, b_h1, b_h2, b_h3, b_h4, o_v, K, V, 128) if K > 128 else 0
    b_n4 = _merge_state_strip(hm, b_h1, b_h2, b_h3, b_h4, o_v, K, V, 192) if K > 192 else 0
    return b_n1, b_n2, b_n3, b_n4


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

    stride_hm_r = HV * K * (V + K)
    if USE_H_SEQ_IDX:
        h += tl.load(h_seq_idx).to(tl.int64) * (HV * K * V)
    NR = tl.load(num_ranks).to(tl.int64) if NUM_RANKS_ON_DEVICE else num_ranks.to(tl.int64)
    rank = rank.to(tl.int64)
    h += i_h * (K * V)
    ag_hm += i_h * (K * (V + K))

    b_h1, b_h2, b_h3, b_h4 = _zero_state(K, BV)
    if NR > 0:
        # skip M @ 0 on the first contributing rank
        i_r0 = rank - NR if FORWARD else rank + NR
        b_h1, b_h2, b_h3, b_h4 = _load_h_local(ag_hm + i_r0 * stride_hm_r, o_v, K, V)
        for i_s in range(1, NR):
            i_r = rank - NR + i_s if FORWARD else rank + NR - i_s
            b_h1, b_h2, b_h3, b_h4 = _merge_state(ag_hm + i_r * stride_hm_r, b_h1, b_h2, b_h3, b_h4, o_v, K, V)

    _store_state(h, b_h1, b_h2, b_h3, b_h4, o_v, K, V, STATE_V_FIRST)


@triton.heuristics({
    'USE_INITIAL_STATE': lambda args: args['h0'] is not None,
    'HAS_INIT_OFFSETS': lambda args: args['init_offsets'] is not None,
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
    init_offsets,
    h0_seq_ids,
    h0,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    HAS_INIT_OFFSETS: tl.constexpr,
):
    """Prefix-compose intra-card subsequence summaries into incoming states for later subsequences."""
    i_v, i_h, i_n = unflatten_program_id(tl.cdiv(V, BV), HV)
    bos = tl.load(seq_offsets + i_n).to(tl.int64)
    eos = tl.load(seq_offsets + i_n + 1).to(tl.int64)
    if HAS_INIT_OFFSETS:
        out_bos = tl.load(init_offsets + i_n).to(tl.int64)
        NS = eos - bos - 1
    else:
        out_bos = bos
        NS = eos - bos
    if NS <= 0:
        return

    o_v = i_v * BV + tl.arange(0, BV)
    stride_hm_n = HV * K * (V + K)
    stride_h_n = HV * K * V
    hm += i_h * (K * (V + K))
    h += i_h * (K * V)

    if USE_INITIAL_STATE:
        i_n0 = tl.load(h0_seq_ids + i_n).to(tl.int64)
        b_h1, b_h2, b_h3, b_h4 = _load_state(h0 + (i_n0 * HV + i_h) * (K * V), o_v, K, V, STATE_V_FIRST)
        b_h1, b_h2, b_h3, b_h4 = _merge_state(hm + bos * stride_hm_n, b_h1, b_h2, b_h3, b_h4, o_v, K, V)
    else:
        # skip M @ 0 on the first subsequence when no initial state is supplied
        b_h1, b_h2, b_h3, b_h4 = _load_h_local(hm + bos * stride_hm_n, o_v, K, V)

    # store the incoming loop state before the next merge so the iter_arg stays 2D on Ascend NPU
    for i_s in range(1, NS):
        _store_state(h + (out_bos + i_s - 1) * stride_h_n, b_h1, b_h2, b_h3, b_h4, o_v, K, V, STATE_V_FIRST)
        b_h1, b_h2, b_h3, b_h4 = _merge_state(hm + (bos + i_s) * stride_hm_n, b_h1, b_h2, b_h3, b_h4, o_v, K, V)
    _store_state(h + (out_bos + NS - 1) * stride_h_n, b_h1, b_h2, b_h3, b_h4, o_v, K, V, STATE_V_FIRST)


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
    assert K <= 256, f"K={K} exceeds max supported state width 256"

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
    init_offsets: torch.Tensor | None = None,
    num_outputs: int | None = None,
) -> torch.Tensor:
    """Merge prefix summaries for split sequences into incoming states for later subsequences."""
    _check_cp_device(hm.device)
    num_summaries, HV, K, VK = hm.shape
    V = VK - K
    assert K <= 256, f"K={K} exceeds max supported state width 256"
    out_count = num_summaries if num_outputs is None else num_outputs
    shape = (out_count, HV, V, K) if state_v_first else (out_count, HV, K, V)
    h = hm.new_empty(shape, dtype=torch.float32)
    num_seqs = len(seq_offsets) - 1
    if out_count == 0 or num_seqs == 0:
        return h
    if initial_state is not None:
        assert h0_seq_ids is not None, "h0_seq_ids is required when initial_state is provided"

    def grid(meta):
        return (triton.cdiv(V, meta['BV']) * HV * num_seqs,)

    chunk_cp_intracard_merge_kernel[grid](
        h=h,
        hm=hm,
        seq_offsets=seq_offsets,
        init_offsets=init_offsets,
        h0_seq_ids=h0_seq_ids,
        h0=initial_state,
        HV=HV,
        K=K,
        V=V,
        STATE_V_FIRST=state_v_first,
    )
    return h
