# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
import triton
import triton.language as tl

from fla.ops.utils.cumsum import chunk_global_cumsum
from fla.ops.utils.op import exp, exp2, log2
from fla.utils import autotune_cache_kwargs, check_shared_mem, get_multiprocessor_count, input_guard

_RCP_LN2: tl.constexpr = tl.constexpr(1.4426950408889634)


@triton.heuristics({
    'USE_G': lambda args: args['g_cumsum'] is not None,
    'USE_SINK_BIAS': lambda args: args['sink_bias'] is not None,
})
@triton.autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [1, 2, 4] + ([] if check_shared_mem('hopper') else [8])
        for num_stages in [2, 3, 4, 5]
    ],
    key=['H', 'G', 'K', 'V', 'W', 'BK', 'BV', 'USE_G', 'USE_SINK_BIAS'],
    **autotune_cache_kwargs,
)
@triton.jit
def naive_attn_decoding_kernel(
    q,
    k,
    v,
    o,
    g_cumsum,
    sink_bias,
    scale,
    cu_seqlens,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    HQ: tl.constexpr,
    G: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    W: tl.constexpr,
    BS: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_SINK_BIAS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    NV = tl.cdiv(V, BV)
    i_v, i_bh = pid % NV, (pid // NV).to(tl.int64)
    i_b, i_hq = i_bh // HQ, i_bh % HQ
    i_h = i_hq // G

    bos, eos = tl.load(cu_seqlens + i_b).to(tl.int64), tl.load(cu_seqlens + i_b + 1).to(tl.int64)
    if W is not None:
        bos = tl.maximum(bos, eos - W)
    T = eos - bos

    o_d = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    p_q = q + i_bh * K + o_d
    p_o = o + i_bh * V + o_v

    b_q = tl.load(p_q, mask=o_d < K, other=0.0)
    if b_q.dtype == tl.float16:
        # Keep the scaled query and the QK reduction in FP32.
        b_q = b_q.to(tl.float32)
    b_q = (b_q * scale).to(b_q.dtype)

    b_o = tl.zeros([BV], dtype=tl.float32)

    b_m = tl.full([1], float('-inf'), dtype=tl.float32)
    b_acc = tl.zeros([1], dtype=tl.float32)

    if USE_G:
        p_g = g_cumsum + bos * HQ + i_hq + (T - 1) * HQ
        b_gq = tl.load(p_g, mask=T > 0, other=0.0).to(tl.float32)
    else:
        b_gq = None

    if USE_SINK_BIAS:
        b_sink_bias = tl.load(sink_bias + i_hq).to(tl.float32)
    else:
        b_sink_bias = None

    for i_s in range(0, T, BS):
        o_k = (i_s + tl.arange(0, BS)).to(tl.int64)
        m_k = o_k < T
        p_k = k + (bos * H + i_h) * K + o_k[:, None] * (H*K) + o_d[None, :]
        p_v = v + (bos * H + i_h) * V + o_k[:, None] * (H*V) + o_v[None, :]
        # [BK, BS]
        b_k = tl.load(p_k, mask=m_k[:, None] & (o_d[None, :] < K), other=0.0)
        # [BS, BV]
        b_v = tl.load(p_v, mask=m_k[:, None] & (o_v[None, :] < V), other=0.0)
        # [BT, BS]
        b_s = tl.sum(b_q[None, :] * b_k, 1)

        b_s = tl.where(m_k, b_s, float('-inf'))

        if USE_G:
            p_gk = g_cumsum + bos * HQ + i_hq + o_k * HQ
            b_gk = tl.load(p_gk, mask=m_k, other=0.0).to(tl.float32)
            b_s += b_gq - b_gk
        # [BT, BS]
        b_m, b_mp = tl.maximum(b_m, tl.max(b_s)), b_m
        b_r = exp(b_mp - b_m)
        # [BT, BS]
        b_p = exp(b_s - b_m)

        # [BT]
        b_acc = b_acc * b_r + tl.sum(b_p, 0)
        # [BT, BV]
        b_o = b_o * b_r + tl.sum(b_p[:, None] * b_v, 0)
        b_mp = b_m

    if USE_SINK_BIAS:
        # keep the sink-bias merge finite when masking leaves a row with no valid key.
        b_m = tl.where(b_m == float('-inf'), 0., b_m)
        b_acc += exp(b_sink_bias - b_m)
    b_o = b_o / tl.where(T > 0, b_acc, 1.)
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=o_v < V)


@triton.heuristics({
    'USE_G': lambda args: args['g_cumsum'] is not None,
    'USE_SINK_BIAS': lambda args: args['sink_bias'] is not None,
})
@triton.autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [2, 4]
        for num_stages in [2, 3, 4]
    ],
    key=['H', 'G', 'K', 'V', 'W', 'BS', 'BK', 'BV', 'BG', 'SPLIT', 'USE_G', 'USE_SINK_BIAS'],
    **autotune_cache_kwargs,
)
@triton.jit
def gqa_attn_decoding_kernel(
    q, k, v, o, o_part, lse_part, g_cumsum, sink_bias, scale, cu_seqlens,
    H: tl.constexpr, HQ: tl.constexpr, G: tl.constexpr,
    K: tl.constexpr, V: tl.constexpr, W: tl.constexpr,
    BS: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr,
    BG: tl.constexpr, NS: tl.constexpr, SPLIT: tl.constexpr,
    USE_G: tl.constexpr, USE_SINK_BIAS: tl.constexpr,
):
    i_v, i_g = tl.program_id(0), tl.program_id(1)
    pid = tl.program_id(2).to(tl.int64)
    if SPLIT:
        i_s, tmp = pid % NS, pid // NS
        i_h, i_b = tmp % H, tmp // H
    else:
        i_s, i_h, i_b = 0, pid % H, pid // H

    bos = tl.load(cu_seqlens + i_b).to(tl.int64)
    eos = tl.load(cu_seqlens + i_b + 1).to(tl.int64)
    if W is not None:
        bos = tl.maximum(bos, eos - W)
    T_seq = eos - bos

    o_g = i_g * BG + tl.arange(0, BG)
    m_g = o_g < G
    o_hq = i_h * G + o_g
    o_d, o_v = tl.arange(0, BK), i_v * BV + tl.arange(0, BV)
    m_d, m_v = o_d < K, o_v < V

    if T_seq <= 0:
        if not SPLIT:
            p_o = o + (i_b * HQ + o_hq[:, None]) * V + o_v[None, :]
            tl.store(p_o, tl.zeros([BG, BV], dtype=p_o.dtype.element_ty), mask=m_g[:, None] & m_v[None, :])
        return

    if SPLIT:
        chunk = tl.cdiv(tl.cdiv(T_seq, NS), BS) * BS
        lo = i_s * chunk
        if lo >= T_seq:
            return
        hi = tl.minimum(T_seq, lo + chunk)
    else:
        lo, hi = 0, T_seq

    # Pack query heads sharing a KV head so each K/V tile is loaded once per group.
    b_q = tl.load(q + (i_b * HQ + o_hq[:, None]) * K + o_d[None, :], mask=m_g[:, None] & m_d[None, :], other=0.0)
    scale_log2 = scale * _RCP_LN2
    b_gq = (
        tl.load(g_cumsum + (bos + T_seq - 1) * HQ + o_hq, mask=m_g, other=0.0).to(tl.float32) * _RCP_LN2
        if USE_G else None
    )

    b_o = tl.zeros([BG, BV], dtype=tl.float32)
    b_m = tl.full([BG], float('-inf'), dtype=tl.float32)
    b_acc = tl.zeros([BG], dtype=tl.float32)
    base_k, base_v = (bos * H + i_h) * K, (bos * H + i_h) * V

    for start in range(lo, hi, BS):
        o_k = (start + tl.arange(0, BS)).to(tl.int64)
        m_k = o_k < hi
        b_k = tl.load(k + base_k + o_k[:, None] * (H * K) + o_d[None, :], mask=m_k[:, None] & m_d[None, :], other=0.0)
        b_v = tl.load(v + base_v + o_k[:, None] * (H * V) + o_v[None, :], mask=m_k[:, None] & m_v[None, :], other=0.0)
        b_s = tl.dot(b_q, tl.trans(b_k)) * scale_log2
        if USE_G:
            p_gk = g_cumsum + (bos + o_k[:, None]) * HQ + o_hq[None, :]
            b_gk = tl.load(p_gk, mask=m_k[:, None] & m_g[None, :], other=0.0).to(tl.float32) * _RCP_LN2
            b_s = b_s + (b_gq[:, None] - tl.trans(b_gk))
        b_s = tl.where(m_k[None, :], b_s, float('-inf'))
        b_m_new = tl.maximum(b_m, tl.max(b_s, axis=1))
        b_r = exp2(b_m - b_m_new)
        b_p = exp2(b_s - b_m_new[:, None])
        b_acc = b_acc * b_r + tl.sum(b_p, axis=1)
        b_o = tl.dot(b_p.to(b_v.dtype), b_v, acc=b_o * b_r[:, None])
        b_m = b_m_new

    if SPLIT:
        b_o = b_o / tl.where(b_acc > 0.0, b_acc, 1.0)[:, None]
        pos = (i_b * HQ + o_hq) * NS + i_s
        tl.store(o_part + pos[:, None] * V + o_v[None, :], b_o, mask=m_g[:, None] & m_v[None, :])
        if i_v == 0:
            tl.store(lse_part + pos, b_m + log2(b_acc), mask=m_g)
    else:
        if USE_SINK_BIAS:
            b_sink = tl.load(sink_bias + o_hq, mask=m_g, other=float('-inf')).to(tl.float32) * _RCP_LN2
            b_m_all = tl.maximum(b_m, b_sink)
            b_r = exp2(b_m - b_m_all)
            b_o = b_o * b_r[:, None]
            b_acc = b_acc * b_r + exp2(b_sink - b_m_all)
        b_o = b_o / tl.where(b_acc > 0.0, b_acc, 1.0)[:, None]
        p_o = o + (i_b * HQ + o_hq[:, None]) * V + o_v[None, :]
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_g[:, None] & m_v[None, :])


@triton.heuristics({'USE_G': lambda args: args['g_cumsum'] is not None})
@triton.autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [2, 4]
        for num_stages in [2, 3, 4]
    ],
    key=['H', 'G', 'K', 'V', 'W', 'BS', 'BK', 'BV', 'USE_G'],
    **autotune_cache_kwargs,
)
@triton.jit
def split_attn_decoding_kernel(
    q, k, v, o_part, lse_part, g_cumsum, scale, cu_seqlens,
    H: tl.constexpr, HQ: tl.constexpr, G: tl.constexpr,
    K: tl.constexpr, V: tl.constexpr, W: tl.constexpr,
    BS: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr,
    NS: tl.constexpr, USE_G: tl.constexpr,
):
    i_v = tl.program_id(0)
    pid = tl.program_id(1).to(tl.int64)
    i_s, i_bh = pid % NS, pid // NS
    i_b, i_hq = i_bh // HQ, i_bh % HQ
    i_h = i_hq // G

    bos = tl.load(cu_seqlens + i_b).to(tl.int64)
    eos = tl.load(cu_seqlens + i_b + 1).to(tl.int64)
    if W is not None:
        bos = tl.maximum(bos, eos - W)
    T_seq = eos - bos
    if T_seq <= 0:
        return

    chunk = tl.cdiv(tl.cdiv(T_seq, NS), BS) * BS
    lo = i_s * chunk
    if lo >= T_seq:
        return
    hi = tl.minimum(T_seq, lo + chunk)

    o_d, o_v = tl.arange(0, BK), i_v * BV + tl.arange(0, BV)
    m_d, m_v = o_d < K, o_v < V
    b_q = tl.load(q + i_bh * K + o_d, mask=m_d, other=0.0)
    if b_q.dtype == tl.float16:
        b_q = b_q.to(tl.float32)
    b_q = (b_q * scale).to(b_q.dtype)
    b_gq = tl.load(g_cumsum + (bos + T_seq - 1) * HQ + i_hq).to(tl.float32) if USE_G else None

    b_o = tl.zeros([BV], dtype=tl.float32)
    b_m = tl.full([1], float('-inf'), dtype=tl.float32)
    b_acc = tl.zeros([1], dtype=tl.float32)
    base_k, base_v = (bos * H + i_h) * K, (bos * H + i_h) * V

    for start in range(lo, hi, BS):
        o_k = (start + tl.arange(0, BS)).to(tl.int64)
        m_k = o_k < hi
        b_k = tl.load(k + base_k + o_k[:, None] * (H * K) + o_d[None, :], mask=m_k[:, None] & m_d[None, :], other=0.0)
        b_v = tl.load(v + base_v + o_k[:, None] * (H * V) + o_v[None, :], mask=m_k[:, None] & m_v[None, :], other=0.0)
        b_s = tl.sum(b_q[None, :] * b_k, 1)
        if USE_G:
            b_gk = tl.load(g_cumsum + (bos + o_k) * HQ + i_hq, mask=m_k, other=0.0).to(tl.float32)
            b_s = b_s + (b_gq - b_gk)
        b_s = tl.where(m_k, b_s * _RCP_LN2, float('-inf'))
        b_m_new = tl.maximum(b_m, tl.max(b_s))
        b_r = exp2(b_m - b_m_new)
        b_p = exp2(b_s - b_m_new)
        b_acc = b_acc * b_r + tl.sum(b_p, 0)
        b_o = b_o * b_r + tl.sum(b_p[:, None] * b_v, 0)
        b_m = b_m_new

    b_o = b_o / tl.where(b_acc > 0.0, b_acc, 1.0)
    pos = i_bh * NS + i_s
    tl.store(o_part + pos * V + o_v, b_o, mask=m_v)
    if i_v == 0:
        tl.store(lse_part + pos + tl.arange(0, 1), b_m + log2(b_acc))


@triton.heuristics({'USE_SINK_BIAS': lambda args: args['sink_bias'] is not None})
@triton.jit
def attn_decoding_merge_kernel(
    o_part, lse_part, o, sink_bias, cu_seqlens,
    HQ: tl.constexpr, V: tl.constexpr, W: tl.constexpr,
    BS: tl.constexpr, BV: tl.constexpr, NS: tl.constexpr, NS_PAD: tl.constexpr,
    USE_SINK_BIAS: tl.constexpr,
):
    i_v = tl.program_id(0)
    row = tl.program_id(1).to(tl.int64)
    i_b, i_hq = row // HQ, row % HQ

    bos = tl.load(cu_seqlens + i_b).to(tl.int64)
    eos = tl.load(cu_seqlens + i_b + 1).to(tl.int64)
    if W is not None:
        bos = tl.maximum(bos, eos - W)
    T_seq = eos - bos

    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    p_out = o + row * V + o_v
    if T_seq <= 0:
        tl.store(p_out, tl.zeros([BV], dtype=p_out.dtype.element_ty), mask=m_v)
        return

    chunk = tl.cdiv(tl.cdiv(T_seq, NS), BS) * BS
    num_splits = tl.cdiv(T_seq, chunk)
    s = tl.arange(0, NS_PAD)
    m_s = s < num_splits
    pos = row * NS + s
    b_lse = tl.load(lse_part + pos, mask=m_s, other=float('-inf'))
    b_m = tl.max(b_lse, axis=0)
    if USE_SINK_BIAS:
        b_sink = tl.load(sink_bias + i_hq).to(tl.float32) * _RCP_LN2
        b_m_all = tl.maximum(b_m, b_sink)
        b_w = tl.where(m_s, exp2(b_lse - b_m_all), 0.0)
        b_norm = tl.sum(b_w, axis=0) + exp2(b_sink - b_m_all)
    else:
        b_w = tl.where(m_s, exp2(b_lse - b_m), 0.0)
        b_norm = tl.sum(b_w, axis=0)

    b_po = tl.load(o_part + pos[:, None] * V + o_v[None, :], mask=m_s[:, None] & m_v[None, :], other=0.0)
    b_out = tl.sum(b_po * b_w[:, None], axis=0) / tl.where(b_norm > 0.0, b_norm, 1.0)
    tl.store(p_out, b_out.to(p_out.dtype.element_ty), mask=m_v)


def _choose_num_splits(
    N: int, T: int, window_size: int | None, BS: int, base_ctas: int, sm_count: int, allow_skew_split: bool,
) -> int:
    max_t = min(T, window_size) if window_size is not None else T
    avg_t = T // max(1, N)
    if max_t <= 2 * BS or (avg_t <= 2 * BS and max_t <= 8 * BS):
        return 1
    target = max(1, (2 * sm_count + base_ctas - 1) // base_ctas)
    cap_avg = max(1, avg_t // (2 * BS))
    ns = max(target, 4) if (allow_skew_split and avg_t >= 512 and base_ctas <= 4 * sm_count) else target
    ns = min(32, max(1, min(ns, max(cap_avg, target))))
    return min(ns, max(1, (max_t + BS - 1) // BS))


@input_guard
def attn_decoding_one_step(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None = None,
    scale: float | None = None,
    cu_seqlens: torch.LongTensor = None,
    do_gate_scale: bool = False,
    *,
    window_size: int | None = None,
    sink_bias: torch.Tensor | None = None,
):
    r"""
    Args:
        q (torch.Tensor):
            query of shape `[1, B, HQ, K]`.
        k (torch.Tensor):
            keys of shape `[1, T, H, K]`.
            GQA will be applied if HQ is divisible by H. T is the cumulative length for all batch.
        v (torch.Tensor):
            values of shape `[1, T, H, V]`.
        g (Optional[torch.Tensor]):
            log decay factors of shape `[1, T, HQ]`. Default: `None`.
        scale (Optional[float]):
            Scale factor for attention scores.
            If not provided, it will default to `1 / sqrt(K)`. Default: `None`.
        cu_seqlens (torch.LongTensor):
            Cumulative sequence lengths of shape `[B+1]` used for variable-length training,
            consistent with the FlashAttention API.
        do_gate_scale (bool):
            Whether to scale the gate by `scale`. Default: `False`.
        window_size (Optional[int]):
            Sliding window size. If provided, each query attends to at most the last `window_size`
            keys of its sequence (equivalent to `parallel_attn(..., window_size=window_size)`).
            `window_size=0` attends to no keys (zero output). Default: `None`.
        sink_bias (Optional[torch.Tensor]):
            Optional learnable per-head attention sink bias of shape `[HQ]`. Default: `None`.

    Returns:
        o (torch.Tensor):
            output of shape `[1, B, HQ, V]`.
    """
    assert cu_seqlens is not None, "The cu_seqlens must be provided for varlen decoding."
    if window_size is not None and window_size < 0:
        raise ValueError("window_size must be nonnegative")
    B, T, H, K, V = *k.shape, v.shape[-1]
    N = len(cu_seqlens) - 1
    HQ = q.shape[2]
    if H == 0 or HQ % H != 0:
        raise ValueError(f"The number of query heads ({HQ}) must be divisible by the number of key/value heads ({H}).")
    G = HQ // H
    if scale is None:
        scale = K ** -0.5
    if sink_bias is not None:
        assert sink_bias.shape == (HQ,), "sink_bias must have shape [HQ]"

    BK = max(triton.next_power_of_2(K), 16)
    if check_shared_mem('hopper', q.device.index):
        BS = min(64, max(16, triton.next_power_of_2(max(T, 16))))
        BV = min(256, max(16, triton.next_power_of_2(V)))
    elif check_shared_mem('ampere', q.device.index):
        BS = min(32, max(16, triton.next_power_of_2(max(T, 16))))
        BV = min(128, max(16, triton.next_power_of_2(V)))
    else:
        BS = min(32, max(16, triton.next_power_of_2(max(T, 16))))
        BV = min(64, max(16, triton.next_power_of_2(V)))
    g_cumsum = chunk_global_cumsum(
        g,
        cu_seqlens=cu_seqlens,
        scale=scale if do_gate_scale else None,
        output_dtype=torch.float32,
    ) if g is not None else None
    NV = triton.cdiv(V, BV)
    o = torch.empty(*q.shape[:-1], V, dtype=v.dtype, device=q.device)
    if N == 0:
        return o

    sm_count = get_multiprocessor_count(q.device.index)
    avg_t = T // max(1, N)
    use_gqa_dot = (
        G >= 2 and T > BS
        and q.dtype in (torch.bfloat16, torch.float16)
        and k.dtype == q.dtype and v.dtype == q.dtype
        and K >= 16 and V >= 16
    )

    if use_gqa_dot:
        BG = 16
        NG = triton.cdiv(G, BG)
        NS = _choose_num_splits(N, T, window_size, BS, N * H * NG * NV, sm_count, allow_skew_split=True)
        if NS == 1:
            gqa_attn_decoding_kernel[(NV, NG, N * H)](
                q=q, k=k, v=v, o=o, o_part=o, lse_part=o, g_cumsum=g_cumsum, sink_bias=sink_bias,
                scale=scale, cu_seqlens=cu_seqlens, H=H, HQ=HQ, G=G, K=K, V=V, W=window_size,
                BS=BS, BK=BK, BV=BV, BG=BG, NS=1, SPLIT=False,
            )
            return o
        o_part = torch.empty((N, HQ, NS, V), dtype=torch.float32, device=q.device)
        lse_part = torch.empty((N, HQ, NS), dtype=torch.float32, device=q.device)
        gqa_attn_decoding_kernel[(NV, NG, N * H * NS)](
            q=q, k=k, v=v, o=o, o_part=o_part, lse_part=lse_part, g_cumsum=g_cumsum, sink_bias=None,
            scale=scale, cu_seqlens=cu_seqlens, H=H, HQ=HQ, G=G, K=K, V=V, W=window_size,
            BS=BS, BK=BK, BV=BV, BG=BG, NS=NS, SPLIT=True,
        )
        attn_decoding_merge_kernel[(NV, N * HQ)](
            o_part=o_part, lse_part=lse_part, o=o, sink_bias=sink_bias, cu_seqlens=cu_seqlens,
            HQ=HQ, V=V, W=window_size, BS=BS, BV=BV, NS=NS, NS_PAD=triton.next_power_of_2(NS), num_warps=2,
        )
        return o

    max_t = min(T, window_size) if window_size is not None else T
    NS = _choose_num_splits(N, T, window_size, BS, N * HQ * NV, sm_count, allow_skew_split=False) if avg_t >= 512 and max_t >= 512 else 1
    if NS > 1:
        o_part = torch.empty((N, HQ, NS, V), dtype=torch.float32, device=q.device)
        lse_part = torch.empty((N, HQ, NS), dtype=torch.float32, device=q.device)
        split_attn_decoding_kernel[(NV, N * HQ * NS)](
            q=q, k=k, v=v, o_part=o_part, lse_part=lse_part, g_cumsum=g_cumsum,
            scale=scale, cu_seqlens=cu_seqlens, H=H, HQ=HQ, G=G, K=K, V=V, W=window_size,
            BS=BS, BK=BK, BV=BV, NS=NS,
        )
        attn_decoding_merge_kernel[(NV, N * HQ)](
            o_part=o_part, lse_part=lse_part, o=o, sink_bias=sink_bias, cu_seqlens=cu_seqlens,
            HQ=HQ, V=V, W=window_size, BS=BS, BV=BV, NS=NS, NS_PAD=triton.next_power_of_2(NS), num_warps=2,
        )
        return o

    grid = (NV * N * HQ,)
    naive_attn_decoding_kernel[grid](
        q=q,
        k=k,
        v=v,
        o=o,
        g_cumsum=g_cumsum,
        sink_bias=sink_bias,
        scale=scale,
        cu_seqlens=cu_seqlens,
        B=B,
        T=T,
        H=H,
        HQ=HQ,
        G=G,
        K=K,
        V=V,
        W=window_size,
        BS=BS,
        BK=BK,
        BV=BV,
    )
    return o
