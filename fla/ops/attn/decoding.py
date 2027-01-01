# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
import triton
import triton.language as tl

from fla.ops.utils.constant import RCP_LN2
from fla.ops.utils.cumsum import chunk_global_cumsum
from fla.ops.utils.op import exp, exp2, log2
from fla.utils import IS_NVIDIA_HOPPER, autotune_cache_kwargs, check_shared_mem, get_multiprocessor_count, input_guard

_RCP_LN2 = tl.constexpr(RCP_LN2)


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
    # A warp count tuned for a small batch can underfill a larger grid.
    key=['N_BUCKET', 'H', 'G', 'K', 'V', 'W', 'BK', 'BV', 'SPLIT', 'USE_G', 'USE_SINK_BIAS'],
    **autotune_cache_kwargs,
)
@triton.jit
def naive_attn_decoding_kernel(
    q,
    k,
    v,
    o,
    o_part,
    lse_part,
    g_cumsum,
    sink_bias,
    scale,
    cu_seqlens,
    T,
    N_BUCKET: tl.constexpr,
    H: tl.constexpr,
    HQ: tl.constexpr,
    G: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    W: tl.constexpr,
    BS: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NS: tl.constexpr,
    SPLIT: tl.constexpr,
    USE_G: tl.constexpr,
    USE_SINK_BIAS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    if SPLIT:
        i_split, pid = pid % NS, pid // NS
    NV = tl.cdiv(V, BV)
    i_v, i_bh = pid % NV, (pid // NV).to(tl.int64)
    i_b, i_hq = i_bh // HQ, i_bh % HQ
    i_h = i_hq // G

    bos, eos = tl.load(cu_seqlens + i_b).to(tl.int64), tl.load(cu_seqlens + i_b + 1).to(tl.int64)
    if W is not None:
        bos = tl.maximum(bos, eos - W)
    T = eos - bos
    if SPLIT:
        chunk = tl.cdiv(tl.cdiv(T, NS), BS) * BS
        lo = i_split * chunk
        if lo >= T:
            return
        hi = tl.minimum(T, lo + chunk)
    else:
        lo, hi = 0, T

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

    for i_s in range(lo, hi, BS):
        o_k = (i_s + tl.arange(0, BS)).to(tl.int64)
        m_k = o_k < hi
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

    if SPLIT:
        pos = i_bh * NS + i_split
        tl.store(o_part + pos * V + o_v, b_o / b_acc, mask=o_v < V)
        if i_v == 0:
            tl.store(lse_part + pos + tl.arange(0, 1), b_m * _RCP_LN2 + log2(b_acc))
        return

    if USE_SINK_BIAS:
        # keep the sink-bias merge finite when masking leaves a row with no valid key.
        b_m = tl.where(b_m == float('-inf'), 0., b_m)
        b_acc += exp(b_sink_bias - b_m)
    b_o = b_o / tl.where(T > 0, b_acc, 1.)
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=o_v < V)


@triton.heuristics({'USE_G': lambda args: args['g_cumsum'] is not None})
@triton.autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [2, 4]
        for num_stages in [2, 3, 4]
    ],
    key=['H', 'G', 'K', 'V', 'W', 'BS', 'BK', 'BV', 'BG', 'USE_G'],
    **autotune_cache_kwargs,
)
@triton.jit
def gqa_attn_decoding_kernel(
    q, k, v, o_part, lse_part, g_cumsum, scale, cu_seqlens,
    H: tl.constexpr, HQ: tl.constexpr, G: tl.constexpr,
    K: tl.constexpr, V: tl.constexpr, W: tl.constexpr,
    BS: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr,
    BG: tl.constexpr, NS: tl.constexpr, USE_G: tl.constexpr,
):
    i_v, i_g = tl.program_id(0), tl.program_id(1)
    pid = tl.program_id(2).to(tl.int64)
    i_s, tmp = pid % NS, pid // NS
    i_h, i_b = tmp % H, tmp // H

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

    chunk = tl.cdiv(tl.cdiv(T_seq, NS), BS) * BS
    lo = i_s * chunk
    if lo >= T_seq:
        return
    hi = tl.minimum(T_seq, lo + chunk)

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
        # Keep the probabilities and the weighted value reduction in FP32.
        b_o = tl.dot(b_p, b_v.to(tl.float32), acc=b_o * b_r[:, None], input_precision='ieee')
        b_m = b_m_new

    b_o = b_o / tl.where(b_acc > 0.0, b_acc, 1.0)[:, None]
    pos = (i_b * HQ + o_hq) * NS + i_s
    tl.store(o_part + pos[:, None] * V + o_v[None, :], b_o, mask=m_g[:, None] & m_v[None, :])
    if i_v == 0:
        tl.store(lse_part + pos, b_m + log2(b_acc), mask=m_g)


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
            Cumulative KV sequence lengths of shape `[B+1]`, with one query at the end of each sequence.
        do_gate_scale (bool):
            Whether to apply gate scale. Default: `False`. If `True`, the attention scale will also be applied
            to the gating bias term in Forgetting Transformer or PaTH-FoX.
        window_size (int, Optional):
            Number of most recent keys attended to in each sequence, including the current token.
            Must be nonnegative; zero returns zeros. Default: `None` (all keys).
        sink_bias (Optional[torch.Tensor]):
            Per-query-head attention-sink bias logits of shape `[HQ]` — one
            learnable scalar per query head, as introduced by GPT-OSS.
            Augments the softmax denominator without contributing to the output.

    Returns:
        o (torch.Tensor):
            Outputs of shape `[1, B, HQ, V]`.
    """
    assert cu_seqlens is not None, "The cu_seqlens must be provided for varlen decoding"
    if window_size is not None and window_size < 0:
        raise ValueError("window_size must be nonnegative")
    _, T, H, K, V = *k.shape, v.shape[-1]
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
        BS = min(64, max(16, triton.next_power_of_2(T)))
        BV = min(256, max(16, triton.next_power_of_2(V)))
    elif check_shared_mem('ampere', q.device.index):
        BS = min(32, max(16, triton.next_power_of_2(T)))
        BV = min(128, max(16, triton.next_power_of_2(V)))
    else:
        BS = min(32, max(16, triton.next_power_of_2(T)))
        BV = min(64, max(16, triton.next_power_of_2(V)))
    g_cumsum = chunk_global_cumsum(
        g,
        cu_seqlens=cu_seqlens,
        scale=scale if do_gate_scale else None,
        output_dtype=torch.float32,
    ) if g is not None else None
    NV = triton.cdiv(V, BV)
    o = torch.empty(*q.shape[:-1], V, dtype=v.dtype, device=q.device)
    if N == 0 or HQ == 0 or V == 0:
        return o

    # At short context lengths a second launch costs more than splitting saves.
    # Use the mean length to avoid a device readback of individual offsets.
    avg_t = T // N
    if window_size is not None:
        avg_t = min(avg_t, window_size)
    NS = 1
    if (
        avg_t >= 768 and IS_NVIDIA_HOPPER
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and min(K, V) >= 16 and N * HQ <= 65535
    ):
        BG = 16
        NG = triton.cdiv(G, BG)
        base_ctas = N * NV * H * NG
        sm_count = get_multiprocessor_count(q.device.index)
        # Small groups reuse fewer KV loads and fill the device sooner.
        # Once the packed grid is large enough, keep the single-stage path.
        if base_ctas <= sm_count * (4 if G >= 4 else 1):
            target = triton.cdiv(2 * sm_count, base_ctas)
            if G > 1:
                target = max(target, 4)
            max_t = min(T, window_size) if window_size is not None else T
            NS = min(target, 32, triton.cdiv(max_t, BS))

    o_part = o.new_empty((N, HQ, NS, V), dtype=torch.float32) if NS > 1 else None
    lse_part = o.new_empty((N, HQ, NS), dtype=torch.float32) if NS > 1 else None

    if NS > 1 and G > 1:
        gqa_attn_decoding_kernel[(NV, NG, N * H * NS)](
            q=q,
            k=k,
            v=v,
            o_part=o_part,
            lse_part=lse_part,
            g_cumsum=g_cumsum,
            scale=scale,
            cu_seqlens=cu_seqlens,
            H=H,
            HQ=HQ,
            G=G,
            K=K,
            V=V,
            W=window_size,
            BS=BS,
            BK=BK,
            BV=BV,
            BG=BG,
            NS=NS,
        )
    else:
        naive_attn_decoding_kernel[(NV * N * HQ * NS,)](
            q=q,
            k=k,
            v=v,
            o=o,
            o_part=o_part,
            lse_part=lse_part,
            g_cumsum=g_cumsum,
            sink_bias=sink_bias if NS == 1 else None,
            scale=scale,
            cu_seqlens=cu_seqlens,
            N_BUCKET=triton.next_power_of_2(N),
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
            NS=NS,
            SPLIT=NS > 1,
        )
    if NS > 1:
        attn_decoding_merge_kernel[(NV, N * HQ)](
            o_part=o_part,
            lse_part=lse_part,
            o=o,
            sink_bias=sink_bias,
            cu_seqlens=cu_seqlens,
            HQ=HQ,
            V=V,
            W=window_size,
            BS=BS,
            BV=BV,
            NS=NS,
            NS_PAD=triton.next_power_of_2(NS),
            num_warps=2,
        )
    return o
