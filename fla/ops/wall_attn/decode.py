# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
#
# Wall attention, contributed by Tilde Research (Timor Averbuch, Dhruv Pai).
# Heavily modified from fla/ops/gated_oja_rule/chunk.py.
"""Wall cached decode kernel and pre-rescaled KV-cache builder."""

import torch
import triton
import triton.language as tl

from fla.backends import dispatch
from fla.ops.utils.op import exp2, log2
from fla.utils import autotune_cache_kwargs, check_shared_mem

WALL_DECODE_AUTOTUNE_CONFIGS = [
    triton.Config({'BT': BT}, num_warps=nw, num_stages=ns)
    for BT in (16, 32)
    for nw in (2, 4, 8)
    for ns in (2, 3)
]


@triton.autotune(
    configs=WALL_DECODE_AUTOTUNE_CONFIGS,
    key=['KV_CHUNKS_BUCKET', 'K', 'V', 'HQ', 'H', 'C'],
    **autotune_cache_kwargs,
)
@triton.heuristics({
    'USE_SINK_BIAS': lambda args: args['sink_bias'] is not None,
    'USE_SCALAR_G': lambda args: args['g_scalar_cumsum'] is not None,
    'USE_WINDOW': lambda args: args['W'] is not None,
    'PACKED_SEQ': lambda args: (
        args['s_ktt'] == args['HQ'] * args['K']
        and args['s_vt'] == args['H'] * args['V']
        and args['s_rc'] == args['HQ'] * args['K']
        and (args['g_scalar_cumsum'] is None or args['s_gt'] == args['HQ'])
    ),
})
@triton.jit(do_not_specialize=['T_kv', 'NC', 'KV_CHUNKS_BUCKET'])
def parallel_wall_attn_decode_kernel(
    q,                # [B, T_q, HQ, K]
    k_tilde,          # [B, T_kv, HQ, K]  pre-rescaled keys (per-Q-head)
    v,                # [B, T_kv, H,  V]
    o,                # [B, T_q, HQ, V]
    p_curr,           # [B, T_q, HQ, K]
    r_cache,          # [B, NC,  HQ, K]  per-chunk anchors
    g_scalar_cumsum,  # [B, T_kv, HQ] or None  (cache-side scalar cumsum; query-side at tail)
    sink_bias,        # [HQ] or None
    lse,              # [B, T_q, HQ]
    scale,
    s_qb,
    s_qt,
    s_qh,
    s_ktb,
    s_ktt,
    s_kth,
    s_vb,
    s_vt,
    s_vh,
    s_pb,
    s_pt,
    s_ph,
    s_rb,
    s_rc,
    s_rh,
    s_gb,
    s_gt,
    s_gh,
    s_sb,
    T_q,
    T_kv,
    NC,
    KV_CHUNKS_BUCKET,
    W: tl.constexpr,
    B: tl.constexpr,
    H: tl.constexpr,
    HQ: tl.constexpr,
    G: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    C: tl.constexpr,
    USE_SINK_BIAS: tl.constexpr,
    USE_SCALAR_G: tl.constexpr,
    USE_WINDOW: tl.constexpr,
    PACKED_SEQ: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    NV, NT = tl.cdiv(V, BV), tl.cdiv(T_q, BT)
    i_v, i_t, i_bh = pid % NV, ((pid // NV) % NT).to(tl.int64), (pid // (NV * NT)).to(tl.int64)
    i_b, i_hq = i_bh // HQ, i_bh % HQ
    i_h = i_hq // G
    RCP_LN2: tl.constexpr = 1.4426950216

    bos_q = (i_b * T_q).to(tl.int64)

    o_q = i_t * BT + tl.arange(0, BT)
    # queries occupy the last T_q positions of the cache
    o_q_global = T_kv - T_q + o_q
    o_d = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    m_q = o_q < T_q
    p_q = q + i_b * s_qb + i_hq * s_qh + o_q[:, None] * s_qt + o_d[None, :]
    p_pq = p_curr + i_b * s_pb + i_hq * s_ph + o_q[:, None] * s_pt + o_d[None, :]
    p_o = o + (bos_q * HQ + i_hq) * V + o_q[:, None] * (HQ * V) + o_v[None, :]
    p_lse = lse + bos_q * HQ + i_hq + o_q * HQ

    b_q = tl.load(p_q, mask=m_q[:, None] & (o_d[None, :] < K), other=0.0)
    b_pq = tl.load(p_pq, mask=m_q[:, None] & (o_d[None, :] < K), other=0.0).to(tl.float32)

    if USE_SCALAR_G:
        g_base = g_scalar_cumsum + i_b * s_gb + i_hq * s_gh
        b_cq = tl.load(g_base + o_q_global * s_gt, mask=m_q, other=0).to(tl.float32)

    if USE_SINK_BIAS:
        b_sink_bias = tl.load(sink_bias + i_hq * s_sb).to(tl.float32) * RCP_LN2

    b_o = tl.zeros([BT, BV], dtype=tl.float32)
    b_m = tl.full([BT], float('-inf'), dtype=tl.float32)
    b_acc = tl.zeros([BT], dtype=tl.float32)

    r_base = r_cache + i_b * s_rb + i_hq * s_rh
    kt_base = k_tilde + i_b * s_ktb + i_hq * s_kth
    v_base = v + i_b * s_vb + i_h * s_vh
    stride_rc = (HQ * K) if PACKED_SEQ else s_rc
    stride_ktt = (HQ * K) if PACKED_SEQ else s_ktt
    stride_vt = (H * V) if PACKED_SEQ else s_vt
    stride_gt = HQ if PACKED_SEQ else s_gt

    i_end = tl.minimum(T_kv, T_kv - T_q + (i_t + 1) * BT)
    i_start = tl.maximum((T_kv - T_q + i_t * BT - W + 1) // BS * BS, 0) if USE_WINDOW else 0

    for i_s in range(i_start, i_end, BS):
        i_c = i_s // C
        o_k = (i_s + tl.arange(0, BS)).to(tl.int64)
        m_k = o_k < T_kv
        o_c = (i_c + tl.arange(0, 1)).to(tl.int64)
        p_r = r_base + o_c[:, None] * stride_rc + o_d[None, :]
        b_R = tl.load(p_r, mask=(o_c[:, None] < NC) & (o_d[None, :] < K), other=0.0).to(tl.float32)
        # dot in the cache's dtype: the rescale runs in fp32, so casting down to the
        # (range-safe) storage dtype here loses only mantissa, matching training.
        b_q_til = (b_q.to(tl.float32) * exp2(b_pq - b_R)).to(k_tilde.dtype.element_ty)

        p_kt = kt_base + o_k[None, :] * stride_ktt + o_d[:, None]
        p_v = v_base + o_k[:, None] * stride_vt + o_v[None, :]
        b_kt = tl.load(p_kt, mask=(o_d[:, None] < K) & m_k[None, :], other=0.0)
        b_v = tl.load(p_v, mask=m_k[:, None] & (o_v[None, :] < V), other=0.0)

        b_s = tl.dot(b_q_til, b_kt) * scale * RCP_LN2

        if USE_SCALAR_G:
            b_ck = tl.load(g_base + o_k * stride_gt, mask=m_k, other=0).to(tl.float32)
            b_s += b_cq[:, None] - b_ck[None, :]

        m_s = m_k[None, :] & (o_k[None, :] <= o_q_global[:, None])
        if USE_WINDOW:
            m_s = m_s & (o_q_global[:, None] - o_k[None, :] < W)
        b_s = tl.where(m_s, b_s, float('-inf'))

        b_m, b_mp = tl.maximum(b_m, tl.max(b_s, 1)), b_m
        b_mw = tl.where(b_m == float('-inf'), 0., b_m)
        b_r = exp2(b_mp - b_mw)
        b_p = exp2(b_s - b_mw[:, None])
        b_acc = b_acc * b_r + tl.sum(b_p, 1)
        b_o = b_o * b_r[:, None] + tl.dot(b_p.to(b_v.dtype), b_v)

    if USE_SINK_BIAS:
        b_m = tl.where(b_m == float('-inf'), 0., b_m)
        b_acc += exp2(b_sink_bias - b_m)

    b_o = b_o / b_acc[:, None]
    b_m += log2(b_acc)
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_q[:, None] & (o_v[None, :] < V))
    if i_v == 0:
        tl.store(p_lse, b_m.to(p_lse.dtype.element_ty), mask=m_q)


@dispatch('wall_attn')
def parallel_wall_attn_decoding(
    q: torch.Tensor,
    v: torch.Tensor,
    p_curr: torch.Tensor,
    k_tilde: torch.Tensor,
    r_cache: torch.Tensor,
    sink_bias: torch.Tensor | None,
    scale: float,
    cache_chunk_size: int,
    g_scalar_cumsum: torch.Tensor | None = None,
    window_size: int | None = None,
):
    r"""Wall decode with a pre-rescaled KV cache.

    Use this directly from modeling code; it does NOT share a signature with
    `parallel_wall_attn_fwd`. The caller is responsible for picking which to
    call (e.g. training vs. cached generation).

    Shapes:
        q        : ``[B, T_q,  HQ, K]``  current queries
        v        : ``[B, T_kv, H,  V]``  cached values (standard layout)
        p_curr   : ``[B, T_q,  HQ, K]``  per-channel prefix at the current rows
        k_tilde  : ``[B, T_kv, HQ, K]``  pre-rescaled keys (see `build_wall_kv_cache`)
        r_cache  : ``[B, NC,   HQ, K]``  per-chunk anchors, ``NC = ceil(T_kv / C)``
        g_scalar_cumsum : ``[B, T_kv, HQ]`` or ``None``  optional FoX-style scalar gate

    The queries are the last ``T_q`` tokens of the cache:
    query ``i`` attends to positions up to ``T_kv - T_q + i``,
    limited to the last ``window_size`` positions when provided.

    Returns ``(o, lse)`` with ``o.shape == [B, T_q, HQ, V]``.
    """
    C = cache_chunk_size
    B, T_q, HQ, K = q.shape
    _, T_kv, H, V = v.shape
    NC = r_cache.shape[1]
    G = HQ // H
    # the bucket selects an autotune config; exact T_kv determines the causal bounds
    KV_CHUNKS_BUCKET = triton.next_power_of_2(max(1, triton.cdiv(T_kv, C)))

    if k_tilde.shape != (B, T_kv, HQ, K):
        raise ValueError(f"k_tilde shape {k_tilde.shape} != expected {(B, T_kv, HQ, K)}")
    if r_cache.shape != (B, NC, HQ, K):
        raise ValueError(f"r_cache shape {r_cache.shape} != expected {(B, NC, HQ, K)}")
    if p_curr.shape != (B, T_q, HQ, K):
        raise ValueError(f"p_curr shape {p_curr.shape} != expected {(B, T_q, HQ, K)}")
    if g_scalar_cumsum is not None and g_scalar_cumsum.shape != (B, T_kv, HQ):
        raise ValueError(f"g_scalar_cumsum shape {g_scalar_cumsum.shape} != expected {(B, T_kv, HQ)}")
    if T_kv > NC * C:
        raise ValueError(f"NC*C ({NC * C}) < T_kv ({T_kv}); cache anchors do not cover cache")
    if HQ % H != 0:
        raise ValueError(f"HQ ({HQ}) must be divisible by H ({H})")

    for t in (q, v, p_curr, k_tilde, r_cache):
        if t.stride(-1) != 1:
            raise ValueError("decode tensors must be contiguous in the last (K or V) dim")
    if g_scalar_cumsum is not None and g_scalar_cumsum.stride(-1) != 1:
        raise ValueError("g_scalar_cumsum must be contiguous in the last dim")

    if check_shared_mem('hopper', q.device.index):
        BK = min(256, max(16, triton.next_power_of_2(K)))
        BV = min(256, max(16, triton.next_power_of_2(V)))
    elif check_shared_mem('ampere', q.device.index):
        BK = min(256, max(16, triton.next_power_of_2(K)))
        BV = min(128, max(16, triton.next_power_of_2(V)))
    else:
        BK = min(256, max(16, triton.next_power_of_2(K)))
        BV = min(64, max(16, triton.next_power_of_2(V)))
    NV = triton.cdiv(V, BV)
    assert triton.cdiv(K, BK) == 1, "decode kernel requires K <= 256"

    o = torch.empty(B, T_q, HQ, V, dtype=v.dtype, device=q.device)
    lse = torch.empty(B, T_q, HQ, dtype=torch.float, device=q.device)

    s_gb, s_gt, s_gh = (
        (g_scalar_cumsum.stride(0), g_scalar_cumsum.stride(1), g_scalar_cumsum.stride(2))
        if g_scalar_cumsum is not None
        else (0, 0, 0)
    )
    s_sb = sink_bias.stride(0) if sink_bias is not None else 0

    def grid(meta):
        return (NV * triton.cdiv(T_q, meta['BT']) * B * HQ,)
    parallel_wall_attn_decode_kernel[grid](
        q=q,
        k_tilde=k_tilde,
        v=v,
        o=o,
        p_curr=p_curr,
        r_cache=r_cache,
        g_scalar_cumsum=g_scalar_cumsum,
        sink_bias=sink_bias,
        lse=lse,
        scale=scale,
        s_qb=q.stride(0),
        s_qt=q.stride(1),
        s_qh=q.stride(2),
        s_ktb=k_tilde.stride(0),
        s_ktt=k_tilde.stride(1),
        s_kth=k_tilde.stride(2),
        s_vb=v.stride(0),
        s_vt=v.stride(1),
        s_vh=v.stride(2),
        s_pb=p_curr.stride(0),
        s_pt=p_curr.stride(1),
        s_ph=p_curr.stride(2),
        s_rb=r_cache.stride(0),
        s_rc=r_cache.stride(1),
        s_rh=r_cache.stride(2),
        s_gb=s_gb,
        s_gt=s_gt,
        s_gh=s_gh,
        s_sb=s_sb,
        T_q=T_q,
        T_kv=T_kv,
        NC=NC,
        KV_CHUNKS_BUCKET=KV_CHUNKS_BUCKET,
        W=window_size,
        B=B,
        H=H,
        HQ=HQ,
        G=G,
        K=K,
        V=V,
        BS=C,
        BK=BK,
        BV=BV,
        C=C,
    )
    return o, lse


def build_wall_kv_cache(
    k: torch.Tensor,         # [B, T, H, K]
    g_cumsum: torch.Tensor,  # [B, T, HQ, K]   per-channel prefix P = cumsum(log_2 g)
    chunk_size: int,
    *,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Build a pre-rescaled Wall KV cache.

    Returns ``(k_tilde, r_cache)`` where, for each chunk ``c`` of size ``C``:
        ``R_c          = P[chunk_start_c]``                     ``[B, HQ, K]``
        ``k_tilde[j]   = k[j] * exp2(R_{c(j)} - P[j])``         ``[B, T, HQ, K]``
        ``r_cache[c]   = R_c``                                  ``[B, NC, HQ, K]``

    ``k_tilde`` is per-Q-head (carries the gate). Values are unchanged and
    should be cached as-is. ``g_cumsum`` is the same prefix tensor passed to
    the training forward.
    """
    if k.dim() != 4:
        raise ValueError("k must be [B, T, H, K]")
    if g_cumsum.dim() != 4:
        raise ValueError("g_cumsum must be [B, T, HQ, K]")
    B, T, H, K = k.shape
    _, _, HQ, _ = g_cumsum.shape
    if g_cumsum.shape[:2] != (B, T) or g_cumsum.shape[-1] != K:
        raise ValueError(f"g_cumsum shape {g_cumsum.shape} incompatible with k {k.shape}")
    if HQ % H != 0:
        raise ValueError(f"HQ ({HQ}) must be divisible by H ({H})")
    G = HQ // H
    NC = triton.cdiv(T, chunk_size)
    out_dtype = out_dtype if out_dtype is not None else k.dtype

    # Per-Q-head broadcast of k along the HQ axis (GQA: each KV head feeds G query heads).
    k_q = k.repeat_interleave(G, dim=2)  # [B, T, HQ, K]

    # Per-chunk reference R_c = P[chunk_start, :] for each batch / head.
    # Pad T up to NC*chunk_size with the last row (rescaler will be exp2(0)=1 for tail).
    chunk_starts = torch.arange(NC, device=k.device) * chunk_size
    chunk_starts = chunk_starts.clamp(max=T - 1)
    r_cache = g_cumsum[:, chunk_starts, :, :].contiguous()  # [B, NC, HQ, K]

    # Per-token R(j) = R_{c(j)}
    token_chunk = torch.arange(T, device=k.device) // chunk_size  # [T]
    r_per_token = r_cache[:, token_chunk, :, :]  # [B, T, HQ, K]

    k_tilde = (k_q.to(torch.float32) * torch.exp2(r_per_token.to(torch.float32) - g_cumsum.to(torch.float32)))

    return k_tilde.to(out_dtype).contiguous(), r_cache
