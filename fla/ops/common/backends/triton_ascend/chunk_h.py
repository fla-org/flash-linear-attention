# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""GLA state kernels for Ascend NPU.

Both kernels compute `NT = tl.cdiv(T, BT)` in-kernel and iterate a dynamic
`range(NT)` loop, matching the mainline kernels. The host wrappers split packed
variable-length inputs into individual sequences.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from fla.backends import TritonAscendBackend, register
from fla.ops.common.chunk_h import chunk_bwd_dh, chunk_fwd_h
from fla.ops.utils import prepare_chunk_offsets
from fla.ops.utils.op import exp2
from fla.ops.utils.triton_ascend.addressing import clamp_token_rows
from fla.utils import IS_ASCEND_950, ascend_compile_kwargs, input_guard, is_ascend_950
from fla.utils.ascend_ub_manager import launch_grid_chunked

# fixed tiles prevent autotuning from selecting configurations that overflow UB.
_BK = 64
_BV = 64


def _use_portable_lowering() -> bool:
    """Whether the current target requires conservative dot lowering."""
    return is_ascend_950


def _chunk_h_tile_size(K: int, V: int, T: int, portable_dot: bool) -> tuple[int, int]:
    """Use smaller tiles for large states and restricted dot-lowering targets.

    The 950 tile rule is only needed by the small manual-dot recurrence; other
    dot paths keep the tiles the target used before the guarded lowering.
    """
    if portable_dot:
        if T <= 32:
            return 16, 16
        if K <= 64 and V <= 128:
            return (64, 64) if T <= 512 else (32, 32)
        return 16, 16
    if K > 128 or V > 128:
        return 32, 32
    return _BK, _BV


def _split_state_tail(T: int, BT: int) -> bool:
    # Fused transpose loads can overwrite masked padding on Ascend 950 (triton-ascend#4000).
    # Keep the original single loop for aligned sequences.
    # For packed inputs, T is the local segment length.
    return IS_ASCEND_950 and T % BT != 0


@triton.heuristics({
    'USE_INITIAL_STATE': lambda args: args['h0'] is not None,
    'STORE_FINAL_STATE': lambda args: args['ht'] is not None,
})
@triton.jit(do_not_specialize=['T', 'K_OFFSET', 'V_OFFSET', 'NH_OFFSET'])
def chunk_h_fwd_kernel(
    k,
    v,
    h,
    g,
    g_gamma,
    gk,
    gv,
    h0,
    ht,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    SPLIT_TAIL: tl.constexpr,
    USE_G: tl.constexpr,
    USE_G_GAMMA: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_GV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    USE_SAFE_DOT: tl.constexpr,
    MANUAL_DOT: tl.constexpr,
    K_OFFSET,
    V_OFFSET,
    NH_OFFSET,
):
    i_k = tl.program_id(0) + K_OFFSET
    i_v = tl.program_id(1) + V_OFFSET
    i_nh = tl.program_id(2).to(tl.int64) + NH_OFFSET
    i_n, i_h = i_nh // H, i_nh % H
    bos = tl.cast(i_n, tl.int64) * T
    boh = tl.cast(i_n, tl.int64) * tl.cdiv(T, BS)
    NT = tl.cdiv(T, BT)
    NTS = BS // BT

    if USE_G_GAMMA:
        b_gamma = tl.load(g_gamma + i_h)
        b_g = b_gamma * (tl.arange(0, BT) + 1)

    b_h = tl.zeros([BK, BV], dtype=tl.float32)
    o_k = i_k * BK + tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    if USE_INITIAL_STATE:
        h0_base = (i_nh * K * V)
        if STATE_V_FIRST:
            p_h0 = h0 + h0_base + o_v[:, None].to(tl.int64) * K + o_k[None, :]
            b_h = tl.trans(tl.load(p_h0, mask=(o_v[:, None] < V) & (o_k[None, :] < K), other=0.0)).to(tl.float32)
        else:
            p_h0 = h0 + h0_base + o_k[:, None].to(tl.int64) * V + o_v[None, :]
            b_h = tl.load(p_h0, mask=(o_k[:, None] < K) & (o_v[None, :] < V), other=0.0).to(tl.float32)

    n_full = T // BT
    for phase in tl.static_range(2 if SPLIT_TAIL else 1):
        if not SPLIT_TAIL:
            chunk_start, chunk_end = 0, NT
        elif phase == 0:
            chunk_start, chunk_end = 0, n_full
        else:
            chunk_start, chunk_end = n_full, NT
        for i_t in range(chunk_start, chunk_end):
            i_s = i_t // NTS
            o_t = (i_t * BT + tl.arange(0, BT)).to(tl.int64)
            m_t = o_t < T
            o_t_safe = o_t
            if SPLIT_TAIL:
                if phase == 0:
                    m_t = tl.full([BT], True, tl.int1)
                else:
                    o_t_safe = clamp_token_rows(o_t, T)
            kv_base = (bos * H + i_h) * K
            p_k = k + kv_base + o_k[:, None] + o_t_safe[None, :] * (H * K)
            p_v = v + (bos * H + i_h) * V + o_t_safe[:, None] * (H * V) + o_v[None, :]

            o_h = ((boh + i_s) * H + i_h) * K * V
            if STATE_V_FIRST:
                p_h = h + o_h + o_v[:, None].to(tl.int64) * K + o_k[None, :]
                m_h = (o_v[:, None] < V) & (o_k[None, :] < K)
            else:
                p_h = h + o_h + o_k[:, None].to(tl.int64) * V + o_v[None, :]
                m_h = (o_k[:, None] < K) & (o_v[None, :] < V)

            if i_t % NTS == 0:
                tl.store(p_h, (tl.trans(b_h) if STATE_V_FIRST else b_h).to(p_h.dtype.element_ty), mask=m_h)

            b_k = tl.load(p_k, mask=(o_k[:, None] < K) & m_t[None, :], other=0.0).to(tl.float32)
            b_v = tl.load(p_v, mask=m_t[:, None] & (o_v < V)[None, :], other=0.0).to(tl.float32)
            last_idx = min((i_t + 1) * BT, T) - 1

            if USE_G:
                b_g_last = tl.load(g + bos * H + last_idx.to(tl.int64) * H + i_h).to(tl.float32)
                p_g = g + bos * H + o_t_safe * H + i_h
                b_g = tl.load(p_g, mask=m_t, other=0.).to(tl.float32)
                b_h *= exp2(b_g_last)
                b_v = b_v * tl.where(m_t, exp2(b_g_last - b_g), 0)[:, None]

            if USE_G_GAMMA:
                b_g_last = b_gamma * min(BT, T - i_t * BT)
                b_h *= exp2(b_g_last)
                # past the end of a partial chunk b_g_last - b_g is positive and exp2 can overflow, 0 * inf = nan
                b_v = b_v * tl.where(m_t, exp2(b_g_last - b_g), 0)[:, None]

            if USE_GK:
                p_gk = gk + kv_base + o_k[:, None] + o_t_safe[None, :] * (H * K)
                p_gk_last = gk + (bos + last_idx.to(tl.int64)) * (H * K) + i_h * K + i_k * BK + tl.arange(0, BK)
                b_gk_last = tl.load(p_gk_last, mask=(i_k * BK + tl.arange(0, BK) < K), other=0.).to(tl.float32)
                b_gk = tl.load(p_gk, mask=(o_k[:, None] < K) & m_t[None, :], other=0.0).to(tl.float32)
                b_h *= exp2(b_gk_last)[:, None]
                b_k = b_k * exp2(b_gk_last[:, None] - b_gk)

            if USE_GV:
                p_gv = gv + (bos * H + i_h) * V + o_t_safe[:, None] * (H * V) + o_v[None, :]
                p_gv_last = gv + (bos + last_idx.to(tl.int64)) * (H * V) + i_h * V + i_v * BV + tl.arange(0, BV)
                b_gv_last = tl.load(p_gv_last, mask=(i_v * BV + tl.arange(0, BV) < V), other=0.).to(tl.float32)
                b_gv = tl.load(p_gv, mask=m_t[:, None] & (o_v < V)[None, :], other=0.0).to(tl.float32)
                b_h *= exp2(b_gv_last)[None, :]
                b_v = b_v * exp2(b_gv_last[None, :] - b_gv)

            if MANUAL_DOT:
                for i in tl.range(0, BT):
                    t = i_t * BT + i
                    m_i = t < T
                    t_safe = t
                    if SPLIT_TAIL and phase == 1:
                        t_safe = clamp_token_rows(t, T)
                    p_k_i = k + kv_base + o_k + tl.cast(t_safe, tl.int64) * (H * K)
                    p_v_i = v + (bos * H + i_h) * V + tl.cast(t_safe, tl.int64) * (H * V) + o_v
                    b_k_i = tl.load(p_k_i, mask=(o_k < K) & m_i, other=0.0)
                    b_v_i = tl.load(p_v_i, mask=m_i & (o_v < V), other=0.0)
                    b_decay_i = tl.where(m_i, exp2(b_g_last - b_gamma * (i + 1)), 0.0)
                    b_h += b_k_i.to(tl.float32)[:, None] * (b_v_i * b_decay_i).to(tl.float32)[None, :]
            elif USE_SAFE_DOT:
                b_h = tl.dot(b_k, b_v, b_h, allow_tf32=False)
            else:
                b_h = tl.dot(b_k, b_v, b_h)

    if STORE_FINAL_STATE:
        ht_base = (i_nh * K * V)
        if STATE_V_FIRST:
            p_ht = ht + ht_base + o_v[:, None].to(tl.int64) * K + o_k[None, :]
            tl.store(p_ht, tl.trans(b_h).to(p_ht.dtype.element_ty), mask=(o_v[:, None] < V) & (o_k[None, :] < K))
        else:
            p_ht = ht + ht_base + o_k[:, None].to(tl.int64) * V + o_v[None, :]
            tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=(o_k[:, None] < K) & (o_v[None, :] < V))


@triton.heuristics({
    'STORE_INITIAL_STATE_GRADIENT': lambda args: args['dh0'] is not None,
    'USE_FINAL_STATE_GRADIENT': lambda args: args['dht'] is not None,
})
@triton.jit(do_not_specialize=['T', 'K_OFFSET', 'V_OFFSET', 'NH_OFFSET'])
def chunk_h_bwd_kernel(
    q,
    g,
    g_gamma,
    gk,
    gv,
    do,
    dh,
    dht,
    dh0,
    scale,
    T,
    HQ: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    SPLIT_TAIL: tl.constexpr,
    NG: tl.constexpr,
    USE_G: tl.constexpr,
    USE_G_GAMMA: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_GV: tl.constexpr,
    STORE_INITIAL_STATE_GRADIENT: tl.constexpr,
    USE_FINAL_STATE_GRADIENT: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    USE_SAFE_DOT: tl.constexpr,
    MANUAL_DOT: tl.constexpr,
    K_OFFSET,
    V_OFFSET,
    NH_OFFSET,
):
    i_k = tl.program_id(0) + K_OFFSET
    i_v = tl.program_id(1) + V_OFFSET
    i_nh = tl.program_id(2).to(tl.int64) + NH_OFFSET
    i_n, i_hq = i_nh // HQ, i_nh % HQ
    i_h = i_hq // NG
    bos = tl.cast(i_n, tl.int64) * T
    boh = tl.cast(i_n, tl.int64) * tl.cdiv(T, BS)
    NT = tl.cdiv(T, BT)

    if USE_G_GAMMA:
        b_gamma = tl.load(g_gamma + i_h)
        b_g = b_gamma * (tl.arange(0, BT) + 1)

    b_dh = tl.zeros([BK, BV], dtype=tl.float32)
    o_k = i_k * BK + tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    if USE_FINAL_STATE_GRADIENT:
        dht_base = (i_nh * K * V)
        if STATE_V_FIRST:
            p_dht = dht + dht_base + o_v[:, None].to(tl.int64) * K + o_k[None, :]
            b_dh += tl.trans(tl.load(p_dht, mask=(o_v[:, None] < V) & (o_k[None, :] < K), other=0.0)).to(tl.float32)
        else:
            p_dht = dht + dht_base + o_k[:, None].to(tl.int64) * V + o_v[None, :]
            b_dh += tl.load(p_dht, mask=(o_k[:, None] < K) & (o_v[None, :] < V), other=0.0).to(tl.float32)

    n_full = T // BT
    # Reverse recurrence visits the partial tail before the full chunks.
    for phase in tl.static_range(2 if SPLIT_TAIL else 1):
        if not SPLIT_TAIL:
            chunk_start, chunk_end = NT - 1, -1
        elif phase == 0:
            chunk_start, chunk_end = NT - 1, n_full - 1
        else:
            chunk_start, chunk_end = n_full - 1, -1
        for i_t in range(chunk_start, chunk_end, -1):
            i_s = i_t // (BS // BT)
            o_dh = ((boh + i_s) * HQ + i_hq) * K * V
            if STATE_V_FIRST:
                p_dh = dh + o_dh + o_v[:, None].to(tl.int64) * K + o_k[None, :]
                m_dh = (o_v[:, None] < V) & (o_k[None, :] < K)
            else:
                p_dh = dh + o_dh + o_k[:, None].to(tl.int64) * V + o_v[None, :]
                m_dh = (o_k[:, None] < K) & (o_v[None, :] < V)

            if i_t % (BS // BT) == 0:
                tl.store(p_dh, (tl.trans(b_dh) if STATE_V_FIRST else b_dh).to(p_dh.dtype.element_ty), mask=m_dh)

            last_idx = min(i_t * BT + BT, T) - 1
            o_t = (i_t * BT + tl.arange(0, BT)).to(tl.int64)
            m_t = o_t < T
            o_t_safe = o_t
            if SPLIT_TAIL:
                if phase == 1:
                    m_t = tl.full([BT], True, tl.int1)
                else:
                    o_t_safe = clamp_token_rows(o_t, T)
            qv_base = bos * HQ + i_hq
            p_q = q + qv_base * K + o_k[:, None] + o_t_safe[None, :] * (HQ * K)
            p_do = do + qv_base * V + o_t_safe[:, None] * (HQ * V) + o_v[None, :]
            b_q = tl.load(p_q, mask=(o_k[:, None] < K) & m_t[None, :], other=0.0).to(tl.float32) * scale
            b_do = tl.load(p_do, mask=m_t[:, None] & (o_v < V)[None, :], other=0.0).to(tl.float32)

            if USE_G:
                p_g = g + bos * H + o_t_safe * H + i_h
                b_g_last = tl.load(g + bos * H + last_idx.to(tl.int64) * H + i_h).to(tl.float32)
                b_g = tl.load(p_g, mask=m_t, other=0.).to(tl.float32)
                b_q = b_q * exp2(b_g)[None, :]
                b_dh *= exp2(b_g_last)

            if USE_G_GAMMA:
                b_g_last = b_gamma * min(BT, T - i_t * BT)
                b_q = b_q * exp2(b_g)[None, :]
                b_dh *= exp2(b_g_last)

            if USE_GK:
                kv_base = (bos * H + i_h) * K
                p_gk = gk + kv_base + o_k[:, None] + o_t_safe[None, :] * (H * K)
                p_gk_last = gk + (bos + last_idx.to(tl.int64)) * (H * K) + i_h * K + i_k * BK + tl.arange(0, BK)
                b_gk = tl.load(p_gk, mask=(o_k[:, None] < K) & m_t[None, :], other=0.0).to(tl.float32)
                b_gk_last = tl.load(p_gk_last, mask=(i_k * BK + tl.arange(0, BK) < K), other=0.).to(tl.float32)
                b_q = b_q * exp2(b_gk)
                b_dh *= exp2(b_gk_last)[:, None]

            if USE_GV:
                p_gv = gv + (bos * H + i_h) * V + o_t_safe[:, None] * (H * V) + o_v[None, :]
                p_gv_last = gv + (bos + last_idx.to(tl.int64)) * (H * V) + i_h * V + i_v * BV + tl.arange(0, BV)
                b_gv = tl.load(p_gv, mask=m_t[:, None] & (o_v < V)[None, :], other=0.0).to(tl.float32)
                b_gv_last = tl.load(p_gv_last, mask=(i_v * BV + tl.arange(0, BV) < V), other=0.).to(tl.float32)
                b_do = b_do * exp2(b_gv)
                b_dh *= exp2(b_gv_last)[None, :]

            if MANUAL_DOT:
                for i in tl.range(0, BT):
                    t = i_t * BT + i
                    m_i = t < T
                    t_safe = t
                    if SPLIT_TAIL and phase == 0:
                        t_safe = clamp_token_rows(t, T)
                    p_q_i = q + qv_base * K + o_k + tl.cast(t_safe, tl.int64) * (HQ * K)
                    p_do_i = do + qv_base * V + tl.cast(t_safe, tl.int64) * (HQ * V) + o_v
                    b_q_i = tl.load(p_q_i, mask=(o_k < K) & m_i, other=0.0)
                    b_do_i = tl.load(p_do_i, mask=m_i & (o_v < V), other=0.0)
                    b_decay_i = tl.where(m_i, exp2(b_gamma * (i + 1)), 0.0)
                    b_q_i = b_q_i.to(tl.float32) * scale * b_decay_i
                    b_dh += b_q_i[:, None] * b_do_i.to(tl.float32)[None, :]
            elif USE_SAFE_DOT:
                b_dh = tl.dot(b_q, b_do, b_dh, allow_tf32=False)
            else:
                b_dh = tl.dot(b_q, b_do, b_dh)

    if STORE_INITIAL_STATE_GRADIENT:
        dh0_base = (i_nh * K * V)
        if STATE_V_FIRST:
            p_dh0 = dh0 + dh0_base + o_v[:, None].to(tl.int64) * K + o_k[None, :]
            tl.store(p_dh0, tl.trans(b_dh).to(p_dh0.dtype.element_ty), mask=(o_v[:, None] < V) & (o_k[None, :] < K))
        else:
            p_dh0 = dh0 + dh0_base + o_k[:, None].to(tl.int64) * V + o_v[None, :]
            tl.store(p_dh0, b_dh.to(p_dh0.dtype.element_ty), mask=(o_k[:, None] < K) & (o_v[None, :] < V))


def _slice_seq(x: torch.Tensor | None, bos: int, eos: int) -> torch.Tensor | None:
    return None if x is None else x[:, bos:eos]


def chunk_fwd_h_verifier(k, v, *args, **kwargs):
    K, V = k.shape[-1], v.shape[-1]
    if K > 512 or V > 512:
        return False, f'NPU chunk_fwd_h supports K,V<=512, got K={K}, V={V}'
    return True, None


def _packed_varlen_split_segments(
    cu_seqlens: torch.Tensor,
    split_size: int,
) -> tuple[int, int, list[tuple[int, int, int, int]]]:
    """Host-side bounds for Python slicing (one `.cpu()`/tolist, not per-element `.item()`)."""
    cu_cpu = cu_seqlens if cu_seqlens.device.type == "cpu" else cu_seqlens.detach().cpu()
    split_cpu = prepare_chunk_offsets(cu_seqlens=cu_cpu, chunk_size=split_size)
    cu = cu_cpu.tolist()
    off = split_cpu.tolist()
    n = len(cu) - 1
    ns = off[-1]
    segments = [
        (int(cu[i_n]), int(cu[i_n + 1]), off[i_n], off[i_n + 1] - off[i_n])
        for i_n in range(n)
    ]
    return n, ns, segments


@register(chunk_fwd_h, backend=TritonAscendBackend, verifier=chunk_fwd_h_verifier)
@input_guard
def chunk_fwd_h_npu(
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None = None,
    g_gamma: torch.Tensor | None = None,
    gk: torch.Tensor | None = None,
    gv: torch.Tensor | None = None,
    h0: torch.Tensor | None = None,
    output_final_state: bool = False,
    state_v_first: bool = False,
    cu_seqlens: torch.Tensor | None = None,
    chunk_size: int = 64,
    split_size: int | None = None,
    states_in_fp32: bool = False,
    chunk_indices: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, H, K, V = *k.shape, v.shape[-1]
    BT = chunk_size
    BS = chunk_size if split_size is None else split_size
    assert BS % BT == 0, f"The `split_size` (got {BS}) must be a multiple of `chunk_size` {BT}"
    # 16-bit loads are miscompiled on this triton-ascend build (triton-ascend#3807);
    # run from fp32 copies, preserving the output dtype. Scoped to scalar-gate callers:
    # per-channel (gk/gv) paths are perturbed by the extra fp32 staging (triton-ascend#3807
    # variant) and pass without it.
    in_dtype = k.dtype
    if is_ascend_950 and in_dtype in (torch.float16, torch.bfloat16) and gk is None and gv is None:
        k, v = k.float(), v.float()

    # packed varlen: run the equal-length kernel per sequence for complete state stores
    if cu_seqlens is not None:
        assert B == 1, "NPU varlen chunk_h expects packed batch B=1"
        N, NS, segments = _packed_varlen_split_segments(cu_seqlens, BS)
        state_shape = (V, K) if state_v_first else (K, V)
        # zero-init: kernels may only partially store each tile
        h = k.new_zeros(B, NS, H, *state_shape, dtype=torch.float if states_in_fp32 else in_dtype)
        ht = k.new_zeros(N, H, *state_shape, dtype=torch.float) if output_final_state else None
        for i_n, (bos, eos, boh, n_i) in enumerate(segments):
            if eos <= bos or n_i <= 0:
                if ht is not None and h0 is not None:
                    ht[i_n].copy_(h0[i_n])
                continue
            h_i, ht_i = chunk_fwd_h_npu(
                k=_slice_seq(x=k, bos=bos, eos=eos),
                v=_slice_seq(x=v, bos=bos, eos=eos),
                g=_slice_seq(x=g, bos=bos, eos=eos),
                g_gamma=g_gamma,
                gk=_slice_seq(x=gk, bos=bos, eos=eos),
                gv=_slice_seq(x=gv, bos=bos, eos=eos),
                h0=None if h0 is None else h0[i_n:i_n + 1],
                output_final_state=output_final_state,
                state_v_first=state_v_first,
                cu_seqlens=None,
                chunk_size=chunk_size,
                split_size=split_size,
                states_in_fp32=states_in_fp32,
            )
            h[:, boh:boh + n_i] = h_i
            if ht is not None:
                ht[i_n].copy_(ht_i[0])
        return h, ht

    N, NS = B, triton.cdiv(T, BS)
    state_shape = (V, K) if state_v_first else (K, V)
    # zero-init: kernels may only partially store each tile
    h = k.new_zeros(B, NS, H, *state_shape, dtype=torch.float if states_in_fp32 else in_dtype)
    ht = k.new_zeros(N, H, *state_shape, dtype=torch.float) if output_final_state else None

    use_portable_lowering = _use_portable_lowering()
    gamma_only = g_gamma is not None and g is None and gk is None and gv is None
    BK, BV = _chunk_h_tile_size(K=K, V=V, T=T, portable_dot=use_portable_lowering and gamma_only)
    state_compile_kwargs = (
        ascend_compile_kwargs(blacklist_auto_blockify=True)
        if use_portable_lowering and gamma_only else {}
    )
    # Triton-Ascend#1809: keep token-gated partial chunks on the native path.
    manual_dot = (
        gamma_only
        and in_dtype == torch.float16 and use_portable_lowering and BK <= 16 and BV <= 16
    )
    safe_dot = use_portable_lowering and gamma_only
    if state_compile_kwargs and manual_dot:
        state_compile_kwargs['compile_mode'] = 'simd'
        state_compile_kwargs['disable_tightly_coupled_buffer_reuse'] = True
    launch_grid_chunked(
        kernel=chunk_h_fwd_kernel,
        grid=(triton.cdiv(K, BK), triton.cdiv(V, BV), N * H),
        offset_keys=('K_OFFSET', 'V_OFFSET', 'NH_OFFSET'),
        compile_kwargs=state_compile_kwargs,
        kernel_kwargs=dict(
            k=k,
            v=v,
            h=h,
            g=g,
            g_gamma=g_gamma,
            gk=gk,
            gv=gv,
            h0=h0,
            ht=ht,
            T=T,
            H=H,
            K=K,
            V=V,
            BT=BT,
            BS=BS,
            BK=BK,
            BV=BV,
            SPLIT_TAIL=_split_state_tail(T, BT),
            USE_G=g is not None,
            USE_G_GAMMA=g_gamma is not None,
            USE_GK=gk is not None,
            USE_GV=gv is not None,
            STATE_V_FIRST=state_v_first,
            USE_SAFE_DOT=safe_dot,
            MANUAL_DOT=manual_dot,
            K_OFFSET=0,
            V_OFFSET=0,
            NH_OFFSET=0,
        ),
    )
    return h, ht


def chunk_bwd_dh_verifier(q, k, v, *args, **kwargs):
    K, V = k.shape[-1], v.shape[-1]
    if K > 512 or V > 512:
        return False, f'NPU chunk_bwd_dh supports K,V<=512, got K={K}, V={V}'
    return True, None


@register(chunk_bwd_dh, backend=TritonAscendBackend, verifier=chunk_bwd_dh_verifier)
@input_guard
def chunk_bwd_dh_npu(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    do: torch.Tensor,
    h0: torch.Tensor,
    dht: torch.Tensor,
    scale: float,
    g: torch.Tensor | None = None,
    g_gamma: torch.Tensor | None = None,
    gk: torch.Tensor | None = None,
    gv: torch.Tensor | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.Tensor | None = None,
    chunk_size: int = 64,
    split_size: int | None = None,
    states_in_fp32: bool = False,
    chunk_indices: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, H, K, V = *k.shape, v.shape[-1]
    HQ = q.shape[2]
    BT = chunk_size
    BS = chunk_size if split_size is None else split_size
    assert BS % BT == 0, f"The `split_size` (got {BS}) must be a multiple of `chunk_size` {BT}"
    # 16-bit loads are miscompiled on this triton-ascend build (triton-ascend#3807);
    # run from fp32 copies. Scoped to scalar-gate callers, matching the forward.
    in_dtype = k.dtype
    if is_ascend_950 and in_dtype in (torch.float16, torch.bfloat16) and gk is None and gv is None:
        q, do = q.float(), do.float()

    NG = HQ // H
    if h0 is not None and dht is not None:
        assert h0.shape[1] == dht.shape[1], (
            f"h0 and dht must have the same number of heads, got {h0.shape[1]} and {dht.shape[1]}"
        )
    state_heads = h0.shape[1] if h0 is not None else (dht.shape[1] if dht is not None else H)
    assert state_heads in (H, HQ), f"Expected state heads {H} or {HQ}, got {state_heads}"
    reduce_gqa = NG > 1 and state_heads == H
    out_heads = H if reduce_gqa else HQ

    # packed varlen: run the equal-length kernel per sequence for complete state stores
    if cu_seqlens is not None:
        assert B == 1, "NPU varlen chunk_bwd_dh expects packed batch B=1"
        N, NS, segments = _packed_varlen_split_segments(cu_seqlens, BS)
        state_shape = (V, K) if state_v_first else (K, V)
        dh = k.new_zeros(B, NS, out_heads, *state_shape, dtype=torch.float if states_in_fp32 else in_dtype)
        dh0 = torch.zeros_like(h0, dtype=torch.float) if h0 is not None else None
        for i_n, (bos, eos, boh, n_i) in enumerate(segments):
            if eos <= bos or n_i <= 0:
                if dh0 is not None and dht is not None:
                    dh0[i_n].copy_(dht[i_n])
                continue
            dh_i, dh0_i = chunk_bwd_dh_npu(
                q=_slice_seq(x=q, bos=bos, eos=eos),
                k=_slice_seq(x=k, bos=bos, eos=eos),
                v=_slice_seq(x=v, bos=bos, eos=eos),
                do=_slice_seq(x=do, bos=bos, eos=eos),
                h0=None if h0 is None else h0[i_n:i_n + 1],
                dht=None if dht is None else dht[i_n:i_n + 1],
                scale=scale,
                g=_slice_seq(x=g, bos=bos, eos=eos),
                g_gamma=g_gamma,
                gk=_slice_seq(x=gk, bos=bos, eos=eos),
                gv=_slice_seq(x=gv, bos=bos, eos=eos),
                state_v_first=state_v_first,
                cu_seqlens=None,
                chunk_size=chunk_size,
                split_size=split_size,
                states_in_fp32=states_in_fp32,
            )
            dh[:, boh:boh + n_i] = dh_i
            if dh0 is not None and dh0_i is not None:
                dh0[i_n].copy_(dh0_i[0])
        return dh, dh0

    N, NS = B, triton.cdiv(T, BS)

    state_shape = (V, K) if state_v_first else (K, V)
    dh_dtype = torch.float if states_in_fp32 else in_dtype
    dh_hq = k.new_zeros(B, NS, HQ, *state_shape, dtype=torch.float if reduce_gqa else dh_dtype)
    if reduce_gqa:
        dh0_hq = k.new_zeros(N, HQ, *state_shape, dtype=torch.float) if h0 is not None else None
        if dht is not None:
            dht_hq = dht.new_zeros(N, HQ, *state_shape)
            dht_hq[:, ::NG] = dht
        else:
            dht_hq = None
    else:
        dh0_hq = torch.zeros_like(h0, dtype=torch.float) if h0 is not None else None
        dht_hq = dht

    use_portable_lowering = _use_portable_lowering()
    gamma_only = g_gamma is not None and g is None and gk is None and gv is None
    BK, BV = _chunk_h_tile_size(K=K, V=V, T=T, portable_dot=use_portable_lowering and gamma_only)
    state_compile_kwargs = (
        ascend_compile_kwargs(blacklist_auto_blockify=True)
        if use_portable_lowering and gamma_only else {}
    )
    # Triton-Ascend#1809: manual dot is limited to gamma-only recurrence.
    manual_dot = (
        gamma_only
        and in_dtype == torch.float16 and use_portable_lowering and BK <= 16 and BV <= 16
    )
    safe_dot = use_portable_lowering and gamma_only
    if state_compile_kwargs and manual_dot:
        state_compile_kwargs['compile_mode'] = 'simd'
        state_compile_kwargs['disable_tightly_coupled_buffer_reuse'] = True
    launch_grid_chunked(
        kernel=chunk_h_bwd_kernel,
        grid=(triton.cdiv(K, BK), triton.cdiv(V, BV), N * HQ),
        offset_keys=('K_OFFSET', 'V_OFFSET', 'NH_OFFSET'),
        compile_kwargs=state_compile_kwargs,
        kernel_kwargs=dict(
            q=q,
            g=g,
            g_gamma=g_gamma,
            gk=gk,
            gv=gv,
            do=do,
            dh=dh_hq,
            dht=dht_hq,
            dh0=dh0_hq,
            scale=scale,
            T=T,
            HQ=HQ,
            H=H,
            K=K,
            V=V,
            BT=BT,
            BS=BS,
            BK=BK,
            BV=BV,
            SPLIT_TAIL=_split_state_tail(T, BT),
            NG=NG,
            USE_G=g is not None,
            USE_G_GAMMA=g_gamma is not None,
            USE_GK=gk is not None,
            USE_GV=gv is not None,
            STATE_V_FIRST=state_v_first,
            USE_SAFE_DOT=safe_dot,
            MANUAL_DOT=manual_dot,
            K_OFFSET=0,
            V_OFFSET=0,
            NH_OFFSET=0,
        ),
    )
    if reduce_gqa:
        dh = dh_hq.view(B, NS, H, NG, *state_shape).sum(dim=3).to(dh_dtype)
        dh0 = dh0_hq.view(N, H, NG, *state_shape).sum(dim=2) if dh0_hq is not None else None
    else:
        dh, dh0 = dh_hq, dh0_hq
    return dh, dh0
