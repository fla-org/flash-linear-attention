# Copyright (c) 2023-2027, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
# HDA contributions (c) 2027 Vladislav Balashov (XRedMzK), available under MIT or CC BY 4.0.

import torch
import triton
import triton.language as tl

from fla.ops.hda.fused_recurrent import gates
from fla.ops.hda.slots import filter_channels, saturate, sequence_span, slot_trace
from fla.ops.hda.state import HDAState
from fla.ops.utils import prepare_chunk_indices, prepare_chunk_offsets
from fla.ops.utils.op import unflatten_program_id


@triton.jit
def _pair_block(t, q, k, log, L: tl.constexpr, D: tl.constexpr, half: tl.constexpr):
    center = tl.where(((t & (2 * half - 1)) == half - 1)[:, None], log, 0.0)
    ref = tl.sum(tl.reshape(center, (L // (2 * half), 2 * half, D)), 1)
    diff = tl.reshape(tl.reshape(log, (L // (2 * half), 2 * half, D)) - ref[:, None, :], (L, D))
    magn = tl.exp2(-tl.abs(diff))
    low = (k * magn).to(tl.float16)
    xq = tl.dot((q * magn).to(tl.float16), tl.trans(low))
    xk = tl.dot(low, tl.trans(low))
    return xq, xk


@triton.jit(do_not_specialize=['T'])
def hda_fwd_kernel_prepare(
    Q, K, G, BETA, SHIFT, KK, VV, BUF, ATT, DEC, COEFF, STATS, cu_seqlens, chunk_indices, T,
    HK: tl.constexpr, H: tl.constexpr, L: tl.constexpr, D: tl.constexpr, DEPTH: tl.constexpr,
):
    # One solve per block and value head, shared by every value tile.
    head, z = unflatten_program_id(H)
    p = z * H + head
    t = tl.arange(0, L)
    d = tl.arange(0, D)
    if cu_seqlens is not None:
        seq = tl.load(chunk_indices + 2 * z).to(tl.int64)
        block = tl.load(chunk_indices + 2 * z + 1).to(tl.int64)
    else:
        total = tl.cdiv(T, L)
        seq, block = z // total, z % total
    bos, length = sequence_span(cu_seqlens, seq, T)
    local = block * L + t
    token = bos + local
    valid = local < length
    rows = token * H + head
    base = rows[:, None] * D + d[None, :]
    qrows = token * HK + head // (H // HK)
    addr = qrows[:, None] * D + d[None, :]
    q = tl.load(Q + addr, valid[:, None], 0.0).to(tl.float32)
    k = tl.load(K + addr, valid[:, None], 0.0).to(tl.float32)
    b = tl.minimum(1.0, tl.maximum(0.0, tl.load(BETA + rows, valid, 0.0).to(tl.float32)))
    g = tl.load(G + base, valid[:, None], 0.0).to(tl.float32)
    rate, m, spread, retain = filter_channels(k, tl.minimum(104.0, tl.maximum(0.0, -g)), D)
    flags = tl.load(SHIFT + rows, valid, 0)
    level, nearest, active = saturate(((flags >> 16) - 8) * 0.125), flags & 127, (flags & 8192) != 0
    norm_k = tl.load(KK + rows, valid, 0.)
    vv = tl.load(VV + rows, valid, 0.)
    support = saturate(4. * vv / tl.maximum(norm_k, 1.e-24) - 0.25)
    iq = tl.rsqrt(tl.maximum(tl.sum(q * q, 1), 1.0e-24))
    ik = tl.rsqrt(tl.maximum(norm_k, 1.0e-24))
    q *= iq[:, None]
    k *= ik[:, None]
    overlap = tl.sum(q * k, 1)
    c, w, clock = gates(b, m, spread, overlap, level, nearest, active, support)
    g = -rate * clock[:, None] * 1.4426950408889634
    log = tl.cumsum(g, axis=0)
    end = tl.sum(g, axis=0)
    prefix = tl.exp2(log)
    suffix = tl.exp2(end[None, :] - log)
    tl.store(DEC + p * D + d, tl.exp2(end))
    offset = (p * 3 * L + t[:, None]) * D + d[None, :]
    if STATS is not None:
        # Six scalars suffice to reconstruct both normalized vectors and all partial decays.
        tl.store(STATS + rows * 6, w, valid)
        tl.store(STATS + rows * 6 + 1, iq, valid)
        tl.store(STATS + rows * 6 + 2, ik, valid)
        tl.store(STATS + rows * 6 + 3, m, valid)
        tl.store(STATS + rows * 6 + 4, retain, valid)
        tl.store(STATS + rows * 6 + 5, clock, valid)
    tl.store(BUF + offset, q * prefix)
    tl.store(BUF + offset + L * D, k * prefix)
    tl.store(BUF + offset + 2 * L * D, k * suffix)
    # Use direct differences when even centred BF16 would lose its range.
    # Common powers of two cancel between the two dot operands.
    least = tl.min(end, 0)
    if least < -232.0:
        # Split each causal pair at its unique binary-tree boundary. Each
        # factor on a required pair has exponent <= 0, even for severe decay.
        qk = tl.full((L, L), 0.0, tl.float32)
        kk = tl.full((L, L), 0.0, tl.float32)
        for depth in tl.static_range(DEPTH):
            xq, xk = _pair_block(t, q, k, log, L, D, 1 << depth)
            take = ((t[:, None] ^ t[None, :]) >> depth) == 1
            qk = tl.where(take, xq, qk)
            kk = tl.where(take, xk, kk)
    elif least < -24.0:
        shift = log - tl.floor(0.5 * end[None, :])
        right_bf = (k * tl.exp2(-shift)).to(tl.bfloat16)
        plus_bf = tl.exp2(shift)
        qk = tl.dot((q * plus_bf).to(tl.bfloat16), tl.trans(right_bf))
        kk = tl.dot((k * plus_bf).to(tl.bfloat16), tl.trans(right_bf))
    else:
        plus = tl.exp2(log - tl.floor(0.5 * end[None, :]))
        right = (k / plus).to(tl.float16)
        qk = tl.dot((q * plus).to(tl.float16), tl.trans(right))
        kk = tl.dot((k * plus).to(tl.float16), tl.trans(right))
    i = t[:, None]
    j = t[None, :]
    qk = tl.where(i == j, overlap[:, None], qk)
    slot = p * 2 * L + t
    tl.store(COEFF + slot, c)
    tl.store(COEFF + slot + L, w)
    loc = (p * 2 * L + i) * L + j
    tl.store(ATT + loc, tl.where(i >= j, qk, 0.0))
    n = tl.where(i > j, kk, 0.0)
    # N=(I+A C)^-1 A. Join adjacent triangular systems recursively.
    # N21=(I-N22 C2) A21 (I-C1 N11). Every dot is on the token axis.
    for depth in tl.static_range(1, DEPTH):
        block = 1 << depth
        diag = tl.where((i ^ j) < block, n, 0.0)
        cross = tl.where(((i ^ j) >= block) & ((i ^ j) < 2 * block), n, 0.0)
        left = tl.dot(diag.to(tl.float16), (c[:, None] * cross).to(tl.float16))
        right_update = tl.dot((cross - left).to(tl.float16), (c[:, None] * diag).to(tl.float16))
        n = n - left - right_update
    tl.store(ATT + loc + L * L, n)


@triton.jit(do_not_specialize=['T'])
def hda_fwd_kernel_scan(
    V, PAY, COEFF, BUF, ATT, DEC, INIT, OUT, STATE, STATES, READ, cu_seqlens, chunk_offsets, T, SCALE,
    H: tl.constexpr, L: tl.constexpr, D: tl.constexpr, W: tl.constexpr,
):
    group, head = unflatten_program_id(D // W)
    if STATES is not None:
        head = head // 2
    seq = head // H
    bos, length = sequence_span(cu_seqlens, seq, T)
    first = bos * H + (head % H)
    t = tl.arange(0, L)
    d = tl.arange(0, D)
    j = tl.arange(0, W)
    v = group * W + j
    address = (head * D + d[:, None]) * D + v[None, :]
    if INIT is None:
        s = tl.full((D, W), 0.0, tl.float32)
    else:
        s = tl.load(INIT + address).to(tl.float32)
    total = tl.cdiv(length, L)
    if cu_seqlens is not None:
        start = tl.load(chunk_offsets + seq).to(tl.int64)
    else:
        start = seq * total
    for it in tl.range(total):
        p = (start + it) * H + head % H
        rows = first + (it * L + t) * H
        vi = rows[:, None] * D + v[None, :]
        buf = (p * 3 * L + t[:, None]) * D + d[None, :]
        att = (p * 2 * L + t[:, None]) * L + t[None, :]
        q = tl.load(BUF + buf)
        k = tl.load(BUF + buf + L * D)
        end = tl.load(BUF + buf + 2 * L * D)
        a = tl.load(ATT + att)
        n = tl.load(ATT + att + L * L)
        decay = tl.load(DEC + p * D + d)
        valid = it * L + t < length
        x = tl.load(V + vi, valid[:, None], 0.0).to(tl.float32)
        slot = p * 2 * L + t
        c = tl.load(COEFF + slot)
        w = tl.load(COEFF + slot + L)
        # Keep the exponent range of BF16 values and FP32 initial states.
        p0 = tl.dot(k, s.to(tl.bfloat16))
        early = tl.dot(q, s.to(tl.bfloat16))
        z = w[:, None] * x
        read = tl.dot(n, (z - c[:, None] * p0).to(tl.bfloat16), p0)
        delta = z - c[:, None] * read
        if STATES is not None:
            tl.store(STATES + (p * D + d[:, None]) * D + v[None, :], s)
            tl.store(READ + vi, read, valid[:, None])
        s = tl.dot(tl.trans(end), delta.to(tl.bfloat16), s * decay[:, None])
        if OUT is not None:
            y = tl.dot(a, delta.to(tl.bfloat16), early)
            off = rows * (1 + D // 32)
            amp = tl.load(PAY + off, valid, 0).to(tl.float32, bitcast=True)
            code = tl.load(PAY + off + 1 + group * W // 32, valid, 0)
            aux = tl.where(((code[:, None] >> (v[None, :] & 31)) & 1) == 0, amp[:, None], -amp[:, None])
            y = tl.where(amp[:, None] > 0.0, 0.125 * y + 0.875 * aux, y)
            tl.store(OUT + vi, y * SCALE, valid[:, None])
    if STATE is not None:
        tl.store(STATE + address, s)


def block_pass(q, k, v, g, beta, info, payload, kk, vv, initial, cu_seqlens, indices, offsets, *, scale, save, replay):
    """Reuse the forward solve in backward. Only the replay materializes per-block states."""
    B, T, H, D = v.shape
    L = 32
    N = B if cu_seqlens is None else cu_seqlens.numel() - 1
    P = (B * triton.cdiv(T, L) if indices is None else len(indices)) * H
    buf = v.new_empty(P, 3, L, D)
    att = v.new_empty(P, 2, L, L)
    dec = v.new_empty(P, D, dtype=torch.float32)
    coeff = v.new_empty(P, 2, L, dtype=torch.float32)
    y = None if replay else torch.empty_like(v)
    ht = v.new_empty(N, H, D, D, dtype=torch.float32) if save else None
    states = read = stats = None
    if replay:
        # Only the copies read by the parallel block VJP are BF16. Both scans carry FP32.
        states = v.new_empty(P, D, D)
        read = torch.empty_like(v, dtype=torch.float32)
        stats = v.new_empty(B, T, H, 6, dtype=torch.float32)
    hda_fwd_kernel_prepare[(P,)](
        q, k, g, beta, info, kk, vv, buf, att, dec, coeff, stats, cu_seqlens, indices, T,
        k.size(2), H, L, D, L.bit_length() - 1,
        num_warps=2 if D == 64 else 4,
    )
    if replay:
        return buf, att, dec, coeff, stats, states, read
    hda_fwd_kernel_scan[(N * H * (D // 16),)](
        v, payload, coeff, buf, att, dec, initial, y, ht, states, read, cu_seqlens, offsets, T,
        scale, H, L, D, 16, num_warps=4 if D == 128 else 2, num_stages=2,
    )
    return y, ht


def prefill(q, k, v, g, beta, state, scale, save, cu_seqlens, ctx=None, gate=None):
    """Run the slot trace once and keep its discrete decisions fixed during backward."""
    q, k, v, g, beta = (t.contiguous() for t in (q, k, v, g, beta))
    B, T, H, D = v.shape
    kk, vv = (v.new_empty(B, T, H, dtype=torch.float32) for _ in range(2))
    info, tags, meta, payload = slot_trace(k, v, kk, vv, beta, state, None, None, cu_seqlens=cu_seqlens, q=q, g=g, save=save)
    indices = prepare_chunk_indices(cu_seqlens, 32) if cu_seqlens is not None else None
    offsets = prepare_chunk_offsets(cu_seqlens, 32) if cu_seqlens is not None else None
    initial = state.matrix.contiguous() if state is not None else None
    inputs = q, k, v, g, beta, info, payload, kk, vv, initial, cu_seqlens, indices, offsets
    if ctx is not None:
        raw, a_log, bias = gate
        saved_gate = g if raw is None else raw
        ctx.save_for_backward(q, k, v, saved_gate, *inputs[4:], a_log, bias)
    y, ht = block_pass(*inputs, scale=scale, save=save, replay=False)
    return y, HDAState(ht, tags, meta) if save else None
