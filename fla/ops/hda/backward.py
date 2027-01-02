# Copyright (c) 2023-2027, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
# HDA contributions (c) 2027 Vladislav Balashov (XRedMzK), available under MIT or CC BY 4.0.

from functools import cache

import torch
import triton
import triton.language as tl

from fla.ops.hda.prefill import block_pass, hda_fwd_kernel_scan, prefill
from fla.ops.hda.slots import saturate, sequence_span
from fla.ops.hda.state import HDAState
from fla.ops.kda.gate import kda_gate_bwd, kda_gate_fwd
from fla.ops.utils.op import unflatten_program_id


@cache
def _clamp_boundary():
    # PyTorch versions differ on the subgradient at the clamp endpoints.
    with torch.inference_mode(False), torch.enable_grad():
        x = torch.zeros((), device="cpu", dtype=torch.float32, requires_grad=True)
        return bool(torch.autograd.grad(x.clamp(0., 1.), x)[0].item())


@triton.jit
def _dout(DO, PAY, rows, valid, v, scale, D: tl.constexpr):
    amp = tl.load(PAY + rows * (1 + D // 32), valid, 0).to(tl.float32, bitcast=True)
    grad = tl.load(DO + rows[:, None] * D + v[None, :], valid[:, None], 0.).to(tl.float32)
    return grad * tl.where(amp > 0., 0.125 * scale, scale)[:, None]


@triton.jit(do_not_specialize=['T'])
def hda_bwd_kernel_scan(
    DO, PAY, COEFF, BUF, ATT, DEC, DHT, DH0, DS, DU, cu_seqlens, offsets, T, scale,
    H: tl.constexpr, L: tl.constexpr, D: tl.constexpr, W: tl.constexpr,
):
    group, head = unflatten_program_id(D // W)
    head = head // 2
    seq = head // H
    bos, length = sequence_span(cu_seqlens, seq, T)
    t = tl.arange(0, L)
    d = tl.arange(0, D)
    v = group * W + tl.arange(0, W)
    address = (head * D + d[:, None]) * D + v[None, :]
    if DHT is not None:
        ds = tl.load(DHT + address)
    else:
        ds = tl.full((D, W), 0., tl.float32)
    total = tl.cdiv(length, L)
    if cu_seqlens is not None:
        start = tl.load(offsets + seq).to(tl.int64)
    else:
        start = seq * total
    for step in tl.range(total):
        it = total - 1 - step
        p = (start + it) * H + head % H
        rows = (bos + it * L + t) * H + head % H
        valid = it * L + t < length
        buf = (p * 3 * L + t[:, None]) * D + d[None, :]
        att = (p * 2 * L + t[:, None]) * L + t[None, :]
        q0 = tl.load(BUF + buf)
        k0 = tl.load(BUF + buf + L * D)
        kend = tl.load(BUF + buf + 2 * L * D)
        a = tl.load(ATT + att)
        n = tl.load(ATT + att + L * L)
        decay = tl.load(DEC + p * D + d)
        c = tl.load(COEFF + p * 2 * L + t)
        dy = _dout(DO, PAY, rows, valid, v, scale, D)
        tl.store(DS + (p * D + d[:, None]) * D + v[None, :], ds)
        # For delta = w V - C read, solve the transposed system via I - N^T C.
        da = tl.dot(tl.trans(a), dy.to(tl.bfloat16))
        da = tl.dot(kend, ds.to(tl.bfloat16), da)
        du = tl.dot(tl.trans(n), (-c[:, None] * da).to(tl.bfloat16), da)
        tl.store(DU + rows[:, None] * D + v[None, :], du, valid[:, None])
        ds = tl.dot(tl.trans(q0), dy.to(tl.bfloat16), decay[:, None] * ds)
        ds = tl.dot(tl.trans(k0), (-c[:, None] * du).to(tl.bfloat16), ds)
    if DH0 is not None:
        tl.store(DH0 + address, ds)


@triton.jit(do_not_specialize=['T'])
def hda_bwd_kernel_both(
    V, DO, PAY, COEFF, BUF, ATT, DEC, INIT, DHT, DH0, STATES, READ, DS, DU, cu_seqlens, offsets, T, scale,
    H: tl.constexpr, L: tl.constexpr, D: tl.constexpr, W: tl.constexpr,
):
    # The adjoint depends on the triangular factors and upstream gradients only.
    # It can run concurrently with the independent reconstruction of the states.
    if (tl.program_id(0) // (D // W)) % 2 == 0:
        hda_fwd_kernel_scan(
            V, PAY, COEFF, BUF, ATT, DEC, INIT, None, None, STATES, READ, cu_seqlens, offsets, T, scale, H, L, D, W,
        )
    else:
        hda_bwd_kernel_scan(
            DO, PAY, COEFF, BUF, ATT, DEC, DHT, DH0, DS, DU, cu_seqlens, offsets, T, scale, H, L, D, W,
        )


@triton.jit(do_not_specialize=['T'])
def hda_bwd_kernel_block(
    Q, K, V, G, DO, PAY, COEFF, STATS, DEC, STATES, DS, READ, DU, DQKG, cu_seqlens, indices, T, scale,
    H: tl.constexpr, L: tl.constexpr, D: tl.constexpr, BK: tl.constexpr, GROUPS: tl.constexpr, DEPTH: tl.constexpr,
):
    tile, head, block_id = unflatten_program_id(D // BK, H)
    p = block_id * H + head
    t = tl.arange(0, L)
    d = tile * BK + tl.arange(0, BK)
    if cu_seqlens is not None:
        seq = tl.load(indices + 2 * block_id).to(tl.int64)
        block = tl.load(indices + 2 * block_id + 1).to(tl.int64)
    else:
        total = tl.cdiv(T, L)
        seq, block = block_id // total, block_id % total
    bos, length = sequence_span(cu_seqlens, seq, T)
    rows = (bos + block * L + t) * H + head
    valid = block * L + t < length
    c = tl.load(COEFF + p * 2 * L + t)
    w = tl.load(STATS + rows * 6, valid, 0.)
    dq0 = tl.full((L, BK), 0., tl.float32)
    dk0 = tl.full((L, BK), 0., tl.float32)
    dke = tl.full((L, BK), 0., tl.float32)
    d_qk = tl.full((L, L), 0., tl.float32)
    d_kk = tl.full((L, L), 0., tl.float32)
    carry = tl.full((BK,), 0., tl.float32)
    # Stream value columns to limit live registers when D = 128.
    for start in tl.range(0, D, 32, num_stages=1):
        v = start + tl.arange(0, 32)
        vi = rows[:, None] * D + v[None, :]
        mi = (p * D + d[:, None]) * D + v[None, :]
        s = tl.load(STATES + mi).to(tl.float32)
        ds = tl.load(DS + mi).to(tl.float32)
        dy = _dout(DO, PAY, rows, valid, v, scale, D)
        u = w[:, None] * tl.load(V + vi, valid[:, None], 0.).to(tl.float32)
        u -= c[:, None] * tl.load(READ + vi, valid[:, None], 0.)
        dr = -c[:, None] * tl.load(DU + vi, valid[:, None], 0.)
        # Match the tensor-core operands of the two scans. Accumulate
        # products and the derivative of the carry in FP32.
        dy_b, dr_b, u_b = dy.to(tl.bfloat16), dr.to(tl.bfloat16), u.to(tl.bfloat16)
        dq0 = tl.dot(dy_b, tl.trans(s.to(tl.bfloat16)), dq0)
        dk0 = tl.dot(dr_b, tl.trans(s.to(tl.bfloat16)), dk0)
        dke = tl.dot(u_b, tl.trans(ds.to(tl.bfloat16)), dke)
        d_qk = tl.dot(dy_b, tl.trans(u_b), d_qk)
        d_kk = tl.dot(dr_b, tl.trans(u_b), d_kk)
        carry += tl.sum(s * ds, 1)
    decay = tl.load(DEC + p * D + d)
    qi = (rows[:, None] // GROUPS) * D + d[None, :]
    gi = rows[:, None] * D + d[None, :]
    iq = tl.load(STATS + rows * 6 + 1, valid, 0.)
    ik = tl.load(STATS + rows * 6 + 2, valid, 0.)
    m = tl.load(STATS + rows * 6 + 3, valid, 0.)
    retain = tl.load(STATS + rows * 6 + 4, valid, 0.)
    clock = tl.load(STATS + rows * 6 + 5, valid, 0.)
    q = tl.load(Q + qi, valid[:, None], 0.).to(tl.float32) * iq[:, None]
    k = tl.load(K + qi, valid[:, None], 0.).to(tl.float32) * ik[:, None]
    g = tl.load(G + gi, valid[:, None], 0.).to(tl.float32)
    raw = tl.minimum(104., tl.maximum(0., -g))
    rate = m[:, None] + retain[:, None] * (raw - m[:, None])
    log = tl.cumsum(-rate * clock[:, None] * 1.4426950408889634, axis=0)
    d_qk = tl.where(t[:, None] >= t[None, :], d_qk, 0.)
    d_kk = tl.where(t[:, None] > t[None, :], d_kk, 0.)
    early = tl.exp2(log)
    last = tl.max(tl.where(t[:, None] == L - 1, log, -float('inf')), 0)
    late = tl.exp2(tl.minimum(0., last[None, :] - log))
    dk_end = late * dke
    if tl.min(last, 0) >= -80.:
        # A shared power-of-two shift cancels across each token pair.
        # Centering the factors bounds their exponents by 40 for this path.
        shift = log - tl.floor(0.5 * last[None, :])
        f = tl.exp2(shift)
        inv = tl.exp2(-shift)
        right = k * inv
        dq = early * dq0 + f * tl.dot(d_qk, right, input_precision='tf32')
        dk_read = early * dk0 + f * tl.dot(d_kk, right, input_precision='tf32')
        dw = tl.dot(tl.trans(d_qk), q * f, input_precision='tf32')
        dw = tl.dot(tl.trans(d_kk), k * f, dw, input_precision='tf32')
        dk_write = dk_end + inv * dw
    else:
        # Partition every off-diagonal pair at its unique tree boundary.
        # Both factors have magnitude <= 1 even when a channel resets.
        diag = tl.sum(tl.where(t[:, None] == t[None, :], d_qk, 0.), 1)
        dq = early * dq0 + diag[:, None] * k
        dk_read = early * dk0
        dk_write = dk_end + diag[:, None] * q
        for depth in tl.range(DEPTH, num_stages=1):
            mid = (t & (-2 << depth)) + (1 << depth) - 1
            pivot = tl.gather(log, tl.broadcast_to(mid[:, None], (L, BK)), axis=0)
            f = tl.exp2(-tl.abs(log - pivot))
            take = ((t[:, None] ^ t[None, :]) >> depth) == 1
            fq, fk = tl.where(take, d_qk, 0.), tl.where(take, d_kk, 0.)
            dq += f * tl.dot(fq, k * f, input_precision='tf32')
            dk_read += f * tl.dot(fk, k * f, input_precision='tf32')
            dw = tl.dot(tl.trans(fq), q * f, input_precision='tf32')
            dw = tl.dot(tl.trans(fk), k * f, dw, input_precision='tf32')
            dk_write += f * dw
    # Differentiate source and destination prefixes with opposite signs.
    dend = decay * carry + tl.sum(k * dk_end, 0)
    dlog = q * dq + k * (dk_read - dk_write)
    dg = tl.cumsum(dlog, 0, reverse=True) + dend[None, :]
    if D == 4 * L and cu_seqlens is None:
        # Each CTA owns BK rows of DS. The BF16 read and FP32 scratch strides
        # match in bytes (D * 2 == 2 * L * 4), so both [L, BK] gradients fit
        # in those same rows after the last load, even for a partial chunk.
        tl.debug_barrier()
        scratch = DS.to(tl.pointer_type(tl.float32))
        out = (p * D + tile * BK) * (2 * L) + t[:, None] * BK + tl.arange(0, BK)[None, :]
        tl.store(scratch + out, dq)
        tl.store(scratch + out + L * BK, dk_read + dk_write)
        tl.store(DQKG + rows[:, None] * D + d[None, :], dg, valid[:, None])
    else:
        out = (rows[:, None] * 3) * D + d[None, :]
        tl.store(DQKG + out, dq, valid[:, None])
        tl.store(DQKG + out + D, dk_read + dk_write, valid[:, None])
        tl.store(DQKG + out + 2 * D, dg, valid[:, None])


@triton.jit
def _clip_grad(x, inclusive: tl.constexpr):
    if inclusive:
        return ((x >= 0.) & (x <= 1.)).to(tl.float32)
    return ((x > 0.) & (x < 1.)).to(tl.float32)


@triton.jit
def _max_grad(x, y):
    return tl.where(x == y, 0.5, (x > y).to(tl.float32))


@triton.jit
def _gain_bwd(old, target, derivative, align, support, reset, cap: tl.constexpr):
    da = derivative * (support * target - old)
    ds = derivative * align * target
    dr = derivative * align * support * (cap - old)
    do = derivative * (1. - align + align * support * (1. - reset))
    return da, ds, dr, do


@triton.jit
def _gate_bwd(b, m, spread, dot, flags, support, dc, dw, dclock, inclusive: tl.constexpr):
    # Recompute the continuous gates. The slot trace fixes discrete choices, including ties in the address search.
    nearest = flags & 127
    active = (flags & 8192) != 0
    pressure = saturate(((flags >> 16) - 8) * 0.125)
    hit = saturate((13 - nearest) * 0.5)
    match = saturate((14 - nearest) * 0.5)
    left = saturate(16. * b - 1.)
    right = saturate(4. * (b - 0.125))
    demand = tl.maximum(pressure, right)
    reset = match * tl.where(active, 1., left * demand)
    u = saturate(4. * (b - 0.375 - 0.4375 * pressure * (1. - hit)))
    ramp = u * u * (3. - 2. * u)
    high = saturate(16. * (b - 0.9375))
    angle = saturate(8. * dot - 7.)
    align = angle * angle
    enabled = (m < 0.015625) & ((dot > 0.875) | (spread > 0.25))
    fade = saturate(2. - 128. * m)
    z = tl.where(enabled, fade * tl.maximum(align, spread), 0.)
    old_c = 0.9375 * ramp
    old_w = 0.625 * ramp
    c = old_c + high * (1. - old_c)
    w = old_w + high * (1. - old_w)
    target_c = c + reset * (1. - c)
    target_w = w + reset * (0.625 - w)
    corrected_c = c + align * (support * target_c - c)
    corrected_w = w + align * (support * target_w - w)
    factor = 1. - 0.25 * support * align * (1. - high)
    dz = dc * (corrected_c - b) + dw * (corrected_w * factor - b) + dclock * (0.125 * ramp - 1.)
    dfactor = dw * z * corrected_w
    ac, sc, rc, gc = _gain_bwd(c, target_c, dc * z, align, support, reset, 1.)
    aw, sw, rw, gw = _gain_bwd(w, target_w, dw * z * factor, align, support, reset, 0.625)
    ds = sc + sw - 0.25 * dfactor * align * (1. - high)
    da = ac + aw - 0.25 * dfactor * support * (1. - high)
    dhigh = gc * (1. - old_c) + gw * (1. - old_w) + 0.25 * dfactor * support * align
    dramp = (0.9375 * gc + 0.625 * gw) * (1. - high) + 0.125 * dclock * z
    dleft = demand * 16. * _clip_grad(16. * b - 1., inclusive)
    dright = left * _max_grad(right, pressure) * 4. * _clip_grad(4. * (b - 0.125), inclusive)
    db = (1. - z) * (dc + dw) + 24. * u * (1. - u) * dramp
    db += dhigh * 16. * _clip_grad(16. * (b - 0.9375), inclusive)
    db += tl.where(active, 0., (rc + rw) * match * (dleft + dright))
    dz = tl.where(enabled, dz, 0.)
    dm = -128. * dz * tl.maximum(align, spread) * _clip_grad(2. - 128. * m, inclusive)
    da += dz * fade * _max_grad(align, spread)
    dsp = dz * fade * _max_grad(spread, align)
    ddot = da * 16. * angle * _clip_grad(8. * dot - 7., inclusive)
    clock = 1. - z + z * ramp * 0.125
    return db, dm, dsp, ddot, ds, clock


@triton.jit
def _score_bwd(grad, moment, var, feature_var):
    raw = var * feature_var
    den = tl.maximum(1.e-30, raw)
    dm = grad * (2. * moment / den)
    dd = tl.where(raw >= 1.e-30, -grad * (moment * moment / den) / den, 0.)
    return dm, dd * feature_var, dd * var


@triton.jit(do_not_specialize=['T'])
def hda_bwd_kernel_inputs(
    Q, K, V, G, BETA, INFO, READ, DU, DQKG, SCRATCH, STATS, DQ, DK, DV, DG, DB,
    N, T, H: tl.constexpr, GROUPS: tl.constexpr, D: tl.constexpr, R: tl.constexpr,
    L: tl.constexpr, BK: tl.constexpr, inclusive: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R)
    valid = rows < N
    col = tl.arange(0, D)
    qi = (rows[:, None] // GROUPS) * D + col[None, :]
    vi = rows[:, None] * D + col[None, :]
    x = tl.load(Q + qi, valid[:, None], 0.).to(tl.float32)
    k = tl.load(K + qi, valid[:, None], 0.).to(tl.float32)
    v = tl.load(V + vi, valid[:, None], 0.).to(tl.float32)
    g = tl.load(G + vi, valid[:, None], 0.).to(tl.float32)
    raw_b = tl.load(BETA + rows, valid, 0.).to(tl.float32)
    b = saturate(raw_b)
    flags = tl.load(INFO + rows, valid, 0)
    w = tl.load(STATS + rows * 6, valid, 0.)
    du = tl.load(DU + vi, valid[:, None], 0.)
    read = tl.load(READ + vi, valid[:, None], 0.)
    if SCRATCH is not None:
        token = rows // H
        pos = token % T
        p = ((token // T) * tl.cdiv(T, L) + pos // L) * H + rows % H
        di = (p * D * (2 * L) + (pos % L) * BK)[:, None] + ((col // BK) * BK * (2 * L) + col % BK)[None, :]
        dq = tl.load(SCRATCH + di, valid[:, None], 0.)
        dk = tl.load(SCRATCH + di + L * BK, valid[:, None], 0.)
        dlog = tl.load(DQKG + vi, valid[:, None], 0.)
    else:
        di = (rows[:, None] * 3) * D + col[None, :]
        dq = tl.load(DQKG + di, valid[:, None], 0.)
        dk = tl.load(DQKG + di + D, valid[:, None], 0.)
        dlog = tl.load(DQKG + di + 2 * D, valid[:, None], 0.)
    qq = tl.sum(x * x, 1)
    kk = tl.sum(k * k, 1)
    vv = tl.sum(v * v, 1)
    q_inv = tl.rsqrt(tl.maximum(qq, 1.e-24))
    k_inv = tl.rsqrt(tl.maximum(kk, 1.e-24))
    qn, kn = x * q_inv[:, None], k * k_inv[:, None]
    dot = tl.sum(qn * kn, 1)
    support = 4. * vv / tl.maximum(kk, 1.e-24) - 0.25
    # Channel statistics are computed on the unnormalized key. Signs and slot decisions are detached.
    rate = tl.minimum(104., tl.maximum(0., -g))
    m = tl.sum(rate, 1) / D
    diff = rate - m[:, None]
    side = tl.where(k >= 0., 1., -1.)
    s = tl.sum(side, 1) / D
    km = tl.sum(k, 1) / D
    var = tl.sum(diff * diff, 1) / D
    cov = tl.sum(diff * side, 1) / D
    linear = tl.sum(k * diff, 1) / D
    keyvar = tl.maximum(kk / D - km * km, 0.)
    signvar = 1. - s * s
    ss = cov * cov / tl.maximum(var * signvar, 1.e-30)
    ls = linear * linear / tl.maximum(var * keyvar, 1.e-30)
    raw_retain = 2. - 4. * tl.maximum(ss, ls)
    retain = saturate(raw_retain)
    den = tl.maximum(var + m * m, 1.e-30)
    raw_spread = 4. * var / den
    spread = saturate(raw_spread) * retain
    dclock = -tl.sum(dlog * (m[:, None] + retain[:, None] * diff), 1)
    dc = -tl.sum(du * read, 1)
    dw = tl.sum(du * v, 1)
    db, dm, dsp, ddot, ds, clock = _gate_bwd(b, m, spread, dot, flags, saturate(support), dc, dw, dclock, inclusive)
    tl.store(DB + rows, db * _clip_grad(raw_b, inclusive), valid)
    ds = ds * _clip_grad(support, inclusive) * 8. / tl.maximum(kk, 1.e-24)
    dv = w[:, None] * du + ds[:, None] * v
    tl.store(DV + vi, dv, valid[:, None])
    dq += ddot[:, None] * kn
    dk += ddot[:, None] * qn
    dq = (dq - qn * tl.where(qq >= 1.e-24, tl.sum(dq * qn, 1), 0.)[:, None]) * q_inv[:, None]
    dk = (dk - kn * tl.where(kk >= 1.e-24, tl.sum(dk * kn, 1), 0.)[:, None]) * k_inv[:, None]
    dk -= k * tl.where(kk >= 1.e-24, ds * vv / tl.maximum(kk, 1.e-24), 0.)[:, None]
    dr = -clock[:, None] * dlog
    dm += tl.sum(dr, 1)
    dretain = tl.sum(dr * diff, 1) + dsp * saturate(raw_spread)
    dspread = dsp * retain * _clip_grad(raw_spread, inclusive)
    dden = tl.where(var + m * m >= 1.e-30, -dspread * raw_spread / den, 0.)
    dvar = 4. * dspread / den + dden
    dm += 2. * m * dden
    dscore = -4. * dretain * _clip_grad(raw_retain, inclusive)
    dcov, dsv, _ = _score_bwd(dscore * _max_grad(ss, ls), cov, var, signvar)
    dlinear, dlv, dkv = _score_bwd(dscore * _max_grad(ls, ss), linear, var, keyvar)
    dvar += dsv + dlv
    dk += (dlinear[:, None] * diff + 2. * dkv[:, None] * (k - km[:, None])) / D
    if GROUPS > 1 and R % GROUPS == 0:
        qrow = tl.program_id(0).to(tl.int64) * (R // GROUPS) + tl.arange(0, R // GROUPS)
        addr = qrow[:, None] * D + col[None, :]
        dq_sum = tl.sum(tl.reshape(dq, (R // GROUPS, GROUPS, D)), 1)
        dk_sum = tl.sum(tl.reshape(dk, (R // GROUPS, GROUPS, D)), 1)
        tl.store(DQ + addr, dq_sum, qrow[:, None] * GROUPS < N)
        tl.store(DK + addr, dk_sum, qrow[:, None] * GROUPS < N)
    else:
        tl.store(DQ + vi, dq, valid[:, None])
        tl.store(DK + vi, dk, valid[:, None])
    ddiff = dr * retain[:, None] + (2. * dvar[:, None] * diff + dcov[:, None] * side + dlinear[:, None] * k) / D
    drate = ddiff + ((dm - tl.sum(ddiff, 1)) / D)[:, None]
    if inclusive:
        dg = tl.where((g <= 0.) & (g >= -104.), -drate, 0.)
    else:
        dg = tl.where((g < 0.) & (g > -104.), -drate, 0.)
    tl.store(DG + vi, dg, valid[:, None])


class ChunkHDAFunction(torch.autograd.Function):
    """First-order BF16 autograd for the HDA block scan, including the state boundary."""

    @staticmethod
    def forward(ctx, q, k, v, g, beta, h0, tags, meta, scale, save, cu_seqlens, a_log, bias):
        ctx.set_materialize_grads(False)
        ctx.scale = scale
        initial = None if h0 is None else HDAState(h0, tags, meta)
        # For a layer keep only its projection. Recreate the FP32 decay in backward.
        raw = None
        if a_log is not None:
            raw = g.contiguous()
            g = kda_gate_fwd(raw, a_log, bias)
        y, state = prefill(q, k, v, g, beta, initial, scale, save, cu_seqlens, ctx, (raw, a_log, bias))
        if state is None:
            return y, None, None, None
        return y, state.matrix, state.tags, state.meta

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy, dht, _tags, _meta):
        saved = ctx.saved_tensors
        inputs, (a_log, bias) = saved[:-2], saved[-2:]
        da = dbias = None
        q, k, v, g, beta, info, payload, _, _, initial, cu_seqlens, indices, offsets = inputs
        B, T, H, D = v.shape
        groups = H // k.shape[2]
        n = B if cu_seqlens is None else cu_seqlens.numel() - 1
        L = 32
        with torch.cuda.device(v.device):
            if a_log is not None:
                raw = g
                g = kda_gate_fwd(raw, a_log, bias)
                inputs = (q, k, v, g, *inputs[4:])
            dy = torch.zeros_like(v) if dy is None else dy.contiguous()
            dht = None if dht is None else dht.contiguous()
            buf, att, dec, coeff, stats, states, read = block_pass(*inputs, scale=ctx.scale, save=False, replay=True)
            dh0 = read.new_empty(n, H, D, D) if ctx.needs_input_grad[5] else None
            ds = torch.empty_like(states)
            du = torch.empty_like(read)
            hda_bwd_kernel_both[(2 * n * H * (D // 16),)](
                v, dy, payload, coeff, buf, att, dec, initial, dht, dh0, states, read, ds, du,
                cu_seqlens, offsets, T, ctx.scale,
                H, L, D, 16, num_warps=4, num_stages=2,
            )
            del buf, att
            scratch = ds.view(torch.float32) if D == 4 * L and cu_seqlens is None else None
            grads = torch.empty_like(du) if scratch is not None else du.new_empty(B, T, H, 3, D)
            # Larger grids can amortize the extra register pressure of wider key tiles.
            bk = 32 if D == 128 and len(states) >= 1024 else 16
            hda_bwd_kernel_block[(len(states) * (D // bk),)](
                q, k, v, g, dy, payload, coeff, stats, dec, states, ds, read, du, grads, cu_seqlens, indices, T, ctx.scale,
                H, L, D, bk, groups, L.bit_length() - 1, num_warps=2, num_stages=1,
            )
            del ds, states, coeff, dec
            separate = 8 % groups != 0
            dqk = q.new_empty(2, B, T, H, D, dtype=torch.float32) if separate else q.new_empty(2, *q.shape)
            dv, dg, db = map(torch.empty_like, (v, g, beta))
            hda_bwd_kernel_inputs[(triton.cdiv(B * T * H, 8),)](
                q, k, v, g, beta, info, read, du, grads, scratch, stats, dqk[0], dqk[1], dv, dg, db,
                B * T * H, T, H, groups, D, 8, L, bk, _clamp_boundary(), num_warps=2,
            )
            del read, du, grads, stats, scratch
            if separate:
                dqk = dqk.view(2, B, T, k.size(2), groups, D).sum(-2).to(q.dtype)
            if a_log is not None:
                dg, da, dbias = kda_gate_bwd(raw, a_log, bias, dg)
        return dqk[0], dqk[1], dv, dg, db, dh0, None, None, None, None, None, da, dbias


def differentiable_hda(q, k, v, g, beta, state, scale, save, cu_seqlens, a_log=None, bias=None):
    h0, tags, meta = (None, None, None) if state is None else state
    y, ht, tags, meta = ChunkHDAFunction.apply(
        q, k, v, g, beta, h0, tags, meta, scale, save, cu_seqlens, a_log, bias,
    )
    return y, HDAState(ht, tags, meta) if save else None
