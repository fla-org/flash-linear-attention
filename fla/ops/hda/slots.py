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
from triton.language.extra.cuda import libdevice

from fla.ops.utils.op import unflatten_program_id


@triton.jit
def saturate(x):
    return tl.maximum(0., tl.minimum(1., x))


@triton.jit
def filter_channels(k, rate, D: tl.constexpr):
    m = tl.sum(rate, 1) / D
    diff = rate - m[:, None]
    side = tl.where(k >= 0.0, 1.0, -1.0)
    s = tl.sum(side, 1) / D
    var = tl.sum(diff * diff, 1) / D
    cov = tl.sum(diff * side, 1) / D
    km = tl.sum(k, 1) / D
    keyvar = tl.maximum(tl.sum(k * k, 1) / D - km * km, 0.0)
    linear = tl.sum(k * diff, 1) / D
    score = cov * cov / tl.maximum(var * (1.0 - s * s), 1.0e-30)
    score2 = linear * linear / tl.maximum(var * keyvar, 1.0e-30)
    retain = saturate(2.0 - 4.0 * tl.maximum(score, score2))
    spread = saturate(4.0 * var / tl.maximum(var + m * m, 1.0e-30)) * retain
    return m[:, None] + retain[:, None] * diff, m, spread, retain


@triton.jit
def load_slots(tags, meta, i_nh, D: tl.constexpr):
    bank = ()
    for i in tl.static_range(4 + D // 32):
        if tags is None:
            word = tl.full((64,), 0, tl.int32)
        else:
            word = tl.load(tags + (i_nh * (4 + D // 32) + i) * 64 + tl.arange(0, 64))
        bank += (word,)
    if meta is None:
        mask = tl.full((), 0, tl.int32)
        silent = tl.full((), 0, tl.int32)
    else:
        mask = tl.load(meta + 2 * i_nh)
        silent = tl.load(meta + 2 * i_nh + 1)
    return bank, mask, silent


@triton.jit
def store_slots(tags, meta, i_nh, bank, mask, silent, D: tl.constexpr):
    for i in tl.static_range(4 + D // 32):
        tl.store(tags + (i_nh * (4 + D // 32) + i) * 64 + tl.arange(0, 64), bank[i])
    if meta is not None:
        tl.store(meta + 2 * i_nh, mask)
        tl.store(meta + 2 * i_nh + 1, silent)


@triton.jit
def choose_slot(a, b, age, amp, x, y, r1, r2, read, strong):
    ix = tl.arange(0, 64)
    lo = a ^ x
    hi = b ^ y
    dist = (
        libdevice.popc(lo)
        + libdevice.popc(hi)
        + 2 * (libdevice.popc(lo & r1) + libdevice.popc(hi & r2))
    )
    # Include the 7-bit LRU rank below the tie-breaking index in both reductions.
    match = tl.min(tl.where(age > 0, (dist << 13) | (ix << 7) | age, 1024 << 13), 0)
    width = 64 + 2 * (libdevice.popc(r1) + libdevice.popc(r2))
    distance = (match >> 13) * 64
    nearest = tl.minimum(64, distance // width)
    priority = tl.where(age == 0, 129, age + tl.where(amp == 0, 64, 0))
    victim = tl.max((priority << 13) | ((63 - ix) << 7) | age, 0)
    found = distance < width * tl.where(read, 14, 11)
    which = tl.where(found, (match >> 7) & 63, 63 - ((victim >> 7) & 63))
    used = found | read | strong
    selected = (ix == which) & used
    rank = tl.where(found, match, victim) & 127
    older = (age > 0) & ((age < rank) | (rank == 0))
    order = tl.where(selected, 1, age + (older & used).to(tl.int32))
    return selected, order, nearest, found


@triton.jit
def _replace(bank, x, y, age, amplitude, codes, read, change, D: tl.constexpr):
    amp = tl.where(read, 0, amplitude)
    updated = (tl.where(change, x, bank[0]), tl.where(change, y, bank[1]), age, tl.where(change, amp, bank[3]))
    for i in tl.static_range(D // 32):
        updated += (tl.where(change, tl.where(read, 0, codes[i]), bank[i+4]),)
    return updated


@triton.jit
def _retrieve(bank, route, D: tl.constexpr):
    payload = ()
    for i in tl.static_range(1 + D // 32):
        payload += (tl.sum(tl.where(route, bank[i+3], 0), 0),)
    return payload


@triton.jit
def update_slot(bank, x, y, r1, r2, amplitude, codes, read, strong, aligned, D: tl.constexpr):
    selected, age, nearest, found = choose_slot(bank[0], bank[1], bank[2], bank[3], x, y, r1, r2, read, strong)
    route = selected & found & read & aligned
    change = selected & ~(found & read)
    updated = _replace(bank, x, y, age, amplitude, codes, read, change, D)
    return updated, nearest, _retrieve(bank, route, D)


@triton.jit
def visit_slot(bank, p_k, p_v, kk, vv, read, strong, aligned, D: tl.constexpr):
    bit = tl.arange(0, 32)
    lo = tl.load(p_k + bit * (D // 64)).to(tl.float32)
    hi = tl.load(p_k + bit * (D // 64) + D // 2).to(tl.float32)
    x = tl.sum((lo < 0).to(tl.int32) << bit, 0)
    y = tl.sum((hi < 0).to(tl.int32) << bit, 0)
    r1 = tl.sum((lo * lo * D > 0.25 * kk).to(tl.int32) << bit, 0)
    r2 = tl.sum((hi * hi * D > 0.25 * kk).to(tl.int32) << bit, 0)
    codes = ()
    for i in tl.static_range(D // 32):
        word = tl.load(p_v + 32 * i + bit)
        codes += (tl.sum((word < 0).to(tl.int32) << bit, 0),)
    amplitude = tl.sqrt(vv / D).to(tl.int32, bitcast=True)
    return update_slot(bank, x, y, r1, r2, amplitude, codes, read, strong, aligned, D)


@triton.jit
def advance(mask, silent, beta, quiet):
    flag = ((beta >= 0.5) & (beta < 0.9375)).to(tl.int32)
    return (mask << 1) | flag, (silent << 1) | (quiet.to(tl.int32) << 8)


@triton.jit
def hda_fwd_kernel_describe(
    Q, K, V, G, BETA, KK, VV, OPEN, ALIGNED, EVENT, DATA, N, HK: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
):
    L: tl.constexpr = 16
    r = tl.program_id(0).to(tl.int64) * L + tl.arange(0, L)
    d = tl.arange(0, D)
    valid = r < N
    base = (r // (H // HK)) * D
    addr = base[:, None] + d[None, :]
    k = tl.load(K + addr, valid[:, None], 0.0).to(tl.float32)
    vb = r[:, None] * D + d[None, :]
    v = tl.load(V + vb, valid[:, None], 0.0).to(tl.float32)
    if Q is None:
        kk = tl.load(KK + r, valid, 0.0)
        vv = tl.load(VV + r, valid, 0.0)
        on = tl.load(OPEN + r, valid, 0).to(tl.int1)
        aligned = tl.load(ALIGNED + r, valid, 0).to(tl.int1)
    else:
        kk = tl.sum(k * k, 1)
        vv = tl.sum(v * v, 1)
        q = tl.load(Q + addr, valid[:, None], 0.0).to(tl.float32)
        q = q * tl.rsqrt(tl.maximum(tl.sum(q * q, 1), 1.0e-24))[:, None]
        key = k * tl.rsqrt(tl.maximum(kk, 1.0e-24))[:, None]
        aligned = tl.sum(q * key, 1) > 0.875
        raw = tl.load(G + vb, valid[:, None], 0.0).to(tl.float32)
        _, m, sp, _ = filter_channels(k, tl.minimum(104.0, tl.maximum(0.0, -raw)), D)
        on = (m < 0.015625) & (aligned | (sp > 0.25))
        tl.store(KK + r, kk, valid)
        tl.store(VV + r, vv, valid)
    b = tl.load(BETA + r, valid, 0.).to(tl.float32)
    flags = (on.to(tl.int32) | (aligned.to(tl.int32) << 1) | ((vv * 16 < kk).to(tl.int32) << 2)
             | (((b >= 0.5) & (b < 0.9375)).to(tl.int32) << 3)
             | ((b >= 0.875).to(tl.int32) << 4) | ((b < 0.125).to(tl.int32) << 5))
    tl.store(EVENT + r, flags, valid)
    keep = valid & on
    bit = tl.arange(0, 32)
    idx = base[:, None] + (D // 64) * bit[None, :]
    x = tl.load(K + idx, keep[:, None], 0.0).to(tl.float32)
    y = tl.load(K + idx + D // 2, keep[:, None], 0.0).to(tl.float32)
    dst = DATA + r * (5 + D // 32)
    tl.store(dst, tl.sum((x < 0.0).to(tl.int32) << bit[None, :], 1), keep)
    tl.store(dst + 1, tl.sum((y < 0.0).to(tl.int32) << bit[None, :], 1), keep)
    tl.store(
        dst + 2, tl.sum((x * x * D > 0.25 * kk[:, None]).to(tl.int32) << bit[None, :], 1), keep
    )
    tl.store(
        dst + 3, tl.sum((y * y * D > 0.25 * kk[:, None]).to(tl.int32) << bit[None, :], 1), keep
    )
    tl.store(dst + 4, tl.sqrt(vv / D).to(tl.int32, bitcast=True), keep)
    for j in tl.static_range(D // 32):
        z = tl.load(V + r[:, None] * D + 32 * j + bit[None, :], keep[:, None], 0.0)
        tl.store(dst + 5 + j, tl.sum((z < 0.0).to(tl.int32) << bit[None, :], 1), keep)


@triton.jit
def sequence_span(cu_seqlens, i_n, T):
    if cu_seqlens is not None:
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    else:
        bos, eos = i_n * T, (i_n + 1) * T
    return bos, eos - bos


@triton.jit(do_not_specialize=['T'])
def hda_fwd_kernel_signs(DATA, EVENT, SIG, T, H: tl.constexpr, D: tl.constexpr):
    # Expanding the same 64 bits as the serial lookup keeps the threshold
    # exact, including ties. Inactive keys contribute zero.
    head, tile = unflatten_program_id(H)
    blocks = tl.cdiv(T, 32)
    seq, t = tile // blocks, (tile % blocks) * 32 + tl.arange(0, 32)
    r = (seq * T + t) * H + head
    live = (tl.load(EVENT + r, t < T, 0) & 1) != 0
    bit = tl.arange(0, 64)
    addr = DATA + r[:, None] * (5 + D // 32) + (bit[None, :] >> 5)
    signs = tl.load(addr, live[:, None], 0)
    weights = tl.load(addr + 2, live[:, None], 0)
    key = tl.where(live[:, None], 1 - 2 * ((signs >> (bit[None, :] & 31)) & 1), 0)
    weight = 1 + 2 * ((weights >> (bit[None, :] & 31)) & 1)
    ptr = SIG + ((seq * H + head) * 2 * T + t[:, None]) * 64 + bit[None, :]
    tl.store(ptr, key, t[:, None] < T)
    tl.store(ptr + T * 64, key * weight, t[:, None] < T)


@triton.jit(do_not_specialize=['T'])
def hda_fwd_kernel_candidates(
    SIG, EVENT, BANK, T, begin, length, H: tl.constexpr, R: tl.constexpr, C: tl.constexpr, SINGLE: tl.constexpr,
):
    # width - 2*distance > 9*width/16 iff 64*distance < 14*width.
    # A possible predecessor is in the incoming bank or earlier in this
    # fixed-size tile. Neither a full pair matrix nor a host read is needed.
    head, block = unflatten_program_id(H)
    steps = tl.cdiv(length, R)
    seq, start = block // steps, begin + (block % steps) * R
    i = start + tl.arange(0, R)
    rows = (seq * T + i) * H + head
    flags = tl.load(EVENT + rows, i < T, 0)
    if tl.max(flags & 1, 0) > 0:
        k = tl.arange(0, 64)
        ptr = SIG + (seq * H + head) * T * 128
        q = tl.load(ptr + (T + i[:, None]) * 64 + k[None, :], i[:, None] < T, 0)
        width = tl.sum(tl.abs(q.to(tl.int32)), 1)
        best = tl.full((R,), 0, tl.int32)
        if BANK is not None:
            pos = tl.load(BANK + (seq * H + head) * 128 + tl.arange(0, 64))
            token = (pos - 1) // H - seq * T
            prior = tl.load(ptr + token[:, None] * 64 + k[None, :], pos[:, None] > 0, 0)
            best = tl.maximum(best, tl.max(tl.dot(q, tl.trans(prior), out_dtype=tl.int32), 1))
        for base in tl.range(begin, start + R, C):
            j = base + tl.arange(0, C)
            p = tl.load(ptr + j[:, None] * 64 + k[None, :], j[:, None] < T, 0)
            score = tl.dot(q, tl.trans(p), out_dtype=tl.int32)
            earlier = j[None, :] < i[:, None]
            if SINGLE:
                # The earliest equal signature labels the class. A nonzero
                # distance below the gate threshold invalidates this shortcut.
                near = earlier & (score * 16 > width[:, None] * 9)
                code = tl.where(score == width[:, None], 2048 - j[None, :].to(tl.int32), 4096)
                score = tl.where(near, code, 0)
            else:
                score = tl.where(earlier, score, 0)
            best = tl.maximum(best, tl.max(score, 1))
        if SINGLE:
            possible = best > 0
            key = tl.where(possible, (2048 - best) & 2047, i.to(tl.int32))
            flags |= (key << 8) | ((best == 4096).to(tl.int32) << 7)
        else:
            possible = best * 16 > width * 9
        tl.store(EVENT + rows, flags | (possible.to(tl.int32) << 6), i < T)


@triton.jit(do_not_specialize=['T'])
def hda_fwd_kernel_prefix(
    event, rows, meta, info, final_meta, counts, cu_seqlens, T, begin, span,
    H: tl.constexpr, L: tl.constexpr, FILTER: tl.constexpr, LAST: tl.constexpr,
):
    # Compute the two rolling counts for every token. Only active slot probes need serial replay.
    i_h, i_n = unflatten_program_id(H)
    p = i_n * H + i_h
    bos, length = sequence_span(cu_seqlens, i_n, T)
    start = bos * H + i_h * length
    if FILTER:
        bos += begin
        length = span
    mask = tl.full((), 0, tl.int32)
    silent = tl.full((), 0, tl.int32)
    if meta is not None:
        mask = tl.load(meta + 2 * p)
        silent = (tl.load(meta + 2 * p + 1) >> 8) & 0xFFFFFF
    i = tl.arange(0, L)
    count = tl.full((), 0, tl.int64)
    last = count
    distinct = tl.full((), 0, tl.int32)
    for base in tl.range(0, length, L, num_stages=1):
        valid = base + i < length
        r = (bos + base + i) * H + i_h
        ev = tl.load(event + r, valid, 0)
        leaving = (tl.load(event + r - 32 * H, valid & (i >= 32), 0) >> 3) & 1
        old = (tl.load(event + r - 24 * H, valid & (i >= 24), 0) >> 2) & 1
        leaving = tl.where(i < 32, (mask >> ((31 - i) & 31)) & 1, leaving)
        old = tl.where(i < 24, (silent >> ((23 - i) & 31)) & 1, old)
        quiet = (ev >> 2) & 1
        flag = (ev >> 3) & 1
        delta = quiet - old
        active = (tl.cumsum(delta, 0) - delta + libdevice.popc(silent)) > 0
        press = tl.cumsum(flag - leaving, 0) - (flag - leaving) + libdevice.popc(mask)
        read = (quiet != 0) | (~active & ((ev & 32) != 0))
        accept = ev & 1
        if FILTER:
            # At distances >= 14 neither gate nor retrieval can fire.
            # A miss still modifies the bank on reads and strong writes.
            possible = (ev & 64) != 0
            if LAST and meta is None:
                # Each ambiguous row adds 128, ruling out independent classes.
                distinct += tl.sum((accept & ~possible.to(tl.int32)) + (ev & 128), 0)
                # All lanes have consumed the rolling-window inputs.
                tl.debug_barrier()
                tl.store(event + r, ev | (read.to(tl.int32) << 20), valid)
            accept &= (possible | read | ((ev & 16) != 0)).to(tl.int32)
        idx = tl.cumsum(accept, 0) - accept
        if FILTER and LAST:
            last = tl.maximum(last, tl.max(tl.where(possible, count + idx + 1, 0), 0))
        tl.store(rows + start + count + idx, r, accept == 1)
        count += tl.sum(accept, 0).to(tl.int64)
        word = ((press << 16) | ((active.to(tl.int32) | quiet) << 13)
                | (read.to(tl.int32) << 7) | ((ev & 16) << 4) | ((ev & 2) << 8) | ((ev & 64) << 4) | 64)
        tl.store(info + r, word, valid)
        n = tl.minimum(length - base, L).to(tl.int32)
        newmask = tl.sum(tl.where(valid & (i >= n - 32), flag << ((n - 1 - i) & 31), 0), 0)
        newquiet = tl.sum(tl.where(valid & (i >= n - 24), quiet << ((n - 1 - i) & 31), 0), 0)
        mask = newmask | tl.where(n < 32, mask << (n & 31), 0)
        silent = (newquiet | tl.where(n < 24, silent << (n & 31), 0)) & 0xFFFFFF
    tl.store(final_meta + 2 * p, mask)
    tl.store(final_meta + 2 * p + 1, silent << 8)
    if FILTER and LAST and meta is None:
        last = tl.where((distinct <= 64) & (last > 0), -1, last)
    tl.store(counts + p, last if FILTER and LAST else count)


@triton.jit
def _at_lane(x, lane):
    return tl.reshape(tl.gather(x, tl.full((1,), lane, tl.int32), axis=0), ())


@triton.jit(do_not_specialize=['T'])
def hda_fwd_kernel_slots(
    data, tags, rows, counts, info, payload, final_tags, cu_seqlens, T, H: tl.constexpr, D: tl.constexpr,
):
    i_h, i_n = unflatten_program_id(H)
    p = i_n * H + i_h
    bos, length = sequence_span(cu_seqlens, i_n, T)
    start = bos * H + i_h * length
    bank, _, _ = load_slots(tags, None, p, D)
    count = tl.load(counts + p)
    # Gather compacted events a warp at a time. Only the LRU transitions are serial.
    lanes = tl.arange(0, 32)
    for base in tl.range(0, count, 32, num_stages=1):
        active = base + lanes < count
        dst = tl.load(rows + start + base + lanes, active, 0)
        ptr = data + dst * (5 + D // 32)
        events = tl.load(info + dst, active, 0)
        fields = ()
        for j in tl.static_range(5 + D // 32):
            fields += (tl.load(ptr + j, active, 0),)
        for t in tl.range(tl.minimum(count - base, 32), num_stages=1):
            r = _at_lane(dst, t)
            flags = _at_lane(events, t)
            x, y = _at_lane(fields[0], t), _at_lane(fields[1], t)
            r1, r2 = _at_lane(fields[2], t), _at_lane(fields[3], t)
            read, strong = (flags & 128) != 0, (flags & 256) != 0
            selected, age, nearest, found = choose_slot(
                bank[0], bank[1], bank[2], bank[3], x, y, r1, r2, read, strong,
            )
            tl.store(info + r, (flags & -128) | nearest)
            if found & read & ((flags & 512) != 0):
                output = _retrieve(bank, selected, D)
                for j in tl.static_range(1 + D // 32):
                    tl.store(payload + r * (1 + D // 32) + j, output[j])
            if found | read | strong:
                amp = _at_lane(fields[4], t)
                codes = ()
                for j in tl.static_range(D // 32):
                    codes += (_at_lane(fields[5 + j], t),)
                bank = _replace(bank, x, y, age, amp, codes, read, selected & ~(found & read), D)
    if final_tags is not None:
        store_slots(final_tags, None, p, bank, 0, 0, D)


@triton.jit(do_not_specialize=['T'])
def hda_fwd_kernel_exact(event, data, counts, info, payload, T, H: tl.constexpr, D: tl.constexpr, L: tl.constexpr):
    # With at most 64 distinct active signatures and no fuzzy interactions,
    # different classes never evict each other. Each first read or strong
    # write inserts. Later reads preserve the last non-read payload.
    head, block = unflatten_program_id(H)
    blocks = tl.cdiv(T, 4)
    seq, start = block // blocks, (block % blocks) * 4
    if tl.load(counts + seq * H + head) < 0:
        t = start + tl.arange(0, 4)
        src = seq * T * H + head
        r = src + t * H
        ev = tl.load(event + r, t < T, 0)
        i = tl.arange(0, L)
        prior = tl.load(event + src + i * H, i < T, 0)
        same = (((prior[None, :] ^ ev[:, None]) >> 8) & 2047) == 0
        live = same & (i[None, :] < t[:, None]) & ((prior[None, :] & 1) != 0)
        insert = (prior & ((1 << 20) | 16)) != 0
        write = (prior & (1 << 20)) == 0
        first = tl.min(tl.where(live & insert[None, :], i[None, :], L), 1)
        last = tl.max(tl.where(live & write[None, :], i[None, :], -1), 1)
        hit = (first < L) & ((ev & 1) != 0)
        flags = tl.load(info + r, t < T, 0)
        tl.store(info + r, flags & -128, hit)
        fetch = hit & (last >= first) & ((flags & 640) == 640)
        addr = (src + last * H) * (5 + D // 32)
        for j in tl.static_range(1 + D // 32):
            val = tl.load(data + addr + 4 + j, fetch, 0)
            tl.store(payload + r * (1 + D // 32) + j, val, fetch)


@triton.jit(do_not_specialize=['T'])
def hda_fwd_kernel_compact(data, rows, counts, info, payload, bank, out, T, begin, D: tl.constexpr):
    # No incoming or outgoing cache. Store a source index instead of copying
    # value bits and a timestamp instead of updating all LRU ranks on each hit.
    p = tl.program_id(0)
    count = tl.load(counts + p).to(tl.int32)
    ix = tl.arange(0, 64)
    # Earlier times are evicted first, with empty slots before read-only
    # entries and nonzero amplitudes last. The bottom six bits break ties.
    priority_bit: tl.constexpr = 1 << 20
    if bank is None:
        stamp = tl.full((64,), 0, tl.int32)
        src = tl.full((64,), 0, tl.int32)
        a = tl.full((64,), 0, tl.int32)
        b = tl.full((64,), 0, tl.int32)
    else:
        src = tl.load(bank + p * 128 + ix)
        stamp = tl.load(bank + p * 128 + 64 + ix)
        prev = data + (src - 1) * (5 + D // 32)
        a = tl.load(prev, src > 0, 0)
        b = tl.load(prev + 1, src > 0, 0)
    lanes = tl.arange(0, 32)
    for base in tl.range(0, count, 32, num_stages=1):
        active = base + lanes < count
        dst = tl.load(rows + p * T + base + lanes, active, 0).to(tl.int32)
        ptr = data + dst * (5 + D // 32)
        events = tl.load(info + dst, active, 0)
        xs = tl.load(ptr, active, 0)
        ys = tl.load(ptr + 1, active, 0)
        rlo = tl.load(ptr + 2, active, 0)
        rhi = tl.load(ptr + 3, active, 0)
        full = ((events & 128) == 0) & (tl.load(ptr + 4, active, 0) != 0)
        priority = full.to(tl.int32) * priority_bit + begin + base + lanes + 1
        for t in tl.range(tl.minimum(count - base, 32), num_stages=1):
            flags = _at_lane(events, t)
            x, y = _at_lane(xs, t), _at_lane(ys, t)
            r = _at_lane(dst, t)
            rank = _at_lane(priority, t)
            victim = tl.min((stamp << 6) | ix, 0) & 63
            read = (flags & 128) != 0
            if (flags & 1024) != 0:
                r1, r2 = _at_lane(rlo, t), _at_lane(rhi, t)
                lo, hi = a ^ x, b ^ y
                dist = (libdevice.popc(lo) + libdevice.popc(hi)
                        + 2 * (libdevice.popc(lo & r1) + libdevice.popc(hi & r2)))
                match = tl.min(tl.where(stamp != 0, (dist << 6) | ix, 1024 << 6), 0)
                width = 64 + 2 * (libdevice.popc(r1) + libdevice.popc(r2))
                distance = match & -64
                nearest = tl.minimum(64, distance // width)
                tl.store(info + r, (flags & -128) | nearest)
                found = distance < width * tl.where(read, 14, 11)
                which = tl.where(found, match & 63, tl.where((flags & 384) != 0, victim, -1))
                keep = found & read
                if keep & ((flags & 512) != 0):
                    pos = tl.sum(tl.where((ix == which) & (stamp >= priority_bit), src, 0), 0)
                    # Source zero is a valid row, so use one-based indices.
                    for j in tl.static_range(1 + D // 32):
                        value = tl.load(data + (pos - 1) * (5 + D // 32) + 4 + j, pos > 0, 0)
                        tl.store(payload + r * (1 + D // 32) + j, value)
            else:
                which = victim
                keep = tl.full((), 0, tl.int1)
            change = (ix == which) & ~keep
            a = tl.where(change, x, a)
            b = tl.where(change, y, b)
            src = tl.where(change, r + 1, src)
            stamp = tl.where(ix == which, rank | tl.where(keep, stamp & priority_bit, 0), stamp)
    if out is not None:
        tl.store(out + p * 128 + ix, src)
        tl.store(out + p * 128 + 64 + ix, stamp)


@torch.no_grad()
def slot_trace(k, v, kk, vv, beta, state, enabled, aligned, *, cu_seqlens, q=None, g=None, save=True):
    B, T, H, D = v.shape
    n = B if cu_seqlens is None else cu_seqlens.numel() - 1
    tags, meta = (None, None) if state is None else (state.tags.contiguous(), state.meta.contiguous())
    info = torch.empty((B, T, H), device=v.device, dtype=torch.int32)
    values = info.new_zeros(B, T, H, 1 + D // 32)
    final_tags = info.new_empty(n, H, 4 + D // 32, 64) if save else None
    final_meta = info.new_empty(n, H, 2)
    rows = torch.empty_like(info, dtype=torch.int64)
    counts = rows.new_empty(n, H)
    data = info.new_empty(B, T, H, 5 + D // 32)
    event = torch.empty_like(info)
    # Bound timestamps to 20 bits. Larger grids, continuing streams and
    # packed inputs use the regular LRU scan with explicit ranks.
    prune = not save and state is None and cu_seqlens is None and 128 <= T < (1 << 20) and B * H <= 32
    hda_fwd_kernel_describe[(triton.cdiv(B * T * H, 16),)](
        q, k.contiguous(), v.contiguous(), g, beta.contiguous(), kk.contiguous(), vv.contiguous(),
        None if enabled is None else enabled.contiguous(), None if aligned is None else aligned.contiguous(),
        event, data, B * T * H, k.shape[2], H, D, num_warps=2,
    )
    block = max(32, min(1024, triton.next_power_of_2(T)))
    if prune:
        tile = 2048
        sig = info.new_empty(B, H, 2, T, 64, dtype=torch.int8)
        hda_fwd_kernel_signs[(B * H * triton.cdiv(T, 32),)](data, event, sig, T, H, D, num_warps=2)
        carry = info.new_empty(B, H, 2, 64) if tile < T else None
        for begin in range(0, T, tile):
            span = min(tile, T - begin)
            last = begin + span == T
            bank = carry if begin else None
            hda_fwd_kernel_candidates[(B * H * triton.cdiv(span, 32),)](
                sig, event, bank, T, begin, span, H, 32, 128, tile >= T, num_warps=4,
            )
            hda_fwd_kernel_prefix[(n * H,)](
                event, rows, final_meta if begin else None, info, final_meta, counts, None, T, begin, span,
                H, block, True, last, num_warps=4,
            )
            if tile >= T:
                hda_fwd_kernel_exact[(B * H * triton.cdiv(T, 4),)](
                    event, data, counts, info, values, T, H, D, triton.next_power_of_2(T), num_warps=4,
                )
            hda_fwd_kernel_compact[(n * H,)](
                data, rows, counts, info, values, bank, None if last else carry, T, begin, D, num_warps=1,
            )
    else:
        hda_fwd_kernel_prefix[(n * H,)](
            event, rows, meta, info, final_meta, counts, cu_seqlens, T, 0, T, H, block, False, True, num_warps=4,
        )
        hda_fwd_kernel_slots[(n * H,)](
            data, tags, rows, counts, info, values, final_tags, cu_seqlens, T, H, D, num_warps=1,
        )
    return info, final_tags, final_meta, values


def slot_history(k, v, kk, vv, beta, state, enabled, aligned, *, cu_seqlens):
    info, final_tags, final_meta, values = slot_trace(
        k, v, kk, vv, beta, state, enabled, aligned, cu_seqlens=cu_seqlens,
    )
    pressure = ((info >> 16) - 8).clamp(0, 8) * 0.125
    return pressure, info & 127, (info & 8192) != 0, final_tags, final_meta, values
