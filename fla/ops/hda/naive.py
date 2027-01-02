# Copyright (c) 2023-2027, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
# HDA contributions (c) 2027 Vladislav Balashov (XRedMzK), available under MIT or CC BY 4.0.

from functools import partial

import torch
from torch.nn import functional as F

from fla.ops.hda.state import HDAState, fields, segmented, validate


def codes(x):
    """Two signed bit patterns. Use signs on the current precision grid."""
    d = x.size(-1)
    bits = (x[..., :: d // 64] < 0).to(torch.int32).unflatten(-1, (2, 32))
    return (bits << torch.arange(32, dtype=torch.int32, device=x.device)).sum(-1, dtype=torch.int32)


def ones(x):
    a = x - ((x >> 1) & 0x55555555)
    a = (a & 0x33333333) + ((a >> 2) & 0x33333333)
    a = (a + (a >> 4)) & 0x0F0F0F0F
    return ((a * 0x01010101) >> 24) & 63


def unpack(words, dtype):
    values = words[..., 1:] if dtype != torch.float64 else words[..., 2:]
    bits = torch.arange(32, dtype=torch.int32, device=values.device)
    signs = 1 - 2 * ((values[..., None] >> bits) & 1)
    # A single packed token can have an odd int32 storage offset despite being contiguous.
    raw = words[..., :2].clone(memory_format=torch.contiguous_format) if dtype == torch.float64 else words[..., :1]
    amp = raw.view(dtype)
    return amp, signs.flatten(-2) * amp


def blend(out, payload):
    amp, aux = unpack(payload, out.dtype)
    return torch.where(amp > 0, out * 0.125 + aux * 0.875, out)


@torch.no_grad()
def history(k, v, kk, vv, b, state, open_, aligned):
    """Replay discrete decisions chronologically without differentiating through slot contents."""
    B, T, H, D = v.shape
    F0 = fields(D, v.dtype)
    iw = F0 - 3
    I = torch.int32
    opt = {"device": v.device, "dtype": I}
    if state is None:
        tags = torch.zeros((B, H, F0, 64), **opt)
        meta = torch.zeros((B, H, 2), **opt)
    else:
        tags, meta = state.tags, state.meta
    mask, packed = meta.unbind(-1)
    quiet = vv * 16 < kk

    def masks(bits, initial, width):
        i = torch.arange(width, **opt)
        old = (initial[..., None] >> (width - 1 - i)) & 1
        data = torch.cat((old, bits.transpose(1, 2).int()), -1)
        return (data.unfold(-1, width, 1) << (width - 1 - i)).sum(-1, dtype=I)

    density = masks((b >= 0.5) & (b < 0.9375), mask, 32)
    silence = masks(quiet, packed >> 8, 24)
    active = silence[..., :-1].transpose(1, 2) != 0
    read = quiet | (~active & (b < 0.125))
    flags = open_.int() + 2 * read.int() + 4 * (b >= 0.875).int() + 8 * aligned.int()
    bits = torch.arange(32, **opt)
    value = (((v < 0).int().unflatten(-1, (D // 32, 32))) << bits).sum(-1, dtype=I)
    amp = (vv / D).sqrt().contiguous().view(I).reshape(B, T, H, -1)
    reliable = codes(0.25 * kk[..., None] - k.square() * D)
    records = torch.cat([flags[..., None], codes(k), reliable, amp, value], -1)
    records = records.transpose(1, 2).reshape(B * H, T, -1).tolist()
    bank = tags.transpose(-1, -2).reshape(B * H, 64, F0).tolist()
    result = []

    def pair(x, y):
        return (x & 0xFFFFFFFF) | ((y & 0xFFFFFFFF) << 32)

    empty = [0] * iw
    for cache, steps in zip(bank, records, strict=True):
        keys = [pair(a[0], a[1]) for a in cache]
        for flag, lo, hi, rl, rh, *val in steps:
            dist = 64
            route = empty
            if flag & 1:
                key = pair(lo, hi)
                mask = pair(rl, rh)
                cost = 1000
                loc = 0
                victim = 0
                oldest = -1
                for i, row in enumerate(cache):
                    p = 129 if row[2] == 0 else row[2] + 64 * (not any(row[3: F0 - D // 32]))
                    if p > oldest:
                        oldest, victim = p, i
                    if row[2]:
                        diff = key ^ keys[i]
                        e = diff.bit_count() + 2 * (diff & mask).bit_count()
                        if e < cost:
                            loc, cost = i, e
                dist = min(64, 64 * cost // (64 + 2 * mask.bit_count()))
                want = bool(flag & 2)
                hit = dist < (14 if want else 11)
                if hit or flag & 6:
                    if not hit:
                        loc = victim
                    rank = cache[loc][2] or 65
                    for row in cache:
                        if 0 < row[2] < rank:
                            row[2] += 1
                    if hit and want:
                        cache[loc][2] = 1
                        if flag & 8:
                            route = cache[loc][3:]
                    else:
                        keys[loc] = key
                        cache[loc] = [lo, hi, 1, *(empty if want else val)]
            result.append([dist, *route])
    info = torch.tensor(result, **opt).reshape(B, H, T, -1).transpose(1, 2)
    tags = torch.tensor(bank, **opt).view(B, H, 64, F0).transpose(-1, -2).contiguous()
    meta = torch.stack((density[..., -1], silence[..., -1] << 8), -1)
    pressure = ((ones(density[..., :-1]) - 8).clamp(0, 8).transpose(1, 2) * 0.125).to(b.dtype)
    return pressure, info[..., 0], active | quiet, tags, meta, info[..., 1:].contiguous()


def prepare(q, k, v, g, b, state, lookup=history):
    """Expand grouped inputs just once. All continuous gates participate in backprop."""
    groups = v.size(2) // k.size(2)
    q, k = (t.repeat_interleave(groups, dim=2) for t in (q, k))
    kk = k.square().sum(-1)
    vv = v.square().sum(-1)
    b = b.clamp(0, 1)
    side = (k >= 0).to(v.dtype) * 2 - 1
    r = (-g).clamp(0, 104)
    m = r.mean(-1)
    diff = r - m[..., None]
    var = diff.square().mean(-1)
    cov = (diff * side).mean(-1)
    sign_score = cov.square() / (var * (1 - side.mean(-1).square())).clamp_min(1.0e-30)
    keyvar = (kk / k.size(-1) - k.mean(-1).square()).clamp_min(0)
    linear_score = (k * diff).mean(-1).square() / (var * keyvar).clamp_min(1.0e-30)
    retain = (2 - 4 * torch.maximum(sign_score, linear_score)).clamp(0, 1)
    spread = (4 * var / (var + m.square()).clamp_min(1.0e-30)).clamp(0, 1) * retain
    raw_k = k
    q, k = (F.normalize(t, dim=-1) for t in (q, k))
    dot = (q * k).sum(-1)
    aligned = dot > 0.875
    open_ = (m < 0.015625) & (aligned | (spread > 0.25))
    pressure, nearest, active, tags, meta, payload = lookup(raw_k, v, kk, vv, b, state, open_, aligned)
    align = (8 * dot - 7).clamp(0, 1).square()
    z = (2 - 128 * m).clamp(0, 1) * torch.maximum(align, spread) * open_
    hit = ((13 - nearest).clamp(0, 2) * 0.5).to(b.dtype)
    reset = ((14 - nearest).clamp(0, 2) * 0.5).to(b.dtype) * torch.where(
        active, 1.0, (16 * b - 1).clamp(0, 1)
    )
    reset = reset * torch.where(active, 1.0, torch.maximum(pressure, (4 * (b - 0.125)).clamp(0, 1)))
    u = (4 * (b - 0.375 - 0.4375 * pressure * (1 - hit))).clamp(0, 1)
    a = u.square() * (3 - 2 * u)
    high = (16 * (b - 0.9375)).clamp(0, 1)
    support = (4 * vv / kk.clamp_min(1.0e-24) - 0.25).clamp(0, 1)

    def gain(weight, cap):
        old = weight * a
        old = old + high * (1 - old)
        corrected = old + align * (support * (old + reset * (cap - old)) - old)
        if cap == 0.625:
            corrected = corrected * (1 - 0.25 * support * align * (1 - high))
        return (1 - z) * b + z * corrected

    c, w = gain(0.9375, 1.0), gain(0.625, 0.625)
    rate = m[..., None] + retain[..., None] * diff
    clock = (1 - z) + z * a * 0.125
    return q, k, -rate * clock[..., None], c, w, tags, meta, payload


def recurrence(q, k, v, g, b, state, save, *, scale):
    B, T, H, D = v.shape
    out_dtype = v.dtype
    dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
    q, k, v, g, b = (x.to(dtype) for x in (q, k, v, g, b))
    mem = v.new_zeros(B, H, D, D) if state is None else state.matrix.to(dtype)
    q, k, log, c, w, tags, meta, payload = prepare(q, k, v, g, b, state)
    outs = []
    for j in range(T):
        prior = mem * log[:, j].exp()[..., None]
        key = k[:, j, :, :, None]
        pred = (prior * key).sum(-2)
        update = w[:, j, :, None] * v[:, j] - c[:, j, :, None] * pred
        mem = prior + key * update.unsqueeze(-2)
        outs.append((mem * q[:, j, :, :, None]).sum(-2))
    return (blend(torch.stack(outs, 1), payload) * scale).to(out_dtype), HDAState(mem, tags, meta) if save else None


def naive_recurrent_hda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: HDAState | None = None,
    output_final_state: bool = False,
    cu_seqlens: torch.Tensor | None = None,
) -> tuple[torch.Tensor, HDAState | None]:
    """Differentiable token-by-token reference with the same input and state contract as chunk_hda."""
    scale, offsets = validate(q, k, v, g, beta, scale, initial_state, cu_seqlens)
    return segmented(partial(recurrence, scale=scale), (q, k, v, g, beta), initial_state, output_final_state, offsets)
