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

from fla.ops.hda.naive import naive_recurrent_hda
from fla.ops.hda.slots import advance, filter_channels, load_slots, saturate, store_slots, visit_slot
from fla.ops.hda.state import HDAState, validate
from fla.ops.utils.op import unflatten_program_id
from fla.utils import IS_NVIDIA


@triton.jit
def gates(
    b, m, spread, dot, pressure, nearest, active, support
):
    angle = saturate(8.0 * dot - 7.0)
    align = angle * angle
    z = saturate(2.0 - 128.0 * m) * tl.maximum(align, spread)
    z = tl.where((dot > 0.875) | (spread > 0.25), z, 0.0)
    hit = saturate((13 - nearest) * 0.5)
    reset = saturate((14 - nearest) * 0.5) * tl.where(active, 1.0, saturate(16.0 * b - 1.0))
    reset *= tl.where(active, 1.0, tl.maximum(pressure, saturate(4.0 * (b - 0.125))))
    x = saturate(4.0 * (b - 0.375 - 0.4375 * pressure * (1.0 - hit)))
    a = x * x * (3.0 - 2.0 * x)
    high = saturate(16.0 * (b - 0.9375))
    c = 0.9375 * a
    w = 0.625 * a
    c += high * (1.0 - c)
    w += high * (1.0 - w)
    c += align * (support * (c + reset * (1.0 - c)) - c)
    w += align * (support * (w + reset * (0.625 - w)) - w)
    w *= 1.0 - 0.25 * support * align * (1.0 - high)
    clock = (1.0 - z) + z * a * 0.125
    return (1.0 - z) * b + z * c, (1.0 - z) * b + z * w, clock


@triton.jit(do_not_specialize=['T'])
def fused_recurrent_hda_fwd_kernel(
    q, k, v, g, beta, h0, tags, meta, o, ht, final_tags, final_meta, cu_seqlens,
    scale, T, H: tl.constexpr, HV: tl.constexpr, D: tl.constexpr, BV: tl.constexpr,
):
    i_v, i_h, i_n = unflatten_program_id(D // BV, HV)
    i_nh = i_n * HV + i_h
    if cu_seqlens is not None:
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    else:
        bos, eos = i_n * T, (i_n + 1) * T
    o_k = tl.arange(0, D)
    o_v = i_v * BV + tl.arange(0, BV)
    o_h = (i_nh * D + o_k[:, None]) * D + o_v[None, :]
    if h0 is None:
        b_h = tl.full((D, BV), 0., tl.float32)
    else:
        b_h = tl.load(h0 + o_h)
    bank, mask, silent = load_slots(tags, meta, i_nh, D)
    for t in tl.range(bos, eos, num_stages=1):
        i = t * HV + i_h
        idx = (t * H + i_h // (HV // H)) * D
        b_q = tl.load(q + idx + o_k).to(tl.float32)
        b_k = tl.load(k + idx + o_k).to(tl.float32)
        b_v = tl.load(v + i * D + o_v).to(tl.float32)
        b_full = tl.load(v + i * D + o_k).to(tl.float32)
        b_g = tl.load(g + i * D + o_k).to(tl.float32)
        b_beta = saturate(tl.load(beta + i).to(tl.float32))
        kk = tl.sum(b_k * b_k, 0)
        vv = tl.sum(b_full * b_full, 0)
        rate, mean, alpha, _ = filter_channels(
            tl.reshape(b_k, (1, D)), tl.reshape(tl.maximum(0., tl.minimum(104., -b_g)), (1, D)), D,
        )
        m = tl.sum(mean, 0)
        spread = tl.sum(alpha, 0)
        b_q *= tl.rsqrt(tl.maximum(tl.sum(b_q * b_q, 0), 1.e-24))
        b_k *= tl.rsqrt(tl.maximum(kk, 1.e-24))
        dot = tl.sum(b_q * b_k, 0)
        quiet = 16. * vv < kk
        if (m < 0.015625) & ((dot > 0.875) | (spread > 0.25)):
            read = quiet | ((silent == 0) & (b_beta < 0.125))
            bank, distance, payload = visit_slot(
                bank, k + idx, v + i * D, kk, vv, read, b_beta >= 0.875, dot > 0.875, D,
            )
            amp = payload[0].to(tl.float32, bitcast=True)
            code = tl.full((), 0, tl.int32)
            for j in tl.static_range(D // 32):
                code = tl.where((i_v * BV) // 32 == j, payload[1 + j], code)
            anchor = tl.where(((code >> (o_v & 31)) & 1) == 0, amp, -amp)
            pressure = saturate((libdevice.popc(mask) - 8) * 0.125)
            support = saturate(4. * vv / tl.maximum(kk, 1.e-24) - 0.25)
            c, w, clock = gates(b_beta, m, spread, dot, pressure, distance, (silent != 0) | quiet, support)
        else:
            c, w, clock = b_beta, b_beta, tl.full((), 1., tl.float32)
            amp = tl.full((), 0., tl.float32)
            anchor = tl.full((BV,), 0., tl.float32)
        mask, silent = advance(mask, silent, b_beta, quiet)
        b_h *= tl.exp(-tl.reshape(rate, (D,)) * clock)[:, None]
        pred = tl.sum(b_h * b_k[:, None], 0)
        b_h += b_k[:, None] * (w * b_v - c * pred)[None, :]
        b_o = tl.sum(b_h * b_q[:, None], 0)
        tl.store(o + i * D + o_v, scale * tl.where(amp > 0., 0.125 * b_o + 0.875 * anchor, b_o))
    if ht is not None:
        tl.store(ht + o_h, b_h)
        if i_v == 0:
            store_slots(final_tags, final_meta, i_nh, bank, mask, silent, D)


def fused_recurrent_hda(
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
    """Run HDA 2.0 for inference. Accepts the same tensors and cache as chunk_hda. Backward is unsupported."""
    scale, offsets = validate(q, k, v, g, beta, scale, initial_state, cu_seqlens)
    if torch.is_grad_enabled() and (
        any(x.requires_grad for x in (q, k, v, g, beta)) or (initial_state is not None and initial_state.matrix.requires_grad)
    ):
        raise RuntimeError("fused_recurrent_hda is inference-only. Use chunk_hda for gradients.")
    if not (IS_NVIDIA and v.is_cuda) or v.dtype == torch.float64:
        return naive_recurrent_hda(q, k, v, g, beta, scale, initial_state, output_final_state, cu_seqlens)
    B, T, HV, D = v.shape
    n = len(offsets) - 1 if offsets is not None else B
    h0, tags, meta = (None, None, None) if initial_state is None else (x.contiguous() for x in initial_state)
    state = None
    ht = final_tags = final_meta = None
    if output_final_state:
        ht = torch.empty((n, HV, D, D), dtype=torch.float32, device=v.device)
        final_tags = torch.empty((n, HV, 4 + D // 32, 64), dtype=torch.int32, device=v.device)
        final_meta = torch.empty((n, HV, 2), dtype=torch.int32, device=v.device)
        state = HDAState(ht, final_tags, final_meta)
    out = torch.empty(v.shape, dtype=v.dtype, device=v.device)
    BV = 16
    with torch.cuda.device(v.device):
        fused_recurrent_hda_fwd_kernel[(n * HV * (D // BV),)](
            q.contiguous(), k.contiguous(), v.contiguous(), g.contiguous(), beta.contiguous(),
            h0, tags, meta, out, ht, final_tags, final_meta, None if cu_seqlens is None else cu_seqlens.contiguous(),
            scale, T, q.shape[2], HV, D, BV, num_warps=1,
        )
    return out, state
