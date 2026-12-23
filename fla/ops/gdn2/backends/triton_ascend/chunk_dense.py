# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Range checks for the dense BF16 GDN-2 contractions on Ascend 910_93."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from fla.utils import ascend_compile_kwargs, get_device_arch
from fla.utils.ascend_ub_manager import get_npu_properties, get_ub_manager


@triton.jit(do_not_specialize=['blocks'])
def _dense_range_kernel(q, k, g, b, dAqk, dAkk, bad, blocks, H: tl.constexpr, K: tl.constexpr, BT: tl.constexpr):
    rows = tl.arange(0, BT)
    for task in tl.range(tl.program_id(0), blocks, tl.num_programs(0)):
        i = tl.cast(task, tl.int64)
        start = i * (BT * min(BT, K))
        off = tl.arange(0, BT * min(BT, K))
        gate = tl.load(g + start + off)
        ok = (gate >= -120.0) & (gate <= 0.0)
        ok = ok & (tl.abs(tl.load(q + start + off).to(tl.float32)) <= 4096.0)
        ok = ok & (tl.abs(tl.load(k + start + off).to(tl.float32)) <= 4096.0)
        ok = ok & (tl.abs(tl.load(b + start + off).to(tl.float32)) <= 4096.0)
        invalid = tl.max(tl.where(ok, 0.0, 1.0), axis=0)
        if dAqk is not None:
            if task < blocks // tl.cdiv(K, BT):
                base = ((i // H) * BT * H + i % H) * BT
                o_a = rows[:, None] * (H * BT) + rows[None, :]
                aq = tl.load(dAqk + base + o_a).to(tl.float32)
                ak = tl.load(dAkk + base + o_a).to(tl.float32)
                # The dense backward consumes whole tiles. Noncausal scores need the masked kernel.
                limit = tl.where(rows[:, None] >= rows[None, :], 16777216.0, 0.0)
                valid = (tl.abs(aq) <= limit) & (tl.abs(ak) <= limit)
                invalid += tl.max(tl.max(tl.where(valid, 0.0, 1.0), axis=1), axis=0)
        tl.store(bad + i, invalid)


def use_dense_tiles(k: torch.Tensor, cu_seqlens: torch.Tensor | None) -> bool:
    B, T, H, K = k.shape
    return (
        cu_seqlens is None and T % 64 == 0 and K in (32, 64, 128, 192, 256)
        and k.dtype == torch.bfloat16 and get_device_arch().lower().startswith('ascend910_93')
        and get_ub_manager().ub_capacity_bytes >= 192 * 1024
        and 64 * get_npu_properties()['num_aicore'] <= B * T * H
        and H * max(K, 64) * 64 < 2 ** 31
    )


def can_factor_dense(
    q: torch.Tensor,
    k: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    safe_gate: bool,
    dAqk: torch.Tensor | None = None,
    dAkk: torch.Tensor | None = None,
) -> bool:
    """Check all FP32 exponent arguments before factoring the causal gate differences."""
    if safe_gate or not use_dense_tiles(k, cu_seqlens) or torch.npu.is_current_stream_capturing():
        return False
    if q.dtype != k.dtype or b.dtype != k.dtype or g.dtype != torch.float32:
        return False
    if q.shape != k.shape or b.shape != k.shape or g.shape != k.shape:
        return False
    if dAqk is not None and (dAqk.dtype != torch.float32 or dAkk is None or dAkk.dtype != torch.float32):
        return False

    # Centering the cumulative log2 gates at -60 bounds each factor by 2**60.
    # A 64-term gradient contraction then needs at most 60 + 12 + 12 + 24 + 6 + 1
    # as a worst-case base-2 exponent, including both key contributions.
    H, K = k.shape[-2:]
    blocks = g.numel() // (64 * min(64, K))
    bad = g.new_empty(blocks)
    cores = get_npu_properties()['num_vectorcore']
    _dense_range_kernel[(cores,)](q, k, g, b, dAqk, dAkk, bad, blocks, H, K, 64, **ascend_compile_kwargs())
    # A single scalar read admits the entire launch, including every head and channel.
    return bad.amax().item() == 0


def bwd_state_k32(q, k, w, do, dv, gk, h0, dht, scale, **_):
    """Keep the 32-channel scheduling decision local to dense GDN-2 training."""
    from fla.ops.common.backends.triton_ascend.chunk_delta_h import (
        _DHU_COMPILE,
        _launch_core_grid,
        chunk_gated_delta_rule_h_bwd_kernel,
    )

    B, T, H, K = k.shape
    dh = q.new_empty(B, T // 64, H, K, 32)
    dh0 = torch.empty_like(h0) if h0 is not None else None
    dv2 = torch.empty_like(dv)
    _launch_core_grid(
        kernel=chunk_gated_delta_rule_h_bwd_kernel,
        task_num=B * H * 2,
        kernel_kwargs=dict(
            q=q, k=k, w=w, g=None, g_exp=None, g_ratio=None, g_last_exp=None, gk=gk,
            dht=dht, dh0=dh0, do=do, dh=dh, dv=dv, dv2=dv2, cu_seqlens=None, chunk_offsets=None,
            scale=float(scale), T=T, H=H, HV=H, K=K, V=32, BT=64, BK=32, BV=16,
            USE_G=False, USE_G_PRECOMP=False, USE_GK=True, USE_INITIAL_STATE=h0 is not None,
            USE_FINAL_STATE_GRADIENT=dht is not None, STATE_V_FIRST=False, IS_VARLEN=False,
            MASK_DMA=False, SKIP_LAST_STATE=False,
        ),
        **_DHU_COMPILE,
    )
    return dh, dh0, dv2
