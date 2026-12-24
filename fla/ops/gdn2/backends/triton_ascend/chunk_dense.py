# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Dense BF16 GDN-2 range checks and state backward on Ascend 910_93."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from fla.utils import ascend_compile_kwargs, get_device_arch
from fla.utils.ascend_ub_manager import get_npu_properties, get_ub_manager

# center both factors at half the allowed log2 range to limit FP32 intermediates.
DENSE_GATE_SHIFT = tl.constexpr(60)
_MIN_LOG2_GATE = tl.constexpr(-2.0 * DENSE_GATE_SHIFT.value)
_MAX_OPERAND = tl.constexpr(2.0 ** 12)
_MAX_SCORE_GRAD = tl.constexpr(2.0 ** 24)


@triton.jit(do_not_specialize=['blocks'])
def _dense_range_kernel(q, k, g, b, dAqk, dAkk, bad, blocks, H: tl.constexpr, K: tl.constexpr, BT: tl.constexpr):
    o_t = tl.arange(0, BT)
    for task in tl.range(tl.program_id(0), blocks, tl.num_programs(0)):
        i = tl.cast(task, tl.int64)
        start = i * (BT * min(BT, K))
        o_x = tl.arange(0, BT * min(BT, K))
        b_g = tl.load(g + start + o_x)
        m_valid = (b_g >= _MIN_LOG2_GATE) & (b_g <= 0.0)
        m_valid = m_valid & (tl.abs(tl.load(q + start + o_x).to(tl.float32)) <= _MAX_OPERAND)
        m_valid = m_valid & (tl.abs(tl.load(k + start + o_x).to(tl.float32)) <= _MAX_OPERAND)
        m_valid = m_valid & (tl.abs(tl.load(b + start + o_x).to(tl.float32)) <= _MAX_OPERAND)
        invalid = tl.max(tl.where(m_valid, 0.0, 1.0), axis=0)
        if dAqk is not None:
            if task < blocks // tl.cdiv(K, BT):
                base = ((i // H) * BT * H + i % H) * BT
                o_a = o_t[:, None] * (H * BT) + o_t[None, :]
                b_dAqk = tl.load(dAqk + base + o_a).to(tl.float32)
                b_dAkk = tl.load(dAkk + base + o_a).to(tl.float32)
                # the dense backward consumes whole tiles, so noncausal scores must be zero.
                b_limit = tl.where(o_t[:, None] >= o_t[None, :], _MAX_SCORE_GRAD, 0.0)
                m_scores = (tl.abs(b_dAqk) <= b_limit) & (tl.abs(b_dAkk) <= b_limit)
                invalid += tl.max(tl.max(tl.where(m_scores, 0.0, 1.0), axis=1), axis=0)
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

    H, K = k.shape[-2:]
    blocks = g.numel() // (64 * min(64, K))
    bad = g.new_empty(blocks)
    cores = get_npu_properties()['num_vectorcore']
    _dense_range_kernel[(cores,)](q, k, g, b, dAqk, dAkk, bad, blocks, H, K, 64, **ascend_compile_kwargs())
    # one host read covers every head and channel in this launch.
    return bad.amax().item() == 0


def can_use_state_k32(
    k: torch.Tensor,
    v: torch.Tensor,
    qg: torch.Tensor,
    kg: torch.Tensor,
    w: torch.Tensor,
    do: torch.Tensor,
    dv: torch.Tensor,
    gk: torch.Tensor,
    h0: torch.Tensor | None,
    dht: torch.Tensor | None,
    *,
    state_v_first: bool,
    cu_seqlens: torch.LongTensor | None,
    chunk_size: int,
    chunk_indices: torch.LongTensor | None,
) -> bool:
    """Check the input layout and FP32 WY buffers required by the fixed 32×16 state tile."""
    return (
        k.device.type == 'npu' and k.shape[-1] == v.shape[-1] == 32 and k.dtype == torch.bfloat16
        and not state_v_first and cu_seqlens is None and chunk_indices is None
        and chunk_size == 64 and k.shape[1] >= 256 and k.shape[1] % 64 == 0
        and all(x.shape == k.shape and x.dtype == torch.float32 and x.is_contiguous() for x in (qg, kg, w, dv, gk))
        and do.shape == v.shape and do.is_contiguous() and do.dtype == torch.bfloat16
        and all(x is None or x.is_contiguous() for x in (h0, dht))
    )


def bwd_state_k32(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    do: torch.Tensor,
    dv: torch.Tensor,
    gk: torch.Tensor,
    h0: torch.Tensor | None,
    dht: torch.Tensor | None,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Use a full 32-channel key tile where the shared selector starts at 64."""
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
