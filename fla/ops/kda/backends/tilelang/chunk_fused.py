# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Fused TileLang implementation of ``chunk_kda`` for Hopper (forward and backward).

The core op works on 64-token chunks of equal-length sequences or of variable-length sequences each padded to whole
chunks. The wrapper maps every supported ``chunk_kda`` call onto it: gate / beta activation, GVA head expansion,
V-first state layout and zero padding are applied with differentiable PyTorch ops, so autograd handles their
gradients. Zero-padded tokens are exact no-ops: ``k = 0`` adds nothing to the state and ``g = 0`` decays nothing.

Diagonal blocks of the intra-chunk matrices factor the gate around their first row on a clamped cumsum. With
``safe_gate=True`` (gates in ``[lower_bound, 0)``, ``lower_bound >= -5``) whole 16x16 blocks are used and the clamp
(``-5.3``) never triggers: the op computes the exact KDA recurrence. Otherwise 8x8 sub-blocks clamp the per-token log
gate at ``-10`` (``chunk_fused_intra.GATE_CLAMP_LOG2``): a pair ``(i, j)`` of one sub-block is affected only if a token
between them has a log gate below ``-10``; its true and computed weights are then both below ``e^-10``, so the
absolute error per weight is below ``4.6e-5``. All gate references are causal, so outputs and prefix-loss gradients of
a prefix do not depend on later tokens.
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from fla.ops.common.gate import fused_beta_sigmoid
from fla.ops.kda.backends.tilelang.chunk_fused_bwd import chunk_kda_fused_bwd_chunk, chunk_kda_fused_bwd_dhu
from fla.ops.kda.backends.tilelang.chunk_fused_fwd import chunk_kda_fused_fwd_h
from fla.ops.kda.backends.tilelang.chunk_fused_intra import chunk_kda_fused_fwd_intra
from fla.ops.kda.gate import fused_kda_gate
from fla.utils import autocast_custom_bwd, autocast_custom_fwd, input_guard, tensor_cache

BT = 64


class ChunkKDAFusedFunction(torch.autograd.Function):

    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float,
        initial_state: torch.Tensor | None,
        output_final_state: bool,
        use_qk_l2norm_in_kernel: bool,
        safe_gate: bool,
        chunk_offsets: torch.Tensor | None,
    ):
        G, Aqk, Ainv, qg, kg, kd, egl, q, k, q_rstd, k_rstd = chunk_kda_fused_fwd_intra(
            q=q,
            k=k,
            g=g,
            beta=beta,
            scale=scale,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            safe_gate=safe_gate,
        )
        o, h, ht = chunk_kda_fused_fwd_h(
            qg=qg,
            kg=kg,
            kd=kd,
            v=v,
            Ainv=Ainv,
            Aqk=Aqk,
            egl=egl,
            beta=beta,
            initial_state=initial_state,
            output_final_state=output_final_state,
            chunk_offsets=chunk_offsets,
        )
        ctx.save_for_backward(q, q_rstd, k, k_rstd, v, G, beta, Aqk, Ainv, h, qg, kg, kd, egl, initial_state, chunk_offsets)
        ctx.scale = scale
        ctx.safe_gate = safe_gate
        ctx.g_dtype = g.dtype
        ctx.num_seqs = chunk_offsets.shape[0] - 1 if chunk_offsets is not None else q.shape[0]
        return o, ht

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx, do: torch.Tensor, dht: torch.Tensor | None):
        q, q_rstd, k, k_rstd, v, G, beta, Aqk, Ainv, h, qg, kg, kd, egl, initial_state, chunk_offsets = ctx.saved_tensors
        dh, dv, dh0 = chunk_kda_fused_bwd_dhu(
            qg=qg,
            kg=kg,
            kd=kd,
            do=do,
            Ainv=Ainv,
            Aqk=Aqk,
            egl=egl,
            beta=beta,
            dht=dht,
            num_seqs=ctx.num_seqs,
            chunk_offsets=chunk_offsets,
        )
        dq, dk, dg, db = chunk_kda_fused_bwd_chunk(
            q=q,
            k=k,
            G=G,
            kg=kg,
            kd=kd,
            v=v,
            do=do,
            dv=dv,
            Ainv=Ainv,
            Aqk=Aqk,
            egl=egl,
            beta=beta,
            h=h,
            dh=dh,
            scale=ctx.scale,
            q_rstd=q_rstd,
            k_rstd=k_rstd,
            safe_gate=ctx.safe_gate,
        )
        return (dq.to(q.dtype), dk.to(k.dtype), dv, dg.to(ctx.g_dtype), db.to(beta.dtype), None,
                dh0 if initial_state is not None else None, None, None, None, None)


@triton.jit
def chunk_kda_fused_gather_rows_kernel(x, y, idx, D, BD: tl.constexpr):
    i_r, i_d = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_src = tl.load(idx + i_r).to(tl.int64)
    o_d = i_d * BD + tl.arange(0, BD)
    m_d = o_d < D
    b_x = tl.load(x + i_src * D + o_d, mask=m_d & (i_src >= 0), other=0)
    tl.store(y + i_r * D + o_d, b_x, mask=m_d)


def _gather_rows(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """``y[0, r] = x[0, idx[r]]`` for ``idx[r] >= 0`` and zero otherwise."""
    D = x[0].numel() // x.shape[1]
    y = x.new_empty(1, idx.shape[0], *x.shape[2:])
    BD = min(triton.next_power_of_2(D), 4096)
    chunk_kda_fused_gather_rows_kernel[(idx.shape[0], triton.cdiv(D, BD))](x, y, idx, D, BD=BD, num_warps=4)
    return y


class _VarlenPad(torch.autograd.Function):
    """Moves token ``t`` to position ``dst[t]`` of a zero-filled ``[1, T_pad, ...]`` tensor (``src`` is the inverse map)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, src: torch.Tensor, dst: torch.Tensor):
        ctx.save_for_backward(src, dst)
        return _gather_rows(x.contiguous(), src)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        src, dst = ctx.saved_tensors
        return _gather_rows(dy.contiguous(), dst), None, None


class _VarlenUnpad(torch.autograd.Function):
    """The inverse of `_VarlenPad`."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, src: torch.Tensor, dst: torch.Tensor):
        ctx.save_for_backward(src, dst)
        return _gather_rows(x.contiguous(), dst)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        src, dst = ctx.saved_tensors
        return _gather_rows(dy.contiguous(), src), None, None


@tensor_cache
def _prepare_varlen_layout(cu_seqlens: torch.LongTensor, cu_seqlens_cpu: torch.LongTensor | None):
    """Chunk offsets and token maps of the per-sequence chunk-padded layout (cached per ``cu_seqlens`` like fla's
    chunk indices, so the host sync happens once per batch rather than once per layer)."""
    cu_cpu = (cu_seqlens_cpu if cu_seqlens_cpu is not None else cu_seqlens.cpu()).long()
    lens = cu_cpu[1:] - cu_cpu[:-1]
    chunk_offsets_cpu = F.pad(((lens + BT - 1) // BT).cumsum(0), (1, 0))
    T_pad = int(chunk_offsets_cpu[-1]) * BT
    T_real = int(cu_cpu[-1])
    chunk_offsets = chunk_offsets_cpu.to(device=cu_seqlens.device, dtype=torch.int32)
    src, dst = None, None
    if bool((lens % BT != 0).any()):
        src, dst = _build_varlen_maps(cu_seqlens, T_real, T_pad)
    return chunk_offsets, T_pad, T_real, src, dst


def _build_varlen_maps(cu_seqlens: torch.LongTensor, T_real: int, T_pad: int):
    """``dst[t]``: padded position of token ``t`` (its sequence's padded start + offset).

    ``src`` is the inverse map, -1 on padding positions.
    """
    t = torch.arange(T_real, device=cu_seqlens.device)
    cu = cu_seqlens.long()
    seq_id = torch.searchsorted(cu[1:], t, right=True)
    padded_start = F.pad(((cu[1:] - cu[:-1] + BT - 1) // BT).cumsum(0), (1, 0))[:-1] * BT
    dst = t - cu[seq_id] + padded_start[seq_id]
    src = torch.full((T_pad,), -1, dtype=torch.long, device=cu.device).index_copy_(0, dst, t)
    return src, dst


def chunk_kda_tilelang_fused(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_gate_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """``chunk_kda`` semantics on the fused TileLang kernels; arguments as in `fla.ops.kda.chunk_kda`."""
    H, K, HV = q.shape[2], q.shape[3], v.shape[2]
    if scale is None:
        scale = K ** -0.5
    if use_gate_in_kernel:
        g = fused_kda_gate(g=g, A_log=A_log, dt_bias=dt_bias, lower_bound=lower_bound, output_dtype=torch.float32)
    if use_beta_sigmoid_in_kernel:
        beta = fused_beta_sigmoid(x=beta, scale=2.0 if allow_neg_eigval else 1.0)
    if HV != H:
        q = q.repeat_interleave(HV // H, dim=2)
        k = k.repeat_interleave(HV // H, dim=2)
    if initial_state is not None and state_v_first:
        initial_state = initial_state.transpose(-1, -2)

    T = q.shape[1]
    src, dst, chunk_offsets = None, None, None
    if cu_seqlens is None:
        T_pad = triton.cdiv(T, BT) * BT
    else:
        chunk_offsets, T_pad, T_real, src, dst = _prepare_varlen_layout(cu_seqlens, cu_seqlens_cpu)
        if T_real != T:
            if dst is None:
                src, dst = _build_varlen_maps(cu_seqlens, T_real, T_pad)
            # tokens after the last sequence are not attended to: their output is zero
            q, k, v, g, beta = (x[:, :T_real] for x in (q, k, v, g, beta))
    needs_pad = T_pad != T or dst is not None
    if needs_pad:
        if dst is None:
            q, k, v, g, beta = (F.pad(x, (0, 0) * (x.ndim - 2) + (0, T_pad - T)) for x in (q, k, v, g, beta))
        else:
            q, k, v, g, beta = (_VarlenPad.apply(x, src, dst) for x in (q, k, v, g, beta))

    o, ht = ChunkKDAFusedFunction.apply(
        q, k, v, g, beta, scale, initial_state, output_final_state, use_qk_l2norm_in_kernel, safe_gate, chunk_offsets,
    )
    if needs_pad:
        o = o[:, :T] if dst is None else _VarlenUnpad.apply(o, src, dst)
        if o.shape[1] != T:
            o = F.pad(o, (0, 0, 0, 0, 0, T - o.shape[1]))
    if ht is not None and state_v_first:
        ht = ht.transpose(-1, -2)
    return o, ht
