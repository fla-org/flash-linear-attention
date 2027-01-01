# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from __future__ import annotations

import torch

from fla.ops.interdomain_attn.chunk_bwd import chunk_interdomain_attn_bwd
from fla.ops.interdomain_attn.chunk_fwd import chunk_interdomain_attn_fwd
from fla.ops.interdomain_attn.utils import (
    InterdomainState,
    validate_cu_seqlens,
    validate_initial_state,
    validate_interdomain_inputs,
)
from fla.utils import autocast_custom_bwd, autocast_custom_fwd, input_guard


class ChunkInterdomainAttnFunction(torch.autograd.Function):
    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        log_decay: torch.Tensor,
        readout: torch.Tensor,
        h_k0: torch.Tensor | None,
        h_v0: torch.Tensor | None,
        output_final_state: bool,
        cu_seqlens: torch.LongTensor | None,
        cu_seqlens_cpu: torch.LongTensor | None,
        output_alpha: bool,
    ):
        (
            o,
            ht_k,
            ht_v,
            h_k_all_r,
            h_k_all_i,
            h_v_all_r,
            h_v_all_i,
            a_r,
            a_i,
            alpha,
            beta_r,
            beta_i,
            chunk_indices,
            chunk_offsets,
        ) = chunk_interdomain_attn_fwd(
            q=q,
            k=k,
            v=v,
            log_decay=log_decay,
            readout=readout,
            h_k0=h_k0,
            h_v0=h_v0,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            cu_seqlens_cpu=cu_seqlens_cpu,
            output_alpha=output_alpha,
        )
        if output_alpha:
            ctx.save_for_backward(
                q,
                k,
                v,
                log_decay,
                readout,
                h_k_all_r,
                h_k_all_i,
                h_v_all_r,
                h_v_all_i,
                a_r,
                a_i,
                alpha,
                beta_r,
                beta_i,
                cu_seqlens,
                chunk_indices,
                chunk_offsets,
            )
            ctx.set_materialize_grads(False)
        return o, ht_k, ht_v

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx, do, dht_k, dht_v):
        (
            q,
            k,
            v,
            log_decay,
            readout,
            h_k_all_r,
            h_k_all_i,
            h_v_all_r,
            h_v_all_i,
            a_r,
            a_i,
            alpha,
            beta_r,
            beta_i,
            cu_seqlens,
            chunk_indices,
            chunk_offsets,
        ) = ctx.saved_tensors
        dq, dk, dv, dlog_decay, dreadout, dh0_k, dh0_v = chunk_interdomain_attn_bwd(
            q=q,
            k=k,
            v=v,
            log_decay=log_decay,
            readout=readout,
            h_k_all_r=h_k_all_r,
            h_k_all_i=h_k_all_i,
            h_v_all_r=h_v_all_r,
            h_v_all_i=h_v_all_i,
            a_r=a_r,
            a_i=a_i,
            alpha=alpha,
            beta_r=beta_r,
            beta_i=beta_i,
            do=do,
            dht_k=dht_k,
            dht_v=dht_v,
            need_dh0_k=ctx.needs_input_grad[5],
            need_dh0_v=ctx.needs_input_grad[6],
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
        )
        return (
            dq if ctx.needs_input_grad[0] else None,
            dk if ctx.needs_input_grad[1] else None,
            dv if ctx.needs_input_grad[2] else None,
            dlog_decay if ctx.needs_input_grad[3] else None,
            dreadout if ctx.needs_input_grad[4] else None,
            dh0_k if ctx.needs_input_grad[5] else None,
            dh0_v if ctx.needs_input_grad[6] else None,
            None,
            None,
            None,
            None,
        )


@input_guard
def chunk_interdomain_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    readout: torch.Tensor,
    initial_state: InterdomainState | None = None,
    output_final_state: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, InterdomainState | None]:
    """Chunkwise Triton implementation of Interdomain Attention (§3.2).

    Each of `q`, `k` and `v` can independently use BF16 or FP32.

    Args:
        q (torch.Tensor):
            Query tensor of shape `[B, T, H, K]`.
        k (torch.Tensor):
            Normalized key-feature tensor of shape `[B, T, Hkv, K]`.
        v (torch.Tensor):
            Normalized value tensor of shape `[B, T, Hkv, V]`.
        log_decay (torch.Tensor):
            Complex log-decay parameters of shape `[Hkv, M, 2]` in FP32 (`Re < 0`).
        readout (torch.Tensor):
            Folded complex readout matrix `C_tilde = C diag(B_bar)` of shape `[H, M, M, 2]` in FP32.
        initial_state (tuple[torch.Tensor, torch.Tensor], Optional):
            Initial `(h_k, h_v)` state tuple of FP32 shapes `([N, Hkv, K, M, 2], [N, Hkv, M, V, 2])`.
            Default: `None`.
        output_final_state (bool, Optional):
            Whether to return the final `(h_k, h_v)` state tuple. Default: `False`.
        cu_seqlens (torch.LongTensor, Optional):
            Strictly increasing cumulative sequence lengths of shape `[N + 1]` for packed sequences (`B == 1`).
            Default: `None`.
        cu_seqlens_cpu (torch.LongTensor, Optional):
            CPU copy that must equal `cu_seqlens`. Trusted for accelerator inputs to avoid a device sync. Default: `None`.

    Returns:
        `o` has shape `[B, T, H, V]` in `q.dtype`.
        The final state is `(h_k, h_v)` in FP32 or `None`.
    """
    if q.device.type == 'cpu':
        raise ValueError("`chunk_interdomain_attn` requires an accelerator device; use `naive_chunk_interdomain_attn` on CPU.")
    B, T, H, Hkv, K, V, M = validate_interdomain_inputs(
        q=q,
        k=k,
        v=v,
        log_decay=log_decay,
        readout=readout,
        allow_fp64=False,
    )
    cu_seqlens, cu_seqlens_cpu, N = validate_cu_seqlens(
        cu_seqlens=cu_seqlens,
        batch_size=B,
        seq_len=T,
        device=q.device,
        cu_seqlens_cpu=cu_seqlens_cpu,
    )
    state = validate_initial_state(
        initial_state=initial_state,
        num_seqs=N,
        num_kv_heads=Hkv,
        K=K,
        V=V,
        M=M,
        device=q.device,
        state_dtype=torch.float32,
    )
    h_k0, h_v0 = (None, None) if state is None else state
    output_alpha = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad
        for t in (q, k, v, log_decay, readout, h_k0, h_v0)
    )
    o, ht_k, ht_v = ChunkInterdomainAttnFunction.apply(
        q,
        k,
        v,
        log_decay,
        readout,
        h_k0,
        h_v0,
        output_final_state,
        cu_seqlens,
        cu_seqlens_cpu,
        output_alpha,
    )
    final_state = (ht_k, ht_v) if output_final_state else None
    return o, final_state
