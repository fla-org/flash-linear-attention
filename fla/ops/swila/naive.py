# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
#
# Portions of this file are adapted from SwiLA:
#   Copyright (c) 2026 Hyun Dong Lee

from __future__ import annotations

import math

import torch


def swila_recurrence(q, k, v, beta, rho, pi_k, scale, initial_state):
    B, T, H, K = q.shape
    V, E = rho.shape[-2:]
    state = q.new_zeros(B, H, V, E, K) if initial_state is None else initial_state.float()
    output = q.new_empty(B, T, H, V)
    responsibilities = q.new_empty(B, T, H, V, E)
    q = q * scale
    for t in range(T):
        pred = torch.einsum('bhk,bhvek->bhve', k[:, t], state)
        error = v[:, t, :, :, None] - pred
        r = (pi_k[:, t] - 0.5 * error.square()).softmax(-1)
        state = state + beta[:, t, ..., None, None] * torch.einsum('bhk,bhve->bhvek', k[:, t], r * error)

        reads = torch.einsum('bhk,bhvek->bhve', q[:, t], state)
        output[:, t] = (rho[:, t] * reads).sum(-1)
        responsibilities[:, t] = r
    return output, state, responsibilities


def naive_recurrent_swila(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    pi_q: torch.Tensor,
    pi_k: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
    r"""
    Args:
        q (torch.Tensor):
            Queries of shape `[B, T, H, K]`.
        k (torch.Tensor):
            Keys of shape `[B, T, H, K]`.
        v (torch.Tensor):
            Values of shape `[B, T, H, V]`.
        beta (torch.Tensor):
            Update rates of shape `[B, T, H, V]`, shared across experts.
        pi_q (torch.Tensor):
            Query routing logits of shape `[B, T, H, V, E]`.
        pi_k (torch.Tensor):
            Key routing logits of shape `[B, T, H, V, E]`.
        scale (float, Optional):
            Query scale factor. Default: `None` (`1 / sqrt(K)`).
        initial_state (torch.Tensor, Optional):
            Initial state of shape `[N, H, V, E, K]` for `N` sequences. Default: `None` (zeros).
        output_final_state (bool, Optional):
            Whether to return the final state. Default: `False`.
        cu_seqlens (torch.Tensor, Optional):
            Nondecreasing offsets from 0 to `T` of shape `[N + 1]` for packed inputs with `B = 1`.
            Default: `None` (dense, `N = B`).

    Returns:
        o (torch.Tensor):
            Outputs of shape `[B, T, H, V]` with the same dtype as `q`.
        final_state (torch.Tensor, Optional):
            FP32 state of shape `[N, H, V, E, K]` if `output_final_state=True` else `None`.
        r (torch.Tensor):
            FP32 key posterior probabilities of shape `[B, T, H, V, E]`.
        rho (torch.Tensor):
            FP32 query routing probabilities of shape `[B, T, H, V, E]`.
    """
    if scale is None:
        scale = q.shape[-1] ** -0.5
    output_dtype = q.dtype
    rho = pi_q.float().softmax(-1)
    tensors = (q.float(), k.float(), v.float(), beta.float(), rho, pi_k.float())
    if cu_seqlens is None:
        output, state, r = swila_recurrence(*tensors, scale, initial_state)
    else:
        outputs, states, responsibilities = [], [], []
        offsets = cu_seqlens.tolist()
        for n, (start, end) in enumerate(zip(offsets, offsets[1:])):
            sequence = (x[:, start:end] for x in tensors)
            h0 = initial_state[n:n + 1] if initial_state is not None else None
            o_n, state_n, r_n = swila_recurrence(*sequence, scale, h0)
            outputs.append(o_n)
            states.append(state_n)
            responsibilities.append(r_n)
        output, state, r = torch.cat(outputs, dim=1), torch.cat(states, dim=0), torch.cat(responsibilities, dim=1)
    return output.to(output_dtype), state if output_final_state else None, r, rho


def naive_router_mi_loss(
    r: torch.Tensor,
    rho: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
) -> torch.Tensor:
    """Negative normalized mutual information, weighted equally per nonempty sequence and per router."""
    # the entropy epsilon rounds to zero in FP16, making log(0) possible
    r = r.float() if r.dtype in (torch.float16, torch.bfloat16) else r
    rho = rho.float() if rho.dtype in (torch.float16, torch.bfloat16) else rho
    experts = r.shape[-1]
    if experts == 1:
        return (r.sum() + rho.sum()) * 0
    if cu_seqlens is not None:
        cu_seqlens = cu_seqlens.unique_consecutive()

    def sequence_mean(p):
        # accumulate in FP64 to resolve small entropy differences on long sequences
        if cu_seqlens is None:
            return p.mean(1, dtype=torch.float64).to(p.dtype)
        return torch.segment_reduce(p.squeeze(0).double(), "mean", offsets=cu_seqlens).to(p.dtype)

    def entropy(p):
        return -(p * (p + 1e-8).log()).sum(-1)

    def negative_mi(p):
        return (sequence_mean(entropy(p)) - entropy(sequence_mean(p))).mean() / math.log(experts)

    return 0.5 * (negative_mi(r) + negative_mi(rho))
