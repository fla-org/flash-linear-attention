# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
from einops import rearrange

from fla.ops.cp import FLACPContext
from fla.ops.delta_rule.chunk import chunk_delta_rule_bwd
from fla.ops.gated_delta_rule.chunk_bwd import chunk_gated_delta_rule_bwd


def chunk_gated_delta_product_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None,
    beta: torch.Tensor,
    A: torch.Tensor,
    scale: float,
    num_householder: int,
    initial_state: torch.Tensor | None,
    do: torch.Tensor,
    dht: torch.Tensor | None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices_dp: torch.LongTensor | None = None,
    cp_context: FLACPContext | None = None,
):
    q_padded = q.new_zeros(q.shape[0], q.shape[1], num_householder, q.shape[2], q.shape[3])
    q_padded[:, :, -1] = q
    do_padded = do.new_zeros(do.shape[0], do.shape[1], num_householder, do.shape[2], do.shape[3])
    do_padded[:, :, -1] = do
    q_interleaved = rearrange(q_padded, 'b t n h d -> b (t n) h d')
    do_interleaved = rearrange(do_padded, 'b t n h d -> b (t n) h d')
    cu_seqlens_dp = cu_seqlens * num_householder if cu_seqlens is not None else None

    if g is not None:
        dq, dk, dv, db, dg, dh0, _, _ = chunk_gated_delta_rule_bwd(
            q=q_interleaved,
            k=k,
            v=v,
            g=g,
            beta=beta,
            A=A,
            scale=scale,
            initial_state=initial_state,
            do=do_interleaved,
            dht=dht,
            cu_seqlens=cu_seqlens_dp,
            cp_context=cp_context,
            chunk_indices=chunk_indices_dp,
        )
        dg = rearrange(dg, 'b (l n) h -> b l n h', n=num_householder)[:, :, 0].contiguous().to(g)
    else:
        dq, dk, dv, db, dh0 = chunk_delta_rule_bwd(
            q=q_interleaved,
            k=k,
            v=v,
            beta=beta,
            A=A,
            scale=scale,
            initial_state=initial_state,
            do=do_interleaved,
            dht=dht,
            cu_seqlens=cu_seqlens_dp,
            chunk_indices=chunk_indices_dp,
        )
        dg = None

    dq = rearrange(dq, 'b (l n) h d -> b l n h d', n=num_householder)[:, :, -1].contiguous()
    return dq, dk, dv, db, dg, dh0
