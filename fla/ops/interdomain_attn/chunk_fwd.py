# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from __future__ import annotations

import torch
import triton

from fla.ops.interdomain_attn.chunk_fwd_h import (
    chunk_interdomain_attn_fwd_h_kernel,
)
from fla.ops.interdomain_attn.chunk_fwd_intra import (
    chunk_interdomain_attn_fwd_a_kernel,
    chunk_interdomain_attn_fwd_o_kernel,
)
from fla.ops.interdomain_attn.chunk_fwd_readout import (
    chunk_interdomain_attn_fwd_readout,
)
from fla.ops.interdomain_attn.utils import prepare_chunk_schedule


def chunk_interdomain_attn_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    readout: torch.Tensor,
    h_k0: torch.Tensor | None = None,
    h_v0: torch.Tensor | None = None,
    output_final_state: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
    chunk_size: int = 64,
    output_alpha: bool = True,
) -> tuple[
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor,
    torch.LongTensor | None,
    torch.LongTensor | None,
]:
    B, T, H, K = q.shape
    Hkv = k.shape[2]
    V = v.shape[3]
    M = log_decay.shape[1]
    BT = chunk_size

    if cu_seqlens is not None:
        chunk_indices, chunk_offsets = prepare_chunk_schedule(cu_seqlens_cpu, BT, q.device)
        NT = len(chunk_indices)
        N = len(cu_seqlens) - 1
    else:
        N = B
        NT = B * triton.cdiv(T, BT)
        chunk_indices = None
        chunk_offsets = None

    BK = min(64, max(16, triton.next_power_of_2(K)))
    BV = min(64, max(16, triton.next_power_of_2(V)))
    BM = min(64, max(16, triton.next_power_of_2(M)))

    h_k_all_r = torch.empty((NT, Hkv, K, M), device=q.device, dtype=torch.float32)
    h_k_all_i = torch.empty((NT, Hkv, K, M), device=q.device, dtype=torch.float32)
    h_v_all_r = torch.empty((NT, Hkv, M, V), device=q.device, dtype=torch.float32)
    h_v_all_i = torch.empty((NT, Hkv, M, V), device=q.device, dtype=torch.float32)

    ht_k = torch.empty((N, Hkv, K, M, 2), device=q.device, dtype=torch.float32) if output_final_state else None
    ht_v = torch.empty((N, Hkv, M, V, 2), device=q.device, dtype=torch.float32) if output_final_state else None

    a_r = torch.empty((B, T, H, M), device=q.device, dtype=torch.float32)
    a_i = torch.empty((B, T, H, M), device=q.device, dtype=torch.float32)
    o = torch.empty((B, T, H, V), device=q.device, dtype=q.dtype)

    NK = triton.cdiv(K, BK)
    NV = triton.cdiv(V, BV)
    NM = triton.cdiv(M, BM)

    chunk_interdomain_attn_fwd_h_kernel[(N * Hkv * NK * NM,)](
        x=k,
        log_decay=log_decay,
        h0=h_k0,
        h_all_r=h_k_all_r,
        h_all_i=h_k_all_i,
        ht=ht_k,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        T=T,
        Hkv=Hkv,
        D=K,
        M=M,
        ND=NK,
        NM=NM,
        BT=BT,
        BD=BK,
        BM=BM,
        TRANSPOSE_STATE=False,
    )

    chunk_interdomain_attn_fwd_h_kernel[(N * Hkv * NV * NM,)](
        x=v,
        log_decay=log_decay,
        h0=h_v0,
        h_all_r=h_v_all_r,
        h_all_i=h_v_all_i,
        ht=ht_v,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        T=T,
        Hkv=Hkv,
        D=V,
        M=M,
        ND=NV,
        NM=NM,
        BT=BT,
        BD=BV,
        BM=BM,
        TRANSPOSE_STATE=True,
    )

    chunk_interdomain_attn_fwd_a_kernel[(NT * H,)](
        q=q,
        k=k,
        log_decay=log_decay,
        h_k_all_r=h_k_all_r,
        h_k_all_i=h_k_all_i,
        a_r=a_r,
        a_i=a_i,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        Hkv=Hkv,
        K=K,
        M=M,
        H=H,
        BT=BT,
        BK=BK,
        BM=BM,
    )

    alpha, beta_r, beta_i = chunk_interdomain_attn_fwd_readout(
        a_r=a_r,
        a_i=a_i,
        readout=readout,
        output_alpha=output_alpha,
    )

    chunk_interdomain_attn_fwd_o_kernel[(NT * H,)](
        v=v,
        beta_r=beta_r,
        beta_i=beta_i,
        log_decay=log_decay,
        h_v_all_r=h_v_all_r,
        h_v_all_i=h_v_all_i,
        o=o,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        Hkv=Hkv,
        V=V,
        M=M,
        H=H,
        BT=BT,
        BV=BV,
        BM=BM,
    )

    return (
        o, ht_k, ht_v, h_k_all_r, h_k_all_i, h_v_all_r, h_v_all_i,
        a_r, a_i, alpha, beta_r, beta_i, chunk_indices, chunk_offsets,
    )
