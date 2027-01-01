# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from __future__ import annotations

import torch
import triton

from fla.ops.interdomain_attn.chunk_bwd_dh import (
    chunk_interdomain_attn_bwd_dhk_kernel,
    chunk_interdomain_attn_bwd_dhv_kernel,
)
from fla.ops.interdomain_attn.chunk_bwd_intra import (
    chunk_interdomain_attn_bwd_dbeta_kernel,
    chunk_interdomain_attn_bwd_dec_kernel,
    chunk_interdomain_attn_bwd_dk_kernel,
    chunk_interdomain_attn_bwd_dq_kernel,
    chunk_interdomain_attn_bwd_dv_kernel,
)
from fla.ops.interdomain_attn.chunk_bwd_readout import (
    chunk_interdomain_attn_bwd_da_tiled_kernel,
    chunk_interdomain_attn_bwd_dalpha_tiled_kernel,
    chunk_interdomain_attn_bwd_dc_kernel,
    chunk_interdomain_attn_bwd_readout_da_fused_kernel,
)


def chunk_interdomain_attn_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    readout: torch.Tensor,
    h_k_all_r: torch.Tensor,
    h_k_all_i: torch.Tensor,
    h_v_all_r: torch.Tensor,
    h_v_all_i: torch.Tensor,
    a_r: torch.Tensor,
    a_i: torch.Tensor,
    alpha: torch.Tensor,
    beta_r: torch.Tensor,
    beta_i: torch.Tensor,
    do: torch.Tensor | None,
    dht_k: torch.Tensor | None,
    dht_v: torch.Tensor | None,
    need_dh0_k: bool,
    need_dh0_v: bool,
    cu_seqlens: torch.LongTensor | None,
    chunk_indices: torch.LongTensor | None,
    chunk_offsets: torch.LongTensor | None,
    chunk_size: int = 64,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    B, T, H, K = q.shape
    Hkv = k.shape[2]
    V = v.shape[3]
    M = log_decay.shape[1]
    G = H // Hkv
    BT = chunk_size
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    NT = h_k_all_r.shape[0]

    if do is None:
        do = torch.zeros((B, T, H, V), device=q.device, dtype=q.dtype)
    else:
        do = do.contiguous()

    if dht_k is not None:
        dht_k = dht_k.to(dtype=torch.float32).contiguous()
    if dht_v is not None:
        dht_v = dht_v.to(dtype=torch.float32).contiguous()

    BK = min(64, max(16, triton.next_power_of_2(K)))
    BV = min(64, max(16, triton.next_power_of_2(V)))
    BM = min(64, max(16, triton.next_power_of_2(M)))
    NK = triton.cdiv(K, BK)
    NV = triton.cdiv(V, BV)
    NM = triton.cdiv(M, BM)

    dh_v_all_r = torch.empty((NT, Hkv, M, V), device=q.device, dtype=torch.float32)
    dh_v_all_i = torch.empty((NT, Hkv, M, V), device=q.device, dtype=torch.float32)
    dh0_v = torch.empty((N, Hkv, M, V, 2), device=q.device, dtype=torch.float32) if need_dh0_v else None

    chunk_interdomain_attn_bwd_dhv_kernel[(N * Hkv * NV * NM,)](
        do=do,
        beta_r=beta_r,
        beta_i=beta_i,
        log_decay=log_decay,
        dht=dht_v,
        dh_v_all_r=dh_v_all_r,
        dh_v_all_i=dh_v_all_i,
        dh0=dh0_v,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        T=T,
        H=H,
        Hkv=Hkv,
        V=V,
        M=M,
        NV=NV,
        NM=NM,
        BT=BT,
        BV=BV,
        BM=BM,
    )

    d_beta_r = torch.empty((B, T, H, M), device=q.device, dtype=torch.float32)
    d_beta_i = torch.empty((B, T, H, M), device=q.device, dtype=torch.float32)
    dlog_decay_vo = torch.empty((NT, H, M, 2), device=q.device, dtype=torch.float32)

    chunk_interdomain_attn_bwd_dbeta_kernel[(NT * H,)](
        do=do,
        v=v,
        beta_r=beta_r,
        beta_i=beta_i,
        log_decay=log_decay,
        h_v_all_r=h_v_all_r,
        h_v_all_i=h_v_all_i,
        d_beta_r=d_beta_r,
        d_beta_i=d_beta_i,
        dlog_decay_vo=dlog_decay_vo,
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

    dv = torch.empty_like(v)
    dlog_decay_vs = torch.empty((NT, Hkv, NV, M, 2), device=q.device, dtype=torch.float32)

    chunk_interdomain_attn_bwd_dv_kernel[(NT * Hkv * NV,)](
        do=do,
        v=v,
        beta_r=beta_r,
        beta_i=beta_i,
        log_decay=log_decay,
        h_v_all_r=h_v_all_r,
        h_v_all_i=h_v_all_i,
        dh_v_all_r=dh_v_all_r,
        dh_v_all_i=dh_v_all_i,
        dv=dv,
        dlog_decay_vs=dlog_decay_vs,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        V=V,
        M=M,
        NV=NV,
        Hkv=Hkv,
        BT=BT,
        BV=BV,
        BM=BM,
    )

    del dh_v_all_r, dh_v_all_i

    total = B * T
    num_tb = triton.cdiv(total, BT)
    dalpha = torch.empty((B, T, H, M), device=q.device, dtype=torch.float32)
    da_r = torch.empty((B, T, H, M), device=q.device, dtype=torch.float32)
    da_i = torch.empty((B, T, H, M), device=q.device, dtype=torch.float32)

    if M <= 32:
        chunk_interdomain_attn_bwd_readout_da_fused_kernel[(H * num_tb,)](
            d_beta_r=d_beta_r,
            d_beta_i=d_beta_i,
            readout=readout,
            dalpha=dalpha,
            da_r=da_r,
            da_i=da_i,
            TOTAL=total,
            M=M,
            H=H,
            BT=BT,
            BM=BM,
        )
    else:
        BM_ro = 32
        NM_ro = triton.cdiv(M, BM_ro)
        chunk_interdomain_attn_bwd_dalpha_tiled_kernel[(NM_ro * H * num_tb,)](
            d_beta_r=d_beta_r,
            d_beta_i=d_beta_i,
            readout=readout,
            dalpha=dalpha,
            TOTAL=total,
            M=M,
            NM=NM_ro,
            H=H,
            BT=BT,
            BM=BM_ro,
        )
        chunk_interdomain_attn_bwd_da_tiled_kernel[(NM_ro * H * num_tb,)](
            dalpha=dalpha,
            readout=readout,
            da_r=da_r,
            da_i=da_i,
            TOTAL=total,
            M=M,
            NM=NM_ro,
            H=H,
            BT=BT,
            BM=BM_ro,
        )

    num_parts = min(8, max(1, triton.cdiv(total, 256)))
    part_len = triton.cdiv(total, num_parts)
    BM_dc = min(32, BM)
    NM_dc = triton.cdiv(M, BM_dc)
    dc_part = torch.empty((num_parts, H, M, M, 2), device=q.device, dtype=torch.float32)

    chunk_interdomain_attn_bwd_dc_kernel[(num_parts * H * NM_dc * NM_dc,)](
        alpha=alpha,
        dalpha=dalpha,
        a_r=a_r,
        a_i=a_i,
        d_beta_r=d_beta_r,
        d_beta_i=d_beta_i,
        dc_part=dc_part,
        TOTAL=total,
        PART_LEN=part_len,
        H=H,
        M=M,
        NM=NM_dc,
        BT=BT,
        BM=BM_dc,
    )
    dreadout = dc_part.sum(dim=0)
    del dc_part, dalpha, d_beta_r, d_beta_i

    dec_r = torch.empty((B, T, H, M), device=q.device, dtype=torch.float32)
    dec_i = torch.empty((B, T, H, M), device=q.device, dtype=torch.float32)

    chunk_interdomain_attn_bwd_dec_kernel[(NM * H * NT,)](
        da_r=da_r,
        da_i=da_i,
        log_decay=log_decay,
        dec_r=dec_r,
        dec_i=dec_i,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        Hkv=Hkv,
        M=M,
        NM=NM,
        H=H,
        BT=BT,
        BM=BM,
    )

    dq = torch.empty_like(q)
    dlog_decay_ko = torch.empty((NT, H, M, 2), device=q.device, dtype=torch.float32)

    chunk_interdomain_attn_bwd_dq_kernel[(NT * H,)](
        q=q,
        k=k,
        da_r=da_r,
        da_i=da_i,
        dec_r=dec_r,
        dec_i=dec_i,
        log_decay=log_decay,
        h_k_all_r=h_k_all_r,
        h_k_all_i=h_k_all_i,
        dq=dq,
        dlog_decay_ko=dlog_decay_ko,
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

    del dec_r, dec_i

    dh_k_all_r = torch.empty((NT, Hkv, K, M), device=q.device, dtype=torch.float32)
    dh_k_all_i = torch.empty((NT, Hkv, K, M), device=q.device, dtype=torch.float32)
    dh0_k = torch.empty((N, Hkv, K, M, 2), device=q.device, dtype=torch.float32) if need_dh0_k else None

    chunk_interdomain_attn_bwd_dhk_kernel[(N * Hkv * NK * NM,)](
        q=q,
        da_r=da_r,
        da_i=da_i,
        log_decay=log_decay,
        dht=dht_k,
        dh_k_all_r=dh_k_all_r,
        dh_k_all_i=dh_k_all_i,
        dh0=dh0_k,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        T=T,
        H=H,
        Hkv=Hkv,
        K=K,
        M=M,
        NK=NK,
        NM=NM,
        BT=BT,
        BK=BK,
        BM=BM,
    )

    dk = torch.empty_like(k)
    dlog_decay_ks = torch.empty((NT, Hkv, NK, M, 2), device=q.device, dtype=torch.float32)

    chunk_interdomain_attn_bwd_dk_kernel[(NT * Hkv * NK,)](
        q=q,
        k=k,
        da_r=da_r,
        da_i=da_i,
        log_decay=log_decay,
        h_k_all_r=h_k_all_r,
        h_k_all_i=h_k_all_i,
        dh_k_all_r=dh_k_all_r,
        dh_k_all_i=dh_k_all_i,
        dk=dk,
        dlog_decay_ks=dlog_decay_ks,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        K=K,
        M=M,
        NK=NK,
        Hkv=Hkv,
        BT=BT,
        BK=BK,
        BM=BM,
    )

    del dh_k_all_r, dh_k_all_i, da_r, da_i

    dlog_decay = (
        dlog_decay_vs.sum(dim=(0, 2))
        + dlog_decay_ks.sum(dim=(0, 2))
        + (dlog_decay_vo + dlog_decay_ko).view(NT, Hkv, G, M, 2).sum(dim=(0, 2))
    )

    return dq, dk, dv, dlog_decay, dreadout, dh0_k, dh0_v
