# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import tilelang
import tilelang.language as T
import torch
import triton

from fla.ops.utils import prepare_chunk_indices
from fla.utils import check_shared_mem

_TORCH_TO_TL_DTYPE = {
    torch.float16: 'float16',
    torch.bfloat16: 'bfloat16',
    torch.float32: 'float32',
}


@tilelang.jit(pass_configs={
    tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
    tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
})
def _build_kda_bwd_kernel(
    B: int,
    H: int,
    K: int,
    V: int,
    BT: int,
    BK: int,
    BV: int,
    hD1: int,
    hD2: int,
    dtype_str: str,
    STATE_V_FIRST: bool,
    IS_VARLEN: bool = False,
    num_warps: int = 4,
):
    dtype = {'float16': T.float16, 'bfloat16': T.bfloat16, 'float32': T.float32}[dtype_str]
    NK = tilelang.cdiv(K, BK)
    NV = tilelang.cdiv(V, BV)
    threads = num_warps * 32
    tile_hD1, tile_hD2 = (BV, BK) if STATE_V_FIRST else (BK, BV)
    cache_dvb_smem = (NV * BV <= 128) and (dtype_str != 'float32')

    T_d, NT_d, total_h_d, N_seqs_d = T.dynamic("T, NT, total_h, N_seqs")

    qk_s = (B, T_d, H, K)
    v_s = (B, T_d, H, V)
    g_s = (B, T_d, H, K)
    beta_s = (B, T_d, H)
    A_s = (B, T_d, H, BT)
    h_s = (total_h_d, hD1, hD2)

    @T.macro
    def kernel_body(
        q,
        k,
        v,
        v_new,
        g,
        beta,
        A,
        h,
        do,
        dh,
        dq,
        dk,
        dv,
        dv2,
        dg,
        db,
        dA,
        scale,
        i_b,
        i_h,
        t_s,
        T_seq,
        i_t_local,
        h_idx,
    ):
        s_beta = T.alloc_shared((BT,), T.float32)
        T.copy(beta[i_b, t_s:t_s + BT, i_h], s_beta, disable_tma=True)
        for i in T.Parallel(BT):
            if (i_t_local * BT + i) >= T_seq:
                s_beta[i] = 0.0

        # transpose lower-triangular A to A^T (upper-triangular) and zero OOB positions
        s_A = T.alloc_shared((BT, BT), dtype)
        T.copy(A[i_b, t_s:t_s + BT, i_h, 0:BT], s_A)
        f_A = T.alloc_fragment((BT, BT), dtype)
        for i, j in T.Parallel(BT, BT):
            valid = ((i_t_local * BT + i) < T_seq) & ((i_t_local * BT + j) < T_seq) & (i <= j)
            f_A[i, j] = T.if_then_else(valid, s_A[j, i], T.cast(0, dtype))
        T.copy(f_A, s_A)

        b_dA = T.alloc_fragment((BT, BT), T.float32)
        b_db = T.alloc_fragment((BT,), T.float32)
        T.clear(b_dA)
        T.clear(b_db)

        s_dv = T.alloc_shared((BT, BV), dtype)
        s_v = T.alloc_shared((BT, BV), dtype)
        s_v_new = T.alloc_shared((BT, BV), dtype)
        b_dvb = T.alloc_fragment((BT, BV), T.float32)
        s_dvb = T.alloc_shared((BT, BV), dtype)
        if cache_dvb_smem:
            s_dvb_cache = T.alloc_shared((NV, BT, BV), dtype)
        s_dv2 = T.alloc_shared((BT, BV), dtype)
        f_dvv = T.alloc_fragment((BT, BV), T.float32)
        f_dvv_row = T.alloc_fragment((BT,), T.float32)

        for i_v in T.serial(NV):
            v_off = i_v * BV

            T.copy(dv[i_b, t_s:t_s + BT, i_h, v_off:v_off + BV], s_dv)
            for i, j in T.Parallel(BT, BV):
                if (i_t_local * BT + i) >= T_seq:
                    s_dv[i, j] = T.cast(0, dtype)
            T.copy(v[i_b, t_s:t_s + BT, i_h, v_off:v_off + BV], s_v)
            T.copy(v_new[i_b, t_s:t_s + BT, i_h, v_off:v_off + BV], s_v_new)

            T.clear(b_dvb)
            T.gemm(s_A, s_dv, b_dvb)

            for i, j in T.Parallel(BT, BV):
                s_dvb[i, j] = T.cast(b_dvb[i, j], dtype)
            T.gemm(s_dvb, s_v_new, b_dA, transpose_B=True)

            # keep dvb in shared memory when small; otherwise reuse the dead dv buffer
            if cache_dvb_smem:
                for i, j in T.Parallel(BT, BV):
                    s_dvb_cache[i_v, i, j] = s_dvb[i, j]
            else:
                for i, j in T.Parallel(BT, BV):
                    if ((i_t_local * BT + i) < T_seq) and ((v_off + j) < V):
                        dv[i_b, t_s + i, i_h, v_off + j] = s_dvb[i, j]

            for i, j in T.Parallel(BT, BV):
                s_dv2[i, j] = T.cast(b_dvb[i, j] * s_beta[i], dtype)
            for i, j in T.Parallel(BT, BV):
                if ((i_t_local * BT + i) < T_seq) and ((v_off + j) < V):
                    dv2[i_b, t_s + i, i_h, v_off + j] = s_dv2[i, j]

            for i, j in T.Parallel(BT, BV):
                f_dvv[i, j] = b_dvb[i, j] * T.cast(s_v[i, j], T.float32)
            T.reduce_sum(f_dvv, f_dvv_row, dim=1)
            for i in T.Parallel(BT):
                b_db[i] = b_db[i] + f_dvv_row[i]

        s_dA = T.alloc_shared((BT, BT), T.float32)
        for i, j in T.Parallel(BT, BT):
            m_lower = (i > j) & ((i_t_local * BT + i) < T_seq) & ((i_t_local * BT + j) < T_seq)
            s_dA[i, j] = T.if_then_else(m_lower, -b_dA[i, j], 0.0)
        for i, j in T.Parallel(BT, BT):
            if (i_t_local * BT + i) < T_seq:
                dA[i_b, t_s + i, i_h, j] = s_dA[i, j]

        s_q = T.alloc_shared((BT, BK), dtype)
        s_k = T.alloc_shared((BT, BK), dtype)
        s_g = T.alloc_shared((BT, BK), T.float32)
        s_gn = T.alloc_shared((BK,), T.float32)
        s_dgk = T.alloc_shared((BK,), T.float32)
        s_do = T.alloc_shared((BT, BV), dtype)
        s_h = T.alloc_shared((tile_hD1, tile_hD2), dtype)
        s_dh = T.alloc_shared((tile_hD1, tile_hD2), dtype)
        s_dvb_tile = T.alloc_shared((BT, BV), dtype)
        s_gk_exp = T.alloc_shared((BT, BK), T.float32)
        s_dq = T.alloc_shared((BT, BK), T.float32)
        s_dk = T.alloc_shared((BT, BK), T.float32)
        s_dg = T.alloc_shared((BT, BK), T.float32)
        s_kdk_col = T.alloc_shared((BK,), T.float32)

        b_dq = T.alloc_fragment((BT, BK), T.float32)
        b_dk = T.alloc_fragment((BT, BK), T.float32)
        b_dkgb = T.alloc_fragment((BT, BK), T.float32)
        f_hdh = T.alloc_fragment((tile_hD1, tile_hD2), T.float32)
        if STATE_V_FIRST:
            f_hdh_t = T.alloc_fragment((tile_hD2, tile_hD1), T.float32)
        f_hdh_k = T.alloc_fragment((BK,), T.float32)
        f_dkgb_kg = T.alloc_fragment((BT, BK), T.float32)
        f_db_row = T.alloc_fragment((BT,), T.float32)
        f_kdk = T.alloc_fragment((BT, BK), T.float32)
        f_kdk_t = T.alloc_fragment((BK, BT), T.float32)
        f_kdk_col = T.alloc_fragment((BK,), T.float32)

        last_pos = T.max(0, T.min(BT, T_seq - i_t_local * BT) - 1)

        for i_k in T.serial(NK):
            k_off = i_k * BK

            T.copy(q[i_b, t_s:t_s + BT, i_h, k_off:k_off + BK], s_q)
            T.copy(k[i_b, t_s:t_s + BT, i_h, k_off:k_off + BK], s_k)
            T.copy(g[i_b, t_s:t_s + BT, i_h, k_off:k_off + BK], s_g)
            for i, j in T.Parallel(BT, BK):
                if (i_t_local * BT + i) >= T_seq:
                    s_k[i, j] = T.cast(0, dtype)
                    s_g[i, j] = 0.0

            for j in T.Parallel(BK):
                s_gn[j] = s_g[last_pos, j]
                s_dgk[j] = 0.0

            T.clear(b_dq)
            T.clear(b_dk)
            T.clear(b_dkgb)

            for i_v in T.serial(NV):
                v_off = i_v * BV

                T.copy(v_new[i_b, t_s:t_s + BT, i_h, v_off:v_off + BV], s_v_new)
                T.copy(do[i_b, t_s:t_s + BT, i_h, v_off:v_off + BV], s_do)

                if STATE_V_FIRST:
                    T.copy(h[h_idx, v_off:v_off + BV, k_off:k_off + BK], s_h)
                    T.copy(dh[h_idx, v_off:v_off + BV, k_off:k_off + BK], s_dh)
                else:
                    T.copy(h[h_idx, k_off:k_off + BK, v_off:v_off + BV], s_h)
                    T.copy(dh[h_idx, k_off:k_off + BK, v_off:v_off + BV], s_dh)

                if cache_dvb_smem:
                    for i, j in T.Parallel(BT, BV):
                        s_dvb_tile[i, j] = s_dvb_cache[i_v, i, j]
                else:
                    T.copy(dv[i_b, t_s:t_s + BT, i_h, v_off:v_off + BV], s_dvb_tile)

                if STATE_V_FIRST:
                    T.gemm(s_do, s_h, b_dq)
                    T.gemm(s_dvb_tile, s_h, b_dkgb)
                    T.gemm(s_v_new, s_dh, b_dk)
                else:
                    T.gemm(s_do, s_h, b_dq, transpose_B=True)
                    T.gemm(s_dvb_tile, s_h, b_dkgb, transpose_B=True)
                    T.gemm(s_v_new, s_dh, b_dk, transpose_B=True)

                for i, j in T.Parallel(tile_hD1, tile_hD2):
                    f_hdh[i, j] = T.cast(s_h[i, j], T.float32) * T.cast(s_dh[i, j], T.float32)

                if STATE_V_FIRST:
                    for i, j in T.Parallel(tile_hD2, tile_hD1):
                        f_hdh_t[i, j] = f_hdh[j, i]
                    T.reduce_sum(f_hdh_t, f_hdh_k, dim=1)
                else:
                    T.reduce_sum(f_hdh, f_hdh_k, dim=1)
                for j in T.Parallel(BK):
                    s_dgk[j] = s_dgk[j] + f_hdh_k[j]

            for i, j in T.Parallel(BT, BK):
                s_gk_exp[i, j] = T.exp2(s_g[i, j])

            T.copy(b_dq, s_dq)
            T.copy(b_dk, s_dk)
            for i, j in T.Parallel(BT, BK):
                s_dq[i, j] = s_dq[i, j] * s_gk_exp[i, j] * scale
                s_dk[i, j] = T.if_then_else(
                    (i_t_local * BT + i) < T_seq,
                    s_dk[i, j] * T.exp2(s_gn[j] - s_g[i, j]),
                    0.0,
                )

            for j in T.Parallel(BK):
                s_dgk[j] = s_dgk[j] * T.exp2(s_gn[j])

            for i, j in T.Parallel(BT, BK):
                b_dkgb[i, j] = -b_dkgb[i, j]
                f_dkgb_kg[i, j] = b_dkgb[i, j] * (T.cast(s_k[i, j], T.float32) * s_gk_exp[i, j])
            T.reduce_sum(f_dkgb_kg, f_db_row, dim=1)
            for i in T.Parallel(BT):
                b_db[i] = b_db[i] + f_db_row[i]

            for i, j in T.Parallel(BT, BK):
                f_kdk[i, j] = T.cast(s_k[i, j], T.float32) * s_dk[i, j]
            for i, j in T.Parallel(BK, BT):
                f_kdk_t[i, j] = f_kdk[j, i]
            T.reduce_sum(f_kdk_t, f_kdk_col, dim=1)
            T.copy(f_kdk_col, s_kdk_col)
            for j in T.Parallel(BK):
                s_dgk[j] = s_dgk[j] + s_kdk_col[j]

            for i, j in T.Parallel(BT, BK):
                q_dq = T.cast(s_q[i, j], T.float32) * s_dq[i, j]
                last_term = T.if_then_else(i == last_pos, s_dgk[j], 0.0)
                s_dg[i, j] = q_dq - f_kdk[i, j] + last_term + f_dkgb_kg[i, j] * s_beta[i]
                s_dk[i, j] = s_dk[i, j] + b_dkgb[i, j] * s_gk_exp[i, j] * s_beta[i]

            for i, j in T.Parallel(BT, BK):
                if ((i_t_local * BT + i) < T_seq) and ((k_off + j) < K):
                    dq[i_b, t_s + i, i_h, k_off + j] = s_dq[i, j]
                    dk[i_b, t_s + i, i_h, k_off + j] = s_dk[i, j]
                    dg[i_b, t_s + i, i_h, k_off + j] = s_dg[i, j]

        for i in T.Parallel(BT):
            if (i_t_local * BT + i) < T_seq:
                db[i_b, t_s + i, i_h] = b_db[i]

    if IS_VARLEN:
        @T.prim_func
        def kernel(
            q: T.Tensor(qk_s, dtype),
            k: T.Tensor(qk_s, dtype),
            v: T.Tensor(v_s, dtype),
            v_new: T.Tensor(v_s, dtype),
            g: T.Tensor(g_s, T.float32),
            beta: T.Tensor(beta_s, T.float32),
            A: T.Tensor(A_s, dtype),
            h: T.Tensor(h_s, dtype),
            do: T.Tensor(v_s, dtype),
            dh: T.Tensor(h_s, dtype),
            dq: T.Tensor(qk_s, T.float32),
            dk: T.Tensor(qk_s, T.float32),
            dv: T.Tensor(v_s, dtype),
            dv2: T.Tensor(v_s, dtype),
            dg: T.Tensor(g_s, T.float32),
            db: T.Tensor(beta_s, T.float32),
            dA: T.Tensor(A_s, T.float32),
            cu_seqlens: T.Tensor((N_seqs_d,), T.int32),
            chunk_indices: T.Tensor((NT_d, 2), T.int32),
            scale: T.float32,
        ):
            with T.Kernel(NT_d, H, threads=threads) as (i_t, i_h):
                i_n = chunk_indices[i_t, 0]
                i_t_local = chunk_indices[i_t, 1]
                bos = cu_seqlens[i_n]
                T_seq = cu_seqlens[i_n + 1] - bos
                h_idx = i_t * H + i_h
                t_s = bos + i_t_local * BT
                kernel_body(
                    q,
                    k,
                    v,
                    v_new,
                    g,
                    beta,
                    A,
                    h,
                    do,
                    dh,
                    dq,
                    dk,
                    dv,
                    dv2,
                    dg,
                    db,
                    dA,
                    scale,
                    0,
                    i_h,
                    t_s,
                    T_seq,
                    i_t_local,
                    h_idx,
                )
    else:
        @T.prim_func
        def kernel(
            q: T.Tensor(qk_s, dtype),
            k: T.Tensor(qk_s, dtype),
            v: T.Tensor(v_s, dtype),
            v_new: T.Tensor(v_s, dtype),
            g: T.Tensor(g_s, T.float32),
            beta: T.Tensor(beta_s, T.float32),
            A: T.Tensor(A_s, dtype),
            h: T.Tensor(h_s, dtype),
            do: T.Tensor(v_s, dtype),
            dh: T.Tensor(h_s, dtype),
            dq: T.Tensor(qk_s, T.float32),
            dk: T.Tensor(qk_s, T.float32),
            dv: T.Tensor(v_s, dtype),
            dv2: T.Tensor(v_s, dtype),
            dg: T.Tensor(g_s, T.float32),
            db: T.Tensor(beta_s, T.float32),
            dA: T.Tensor(A_s, T.float32),
            scale: T.float32,
        ):
            with T.Kernel(T.ceildiv(T_d, BT), B * H, threads=threads) as (i_t, i_bh):
                i_b = i_bh // H
                i_h = i_bh % H
                NT_local = T.ceildiv(T_d, BT)
                h_idx = (i_b * NT_local + i_t) * H + i_h
                t_s = i_t * BT
                kernel_body(
                    q,
                    k,
                    v,
                    v_new,
                    g,
                    beta,
                    A,
                    h,
                    do,
                    dh,
                    dq,
                    dk,
                    dv,
                    dv2,
                    dg,
                    db,
                    dA,
                    scale,
                    i_b,
                    i_h,
                    t_s,
                    T_d,
                    i_t,
                    h_idx,
                )

    return kernel


def chunk_kda_bwd_wy_dqkg_fused_tilelang(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    v_new: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    h: torch.Tensor,
    do: torch.Tensor,
    dh: torch.Tensor,
    dv: torch.Tensor,
    scale: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    state_v_first: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, _, H, K, V = *k.shape, v.shape[-1]
    BT = chunk_size
    g = g.float()
    beta = beta.float()
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens=cu_seqlens, chunk_size=BT)
    IS_VARLEN = cu_seqlens is not None

    CONST_TILING = 64 if check_shared_mem() else 32
    if scale is None:
        scale = K ** -0.5

    dq = torch.empty_like(q, dtype=torch.float)
    dk = torch.empty_like(k, dtype=torch.float)
    dv2 = torch.empty_like(v)
    dg = torch.empty_like(g, dtype=torch.float)
    db = torch.empty_like(beta, dtype=torch.float)
    dA = torch.empty_like(A, dtype=torch.float)

    h_flat = h.reshape(-1, h.shape[-2], h.shape[-1])
    dh_flat = dh.reshape(-1, dh.shape[-2], dh.shape[-1])
    hD1, hD2 = h_flat.shape[-2], h_flat.shape[-1]
    dtype_str = _TORCH_TO_TL_DTYPE[q.dtype]

    BK = min(max(triton.next_power_of_2(K), 16), CONST_TILING)
    BV = min(max(triton.next_power_of_2(V), 16), CONST_TILING)
    num_warps = 8 if K <= 64 else 4

    kernel = _build_kda_bwd_kernel(
        B=B,
        H=H,
        K=K,
        V=V,
        BT=BT,
        BK=BK,
        BV=BV,
        hD1=hD1,
        hD2=hD2,
        dtype_str=dtype_str,
        STATE_V_FIRST=state_v_first,
        IS_VARLEN=IS_VARLEN,
        num_warps=num_warps,
    )

    if IS_VARLEN:
        kernel(
            q,
            k,
            v,
            v_new,
            g,
            beta,
            A,
            h_flat,
            do,
            dh_flat,
            dq,
            dk,
            dv,
            dv2,
            dg,
            db,
            dA,
            cu_seqlens.int(),
            chunk_indices.int(),
            scale,
        )
    else:
        kernel(
            q,
            k,
            v,
            v_new,
            g,
            beta,
            A,
            h_flat,
            do,
            dh_flat,
            dq,
            dk,
            dv,
            dv2,
            dg,
            db,
            dA,
            scale,
        )

    return dq, dk, dv2, db, dg, dA
