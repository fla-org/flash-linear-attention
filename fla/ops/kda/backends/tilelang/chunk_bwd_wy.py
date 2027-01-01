# Copyright (c) 2023-2027, Songlin Yang, Yu Zhang, Zhiyuan Li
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


@tilelang.jit(pass_configs={
    tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
    tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
})
def chunk_kda_bwd_kernel_wy_dqkg_tilelang(
    B: int,
    H: int,
    K: int,
    V: int,
    BT: int,
    BK: int,
    BV: int,
    dtype: torch.dtype,
    scale: float,
    STATE_V_FIRST: bool,
    IS_VARLEN: bool = False,
    num_warps: int = 4,
):
    accum_dtype = T.float32
    NK = tilelang.cdiv(K, BK)
    NV = tilelang.cdiv(V, BV)
    H1, H2 = (V, K) if STATE_V_FIRST else (K, V)
    BH1, BH2 = (BV, BK) if STATE_V_FIRST else (BK, BV)
    CACHE_DVB = (NV * BV <= 128) and (dtype != torch.float32)
    dtype = getattr(T, str(dtype).removeprefix('torch.'))

    seq_len = T.dynamic("seq_len")
    total_h = T.dynamic("total_h")
    num_chunks = T.dynamic("num_chunks") if IS_VARLEN else 0
    num_offsets = T.dynamic("num_offsets") if IS_VARLEN else 0

    @T.prim_func
    def main(
        q: T.Tensor((B, seq_len, H, K), dtype),
        k: T.Tensor((B, seq_len, H, K), dtype),
        v: T.Tensor((B, seq_len, H, V), dtype),
        v_new: T.Tensor((B, seq_len, H, V), dtype),
        g: T.Tensor((B, seq_len, H, K), accum_dtype),
        beta: T.Tensor((B, seq_len, H), accum_dtype),
        A: T.Tensor((B, seq_len, H, BT), dtype),
        h: T.Tensor((total_h, H1, H2), dtype),
        do: T.Tensor((B, seq_len, H, V), dtype),
        dh: T.Tensor((total_h, H1, H2), dtype),
        dq: T.Tensor((B, seq_len, H, K), accum_dtype),
        dk: T.Tensor((B, seq_len, H, K), accum_dtype),
        dv: T.Tensor((B, seq_len, H, V), dtype),
        dv2: T.Tensor((B, seq_len, H, V), dtype),
        dg: T.Tensor((B, seq_len, H, K), accum_dtype),
        db: T.Tensor((B, seq_len, H), accum_dtype),
        dA: T.Tensor((B, seq_len, H, BT), accum_dtype),
        cu_seqlens: T.Tensor((num_offsets,), T.int32),
        chunk_indices: T.Tensor((num_chunks, 2), T.int32),
    ):
        with T.Kernel(num_chunks if IS_VARLEN else T.ceildiv(seq_len, BT), H, B, threads=num_warps * 32) as (i_t, i_h, i_b):
            if IS_VARLEN:
                i_n = chunk_indices[i_t, 0]
                bos = cu_seqlens[i_n]
                eos = cu_seqlens[i_n + 1]
                t_start = bos + chunk_indices[i_t, 1] * BT
                h_idx = i_t * H + i_h
            else:
                eos = seq_len
                t_start = i_t * BT
                h_idx = (i_b * T.ceildiv(seq_len, BT) + i_t) * H + i_h

            s_beta = T.alloc_shared((BT,), accum_dtype)
            T.copy(beta[i_b, t_start:t_start + BT, i_h], s_beta, disable_tma=True)
            for i in T.Parallel(BT):
                if t_start + i >= eos:
                    s_beta[i] = 0.0

            # transpose lower-triangular A to upper-triangular A^T and zero OOB entries
            s_A = T.alloc_shared((BT, BT), dtype)
            T.copy(A[i_b, t_start:t_start + BT, i_h, 0:BT], s_A)
            b_A = T.alloc_fragment((BT, BT), dtype)
            for i, j in T.Parallel(BT, BT):
                m_valid = (t_start + i < eos) & (t_start + j < eos) & (i <= j)
                b_A[i, j] = T.if_then_else(m_valid, s_A[j, i], T.cast(0, dtype))
            T.copy(b_A, s_A)

            b_dA = T.alloc_fragment((BT, BT), accum_dtype)
            b_db = T.alloc_fragment((BT,), accum_dtype)
            T.clear(b_dA)
            T.clear(b_db)

            s_dv = T.alloc_shared((BT, BV), dtype)
            s_v = T.alloc_shared((BT, BV), dtype)
            s_v_new = T.alloc_shared((BT, BV), dtype)
            s_dvb = T.alloc_shared((BT, BV), dtype)
            s_dv2 = T.alloc_shared((BT, BV), dtype)
            if CACHE_DVB:
                s_dvb_cache = T.alloc_shared((NV, BT, BV), dtype)

            b_dvb = T.alloc_fragment((BT, BV), accum_dtype)
            b_dvv = T.alloc_fragment((BT, BV), accum_dtype)
            b_dvv_row = T.alloc_fragment((BT,), accum_dtype)

            for i_v in T.serial(NV):
                v_start = i_v * BV

                T.copy(dv[i_b, t_start:t_start + BT, i_h, v_start:v_start + BV], s_dv)
                for i, j in T.Parallel(BT, BV):
                    if t_start + i >= eos:
                        s_dv[i, j] = T.cast(0, dtype)
                T.copy(v[i_b, t_start:t_start + BT, i_h, v_start:v_start + BV], s_v)
                T.copy(v_new[i_b, t_start:t_start + BT, i_h, v_start:v_start + BV], s_v_new)

                T.clear(b_dvb)
                T.gemm(s_A, s_dv, b_dvb)

                T.copy(b_dvb, s_dvb)
                T.gemm(s_dvb, s_v_new, b_dA, transpose_B=True)

                # cache dvb in shared memory when small; otherwise reuse the dead dv buffer
                if CACHE_DVB:
                    for i, j in T.Parallel(BT, BV):
                        s_dvb_cache[i_v, i, j] = s_dvb[i, j]
                else:
                    for i, j in T.Parallel(BT, BV):
                        if t_start + i < eos and v_start + j < V:
                            dv[i_b, t_start + i, i_h, v_start + j] = s_dvb[i, j]

                for i, j in T.Parallel(BT, BV):
                    s_dv2[i, j] = T.cast(b_dvb[i, j] * s_beta[i], dtype)
                for i, j in T.Parallel(BT, BV):
                    if t_start + i < eos and v_start + j < V:
                        dv2[i_b, t_start + i, i_h, v_start + j] = s_dv2[i, j]

                for i, j in T.Parallel(BT, BV):
                    b_dvv[i, j] = b_dvb[i, j] * T.cast(s_v[i, j], accum_dtype)
                T.reduce_sum(b_dvv, b_dvv_row, dim=1)
                for i in T.Parallel(BT):
                    b_db[i] += b_dvv_row[i]

            s_dA = T.alloc_shared((BT, BT), accum_dtype)
            for i, j in T.Parallel(BT, BT):
                m_lower = (i > j) & (t_start + i < eos) & (t_start + j < eos)
                s_dA[i, j] = T.if_then_else(m_lower, -b_dA[i, j], 0.0)
            for i, j in T.Parallel(BT, BT):
                if t_start + i < eos:
                    dA[i_b, t_start + i, i_h, j] = s_dA[i, j]

            s_q = T.alloc_shared((BT, BK), dtype)
            s_k = T.alloc_shared((BT, BK), dtype)
            s_g = T.alloc_shared((BT, BK), accum_dtype)
            s_gn = T.alloc_shared((BK,), accum_dtype)
            s_dgk = T.alloc_shared((BK,), accum_dtype)
            s_do = T.alloc_shared((BT, BV), dtype)
            s_h = T.alloc_shared((BH1, BH2), dtype)
            s_dh = T.alloc_shared((BH1, BH2), dtype)
            s_gk_exp = T.alloc_shared((BT, BK), accum_dtype)
            s_dq = T.alloc_shared((BT, BK), accum_dtype)
            s_dk = T.alloc_shared((BT, BK), accum_dtype)
            s_dg = T.alloc_shared((BT, BK), accum_dtype)

            b_dq = T.alloc_fragment((BT, BK), accum_dtype)
            b_dk = T.alloc_fragment((BT, BK), accum_dtype)
            b_dkgb = T.alloc_fragment((BT, BK), accum_dtype)
            b_hdh = T.alloc_fragment((BH1, BH2), accum_dtype)
            if STATE_V_FIRST:
                b_hdh_t = T.alloc_fragment((BH2, BH1), accum_dtype)
            b_hdh_k = T.alloc_fragment((BK,), accum_dtype)
            b_dkgb_kg = T.alloc_fragment((BT, BK), accum_dtype)
            b_db_row = T.alloc_fragment((BT,), accum_dtype)
            b_kdk = T.alloc_fragment((BT, BK), accum_dtype)
            b_kdk_t = T.alloc_fragment((BK, BT), accum_dtype)
            b_kdk_col = T.alloc_fragment((BK,), accum_dtype)

            last_pos = T.max(0, T.min(BT, eos - t_start) - 1)

            for i_k in T.serial(NK):
                k_start = i_k * BK

                T.copy(q[i_b, t_start:t_start + BT, i_h, k_start:k_start + BK], s_q)
                T.copy(k[i_b, t_start:t_start + BT, i_h, k_start:k_start + BK], s_k)
                T.copy(g[i_b, t_start:t_start + BT, i_h, k_start:k_start + BK], s_g)
                for i, j in T.Parallel(BT, BK):
                    if t_start + i >= eos:
                        s_k[i, j] = T.cast(0, dtype)
                        s_g[i, j] = 0.0

                for j in T.Parallel(BK):
                    s_gn[j] = s_g[last_pos, j]
                    s_dgk[j] = 0.0

                T.clear(b_dq)
                T.clear(b_dk)
                T.clear(b_dkgb)

                for i_v in T.serial(NV):
                    v_start = i_v * BV

                    T.copy(v_new[i_b, t_start:t_start + BT, i_h, v_start:v_start + BV], s_v_new)
                    T.copy(do[i_b, t_start:t_start + BT, i_h, v_start:v_start + BV], s_do)

                    if STATE_V_FIRST:
                        T.copy(h[h_idx, v_start:v_start + BV, k_start:k_start + BK], s_h)
                        T.copy(dh[h_idx, v_start:v_start + BV, k_start:k_start + BK], s_dh)
                    else:
                        T.copy(h[h_idx, k_start:k_start + BK, v_start:v_start + BV], s_h)
                        T.copy(dh[h_idx, k_start:k_start + BK, v_start:v_start + BV], s_dh)

                    if CACHE_DVB:
                        for i, j in T.Parallel(BT, BV):
                            s_dvb[i, j] = s_dvb_cache[i_v, i, j]
                    else:
                        T.copy(dv[i_b, t_start:t_start + BT, i_h, v_start:v_start + BV], s_dvb)

                    T.gemm(s_do, s_h, b_dq, transpose_B=not STATE_V_FIRST)
                    T.gemm(s_dvb, s_h, b_dkgb, transpose_B=not STATE_V_FIRST)
                    T.gemm(s_v_new, s_dh, b_dk, transpose_B=not STATE_V_FIRST)

                    for i, j in T.Parallel(BH1, BH2):
                        b_hdh[i, j] = T.cast(s_h[i, j], accum_dtype) * T.cast(s_dh[i, j], accum_dtype)
                    if STATE_V_FIRST:
                        for i, j in T.Parallel(BH2, BH1):
                            b_hdh_t[i, j] = b_hdh[j, i]
                        T.reduce_sum(b_hdh_t, b_hdh_k, dim=1)
                    else:
                        T.reduce_sum(b_hdh, b_hdh_k, dim=1)
                    for j in T.Parallel(BK):
                        s_dgk[j] += b_hdh_k[j]

                for i, j in T.Parallel(BT, BK):
                    s_gk_exp[i, j] = T.exp2(s_g[i, j])

                T.copy(b_dq, s_dq)
                T.copy(b_dk, s_dk)
                for i, j in T.Parallel(BT, BK):
                    s_dq[i, j] = s_dq[i, j] * s_gk_exp[i, j] * scale
                    s_dk[i, j] = T.if_then_else(t_start + i < eos, s_dk[i, j] * T.exp2(s_gn[j] - s_g[i, j]), 0.0)

                for j in T.Parallel(BK):
                    s_dgk[j] *= T.exp2(s_gn[j])

                for i, j in T.Parallel(BT, BK):
                    b_dkgb[i, j] = -b_dkgb[i, j]
                    b_dkgb_kg[i, j] = b_dkgb[i, j] * (T.cast(s_k[i, j], accum_dtype) * s_gk_exp[i, j])
                T.reduce_sum(b_dkgb_kg, b_db_row, dim=1)
                for i in T.Parallel(BT):
                    b_db[i] += b_db_row[i]

                for i, j in T.Parallel(BT, BK):
                    b_kdk[i, j] = T.cast(s_k[i, j], accum_dtype) * s_dk[i, j]
                for i, j in T.Parallel(BK, BT):
                    b_kdk_t[i, j] = b_kdk[j, i]
                T.reduce_sum(b_kdk_t, b_kdk_col, dim=1)
                for j in T.Parallel(BK):
                    s_dgk[j] += b_kdk_col[j]

                for i, j in T.Parallel(BT, BK):
                    q_dq = T.cast(s_q[i, j], accum_dtype) * s_dq[i, j]
                    last_term = T.if_then_else(i == last_pos, s_dgk[j], 0.0)
                    s_dg[i, j] = q_dq - b_kdk[i, j] + last_term + b_dkgb_kg[i, j] * s_beta[i]
                    s_dk[i, j] += b_dkgb[i, j] * s_gk_exp[i, j] * s_beta[i]

                for i, j in T.Parallel(BT, BK):
                    if t_start + i < eos and k_start + j < K:
                        dq[i_b, t_start + i, i_h, k_start + j] = s_dq[i, j]
                        dk[i_b, t_start + i, i_h, k_start + j] = s_dk[i, j]
                        dg[i_b, t_start + i, i_h, k_start + j] = s_dg[i, j]

            for i in T.Parallel(BT):
                if t_start + i < eos:
                    db[i_b, t_start + i, i_h] = b_db[i]

    return main


def chunk_kda_bwd_wy_dqkg_tilelang(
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
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, _, H, K, V = *k.shape, v.shape[-1]
    BT = chunk_size
    IS_VARLEN = cu_seqlens is not None
    if chunk_indices is None and IS_VARLEN:
        chunk_indices = prepare_chunk_indices(cu_seqlens=cu_seqlens, chunk_size=BT)

    if q.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"Unsupported dtype {q.dtype} for TileLang backend")

    g = g.float()
    beta = beta.float()
    scale = scale if scale is not None else K ** -0.5

    dq = torch.empty_like(q, dtype=torch.float)
    dk = torch.empty_like(k, dtype=torch.float)
    dv2 = torch.empty_like(v)
    dg = torch.empty_like(g, dtype=torch.float)
    db = torch.empty_like(beta, dtype=torch.float)
    dA = torch.empty_like(A, dtype=torch.float)

    h_flat = h.reshape(-1, h.shape[-2], h.shape[-1])
    dh_flat = dh.reshape(-1, dh.shape[-2], dh.shape[-1])

    CONST_TILING = 64 if check_shared_mem() else 32
    BK = min(max(triton.next_power_of_2(K), 16), CONST_TILING)
    BV = min(max(triton.next_power_of_2(V), 16), CONST_TILING)
    # 8 warps do not compile for several tiles that are 16 wide
    num_warps = 4 if K > 64 or min(BK, BV) == 16 else 8

    kernel = chunk_kda_bwd_kernel_wy_dqkg_tilelang(
        B=B,
        H=H,
        K=K,
        V=V,
        BT=BT,
        BK=BK,
        BV=BV,
        dtype=q.dtype,
        scale=scale,
        STATE_V_FIRST=state_v_first,
        IS_VARLEN=IS_VARLEN,
        num_warps=num_warps,
    )
    kernel(
        q, k, v, v_new, g, beta, A, h_flat, do, dh_flat, dq, dk, dv, dv2, dg, db, dA,
        cu_seqlens.int() if IS_VARLEN else None,
        chunk_indices.int() if IS_VARLEN else None,
    )
    return dq, dk, dv2, db, dg, dA
