# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
#
# Copyright (c) 2026 Qwen Team, Alibaba Cloud

"""Backward of the fused TileLang KDA backend (Hopper).

The recurrence backward is split into a sequential dS recurrence per (sequence, head, V block)
(``_build_kda_fused_bwd_dhu_kernel``) and chunk-parallel work per (chunk, head):
for ``K = V = 128`` one kernel recomputes ``W`` / ``Vn`` from the stored states and runs the whole intra-chunk
backward on chip (``_build_kda_fused_bwd_chunk_kernel``); for ``K = V = 256`` the state does not fit, so
``_build_kda_fused_bwd_inter_kernel`` writes the inter-chunk gradients and ``_build_kda_fused_bwd_intra_kernel``
consumes them per 128-channel slice.
The dS recurrence follows the structure of the FlashQLA Hopper GDN backward (https://github.com/QwenLM/FlashQLA,
MIT License).

Chunk algebra (``Ab = Ainv diag(beta)``, ``S`` the state entering the chunk, ``dS`` its gradient after the chunk)::

    W = V - kg S ; Vn = Ab W ; dVn = Aqk^T dO + kd dS ; dv = Ab^T dVn ; dAqk = dO Vn^T ; dAb = dVn W^T
    dqg = dO S^T ; dkg = -dv S^T ; dkd = Vn dS^T ; dS_prev = diag(egl) dS + qg^T dO - kg^T dv
    M = -(Ainv^T (dAb diag(beta)) Ainv^T)_strict_lower

The intra-chunk part contracts ``dAqk`` / ``M`` with the gated q / k per channel: off-diagonal 16x16 blocks in fp16
with a per-chunk power-of-two scale (rows 8..15 against keys 0..7 of a diagonal block are handled the same way),
8x8 diagonal sub-blocks with a hi/lo bf16 split of the dense operand on the clamped gate (same convention and causal
references as the forward), ``i == j`` terms exactly, and the reverse cumsum of ``dg`` in-kernel.
"""

import tilelang
import tilelang.language as T
import torch

from fla.ops.kda.backends.tilelang.chunk_fused_intra import GATE_CLAMP_LOG2, SAFE_GATE_CLAMP_LOG2

_PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    tilelang.PassConfigKey.TL_ENABLE_AGGRESSIVE_SHARED_MEMORY_MERGE: True,
}


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True})
def _build_kda_fused_bwd_dhu_kernel(H, DK, DV, BV, dtype, beta_dtype, use_dht, is_varlen, threads=128, num_stages=2):
    accum_dtype = "float32"
    batch_size = T.dynamic("batch_size")
    num_seqs = T.dynamic("num_seqs")
    num_tokens = T.dynamic("num_tokens")
    num_chunks = T.dynamic("num_chunks")
    block_S = 64
    q_shape = (batch_size, num_tokens, H, DK)
    v_shape = (batch_size, num_tokens, H, DV)
    a_shape = (batch_size, num_tokens, H, block_S)
    b_shape = (batch_size, num_tokens, H)
    e_shape = (batch_size, num_chunks, H, DK)
    h_shape = (batch_size, num_chunks, H, DK, DV)
    s_shape = (num_seqs, H, DK, DV)
    NV = DV // BV

    @T.prim_func
    def kda_fused_bwd_dhu(
        qg: T.Tensor(q_shape, dtype=dtype),
        kg: T.Tensor(q_shape, dtype=dtype),
        kd: T.Tensor(q_shape, dtype=dtype),
        do: T.Tensor(v_shape, dtype=dtype),
        a: T.Tensor(a_shape, dtype=dtype),
        aqk: T.Tensor(a_shape, dtype=dtype),
        egl: T.Tensor(e_shape, dtype=accum_dtype),
        b: T.Tensor(b_shape, dtype=beta_dtype),
        dht: T.Tensor(s_shape, dtype=accum_dtype),
        chunk_offsets: T.Tensor([num_seqs + 1], dtype="int32"),
        dh: T.Tensor(h_shape, dtype=dtype),
        dv: T.Tensor(v_shape, dtype=dtype),
        dh0: T.Tensor(s_shape, dtype=accum_dtype),
    ):
        with T.Kernel(num_seqs * H * NV, threads=threads) as (bid,):
            bnh, bv = bid // NV, bid % NV
            bn, bh = bnh // H, bnh % H
            v0 = bv * BV

            bb = T.alloc_var("int32")
            chunk_start = T.alloc_var("int32")
            num_iters = T.alloc_var("int32")
            bb = 0 if is_varlen else bn
            chunk_start = chunk_offsets[bn] if is_varlen else 0
            num_iters = chunk_offsets[bn + 1] - chunk_offsets[bn] if is_varlen else T.ceildiv(num_tokens, block_S)

            qg_s = T.alloc_shared((block_S, DK), dtype=dtype)
            kg_s = T.alloc_shared((block_S, DK), dtype=dtype)
            kd_s = T.alloc_shared((block_S, DK), dtype=dtype)
            do_s = T.alloc_shared((block_S, BV), dtype=dtype)
            a_s = T.alloc_shared((block_S, block_S), dtype=dtype)
            aqk_s = T.alloc_shared((block_S, block_S), dtype=dtype)
            dvn_s = T.alloc_shared((block_S, BV), dtype=dtype)
            ndw_s = T.alloc_shared((block_S, BV), dtype=dtype)
            dS_s = T.alloc_shared((DK, BV), dtype=dtype)
            e_s = T.alloc_shared((DK,), dtype=accum_dtype)
            b_s = T.alloc_shared((block_S,), dtype=accum_dtype)

            dS_f = T.alloc_fragment((DK, BV), dtype=accum_dtype)
            t_f = T.alloc_fragment((block_S, BV), dtype=accum_dtype)

            if use_dht:
                T.copy(dht[bn, bh, 0:DK, v0:v0 + BV], dS_f)
            else:
                T.clear(dS_f)

            for i_s in T.Pipelined(num_iters, num_stages=num_stages):
                c = chunk_start + num_iters - 1 - i_s
                left = c * block_S
                T.copy(qg[bb, left:left + block_S, bh, 0:DK], qg_s)
                T.copy(kg[bb, left:left + block_S, bh, 0:DK], kg_s)
                T.copy(kd[bb, left:left + block_S, bh, 0:DK], kd_s)
                T.copy(do[bb, left:left + block_S, bh, v0:v0 + BV], do_s)
                T.copy(a[bb, left:left + block_S, bh, 0:block_S], a_s)
                T.copy(aqk[bb, left:left + block_S, bh, 0:block_S], aqk_s)
                for j_k in T.Parallel(DK):
                    e_s[j_k] = egl[bb, c, bh, j_k]
                for j_s in T.Parallel(block_S):
                    b_s[j_s] = b[bb, left + j_s, bh]
                T.copy(dS_f, dS_s)
                T.copy(dS_s, dh[bb, c, bh, 0:DK, v0:v0 + BV])
                # dVn = Aqk^T dO + kd dS
                T.gemm(aqk_s, do_s, t_f, transpose_A=True, clear_accum=True)
                T.gemm(kd_s, dS_s, t_f, clear_accum=False)
                T.copy(t_f, dvn_s)
                # dv = Ab^T dVn = diag(beta) Ainv^T dVn
                T.gemm(a_s, dvn_s, t_f, transpose_A=True, clear_accum=True)
                for j_s, j_v in T.Parallel(block_S, BV):
                    t_f[j_s, j_v] = t_f[j_s, j_v] * b_s[j_s]
                T.copy(t_f, dv[bb, left:left + block_S, bh, v0:v0 + BV])
                for j_s, j_v in T.Parallel(block_S, BV):
                    t_f[j_s, j_v] = -t_f[j_s, j_v]
                T.copy(t_f, ndw_s)
                # dS <- diag(egl) dS + qg^T dO - kg^T dv
                for j_k, j_v in T.Parallel(DK, BV):
                    dS_f[j_k, j_v] = dS_f[j_k, j_v] * e_s[j_k]
                T.gemm(qg_s, do_s, dS_f, transpose_A=True, clear_accum=False)
                T.gemm(kg_s, ndw_s, dS_f, transpose_A=True, clear_accum=False)
            T.copy(dS_f, dh0[bn, bh, 0:DK, v0:v0 + BV])

    return kda_fused_bwd_dhu


@tilelang.jit(pass_configs=_PASS_CONFIGS)
def _build_kda_fused_bwd_chunk_kernel(H, DK, DV, scale, dtype, beta_dtype, out_dtype, use_l2norm, sub_blocks, threads=512):
    f32 = "float32"
    batch_size = T.dynamic("batch_size")
    num_tokens = T.dynamic("num_tokens")
    num_chunks = T.dynamic("num_chunks")
    BT = 64
    PADF, PADB, PADA = 4, 8, 4
    q_shape = (batch_size, num_tokens, H, DK)
    v_shape = (batch_size, num_tokens, H, DV)
    a_shape = (batch_size, num_tokens, H, BT)
    b_shape = (batch_size, num_tokens, H)
    e_shape = (batch_size, num_chunks, H, DK)
    h_shape = (batch_size, num_chunks, H, DK, DV)
    CL = GATE_CLAMP_LOG2 if sub_blocks else SAFE_GATE_CLAMP_LOG2
    # diagonal blocks: 8x8 sub-blocks plus a cross pass for unbounded gates, whole 16x16 blocks for safe_gate
    DB = 8 if sub_blocks else 16

    @T.prim_func
    def kda_fused_bwd_chunk(
        q: T.Tensor(q_shape, dtype=dtype),
        k: T.Tensor(q_shape, dtype=dtype),
        G: T.Tensor(q_shape, dtype=f32),
        kg: T.Tensor(q_shape, dtype=dtype),
        kd: T.Tensor(q_shape, dtype=dtype),
        v: T.Tensor(v_shape, dtype=dtype),
        do: T.Tensor(v_shape, dtype=dtype),
        dv: T.Tensor(v_shape, dtype=dtype),
        a: T.Tensor(a_shape, dtype=dtype),
        aqk: T.Tensor(a_shape, dtype=dtype),
        egl: T.Tensor(e_shape, dtype=f32),
        beta: T.Tensor(b_shape, dtype=beta_dtype),
        h: T.Tensor(h_shape, dtype=dtype),
        dh: T.Tensor(h_shape, dtype=dtype),
        dq: T.Tensor(q_shape, dtype=out_dtype),
        dk: T.Tensor(q_shape, dtype=out_dtype),
        dg: T.Tensor(q_shape, dtype=f32),
        db: T.Tensor(b_shape, dtype=f32),
        qr: T.Tensor(b_shape, dtype=f32),
        kr: T.Tensor(b_shape, dtype=f32),
    ):
        with T.Kernel(num_chunks, batch_size * H, threads=threads) as (c, bbh):
            bb, bh = bbh // H, bbh % H
            t0 = c * BT
            rq_s = T.alloc_shared((BT,), f32)
            rk_s = T.alloc_shared((BT,), f32)

            kg_s = T.alloc_shared((BT, DK), dtype=dtype)
            kd_s = T.alloc_shared((BT, DK), dtype=dtype)
            w_s = T.alloc_shared((BT, DV), dtype=dtype)
            do_s = T.alloc_shared((BT, DV), dtype=dtype)
            vn_s = T.alloc_shared((BT, DV), dtype=dtype)
            dvn_s = T.alloc_shared((BT, DV), dtype=dtype)
            dw_s = T.alloc_shared((BT, DV), dtype=dtype)
            a_s = T.alloc_shared((BT, BT), dtype=dtype)
            ai_s = T.alloc_shared((BT, BT), dtype=dtype)
            t_s = T.alloc_shared((BT, BT), dtype=dtype)
            aqk_s = T.alloc_shared((BT, BT), dtype=dtype)
            S_s = T.alloc_shared((DK, DV), dtype=dtype)
            dS_s = T.alloc_shared((DK, DV), dtype=dtype)
            e_s = T.alloc_shared((DK,), dtype=f32)
            b_s = T.alloc_shared((BT,), dtype=f32)
            dbA_s = T.alloc_shared((BT,), dtype=f32)
            gl_s = T.alloc_shared((DK,), dtype=f32)
            q_s = T.alloc_shared((BT, DK + PADB), dtype)
            k_s = T.alloc_shared((BT, DK + PADB), dtype)
            G_s = T.alloc_shared((BT, DK + PADF), f32)
            X_s = T.alloc_shared((BT, BT + PADA), f32)
            M_s = T.alloc_shared((BT, BT + PADA), f32)
            # off-diagonal operands: fp16 with a per-chunk power-of-two scale on dAqk / M
            Xb_s = T.alloc_shared((BT, BT), "float16")
            Mb_s = T.alloc_shared((BT, BT), "float16")
            O1_s = T.alloc_shared((BT, DK), "float16")
            # diagonal operands: bf16 (the dense operand reaches 2^115 before the output-side factor)
            Xd_s = T.alloc_shared((BT, BT), "bfloat16")
            Md_s = T.alloc_shared((BT, BT), "bfloat16")
            D1_s = T.alloc_shared((BT, DK), "bfloat16")
            D2_s = T.alloc_shared((BT, DK), "bfloat16")
            sc_s = T.alloc_shared((4,), f32)
            r_s = T.alloc_shared((4, DK), f32)
            e2_s = T.alloc_shared((4, DK), f32)
            gm_s = T.alloc_shared((8, DK), f32)
            c_s = T.alloc_shared((4, DK), f32)
            Gc_s = T.alloc_shared((BT, DK + PADF), f32)

            r_f = T.alloc_fragment((DK, DV), dtype=f32)
            r_v = T.alloc_fragment((DK,), dtype=f32)
            c_v = T.alloc_fragment((BT,), dtype=f32)
            c2_v = T.alloc_fragment((BT,), dtype=f32)
            m1_f = T.alloc_fragment((1,), dtype=f32)
            q_f = T.alloc_fragment((BT, BT), dtype=f32)
            t_f = T.alloc_fragment((BT, DV), dtype=f32)
            p_f = T.alloc_fragment((BT, BT), dtype=f32)
            dq_f = T.alloc_fragment((BT, DK), f32)
            dk_f = T.alloc_fragment((BT, DK), f32)
            dG_f = T.alloc_fragment((BT, DK), f32)
            yq_f = T.alloc_fragment((BT, DK), f32)
            yk_f = T.alloc_fragment((BT, DK), f32)
            z_f = T.alloc_fragment((BT, DK), f32)
            v_f = T.alloc_fragment((DK,), f32)
            u_f = T.alloc_fragment((BT,), f32)

            # inter-chunk part
            T.copy(kg[bb, t0:t0 + BT, bh, 0:DK], kg_s)
            T.copy(kd[bb, t0:t0 + BT, bh, 0:DK], kd_s)
            T.copy(v[bb, t0:t0 + BT, bh, 0:DV], w_s)
            T.copy(do[bb, t0:t0 + BT, bh, 0:DV], do_s)
            T.copy(dv[bb, t0:t0 + BT, bh, 0:DV], dw_s)
            T.copy(a[bb, t0:t0 + BT, bh, 0:BT], a_s)
            T.copy(a[bb, t0:t0 + BT, bh, 0:BT], ai_s)
            T.copy(aqk[bb, t0:t0 + BT, bh, 0:BT], aqk_s)
            T.copy(h[bb, c, bh, 0:DK, 0:DV], S_s)
            T.copy(dh[bb, c, bh, 0:DK, 0:DV], dS_s)
            for j_k in T.Parallel(DK):
                e_s[j_k] = egl[bb, c, bh, j_k]
            for j_s in T.Parallel(BT):
                b_s[j_s] = beta[bb, t0 + j_s, bh]
            # W = V - kg S ; Vn = Ainv (diag(beta) W), dvn_s holds diag(beta) W until dVn is formed
            T.gemm(kg_s, S_s, t_f, clear_accum=True)
            for j_s, j_v in T.Parallel(BT, DV):
                t_f[j_s, j_v] = w_s[j_s, j_v] - t_f[j_s, j_v]
            T.copy(t_f, w_s)
            for j_s, j_v in T.Parallel(BT, DV):
                t_f[j_s, j_v] = t_f[j_s, j_v] * b_s[j_s]
            T.copy(t_f, dvn_s)
            T.gemm(a_s, dvn_s, t_f, clear_accum=True)
            T.copy(t_f, vn_s)
            # dVn = Aqk^T dO + kd dS
            T.gemm(aqk_s, do_s, t_f, transpose_A=True, clear_accum=True)
            T.gemm(kd_s, dS_s, t_f, clear_accum=False)
            T.copy(t_f, dvn_s)
            # dAqk w.r.t. the unscaled score matrix
            T.gemm(do_s, vn_s, p_f, transpose_B=True, clear_accum=True)
            for j_s, j_t in T.Parallel(BT, BT):
                X_s[j_s, j_t] = T.if_then_else(j_s >= j_t, p_f[j_s, j_t] * scale, 0)
            # dAb -> dbA = colsum(dAb * Ainv) and M
            T.gemm(dvn_s, w_s, p_f, transpose_B=True, clear_accum=True)
            for j_s, j_t in T.Parallel(BT, BT):
                p_f[j_s, j_t] = T.if_then_else(j_s >= j_t, p_f[j_s, j_t], 0)
            for j_s, j_t in T.Parallel(BT, BT):
                q_f[j_s, j_t] = p_f[j_s, j_t] * ai_s[j_s, j_t]
            T.reduce_sum(q_f, c_v, dim=0, clear=True)
            for j_t in T.Parallel(BT):
                dbA_s[j_t] = c_v[j_t]
            for j_s, j_t in T.Parallel(BT, BT):
                t_s[j_s, j_t] = p_f[j_s, j_t] * b_s[j_t]
            T.gemm(ai_s, t_s, p_f, transpose_A=True, clear_accum=True)
            T.copy(p_f, t_s)
            T.gemm(t_s, ai_s, p_f, transpose_B=True, clear_accum=True)
            for j_s, j_t in T.Parallel(BT, BT):
                M_s[j_s, j_t] = T.if_then_else(j_s > j_t, -p_f[j_s, j_t], 0)
            # power-of-two scales for the fp16 off-diagonal operands
            for j_s, j_t in T.Parallel(BT, BT):
                q_f[j_s, j_t] = X_s[j_s, j_t]
            T.reduce_absmax(q_f, c2_v, dim=1, clear=True)
            T.reduce_max(c2_v, m1_f, dim=0, clear=True)
            sc_s[0] = T.exp2(T.ceil(T.log2(T.max(m1_f[0], 1e-30))))
            sc_s[2] = T.exp2(-T.ceil(T.log2(T.max(m1_f[0], 1e-30))))
            for j_s, j_t in T.Parallel(BT, BT):
                q_f[j_s, j_t] = M_s[j_s, j_t]
            T.reduce_absmax(q_f, c2_v, dim=1, clear=True)
            T.reduce_max(c2_v, m1_f, dim=0, clear=True)
            sc_s[1] = T.exp2(T.ceil(T.log2(T.max(m1_f[0], 1e-30))))
            sc_s[3] = T.exp2(-T.ceil(T.log2(T.max(m1_f[0], 1e-30))))
            # dqg, -dkg, dkd
            T.gemm(do_s, S_s, dq_f, transpose_B=True, clear_accum=True)
            T.gemm(dw_s, S_s, dk_f, transpose_B=True, clear_accum=True)
            T.gemm(vn_s, dS_s, yq_f, transpose_B=True, clear_accum=True)
            # gate gradient through the chunk decay: egl * rowsum(S * dS)
            for j_k, j_v in T.Parallel(DK, DV):
                r_f[j_k, j_v] = S_s[j_k, j_v] * dS_s[j_k, j_v]
            T.reduce_sum(r_f, r_v, dim=1, clear=True)
            for j_k in T.Parallel(DK):
                gl_s[j_k] = r_v[j_k] * e_s[j_k]

            # intra-chunk part
            T.copy(q[bb, t0:t0 + BT, bh, 0:DK], q_s[:, 0:DK])
            T.copy(k[bb, t0:t0 + BT, bh, 0:DK], k_s[:, 0:DK])
            T.copy(G[bb, t0:t0 + BT, bh, 0:DK], G_s[:, 0:DK])
            for R, kk in T.Parallel(4, DK):
                r_s[R, kk] = G_s[16 * R, kk]
                e2_s[R, kk] = G_s[16 * R + 15, kk]
            for R, kk in T.Parallel(4, DK):
                Gc_s[16 * R, kk] = 0.0
            for s_ in T.serial(1, 16):
                for R, kk in T.Parallel(4, DK):
                    Gc_s[16 * R + s_, kk] = Gc_s[16 * R + s_ - 1, kk] + T.max(
                        G_s[16 * R + s_, kk] - G_s[16 * R + s_ - 1, kk], CL)
            for S, kk in T.Parallel(8, DK):
                gm_s[S, kk] = Gc_s[8 * S, kk] if sub_blocks else 0.0
            for R, kk in T.Parallel(4, DK):
                c_s[R, kk] = G_s[16 * R + 8, kk]
            for i, kk in T.Parallel(BT, DK):
                dq_f[i, kk] = dq_f[i, kk] * T.exp2(G_s[i, kk]) * scale
                dk_f[i, kk] = -dk_f[i, kk] * T.exp2(G_s[i, kk])
                yq_f[i, kk] = yq_f[i, kk] * T.exp2(e2_s[3, kk] - G_s[i, kk])
                dG_f[i, kk] = dq_f[i, kk] * q_s[i, kk] + (dk_f[i, kk] - yq_f[i, kk]) * k_s[i, kk]
                dk_f[i, kk] = dk_f[i, kk] + yq_f[i, kk]
                yq_f[i, kk] = yq_f[i, kk] * k_s[i, kk]
            T.reduce_sum(yq_f, v_f, dim=0, clear=True)
            for kk in T.Parallel(DK):
                gl_s[kk] = v_f[kk] + gl_s[kk]
            # left off-diagonal: rows of block R against keys < 16R, reference G[16R]
            T.clear(yq_f)
            T.clear(yk_f)
            for R in T.serial(1, 4):
                for j, kk in T.Parallel(BT, DK):
                    O1_s[j, kk] = T.if_then_else(j < 16 * R, k_s[j, kk] * T.exp2(r_s[R, kk] - G_s[j, kk]), 0.0)
                for i, j in T.Parallel(BT, BT):
                    Xb_s[i, j] = T.if_then_else((i // 16 == R) and (j < 16 * R), X_s[i, j] * sc_s[2], 0.0)
                    Mb_s[i, j] = T.if_then_else((i // 16 == R) and (j < 16 * R), M_s[i, j] * sc_s[3], 0.0)
                T.gemm(Xb_s, O1_s, yq_f, clear_accum=False)
                T.gemm(Mb_s, O1_s, yk_f, clear_accum=False)
            for i, kk in T.Parallel(BT, DK):
                yq_f[i, kk] = yq_f[i, kk] * T.exp2(G_s[i, kk] - r_s[i // 16, kk]) * sc_s[0]
                yk_f[i, kk] = yk_f[i, kk] * T.exp2(G_s[i, kk] - r_s[i // 16, kk]) * sc_s[1]
                dq_f[i, kk] = dq_f[i, kk] + yq_f[i, kk] + X_s[i, i] * k_s[i, kk]
                dG_f[i, kk] = dG_f[i, kk] + yq_f[i, kk] * q_s[i, kk] + yk_f[i, kk] * b_s[i] * k_s[i, kk]
                dk_f[i, kk] = dk_f[i, kk] + yk_f[i, kk] * b_s[i] + X_s[i, i] * q_s[i, kk]
                z_f[i, kk] = yk_f[i, kk] * k_s[i, kk]
            # right off-diagonal: keys of block J against rows > block J, reference G[16J + 15]
            T.clear(yq_f)
            T.clear(yk_f)
            for J in T.serial(0, 3):
                for i, kk in T.Parallel(BT, DK):
                    O1_s[i, kk] = T.if_then_else(i >= 16 * (J + 1), q_s[i, kk] * T.exp2(G_s[i, kk] - e2_s[J, kk]), 0.0)
                for i, j in T.Parallel(BT, BT):
                    Xb_s[i, j] = T.if_then_else((j // 16 == J) and (i >= 16 * (J + 1)), X_s[i, j] * sc_s[2], 0.0)
                    Mb_s[i, j] = T.if_then_else((j // 16 == J) and (i >= 16 * (J + 1)), M_s[i, j] * sc_s[3], 0.0)
                T.gemm(Xb_s, O1_s, yq_f, transpose_A=True, clear_accum=False)
                for i, kk in T.Parallel(BT, DK):
                    O1_s[i, kk] = T.if_then_else(
                        i >= 16 * (J + 1), k_s[i, kk] * b_s[i] * T.exp2(G_s[i, kk] - e2_s[J, kk]), 0.0)
                T.gemm(Mb_s, O1_s, yk_f, transpose_A=True, clear_accum=False)
            for j, kk in T.Parallel(BT, DK):
                yq_f[j, kk] = T.if_then_else(
                    j < 48, (yq_f[j, kk] * sc_s[0] + yk_f[j, kk] * sc_s[1]) * T.exp2(e2_s[j // 16, kk] - G_s[j, kk]), 0.0)
                dk_f[j, kk] = dk_f[j, kk] + yq_f[j, kk]
                dG_f[j, kk] = dG_f[j, kk] - yq_f[j, kk] * k_s[j, kk]
            if sub_blocks:
                # rows 8..15 of each diagonal block against its keys 0..7, reference G[16R + 8] (factors <= 1)
                T.clear(yq_f)
                T.clear(yk_f)
                for j, kk in T.Parallel(BT, DK):
                    O1_s[j, kk] = T.if_then_else(j % 16 < 8, k_s[j, kk] * T.exp2(c_s[j // 16, kk] - G_s[j, kk]), 0.0)
                for i, j in T.Parallel(BT, BT):
                    Xb_s[i, j] = T.if_then_else(
                        (i // 16 == j // 16) and (i % 16 >= 8) and (j % 16 < 8), X_s[i, j] * sc_s[2], 0.0)
                    Mb_s[i, j] = T.if_then_else(
                        (i // 16 == j // 16) and (i % 16 >= 8) and (j % 16 < 8), M_s[i, j] * sc_s[3], 0.0)
                T.gemm(Xb_s, O1_s, yq_f, clear_accum=False)
                T.gemm(Mb_s, O1_s, yk_f, clear_accum=False)
                for i, kk in T.Parallel(BT, DK):
                    yq_f[i, kk] = T.if_then_else(
                        i % 16 >= 8, yq_f[i, kk] * T.exp2(G_s[i, kk] - c_s[i // 16, kk]) * sc_s[0], 0.0)
                    yk_f[i, kk] = T.if_then_else(
                        i % 16 >= 8, yk_f[i, kk] * T.exp2(G_s[i, kk] - c_s[i // 16, kk]) * sc_s[1], 0.0)
                    dq_f[i, kk] = dq_f[i, kk] + yq_f[i, kk]
                    dG_f[i, kk] = dG_f[i, kk] + yq_f[i, kk] * q_s[i, kk] + yk_f[i, kk] * b_s[i] * k_s[i, kk]
                    dk_f[i, kk] = dk_f[i, kk] + yk_f[i, kk] * b_s[i]
                    z_f[i, kk] = z_f[i, kk] + yk_f[i, kk] * k_s[i, kk]
                T.clear(yq_f)
                T.clear(yk_f)
                for i, kk in T.Parallel(BT, DK):
                    O1_s[i, kk] = T.if_then_else(i % 16 >= 8, q_s[i, kk] * T.exp2(G_s[i, kk] - c_s[i // 16, kk]), 0.0)
                T.gemm(Xb_s, O1_s, yq_f, transpose_A=True, clear_accum=False)
                for i, kk in T.Parallel(BT, DK):
                    O1_s[i, kk] = T.if_then_else(
                        i % 16 >= 8, k_s[i, kk] * b_s[i] * T.exp2(G_s[i, kk] - c_s[i // 16, kk]), 0.0)
                T.gemm(Mb_s, O1_s, yk_f, transpose_A=True, clear_accum=False)
                for j, kk in T.Parallel(BT, DK):
                    yq_f[j, kk] = T.if_then_else(
                        j % 16 < 8,
                        (yq_f[j, kk] * sc_s[0] + yk_f[j, kk] * sc_s[1]) * T.exp2(c_s[j // 16, kk] - G_s[j, kk]),
                        0.0,
                    )
                    dk_f[j, kk] = dk_f[j, kk] + yq_f[j, kk]
                    dG_f[j, kk] = dG_f[j, kk] - yq_f[j, kk] * k_s[j, kk]
            # diagonal (sub-)blocks: clamped gate referenced to the block's first row, hi/lo split of the dense operand
            for i, kk in T.Parallel(BT, DK):
                Gc_s[i, kk] = T.exp2(Gc_s[i, kk] - gm_s[i // 8, kk])
            for i, j in T.Parallel(BT, BT):
                Xd_s[i, j] = T.if_then_else((i // DB == j // DB) and (i > j), X_s[i, j], 0.0)
                Md_s[i, j] = T.if_then_else((i // DB == j // DB) and (i > j), M_s[i, j], 0.0)
            for j, kk in T.Parallel(BT, DK):
                D1_s[j, kk] = k_s[j, kk] / Gc_s[j, kk]
                D2_s[j, kk] = k_s[j, kk] / Gc_s[j, kk] - T.cast(D1_s[j, kk], f32)
            T.gemm(Xd_s, D1_s, yq_f, clear_accum=True)
            T.gemm(Xd_s, D2_s, yq_f, clear_accum=False)
            T.gemm(Md_s, D1_s, yk_f, clear_accum=True)
            T.gemm(Md_s, D2_s, yk_f, clear_accum=False)
            for i, kk in T.Parallel(BT, DK):
                yq_f[i, kk] = yq_f[i, kk] * Gc_s[i, kk]
                yk_f[i, kk] = yk_f[i, kk] * Gc_s[i, kk]
                dq_f[i, kk] = dq_f[i, kk] + yq_f[i, kk]
                dG_f[i, kk] = dG_f[i, kk] + yq_f[i, kk] * q_s[i, kk] + yk_f[i, kk] * b_s[i] * k_s[i, kk]
                dk_f[i, kk] = dk_f[i, kk] + yk_f[i, kk] * b_s[i]
                z_f[i, kk] = z_f[i, kk] + yk_f[i, kk] * k_s[i, kk]
            T.reduce_sum(z_f, u_f, dim=1, clear=True)
            for i in T.Parallel(BT):
                db[bb, t0 + i, bh] = u_f[i] + dbA_s[i]
            for i, kk in T.Parallel(BT, DK):
                D1_s[i, kk] = q_s[i, kk] * Gc_s[i, kk]
                D2_s[i, kk] = q_s[i, kk] * Gc_s[i, kk] - T.cast(D1_s[i, kk], f32)
            T.gemm(Xd_s, D1_s, yq_f, transpose_A=True, clear_accum=True)
            T.gemm(Xd_s, D2_s, yq_f, transpose_A=True, clear_accum=False)
            for i, kk in T.Parallel(BT, DK):
                D1_s[i, kk] = k_s[i, kk] * b_s[i] * Gc_s[i, kk]
                D2_s[i, kk] = k_s[i, kk] * b_s[i] * Gc_s[i, kk] - T.cast(D1_s[i, kk], f32)
            T.gemm(Md_s, D1_s, yq_f, transpose_A=True, clear_accum=False)
            T.gemm(Md_s, D2_s, yq_f, transpose_A=True, clear_accum=False)
            for j, kk in T.Parallel(BT, DK):
                yq_f[j, kk] = yq_f[j, kk] / Gc_s[j, kk]
                dk_f[j, kk] = dk_f[j, kk] + yq_f[j, kk]
                dG_f[j, kk] = dG_f[j, kk] - yq_f[j, kk] * k_s[j, kk]
            if use_l2norm:
                # l2norm backward: dx = (dy - (dy . y) y) * rstd
                for i in T.Parallel(BT):
                    rq_s[i] = qr[bb, t0 + i, bh]
                    rk_s[i] = kr[bb, t0 + i, bh]
                for i, kk in T.Parallel(BT, DK):
                    z_f[i, kk] = dq_f[i, kk] * q_s[i, kk]
                T.reduce_sum(z_f, u_f, dim=1, clear=True)
                for i, kk in T.Parallel(BT, DK):
                    dq_f[i, kk] = (dq_f[i, kk] - u_f[i] * q_s[i, kk]) * rq_s[i]
                for i, kk in T.Parallel(BT, DK):
                    z_f[i, kk] = dk_f[i, kk] * k_s[i, kk]
                T.reduce_sum(z_f, u_f, dim=1, clear=True)
                for i, kk in T.Parallel(BT, DK):
                    dk_f[i, kk] = (dk_f[i, kk] - u_f[i] * k_s[i, kk]) * rk_s[i]
            T.copy(dq_f, dq[bb, t0:t0 + BT, bh, 0:DK])
            T.copy(dk_f, dk[bb, t0:t0 + BT, bh, 0:DK])
            T.copy(dG_f, Gc_s[:, 0:DK])
            T.cumsum(Gc_s, dim=0, reverse=True)
            for i, kk in T.Parallel(BT, DK):
                dg[bb, t0 + i, bh, kk] = Gc_s[i, kk] + gl_s[kk]

    return kda_fused_bwd_chunk


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True})
def _build_kda_fused_bwd_inter_kernel(H, DK, DV, BV, scale, dtype, beta_dtype, threads=256):
    NV = DV // BV
    accum_dtype = "float32"
    batch_size = T.dynamic("batch_size")
    num_tokens = T.dynamic("num_tokens")
    num_chunks = T.dynamic("num_chunks")
    block_S = 64
    q_shape = (batch_size, num_tokens, H, DK)
    v_shape = (batch_size, num_tokens, H, DV)
    a_shape = (batch_size, num_tokens, H, block_S)
    b_shape = (batch_size, num_tokens, H)
    e_shape = (batch_size, num_chunks, H, DK)
    h_shape = (batch_size, num_chunks, H, DK, DV)

    @T.prim_func
    def kda_fused_bwd_inter(
        kg: T.Tensor(q_shape, dtype=dtype),
        kd: T.Tensor(q_shape, dtype=dtype),
        v: T.Tensor(v_shape, dtype=dtype),
        do: T.Tensor(v_shape, dtype=dtype),
        dv: T.Tensor(v_shape, dtype=dtype),
        a: T.Tensor(a_shape, dtype=dtype),
        aqk: T.Tensor(a_shape, dtype=dtype),
        egl: T.Tensor(e_shape, dtype=accum_dtype),
        b: T.Tensor(b_shape, dtype=beta_dtype),
        h: T.Tensor(h_shape, dtype=dtype),
        dh: T.Tensor(h_shape, dtype=dtype),
        dAqk: T.Tensor(a_shape, dtype=accum_dtype),
        M: T.Tensor(a_shape, dtype=accum_dtype),
        dqg: T.Tensor(q_shape, dtype=accum_dtype),
        dkg: T.Tensor(q_shape, dtype=accum_dtype),
        dkd: T.Tensor(q_shape, dtype=accum_dtype),
        dgl: T.Tensor(e_shape, dtype=accum_dtype),
        dbA: T.Tensor(b_shape, dtype=accum_dtype),
    ):
        # V is split into NV blocks (S / dS of a 256x256 state do not fit); partial results are reduced with atomics
        with T.Kernel(num_chunks, batch_size * H * NV, threads=threads) as (c, bbhv):
            bbh, bv = bbhv // NV, bbhv % NV
            bb, bh = bbh // H, bbh % H
            v0 = bv * BV
            left = c * block_S

            kg_s = T.alloc_shared((block_S, DK), dtype=dtype)
            kd_s = T.alloc_shared((block_S, DK), dtype=dtype)
            w_s = T.alloc_shared((block_S, BV), dtype=dtype)
            do_s = T.alloc_shared((block_S, BV), dtype=dtype)
            vn_s = T.alloc_shared((block_S, BV), dtype=dtype)
            dvn_s = T.alloc_shared((block_S, BV), dtype=dtype)
            dw_s = T.alloc_shared((block_S, BV), dtype=dtype)
            a_s = T.alloc_shared((block_S, block_S), dtype=dtype)
            ai_s = T.alloc_shared((block_S, block_S), dtype=dtype)
            t_s = T.alloc_shared((block_S, block_S), dtype=dtype)
            aqk_s = T.alloc_shared((block_S, block_S), dtype=dtype)
            S_s = T.alloc_shared((DK, BV), dtype=dtype)
            dS_s = T.alloc_shared((DK, BV), dtype=dtype)
            e_s = T.alloc_shared((DK,), dtype=accum_dtype)
            b_s = T.alloc_shared((block_S,), dtype=accum_dtype)

            r_f = T.alloc_fragment((DK, BV), dtype=accum_dtype)
            r_v = T.alloc_fragment((DK,), dtype=accum_dtype)
            c_v = T.alloc_fragment((block_S,), dtype=accum_dtype)
            q_f = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)
            t_f = T.alloc_fragment((block_S, BV), dtype=accum_dtype)
            p_f = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)
            k_f = T.alloc_fragment((block_S, DK), dtype=accum_dtype)

            T.copy(kg[bb, left:left + block_S, bh, 0:DK], kg_s)
            T.copy(kd[bb, left:left + block_S, bh, 0:DK], kd_s)
            T.copy(v[bb, left:left + block_S, bh, v0:v0 + BV], w_s)
            T.copy(do[bb, left:left + block_S, bh, v0:v0 + BV], do_s)
            T.copy(dv[bb, left:left + block_S, bh, v0:v0 + BV], dw_s)
            T.copy(a[bb, left:left + block_S, bh, 0:block_S], a_s)
            T.copy(a[bb, left:left + block_S, bh, 0:block_S], ai_s)
            T.copy(aqk[bb, left:left + block_S, bh, 0:block_S], aqk_s)
            T.copy(h[bb, c, bh, 0:DK, v0:v0 + BV], S_s)
            T.copy(dh[bb, c, bh, 0:DK, v0:v0 + BV], dS_s)
            for j_k in T.Parallel(DK):
                e_s[j_k] = egl[bb, c, bh, j_k]
            for j_s in T.Parallel(block_S):
                b_s[j_s] = b[bb, left + j_s, bh]
            # W = V - kg S ; Vn = Ainv (diag(beta) W), dvn_s holds diag(beta) W until dVn is formed
            T.gemm(kg_s, S_s, t_f, clear_accum=True)
            for j_s, j_v in T.Parallel(block_S, BV):
                t_f[j_s, j_v] = w_s[j_s, j_v] - t_f[j_s, j_v]
            T.copy(t_f, w_s)
            for j_s, j_v in T.Parallel(block_S, BV):
                t_f[j_s, j_v] = t_f[j_s, j_v] * b_s[j_s]
            T.copy(t_f, dvn_s)
            T.gemm(a_s, dvn_s, t_f, clear_accum=True)
            T.copy(t_f, vn_s)
            # dVn = Aqk^T dO + kd dS
            T.gemm(aqk_s, do_s, t_f, transpose_A=True, clear_accum=True)
            T.gemm(kd_s, dS_s, t_f, clear_accum=False)
            T.copy(t_f, dvn_s)
            # dAqk w.r.t. the unscaled score matrix
            T.gemm(do_s, vn_s, p_f, transpose_B=True, clear_accum=True)
            for j_s, j_t in T.Parallel(block_S, block_S):
                p_f[j_s, j_t] = T.if_then_else(j_s >= j_t, p_f[j_s, j_t] * scale, 0)
            T.atomic_add(dAqk[bb, left:left + block_S, bh, 0:block_S], p_f)
            # dAb -> dbA = colsum(dAb * Ainv) and M
            T.gemm(dvn_s, w_s, p_f, transpose_B=True, clear_accum=True)
            for j_s, j_t in T.Parallel(block_S, block_S):
                p_f[j_s, j_t] = T.if_then_else(j_s >= j_t, p_f[j_s, j_t], 0)
            for j_s, j_t in T.Parallel(block_S, block_S):
                q_f[j_s, j_t] = p_f[j_s, j_t] * ai_s[j_s, j_t]
            T.reduce_sum(q_f, c_v, dim=0, clear=True)
            for j_t in T.Parallel(block_S):
                T.atomic_add(dbA[bb, left + j_t, bh], c_v[j_t])
            for j_s, j_t in T.Parallel(block_S, block_S):
                t_s[j_s, j_t] = p_f[j_s, j_t] * b_s[j_t]
            T.gemm(ai_s, t_s, p_f, transpose_A=True, clear_accum=True)
            T.copy(p_f, t_s)
            T.gemm(t_s, ai_s, p_f, transpose_B=True, clear_accum=True)
            for j_s, j_t in T.Parallel(block_S, block_S):
                p_f[j_s, j_t] = T.if_then_else(j_s > j_t, -p_f[j_s, j_t], 0)
            T.atomic_add(M[bb, left:left + block_S, bh, 0:block_S], p_f)
            # dqg = dO S^T ; dkg = -dv S^T ; dkd = Vn dS^T
            T.gemm(do_s, S_s, k_f, transpose_B=True, clear_accum=True)
            T.atomic_add(dqg[bb, left:left + block_S, bh, 0:DK], k_f)
            T.gemm(dw_s, S_s, k_f, transpose_B=True, clear_accum=True)
            for j_s, j_k in T.Parallel(block_S, DK):
                k_f[j_s, j_k] = -k_f[j_s, j_k]
            T.atomic_add(dkg[bb, left:left + block_S, bh, 0:DK], k_f)
            T.gemm(vn_s, dS_s, k_f, transpose_B=True, clear_accum=True)
            T.atomic_add(dkd[bb, left:left + block_S, bh, 0:DK], k_f)
            # gate gradient through the chunk decay: egl * rowsum(S * dS)
            for j_k, j_v in T.Parallel(DK, BV):
                r_f[j_k, j_v] = S_s[j_k, j_v] * dS_s[j_k, j_v]
            T.reduce_sum(r_f, r_v, dim=1, clear=True)
            for j_k in T.Parallel(DK):
                T.atomic_add(dgl[bb, c, bh, j_k], r_v[j_k] * e_s[j_k])

    return kda_fused_bwd_inter


@tilelang.jit(pass_configs=_PASS_CONFIGS)
def _build_kda_fused_bwd_intra_kernel(H, DKF, scale, dtype, beta_dtype, out_dtype, sub_blocks, threads=512, KS=128):
    f32 = "float32"
    DK = KS
    NKS = DKF // KS
    batch_size = T.dynamic("batch_size")
    num_tokens = T.dynamic("num_tokens")
    num_chunks = T.dynamic("num_chunks")
    pb = T.dynamic("pb")
    BT = 64
    PADF, PADB, PADA = 4, 8, 4
    q_shape = (batch_size, num_tokens, H, DKF)
    a_shape = (batch_size, num_tokens, H, BT)
    b_shape = (batch_size, num_tokens, H)
    e_shape = (batch_size, num_chunks, H, DKF)
    CL = GATE_CLAMP_LOG2 if sub_blocks else SAFE_GATE_CLAMP_LOG2
    # diagonal blocks: 8x8 sub-blocks plus a cross pass for unbounded gates, whole 16x16 blocks for safe_gate
    DB = 8 if sub_blocks else 16

    @T.prim_func
    def kda_fused_bwd_intra(
        q: T.Tensor(q_shape, dtype=dtype),
        k: T.Tensor(q_shape, dtype=dtype),
        G: T.Tensor(q_shape, dtype=f32),
        beta: T.Tensor(b_shape, dtype=beta_dtype),
        M: T.Tensor(a_shape, dtype=f32),
        dbA: T.Tensor(b_shape, dtype=f32),
        dAqk: T.Tensor(a_shape, dtype=f32),
        dqg: T.Tensor(q_shape, dtype=f32),
        dkg: T.Tensor(q_shape, dtype=f32),
        dkd: T.Tensor(q_shape, dtype=f32),
        dgl: T.Tensor(e_shape, dtype=f32),
        dq: T.Tensor(q_shape, dtype=out_dtype),
        dk: T.Tensor(q_shape, dtype=out_dtype),
        dg: T.Tensor(q_shape, dtype=f32),
        db: T.Tensor((pb, num_tokens, H), dtype=f32),
    ):
        # one CTA per (chunk, head, 128-channel slice); db is written per slice and reduced on the host
        with T.Kernel(num_chunks, batch_size * H, NKS, threads=threads) as (c, bbh, ks):
            bb, bh = bbh // H, bbh % H
            t0 = c * BT
            k0 = ks * KS
            b_s = T.alloc_shared((BT,), f32)
            dbA_s = T.alloc_shared((BT,), f32)
            gl_s = T.alloc_shared((DK,), f32)
            q_s = T.alloc_shared((BT, DK + PADB), dtype)
            k_s = T.alloc_shared((BT, DK + PADB), dtype)
            G_s = T.alloc_shared((BT, DK + PADF), f32)
            X_s = T.alloc_shared((BT, BT + PADA), f32)
            M_s = T.alloc_shared((BT, BT + PADA), f32)
            Xb_s = T.alloc_shared((BT, BT), "float16")
            Mb_s = T.alloc_shared((BT, BT), "float16")
            O1_s = T.alloc_shared((BT, DK), "float16")
            Xd_s = T.alloc_shared((BT, BT), "bfloat16")
            Md_s = T.alloc_shared((BT, BT), "bfloat16")
            D1_s = T.alloc_shared((BT, DK), "bfloat16")
            D2_s = T.alloc_shared((BT, DK), "bfloat16")
            sc_s = T.alloc_shared((4,), f32)
            r_s = T.alloc_shared((4, DK), f32)
            e2_s = T.alloc_shared((4, DK), f32)
            gm_s = T.alloc_shared((8, DK), f32)
            c_s = T.alloc_shared((4, DK), f32)
            Gc_s = T.alloc_shared((BT, DK + PADF), f32)
            q_f = T.alloc_fragment((BT, BT), dtype=f32)
            c2_v = T.alloc_fragment((BT,), dtype=f32)
            m1_f = T.alloc_fragment((1,), dtype=f32)
            dq_f = T.alloc_fragment((BT, DK), f32)
            dk_f = T.alloc_fragment((BT, DK), f32)
            dG_f = T.alloc_fragment((BT, DK), f32)
            yq_f = T.alloc_fragment((BT, DK), f32)
            yk_f = T.alloc_fragment((BT, DK), f32)
            z_f = T.alloc_fragment((BT, DK), f32)
            v_f = T.alloc_fragment((DK,), f32)
            u_f = T.alloc_fragment((BT,), f32)

            T.copy(q[bb, t0:t0 + BT, bh, k0:k0 + DK], q_s[:, 0:DK])
            T.copy(k[bb, t0:t0 + BT, bh, k0:k0 + DK], k_s[:, 0:DK])
            T.copy(G[bb, t0:t0 + BT, bh, k0:k0 + DK], G_s[:, 0:DK])
            T.copy(dAqk[bb, t0:t0 + BT, bh, 0:BT], X_s[:, 0:BT])
            T.copy(M[bb, t0:t0 + BT, bh, 0:BT], M_s[:, 0:BT])
            for i in T.Parallel(BT):
                b_s[i] = beta[bb, t0 + i, bh]
                dbA_s[i] = dbA[bb, t0 + i, bh]
            # power-of-two scales for the fp16 off-diagonal operands
            for j_s, j_t in T.Parallel(BT, BT):
                q_f[j_s, j_t] = X_s[j_s, j_t]
            T.reduce_absmax(q_f, c2_v, dim=1, clear=True)
            T.reduce_max(c2_v, m1_f, dim=0, clear=True)
            sc_s[0] = T.exp2(T.ceil(T.log2(T.max(m1_f[0], 1e-30))))
            sc_s[2] = T.exp2(-T.ceil(T.log2(T.max(m1_f[0], 1e-30))))
            for j_s, j_t in T.Parallel(BT, BT):
                q_f[j_s, j_t] = M_s[j_s, j_t]
            T.reduce_absmax(q_f, c2_v, dim=1, clear=True)
            T.reduce_max(c2_v, m1_f, dim=0, clear=True)
            sc_s[1] = T.exp2(T.ceil(T.log2(T.max(m1_f[0], 1e-30))))
            sc_s[3] = T.exp2(-T.ceil(T.log2(T.max(m1_f[0], 1e-30))))
            for R, kk in T.Parallel(4, DK):
                r_s[R, kk] = G_s[16 * R, kk]
                e2_s[R, kk] = G_s[16 * R + 15, kk]
            for R, kk in T.Parallel(4, DK):
                Gc_s[16 * R, kk] = 0.0
            for s_ in T.serial(1, 16):
                for R, kk in T.Parallel(4, DK):
                    Gc_s[16 * R + s_, kk] = Gc_s[16 * R + s_ - 1, kk] + T.max(
                        G_s[16 * R + s_, kk] - G_s[16 * R + s_ - 1, kk], CL)
            for S, kk in T.Parallel(8, DK):
                gm_s[S, kk] = Gc_s[8 * S, kk] if sub_blocks else 0.0
            for R, kk in T.Parallel(4, DK):
                c_s[R, kk] = G_s[16 * R + 8, kk]
            T.copy(dqg[bb, t0:t0 + BT, bh, k0:k0 + DK], dq_f)
            T.copy(dkg[bb, t0:t0 + BT, bh, k0:k0 + DK], dk_f)
            T.copy(dkd[bb, t0:t0 + BT, bh, k0:k0 + DK], yq_f)
            for i, kk in T.Parallel(BT, DK):
                dq_f[i, kk] = dq_f[i, kk] * T.exp2(G_s[i, kk]) * scale
                dk_f[i, kk] = dk_f[i, kk] * T.exp2(G_s[i, kk])
                yq_f[i, kk] = yq_f[i, kk] * T.exp2(e2_s[3, kk] - G_s[i, kk])
                dG_f[i, kk] = dq_f[i, kk] * q_s[i, kk] + (dk_f[i, kk] - yq_f[i, kk]) * k_s[i, kk]
                dk_f[i, kk] = dk_f[i, kk] + yq_f[i, kk]
                yq_f[i, kk] = yq_f[i, kk] * k_s[i, kk]
            T.reduce_sum(yq_f, v_f, dim=0, clear=True)
            for kk in T.Parallel(DK):
                gl_s[kk] = v_f[kk] + dgl[bb, c, bh, k0 + kk]
            # left off-diagonal: rows of block R against keys < 16R, reference G[16R]
            T.clear(yq_f)
            T.clear(yk_f)
            for R in T.serial(1, 4):
                for j, kk in T.Parallel(BT, DK):
                    O1_s[j, kk] = T.if_then_else(j < 16 * R, k_s[j, kk] * T.exp2(r_s[R, kk] - G_s[j, kk]), 0.0)
                for i, j in T.Parallel(BT, BT):
                    Xb_s[i, j] = T.if_then_else((i // 16 == R) and (j < 16 * R), X_s[i, j] * sc_s[2], 0.0)
                    Mb_s[i, j] = T.if_then_else((i // 16 == R) and (j < 16 * R), M_s[i, j] * sc_s[3], 0.0)
                T.gemm(Xb_s, O1_s, yq_f, clear_accum=False)
                T.gemm(Mb_s, O1_s, yk_f, clear_accum=False)
            for i, kk in T.Parallel(BT, DK):
                yq_f[i, kk] = yq_f[i, kk] * T.exp2(G_s[i, kk] - r_s[i // 16, kk]) * sc_s[0]
                yk_f[i, kk] = yk_f[i, kk] * T.exp2(G_s[i, kk] - r_s[i // 16, kk]) * sc_s[1]
                dq_f[i, kk] = dq_f[i, kk] + yq_f[i, kk] + X_s[i, i] * k_s[i, kk]
                dG_f[i, kk] = dG_f[i, kk] + yq_f[i, kk] * q_s[i, kk] + yk_f[i, kk] * b_s[i] * k_s[i, kk]
                dk_f[i, kk] = dk_f[i, kk] + yk_f[i, kk] * b_s[i] + X_s[i, i] * q_s[i, kk]
                z_f[i, kk] = yk_f[i, kk] * k_s[i, kk]
            # right off-diagonal: keys of block J against rows > block J, reference G[16J + 15]
            T.clear(yq_f)
            T.clear(yk_f)
            for J in T.serial(0, 3):
                for i, kk in T.Parallel(BT, DK):
                    O1_s[i, kk] = T.if_then_else(i >= 16 * (J + 1), q_s[i, kk] * T.exp2(G_s[i, kk] - e2_s[J, kk]), 0.0)
                for i, j in T.Parallel(BT, BT):
                    Xb_s[i, j] = T.if_then_else((j // 16 == J) and (i >= 16 * (J + 1)), X_s[i, j] * sc_s[2], 0.0)
                    Mb_s[i, j] = T.if_then_else((j // 16 == J) and (i >= 16 * (J + 1)), M_s[i, j] * sc_s[3], 0.0)
                T.gemm(Xb_s, O1_s, yq_f, transpose_A=True, clear_accum=False)
                for i, kk in T.Parallel(BT, DK):
                    O1_s[i, kk] = T.if_then_else(
                        i >= 16 * (J + 1), k_s[i, kk] * b_s[i] * T.exp2(G_s[i, kk] - e2_s[J, kk]), 0.0)
                T.gemm(Mb_s, O1_s, yk_f, transpose_A=True, clear_accum=False)
            for j, kk in T.Parallel(BT, DK):
                yq_f[j, kk] = T.if_then_else(
                    j < 48, (yq_f[j, kk] * sc_s[0] + yk_f[j, kk] * sc_s[1]) * T.exp2(e2_s[j // 16, kk] - G_s[j, kk]), 0.0)
                dk_f[j, kk] = dk_f[j, kk] + yq_f[j, kk]
                dG_f[j, kk] = dG_f[j, kk] - yq_f[j, kk] * k_s[j, kk]
            if sub_blocks:
                # rows 8..15 of each diagonal block against its keys 0..7, reference G[16R + 8] (factors <= 1)
                T.clear(yq_f)
                T.clear(yk_f)
                for j, kk in T.Parallel(BT, DK):
                    O1_s[j, kk] = T.if_then_else(j % 16 < 8, k_s[j, kk] * T.exp2(c_s[j // 16, kk] - G_s[j, kk]), 0.0)
                for i, j in T.Parallel(BT, BT):
                    Xb_s[i, j] = T.if_then_else(
                        (i // 16 == j // 16) and (i % 16 >= 8) and (j % 16 < 8), X_s[i, j] * sc_s[2], 0.0)
                    Mb_s[i, j] = T.if_then_else(
                        (i // 16 == j // 16) and (i % 16 >= 8) and (j % 16 < 8), M_s[i, j] * sc_s[3], 0.0)
                T.gemm(Xb_s, O1_s, yq_f, clear_accum=False)
                T.gemm(Mb_s, O1_s, yk_f, clear_accum=False)
                for i, kk in T.Parallel(BT, DK):
                    yq_f[i, kk] = T.if_then_else(
                        i % 16 >= 8, yq_f[i, kk] * T.exp2(G_s[i, kk] - c_s[i // 16, kk]) * sc_s[0], 0.0)
                    yk_f[i, kk] = T.if_then_else(
                        i % 16 >= 8, yk_f[i, kk] * T.exp2(G_s[i, kk] - c_s[i // 16, kk]) * sc_s[1], 0.0)
                    dq_f[i, kk] = dq_f[i, kk] + yq_f[i, kk]
                    dG_f[i, kk] = dG_f[i, kk] + yq_f[i, kk] * q_s[i, kk] + yk_f[i, kk] * b_s[i] * k_s[i, kk]
                    dk_f[i, kk] = dk_f[i, kk] + yk_f[i, kk] * b_s[i]
                    z_f[i, kk] = z_f[i, kk] + yk_f[i, kk] * k_s[i, kk]
                T.clear(yq_f)
                T.clear(yk_f)
                for i, kk in T.Parallel(BT, DK):
                    O1_s[i, kk] = T.if_then_else(i % 16 >= 8, q_s[i, kk] * T.exp2(G_s[i, kk] - c_s[i // 16, kk]), 0.0)
                T.gemm(Xb_s, O1_s, yq_f, transpose_A=True, clear_accum=False)
                for i, kk in T.Parallel(BT, DK):
                    O1_s[i, kk] = T.if_then_else(
                        i % 16 >= 8, k_s[i, kk] * b_s[i] * T.exp2(G_s[i, kk] - c_s[i // 16, kk]), 0.0)
                T.gemm(Mb_s, O1_s, yk_f, transpose_A=True, clear_accum=False)
                for j, kk in T.Parallel(BT, DK):
                    yq_f[j, kk] = T.if_then_else(
                        j % 16 < 8,
                        (yq_f[j, kk] * sc_s[0] + yk_f[j, kk] * sc_s[1]) * T.exp2(c_s[j // 16, kk] - G_s[j, kk]),
                        0.0,
                    )
                    dk_f[j, kk] = dk_f[j, kk] + yq_f[j, kk]
                    dG_f[j, kk] = dG_f[j, kk] - yq_f[j, kk] * k_s[j, kk]
            # diagonal (sub-)blocks: clamped gate referenced to the block's first row, hi/lo split of the dense operand
            for i, kk in T.Parallel(BT, DK):
                Gc_s[i, kk] = T.exp2(Gc_s[i, kk] - gm_s[i // 8, kk])
            for i, j in T.Parallel(BT, BT):
                Xd_s[i, j] = T.if_then_else((i // DB == j // DB) and (i > j), X_s[i, j], 0.0)
                Md_s[i, j] = T.if_then_else((i // DB == j // DB) and (i > j), M_s[i, j], 0.0)
            for j, kk in T.Parallel(BT, DK):
                D1_s[j, kk] = k_s[j, kk] / Gc_s[j, kk]
                D2_s[j, kk] = k_s[j, kk] / Gc_s[j, kk] - T.cast(D1_s[j, kk], f32)
            T.gemm(Xd_s, D1_s, yq_f, clear_accum=True)
            T.gemm(Xd_s, D2_s, yq_f, clear_accum=False)
            T.gemm(Md_s, D1_s, yk_f, clear_accum=True)
            T.gemm(Md_s, D2_s, yk_f, clear_accum=False)
            for i, kk in T.Parallel(BT, DK):
                yq_f[i, kk] = yq_f[i, kk] * Gc_s[i, kk]
                yk_f[i, kk] = yk_f[i, kk] * Gc_s[i, kk]
                dq_f[i, kk] = dq_f[i, kk] + yq_f[i, kk]
                dG_f[i, kk] = dG_f[i, kk] + yq_f[i, kk] * q_s[i, kk] + yk_f[i, kk] * b_s[i] * k_s[i, kk]
                dk_f[i, kk] = dk_f[i, kk] + yk_f[i, kk] * b_s[i]
                z_f[i, kk] = z_f[i, kk] + yk_f[i, kk] * k_s[i, kk]
            T.reduce_sum(z_f, u_f, dim=1, clear=True)
            for i in T.Parallel(BT):
                db[ks * batch_size + bb, t0 + i, bh] = u_f[i] + T.if_then_else(ks == 0, dbA_s[i], 0.0)
            for i, kk in T.Parallel(BT, DK):
                D1_s[i, kk] = q_s[i, kk] * Gc_s[i, kk]
                D2_s[i, kk] = q_s[i, kk] * Gc_s[i, kk] - T.cast(D1_s[i, kk], f32)
            T.gemm(Xd_s, D1_s, yq_f, transpose_A=True, clear_accum=True)
            T.gemm(Xd_s, D2_s, yq_f, transpose_A=True, clear_accum=False)
            for i, kk in T.Parallel(BT, DK):
                D1_s[i, kk] = k_s[i, kk] * b_s[i] * Gc_s[i, kk]
                D2_s[i, kk] = k_s[i, kk] * b_s[i] * Gc_s[i, kk] - T.cast(D1_s[i, kk], f32)
            T.gemm(Md_s, D1_s, yq_f, transpose_A=True, clear_accum=False)
            T.gemm(Md_s, D2_s, yq_f, transpose_A=True, clear_accum=False)
            for j, kk in T.Parallel(BT, DK):
                yq_f[j, kk] = yq_f[j, kk] / Gc_s[j, kk]
                dk_f[j, kk] = dk_f[j, kk] + yq_f[j, kk]
                dG_f[j, kk] = dG_f[j, kk] - yq_f[j, kk] * k_s[j, kk]
            T.copy(dq_f, dq[bb, t0:t0 + BT, bh, k0:k0 + DK])
            T.copy(dk_f, dk[bb, t0:t0 + BT, bh, k0:k0 + DK])
            T.copy(dG_f, Gc_s[:, 0:DK])
            T.cumsum(Gc_s, dim=0, reverse=True)
            for i, kk in T.Parallel(BT, DK):
                dg[bb, t0 + i, bh, k0 + kk] = Gc_s[i, kk] + gl_s[kk]

    return kda_fused_bwd_intra


def chunk_kda_fused_bwd_dhu(
    qg: torch.Tensor,
    kg: torch.Tensor,
    kd: torch.Tensor,
    do: torch.Tensor,
    Ainv: torch.Tensor,
    Aqk: torch.Tensor,
    egl: torch.Tensor,
    beta: torch.Tensor,
    dht: torch.Tensor | None,
    num_seqs: int,
    chunk_offsets: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """dS recurrence; returns the per-chunk state gradients ``dh``, ``dv`` and the initial-state gradient."""
    B, T, H, K = kg.shape
    V = do.shape[-1]
    NT = T // 64
    is_varlen = chunk_offsets is not None
    use_dht = dht is not None
    dht = dht if use_dht else torch.empty(num_seqs, H, K, V, dtype=torch.float32, device=kg.device)
    if not is_varlen:
        chunk_offsets = torch.empty(num_seqs + 1, dtype=torch.int32, device=kg.device)
    dh = torch.empty(B, NT, H, K, V, dtype=kg.dtype, device=kg.device)
    dv = torch.empty_like(do)
    dh0 = torch.empty(num_seqs, H, K, V, dtype=torch.float32, device=kg.device)
    kernel = _build_kda_fused_bwd_dhu_kernel(
        H, K, V, 64, kg.dtype, beta.dtype, use_dht, is_varlen,
        num_stages=2 if K <= 128 else 1,
    )
    kernel(qg, kg, kd, do, Ainv, Aqk, egl, beta, dht, chunk_offsets, dh, dv, dh0)
    return dh, dv, dh0


def chunk_kda_fused_bwd_chunk(
    q: torch.Tensor,
    k: torch.Tensor,
    G: torch.Tensor,
    kg: torch.Tensor,
    kd: torch.Tensor,
    v: torch.Tensor,
    do: torch.Tensor,
    dv: torch.Tensor,
    Ainv: torch.Tensor,
    Aqk: torch.Tensor,
    egl: torch.Tensor,
    beta: torch.Tensor,
    h: torch.Tensor,
    dh: torch.Tensor,
    scale: float,
    q_rstd: torch.Tensor | None = None,
    k_rstd: torch.Tensor | None = None,
    safe_gate: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chunk-parallel backward to ``(dq, dk, dg, db)``.

    ``dq`` / ``dk`` are w.r.t. the unnormalized inputs when ``q_rstd`` / ``k_rstd`` are given; ``dg`` is w.r.t. the
    per-token log gate (reverse chunk cumsum applied).
    """
    B, T, H, K = k.shape
    V = v.shape[-1]
    use_l2norm = q_rstd is not None
    if K == 128 and V == 128:
        dq = torch.empty(B, T, H, K, dtype=k.dtype, device=k.device)
        dk = torch.empty_like(dq)
        dg = torch.empty(B, T, H, K, dtype=torch.float32, device=k.device)
        db = torch.empty(B, T, H, dtype=torch.float32, device=k.device)
        kernel = _build_kda_fused_bwd_chunk_kernel(
            H, K, V, float(scale), k.dtype, beta.dtype, k.dtype, use_l2norm, not safe_gate)
        qr, kr = (q_rstd, k_rstd) if use_l2norm else (db, db)
        kernel(q, k, G, kg, kd, v, do, dv, Ainv, Aqk, egl, beta, h, dh, dq, dk, dg, db, qr, kr)
        return dq, dk, dg, db

    BV = 64
    f32 = dict(dtype=torch.float32, device=k.device)
    # zero-initialized: the V blocks accumulate with atomics
    dAqk = torch.zeros(B, T, H, 64, **f32)
    M = torch.zeros(B, T, H, 64, **f32)
    dqg = torch.zeros(B, T, H, K, **f32)
    dkg = torch.zeros(B, T, H, K, **f32)
    dkd = torch.zeros(B, T, H, K, **f32)
    dgl = torch.zeros_like(egl)
    dbA = torch.zeros(B, T, H, **f32)
    kernel = _build_kda_fused_bwd_inter_kernel(H, K, V, BV, float(scale), k.dtype, beta.dtype)
    kernel(kg, kd, v, do, dv, Ainv, Aqk, egl, beta, h, dh, dAqk, M, dqg, dkg, dkd, dgl, dbA)

    KS = 128
    NKS = K // KS
    dq = torch.empty(B, T, H, K, **f32)
    dk = torch.empty_like(dq)
    dg = torch.empty(B, T, H, K, **f32)
    db = torch.empty(NKS * B, T, H, **f32)
    kernel = _build_kda_fused_bwd_intra_kernel(H, K, float(scale), k.dtype, beta.dtype, "float32", not safe_gate, KS=KS)
    kernel(q, k, G, beta, M, dbA, dAqk, dqg, dkg, dkd, dgl, dq, dk, dg, db)
    db = db.view(NKS, B, T, H).sum(0)
    if use_l2norm:
        from fla.modules.norm.l2norm import l2norm_bwd
        dq = l2norm_bwd(q, q_rstd, dq)
        dk = l2norm_bwd(k, k_rstd, dk)
    return dq, dk, dg, db
