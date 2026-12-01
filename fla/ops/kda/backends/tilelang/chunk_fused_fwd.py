# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
#
# Copyright (c) 2026 Qwen Team, Alibaba Cloud

"""Warp-specialized recurrent forward of the fused TileLang KDA backend (Hopper).

Kernel structure derived from the FlashQLA Hopper GDN forward (https://github.com/QwenLM/FlashQLA, MIT License).
Per-channel KDA gates do not factor out of the intra-chunk matrices, so compared with GDN the kernel loads the
pre-gated ``qg`` / ``kg`` / ``kd``, the gated score matrix ``Aqk`` and the gated inverse ``Ainv``
(see ``chunk_fused_intra.py``) and decays the state row-wise: ``S <- diag(egl) S + kd^T Vd``.
The output product ``Aqk Vd`` uses a hi/lo bf16 split of ``Vd`` (its rounding dominated the error for nearly collinear
keys), and ``o`` is stored directly from registers to make room for it in shared memory.
Variable-length inputs are laid out with every sequence padded to whole chunks; ``chunk_offsets`` gives the first
chunk of each sequence.
"""

import tilelang
import tilelang.language as T
import torch


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True})
def _build_kda_fused_fwd_kernel(
    H,
    DK,
    DV,
    dtype,
    beta_dtype,
    use_initial_state,
    store_final_state,
    is_varlen,
    block_DV=128,
    num_stages=2,
):
    accum_dtype = "float32"
    batch_size = T.dynamic("batch_size")
    num_seqs = T.dynamic("num_seqs")
    num_tokens = T.dynamic("num_tokens")
    num_chunks = T.dynamic("num_chunks")
    block_S = 64
    NV = DV // block_DV
    NS = num_stages
    q_shape = (batch_size, num_tokens, H, DK)
    v_shape = (batch_size, num_tokens, H, DV)
    a_shape = (batch_size, num_tokens, H, block_S)
    b_shape = (batch_size, num_tokens, H)
    e_shape = (batch_size, num_chunks, H, DK)
    h_shape = (batch_size, num_chunks, H, DK, DV)
    s_shape = (num_seqs, H, DK, DV)

    @T.prim_func
    def kda_fused_fwd(
        qg: T.Tensor(q_shape, dtype=dtype),
        kg: T.Tensor(q_shape, dtype=dtype),
        kd: T.Tensor(q_shape, dtype=dtype),
        v: T.Tensor(v_shape, dtype=dtype),
        a: T.Tensor(a_shape, dtype=dtype),
        aqk: T.Tensor(a_shape, dtype=dtype),
        egl: T.Tensor(e_shape, dtype=accum_dtype),
        b: T.Tensor(b_shape, dtype=beta_dtype),
        h0: T.Tensor(s_shape, dtype=accum_dtype),
        chunk_offsets: T.Tensor([num_seqs + 1], dtype="int32"),
        o: T.Tensor(v_shape, dtype=dtype),
        h: T.Tensor(h_shape, dtype=dtype),
        ht: T.Tensor(s_shape, dtype=accum_dtype),
    ):
        with T.Kernel(NV * num_seqs * H, threads=512) as (bnhv,):
            bnh, bv = bnhv // NV, bnhv % NV
            bn, bh = bnh // H, bnh % H
            DV_start = bv * block_DV
            DV_end = (bv + 1) * block_DV

            bb = T.alloc_var("int32")
            chunk_start = T.alloc_var("int32")
            num_iters = T.alloc_var("int32")
            bb = 0 if is_varlen else bn
            chunk_start = chunk_offsets[bn] if is_varlen else 0
            num_iters = chunk_offsets[bn + 1] - chunk_offsets[bn] if is_varlen else T.ceildiv(num_tokens, block_S)

            q_shared = T.alloc_shared((NS, block_S, DK), dtype=dtype)
            k_shared = T.alloc_shared((NS, block_S, DK), dtype=dtype)
            kd_shared = T.alloc_shared((NS, block_S, DK), dtype=dtype)
            v_shared = T.alloc_shared((NS, block_S, block_DV), dtype=dtype)
            a_shared = T.alloc_shared((NS, block_S, block_S), dtype=dtype)
            p_shared = T.alloc_shared((NS, block_S, block_S), dtype=dtype)
            e_shared = T.alloc_shared((NS, DK), dtype=accum_dtype, scope="shared")
            b_shared = T.alloc_shared((NS, block_S), dtype=accum_dtype, scope="shared")

            # low part of the bf16 split of Vd for the output product (the high part is vd_shared)
            vdlo_shared = T.alloc_shared((block_S, block_DV), dtype=dtype)
            h_shared = T.alloc_shared((DK, block_DV), dtype=dtype)
            vd_shared = T.alloc_shared((block_S, block_DV), dtype=dtype)

            h_fragment = T.alloc_fragment((DK, block_DV), dtype=accum_dtype)
            o_fragment = T.alloc_fragment((block_S, block_DV), dtype=accum_dtype)
            v_fragment = T.alloc_fragment((block_S, block_DV), dtype=accum_dtype)
            u_fragment = T.alloc_fragment((block_S, block_DV), dtype=accum_dtype)

            data_is_ready = T.alloc_barrier(arrive_count=[96] * NS)
            data_is_free = T.alloc_barrier(arrive_count=[384] * NS)
            bar_0 = T.alloc_barrier(arrive_count=416)
            bar_1 = T.alloc_barrier(arrive_count=256)
            bar_3 = T.alloc_barrier(arrive_count=128)
            bar_4 = T.alloc_barrier(arrive_count=128)
            bar_5 = T.alloc_barrier(arrive_count=416)

            T.use_swizzle(10)
            tx = T.get_thread_binding()

            if tx < 128:
                # state warpgroup: S <- diag(egl) S + kd^T Vd
                T.set_max_nreg(160, 1)
                if use_initial_state:
                    T.copy(h0[bn, bh, 0:DK, DV_start:DV_end], h_fragment)
                else:
                    T.clear(h_fragment)
                for i_s in T.serial(num_iters):
                    T.barrier_wait(data_is_ready[i_s % NS], (i_s // NS) % 2)
                    T.barrier_arrive(bar_0)
                    T.barrier_wait(bar_0, i_s % 2)
                    T.copy(h_fragment, h_shared)
                    T.fence_proxy_async()
                    T.barrier_arrive(bar_1)
                    T.barrier_wait(bar_1, i_s % 2)
                    for j_k, j_v in T.Parallel(DK, block_DV):
                        h_fragment[j_k, j_v] *= e_shared[i_s % NS, j_k]
                    T.barrier_arrive(bar_5)
                    T.barrier_wait(bar_5, i_s % 2)
                    T.gemm(kd_shared[i_s % NS, :, :], vd_shared, h_fragment, transpose_A=True, clear_accum=False)
                    T.barrier_arrive(data_is_free[i_s % NS])
                if store_final_state:
                    T.copy(h_fragment, ht[bn, bh, 0:DK, DV_start:DV_end])

            elif tx < 256:
                # value warpgroup: W = V - kg S ; Vd = Ainv (diag(beta) W)
                T.set_max_nreg(128, 1)
                for i_s in T.serial(num_iters):
                    T.barrier_wait(data_is_ready[i_s % NS], (i_s // NS) % 2)
                    T.barrier_arrive(bar_0)
                    T.barrier_wait(bar_0, i_s % 2)
                    T.barrier_arrive(bar_1)
                    T.barrier_wait(bar_1, i_s % 2)
                    T.gemm(k_shared[i_s % NS, :, :], h_shared, u_fragment, clear_accum=True)
                    # beta is applied to W in fp32 rather than to Ainv: rounding beta * Ainv to bf16 costs accuracy when
                    # I + diag(beta) L is ill-conditioned (nearly collinear keys)
                    for j_s, j_v in T.Parallel(block_S, block_DV):
                        u_fragment[j_s, j_v] = (v_shared[i_s % NS, j_s, j_v] - u_fragment[j_s, j_v]) * b_shared[i_s % NS, j_s]
                    for j_s, j_v in T.Parallel(block_S, block_DV):
                        v_shared[i_s % NS, j_s, j_v] = u_fragment[j_s, j_v]
                    T.fence_proxy_async()
                    T.barrier_wait(bar_3, i_s % 2)
                    T.gemm(a_shared[i_s % NS, :, :], v_shared[i_s % NS, :, :], v_fragment, clear_accum=True)
                    for j_s, j_v in T.Parallel(block_S, block_DV):
                        vd_shared[j_s, j_v] = v_fragment[j_s, j_v]
                        vdlo_shared[j_s, j_v] = v_fragment[j_s, j_v] - T.cast(T.cast(v_fragment[j_s, j_v], dtype), accum_dtype)
                    T.fence_proxy_async()
                    T.barrier_arrive(bar_4)
                    T.barrier_arrive(bar_5)
                    T.barrier_wait(bar_5, i_s % 2)
                    T.barrier_arrive(data_is_free[i_s % NS])

            elif tx < 384:
                # output warpgroup: O = qg S + Aqk Vd
                T.set_max_nreg(128, 1)
                for i_s in T.serial(num_iters):
                    T.barrier_wait(data_is_ready[i_s % NS], (i_s // NS) % 2)
                    T.barrier_arrive(bar_0)
                    T.barrier_wait(bar_0, i_s % 2)
                    T.barrier_wait(bar_1, i_s % 2)
                    T.gemm(q_shared[i_s % NS, :, :], h_shared, o_fragment, clear_accum=True)
                    T.barrier_arrive(bar_3)
                    T.barrier_wait(bar_4, i_s % 2)
                    T.gemm(p_shared[i_s % NS, :, :], vd_shared, o_fragment, clear_accum=False)
                    T.gemm(p_shared[i_s % NS, :, :], vdlo_shared, o_fragment, clear_accum=False)
                    T.barrier_arrive(bar_5)
                    T.barrier_wait(bar_5, i_s % 2)
                    T.barrier_arrive(data_is_free[i_s % NS])
                    left = (chunk_start + i_s) * block_S
                    T.copy(o_fragment, o[bb, left:left + block_S, bh, DV_start:DV_end])

            else:
                # producer warps
                T.set_max_nreg(32, 0)
                if tx < 384 + 32:
                    for i_s in T.serial(num_iters):
                        T.barrier_wait(data_is_free[i_s % NS], (i_s // NS + 1) % 2)
                        left = (chunk_start + i_s) * block_S
                        right = left + block_S
                        T.tma_copy(qg[bb, left:right, bh, 0:DK], q_shared[i_s % NS, :, :], barrier=data_is_ready[i_s % NS])
                        T.tma_copy(kg[bb, left:right, bh, 0:DK], k_shared[i_s % NS, :, :], barrier=data_is_ready[i_s % NS])
                        T.tma_copy(kd[bb, left:right, bh, 0:DK], kd_shared[i_s % NS, :, :], barrier=data_is_ready[i_s % NS])
                        T.barrier_arrive(data_is_ready[i_s % NS])
                elif tx < 384 + 64:
                    for i_s in T.serial(num_iters):
                        T.barrier_wait(data_is_free[i_s % NS], (i_s // NS + 1) % 2)
                        left = (chunk_start + i_s) * block_S
                        right = left + block_S
                        T.tma_copy(v[bb, left:right, bh, DV_start:DV_end], v_shared[i_s % NS, :, :],
                                   barrier=data_is_ready[i_s % NS])
                        for j_s in T.Parallel(block_S):
                            b_shared[i_s % NS, j_s] = b[bb, left + j_s, bh]
                        T.barrier_arrive(data_is_ready[i_s % NS])
                elif tx < 384 + 96:
                    for i_s in T.serial(num_iters):
                        T.barrier_wait(data_is_free[i_s % NS], (i_s // NS + 1) % 2)
                        left = (chunk_start + i_s) * block_S
                        right = left + block_S
                        T.tma_copy(a[bb, left:right, bh, 0:block_S], a_shared[i_s % NS, :, :], barrier=data_is_ready[i_s % NS])
                        T.tma_copy(aqk[bb, left:right, bh, 0:block_S], p_shared[i_s % NS, :, :],
                                   barrier=data_is_ready[i_s % NS])
                        for j_k in T.Parallel(DK):
                            e_shared[i_s % NS, j_k] = egl[bb, chunk_start + i_s, bh, j_k]
                        T.barrier_arrive(data_is_ready[i_s % NS])
                else:
                    # store warp: h of the current chunk
                    for i_s in T.serial(num_iters):
                        T.barrier_arrive(bar_0)
                        T.barrier_wait(bar_0, i_s % 2)
                        T.barrier_arrive(bar_5)
                        T.barrier_wait(bar_1, i_s % 2)
                        T.copy(h_shared, h[bb, chunk_start + i_s, bh, 0:DK, DV_start:DV_end])

    return kda_fused_fwd


def chunk_kda_fused_fwd_h(
    qg: torch.Tensor,
    kg: torch.Tensor,
    kd: torch.Tensor,
    v: torch.Tensor,
    Ainv: torch.Tensor,
    Aqk: torch.Tensor,
    egl: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    chunk_offsets: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Run the chunk recurrence; returns ``o``, the per-chunk entering states ``h`` and the final state (or `None`)."""
    B, T, H, K = kg.shape
    V = v.shape[-1]
    NT = T // 64
    is_varlen = chunk_offsets is not None
    N = chunk_offsets.shape[0] - 1 if is_varlen else B
    block_DV = 128 if V <= 128 else 64
    # small grids: split V further to keep the SMs busy
    if N * H * (V // block_DV) < 92:
        block_DV = max(32, block_DV // 2)
    use_initial_state = initial_state is not None
    h0 = initial_state if use_initial_state else torch.empty(N, H, K, V, dtype=torch.float32, device=kg.device)
    if not is_varlen:
        chunk_offsets = torch.empty(N + 1, dtype=torch.int32, device=kg.device)
    o = torch.empty_like(v)
    h = torch.empty(B, NT, H, K, V, dtype=kg.dtype, device=kg.device)
    ht = torch.empty(N, H, K, V, dtype=torch.float32, device=kg.device)
    kernel = _build_kda_fused_fwd_kernel(
        H, K, V, kg.dtype, beta.dtype, use_initial_state, output_final_state, is_varlen,
        block_DV=block_DV,
        num_stages=2 if K <= 128 else 1,
    )
    kernel(qg, kg, kd, v, Ainv, Aqk, egl, beta, h0, chunk_offsets, o, h, ht)
    return o, h, (ht if output_final_state else None)
