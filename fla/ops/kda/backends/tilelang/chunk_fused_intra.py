# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Intra-chunk forward of the fused TileLang KDA backend (Triton).

Per 64-token chunk this produces the chunk-local log2 gate cumsum ``G``, the pre-gated operands of the recurrence
``qg = scale * q * 2^G``, ``kg = k * 2^G``, ``kd = k * 2^(G_last - G)``, the chunk decay ``egl = 2^G_last``,
the gated score matrix ``Aqk`` (scaled, lower-triangular) and ``Ainv = (I + diag(beta) L)^-1``,
``L_ij = sum_c k_ic k_jc 2^(G_ic - G_jc)`` (strictly lower).
Off-diagonal 16x16 blocks use a block boundary as gate reference, so every factor is at most 1. Diagonal blocks are
referenced to their first row on a cumsum of clamped per-token steps: with ``safe_gate`` (gates >= -5) as one 16x16
product (clamp ``SAFE_GATE_CLAMP_LOG2``, never active), otherwise as 8x8 sub-blocks (clamp ``GATE_CLAMP_LOG2``) plus
rows 8..15 against keys 0..7 referenced to row 8 (exact); see ``chunk_fused.py``. Every reference precedes the rows it
scales, so outputs never depend on later tokens. The block merge of the solve runs in
IEEE fp32 (as ``solve_tril`` by default), which keeps nearly collinear keys accurate.
"""

import torch
import triton
import triton.language as tl

from fla.ops.utils.constant import RCP_LN2

# per-token log2 step clamps of the diagonal blocks: the factored exponentials span at most 7 steps of -10 nats
# (8x8 sub-blocks, any gate) or 15 steps of -5.3 nats (16x16 blocks, gates >= -5 as for safe_gate), below 2^115.
GATE_CLAMP_LOG2 = -10.0 * RCP_LN2
SAFE_GATE_CLAMP_LOG2 = -5.3 * RCP_LN2


@triton.jit(do_not_specialize=['T'])
def chunk_kda_fused_fwd_prepare_kernel(
    q,
    k,
    g,
    G,
    qg,
    kg,
    kd,
    egl,
    qn,
    kn,
    q_rstd,
    k_rstd,
    scale,
    T,
    NT,
    H: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
    USE_L2NORM: tl.constexpr,
):
    i_t, i_k, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64), tl.program_id(2).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    o_t = tl.arange(0, 64)
    o_k = i_k * BK + tl.arange(0, BK)
    p = (i_b * T * H + i_h) * K + (i_t * 64 + o_t)[:, None] * (H * K) + o_k[None, :]
    b_G = tl.cumsum(tl.load(g + p).to(tl.float32) * 1.4426950408889634, 0)
    b_gl = tl.sum(tl.where((o_t == 63)[:, None], b_G, 0.), 0)
    b_e = tl.exp2(b_G)
    b_q = tl.load(q + p).to(tl.float32)
    b_k = tl.load(k + p).to(tl.float32)
    if USE_L2NORM:
        # same convention as fla.modules.norm.l2norm.l2norm_fwd (eps 1e-6, output in the input dtype)
        b_rq = 1.0 / tl.sqrt(tl.sum(b_q * b_q, 1) + 1e-6)
        b_rk = 1.0 / tl.sqrt(tl.sum(b_k * b_k, 1) + 1e-6)
        b_q = (b_q * b_rq[:, None]).to(qn.dtype.element_ty)
        b_k = (b_k * b_rk[:, None]).to(kn.dtype.element_ty)
        tl.store(qn + p, b_q)
        tl.store(kn + p, b_k)
        p_r = (i_b * T + i_t * 64 + o_t) * H + i_h
        tl.store(q_rstd + p_r, b_rq)
        tl.store(k_rstd + p_r, b_rk)
        b_q = b_q.to(tl.float32)
        b_k = b_k.to(tl.float32)
    tl.store(G + p, b_G)
    tl.store(qg + p, (b_q * b_e * scale).to(qg.dtype.element_ty))
    tl.store(kg + p, (b_k * b_e).to(kg.dtype.element_ty))
    tl.store(kd + p, (b_k * tl.exp2(b_gl[None, :] - b_G)).to(kd.dtype.element_ty))
    tl.store(egl + ((i_b * NT + i_t) * H + i_h) * K + o_k, tl.exp2(b_gl))


@triton.jit(do_not_specialize=['T'])
def chunk_kda_fused_fwd_diag_kernel(
    q,
    k,
    G,
    beta,
    Aqk,
    L,
    scale,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
    GATE_CLAMP: tl.constexpr,
    SUB_BLOCKS: tl.constexpr,
):
    i_tr, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_t, i_r = i_tr // 4, i_tr % 4
    i_b, i_h = i_bh // H, i_bh % H
    o_i = tl.arange(0, 16)
    t_r = i_t * 64 + 16 * i_r
    p_row = (i_b * T * H + i_h) * K
    b_aq = tl.zeros([16, 16], dtype=tl.float32)
    b_ak = tl.zeros([16, 16], dtype=tl.float32)
    b_cq = tl.zeros([16, 16], dtype=tl.float32)
    b_ck = tl.zeros([16, 16], dtype=tl.float32)
    for i_k in tl.static_range(K // BK):
        o_k = i_k * BK + tl.arange(0, BK)
        p = p_row + (t_r + o_i)[:, None] * (H * K) + o_k[None, :]
        b_q = tl.load(q + p).to(tl.float32)
        b_k = tl.load(k + p).to(tl.float32)
        b_G = tl.load(G + p)
        b_Gp = tl.load(G + p - H * K, mask=(o_i > 0)[:, None], other=0.)
        if SUB_BLOCKS:
            # 8x8 diagonal sub-blocks referenced to their first row on the clamped within-block cumsum
            b_Gc = tl.cumsum(tl.where((o_i > 0)[:, None], tl.maximum(b_G - b_Gp, GATE_CLAMP), 0.), 0)
            b_ref = tl.where((o_i >= 8)[:, None], tl.sum(tl.where((o_i == 8)[:, None], b_Gc, 0.), 0)[None, :], 0.)
            b_elo = tl.exp2(b_Gc - b_ref)
            b_kh = tl.trans(b_k * tl.exp2(b_ref - b_Gc))
            b_aq = tl.dot(b_q * b_elo, b_kh, b_aq, input_precision="tf32x3")
            b_ak = tl.dot(b_k * b_elo, b_kh, b_ak, input_precision="tf32x3")
            # rows 8..15 against keys 0..7, referenced to row 8 without clamp (all factors <= 1)
            b_g8 = tl.sum(tl.where((o_i == 8)[:, None], b_G, 0.), 0)
            b_fr = tl.where((o_i >= 8)[:, None], tl.exp2(b_G - b_g8[None, :]), 0.)
            b_kt = tl.trans(tl.where((o_i < 8)[:, None], b_k * tl.exp2(b_g8[None, :] - b_G), 0.))
            b_cq = tl.dot(b_q * b_fr, b_kt, b_cq, input_precision="tf32x3")
            b_ck = tl.dot(b_k * b_fr, b_kt, b_ck, input_precision="tf32x3")
        else:
            # whole 16x16 block referenced to its first row on the clamped within-block cumsum
            b_Gc = tl.cumsum(tl.where((o_i > 0)[:, None], tl.maximum(b_G - b_Gp, GATE_CLAMP), 0.), 0)
            b_elo = tl.exp2(b_Gc)
            b_kh = tl.trans(b_k * tl.exp2(-b_Gc))
            b_aq = tl.dot(b_q * b_elo, b_kh, b_aq, input_precision="tf32x3")
            b_ak = tl.dot(b_k * b_elo, b_kh, b_ak, input_precision="tf32x3")
    if SUB_BLOCKS:
        m_sub = (o_i[:, None] // 8) == (o_i[None, :] // 8)
        b_aq = tl.where(m_sub, b_aq, b_cq)
        b_ak = tl.where(m_sub, b_ak, b_ck)
    b_b = tl.load(beta + (i_b * T + t_r + o_i) * H + i_h).to(tl.float32)
    p_a = (i_b * T * H + i_h) * 64 + (t_r + o_i)[:, None] * (H * 64) + (16 * i_r + o_i)[None, :]
    tl.store(Aqk + p_a, tl.where(o_i[:, None] >= o_i[None, :], b_aq * scale, 0.).to(Aqk.dtype.element_ty))
    tl.store(L + p_a, tl.where(o_i[:, None] > o_i[None, :], b_ak * b_b[:, None], 0.))
    b_z = tl.zeros([16, 16], dtype=Aqk.dtype.element_ty)
    for i_j in range(i_r + 1, 4):
        tl.store(Aqk + p_a + 16 * (i_j - i_r), b_z)


@triton.jit
def _offdiag_dot(b_q, b_k, b_G, b_kt, b_ref, b_aq, b_ak):
    b_f = tl.exp2(b_G - b_ref[None, :])
    b_aq = tl.dot(b_q * b_f, b_kt, b_aq, input_precision="tf32")
    b_ak = tl.dot(b_k * b_f, b_kt, b_ak, input_precision="tf32")
    return b_aq, b_ak


@triton.jit(do_not_specialize=['T'])
def chunk_kda_fused_fwd_offdiag_kernel(
    q,
    k,
    G,
    beta,
    Aqk,
    L,
    scale,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    t0 = i_t * 64
    o_i = tl.arange(0, 16)
    p_row = (i_b * T * H + i_h) * K
    b_z = tl.zeros([16, 16], dtype=tl.float32)
    q10, q20, q21, q30, q31, q32 = b_z, b_z, b_z, b_z, b_z, b_z
    k10, k20, k21, k30, k31, k32 = b_z, b_z, b_z, b_z, b_z, b_z
    for i_k in tl.static_range(K // BK):
        o_k = i_k * BK + tl.arange(0, BK)
        p0 = p_row + (t0 + o_i)[:, None] * (H * K) + o_k[None, :]
        p1 = p0 + 16 * H * K
        p2 = p0 + 32 * H * K
        p3 = p0 + 48 * H * K
        # key-block references G[16J + 15]
        b_r0 = tl.load(G + p_row + (t0 + 15) * H * K + o_k)
        b_r1 = tl.load(G + p_row + (t0 + 31) * H * K + o_k)
        b_r2 = tl.load(G + p_row + (t0 + 47) * H * K + o_k)
        b_kt0 = tl.trans(tl.load(k + p0).to(tl.float32) * tl.exp2(b_r0[None, :] - tl.load(G + p0)))
        b_kt1 = tl.trans(tl.load(k + p1).to(tl.float32) * tl.exp2(b_r1[None, :] - tl.load(G + p1)))
        b_kt2 = tl.trans(tl.load(k + p2).to(tl.float32) * tl.exp2(b_r2[None, :] - tl.load(G + p2)))
        b_q1, b_k1, b_G1 = tl.load(q + p1).to(tl.float32), tl.load(k + p1).to(tl.float32), tl.load(G + p1)
        q10, k10 = _offdiag_dot(b_q1, b_k1, b_G1, b_kt0, b_r0, q10, k10)
        b_q2, b_k2, b_G2 = tl.load(q + p2).to(tl.float32), tl.load(k + p2).to(tl.float32), tl.load(G + p2)
        q20, k20 = _offdiag_dot(b_q2, b_k2, b_G2, b_kt0, b_r0, q20, k20)
        q21, k21 = _offdiag_dot(b_q2, b_k2, b_G2, b_kt1, b_r1, q21, k21)
        b_q3, b_k3, b_G3 = tl.load(q + p3).to(tl.float32), tl.load(k + p3).to(tl.float32), tl.load(G + p3)
        q30, k30 = _offdiag_dot(b_q3, b_k3, b_G3, b_kt0, b_r0, q30, k30)
        q31, k31 = _offdiag_dot(b_q3, b_k3, b_G3, b_kt1, b_r1, q31, k31)
        q32, k32 = _offdiag_dot(b_q3, b_k3, b_G3, b_kt2, b_r2, q32, k32)
    p_a = (i_b * T * H + i_h) * 64 + (t0 + o_i)[:, None] * (H * 64) + o_i[None, :]
    p_b = beta + (i_b * T + t0 + o_i) * H + i_h
    b_b1 = tl.load(p_b + 16 * H).to(tl.float32)[:, None]
    b_b2 = tl.load(p_b + 32 * H).to(tl.float32)[:, None]
    b_b3 = tl.load(p_b + 48 * H).to(tl.float32)[:, None]
    dtype = Aqk.dtype.element_ty
    tl.store(Aqk + p_a + 16 * H * 64, (q10 * scale).to(dtype))
    tl.store(Aqk + p_a + 32 * H * 64, (q20 * scale).to(dtype))
    tl.store(Aqk + p_a + 32 * H * 64 + 16, (q21 * scale).to(dtype))
    tl.store(Aqk + p_a + 48 * H * 64, (q30 * scale).to(dtype))
    tl.store(Aqk + p_a + 48 * H * 64 + 16, (q31 * scale).to(dtype))
    tl.store(Aqk + p_a + 48 * H * 64 + 32, (q32 * scale).to(dtype))
    tl.store(L + p_a + 16 * H * 64, k10 * b_b1)
    tl.store(L + p_a + 32 * H * 64, k20 * b_b2)
    tl.store(L + p_a + 32 * H * 64 + 16, k21 * b_b2)
    tl.store(L + p_a + 48 * H * 64, k30 * b_b3)
    tl.store(L + p_a + 48 * H * 64 + 16, k31 * b_b3)
    tl.store(L + p_a + 48 * H * 64 + 32, k32 * b_b3)


@triton.jit
def _solve_diag(p_L, o_i, HA: tl.constexpr):
    # (I + Ld)^-1 of a strictly lower 16x16 block by forward substitution
    m_lt = o_i[:, None] > o_i[None, :]
    b_n = -tl.where(m_lt, tl.load(p_L + o_i[:, None] * HA + o_i[None, :]), 0.)
    b_a = b_n
    for i in range(2, 16):
        b_row = tl.sum(tl.where((o_i == i)[:, None], b_n, 0.), 0)
        b_row += tl.sum(b_row[:, None] * b_a, 0)
        b_a = tl.where((o_i == i)[:, None], b_row[None, :], b_a)
    return b_a + (o_i[:, None] == o_i[None, :]).to(tl.float32)


@triton.jit(do_not_specialize=['T'])
def chunk_kda_fused_fwd_solve_kernel(
    L,
    Ainv,
    T,
    H: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    HA: tl.constexpr = H * 64
    o_i = tl.arange(0, 16)
    p_r = (i_b * T * H + i_h) * 64 + (i_t * 64) * HA
    p_a = p_r + o_i[:, None] * HA + o_i[None, :]
    A00 = _solve_diag(L + p_r, o_i, HA)
    A11 = _solve_diag(L + p_r + 16 * HA + 16, o_i, HA)
    A22 = _solve_diag(L + p_r + 32 * HA + 32, o_i, HA)
    A33 = _solve_diag(L + p_r + 48 * HA + 48, o_i, HA)
    L10 = tl.load(L + p_a + 16 * HA)
    L20 = tl.load(L + p_a + 32 * HA)
    L21 = tl.load(L + p_a + 32 * HA + 16)
    L30 = tl.load(L + p_a + 48 * HA)
    L31 = tl.load(L + p_a + 48 * HA + 16)
    L32 = tl.load(L + p_a + 48 * HA + 32)
    A10 = -tl.dot(tl.dot(A11, L10, input_precision="ieee"), A00, input_precision="ieee")
    A21 = -tl.dot(tl.dot(A22, L21, input_precision="ieee"), A11, input_precision="ieee")
    A20 = -tl.dot(A22, tl.dot(L20, A00, input_precision="ieee") + tl.dot(L21, A10, input_precision="ieee"),
                  input_precision="ieee")
    A32 = -tl.dot(tl.dot(A33, L32, input_precision="ieee"), A22, input_precision="ieee")
    A31 = -tl.dot(A33, tl.dot(L31, A11, input_precision="ieee") + tl.dot(L32, A21, input_precision="ieee"),
                  input_precision="ieee")
    A30 = -tl.dot(
        A33,
        tl.dot(L30, A00, input_precision="ieee") + tl.dot(L31, A10, input_precision="ieee")
        + tl.dot(L32, A20, input_precision="ieee"),
        input_precision="ieee",
    )
    dtype = Ainv.dtype.element_ty
    b_z = tl.zeros([16, 16], dtype=dtype)
    tl.store(Ainv + p_a, A00.to(dtype))
    tl.store(Ainv + p_a + 16, b_z)
    tl.store(Ainv + p_a + 32, b_z)
    tl.store(Ainv + p_a + 48, b_z)
    tl.store(Ainv + p_a + 16 * HA, A10.to(dtype))
    tl.store(Ainv + p_a + 16 * HA + 16, A11.to(dtype))
    tl.store(Ainv + p_a + 16 * HA + 32, b_z)
    tl.store(Ainv + p_a + 16 * HA + 48, b_z)
    tl.store(Ainv + p_a + 32 * HA, A20.to(dtype))
    tl.store(Ainv + p_a + 32 * HA + 16, A21.to(dtype))
    tl.store(Ainv + p_a + 32 * HA + 32, A22.to(dtype))
    tl.store(Ainv + p_a + 32 * HA + 48, b_z)
    tl.store(Ainv + p_a + 48 * HA, A30.to(dtype))
    tl.store(Ainv + p_a + 48 * HA + 16, A31.to(dtype))
    tl.store(Ainv + p_a + 48 * HA + 32, A32.to(dtype))
    tl.store(Ainv + p_a + 48 * HA + 48, A33.to(dtype))


def chunk_kda_fused_fwd_intra(
    q: torch.Tensor,
    k: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    use_qk_l2norm_in_kernel: bool = False,
    safe_gate: bool = False,
):
    """Chunk-local forward quantities for the fused KDA recurrence; ``T`` must be a multiple of 64.

    Returns ``(G, Aqk, Ainv, qg, kg, kd, egl, q, k, q_rstd, k_rstd)``.
    With ``use_qk_l2norm_in_kernel`` the returned ``q`` / ``k`` are L2-normalized and ``q_rstd`` / ``k_rstd`` hold the
    reciprocal norms; otherwise the inputs are returned and the norms are ``None``.
    """
    B, T, H, K = k.shape
    BT = 64
    assert T % BT == 0, f"T must be a multiple of {BT}, got {T}"
    assert K in (128, 256), f"K must be 128 or 256, got {K}"
    NT = T // BT
    G = torch.empty(B, T, H, K, dtype=torch.float32, device=k.device)
    Aqk = torch.empty(B, T, H, BT, dtype=k.dtype, device=k.device)
    L = torch.empty(B, T, H, BT, dtype=torch.float32, device=k.device)
    Ainv = torch.empty(B, T, H, BT, dtype=k.dtype, device=k.device)
    qg, kg, kd = torch.empty_like(q), torch.empty_like(k), torch.empty_like(k)
    egl = torch.empty(B, NT, H, K, dtype=torch.float32, device=k.device)
    q_rstd, k_rstd = None, None
    if use_qk_l2norm_in_kernel:
        qn, kn = torch.empty_like(q), torch.empty_like(k)
        q_rstd = torch.empty(B, T, H, dtype=torch.float32, device=k.device)
        k_rstd = torch.empty_like(q_rstd)
        chunk_kda_fused_fwd_prepare_kernel[(NT, 1, B * H)](
            q, k, g, G, qg, kg, kd, egl, qn, kn, q_rstd, k_rstd, scale, T, NT,
            H=H,
            K=K,
            BK=K,
            USE_L2NORM=True,
            num_warps=8,
        )
        q, k = qn, kn
    else:
        BK = 32
        chunk_kda_fused_fwd_prepare_kernel[(NT, K // BK, B * H)](
            q, k, g, G, qg, kg, kd, egl, q, k, G, G, scale, T, NT,
            H=H,
            K=K,
            BK=BK,
            USE_L2NORM=False,
            num_warps=4,
        )
    # num_warps=1: with more warps Triton replicates the 16x16 dot operands per warp and spills
    chunk_kda_fused_fwd_diag_kernel[(NT * 4, B * H)](
        q, k, G, beta, Aqk, L, scale, T,
        H=H,
        K=K,
        BK=64,
        GATE_CLAMP=SAFE_GATE_CLAMP_LOG2 if safe_gate else GATE_CLAMP_LOG2,
        SUB_BLOCKS=not safe_gate,
        num_warps=1,
    )
    chunk_kda_fused_fwd_offdiag_kernel[(NT, B * H)](
        q, k, G, beta, Aqk, L, scale, T,
        H=H,
        K=K,
        BK=32,
        num_warps=1,
    )
    chunk_kda_fused_fwd_solve_kernel[(NT, B * H)](L, Ainv, T, H=H, num_warps=1)
    return G, Aqk, Ainv, qg, kg, kd, egl, q, k, q_rstd, k_rstd
