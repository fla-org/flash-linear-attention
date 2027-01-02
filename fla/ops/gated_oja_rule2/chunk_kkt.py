# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
import triton
import triton.language as tl

from fla.ops.utils import prepare_chunk_indices
from fla.ops.utils.cache import fla_cache_autotune
from fla.ops.utils.op import exp
from fla.utils import autotune_cache_kwargs, check_shared_mem


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [2, 4, 8]
        for num_stages in [1, 2, 3]
    ],
    key=['H', 'K', 'BT', 'BK', 'IS_VARLEN'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_oja2_fwd_kernel_kkt(
    k,
    g,
    b,
    A,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    NC: tl.constexpr,
    SINGLE_K: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t, i_i, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64), tl.program_id(2).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int64), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    row_start = i_t * BT + i_i * BC
    if row_start >= T:
        return

    k += (bos * H + i_h) * K
    g += (bos * H + i_h) * K
    b += (bos * H + i_h) * K
    A += (bos * H + i_h) * BT

    o_c = tl.arange(0, BC).to(tl.int64)
    o_k = tl.arange(0, BK).to(tl.int64)
    o_r = row_start + o_c
    m_r = o_r < T
    m_k = o_k < K
    m_rk = m_r[:, None] & m_k[None, :]
    p_k = k + o_r[:, None] * (H * K) + o_k[None, :]
    p_g = g + o_r[:, None] * (H * K) + o_k[None, :]
    p_b = b + o_r[:, None] * (H * K) + o_k[None, :]

    b_g = tl.load(p_g, mask=m_rk, other=0.0)
    b_k = (tl.load(p_b, mask=m_rk, other=0.0) * tl.load(p_k, mask=m_rk, other=0.0)).to(k.dtype.element_ty)

    # Strictly lower off-diagonal blocks [i_i, 0..i_i-1]
    for i_j in range(0, i_i):
        o_j = i_t * BT + i_j * BC + o_c
        m_j = o_j < T
        m_jk = m_k[:, None] & m_j[None, :]
        p_kt = k + o_k[:, None] + o_j[None, :] * (H * K)
        p_gk = g + o_k[:, None] + o_j[None, :] * (H * K)
        o_Aj = i_j * BC + o_c
        m_Aj = m_r[:, None] & (o_Aj[None, :] < BT)
        p_A = A + o_r[:, None] * (H * BT) + o_Aj[None, :]
        if SINGLE_K:
            b_gn = tl.load(g + row_start * (H * K) + o_k, mask=m_k, other=0.0)
            b_kt = tl.load(p_kt, mask=m_jk, other=0.0) * exp(b_gn[:, None] - tl.load(p_gk, mask=m_jk, other=0.0))
            b_A = tl.dot(b_k * exp(b_g - b_gn[None, :]), b_kt)
            tl.store(p_A, b_A.to(A.dtype.element_ty), mask=m_Aj)
        else:
            b_A = tl.zeros([BC, BC], dtype=tl.float32)
            for i_k in range(tl.cdiv(K, BK)):
                ok = i_k * BK + o_k
                mk = ok < K
                m_rk_i = m_r[:, None] & mk[None, :]
                m_jk_i = mk[:, None] & m_j[None, :]
                b_gn = tl.load(g + row_start * (H * K) + ok, mask=mk, other=0.0)
                b_gi = tl.load(g + o_r[:, None] * (H * K) + ok[None, :], mask=m_rk_i, other=0.0)
                b_bi = tl.load(b + o_r[:, None] * (H * K) + ok[None, :], mask=m_rk_i, other=0.0)
                b_ki = (
                    b_bi * tl.load(k + o_r[:, None] * (H * K) + ok[None, :], mask=m_rk_i, other=0.0)
                ).to(k.dtype.element_ty)
                b_kt = tl.load(k + ok[:, None] + o_j[None, :] * (H * K), mask=m_jk_i, other=0.0) * exp(
                    b_gn[:, None] - tl.load(g + ok[:, None] + o_j[None, :] * (H * K), mask=m_jk_i, other=0.0)
                )
                b_A = tl.dot(b_ki * exp(b_gi - b_gn[None, :]), b_kt, b_A)
            tl.store(p_A, b_A.to(A.dtype.element_ty), mask=m_Aj)

    # Diagonal block [i_i, i_i]: reuse b_k and b_g already in registers when SINGLE_K
    p_kj = k + row_start * (H * K) + o_k
    p_gj = g + row_start * (H * K) + o_k
    if SINGLE_K:
        b_A_diag = tl.zeros([BC, BC], dtype=tl.float32)
        b_kf = b_k.to(tl.float32)
        for j in range(0, min(BC, T - row_start)):
            b_kj = tl.load(p_kj, mask=m_k, other=0.0).to(tl.float32)
            b_gj = tl.load(p_gj, mask=m_k, other=0.0).to(tl.float32)
            m_gt = (o_c > j) & m_r
            b_Aj = tl.where(
                m_gt,
                tl.sum(b_kf * b_kj[None, :] * exp(tl.where(m_gt[:, None], b_g - b_gj[None, :], 0.0)), 1),
                0.0,
            )
            b_A_diag = tl.where(o_c[None, :] == j, b_Aj[:, None], b_A_diag)
            p_kj += H * K
            p_gj += H * K
    else:
        b_A_diag = tl.zeros([BC, BC], dtype=tl.float32)
        for i_k in range(tl.cdiv(K, BK)):
            ok = i_k * BK + o_k
            mk = ok < K
            m_rk_i = m_r[:, None] & mk[None, :]
            b_gi = tl.load(g + o_r[:, None] * (H * K) + ok[None, :], mask=m_rk_i, other=0.0)
            b_bi = tl.load(b + o_r[:, None] * (H * K) + ok[None, :], mask=m_rk_i, other=0.0)
            b_ki = (b_bi * tl.load(k + o_r[:, None] * (H * K) + ok[None, :], mask=m_rk_i, other=0.0)).to(tl.float32)
            pkj = k + row_start * (H * K) + ok
            pgj = g + row_start * (H * K) + ok
            for j in range(0, min(BC, T - row_start)):
                b_kj = tl.load(pkj, mask=mk, other=0.0).to(tl.float32)
                b_gj = tl.load(pgj, mask=mk, other=0.0).to(tl.float32)
                m_gt = (o_c > j) & m_r
                b_Aj = tl.where(
                    m_gt,
                    tl.sum(b_ki * b_kj[None, :] * exp(tl.where(m_gt[:, None], b_gi - b_gj[None, :], 0.0)), 1),
                    0.0,
                )
                b_A_diag = tl.where(o_c[None, :] == j, b_A_diag + b_Aj[:, None], b_A_diag)
                pkj += H * K
                pgj += H * K

    o_Ad = i_i * BC + o_c
    p_Ad = A + o_r[:, None] * (H * BT) + o_Ad[None, :]
    tl.store(p_Ad, b_A_diag.to(A.dtype.element_ty), mask=m_r[:, None] & (o_Ad[None, :] < BT))

    # Zero strictly upper blocks so callers receive an exact lower-triangular A without torch.zeros
    b_zero = tl.zeros([BC, BC], dtype=A.dtype.element_ty)
    for i_j in range(i_i + 1, NC):
        o_Aj = i_j * BC + o_c
        p_Az = A + o_r[:, None] * (H * BT) + o_Aj[None, :]
        tl.store(p_Az, b_zero, mask=m_r[:, None] & (o_Aj[None, :] < BT))


def _prune_bwd_kkt_configs(configs, named_args, **kwargs):
    args = {**named_args, **kwargs}
    K = args['K']
    if K > 64:
        pruned = [c for c in configs if c.kwargs['BK'] == 64]
    else:
        target_bk = max(16, triton.next_power_of_2(K))
        pruned = [c for c in configs if c.kwargs['BK'] == target_bk]
    return pruned if pruned else [configs[0]]


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({'BK': BK}, num_warps=num_warps, num_stages=num_stages)
        for BK in [16, 32, 64]
        for num_warps in [2, 4]
        for num_stages in [2, 3, 4]
    ],
    key=['H', 'K', 'BT', 'BC', 'IS_VARLEN'],
    prune_configs_by={'early_config_prune': _prune_bwd_kkt_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['B', 'T'])
def chunk_oja2_bwd_kernel_kkt(
    k,
    g,
    b,
    dA,
    dk,
    dg,
    db,
    cu_seqlens,
    chunk_indices,
    B,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    NC: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    NK = tl.cdiv(K, BK)
    i_k, i_c, i_bh = tl.program_id(0).to(tl.int64) % NK, tl.program_id(0).to(tl.int64) // NK, tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    i_t, i_i = i_c // NC, i_c % NC

    all = B.to(tl.int64) * T
    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int64), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    else:
        bos, eos = i_b * T, i_b * T + T
    T = eos - bos
    row_start = i_t * BT + i_i * BC
    if row_start >= T:
        return

    o_k = i_k * BK + tl.arange(0, BK).to(tl.int64)
    m_k = o_k < K

    k += (bos * H + i_h) * K
    g += (bos * H + i_h) * K
    b += (bos * H + i_h) * K

    dA += (bos * H + i_h) * BT
    dk += (bos * H + i_h) * K
    dg += (bos * H + i_h) * K
    if NK == 1 and K == BK:
        db += (bos * H + i_h) * K
    else:
        # db is laid out as [NK, B, T, H, BK]: one BK-wide slice per K block
        db += ((i_k * all + bos) * H + i_h) * BK

    o_i = tl.arange(0, BC).to(tl.int64)
    o_r = row_start + o_i
    m_r = o_r < T
    m_rk = m_r[:, None] & m_k[None, :]
    p_g = g + o_r[:, None] * (H * K) + o_k[None, :]
    p_b = b + o_r[:, None] * (H * K) + o_k[None, :]
    p_k_row = k + o_r[:, None] * (H * K) + o_k[None, :]

    # [BC, BK]
    b_g = tl.load(p_g, mask=m_rk, other=0.0)
    b_dk = tl.zeros([BC, BK], dtype=tl.float32)
    b_b = tl.load(p_b, mask=m_rk, other=0.0)
    if i_i > 0:
        p_gn = g + row_start * (H * K) + o_k
        b_gn = tl.load(p_gn, mask=m_k, other=0.0)
        b_g_row = exp(b_g - b_gn[None, :])
        for i_j in range(0, i_i):
            o_j = i_t * BT + i_j * BC + o_i
            m_jk = (o_j[:, None] < T) & m_k[None, :]
            o_dAj = i_j * BC + o_i
            p_k = k + o_j[:, None] * (H * K) + o_k[None, :]
            p_gk = g + o_j[:, None] * (H * K) + o_k[None, :]
            p_dA = dA + o_r[:, None] * (H * BT) + o_dAj[None, :]
            b_k = tl.load(p_k, mask=m_jk, other=0.0)
            b_gk = tl.load(p_gk, mask=m_jk, other=0.0)
            b_kg = b_k * exp(b_gn[None, :] - b_gk)
            b_dA = tl.load(p_dA, mask=m_r[:, None] & (o_dAj[None, :] < BT), other=0.0)
            b_dk += tl.dot(b_dA, b_kg.to(b_dA.dtype)) * b_g_row

    o_dA = o_r * (H * BT) + i_i * BC
    p_kj = k + row_start * (H * K) + o_k
    p_gkj = g + row_start * (H * K) + o_k
    b_k = tl.load(p_k_row, mask=m_rk, other=0.0)
    for j in range(0, min(BC, T - row_start)):
        b_dAj = tl.load(dA + o_dA + j, mask=m_r, other=0.0)
        b_kj = tl.load(p_kj, mask=m_k, other=0.0).to(tl.float32)
        b_gkj = tl.load(p_gkj, mask=m_k, other=0.0).to(tl.float32)
        m_i = o_i[:, None] >= j
        b_dk += tl.where(m_i, b_dAj[:, None] * b_kj[None, :] * exp(b_g - b_gkj[None, :]), 0.0)
        p_kj += H * K
        p_gkj += H * K

    # the erase gate only touches the row side, so its gradient is the pre-gate dk times k
    b_db = b_dk * b_k
    b_dk *= b_b
    if NK == 1 and K == BK:
        p_db = db + o_r[:, None] * (H * K) + o_k[None, :]
        tl.store(p_db, b_db.to(p_db.dtype.element_ty), mask=m_rk)
    else:
        p_db = db + o_r[:, None] * (H * BK) + tl.arange(0, BK).to(tl.int64)[None, :]
        tl.store(p_db, b_db.to(p_db.dtype.element_ty), mask=m_r[:, None])

    tl.debug_barrier()
    b_dkt = tl.zeros([BC, BK], dtype=tl.float32)

    NC_eff = min(NC, tl.cdiv(T - i_t * BT, BC))
    if i_i < NC_eff - 1:
        p_gn = g + (min(row_start + BC, T) - 1) * (H * K) + o_k
        b_gn = tl.load(p_gn, mask=m_k, other=0.0)
        b_g_col = exp(b_gn[None, :] - b_g)
        for i_j in range(i_i + 1, NC_eff):
            o_j = i_t * BT + i_j * BC + o_i
            m_j = o_j < T
            m_jk = m_j[:, None] & m_k[None, :]
            o_dAi = i_i * BC + o_i
            p_k = k + o_j[:, None] * (H * K) + o_k[None, :]
            p_gk = g + o_j[:, None] * (H * K) + o_k[None, :]
            p_bj = b + o_j[:, None] * (H * K) + o_k[None, :]
            p_dA = dA + o_dAi[:, None] + o_j[None, :] * (H * BT)

            b_bj = tl.load(p_bj, mask=m_jk, other=0.0)
            b_kb = tl.load(p_k, mask=m_jk, other=0.0).to(tl.float32) * b_bj
            b_gk = tl.load(p_gk, mask=m_jk, other=0.0)
            b_kbg = b_kb * tl.where(m_j[:, None], exp(b_gk - b_gn[None, :]), 0.0)
            b_dA = tl.load(p_dA, mask=(o_dAi[:, None] < BT) & m_j[None, :], other=0.0)
            # fp32 operands are required here to keep precision
            b_dkt = tl.dot(b_dA, b_kbg, b_dkt)
        b_dkt *= b_g_col

    o_dAt = row_start * (H * BT) + i_i * BC + o_i
    p_kj = k + row_start * (H * K) + o_k
    p_gkj = g + row_start * (H * K) + o_k
    p_bj = b + row_start * (H * K) + o_k
    for j in range(0, min(BC, T - row_start)):
        b_dAj = tl.load(dA + o_dAt + j * (H * BT))
        b_bj = tl.load(p_bj, mask=m_k, other=0.0).to(tl.float32)
        b_kbj = tl.load(p_kj, mask=m_k, other=0.0).to(tl.float32) * b_bj
        b_gkj = tl.load(p_gkj, mask=m_k, other=0.0).to(tl.float32)
        m_i = o_i[:, None] <= j
        b_dkt += tl.where(m_i, b_dAj[:, None] * b_kbj[None, :] * exp(b_gkj[None, :] - b_g), 0.0)
        p_kj += H * K
        p_gkj += H * K
        p_bj += H * K

    b_dg = (b_dk - b_dkt) * b_k
    b_dk += b_dkt

    p_dk = dk + o_r[:, None] * (H * K) + o_k[None, :]
    p_dg = dg + o_r[:, None] * (H * K) + o_k[None, :]
    tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), mask=m_rk)
    tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), mask=m_rk)


def chunk_oja2_kkt_fwd(
    k: torch.Tensor,
    gk: torch.Tensor,
    b: torch.Tensor,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 64,
    output_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    r"""
    Compute the strictly lower triangular score matrix of the slot code, with the erase gate on the row side.

    Args:
        k (torch.Tensor):
            The slot code of shape `[B, T, H, M]`.
        gk (torch.Tensor):
            The chunk-local cumulative log-decay of shape `[B, T, H, M]`.
        b (torch.Tensor):
            The per-slot erase gate of shape `[B, T, H, M]`.
        cu_seqlens (torch.LongTensor, Optional):
            The cumulative sequence lengths of the input tensor. Default: `None`.
        chunk_indices (torch.LongTensor, Optional):
            Pre-computed chunk indices. Default: `None`.
        chunk_size (int, Optional):
            The chunk size. Default: 64.
        output_dtype (torch.dtype, Optional):
            The dtype of the output tensor. Default: `torch.float32`.

    Returns:
        The score matrix of shape `[B, T, H, BT]`, where `BT` is the chunk size.
    """
    B, T, H, K = k.shape
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    BC = min(16, BT)
    NC = triton.cdiv(BT, BC)
    max_bk = 128 if check_shared_mem('ada') else 64
    BK = min(max(triton.next_power_of_2(K), 16), max_bk)
    A = torch.empty(B, T, H, BT, device=k.device, dtype=output_dtype)
    grid = (NT, NC, B * H)
    chunk_oja2_fwd_kernel_kkt[grid](
        k=k,
        g=gk,
        b=b,
        A=A,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        K=K,
        BT=BT,
        BC=BC,
        BK=BK,
        NC=NC,
        SINGLE_K=triton.cdiv(K, BK) == 1,
    )
    return A


def chunk_oja2_kkt_bwd_gk(
    k: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    dA: torch.Tensor,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""
    Backward of `chunk_oja2_kkt_fwd`.

    Returns:
        The gradients of the slot code, the cumulative log-decay and the erase gate, each of shape `[B, T, H, M]`.
    """
    B, T, H, K = k.shape
    BT = chunk_size
    BC = min(16, BT)

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    NC = triton.cdiv(BT, BC)
    BK = min(64, max(16, triton.next_power_of_2(K)))
    NK = triton.cdiv(K, BK)
    single_k_exact = NK == 1 and K == BK
    if single_k_exact:
        db = torch.empty_like(b, dtype=torch.float)
    else:
        db = k.new_empty(NK, B, T, H, BK, dtype=torch.float)
    grid = (NK * NT * NC, B * H)

    dk = torch.empty_like(k, dtype=torch.float)
    dg = torch.empty_like(g, dtype=torch.float)
    chunk_oja2_bwd_kernel_kkt[grid](
        k=k,
        g=g,
        b=b,
        dA=dA,
        dk=dk,
        dg=dg,
        db=db,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        B=B,
        T=T,
        H=H,
        K=K,
        BT=BT,
        BC=BC,
        NC=NC,
    )
    if not single_k_exact:
        # [NK, B, T, H, BK] -> [B, T, H, NK * BK], then drop the padding of the last K block
        db = db.permute(1, 2, 3, 0, 4).reshape(B, T, H, NK * BK)[..., :K].contiguous()

    return dk, dg, db
