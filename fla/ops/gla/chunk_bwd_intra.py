# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
import triton
import triton.language as tl

from fla.backends import dispatch
from fla.ops.utils import prepare_chunk_indices
from fla.ops.utils.cache import fla_cache_autotune
from fla.ops.utils.constant import RCP_LN2
from fla.ops.utils.op import exp2, unflatten_program_id
from fla.utils import IS_BF16X3_SUPPORTED, IS_NVIDIA, autotune_cache_kwargs

# use bf16x3 on safe-gate diagonal blocks to match FP32 Tensor Core accuracy on long contexts
SAFE_GATE_DOT_PRECISION = tl.constexpr('bf16x3' if IS_BF16X3_SUPPORTED else 'ieee')


def _prune_bwd_intra_configs(configs, nargs, **kwargs):
    args = {**(nargs or {}), **kwargs}
    max_bk = max(32, triton.next_power_of_2(args['K']))
    return [c for c in configs if c.kwargs['BK'] <= max_bk]


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({'BK': BK}, num_warps=num_warps, num_stages=num_stages)
        for BK, num_warps in [(32, 2), (32, 4), (64, 2), (64, 4)]
        for num_stages in [2, 3]
    ],
    key=['K', 'NC', 'BT'],
    prune_configs_by={'early_config_prune': _prune_bwd_intra_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_gla_bwd_kernel_intra(
    q,
    k,
    g,
    dA,
    dq,
    dk,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    NC: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """Intra-chunk backward for arbitrary unbounded log-gates.

    Runs the future-block ``dk`` loop first with coalesced row loads + in-register transpose,
    and merges the diagonal ``dq``/``dk`` loops into one pass sharing a single ``exp2`` per step.
    """
    i_kc, i_t = unflatten_program_id(tl.cdiv(K, BK) * NC)
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    i_k, i_i = i_kc // NC, i_kc % NC
    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    else:
        bos, eos = i_b * T, i_b * T + T
    T = eos - bos
    i_ti = i_t * BT + i_i * BC
    if i_ti >= T:
        return

    o_k = i_k * BK + tl.arange(0, BK)
    m_k = o_k < K
    o_i = tl.arange(0, BC)
    o_c = i_ti + o_i
    o_Ai = i_i * BC + o_i
    m_c = o_c < T
    m_Ai = o_Ai < BT
    m_ck = m_c[:, None] & m_k[None, :]
    i_te = min(i_ti + BC, T) - 1

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    g += (bos * H + i_h) * K
    dA += (bos * H + i_h) * BT
    dq += (bos * H + i_h) * K
    dk += (bos * H + i_h) * K

    # run the future-block dk loop first while only b_dk is live to cut peak register pressure
    b_dk = tl.zeros([BC, BK], dtype=tl.float32)
    NC_eff = min(NC, tl.cdiv(T - i_t * BT, BC))
    if i_i < NC_eff - 1:
        b_gn_end = tl.load(g + i_te * (H * K) + o_k, mask=m_k, other=0.0).to(tl.float32)[None, :]
        for i_j in range(i_i + 1, NC_eff):
            o_j = i_t * BT + i_j * BC + o_i
            m_j = o_j < T
            m_jk = m_j[:, None] & m_k[None, :]
            m_dAj = m_j[:, None] & m_Ai[None, :]

            b_q = tl.load(q + o_j[:, None] * (H * K) + o_k[None, :], mask=m_jk, other=0.0)
            b_gq = tl.load(g + o_j[:, None] * (H * K) + o_k[None, :], mask=m_jk, other=0.0).to(tl.float32)
            b_qg = b_q * tl.where(m_j[:, None], exp2(tl.where(m_j[:, None], b_gq - b_gn_end, 0.0)), 0.0)
            # load row-contiguous tiles and transpose in registers to keep dA loads coalesced
            b_dA = tl.trans(tl.load(dA + o_j[:, None] * (H * BT) + o_Ai[None, :], mask=m_dAj, other=0.0))
            b_dk = tl.dot(b_dA, b_qg, b_dk)

    b_dq = tl.zeros([BC, BK], dtype=tl.float32)
    b_gn = tl.load(g + i_ti * (H * K) + o_k, mask=m_k, other=0.0).to(tl.float32)[None, :]
    if i_i > 0:
        for i_j in range(0, i_i):
            o_j = i_t * BT + i_j * BC + o_i
            o_Aj = i_j * BC + o_i
            m_dAf = m_c[:, None] & (o_Aj[None, :] < BT)

            # prior sub-chunks (i_j < i_i) are strictly within T since i_ti < T
            b_k = tl.load(k + o_j[:, None] * (H * K) + o_k[None, :], mask=m_k[None, :], other=0.0)
            b_gk = tl.load(g + o_j[:, None] * (H * K) + o_k[None, :], mask=m_k[None, :], other=0.0).to(tl.float32)
            b_kg = b_k * exp2(b_gn - b_gk)
            b_dA = tl.load(dA + o_c[:, None] * (H * BT) + o_Aj[None, :], mask=m_dAf, other=0.0)
            b_dq = tl.dot(b_dA, b_kg, b_dq)

    b_g = tl.load(g + o_c[:, None] * (H * K) + o_k[None, :], mask=m_ck, other=0.0).to(tl.float32)
    if i_i < NC_eff - 1:
        b_gn_end = tl.load(g + i_te * (H * K) + o_k, mask=m_k, other=0.0).to(tl.float32)[None, :]
        b_dk *= tl.where(m_c[:, None], exp2(tl.where(m_c[:, None], b_gn_end - b_g, 0.0)), 0.0)
    if i_i > 0:
        b_dq *= tl.where(m_c[:, None], exp2(tl.where(m_c[:, None], b_g - b_gn, 0.0)), 0.0)

    o_dA = o_c * (H * BT) + i_i * BC
    o_dAt = i_ti * (H * BT) + i_i * BC + o_i
    p_qj = q + i_ti * (H * K) + o_k
    p_kj = k + i_ti * (H * K) + o_k
    p_gkj = g + i_ti * (H * K) + o_k
    for j in range(0, min(BC, T - i_ti)):
        m_i = (o_i >= j) & m_c
        m_it = (o_i <= j) & m_c
        b_dAq = tl.load(dA + o_dA + j, mask=m_i, other=0.0)
        b_dAk = tl.load(dA + o_dAt + j * (H * BT), mask=m_it, other=0.0)
        b_qj = tl.load(p_qj, mask=m_k, other=0.0).to(tl.float32)
        b_kj = tl.load(p_kj, mask=m_k, other=0.0).to(tl.float32)
        b_gkj = tl.load(p_gkj, mask=m_k, other=0.0).to(tl.float32)
        # lower triangle (o_i >= j) uses G_i - G_j <= 0; upper triangle (o_i < j) uses G_j - G_i <= 0
        b_g_diff = tl.where(m_i[:, None], b_g - b_gkj[None, :], b_gkj[None, :] - b_g)
        b_g_exp = exp2(tl.where(m_c[:, None], b_g_diff, 0.0))
        b_dq += tl.where(m_i[:, None], b_dAq[:, None] * b_kj[None, :] * b_g_exp, 0.0)
        b_dk += tl.where(m_it[:, None], b_dAk[:, None] * b_qj[None, :] * b_g_exp, 0.0)
        p_qj += H * K
        p_kj += H * K
        p_gkj += H * K

    tl.store(dq + o_c[:, None] * (H * K) + o_k[None, :], b_dq.to(dq.dtype.element_ty), mask=m_ck)
    tl.store(dk + o_c[:, None] * (H * K) + o_k[None, :], b_dk.to(dk.dtype.element_ty), mask=m_ck)


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({'BK': BK}, num_warps=num_warps, num_stages=num_stages)
        for BK, num_warps in [(32, 1), (32, 2), (64, 2), (64, 4)]
        for num_stages in [2, 3]
    ] + [
        triton.Config({'BK': 64}, num_warps=4, num_stages=num_stages, maxnreg=128)
        for num_stages in ([2, 3] if IS_NVIDIA else [])
    ],
    key=['K', 'NC', 'BT'],
    prune_configs_by={'early_config_prune': _prune_bwd_intra_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_gla_bwd_kernel_intra_safe_gate(
    q,
    k,
    g,
    dA,
    dq,
    dk,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    NC: tl.constexpr,
    GATE_SHIFT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """Intra-chunk backward using shifted-anchor Tensor Core dots on diagonal 16x16 blocks."""
    i_kc, i_t = unflatten_program_id(tl.cdiv(K, BK) * NC)
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    i_k, i_i = i_kc // NC, i_kc % NC
    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    else:
        bos, eos = i_b * T, i_b * T + T
    T = eos - bos
    i_ti = i_t * BT + i_i * BC
    if i_ti >= T:
        return

    o_k = i_k * BK + tl.arange(0, BK)
    m_k = o_k < K
    o_i = tl.arange(0, BC)
    o_c = i_ti + o_i
    o_Ai = i_i * BC + o_i
    m_c = o_c < T
    m_Ai = o_Ai < BT
    m_ck = m_c[:, None] & m_k[None, :]
    i_te = min(i_ti + BC, T) - 1

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    g += (bos * H + i_h) * K
    dA += (bos * H + i_h) * BT
    dq += (bos * H + i_h) * K
    dk += (bos * H + i_h) * K

    b_dk = tl.zeros([BC, BK], dtype=tl.float32)
    NC_eff = min(NC, tl.cdiv(T - i_t * BT, BC))
    if i_i < NC_eff - 1:
        b_gn_end = tl.load(g + i_te * (H * K) + o_k, mask=m_k, other=0.0).to(tl.float32)[None, :]
        for i_j in range(i_i + 1, NC_eff):
            o_j = i_t * BT + i_j * BC + o_i
            m_j = o_j < T
            m_jk = m_j[:, None] & m_k[None, :]
            m_dAj = m_j[:, None] & m_Ai[None, :]

            b_q = tl.load(q + o_j[:, None] * (H * K) + o_k[None, :], mask=m_jk, other=0.0)
            b_gq = tl.load(g + o_j[:, None] * (H * K) + o_k[None, :], mask=m_jk, other=0.0).to(tl.float32)
            b_qg = b_q * tl.where(m_j[:, None], exp2(tl.where(m_j[:, None], b_gq - b_gn_end, 0.0)), 0.0)
            b_dA = tl.trans(tl.load(dA + o_j[:, None] * (H * BT) + o_Ai[None, :], mask=m_dAj, other=0.0))
            b_dk = tl.dot(b_dA, b_qg, b_dk)

    b_dq = tl.zeros([BC, BK], dtype=tl.float32)
    b_gn = tl.load(g + i_ti * (H * K) + o_k, mask=m_k, other=0.0).to(tl.float32)[None, :]
    if i_i > 0:
        for i_j in range(0, i_i):
            o_j = i_t * BT + i_j * BC + o_i
            o_Aj = i_j * BC + o_i
            m_dAf = m_c[:, None] & (o_Aj[None, :] < BT)

            b_k = tl.load(k + o_j[:, None] * (H * K) + o_k[None, :], mask=m_k[None, :], other=0.0)
            b_gk = tl.load(g + o_j[:, None] * (H * K) + o_k[None, :], mask=m_k[None, :], other=0.0).to(tl.float32)
            b_kg = b_k * exp2(b_gn - b_gk)
            b_dA = tl.load(dA + o_c[:, None] * (H * BT) + o_Aj[None, :], mask=m_dAf, other=0.0)
            b_dq = tl.dot(b_dA, b_kg, b_dq)

    b_g = tl.load(g + o_c[:, None] * (H * K) + o_k[None, :], mask=m_ck, other=0.0).to(tl.float32)
    if i_i < NC_eff - 1:
        b_gn_end = tl.load(g + i_te * (H * K) + o_k, mask=m_k, other=0.0).to(tl.float32)[None, :]
        b_dk *= tl.where(m_c[:, None], exp2(tl.where(m_c[:, None], b_gn_end - b_g, 0.0)), 0.0)
    if i_i > 0:
        b_dq *= tl.where(m_c[:, None], exp2(tl.where(m_c[:, None], b_g - b_gn, 0.0)), 0.0)

    b_gn_diag = b_gn - 0.5 * (BC - 1) * GATE_SHIFT
    m_dAf = m_c[:, None] & m_Ai[None, :]
    b_dA = tl.load(dA + o_c[:, None] * (H * BT) + o_Ai[None, :], mask=m_dAf, other=0.0).to(tl.float32)
    m_i = (o_i[:, None] >= o_i[None, :]) & m_c[:, None] & m_c[None, :]
    b_dA = tl.where(m_i, b_dA, 0.0)

    b_g_diag = tl.where(m_c[:, None], b_g - b_gn_diag, 0.0)
    b_gq_diag = tl.where(m_c[:, None], exp2(b_g_diag), 0.0)
    b_gk_diag = tl.where(m_c[:, None], exp2(-b_g_diag), 0.0)

    b_k = tl.load(k + o_c[:, None] * (H * K) + o_k[None, :], mask=m_ck, other=0.0)
    b_dq += tl.dot(b_dA, b_k * b_gk_diag, input_precision=SAFE_GATE_DOT_PRECISION) * b_gq_diag
    tl.store(dq + o_c[:, None] * (H * K) + o_k[None, :], b_dq.to(dq.dtype.element_ty), mask=m_ck)

    b_q = tl.load(q + o_c[:, None] * (H * K) + o_k[None, :], mask=m_ck, other=0.0)
    b_dk += tl.dot(tl.trans(b_dA), b_q * b_gq_diag, input_precision=SAFE_GATE_DOT_PRECISION) * b_gk_diag
    tl.store(dk + o_c[:, None] * (H * K) + o_k[None, :], b_dk.to(dk.dtype.element_ty), mask=m_ck)


@dispatch
def chunk_gla_bwd_dqk_intra(
    q: torch.Tensor,
    k: torch.Tensor,
    g: torch.Tensor,
    dA: torch.Tensor,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    safe_gate: bool = False,
    lower_bound: float | None = None,
):
    B, T, H, K = q.shape
    BT = chunk_size
    BC = min(16, BT)

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    NC = triton.cdiv(BT, BC)

    dq = torch.empty_like(q, dtype=torch.float)
    dk = torch.empty_like(k, dtype=torch.float)
    if NT == 0:
        return dq, dk

    def grid(meta): return (triton.cdiv(K, meta['BK']) * NC * NT, B * H)
    if safe_gate:
        chunk_gla_bwd_kernel_intra_safe_gate[grid](
            q=q,
            k=k,
            g=g,
            dA=dA,
            dq=dq,
            dk=dk,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            T=T,
            H=H,
            K=K,
            BT=BT,
            BC=BC,
            NC=NC,
            GATE_SHIFT=(-lower_bound if lower_bound is not None else 2.0) * RCP_LN2,
        )
    else:
        chunk_gla_bwd_kernel_intra[grid](
            q=q,
            k=k,
            g=g,
            dA=dA,
            dq=dq,
            dk=dk,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            T=T,
            H=H,
            K=K,
            BT=BT,
            BC=BC,
            NC=NC,
        )
    return dq, dk
