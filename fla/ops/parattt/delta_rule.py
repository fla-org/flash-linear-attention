# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
import triton
import triton.language as tl

from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h
from fla.ops.common.chunk_scaled_dot_kkt import chunk_scaled_dot_kkt_fwd
from fla.ops.parattt.kernels import (
    parattt_chunk_bwd_dhu,
    parattt_chunk_bwd_dqkwg,
    parattt_chunk_bwd_dv_local,
    parattt_chunk_fwd_o,
    parattt_compute_u_fwd,
    parattt_compute_w_fwd,
    parattt_prepare_wy_repr_bwd_inplace,
)
from fla.ops.utils import chunk_local_cumsum, prepare_chunk_indices, prepare_chunk_offsets, solve_tril
from fla.ops.utils.constant import RCP_LN2
from fla.utils import autocast_custom_bwd, autocast_custom_fwd, autotune_cache_kwargs, input_guard


def _kkt_solve_fwd(
    k: torch.Tensor,
    g_cumsum: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
) -> torch.Tensor:
    A = chunk_scaled_dot_kkt_fwd(
        k=k,
        g=g_cumsum,
        beta=beta,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        output_dtype=torch.float32,
    )
    return solve_tril(A=A, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices, output_dtype=k.dtype)


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.autotune(
    configs=[
        triton.Config({'BT': BT, 'BV': BV}, num_warps=num_warps, num_stages=2)
        for BT in [32, 64, 128]
        for BV in [32, 64, 128]
        for num_warps in [2, 4, 8]
    ],
    key=['H', 'V', 'IS_VARLEN'],
    restore_value=['dv'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def dv_damping_bwd_kernel(
    dv,
    do,
    cu_seqlens,
    T,
    damping,
    eps,
    H: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_nh, i_v = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_n, i_h = i_nh // H, i_nh % H
    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos = i_n * T
    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    p_base = bos * H * V + i_h * V

    b_dv2 = tl.zeros([BV], dtype=tl.float32)
    b_do2 = tl.zeros([BV], dtype=tl.float32)
    for i_t in tl.range(0, T, BT):
        o_t = (i_t + tl.arange(0, BT)).to(tl.int64)
        p = p_base + o_t[:, None] * (H * V) + o_v[None, :]
        m = (o_t < T)[:, None] & m_v[None, :]
        b_dv = tl.load(dv + p, mask=m, other=0.0).to(tl.float32)
        b_do = tl.load(do + p, mask=m, other=0.0).to(tl.float32)
        b_dv2 += tl.sum(b_dv * b_dv, axis=0)
        b_do2 += tl.sum(b_do * b_do, axis=0)
    b_denom = tl.sqrt(1.0 + damping * b_dv2 / (b_do2 + eps))

    for i_t in tl.range(0, T, BT):
        o_t = (i_t + tl.arange(0, BT)).to(tl.int64)
        p = p_base + o_t[:, None] * (H * V) + o_v[None, :]
        m = (o_t < T)[:, None] & m_v[None, :]
        b_dv = tl.load(dv + p, mask=m, other=0.0).to(tl.float32)
        tl.store(dv + p, (b_dv / b_denom[None, :]).to(dv.dtype.element_ty), mask=m)


def apply_dv_damping_(
    dv: torch.Tensor,
    do: torch.Tensor,
    damping: float,
    eps: float = 1e-12,
    cu_seqlens: torch.LongTensor | None = None,
) -> torch.Tensor:
    r"""
    Divide `dv` of shape `[B, T, H, V]` in place by :math:`\sqrt{1 + \lambda \|dv\|^2 / (\|do\|^2 + \epsilon)}`,
    with the squared norms taken over the tokens of each sequence, for each head and channel.
    """
    B, T, H, V = dv.shape
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    assert dv.is_contiguous()

    def grid(meta):
        return (N * H, triton.cdiv(V, meta['BV']))

    dv_damping_bwd_kernel[grid](
        dv=dv,
        do=do.contiguous(),
        cu_seqlens=cu_seqlens,
        T=T,
        damping=damping,
        eps=eps,
        H=H,
        V=V,
    )
    return dv


@torch.no_grad()
@input_guard
def prepare_key_factor(
    k: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.LongTensor | None = None,
) -> dict:
    """
    The part of the delta rule's WY representation that does not depend on the values:
    the chunk-local cumulative gate, the inverse of the chunk's triangular system, and `w`.
    """
    chunk_indices = prepare_chunk_indices(cu_seqlens, 64) if cu_seqlens is not None else None
    g_cumsum = chunk_local_cumsum(g.float(), chunk_size=64, scale=RCP_LN2, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices)
    A = _kkt_solve_fwd(k, g_cumsum, beta.float(), cu_seqlens=cu_seqlens, chunk_indices=chunk_indices)
    w = parattt_compute_w_fwd(k, beta.float(), g_cumsum, A, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices)
    return {'g_cumsum': g_cumsum, 'A': A, 'w': w, 'chunk_indices': chunk_indices}


class ChunkSharedGatedDeltaRuleFunction(torch.autograd.Function):

    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        g_cumsum: torch.Tensor,
        A: torch.Tensor,
        w: torch.Tensor | None,
        key_factor: dict,
        shifted: bool,
        scale: float,
        output_final_state: bool,
        cu_seqlens: torch.LongTensor | None,
        dv_damping: float | None,
        dv_damping_eps: float,
    ):
        chunk_indices = key_factor.get('chunk_indices')
        chunk_offsets = prepare_chunk_offsets(cu_seqlens, 64) if cu_seqlens is not None else None
        if w is None:
            w = key_factor['w'] = parattt_compute_w_fwd(
                k, beta, g_cumsum, A, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices,
            )
        u = parattt_compute_u_fwd(v, beta, A, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices)
        h, v_new, final_state = chunk_gated_delta_rule_fwd_h(
            k=k,
            w=w,
            u=u,
            g=g_cumsum,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
        )
        o = parattt_chunk_fwd_o(
            q=q,
            k=k,
            v=v_new,
            h=h,
            g=g_cumsum,
            scale=scale,
            shifted=shifted,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        ctx.save_for_backward(q, k, v, g, beta, g_cumsum, A, cu_seqlens, chunk_indices, chunk_offsets, w, h, v_new)
        ctx.shifted = shifted
        ctx.scale = scale
        ctx.dv_damping = dv_damping
        ctx.dv_damping_eps = dv_damping_eps
        return o.to(q.dtype), final_state

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx, do: torch.Tensor, dht: torch.Tensor):
        q, k, v, g, beta, g_cumsum, A, cu_seqlens, chunk_indices, chunk_offsets, w, h, v_new = ctx.saved_tensors
        scale = ctx.scale
        dv = parattt_chunk_bwd_dv_local(
            q=q,
            k=k,
            g=g_cumsum,
            do=do,
            scale=scale,
            shifted=ctx.shifted,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        dh, dv = parattt_chunk_bwd_dhu(
            q=q,
            k=k,
            w=w,
            g=g_cumsum,
            dht=dht,
            do=do,
            dv=dv,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
        )
        dq, dk, dw, dg = parattt_chunk_bwd_dqkwg(
            q=q,
            k=k,
            v=v_new,
            w=w,
            g=g_cumsum,
            h=h,
            dv=dv,
            do=do,
            dh=dh,
            scale=scale,
            shifted=ctx.shifted,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        dk, dv, db, dg = parattt_prepare_wy_repr_bwd_inplace(
            k=k,
            v=v,
            beta=beta,
            g=g_cumsum,
            A=A,
            dw=dw,
            du=dv,
            dk=dk,
            dg=dg,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        dg = chunk_local_cumsum(dg, chunk_size=64, reverse=True, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices)
        if ctx.dv_damping is not None and ctx.dv_damping > 0:
            apply_dv_damping_(dv, do, damping=ctx.dv_damping, eps=ctx.dv_damping_eps, cu_seqlens=cu_seqlens)
        return (
            dq.to(q),
            dk.to(k),
            dv.to(v),
            dg.to(torch.float32),
            db.to(beta),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


@torch.compiler.disable
def chunk_shared_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    key_factor: dict | None = None,
    shifted: bool = False,
    scale: float = 1.0,
    output_final_state: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    dv_damping: float | None = None,
    dv_damping_eps: float = 1e-12,
):
    r"""
    Chunkwise gated delta rule with a standard or a shifted read, whose key-side factorization can be shared between scans.
    """
    g, beta = g.float(), beta.float()
    if key_factor is None:
        key_factor = prepare_key_factor(k, g, beta, cu_seqlens)
    return ChunkSharedGatedDeltaRuleFunction.apply(
        q,
        k,
        v,
        g,
        beta,
        key_factor['g_cumsum'],
        key_factor['A'],
        key_factor['w'],
        key_factor,
        shifted,
        scale,
        output_final_state,
        cu_seqlens,
        dv_damping,
        dv_damping_eps,
    )
