# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch

from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h
from fla.ops.gated_delta_rule.chunk_fwd_intra import chunk_gated_delta_rule_fwd_intra
from fla.ops.parattt.kernels import (
    parattt_chunk_bwd_dhu,
    parattt_chunk_bwd_dqkwg,
    parattt_chunk_kgrad_bwd_dv_local,
    parattt_chunk_kgrad_fwd_o,
    parattt_head_grad_w,
    parattt_prepare_wy_repr_bwd_inplace,
)
from fla.ops.utils import chunk_local_cumsum, prepare_chunk_indices, prepare_chunk_offsets
from fla.ops.utils.constant import RCP_LN2
from fla.utils import autocast_custom_bwd, autocast_custom_fwd, input_guard


def _offset_grad(de: torch.Tensor, v_new: torch.Tensor) -> torch.Tensor:
    """-einsum('bthk,bthv->hkv', de, v_new) via split-K Triton matmul with zero transposes."""
    return parattt_head_grad_w(de, v_new, scale=-1.0)


def chunk_gated_delta_rule_kgrad_fwd(
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.LongTensor | None = None,
    readout_offset: torch.Tensor | None = None,
    g_cumsum: torch.Tensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_offsets: torch.LongTensor | None = None,
):
    if cu_seqlens is not None:
        if chunk_indices is None:
            chunk_indices = prepare_chunk_indices(cu_seqlens, 64)
        if chunk_offsets is None:
            chunk_offsets = prepare_chunk_offsets(cu_seqlens, 64)
    if g_cumsum is None:
        g_cumsum = chunk_local_cumsum(
            g.float(),
            chunk_size=64,
            scale=RCP_LN2,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
    w, u, A = chunk_gated_delta_rule_fwd_intra(
        k=k,
        v=v,
        g=g_cumsum,
        beta=beta,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    h, v_new, _ = chunk_gated_delta_rule_fwd_h(
        k=k,
        w=w,
        u=u,
        g=g_cumsum,
        output_final_state=False,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
    )
    e = parattt_chunk_kgrad_fwd_o(
        k=k,
        v_new=v_new,
        h=h,
        g=g_cumsum,
        readout_offset=readout_offset,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    return g_cumsum, e, A, w, h, v_new, chunk_indices, chunk_offsets


def chunk_gated_delta_rule_kgrad_bwd(
    k: torch.Tensor,
    v: torch.Tensor,
    g_cumsum: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    w: torch.Tensor,
    h: torch.Tensor,
    v_new: torch.Tensor,
    de: torch.Tensor,
    cu_seqlens: torch.LongTensor | None = None,
    readout_offset: torch.Tensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_offsets: torch.LongTensor | None = None,
    reverse_cumsum_g: bool = True,
):
    de = de.to(k.dtype)
    dv = parattt_chunk_kgrad_bwd_dv_local(
        de=de,
        k=k,
        v_new=v_new,
        h=h,
        g=g_cumsum,
        readout_offset=readout_offset,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    doffset = _offset_grad(de, v_new) if readout_offset is not None else None
    dh, dv = parattt_chunk_bwd_dhu(
        q=de,
        k=k,
        w=w,
        g=g_cumsum,
        dht=None,
        do=v_new,
        dv=dv,
        scale=1.0,
        negate_qdo=True,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
    )
    _, dk, dw, dg = parattt_chunk_bwd_dqkwg(
        q=de,
        k=k,
        v=v_new,
        w=w,
        g=g_cumsum,
        h=h,
        dv=dv,
        do=None,
        dh=dh,
        scale=1.0,
        shifted=True,
        is_kgrad=True,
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
    if reverse_cumsum_g:
        dg = chunk_local_cumsum(dg, chunk_size=64, reverse=True, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices)
    return dk, dv, db, dg, doffset


class ChunkGatedDeltaRuleKgradFunction(torch.autograd.Function):

    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(
        ctx,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        cu_seqlens: torch.LongTensor | None = None,
        readout_offset: torch.Tensor | None = None,
        g_is_cumsum: bool = False,
        chunk_indices: torch.LongTensor | None = None,
        chunk_offsets: torch.LongTensor | None = None,
    ):
        g_cumsum, e, A, w, h, v_new, chunk_indices, chunk_offsets = chunk_gated_delta_rule_kgrad_fwd(
            k=k,
            v=v,
            g=g,
            beta=beta,
            cu_seqlens=cu_seqlens,
            readout_offset=readout_offset,
            g_cumsum=g if g_is_cumsum else None,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
        )
        ctx.save_for_backward(k, v, g_cumsum, beta, A, cu_seqlens, chunk_indices, chunk_offsets, readout_offset, w, h, v_new)
        ctx.g_is_cumsum = g_is_cumsum
        ctx.g_dtype = g.dtype
        return e.to(k.dtype)

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx, de: torch.Tensor):
        k, v, g_cumsum, beta, A, cu_seqlens, chunk_indices, chunk_offsets, readout_offset, w, h, v_new = ctx.saved_tensors
        dk, dv, db, dg, doffset = chunk_gated_delta_rule_kgrad_bwd(
            k=k,
            v=v,
            g_cumsum=g_cumsum,
            beta=beta,
            A=A,
            w=w,
            h=h,
            v_new=v_new,
            de=de,
            cu_seqlens=cu_seqlens,
            readout_offset=readout_offset,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
            reverse_cumsum_g=not ctx.g_is_cumsum,
        )
        if ctx.g_is_cumsum:
            # the kernels differentiate with respect to the natural-log decay, and `g` was its cumsum in log2 units
            dg = dg / RCP_LN2
        if doffset is not None:
            doffset = doffset.to(readout_offset)
        return dk.to(k), dv.to(v), dg.to(ctx.g_dtype), db.to(beta), None, doffset, None, None, None


@torch.compiler.disable
def chunk_gated_delta_rule_kgrad(
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.LongTensor | None = None,
    readout_offset: torch.Tensor | None = None,
    *,
    g_is_cumsum: bool = False,
    chunk_indices: torch.LongTensor | None = None,
    chunk_offsets: torch.LongTensor | None = None,
) -> torch.Tensor:
    r"""
    Key gradient of the gated delta rule's per-token loss, scaled by the write rate:

    .. math::
        e_t = \beta_t \, \partial_{k_t} \tfrac12 \|\bar S_{t-1}^\top k_t - v_t\|^2
            = -(\bar S_{t-1} + S_0)\, u_t,
        \qquad u_t = \beta_t (v_t - \bar S_{t-1}^\top k_t),

    where :math:`\bar S_{t-1} = \alpha_t S_{t-1}` is the decayed state that token :math:`t` reads,
    and :math:`u_t` is the value it writes.
    """
    assert k.dtype == v.dtype
    assert len(beta.shape) == 3, "beta must be of shape [B, T, H]."
    if cu_seqlens is not None and k.shape[0] != 1:
        raise ValueError(
            f"The batch size is expected to be 1 rather than {k.shape[0]} when using `cu_seqlens`."
            f"Please flatten variable-length inputs before processing.",
        )
    return ChunkGatedDeltaRuleKgradFunction.apply(
        k, v, g, beta, cu_seqlens, readout_offset, g_is_cumsum, chunk_indices, chunk_offsets,
    )
