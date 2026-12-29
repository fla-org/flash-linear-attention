# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
import triton

from fla.ops.common.backends.triton_ascend.chunk_delta_h import (
    chunk_gated_delta_rule_bwd_dhu_npu,
    chunk_gated_delta_rule_fwd_h_npu,
)
from fla.ops.common.backends.triton_ascend.chunk_o import chunk_bwd_dv_local_npu, chunk_fwd_o_npu
from fla.ops.gated_delta_rule.backends.triton_ascend.chunk_bwd_wy import chunk_gated_delta_rule_bwd_wy_dqkg_npu
from fla.ops.gated_delta_rule.backends.triton_ascend.chunk_fwd_intra import chunk_gated_delta_rule_fwd_intra_npu
from fla.ops.gated_delta_rule.backends.triton_ascend.chunk_fwd_wy import chunk_gated_delta_rule_fwd_wy_npu
from fla.ops.utils.constant import RCP_LN2
from fla.ops.utils.index import prepare_chunk_indices_static
from fla.ops.utils.triton_ascend.cumsum import chunk_local_cumsum_npu
from fla.utils import autocast_custom_bwd, autocast_custom_fwd, input_guard


class ChunkGatedDeltaRuleNPUGraphFunction(torch.autograd.Function):
    """Single-device GDN replay with a fixed chunk capacity and live sequence boundaries."""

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
        scale: float,
        initial_state: torch.Tensor | None,
        output_final_state: bool,
        cu_seqlens: torch.Tensor,
    ):
        chunk_indices, chunk_offsets = prepare_chunk_indices_static(
            cu_seqlens=cu_seqlens,
            chunk_size=64,
            nt_max=triton.cdiv(q.shape[1], 64) + len(cu_seqlens) - 2,
        )
        common = dict(cu_seqlens=cu_seqlens, chunk_indices=chunk_indices, use_graph=True)
        g = chunk_local_cumsum_npu(g=g, chunk_size=64, scale=RCP_LN2, **common)
        w, u, A = chunk_gated_delta_rule_fwd_intra_npu(k=k, v=v, g=g, beta=beta, **common)
        h, v_new, ht = chunk_gated_delta_rule_fwd_h_npu(
            k=k,
            w=w,
            u=u,
            g=g,
            initial_state=initial_state,
            output_final_state=output_final_state,
            chunk_offsets=chunk_offsets,
            **common,
        )
        o = chunk_fwd_o_npu(q=q, k=k, v=v_new, h=h, g=g, scale=scale, **common)
        ctx.save_for_backward(q, k, v, g, beta, A, initial_state, cu_seqlens, chunk_indices, chunk_offsets)
        ctx.scale = scale
        return o, ht

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx, do: torch.Tensor, dht: torch.Tensor | None):
        if torch.is_grad_enabled():
            raise RuntimeError("NPU graph mode supports first-order gradients only")
        q, k, v, g, beta, A, h0, cu_seqlens, chunk_indices, chunk_offsets = ctx.saved_tensors
        common = dict(cu_seqlens=cu_seqlens, chunk_indices=chunk_indices, use_graph=True)
        w, u = chunk_gated_delta_rule_fwd_wy_npu(k=k, v=v, beta=beta, A=A, g=g, **common)
        h, v_new, _ = chunk_gated_delta_rule_fwd_h_npu(
            k=k,
            w=w,
            u=u,
            g=g,
            initial_state=h0,
            chunk_offsets=chunk_offsets,
            **common,
        )
        del u
        dv = chunk_bwd_dv_local_npu(q=q, k=k, do=do, g=g, scale=ctx.scale, **common)
        dh, dh0, dv = chunk_gated_delta_rule_bwd_dhu_npu(
            q=q,
            k=k,
            w=w,
            do=do,
            dv=dv,
            g=g,
            h0=h0,
            dht=dht,
            scale=ctx.scale,
            chunk_offsets=chunk_offsets,
            **common,
        )
        del w
        dq, dk, dv, db, dg = chunk_gated_delta_rule_bwd_wy_dqkg_npu(
            q=q,
            k=k,
            v=v,
            v_new=v_new,
            g=g,
            beta=beta,
            A=A,
            h=h,
            do=do,
            dh=dh,
            dv=dv,
            scale=ctx.scale,
            **common,
        )
        dg = chunk_local_cumsum_npu(g=dg, chunk_size=64, reverse=True, **common)
        return dq, dk, dv, dg, db, None, dh0, None, None
