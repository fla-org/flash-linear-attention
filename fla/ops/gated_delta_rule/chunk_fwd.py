# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
import triton

from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h
from fla.ops.common.chunk_o import chunk_fwd_o
from fla.ops.common.gate import chunk_gate_cumsum_fwd, fused_beta_sigmoid
from fla.ops.cp import FLACPContext
from fla.ops.cp.chunk_delta_h import chunk_gated_delta_rule_fwd_h_pre_process, compress_h0
from fla.ops.gated_delta_rule.chunk_fwd_intra import (
    USE_RECURSIVE_DOUBLING,
    chunk_gated_delta_rule_fwd_intra,
    chunk_gated_delta_rule_fwd_intra_wy,
)
from fla.ops.utils.constant import RCP_LN2
from fla.utils import IS_INTEL, IS_NVIDIA, IS_TF32_SUPPORTED


def chunk_gated_delta_rule_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    cp_context: FLACPContext | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_offsets: torch.LongTensor | None = None,
    use_gate_in_kernel: bool = False,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    chunk_size: int = 64,
    return_intermediate_states: bool = False,
    disable_recompute: bool = False,
    use_graph: bool = False,
):
    g_input = g if use_gate_in_kernel else None
    B, T, _, _ = q.shape
    HV = v.shape[2]
    N = B if cu_seqlens is None else max(1, len(cu_seqlens) - 1)
    NT = (
        triton.cdiv(T, chunk_size)
        if cu_seqlens is None
        else (len(chunk_indices) if chunk_indices is not None else triton.cdiv(T, chunk_size) + N)
    )
    num_chunks = B * NT * HV

    can_fuse = (
        IS_NVIDIA
        and IS_TF32_SUPPORTED
        and q.dtype in (torch.bfloat16, torch.float16)
        and q.dtype == k.dtype == v.dtype
    )
    # single-CTA intra+WY wins up to 4096 chunks; above that, split sub_chunk + inter_solve has higher occupancy
    fuse_intra_wy = (
        can_fuse
        and not IS_INTEL
        and bool(USE_RECURSIVE_DOUBLING)
        and chunk_size == 64
        and num_chunks <= 4096
    )

    if fuse_intra_wy:
        w, u, A, g, beta = chunk_gated_delta_rule_fwd_intra_wy(
            k=k,
            v=v,
            g=g,
            beta=beta,
            A_log=A_log,
            dt_bias=dt_bias,
            use_gate_in_kernel=use_gate_in_kernel,
            use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
            beta_scale=2.0 if allow_neg_eigval else 1.0,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
            use_graph=use_graph,
        )
    else:
        if use_beta_sigmoid_in_kernel:
            beta = fused_beta_sigmoid(x=beta, scale=2.0 if allow_neg_eigval else 1.0)
        g = chunk_gate_cumsum_fwd(
            g=g,
            A_log=A_log,
            dt_bias=dt_bias,
            chunk_size=chunk_size,
            scale=RCP_LN2,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            use_gate=use_gate_in_kernel,
            use_graph=use_graph,
        )
        w, u, A = chunk_gated_delta_rule_fwd_intra(
            k=k,
            v=v,
            g=g,
            beta=beta,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
            use_graph=use_graph,
        )

    if cp_context is not None:
        initial_state = chunk_gated_delta_rule_fwd_h_pre_process(
            k=k,
            w=w,
            u=u,
            g=g,
            chunk_size=chunk_size,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
            initial_state=initial_state,
            context=cp_context,
        )

    h, v_new, final_state = chunk_gated_delta_rule_fwd_h(
        k=k,
        w=w,
        u=u,
        g=g,
        initial_state=initial_state,
        output_final_state=output_final_state,
        chunk_size=chunk_size,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
    )

    if cp_context is not None:
        initial_state = compress_h0(initial_state, context=cp_context)

    o = chunk_fwd_o(
        q=q,
        k=k,
        v=v_new,
        h=h,
        g=g,
        scale=scale,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
        use_graph=use_graph,
    )
    if disable_recompute:
        return g, beta, o, A, final_state, initial_state, g_input, h, w, v_new
    return g, beta, o, A, final_state, initial_state, g_input, h if return_intermediate_states else None, None, None
