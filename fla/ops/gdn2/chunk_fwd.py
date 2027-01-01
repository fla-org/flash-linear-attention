# Copyright (c) 2023-2027, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

# Forward orchestration for GDN-2 chunkwise training.

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h
from fla.ops.common.gate import chunk_gate_cumsum_fwd
from fla.ops.cp.chunk_delta_h import chunk_gated_delta_rule_fwd_h_pre_process, compress_h0
from fla.ops.gdn2.chunk_fwd_intra import chunk_gdn2_fwd_intra
from fla.ops.gla.chunk import chunk_gla_fwd_o_gk
from fla.ops.kda.chunk_fwd_h import chunk_kda_fwd_h_o
from fla.ops.utils.constant import RCP_LN2
from fla.utils import IS_NVIDIA_BLACKWELL, IS_NVIDIA_HOPPER, IS_TF32_SUPPORTED

if TYPE_CHECKING:
    from fla.ops.cp import FLACPContext


def chunk_gdn2_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    w_gate: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 64,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    use_gate_in_kernel: bool = False,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    disable_recompute: bool = False,
    return_intermediate_states: bool = False,
    state_v_first: bool = False,
    cp_context: FLACPContext | None = None,
):
    """Top-level GDN-2 forward pipeline.

    The pipeline is:
      1. Compute the base-2 log-decay cumsum within each chunk
         via ``chunk_gate_cumsum_fwd`` (with ``use_gate=use_gate_in_kernel``).
      2. Build the intra-chunk score matrices (Aqk, Akk_inv) and the WY
         auxiliaries (w_wy, u_wy, qg, kg) via ``chunk_gdn2_fwd_intra``.
      3. Run the state recurrence and output projection together via
         ``chunk_kda_fwd_h_o`` or separately via the GDN and GLA kernels.

    Returns ``(o, final_state, g_cumsum, Aqk, Akk, w_wy, u_wy, qg, kg, v_new,
    h, initial_state)``.
    """
    g = chunk_gate_cumsum_fwd(
        g=g,
        A_log=A_log,
        dt_bias=dt_bias,
        chunk_size=chunk_size,
        scale=RCP_LN2,
        lower_bound=lower_bound,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        use_gate=use_gate_in_kernel,
    )

    B, T, H, K = q.shape
    num_seqs = B if cu_seqlens is None else len(cu_seqlens) - 1
    # low-parallelism long chains under-utilize SMs in fused h_o; keep split h + parallel o there
    # Hopper/Blackwell cap h_o autotune warps, where split h + o beats fused on K=V=128
    fuse_dims = (64,) if (IS_NVIDIA_HOPPER or IS_NVIDIA_BLACKWELL) else (64, 128)
    fuse_h_o = (
        IS_TF32_SUPPORTED
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and chunk_size == 64
        and K == v.shape[-1] in fuse_dims
        and not disable_recompute
        and not return_intermediate_states
        and cp_context is None
        and not torch.is_inference_mode_enabled()
        and (num_seqs * H >= 32 or num_seqs * 4096 >= T)
    )
    w_wy, u_wy, qg, kg, Aqk, Akk = chunk_gdn2_fwd_intra(
        q=q,
        k=k,
        v=v,
        gk=g,
        b=b,
        w_gate=w_gate,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
        safe_gate=safe_gate,
        disable_recompute=disable_recompute or fuse_h_o,
    )

    if fuse_h_o:
        o, final_state = chunk_kda_fwd_h_o(
            q=qg,
            k=kg,
            w=w_wy,
            u=u_wy,
            Aqk=Aqk,
            gk=g,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
        )
        if use_gate_in_kernel:
            g = None
        return o, final_state, g, Aqk, Akk, None, None, None, None, None, None, initial_state

    if cp_context is not None:
        initial_state = chunk_gated_delta_rule_fwd_h_pre_process(
            k=kg,
            w=w_wy,
            u=u_wy,
            gk=g,
            cu_seqlens=cu_seqlens,
            initial_state=initial_state,
            context=cp_context,
            chunk_size=chunk_size,
            state_v_first=state_v_first,
        )

    h, v_new, final_state = chunk_gated_delta_rule_fwd_h(
        k=kg,
        w=w_wy,
        u=u_wy,
        gk=g,
        initial_state=initial_state,
        output_final_state=output_final_state,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
    )
    u_wy = None
    if not disable_recompute:
        w_wy, qg, kg = None, None, None

    if cp_context is not None:
        # In Context Parallel (CP) mode, global initial states are not supported at the entry point.
        # The `initial_state` here is computed internally via inter-rank communication.
        # Since only the first sequence in the local batch can be a continuation of a cross-rank sequence,
        # only the first state in the tensor is relevant. We compress it to optimize memory for `save_for_backward`.
        initial_state = compress_h0(initial_state, context=cp_context)

    o = chunk_gla_fwd_o_gk(
        q=q,
        v=v_new,
        g=g,
        A=Aqk,
        h=h,
        scale=scale,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
    )

    if disable_recompute is False:
        # Free intermediates that the backward will recompute.
        w_wy, u_wy, qg, kg, v_new = None, None, None, None, None
        if not return_intermediate_states:
            h = None
        if use_gate_in_kernel:
            g = None
    return o, final_state, g, Aqk, Akk, w_wy, u_wy, qg, kg, v_new, h, initial_state
