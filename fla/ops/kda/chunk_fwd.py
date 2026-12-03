# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
import triton

from fla.backends import _DISPATCH_DISABLED
from fla.ops.common.backends.intracard import IntraCardCPBackend
from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h
from fla.ops.common.gate import chunk_gate_cumsum_fwd
from fla.ops.cp import FLACPContext
from fla.ops.cp.chunk_delta_h import chunk_gated_delta_rule_fwd_h_pre_process, compress_h0
from fla.ops.gla.chunk import chunk_gla_fwd_o_gk
from fla.ops.kda.chunk_fwd_h import chunk_kda_fwd_h_o
from fla.ops.kda.chunk_fwd_intra import chunk_kda_fwd_intra
from fla.ops.kda.chunk_fwd_wy import chunk_kda_fwd_intra_wy, chunk_kda_fwd_intra_wy_safe
from fla.ops.utils.constant import RCP_LN2
from fla.utils import IS_NVIDIA, IS_NVIDIA_BLACKWELL, IS_NVIDIA_HOPPER


def chunk_kda_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    output_final_state: bool,
    state_v_first: bool = False,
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
    cp_context: FLACPContext | None = None,
    use_graph: bool = False,
    chunk_offsets: torch.LongTensor | None = None,
):
    B, T, _, K, HV, V = *q.shape, v.shape[2], v.shape[-1]
    N = B if cu_seqlens is None else max(1, len(cu_seqlens) - 1)
    NT = (
        triton.cdiv(T, chunk_size)
        if cu_seqlens is None
        else (len(chunk_indices) if chunk_indices is not None else triton.cdiv(T, chunk_size) + N)
    )

    # Dispatch across 3 axes:
    # 1. Backend/mode eligibility: NVIDIA fp16/bf16 (fuse_h_o and fuse_intra_wy_safe also require no CP,
    #    no active intra-card CP, recompute enabled, and no intermediate state output)
    # 2. Head tile regime: K <= 64 safe_gate (V <= 64 outside Blackwell) for single-CTA gate+intra+wy,
    #    K <= 128 for h_o, and K <= 128 (all K on Blackwell) for intra_wy
    # 3. Chunk wave count (B * NT * HV <= 2048): fused kernels yield to split kernels at high wave counts
    #    (except Hopper 64 < K <= 128 with disable_recompute, where intra_wy still runs)
    can_fuse_nvidia = IS_NVIDIA and q.dtype in (torch.bfloat16, torch.float16)
    use_intracard_cp = (
        not _DISPATCH_DISABLED
        and torch.is_inference_mode_enabled()
        and cu_seqlens is not None
        and chunk_offsets is None
        and IntraCardCPBackend().is_enabled()
    )
    fuse_h_o = (
        can_fuse_nvidia
        and cp_context is None
        and not use_intracard_cp
        and not disable_recompute
        and not return_intermediate_states
        and K <= 128
        and B * NT * HV <= 2048
    )
    fuse_intra_wy_safe = (
        fuse_h_o
        and safe_gate
        and chunk_size == 64
        and K <= 64
        and (IS_NVIDIA_BLACKWELL or V <= 64)
    )
    fuse_intra_wy = (
        can_fuse_nvidia
        and not fuse_intra_wy_safe
        and chunk_size == 64
        and (
            (B * NT * HV <= 2048 and (K <= 128 or IS_NVIDIA_BLACKWELL))
            or (IS_NVIDIA_HOPPER and 64 < K <= 128 and disable_recompute)
        )
    )

    # Stage 1 + 2: Gate cumsum + Intra solve + WY representation
    gk_last = None
    if fuse_intra_wy_safe:
        w, u, qg, kg, Aqk, Akk, g, gk_last = chunk_kda_fwd_intra_wy_safe(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            lower_bound=lower_bound,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
            use_gate_in_kernel=use_gate_in_kernel,
            use_graph=use_graph,
        )
    else:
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
            use_graph=use_graph,
        )
        if fuse_intra_wy:
            w, u, qg, kg, Aqk, Akk = chunk_kda_fwd_intra_wy(
                q=q,
                k=k,
                v=v,
                gk=g,
                beta=beta,
                scale=scale,
                cu_seqlens=cu_seqlens,
                chunk_size=chunk_size,
                chunk_indices=chunk_indices,
                safe_gate=safe_gate,
                use_qg=disable_recompute or fuse_h_o,
                use_graph=use_graph,
            )
        else:
            w, u, qg, kg, Aqk, Akk = chunk_kda_fwd_intra(
                q=q,
                k=k,
                v=v,
                gk=g,
                beta=beta,
                scale=scale,
                cu_seqlens=cu_seqlens,
                chunk_size=chunk_size,
                chunk_indices=chunk_indices,
                safe_gate=safe_gate,
                disable_recompute=disable_recompute or fuse_h_o,
                use_graph=use_graph,
            )

    # Stage 3 + 4: Inter-chunk state propagation + Output projection
    if fuse_h_o:
        o, final_state = chunk_kda_fwd_h_o(
            q=qg,
            k=kg,
            w=w,
            u=u,
            Aqk=Aqk,
            gk=g,
            gk_last=gk_last,
            initial_state=initial_state,
            output_final_state=output_final_state,
            scale=scale,
            chunk_size=chunk_size,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
            chunk_offsets=chunk_offsets,
        )
        w, u, qg, kg, v_new, h = None, None, None, None, None, None
        if use_gate_in_kernel:
            g = None
        return o, final_state, g, Aqk, Akk, w, u, qg, kg, v_new, h, initial_state

    if cp_context is not None:
        initial_state = chunk_gated_delta_rule_fwd_h_pre_process(
            k=kg,
            w=w,
            u=u,
            gk=g,
            chunk_size=chunk_size,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
            initial_state=initial_state,
            context=cp_context,
            use_graph=use_graph,
        )

    h, v_new, final_state = chunk_gated_delta_rule_fwd_h(
        k=kg,
        w=w,
        u=u,
        gk=g,
        initial_state=initial_state,
        output_final_state=output_final_state,
        chunk_size=chunk_size,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
    )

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
        use_graph=use_graph,
    )
    if disable_recompute is False:
        w, u, qg, kg, v_new = None, None, None, None, None
        if not return_intermediate_states:
            h = None
        if use_gate_in_kernel:
            g = None
    return o, final_state, g, Aqk, Akk, w, u, qg, kg, v_new, h, initial_state
