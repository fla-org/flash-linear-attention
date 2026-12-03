# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from inspect import unwrap

import torch
import triton

from fla import backends
from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h
from fla.ops.common.gate import chunk_gate_cumsum_fwd
from fla.ops.cp import FLACPContext
from fla.ops.cp.chunk_delta_h import chunk_gated_delta_rule_fwd_h_pre_process, compress_h0
from fla.ops.gla.chunk import chunk_gla_fwd_o_gk
from fla.ops.kda.chunk_fwd_h import chunk_kda_fwd_h_o
from fla.ops.kda.chunk_fwd_intra import chunk_kda_fwd_intra
from fla.ops.kda.chunk_fwd_wy import chunk_kda_fwd_intra_wy, chunk_kda_fwd_intra_wy_safe
from fla.ops.utils.constant import RCP_LN2
from fla.utils import IS_NVIDIA, IS_NVIDIA_BLACKWELL, IS_NVIDIA_HOPPER, IS_TF32_SUPPORTED

FWD_SAFE_MAX_CHUNKS = 1280 if IS_NVIDIA_BLACKWELL else 1024


def chunk_kda_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    output_final_state: bool,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    use_gate_in_kernel: bool = False,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    disable_recompute: bool = False,
    return_intermediate_states: bool = False,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_offsets: torch.LongTensor | None = None,
    chunk_size: int = 64,
    cp_context: FLACPContext | None = None,
    use_graph: bool = False,
):
    B, T, _, K = q.shape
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
    # hopper 4-warp h_o stays faster across all chunk counts for K <= 128;
    # blackwell caps h_o to 2 warps on triton < 3.8, so split h + o catches up at high chunk counts
    fuse_h_o = (
        can_fuse
        and cp_context is None
        and not disable_recompute
        and not return_intermediate_states
        and K <= 128
        and (IS_NVIDIA_HOPPER or num_chunks <= (4096 if K <= 64 else 2048))
    )
    if fuse_h_o and not backends._DISPATCH_DISABLED:
        fwd_h_registry = backends._function_registries.get(unwrap(chunk_gated_delta_rule_fwd_h))
        if fwd_h_registry is not None and any(
            backend.is_available()
            and backend.is_enabled()
            and backend.get_implementation('chunk_gated_delta_rule_fwd_h') is not None
            and backend.verify(
                'chunk_gated_delta_rule_fwd_h',
                k=k,
                w=k,
                u=v,
                gk=g,
                initial_state=initial_state,
                output_final_state=output_final_state,
                chunk_size=chunk_size,
                state_v_first=state_v_first,
                cu_seqlens=cu_seqlens,
                cu_seqlens_cpu=cu_seqlens_cpu,
                chunk_indices=chunk_indices,
                chunk_offsets=chunk_offsets,
            )[0]
            for backend in fwd_h_registry._get_sorted_backends()
        ):
            fuse_h_o = False
    fuse_intra_wy_safe = (
        fuse_h_o
        and safe_gate
        and chunk_size == 64
        and K <= 64
        and num_chunks <= FWD_SAFE_MAX_CHUNKS
    )
    fuse_intra_wy = (
        can_fuse
        and not fuse_intra_wy_safe
        and chunk_size == 64
        and K <= 128
        and num_chunks <= (2048 if (K <= 64 or safe_gate) else 1024)
    )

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
            use_gate_in_kernel=use_gate_in_kernel,
            lower_bound=lower_bound,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=chunk_size,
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
                safe_gate=safe_gate,
                store_qg=disable_recompute or fuse_h_o,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                chunk_size=chunk_size,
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

    if fuse_h_o:
        o, final_state = chunk_kda_fwd_h_o(
            q=qg,
            k=kg,
            w=w,
            u=u,
            Aqk=Aqk,
            gk=g,
            gk_last=gk_last,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
            chunk_offsets=chunk_offsets,
            chunk_size=chunk_size,
        )
        h, v_new = None, None
    else:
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

    if not disable_recompute:
        w, u, qg, kg, v_new = None, None, None, None, None
        if not return_intermediate_states:
            h = None
        if use_gate_in_kernel:
            g = None
    return o, final_state, g, Aqk, Akk, w, u, qg, kg, v_new, h, initial_state
