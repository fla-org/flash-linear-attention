# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from collections.abc import Callable

import torch

from fla.backends import dispatch
from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_bwd_dhu, chunk_gated_delta_rule_fwd_h
from fla.ops.common.chunk_o import chunk_bwd_dv_local
from fla.ops.common.gate import chunk_gate_cumsum_bwd
from fla.ops.cp import FLACPContext
from fla.ops.cp.chunk_delta_h import chunk_gated_delta_rule_bwd_dhu_pre_process, expand_h0
from fla.ops.gated_delta_rule.chunk_bwd_wy import chunk_gated_delta_rule_bwd_wy_dqkg
from fla.ops.gated_delta_rule.chunk_fwd_wy import chunk_gated_delta_rule_fwd_wy


@dispatch
def _split_wy_backward() -> tuple[Callable, Callable] | None:
    """Return separate state and WY gradient stages for backends that implement both."""
    return None


def chunk_gated_delta_rule_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None,
    do: torch.Tensor,
    dht: torch.Tensor | None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    cp_context: FLACPContext | None = None,
    chunk_indices: torch.LongTensor | None = None,
    use_gate_in_kernel: bool = False,
    g_input: torch.Tensor | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    chunk_size: int = 64,
    w: torch.Tensor | None = None,
    v_new: torch.Tensor | None = None,
    h: torch.Tensor | None = None,
):
    # w, v_new, and h are the forward intermediates saved when `disable_recompute=True`
    if h is None:
        w, u = chunk_gated_delta_rule_fwd_wy(
            k=k,
            v=v,
            beta=beta,
            A=A,
            g=g,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )

    if cp_context is not None:
        initial_state = expand_h0(initial_state, context=cp_context)

    if h is None:
        h, v_new, _ = chunk_gated_delta_rule_fwd_h(
            k=k,
            w=w,
            u=u,
            g=g,
            initial_state=initial_state,
            output_final_state=False,
            chunk_size=chunk_size,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        del u
    dv = chunk_bwd_dv_local(
        q=q,
        k=k,
        do=do,
        g=g,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
    )

    if cp_context is not None:
        dht, initial_state = chunk_gated_delta_rule_bwd_dhu_pre_process(
            q=q,
            k=k,
            w=w,
            do=do,
            dv=dv,
            g=g,
            scale=scale,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
            dht=dht,
            initial_state=initial_state,
            context=cp_context,
            chunk_size=chunk_size,
        )

    dh, dh0, dv = chunk_gated_delta_rule_bwd_dhu(
        q=q,
        k=k,
        w=w,
        do=do,
        dv=dv,
        g=g,
        h0=initial_state,
        dht=dht,
        scale=scale,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
    )
    del w
    stages = _split_wy_backward()
    if stages is None:
        dq, dk, dv, db, dg = chunk_gated_delta_rule_bwd_wy_dqkg(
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
            scale=scale,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
        )
    else:
        state_grads, wy_grads = stages
        dq, dk, dw, dg = state_grads(
            q=q,
            k=k,
            v_new=v_new,
            g=g,
            h=h,
            do=do,
            dh=dh,
            dv=dv,
            scale=scale,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
        )
        # release the state history before allocating the WY workspace
        del h, dh, v_new
        dk, dv, db, dg = wy_grads(
            k=k,
            v=v,
            g=g,
            beta=beta,
            A=A,
            dw=dw,
            dv=dv,
            dk=dk,
            dg=dg,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        del dw
    dg, dA_log, ddt_bias = chunk_gate_cumsum_bwd(
        dg=dg,
        g=g_input,
        A_log=A_log,
        dt_bias=dt_bias,
        chunk_size=chunk_size,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        use_gate=use_gate_in_kernel,
    )
    return dq, dk, dv, db, dg, dh0, dA_log, ddt_bias
