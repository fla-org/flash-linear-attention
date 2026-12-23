# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from fla import backends
from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_bwd_dhu, chunk_gated_delta_rule_fwd_h
from fla.ops.common.gate import chunk_gate_cumsum_bwd, chunk_gate_cumsum_fwd
from fla.ops.cp.chunk_delta_h import chunk_gated_delta_rule_bwd_dhu_pre_process, expand_h0
from fla.ops.gdn2.chunk_bwd_intra import chunk_gdn2_bwd_intra
from fla.ops.gdn2.chunk_bwd_wy import chunk_gdn2_bwd_wy_dqkg
from fla.ops.gdn2.chunk_fwd_wy import chunk_gdn2_fwd_wy
from fla.ops.kda.chunk_bwd_o import chunk_kda_bwd_dAv
from fla.ops.utils.constant import RCP_LN2
from fla.utils import get_device_arch

if TYPE_CHECKING:
    from fla.ops.cp import FLACPContext


def chunk_gdn2_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    b: torch.Tensor,
    w_gate: torch.Tensor,
    Aqk: torch.Tensor,
    Akk: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None,
    do: torch.Tensor,
    dht: torch.Tensor | None,
    g: torch.Tensor | None = None,
    g_org: torch.Tensor | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 64,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    use_gate_in_kernel: bool = False,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    state_v_first: bool = False,
    w_wy: torch.Tensor | None = None,
    u_wy: torch.Tensor | None = None,
    qg: torch.Tensor | None = None,
    kg: torch.Tensor | None = None,
    v_new: torch.Tensor | None = None,
    h: torch.Tensor | None = None,
    disable_recompute: bool = False,
    cp_context: FLACPContext | None = None,
    dg_dtype: torch.dtype | None = None,
):
    """End-to-end GDN-2 backward.

    Returns (dq, dk, dv, db, dw, dg, dh0, dA, dbias). ``db`` has
    shape [B, T, H, K] (channel-wise erase gate); ``dw`` has shape [B, T, H, V]
    (channel-wise write gate).
    """
    if cp_context is not None:
        # If CP was used, the initial_state is guaranteed to have been populated in the fwd
        # Restore the full initial_state tensor from the compressed version.
        # Only the first sequence's state is non-zero as it's the only one that could be cross-rank.
        initial_state = expand_h0(initial_state, context=cp_context)

    if not disable_recompute:
        if use_gate_in_kernel:
            g = chunk_gate_cumsum_fwd(
                g=g_org,
                A_log=A_log,
                dt_bias=dt_bias,
                chunk_size=chunk_size,
                scale=RCP_LN2,
                lower_bound=lower_bound,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                use_gate=True,
            )
        w_wy, u_wy, qg, kg = chunk_gdn2_fwd_wy(
            k=k,
            v=v,
            b=b,
            w_gate=w_gate,
            A=Akk,
            q=q,
            gk=g,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        h, v_new, _ = chunk_gated_delta_rule_fwd_h(
            k=kg,
            w=w_wy,
            u=u_wy,
            gk=g,
            initial_state=initial_state,
            output_final_state=False,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=chunk_size,
            state_v_first=state_v_first,
        )

    dAqk, dv = chunk_kda_bwd_dAv(
        q=q,
        k=k,
        v=v_new,
        do=do,
        A=Aqk,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
    )

    if cp_context is not None:
        # initial_state is None in the CP mode
        # We only need to compute dht of current rank and pass it to the backward kernel
        dht, initial_state = chunk_gated_delta_rule_bwd_dhu_pre_process(
            q=qg,
            k=kg,
            w=w_wy,
            do=do,
            dv=dv,
            gk=g,
            scale=scale,
            cu_seqlens=cu_seqlens,
            dht=dht,
            initial_state=initial_state,
            context=cp_context,
            chunk_size=chunk_size,
            state_v_first=state_v_first,
        )

    # The masked V-first recurrence needs 232 KiB for four key slabs at BV64 on 910.
    # Use the K-first tile selector for this state gradient and restore the caller's layout.
    transpose_state = (
        state_v_first and k.shape[-1] == 256 and v.shape[-1] > 64 and v.shape[-1] % 64 == 0
        and (cu_seqlens is not None or k.shape[1] % chunk_size != 0)
        and k.device.type == 'npu' and get_device_arch().lower().startswith(('ascend910b', 'ascend910_93'))
    )
    if transpose_state:
        if initial_state is not None:
            initial_state = initial_state.transpose(-1, -2).contiguous()
        if dht is not None:
            dht = dht.transpose(-1, -2).contiguous()
    bwd_dhu = chunk_gated_delta_rule_bwd_dhu
    if (
        k.shape[-1] == v.shape[-1] == 32 and chunk_size == 64 and k.shape[1] >= 256 and k.shape[1] % 64 == 0
        and cu_seqlens is None and not state_v_first and k.device.type == 'npu' and k.dtype == torch.bfloat16
        and not backends._DISPATCH_DISABLED and get_device_arch().lower().startswith('ascend910_93')
        and all(x.dtype == torch.float32 and x.is_contiguous() for x in (qg, kg, w_wy, dv, g))
        and do.is_contiguous() and do.dtype == torch.bfloat16
        and all(x is None or x.is_contiguous() for x in (initial_state, dht))
    ):
        from fla.ops.gdn2.backends.triton_ascend.chunk_dense import bwd_state_k32

        bwd_dhu = bwd_state_k32
    dh, dh0, dv = bwd_dhu(
        q=qg,
        k=kg,
        w=w_wy,
        do=do,
        dv=dv,
        gk=g,
        h0=initial_state,
        dht=dht,
        scale=scale,
        state_v_first=state_v_first and not transpose_state,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
    )

    if transpose_state:
        dh = dh.transpose(-1, -2).contiguous()
        if dh0 is not None:
            dh0 = dh0.transpose(-1, -2).contiguous()

    dq, dk, dv, db, dw, dg, dAkk = chunk_gdn2_bwd_wy_dqkg(
        q=q,
        k=k,
        v=v,
        v_new=v_new,
        g=g,
        b=b,
        w_gate=w_gate,
        A=Akk,
        h=h,
        do=do,
        dh=dh,
        dv=dv,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
        state_v_first=state_v_first,
    )

    dq, dk, db, dg = chunk_gdn2_bwd_intra(
        q=q,
        k=k,
        g=g,
        b=b,
        dAqk=dAqk,
        dAkk=dAkk,
        dq=dq,
        dk=dk,
        db=db,
        dg=dg,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
        safe_gate=safe_gate,
    )

    store_dg_bf16 = (
        not use_gate_in_kernel and cu_seqlens is None and k.dtype == dg_dtype == torch.bfloat16
        and k.device.type == 'npu' and not backends._DISPATCH_DISABLED
        and get_device_arch().lower().startswith('ascend910_93')
    )
    dg, dA, dbias = chunk_gate_cumsum_bwd(
        dg=dg,
        g=g_org,
        A_log=A_log,
        dt_bias=dt_bias,
        chunk_size=chunk_size,
        lower_bound=lower_bound,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        output_dtype=dg_dtype if store_dg_bf16 else None,
        use_gate=use_gate_in_kernel,
    )

    return dq, dk, dv, db, dw, dg, dh0, dA, dbias
