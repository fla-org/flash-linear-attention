# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from functools import cache

import torch
import triton

from fla.modules.norm.l2norm import l2norm_bwd
from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_bwd_dhu, chunk_gated_delta_rule_fwd_h
from fla.ops.common.chunk_o import chunk_bwd_dv_local
from fla.ops.common.gate import chunk_gate_cumsum_bwd, chunk_gate_cumsum_fwd
from fla.ops.cp import FLACPContext
from fla.ops.cp.chunk_delta_h import chunk_gated_delta_rule_bwd_dhu_pre_process, expand_h0
from fla.ops.kda.chunk_bwd_h import chunk_kda_bwd_dhu_dv
from fla.ops.kda.chunk_bwd_intra import chunk_kda_bwd_intra
from fla.ops.kda.chunk_bwd_o import chunk_kda_bwd_dAv
from fla.ops.kda.chunk_bwd_wy import chunk_kda_bwd_wy_dqkg, chunk_kda_bwd_wy_dqkg_intra_safe
from fla.ops.kda.chunk_fwd_wy import chunk_kda_fwd_wy
from fla.ops.utils.constant import RCP_LN2
from fla.ops.utils.graph import get_static_buffer
from fla.utils import IS_NVIDIA_BLACKWELL, IS_NVIDIA_HOPPER, IS_TF32_SUPPORTED

BWD_SAFE_MAX_CHUNKS = 1280 if IS_NVIDIA_BLACKWELL else 1024


@cache
def _cp_bwd_stream(device: torch.device) -> torch.cuda.Stream:
    return torch.cuda.Stream(device=device)


def chunk_kda_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    Aqk: torch.Tensor,
    Akk: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    do: torch.Tensor,
    dht: torch.Tensor,
    g: torch.Tensor | None = None,
    g_org: torch.Tensor | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    q_rstd: torch.Tensor | None = None,
    k_rstd: torch.Tensor | None = None,
    w: torch.Tensor | None = None,
    u: torch.Tensor | None = None,
    qg: torch.Tensor | None = None,
    kg: torch.Tensor | None = None,
    v_new: torch.Tensor | None = None,
    h: torch.Tensor | None = None,
    use_gate_in_kernel: bool = False,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    disable_recompute: bool = False,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_offsets: torch.LongTensor | None = None,
    chunk_size: int = 64,
    cp_context: FLACPContext | None = None,
    use_graph: bool = False,
    output_dtype: torch.dtype | None = None,
    **kwargs,
):
    B, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[-1]
    G = HV // H
    N = B if cu_seqlens is None else max(1, len(cu_seqlens) - 1)
    NT = (
        triton.cdiv(T, chunk_size)
        if cu_seqlens is None
        else (len(chunk_indices) if chunk_indices is not None else triton.cdiv(T, chunk_size) + N)
    )
    NV = triton.cdiv(V, 32)
    num_chunks = B * NT * HV
    use_qk_l2norm = q_rstd is not None and k_rstd is not None

    can_fuse = (
        IS_TF32_SUPPORTED
        and cp_context is None
        and q.dtype in (torch.bfloat16, torch.float16)
        and q.dtype == k.dtype == v.dtype == do.dtype
    )
    fuse_dhu_dv = (
        can_fuse
        and K <= 128
        and (
            (K <= 64 or num_chunks <= 3072 or N * HV * NV >= 256)
            if IS_NVIDIA_HOPPER
            else num_chunks <= (3072 if K <= 64 else 2048)
        )
    )
    fuse_wy_intra_safe = (
        fuse_dhu_dv
        and safe_gate
        and chunk_size == 64
        and K <= 64
        and V <= 64
        and num_chunks <= BWD_SAFE_MAX_CHUNKS
    )
    fuse_l2norm = fuse_wy_intra_safe and use_qk_l2norm and HV == H

    if cp_context is not None:
        # Restore the full initial_state tensor from the compressed version.
        # Only the first sequence's state is non-zero as it's the only one that could be cross-rank.
        initial_state = expand_h0(initial_state, context=cp_context)

    cp_stream = None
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
                use_graph=use_graph,
            )
        w, u, qg, kg = chunk_kda_fwd_wy(
            k=k,
            v=v,
            beta=beta,
            A=Akk,
            gk=g,
            q=q,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            use_graph=use_graph,
        )
        if (
            cp_context is not None and cp_context.group is not None and not use_graph
            and IS_TF32_SUPPORTED and q.is_cuda and q.dtype == k.dtype == v.dtype == do.dtype == torch.bfloat16
            and K == V == 128 and chunk_size == 64 and T >= 2048
        ):
            current_stream = torch.cuda.current_stream(q.device)
            cp_stream = _cp_bwd_stream(q.device)
            cp_stream.wait_stream(current_stream)
            with torch.cuda.stream(cp_stream):
                boundary_dv = chunk_bwd_dv_local(
                    q=q, k=k, do=do, A=Aqk, scale=scale, cu_seqlens=cu_seqlens,
                    chunk_size=chunk_size, chunk_indices=chunk_indices,
                )
                dht, _ = chunk_gated_delta_rule_bwd_dhu_pre_process(
                    q=qg,
                    k=kg,
                    w=w,
                    do=do,
                    dv=boundary_dv,
                    gk=g,
                    scale=scale,
                    state_v_first=state_v_first,
                    cu_seqlens=cu_seqlens,
                    dht=dht,
                    initial_state=initial_state,
                    context=cp_context,
                    chunk_size=chunk_size,
                    use_graph=use_graph,
                )
                del boundary_dv
        h, v_new, _ = chunk_gated_delta_rule_fwd_h(
            k=kg,
            w=w,
            u=u,
            gk=g,
            initial_state=initial_state,
            output_final_state=False,
            chunk_size=chunk_size,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
        )
        del u

    if fuse_dhu_dv:
        dh, dh0, dv = chunk_kda_bwd_dhu_dv(
            q=qg,
            k=kg,
            w=w,
            Aqk=Aqk,
            gk=g,
            do=do,
            scale=scale,
            h0=initial_state,
            dht=dht,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
            chunk_size=chunk_size,
            use_graph=use_graph,
        )
        del w, qg, kg
        if fuse_wy_intra_safe:
            dq, dk, dv, db, dg, dA, dbias = chunk_kda_bwd_wy_dqkg_intra_safe(
                q=q,
                k=k,
                v=v,
                v_new=v_new,
                g=g,
                beta=beta,
                A=Akk,
                h=h,
                do=do,
                dh=dh,
                dv=dv,
                g_org=g_org if use_gate_in_kernel else None,
                A_log=A_log,
                dt_bias=dt_bias,
                q_rstd=q_rstd if fuse_l2norm else None,
                k_rstd=k_rstd if fuse_l2norm else None,
                scale=scale,
                lower_bound=lower_bound,
                state_v_first=state_v_first,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                chunk_size=chunk_size,
                use_graph=use_graph,
                output_dtype=q.dtype if fuse_l2norm else output_dtype,
            )
            del v_new, h, dh, g
            if use_qk_l2norm and not fuse_l2norm:
                dq = l2norm_bwd(q, q_rstd, dq)
                dk = l2norm_bwd(k, k_rstd, dk)
            return dq, dk, dv, db, dg, dh0, dA, dbias

        dAqk = (
            get_static_buffer("dAv_dA", tuple(Aqk.shape), torch.float, Aqk.device)
            if use_graph
            else torch.empty_like(Aqk, dtype=torch.float)
        )
    else:
        # dAqk = do @ v.T, dv = A @ do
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
            use_graph=use_graph,
        )

        if cp_stream is not None:
            current_stream.wait_stream(cp_stream)
            dht.record_stream(current_stream)
            initial_state = None
        elif cp_context is not None:
            # initial_state is None in the CP mode
            # We only need to compute dht of current rank and pass it to the backward kernel
            dht, initial_state = chunk_gated_delta_rule_bwd_dhu_pre_process(
                q=qg,
                k=kg,
                w=w,
                do=do,
                dv=dv,
                gk=g,
                scale=scale,
                state_v_first=state_v_first,
                cu_seqlens=cu_seqlens,
                dht=dht,
                initial_state=initial_state,
                context=cp_context,
                chunk_size=chunk_size,
                use_graph=use_graph,
            )

        dh, dh0, dv = chunk_gated_delta_rule_bwd_dhu(
            q=qg,
            k=kg,
            w=w,
            do=do,
            dv=dv,
            gk=g,
            h0=initial_state,
            dht=dht,
            scale=scale,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
            use_graph=use_graph,
        )
        del w, qg, kg

    dq, dk, dv, db, dg, dAkk = chunk_kda_bwd_wy_dqkg(
        q=q,
        k=k,
        v=v,
        v_new=v_new,
        g=g,
        beta=beta,
        A=Akk,
        h=h,
        do=do,
        dh=dh,
        dv=dv,
        dAqk=dAqk if fuse_dhu_dv else None,
        scale=scale,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
        use_graph=use_graph,
    )
    del v_new, h, dh

    dq, dk, db, dg = chunk_kda_bwd_intra(
        q=q,
        k=k,
        g=g,
        beta=beta,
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
        use_graph=use_graph,
        output_dtype=output_dtype if HV == H else None,
    )
    del dAqk, dAkk, g

    # For GVA, reduce dq and dk from [B, T, HV, K] back to [B, T, H, K]
    if HV > H:
        dq = dq.view(*dq.shape[:2], H, G, dq.shape[-1]).sum(dim=3)
        dk = dk.view(*dk.shape[:2], H, G, dk.shape[-1]).sum(dim=3)

    if use_qk_l2norm:
        dq = l2norm_bwd(q, q_rstd, dq)
        dk = l2norm_bwd(k, k_rstd, dk)

    dg, dA, dbias = chunk_gate_cumsum_bwd(
        dg=dg,
        g=g_org,
        A_log=A_log,
        dt_bias=dt_bias,
        chunk_size=chunk_size,
        lower_bound=lower_bound,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        use_gate=use_gate_in_kernel,
        use_graph=use_graph,
    )

    return dq, dk, dv, db, dg, dh0, dA, dbias
