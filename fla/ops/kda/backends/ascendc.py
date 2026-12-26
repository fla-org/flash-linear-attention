# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Opt-in Ascend C KDA adapters backed by a source-built ``fla_npu`` provider."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch

from fla.backends import AscendCBackend, register
from fla.modules.norm.l2norm import l2norm_bwd
from fla.ops.kda.chunk_bwd import chunk_kda_bwd
from fla.ops.kda.chunk_fwd import chunk_kda_fwd
from fla.ops.kda.fused_recurrent import fused_recurrent_kda_fwd

if TYPE_CHECKING:
    from fla.ops.cp import FLACPContext


def _host_ints(value, fallback=None):
    source = fallback if fallback is not None else value
    if source is None:
        return None
    if hasattr(source, 'detach'):
        source = source.detach().reshape(-1).cpu().tolist()
    flat: list[int] = []
    for item in source:
        if isinstance(item, (list, tuple)):
            flat.extend(int(sub) for sub in item)
        else:
            flat.append(int(item))
    return tuple(flat)


def _swap_seq_head(tensor: torch.Tensor | None, role: str) -> torch.Tensor | None:
    if tensor is None:
        return None
    if tensor.ndim != 4:
        raise RuntimeError(f'AscendC KDA expected rank-4 {role} tensor, got rank {tensor.ndim}')
    return tensor.permute(0, 2, 1, 3).contiguous()


def _promote_fp32(tensor: torch.Tensor | None) -> torch.Tensor | None:
    if tensor is None:
        return None
    return tensor.float() if tensor.dtype != torch.float32 else tensor


def _chunk_kda_fwd_verifier(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None,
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
) -> tuple[bool, str | None]:
    if q.device.type != 'npu':
        return False, 'AscendC KDA forward requires NPU tensors'
    if chunk_size not in (32, 64):
        return False, f'AscendC KDA forward supports chunk_size 32 or 64, got {chunk_size}'
    if cp_context is not None:
        return False, 'AscendC KDA forward defers CP orchestration to staged dispatch'
    if use_graph or chunk_offsets is not None:
        return False, 'AscendC KDA forward requires host chunk metadata and is not graph-capturable'
    if (
        cu_seqlens is not None
        and torch.is_inference_mode_enabled()
        and os.environ.get('FLA_INTRACARD_CP', '0') != '0'
    ):
        return False, 'AscendC KDA forward defers intra-card CP to staged dispatch'
    return True, None


@register(chunk_kda_fwd, backend=AscendCBackend, verifier=_chunk_kda_fwd_verifier, env_var='FLA_KDA_ASCENDC')
def _chunk_kda_fwd_ascendc(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None,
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
    from fla_npu.ops.ascendc import chunk_kda_fwd as npu_chunk_kda_fwd

    outputs = list(
        npu_chunk_kda_fwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            chunk_size=chunk_size,
            layout='BSND',
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=_host_ints(cu_seqlens, cu_seqlens_cpu),
            chunk_indices=_host_ints(chunk_indices),
            safe_gate=safe_gate,
            lower_bound=lower_bound,
            use_gate_in_kernel=use_gate_in_kernel,
            A_log=_promote_fp32(A_log),
            dt_bias=_promote_fp32(dt_bias),
            disable_recompute=disable_recompute,
            return_intermediate_states=return_intermediate_states,
            state_v_first=state_v_first,
            use_exp2=True,
        )
    )
    if len(outputs) != 12:
        raise RuntimeError(f'fla_npu chunk_kda_fwd returned {len(outputs)} values; expected 12')
    # fla_npu returns saved token intermediates [2:10] in head-major BNSD layout.
    for index in range(2, 10):
        outputs[index] = _swap_seq_head(outputs[index], 'intermediate')
    return tuple(outputs)


def _chunk_kda_bwd_verifier(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    Aqk: torch.Tensor,
    Akk: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None,
    do: torch.Tensor,
    dht: torch.Tensor | None,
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
) -> tuple[bool, str | None]:
    if q.device.type != 'npu':
        return False, 'AscendC KDA backward requires NPU tensors'
    if do is None:
        return False, 'AscendC KDA backward requires non-None do'
    if chunk_size not in (32, 64):
        return False, f'AscendC KDA backward supports chunk_size 32 or 64, got {chunk_size}'
    if cp_context is not None:
        return False, 'AscendC KDA backward defers CP orchestration to staged dispatch'
    if use_graph or chunk_offsets is not None:
        return False, 'AscendC KDA backward does not consume static graph buffers or chunk_offsets'
    return True, None


@register(chunk_kda_bwd, backend=AscendCBackend, verifier=_chunk_kda_bwd_verifier, env_var='FLA_KDA_ASCENDC')
def _chunk_kda_bwd_ascendc(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    Aqk: torch.Tensor,
    Akk: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None,
    do: torch.Tensor,
    dht: torch.Tensor | None,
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
    from fla_npu.ops.ascendc import chunk_kda_bwd as npu_chunk_kda_bwd

    dq, dk, dv, db, dg, dh0, dA, dbias = npu_chunk_kda_bwd(
        q=q,
        k=k,
        v=v,
        beta=beta,
        gk=_swap_seq_head(g, 'saved'),
        Aqk=_swap_seq_head(Aqk, 'saved'),
        Akk=_swap_seq_head(Akk, 'saved'),
        w=_swap_seq_head(w, 'saved'),
        qg=_swap_seq_head(qg, 'saved'),
        kg=_swap_seq_head(kg, 'saved'),
        v_new=_swap_seq_head(v_new, 'saved'),
        h=h,
        d_o=do,
        scale=scale,
        raw_g=g_org if use_gate_in_kernel else None,
        A_log=_promote_fp32(A_log),
        dt_bias=_promote_fp32(dt_bias),
        initial_state=initial_state,
        dht=dht,
        cu_seqlens=_host_ints(cu_seqlens),
        chunk_indices=_host_ints(chunk_indices),
        chunk_size=chunk_size,
        safe_gate=safe_gate,
        lower_bound=-5.0 if lower_bound is None else lower_bound,
        use_gate_in_kernel=use_gate_in_kernel,
        disable_recompute=disable_recompute,
        use_exp2=True,
        state_v_first=state_v_first,
        layout='BSND',
        use_beta_sigmoid_in_kernel=False,
        allow_neg_eigval=False,
    )
    # apply l2norm backward externally so q/k stay in BSND layout without rstd format mismatch.
    if q_rstd is not None and k_rstd is not None:
        dq = l2norm_bwd(q, q_rstd, dq)
        dk = l2norm_bwd(k, k_rstd, dk)
    elif output_dtype is not None:
        dq = dq.to(output_dtype)
        dk = dk.to(output_dtype)
    return dq, dk, dv, db, dg, dh0, dA, dbias


def _fused_recurrent_kda_fwd_verifier(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    scale: float | None = None,
    output_final_state: bool = False,
    inplace_final_state: bool = True,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    ssm_state_indices: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    use_gate_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    lower_bound: float | None = None,
    out: torch.Tensor | None = None,
    **kwargs,
) -> tuple[bool, str | None]:
    if q.device.type != 'npu':
        return False, 'AscendC recurrent KDA requires NPU tensors'
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        return False, 'AscendC recurrent KDA requires 4D BSND tensors'
    if inplace_final_state and initial_state is None:
        return False, 'inplace_final_state=True requires initial_state'
    return True, None


@register(
    fused_recurrent_kda_fwd,
    backend=AscendCBackend,
    verifier=_fused_recurrent_kda_fwd_verifier,
    env_var='FLA_KDA_ASCENDC',
)
def _fused_recurrent_kda_fwd_ascendc(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    scale: float | None = None,
    output_final_state: bool = False,
    inplace_final_state: bool = True,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    ssm_state_indices: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    use_gate_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    lower_bound: float | None = None,
    out: torch.Tensor | None = None,
    **kwargs,
):
    from fla_npu.ops.ascendc import recurrent_kda as npu_recurrent_kda

    batch, _, _, key_dim = k.shape
    hv, value_dim = v.shape[2], v.shape[3]
    num_seqs = batch if cu_seqlens is None else len(cu_seqlens) - 1
    if scale is None:
        scale = float(key_dim) ** -0.5

    if initial_state is None:
        state_shape = (num_seqs, hv, value_dim, key_dim) if state_v_first else (num_seqs, hv, key_dim, value_dim)
        init_state = torch.zeros(state_shape, dtype=torch.float32, device=q.device)
    elif not inplace_final_state and initial_state.dtype != torch.float32:
        init_state = initial_state.to(torch.float32)
    else:
        init_state = initial_state

    if A_log is not None and A_log.ndim == 0 and hv == 1:
        A_log = A_log.reshape(1)
    if ssm_state_indices is not None and not ssm_state_indices.is_contiguous():
        ssm_state_indices = ssm_state_indices.contiguous()
    out_buf = out if out is not None else (torch.zeros_like(v) if cu_seqlens is not None else None)

    empty_cu_cpu = cu_seqlens is not None and cu_seqlens.device.type == 'cpu' and int(cu_seqlens[-1].item()) == 0
    empty_indexed = ssm_state_indices is not None and (
        ssm_state_indices.numel() == 0
        or (v.shape[1] == 1 and cu_seqlens is not None and cu_seqlens.numel() == 2 and int(cu_seqlens[-1].item()) == 0)
    )
    if v.shape[1] == 0 or empty_cu_cpu or empty_indexed:
        attn_out = out_buf if out_buf is not None else torch.zeros_like(v)
        final_state = initial_state if inplace_final_state else (init_state.clone() if output_final_state else None)
        return attn_out, final_state

    attn_out, final_state = npu_recurrent_kda(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=init_state,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=ssm_state_indices,
        A_log=_promote_fp32(A_log),
        dt_bias=_promote_fp32(dt_bias),
        num_accepted_tokens=num_accepted_tokens,
        layout='BSND',
        scale=scale,
        output_final_state=bool(output_final_state),
        inplace_final_state=bool(inplace_final_state),
        use_qk_l2norm_in_kernel=bool(use_qk_l2norm_in_kernel),
        use_gate_in_kernel=bool(use_gate_in_kernel),
        use_beta_sigmoid_in_kernel=bool(use_beta_sigmoid_in_kernel),
        allow_neg_eigval=bool(allow_neg_eigval),
        safe_gate=bool(use_gate_in_kernel and lower_bound is not None),
        lower_bound=lower_bound,
        state_v_first=bool(state_v_first),
        out=out_buf,
    )
    if inplace_final_state:
        final_state = initial_state
    elif not output_final_state:
        final_state = None
    return attn_out, final_state
