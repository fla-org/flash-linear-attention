# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Opt-in Ascend C KDA adapters backed by a source-built ``fla_npu`` provider."""

from __future__ import annotations

import math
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

_FLOAT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_BF16_FP32_DTYPES = (torch.bfloat16, torch.float32)
_INT_DTYPES = (torch.int32, torch.int64)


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


def _same_device(device: torch.device, *tensors: torch.Tensor | None) -> bool:
    return all(t is None or t.device == device for t in tensors)


def _is_valid_state_tensor(
    state: torch.Tensor | None,
    hv: int,
    k_dim: int,
    v_dim: int,
    state_v_first: bool,
    *,
    allowed_dtypes: tuple[torch.dtype, ...] = (torch.float32,),
) -> bool:
    if state is None:
        return True
    if state.ndim != 4 or state.dtype not in allowed_dtypes or state.shape[0] <= 0 or state.shape[1] != hv:
        return False
    expected_tail = (v_dim, k_dim) if state_v_first else (k_dim, v_dim)
    return tuple(state.shape[2:]) == expected_tail


def _verify_chunk_kda_common(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None,
    A_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    use_gate_in_kernel: bool,
    safe_gate: bool,
    lower_bound: float | None,
    disable_recompute: bool,
    state_v_first: bool,
    cu_seqlens: torch.LongTensor | None,
    chunk_offsets: torch.LongTensor | None,
    chunk_size: int,
    cp_context: FLACPContext | None,
    use_graph: bool,
    *,
    require_bwd_compat: bool,
) -> tuple[str | None, str | None]:
    if q.device.type != 'npu':
        return None, 'AscendC KDA requires NPU tensors'
    arch = AscendCBackend.get_npu_arch(q.device)
    if arch not in ('arch22', 'arch35'):
        return None, f'AscendC KDA requires Ascend 910B/910C/910_93/950, got unsupported device {q.device}'
    if not _same_device(q.device, k, v, beta, initial_state, A_log, dt_bias):
        return None, 'AscendC KDA requires all non-metadata tensors on q.device'
    if cp_context is not None:
        return None, 'AscendC KDA defers CP orchestration to staged dispatch'
    if use_graph or chunk_offsets is not None:
        return None, 'AscendC KDA requires host chunk metadata and is not graph-capturable'
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or beta.ndim != 3:
        return None, 'AscendC KDA requires 4D BSND q/k/v and 3D beta'

    batch, seqlen, hk, k_dim = q.shape
    hv, v_dim = v.shape[2], v.shape[3]
    if (
        tuple(k.shape) != (batch, seqlen, hk, k_dim)
        or tuple(v.shape[:2]) != (batch, seqlen)
        or tuple(beta.shape) != (batch, seqlen, hv)
    ):
        return None, 'AscendC KDA input shapes must match BSND contract'
    if min(batch, seqlen, hk, hv, k_dim, v_dim) <= 0:
        return None, 'AscendC KDA requires positive batch, sequence, head, and feature dimensions'
    if hv < hk or hv % hk != 0:
        return None, f'AscendC KDA requires HV divisible by HK, got HK={hk}, HV={hv}'
    if cu_seqlens is not None and batch != 1:
        return None, f'AscendC KDA varlen requires B=1, got B={batch}'
    if not math.isfinite(float(scale)):
        return None, 'AscendC KDA requires finite scale'
    if lower_bound is not None and not math.isfinite(float(lower_bound)):
        return None, 'AscendC KDA requires finite lower_bound'
    if not use_gate_in_kernel and (A_log is not None or dt_bias is not None):
        return None, 'A_log and dt_bias require use_gate_in_kernel=True'
    if A_log is not None and (A_log.ndim != 1 or A_log.shape[0] != hv):
        return None, f'AscendC KDA expects 1D A_log of length {hv}'
    if dt_bias is not None and dt_bias.numel() != hv * k_dim:
        return None, f'AscendC KDA expects dt_bias with {hv * k_dim} elements'
    if not _is_valid_state_tensor(initial_state, hv, k_dim, v_dim, state_v_first):
        return None, 'AscendC KDA requires FP32 4D initial_state matching [N, HV, K/V, V/K]'
    if q.dtype != k.dtype or q.dtype != v.dtype:
        return None, 'AscendC KDA requires q, k, and v to share the same dtype'

    effective_lb = -5.0 if lower_bound is None else float(lower_bound)
    if arch == 'arch22':
        if chunk_size not in (32, 64):
            return None, f'AscendC KDA on A2/A3 supports chunk_size 32 or 64, got {chunk_size}'
        if q.dtype not in _FLOAT_DTYPES or beta.dtype not in _FLOAT_DTYPES:
            return None, f'AscendC KDA on A2/A3 requires FP16/BF16/FP32 inputs, got q={q.dtype}, beta={beta.dtype}'
        is_kv256 = k_dim == 256 and v_dim == 256
        if not (is_kv256 or (1 <= k_dim <= 128 and 1 <= v_dim <= 128)):
            return None, f'AscendC KDA on A2/A3 supports 1<=K,V<=128 or K=V=256, got K={k_dim}, V={v_dim}'
        if is_kv256:
            if hv != hk:
                return None, f'AscendC KDA KV256 on A2/A3 requires equal heads, got HK={hk}, HV={hv}'
            if chunk_size == 64 and not disable_recompute and use_gate_in_kernel and not safe_gate:
                return None, 'AscendC KDA KV256 C64 recompute with raw gate requires safe_gate=True'
            if chunk_size == 64 and state_v_first and not disable_recompute:
                return None, 'AscendC KDA KV256 C64 recompute requires state_v_first=False'
        if use_gate_in_kernel and safe_gate:
            if is_kv256 and not (effective_lb < 0.0):
                return None, f'AscendC KDA KV256 safe_gate requires lower_bound < 0, got {effective_lb}'
            if not is_kv256 and chunk_size == 64 and not (-5.0 <= effective_lb < 0.0):
                return None, f'AscendC KDA safe_gate requires -5 <= lower_bound < 0, got {effective_lb}'
        return arch, None

    # arch35 (Ascend 950 / A5): chunk_size=32 requires fused norm/sigmoid that ChunkKDAFunction runs externally.
    if chunk_size != 64:
        return None, f'AscendC KDA on A5 supports chunk_size=64 only, got {chunk_size}'
    if hv != hk:
        return None, f'AscendC KDA on A5 requires equal heads, got HK={hk}, HV={hv}'
    if beta.dtype not in _BF16_FP32_DTYPES:
        return None, f'AscendC KDA on A5 requires BF16/FP32 beta, got {beta.dtype}'
    if require_bwd_compat:
        if k_dim != 128 or v_dim != 128:
            return None, f'AscendC KDA training on A5 requires K=V=128, got K={k_dim}, V={v_dim}'
        if q.dtype != torch.bfloat16:
            return None, f'AscendC KDA training on A5 requires BF16 q/k/v, got {q.dtype}'
        if not (use_gate_in_kernel and safe_gate) or A_log is None:
            return None, 'AscendC KDA training on A5 requires use_gate_in_kernel=True, safe_gate=True, and A_log'
        if not (-5.0 <= effective_lb < 0.0):
            return None, f'AscendC KDA on A5 requires -5 <= lower_bound < 0, got {effective_lb}'
        if state_v_first:
            return None, 'AscendC KDA training on A5 requires state_v_first=False'
        if initial_state is not None:
            return None, 'AscendC KDA training on A5 does not support initial_state'
        if not disable_recompute and (hv > 256 or hv % 8 != 0):
            return None, f'AscendC KDA recompute on A5 requires H<=256 and H%8==0, got H={hv}'
    else:
        if k_dim != v_dim or k_dim not in (64, 128):
            return None, f'AscendC KDA inference on A5 requires K=V in {{64, 128}}, got K={k_dim}, V={v_dim}'
        if q.dtype not in (torch.bfloat16, torch.float16):
            return None, f'AscendC KDA inference on A5 requires BF16/FP16 q/k/v, got {q.dtype}'
        if use_gate_in_kernel and A_log is None:
            return None, 'AscendC KDA on A5 requires A_log when use_gate_in_kernel=True'
        if use_gate_in_kernel and safe_gate and not (-5.0 <= effective_lb < 0.0):
            return None, f'AscendC KDA on A5 requires -5 <= lower_bound < 0, got {effective_lb}'
    return arch, None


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
    # keep forward and backward acceptance symmetric in grad-enabled runs so saved caches stay compatible.
    require_bwd = torch.is_grad_enabled() and not return_intermediate_states
    arch, reason = _verify_chunk_kda_common(
        q=q,
        k=k,
        v=v,
        beta=beta,
        scale=scale,
        initial_state=initial_state,
        A_log=A_log,
        dt_bias=dt_bias,
        use_gate_in_kernel=use_gate_in_kernel,
        safe_gate=safe_gate,
        lower_bound=lower_bound,
        disable_recompute=disable_recompute,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        chunk_size=chunk_size,
        cp_context=cp_context,
        use_graph=use_graph,
        require_bwd_compat=require_bwd,
    )
    if arch is None:
        return False, reason
    if arch == 'arch35' and require_bwd and output_final_state:
        return False, 'AscendC KDA training on A5 does not support dht from output_final_state=True'
    if g.device != q.device or g.ndim != 4 or tuple(g.shape) != (q.shape[0], q.shape[1], v.shape[2], q.shape[3]):
        return False, 'AscendC KDA forward requires 4D g matching [B, T, HV, K] on q.device'
    allowed_g = _FLOAT_DTYPES if arch == 'arch22' else _BF16_FP32_DTYPES
    if g.dtype not in allowed_g:
        return False, f'AscendC KDA forward does not support g dtype {g.dtype} on {arch}'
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

    # let fla_npu derive canonical chunk_indices from host cu_seqlens to avoid a device-to-host readback.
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
            chunk_indices=None,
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
    arch, reason = _verify_chunk_kda_common(
        q=q,
        k=k,
        v=v,
        beta=beta,
        scale=scale,
        initial_state=initial_state,
        A_log=A_log,
        dt_bias=dt_bias,
        use_gate_in_kernel=use_gate_in_kernel,
        safe_gate=safe_gate,
        lower_bound=lower_bound,
        disable_recompute=disable_recompute,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        chunk_size=chunk_size,
        cp_context=cp_context,
        use_graph=use_graph,
        require_bwd_compat=True,
    )
    if arch is None:
        return False, reason
    if do is None or Aqk is None or Akk is None:
        return False, 'AscendC KDA backward requires non-None do, Aqk, and Akk'
    if not _same_device(q.device, do, dht, Aqk, Akk, g, g_org, w, qg, kg, v_new, h):
        return False, 'AscendC KDA backward requires all non-metadata tensors on q.device'

    batch, seqlen, _, k_dim = q.shape
    hv, v_dim = v.shape[2], v.shape[3]
    if do.ndim != 4 or tuple(do.shape) != (batch, seqlen, hv, v_dim) or do.dtype != v.dtype:
        return False, 'AscendC KDA backward requires do matching v shape and dtype'
    if Aqk.dtype != Akk.dtype:
        return False, 'AscendC KDA backward requires Aqk and Akk to share the same dtype'
    if not _is_valid_state_tensor(dht, hv, k_dim, v_dim, state_v_first):
        return False, 'AscendC KDA backward requires FP32 4D dht matching [N, HV, K/V, V/K]'
    if use_gate_in_kernel:
        if g_org is None or g_org.ndim != 4 or tuple(g_org.shape) != (batch, seqlen, hv, k_dim):
            return False, 'AscendC KDA backward requires 4D g_org matching [B, T, HV, K] when use_gate_in_kernel=True'
        allowed_g = _FLOAT_DTYPES if arch == 'arch22' else _BF16_FP32_DTYPES
        if g_org.dtype not in allowed_g:
            return False, f'AscendC KDA backward does not support g_org dtype {g_org.dtype} on {arch}'
    if g is not None and (g.ndim != 4 or tuple(g.shape) != (batch, seqlen, hv, k_dim)):
        return False, 'AscendC KDA backward requires 4D g matching [B, T, HV, K]'

    if arch == 'arch22':
        if Aqk.dtype != torch.float32 and ((k_dim == 256 and v_dim == 256) or Aqk.dtype != v.dtype):
            return False, f'AscendC KDA backward on A2/A3 rejected Aqk dtype {Aqk.dtype} for v dtype {v.dtype}'
        return True, None

    # arch35 (Ascend 950 / A5) single-layout optimized backward contract.
    if dht is not None:
        return False, 'AscendC KDA backward on A5 does not support dht'
    if Aqk.dtype != torch.bfloat16:
        return False, f'AscendC KDA backward on A5 requires BF16 Aqk/Akk, got {Aqk.dtype}'
    saved = (g, w, qg, kg, v_new, h)
    if disable_recompute:
        if any(tensor is None for tensor in saved):
            return False, 'AscendC KDA backward on A5 with disable_recompute=True requires saved g/w/qg/kg/v_new/h'
        if g.dtype != torch.float32 or any(t.dtype != torch.bfloat16 for t in (w, qg, kg, v_new, h)):
            return False, 'AscendC KDA backward on A5 requires FP32 g and BF16 w/qg/kg/v_new/h'
    elif any(tensor is not None for tensor in saved):
        return False, 'AscendC KDA backward on A5 with recompute requires g/w/qg/kg/v_new/h to be None'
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

    # let fla_npu derive canonical chunk_indices from host cu_seqlens to avoid a device-to-host readback.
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
        chunk_indices=None,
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
    arch = AscendCBackend.get_npu_arch(q.device)
    if arch not in ('arch22', 'arch35', 'arch92'):
        return False, f'AscendC recurrent KDA requires Ascend 910B/910C/910_93/950/960, got {q.device}'
    if not _same_device(
        q.device,
        k,
        v,
        g,
        beta,
        A_log,
        dt_bias,
        initial_state,
        cu_seqlens,
        ssm_state_indices,
        num_accepted_tokens,
        out,
    ):
        return False, 'AscendC recurrent KDA requires all tensors on q.device'
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or g.ndim != 4:
        return False, 'AscendC recurrent KDA requires 4D BSND q/k/v/g tensors'
    if beta.ndim != 3:
        return False, f'AscendC recurrent KDA requires 3D scalar-per-head beta, got {beta.ndim}D'

    batch, seqlen, hk, k_dim = q.shape
    hv, v_dim = v.shape[2], v.shape[3]
    if (
        tuple(k.shape) != (batch, seqlen, hk, k_dim)
        or tuple(v.shape) != (batch, seqlen, hv, v_dim)
        or tuple(g.shape) != (batch, seqlen, hv, k_dim)
        or tuple(beta.shape) != (batch, seqlen, hv)
    ):
        return False, 'AscendC recurrent KDA input shapes must match BSND contract'
    if min(batch, seqlen, hk, hv, k_dim, v_dim) <= 0:
        return False, 'AscendC recurrent KDA requires positive tensor dimensions'
    if hv < hk or hv % hk != 0 or hk > 256 or hv > 256:
        return False, f'AscendC recurrent KDA requires HV % HK == 0 and H/HV <= 256, got HK={hk}, HV={hv}'
    if inplace_final_state and initial_state is None:
        return False, 'inplace_final_state=True requires initial_state'
    if allow_neg_eigval and not use_beta_sigmoid_in_kernel:
        return False, 'allow_neg_eigval=True requires use_beta_sigmoid_in_kernel=True'
    if not use_gate_in_kernel and (A_log is not None or dt_bias is not None):
        return False, 'A_log and dt_bias require use_gate_in_kernel=True'
    if scale is not None and not math.isfinite(float(scale)):
        return False, 'AscendC recurrent KDA requires finite scale'
    if use_gate_in_kernel and lower_bound is not None:
        lb = float(lower_bound)
        if not (math.isfinite(lb) and -5.0 <= lb < 0.0):
            return False, f'AscendC recurrent KDA safe_gate requires -5 <= lower_bound < 0, got {lb}'
    if A_log is not None and not ((A_log.ndim == 1 and A_log.shape[0] == hv) or (A_log.ndim == 0 and hv == 1)):
        return False, f'AscendC recurrent KDA expects A_log of shape [{hv}]'
    if dt_bias is not None and not (
        (dt_bias.ndim == 1 and dt_bias.shape[0] == hv * k_dim)
        or (dt_bias.ndim == 2 and tuple(dt_bias.shape) == (hv, k_dim))
    ):
        return False, f'AscendC recurrent KDA expects dt_bias of shape [{hv * k_dim}] or [{hv}, {k_dim}]'

    if q.dtype != k.dtype or q.dtype != v.dtype:
        return False, 'AscendC recurrent KDA requires q, k, and v to share the same dtype'
    if g.dtype not in _FLOAT_DTYPES or beta.dtype not in _FLOAT_DTYPES:
        return False, f'AscendC recurrent KDA requires FP16/BF16/FP32 g and beta, got g={g.dtype}, beta={beta.dtype}'

    if arch == 'arch22':
        if not (1 <= k_dim <= 128 and 1 <= v_dim <= 256):
            return False, f'AscendC recurrent KDA on A2/A3 supports 1<=K<=128 and 1<=V<=256, got K={k_dim}, V={v_dim}'
        if q.dtype not in _FLOAT_DTYPES:
            return False, f'AscendC recurrent KDA on A2/A3 requires FP16/BF16/FP32 q/k/v, got {q.dtype}'
    else:
        if k_dim != 128 or v_dim not in (128, 256):
            return False, f'AscendC recurrent KDA on A5/A6 requires K=128 and V in {{128, 256}}, got K={k_dim}, V={v_dim}'
        if q.dtype != torch.bfloat16:
            return False, f'AscendC recurrent KDA on A5/A6 requires BF16 q/k/v, got {q.dtype}'
        if use_gate_in_kernel and A_log is None:
            return False, 'AscendC recurrent KDA on A5/A6 requires A_log when use_gate_in_kernel=True'

    if cu_seqlens is not None:
        if cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2 or cu_seqlens.dtype not in _INT_DTYPES:
            return False, 'AscendC recurrent KDA requires 1D int32/int64 cu_seqlens with at least 2 entries'
        if batch != 1:
            return False, f'AscendC recurrent KDA varlen requires B=1, got B={batch}'
    num_seqs = batch if cu_seqlens is None else int(cu_seqlens.numel()) - 1

    state_dtypes = _BF16_FP32_DTYPES if inplace_final_state else _FLOAT_DTYPES
    if not _is_valid_state_tensor(initial_state, hv, k_dim, v_dim, state_v_first, allowed_dtypes=state_dtypes):
        return False, 'AscendC recurrent KDA requires valid 4D initial_state matching [N, HV, K/V, V/K]'
    if initial_state is not None and ssm_state_indices is None and initial_state.shape[0] != num_seqs:
        return False, f'AscendC recurrent KDA expects initial_state batch {num_seqs}, got {initial_state.shape[0]}'

    if ssm_state_indices is not None:
        if ssm_state_indices.dtype not in _INT_DTYPES:
            return False, f'AscendC recurrent KDA requires int32/int64 ssm_state_indices, got {ssm_state_indices.dtype}'
        total_tokens = batch * seqlen
        packed_1d = ssm_state_indices.ndim == 1 and ssm_state_indices.shape[0] >= total_tokens
        speculative_2d = (
            ssm_state_indices.ndim == 2
            and ssm_state_indices.shape[0] == num_seqs
            and ssm_state_indices.shape[1] > 0
        )
        if not (packed_1d or speculative_2d):
            return False, 'AscendC recurrent KDA requires ssm_state_indices shaped [T] or [N, max_step]'
        needs_per_token_idx = inplace_final_state or (arch != 'arch22' and output_final_state)
        if speculative_2d and cu_seqlens is None and needs_per_token_idx and ssm_state_indices.shape[1] < seqlen:
            return False, 'AscendC recurrent KDA dense 2D ssm_state_indices width must be >= T'

    if num_accepted_tokens is not None:
        if ssm_state_indices is None:
            return False, 'num_accepted_tokens requires ssm_state_indices'
        if (
            num_accepted_tokens.ndim != 1
            or num_accepted_tokens.shape[0] != num_seqs
            or num_accepted_tokens.dtype not in _INT_DTYPES
        ):
            return False, f'AscendC recurrent KDA expects 1D int32/int64 num_accepted_tokens of length {num_seqs}'

    if out is not None and (tuple(out.shape) != tuple(v.shape) or out.dtype != v.dtype or not out.is_contiguous()):
        return False, 'AscendC recurrent KDA requires contiguous out matching v shape and dtype'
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
