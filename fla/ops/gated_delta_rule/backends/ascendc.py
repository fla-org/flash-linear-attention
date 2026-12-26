# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Ascend C backend for ``fla.ops.gated_delta_rule.fused_recurrent``."""

from __future__ import annotations

import math

import torch

from fla.backends import AscendCBackend, register
from fla.ops.gated_delta_rule.fused_recurrent import fused_recurrent_gated_delta_rule_fwd
from fla.utils import assert_inference_only

_FLOAT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_INT_DTYPES = (torch.int32, torch.int64)


def _fused_recurrent_gated_delta_rule_fwd_verifier(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None = None,
    gk: torch.Tensor | None = None,
    gv: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    inplace_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    out: torch.Tensor | None = None,
) -> tuple[bool, str | None]:
    del output_final_state, use_qk_l2norm_in_kernel, use_beta_sigmoid_in_kernel, allow_neg_eigval

    if q.device.type != 'npu':
        return False, 'AscendC recurrent GDN requires NPU tensors'
    if AscendCBackend.get_npu_arch(q.device) != 'arch22':
        return False, f'AscendC recurrent GDN currently supports Ascend A2/A3 (arch22) only, got {q.device}'
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        return False, 'AscendC recurrent GDN requires 4D BSND q/k/v tensors'

    batch, seqlen, hk, k_dim = q.shape
    hv, v_dim = v.shape[2], v.shape[3]
    if tuple(k.shape) != (batch, seqlen, hk, k_dim) or v.shape[0] != batch or v.shape[1] != seqlen:
        return False, 'AscendC recurrent GDN requires matching q/k/v batch and sequence dimensions'
    if not (1 <= k_dim <= 128 and 1 <= v_dim <= 128):
        return False, f'AscendC recurrent GDN on A2/A3 supports 1<=K,V<=128, got K={k_dim}, V={v_dim}'
    if batch <= 0 or hk <= 0 or hv <= 0 or hv % hk != 0 or hv // hk > 16:
        return False, f'AscendC recurrent GDN requires HV/HK in [1, 16], got HK={hk}, HV={hv}'
    if q.dtype not in _FLOAT_DTYPES or k.dtype != q.dtype or v.dtype != q.dtype:
        return False, f'AscendC recurrent GDN requires matched BF16/FP16/FP32 q/k/v, got {q.dtype}/{k.dtype}/{v.dtype}'

    if scale is not None and not math.isfinite(float(scale)):
        return False, f'AscendC recurrent GDN requires finite scale, got {scale}'

    for name, tensor in (
        ('k', k),
        ('v', v),
        ('g', g),
        ('gk', gk),
        ('gv', gv),
        ('beta', beta),
        ('A_log', A_log),
        ('dt_bias', dt_bias),
        ('initial_state', initial_state),
        ('out', out),
    ):
        if tensor is not None and tensor.device != q.device:
            return False, f'AscendC recurrent GDN requires {name} on {q.device}, got {tensor.device}'

    if beta is not None and (tuple(beta.shape) != (batch, seqlen, hv) or beta.dtype not in _FLOAT_DTYPES):
        return False, 'AscendC recurrent GDN requires headwise [B, T, HV] BF16/FP16/FP32 beta'
    if g is not None and (tuple(g.shape) != (batch, seqlen, hv) or g.dtype not in _FLOAT_DTYPES):
        return False, 'AscendC recurrent GDN requires [B, T, HV] BF16/FP16/FP32 g'
    if gk is not None and (tuple(gk.shape) != (batch, seqlen, hv, k_dim) or gk.dtype not in _FLOAT_DTYPES):
        return False, 'AscendC recurrent GDN requires [B, T, HV, K] BF16/FP16/FP32 gk'
    if gv is not None and (tuple(gv.shape) != (batch, seqlen, hv, v_dim) or gv.dtype not in _FLOAT_DTYPES):
        return False, 'AscendC recurrent GDN requires [B, T, HV, V] BF16/FP16/FP32 gv'

    if A_log is not None:
        if g is None:
            return False, 'AscendC recurrent GDN requires g when A_log is provided'
        if A_log.ndim != 1 or A_log.shape[0] != hv or A_log.dtype not in _FLOAT_DTYPES:
            return False, f'AscendC recurrent GDN requires 1D [{hv}] A_log'
        if dt_bias is not None and (dt_bias.ndim != 1 or dt_bias.shape[0] != hv or dt_bias.dtype not in _FLOAT_DTYPES):
            return False, f'AscendC recurrent GDN requires 1D [{hv}] dt_bias'

    if cu_seqlens is not None:
        if batch != 1 or cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2 or cu_seqlens.dtype not in _INT_DTYPES:
            return False, 'AscendC recurrent GDN varlen requires B=1 and 1D int32/int64 cu_seqlens'
        num_seqs = int(cu_seqlens.numel()) - 1
    else:
        num_seqs = batch

    expected_state = (num_seqs, hv, v_dim, k_dim) if state_v_first else (num_seqs, hv, k_dim, v_dim)
    if initial_state is not None:
        if tuple(initial_state.shape) != expected_state or initial_state.dtype not in _FLOAT_DTYPES:
            return False, f'AscendC recurrent GDN requires initial_state shaped {expected_state} in BF16/FP16/FP32'
        if inplace_final_state and not initial_state.is_contiguous():
            return False, 'AscendC recurrent GDN requires contiguous initial_state when inplace_final_state=True'
    elif inplace_final_state:
        return False, 'inplace_final_state=True requires an initial_state'

    if out is not None and (tuple(out.shape) != tuple(v.shape) or out.dtype != v.dtype or not out.is_contiguous()):
        return False, 'AscendC recurrent GDN requires contiguous out matching v shape and dtype'

    return True, None


@register(
    fused_recurrent_gated_delta_rule_fwd,
    backend=AscendCBackend,
    verifier=_fused_recurrent_gated_delta_rule_fwd_verifier,
    env_var='FLA_GDN_ASCENDC',
)
def _fused_recurrent_gated_delta_rule_fwd_ascendc(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None = None,
    gk: torch.Tensor | None = None,
    gv: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    inplace_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    from fla_npu.ops.ascendc import npu_recurrent_gated_delta_rule

    if out is not None or inplace_final_state:
        assert_inference_only(q, k, v, g, gk, beta, initial_state)

    batch, seqlen, hk, k_dim = q.shape
    hv, v_dim = v.shape[2], v.shape[3]
    if scale is None:
        scale = float(k_dim) ** -0.5
    if beta is None:
        beta = torch.ones_like(v[..., 0])
    use_gate_in_kernel = A_log is not None

    if cu_seqlens is None:
        num_seqs = batch
        prefix = 0
        lengths = [seqlen] * batch
        t_end = batch * seqlen
        if t_end == 0:
            attn_out = out if out is not None else torch.empty_like(v)
            if inplace_final_state:
                return attn_out, initial_state
            if output_final_state:
                state_shape = (num_seqs, hv, v_dim, k_dim) if state_v_first else (num_seqs, hv, k_dim, v_dim)
                st = (
                    torch.zeros(state_shape, dtype=torch.float32, device=q.device)
                    if initial_state is None
                    else initial_state.to(torch.float32).clone().contiguous()
                )
                return attn_out, st
            return attn_out, None
        q_3d = q.contiguous().view(t_end, hk, k_dim)
        k_3d = k.contiguous().view(t_end, hk, k_dim)
        v_3d = v.contiguous().view(t_end, hv, v_dim)
        beta_2d = beta.contiguous().view(t_end, hv)
        g_2d = g.contiguous().view(t_end, hv) if g is not None else None
        gk_3d = gk.contiguous().view(t_end, hv, k_dim) if gk is not None else None
        gv_3d = gv.contiguous().view(t_end, hv, v_dim) if gv is not None else None
        actual_seq_lengths = torch.tensor([0, *lengths], dtype=torch.int32, device=q.device)
        ssm_state_indices = torch.arange(batch, dtype=torch.int32, device=q.device).repeat_interleave(seqlen)
    else:
        cu_list = [int(x) for x in cu_seqlens.detach().cpu().tolist()]
        num_seqs = len(cu_list) - 1
        prefix = cu_list[0]
        lengths = [cu_list[i + 1] - cu_list[i] for i in range(num_seqs)]
        t_end = cu_list[-1]
        if sum(lengths) == 0:
            attn_out = out if out is not None else torch.empty_like(v)
            if inplace_final_state:
                return attn_out, initial_state
            if output_final_state:
                state_shape = (num_seqs, hv, v_dim, k_dim) if state_v_first else (num_seqs, hv, k_dim, v_dim)
                st = (
                    torch.zeros(state_shape, dtype=torch.float32, device=q.device)
                    if initial_state is None
                    else initial_state.to(torch.float32).clone().contiguous()
                )
                return attn_out, st
            return attn_out, None
        q_3d = q[0, :t_end]
        k_3d = k[0, :t_end]
        v_3d = v[0, :t_end]
        beta_2d = beta[0, :t_end]
        g_2d = g[0, :t_end] if g is not None else None
        gk_3d = gk[0, :t_end] if gk is not None else None
        gv_3d = gv[0, :t_end] if gv is not None else None
        actual_seq_lengths = torch.tensor([prefix, *lengths], dtype=torch.int32, device=q.device)
        valid_indices = torch.repeat_interleave(
            torch.arange(num_seqs, dtype=torch.int32, device=q.device),
            torch.tensor(lengths, dtype=torch.int64, device=q.device),
        )
        ssm_state_indices = (
            torch.cat([torch.zeros(prefix, dtype=torch.int32, device=q.device), valid_indices], dim=0)
            if prefix > 0
            else valid_indices
        )

    state_shape = (num_seqs, hv, v_dim, k_dim) if state_v_first else (num_seqs, hv, k_dim, v_dim)
    if inplace_final_state:
        assert initial_state is not None, 'inplace_final_state=True requires an initial_state'
        work_state = initial_state
    elif initial_state is None:
        work_state = torch.zeros(state_shape, dtype=torch.float32, device=q.device)
    else:
        work_state = initial_state.to(torch.float32).clone().contiguous()

    out_3d = npu_recurrent_gated_delta_rule(
        q_3d,
        k_3d,
        v_3d,
        work_state,
        beta=beta_2d,
        scale=float(scale),
        actual_seq_lengths=actual_seq_lengths,
        ssm_state_indices=ssm_state_indices,
        num_accepted_tokens=None,
        g=g_2d,
        gk=gk_3d,
        gv=gv_3d,
        use_qk_l2norm_in_kernel=bool(use_qk_l2norm_in_kernel),
        use_gate_in_kernel=bool(use_gate_in_kernel),
        A_log=A_log.float().contiguous() if use_gate_in_kernel else None,
        dt_bias=dt_bias.float().contiguous() if (use_gate_in_kernel and dt_bias is not None) else None,
        use_beta_sigmoid_in_kernel=bool(use_beta_sigmoid_in_kernel),
        allow_neg_eigval=bool(allow_neg_eigval),
        state_v_first=bool(state_v_first),
    )

    if cu_seqlens is None:
        out_4d = out_3d.view(batch, seqlen, hv, v_dim)
        if out is not None:
            out.copy_(out_4d)
            attn_out = out
        else:
            attn_out = out_4d
    else:
        if out is not None:
            if prefix == 0 and t_end == seqlen:
                out[0].copy_(out_3d)
            else:
                out[0, prefix:t_end].copy_(out_3d[prefix:t_end])
            attn_out = out
        elif prefix == 0 and t_end == seqlen:
            attn_out = out_3d.view(1, seqlen, hv, v_dim)
        else:
            attn_out = torch.empty_like(v)
            attn_out[0, prefix:t_end].copy_(out_3d[prefix:t_end])

    if inplace_final_state:
        final_state = initial_state
    elif output_final_state:
        final_state = work_state
    else:
        final_state = None
    return attn_out, final_state
