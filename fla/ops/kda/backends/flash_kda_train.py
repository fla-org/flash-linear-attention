# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""FlashKDA CUDA training backend for chunk_kda (forward + backward).

Provided by the `flash_kda` package built with training support
(https://github.com/MoonshotAI/FlashKDA, training fork). The CUDA kernels
replicate the Triton `chunk_kda_fwd`/`chunk_kda_bwd` pipeline stage by stage.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from fla.backends import BaseBackend, register
from fla.modules.norm.l2norm import l2norm_bwd, l2norm_fwd
from fla.ops.common.gate import fused_beta_sigmoid, fused_beta_sigmoid_bwd
from fla.ops.kda.chunk import chunk_kda
from fla.utils import autocast_custom_bwd, autocast_custom_fwd, input_guard

if TYPE_CHECKING:
    from fla.ops.cp import FLACPContext


class ChunkKDACUDAFunction(torch.autograd.Function):
    """Mirrors ChunkKDAFunction, dispatching each stage to the CUDA kernels."""

    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(
        ctx, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, beta: torch.Tensor,
        A_log: torch.Tensor | None, dt_bias: torch.Tensor | None, scale: float, initial_state: torch.Tensor | None,
        output_final_state: bool = False, use_qk_l2norm_in_kernel: bool = False, use_gate_in_kernel: bool = False,
        use_beta_sigmoid_in_kernel: bool = False, allow_neg_eigval: bool = False, state_v_first: bool = False,
        cu_seqlens: torch.LongTensor | None = None, cu_seqlens_cpu: torch.LongTensor | None = None,
        safe_gate: bool = False, lower_bound: float | None = None, chunk_size: int = 64,
    ):
        from flash_kda.train import chunk_kda_train_fwd

        q_rstd, k_rstd = None, None
        if use_qk_l2norm_in_kernel:
            q, q_rstd = l2norm_fwd(q)
            k, k_rstd = l2norm_fwd(k)

        beta_raw = beta
        if use_beta_sigmoid_in_kernel:
            beta = fused_beta_sigmoid(x=beta_raw, scale=2.0 if allow_neg_eigval else 1.0)

        chunk_indices = None
        if cu_seqlens is not None:
            from flash_kda.train import prepare_chunk_indices
            chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)

        g_input = g
        (o, final_state, g_cumsum, Aqk, Akk) = chunk_kda_train_fwd(
            q=q,
            k=k,
            v=v,
            g=g_input,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            safe_gate=safe_gate,
            lower_bound=lower_bound,
            use_gate_in_kernel=use_gate_in_kernel,
            A_log=A_log,
            dt_bias=dt_bias,
            chunk_size=chunk_size,
            state_v_first=state_v_first,
        )

        ctx.save_for_backward(
            q, q_rstd, k, k_rstd, v, g_cumsum, g_input, beta_raw, beta, A_log, dt_bias, Aqk, Akk,
            initial_state, cu_seqlens, chunk_indices,
        )
        ctx.chunk_size = chunk_size
        ctx.safe_gate = safe_gate
        ctx.scale = scale
        ctx.lower_bound = lower_bound
        ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
        ctx.use_gate_in_kernel = use_gate_in_kernel
        ctx.use_beta_sigmoid_in_kernel = use_beta_sigmoid_in_kernel
        ctx.allow_neg_eigval = allow_neg_eigval
        ctx.state_v_first = state_v_first
        return o.type_as(q), final_state

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx, do: torch.Tensor, dht: torch.Tensor | None):
        from flash_kda.train import chunk_kda_train_bwd

        (q, q_rstd, k, k_rstd, v, g_cumsum, g_input, beta_raw, beta, A_log, dt_bias, Aqk, Akk,
         initial_state, cu_seqlens, chunk_indices) = ctx.saved_tensors

        dq, dk, dv, db, dg, dh0, dA, dbias = chunk_kda_train_bwd(
            q=q,
            k=k,
            v=v,
            beta=beta,
            Aqk=Aqk,
            Akk=Akk,
            scale=ctx.scale,
            initial_state=initial_state,
            do=do.to(q.dtype),
            dht=dht.float() if dht is not None else None,
            g=g_cumsum,
            g_org=g_input if ctx.use_gate_in_kernel else None,
            state_v_first=ctx.state_v_first,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=ctx.chunk_size,
            safe_gate=ctx.safe_gate,
            lower_bound=ctx.lower_bound,
            use_gate_in_kernel=ctx.use_gate_in_kernel,
            A_log=A_log,
            dt_bias=dt_bias,
        )
        if ctx.use_qk_l2norm_in_kernel:
            dq = l2norm_bwd(q, q_rstd, dq)
            dk = l2norm_bwd(k, k_rstd, dk)
        if ctx.use_beta_sigmoid_in_kernel:
            db = fused_beta_sigmoid_bwd(x=beta_raw, dy=db, scale=2.0 if ctx.allow_neg_eigval else 1.0)
        if dbias is not None and dt_bias is not None:
            dbias = dbias.view_as(dt_bias)

        return (dq.to(q), dk.to(k), dv.to(v), dg.to(g_input), db.to(beta_raw), dA, dbias, None, dh0,
                None, None, None, None, None, None, None, None, None, None, None)


@register(chunk_kda)
class FlashKDATrainBackend(BaseBackend):
    """CUDA training path for chunk_kda from the flash_kda package.

    Lower priority than the inference-only FlashKDA backend and only accepts
    calls with grad enabled; everything unsupported falls back to Triton.
    """

    backend_type = "flash_kda_train"
    package_name = "flash_kda_train_C"
    env_var = "FLA_FLASH_KDA_TRAIN"
    default_enable = False
    priority = 4

    def chunk_kda_verifier(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, beta: torch.Tensor,
        scale: float | None = None, initial_state: torch.Tensor | None = None, output_final_state: bool = False,
        use_qk_l2norm_in_kernel: bool = False, use_gate_in_kernel: bool = False,
        use_beta_sigmoid_in_kernel: bool = False, allow_neg_eigval: bool = False, safe_gate: bool = False,
        lower_bound: float | None = None, disable_recompute: bool = False, return_intermediate_states: bool = False,
        state_v_first: bool = False, cu_seqlens: torch.LongTensor | None = None,
        cu_seqlens_cpu: torch.LongTensor | None = None, cp_context: FLACPContext | None = None,
        use_graph: bool = False, max_num_seqs: int | None = None,
        *, A_log: torch.Tensor | None = None, dt_bias: torch.Tensor | None = None, chunk_size: int = 64, **kwargs,
    ) -> tuple[bool, str | None]:
        if not torch.is_grad_enabled():
            return False, "FlashKDATrain only accepts training (grad-enabled) calls"
        if kwargs:
            return False, f"FlashKDATrain does not accept extra keyword arguments: {sorted(kwargs)}"
        if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
            return False, "FlashKDATrain requires 4D q, k, v tensors"
        if q.shape != k.shape:
            return False, f"FlashKDATrain requires matching q and k shapes, got {q.shape} vs {k.shape}"
        if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
            return False, f"FlashKDATrain requires bfloat16 q, k, v, got {q.dtype}, {k.dtype}, {v.dtype}"
        B, T, H, K = q.shape
        HV, V = v.shape[2], v.shape[3]
        if v.shape[:2] != (B, T):
            return False, f"FlashKDATrain requires matching batch and sequence dimensions, got {q.shape[:2]} vs {v.shape[:2]}"
        if T == 0:
            return False, "FlashKDATrain requires non-empty sequences"
        if K != 128:
            return False, f"FlashKDATrain requires K=128, got {K}"
        if V != 128:
            return False, f"FlashKDATrain requires V=128, got {V}"
        if HV != H:
            return False, f"FlashKDATrain does not support GVA (HV={HV} != H={H})"
        if B * HV > 65535:
            return False, f"FlashKDATrain requires B * HV <= 65535, got {B * HV}"
        if g.shape != (B, T, HV, K):
            return False, f"FlashKDATrain requires g shape {(B, T, HV, K)}, got {tuple(g.shape)}"
        if g.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            return False, f"FlashKDATrain does not support g dtype {g.dtype}"
        if beta.shape != (B, T, HV):
            return False, f"FlashKDATrain requires beta shape {(B, T, HV)}, got {tuple(beta.shape)}"
        if beta.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            return False, f"FlashKDATrain does not support beta dtype {beta.dtype}"
        if allow_neg_eigval and not use_beta_sigmoid_in_kernel:
            return False, "allow_neg_eigval=True requires use_beta_sigmoid_in_kernel=True"
        if use_gate_in_kernel:
            if safe_gate and (lower_bound is None or not (-5 <= lower_bound < 0)):
                return False, "safe_gate=True with use_gate_in_kernel=True requires lower_bound in [-5, 0)"
            if A_log is None:
                return False, "FlashKDATrain requires A_log when use_gate_in_kernel=True"
            if A_log.dtype != torch.float32 or A_log.shape != (HV,):
                return False, f"FlashKDATrain requires fp32 A_log of shape {(HV,)}, got {A_log.dtype} {tuple(A_log.shape)}"
            if dt_bias is not None and (dt_bias.dtype != torch.float32 or dt_bias.numel() != HV * K):
                return False, "FlashKDATrain requires fp32 dt_bias with H*K elements"
        if cp_context is not None:
            return False, "FlashKDATrain does not support context parallel"
        if use_graph:
            return False, "FlashKDATrain does not support use_graph"
        if return_intermediate_states:
            return False, "FlashKDATrain does not support return_intermediate_states"
        if chunk_size != 64:
            return False, f"FlashKDATrain requires chunk_size=64, got {chunk_size}"
        if cu_seqlens is not None:
            if B != 1:
                return False, f"FlashKDATrain requires B=1 with cu_seqlens, got {B}"
            if cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2:
                return False, "FlashKDATrain requires 1D cu_seqlens with at least two entries"
            num_seqs = len(cu_seqlens) - 1
        else:
            num_seqs = B
        if initial_state is not None:
            if initial_state.dtype != torch.float32:
                return False, f"FlashKDATrain requires fp32 initial_state, got {initial_state.dtype}"
            if initial_state.shape != (num_seqs, HV, K, V):
                return False, f"FlashKDATrain requires initial_state shape {(num_seqs, HV, K, V)}, got {tuple(initial_state.shape)}"
        return True, None

    def chunk_kda(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, beta: torch.Tensor,
        scale: float | None = None, initial_state: torch.Tensor | None = None, output_final_state: bool = False,
        use_qk_l2norm_in_kernel: bool = False, use_gate_in_kernel: bool = False,
        use_beta_sigmoid_in_kernel: bool = False, allow_neg_eigval: bool = False, safe_gate: bool = False,
        lower_bound: float | None = None, disable_recompute: bool = False, return_intermediate_states: bool = False,
        state_v_first: bool = False, cu_seqlens: torch.LongTensor | None = None,
        cu_seqlens_cpu: torch.LongTensor | None = None, cp_context: FLACPContext | None = None,
        use_graph: bool = False, max_num_seqs: int | None = None,
        *, A_log: torch.Tensor | None = None, dt_bias: torch.Tensor | None = None, chunk_size: int = 64, **kwargs,
    ):
        if not use_gate_in_kernel:
            A_log, dt_bias = None, None
        if scale is None:
            scale = q.shape[-1] ** -0.5
        if cu_seqlens is not None and cu_seqlens.dtype != torch.long:
            cu_seqlens = cu_seqlens.to(torch.long)

        return ChunkKDACUDAFunction.apply(
            q, k, v, g, beta, A_log, dt_bias, scale, initial_state, output_final_state,
            use_qk_l2norm_in_kernel, use_gate_in_kernel, use_beta_sigmoid_in_kernel, allow_neg_eigval,
            state_v_first, cu_seqlens, cu_seqlens_cpu, safe_gate, lower_bound, chunk_size,
        )
