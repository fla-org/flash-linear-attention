# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""TileLang backend for KDA operations."""

from __future__ import annotations

import os

import torch

from fla.backends import TileLangBackend, register
from fla.ops.kda.chunk import chunk_kda
from fla.ops.kda.chunk_bwd import chunk_kda_bwd_wy_dqkg_fused
from fla.utils import IS_NVIDIA_HOPPER


def chunk_kda_bwd_wy_dqkg_fused_verifier(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    v_new: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    h: torch.Tensor,
    do: torch.Tensor,
    dh: torch.Tensor,
    dv: torch.Tensor,
    scale: float | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    chunk_offsets: torch.LongTensor | None = None,
    use_graph: bool = False,
) -> tuple[bool, str | None]:
    if v.shape[2] != k.shape[2]:
        return False, (
            "TileLang backend does not support GQA (v has more heads than k); "
            "use repeat_interleave on k/q to match v's head count, or fall back to Triton"
        )
    if use_graph:
        return False, "TileLang backend does not support graph capture (use_graph=True); fall back to Triton"
    return True, None


@register(
    chunk_kda_bwd_wy_dqkg_fused,
    backend=TileLangBackend,
    verifier=chunk_kda_bwd_wy_dqkg_fused_verifier,
)
def chunk_kda_bwd_wy_dqkg_fused_tilelang(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    v_new: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    h: torch.Tensor,
    do: torch.Tensor,
    dh: torch.Tensor,
    dv: torch.Tensor,
    scale: float | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    chunk_offsets: torch.LongTensor | None = None,
    use_graph: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from fla.ops.kda.backends.tilelang import chunk_bwd_dqkg

    return chunk_bwd_dqkg.chunk_kda_bwd_wy_dqkg_fused_tilelang(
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
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
        state_v_first=state_v_first,
    )


@register(chunk_kda)
class FusedChunkKDATileLangBackend(TileLangBackend):
    """Fused TileLang forward and backward for `chunk_kda` on Hopper (opt-in).

    Kernel structure derived in part from FlashQLA (https://github.com/QwenLM/FlashQLA, MIT License,
    Copyright (c) 2026 Qwen Team, Alibaba Cloud).

    Enable with ``FLA_KDA_TILELANG_FUSED=1`` (``FLA_TILELANG=1`` enables it too). Calls with ``safe_gate=True`` are
    exact. Calls with ``safe_gate=False`` are dispatched only with ``FLA_KDA_TILELANG_FUSED_UNSAFE_GATE=1``:
    8x8 diagonal sub-blocks then clamp per-token log gates below ``-10``, an absolute error below ``e^-10`` per
    intra-chunk weight (see ``chunk_fused.py``). Unsupported calls fall back to the Triton implementation.
    """

    env_var = 'FLA_KDA_TILELANG_FUSED'
    default_enable = False

    def chunk_kda_verifier(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float | None = None,
        initial_state: torch.Tensor | None = None,
        output_final_state: bool = False,
        use_qk_l2norm_in_kernel: bool = False,
        use_gate_in_kernel: bool = False,
        use_beta_sigmoid_in_kernel: bool = False,
        allow_neg_eigval: bool = False,
        safe_gate: bool = False,
        lower_bound: float | None = None,
        disable_recompute: bool = False,
        return_intermediate_states: bool = False,
        state_v_first: bool = False,
        cu_seqlens: torch.LongTensor | None = None,
        cu_seqlens_cpu: torch.LongTensor | None = None,
        cp_context=None,
        use_graph: bool = False,
        max_num_seqs: int | None = None,
        **kwargs,
    ) -> tuple[bool, str | None]:
        if not IS_NVIDIA_HOPPER or not q.is_cuda:
            return False, "the fused TileLang KDA backend requires CUDA tensors on an NVIDIA Hopper GPU"
        if q.dtype not in (torch.float16, torch.bfloat16) or not (q.dtype == k.dtype == v.dtype):
            return False, f"requires q, k, v of one dtype in (float16, bfloat16), got {q.dtype}, {k.dtype}, {v.dtype}"
        K, V, H, HV = q.shape[-1], v.shape[-1], q.shape[2], v.shape[2]
        if K != V or K not in (128, 256):
            return False, f"requires K == V in (128, 256), got K={K}, V={V}"
        if q.shape != k.shape or HV % H != 0 or g.shape != (*v.shape[:3], K) or beta.shape != v.shape[:3]:
            return False, "unsupported input shapes"
        if not safe_gate and os.environ.get('FLA_KDA_TILELANG_FUSED_UNSAFE_GATE', '0') != '1':
            return False, "safe_gate=False requires FLA_KDA_TILELANG_FUSED_UNSAFE_GATE=1 (gate clamp at -10)"
        if allow_neg_eigval and not use_beta_sigmoid_in_kernel:
            return False, "allow_neg_eigval requires use_beta_sigmoid_in_kernel"
        if kwargs.get('chunk_size', 64) != 64:
            return False, "only chunk_size=64 is supported"
        if 'transpose_state_layout' in kwargs:
            return False, "the deprecated transpose_state_layout is not supported"
        if cp_context is not None or use_graph or return_intermediate_states:
            return False, "context parallelism, graph mode and return_intermediate_states are not supported"
        if initial_state is not None and initial_state.dtype != torch.float32:
            return False, "initial_state must be float32"
        if cu_seqlens is not None and q.shape[0] != 1:
            return False, "varlen inputs must have batch size 1"
        return True, None

    def chunk_kda(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float | None = None,
        initial_state: torch.Tensor | None = None,
        output_final_state: bool = False,
        use_qk_l2norm_in_kernel: bool = False,
        use_gate_in_kernel: bool = False,
        use_beta_sigmoid_in_kernel: bool = False,
        allow_neg_eigval: bool = False,
        safe_gate: bool = False,
        lower_bound: float | None = None,
        disable_recompute: bool = False,
        return_intermediate_states: bool = False,
        state_v_first: bool = False,
        cu_seqlens: torch.LongTensor | None = None,
        cu_seqlens_cpu: torch.LongTensor | None = None,
        cp_context=None,
        use_graph: bool = False,
        max_num_seqs: int | None = None,
        **kwargs,
    ):
        from fla.ops.kda.backends.tilelang.chunk_fused import chunk_kda_tilelang_fused

        return chunk_kda_tilelang_fused(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            use_gate_in_kernel=use_gate_in_kernel,
            use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
            allow_neg_eigval=allow_neg_eigval,
            safe_gate=safe_gate,
            lower_bound=lower_bound,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
            cu_seqlens_cpu=cu_seqlens_cpu,
            A_log=kwargs.get('A_log') if use_gate_in_kernel else None,
            dt_bias=kwargs.get('dt_bias') if use_gate_in_kernel else None,
        )
