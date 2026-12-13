# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Graph input validation without importing Ascend kernels."""

import math

import torch


def _validate_graph_config(q_shape, v_shape, dtype, options):
    """Validate the graph execution contract shared by runtime and benchmark callers."""
    allowed = {
        'use_qk_l2norm_in_kernel': False, 'use_beta_sigmoid_in_kernel': False,
        'allow_neg_eigval': False, 'state_v_first': False, 'cu_seqlens_cpu': None,
        'chunk_indices': None, 'cp_context': None, 'use_gate_in_kernel': False,
        'A_log': None, 'dt_bias': None, 'chunk_size': 64, 'disable_recompute': False,
        'return_intermediate_states': False,
    }
    for name, value in options.items():
        expected = allowed.get(name)
        if name not in allowed or type(value) is not type(expected) or value != expected:
            raise ValueError(f"use_graph=True does not support {name}")
    if len(q_shape) != 4 or q_shape[0] != 1 or q_shape[1] <= 0 or q_shape[2] <= 0:
        raise ValueError("graph q must have shape [1, T_max>0, H>0, D]")
    if q_shape[-1] not in (64, 128) or v_shape != q_shape:
        raise ValueError("graph requires equal q/k/v shapes and K=V in {64, 128}")
    if dtype not in ('float16', 'bfloat16'):
        raise ValueError("graph q/k/v must have the same fp16 or bf16 dtype")


def _validate_graph_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    cu_seqlens: torch.Tensor | None,
    max_num_seqs: int | None,
    options: dict,
):
    # reading offset values on the host would synchronize the capture stream.
    _validate_graph_config(q.shape, v.shape, str(q.dtype).removeprefix('torch.'), options)
    if not isinstance(output_final_state, bool):
        raise ValueError("graph output_final_state must be a Python bool")
    if max_num_seqs is not None and type(max_num_seqs) is not int:
        raise ValueError("graph max_num_seqs must be a Python integer")
    if k.shape != q.shape:
        raise ValueError("graph requires equal q/k/v shapes")
    if g.shape != q.shape[:3] or beta.shape != q.shape[:3]:
        raise ValueError("graph g and beta must have shape [1, T_max, H]")
    if k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("graph q/k/v must have the same fp16 or bf16 dtype")
    if g.dtype != torch.float32 or beta.dtype != q.dtype:
        raise ValueError("graph requires fp32 g and beta with q dtype")
    if cu_seqlens is None or cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2:
        raise ValueError("graph requires cu_seqlens with shape [N_max+1], N_max>0")
    if cu_seqlens.dtype not in (torch.int32, torch.int64):
        raise ValueError("graph cu_seqlens must have int32 or int64 dtype")
    if max_num_seqs is not None and cu_seqlens.numel() != max_num_seqs + 1:
        raise ValueError("cu_seqlens must be padded with zero-length tail sequences to max_num_seqs + 1 entries")
    if initial_state is not None:
        shape = (cu_seqlens.numel() - 1, q.shape[2], q.shape[3], q.shape[3])
        if initial_state.shape != shape or initial_state.dtype != torch.float32:
            raise ValueError("graph initial_state must be fp32 [N_max, H, K, V]")
    for tensor in (q, k, v, g, beta, cu_seqlens, initial_state):
        if tensor is not None:
            if tensor.device != q.device or not tensor.is_contiguous():
                raise ValueError("graph inputs must be contiguous and on the same NPU")
    if scale is not None and (type(scale) not in (int, float) or not math.isfinite(scale)):
        raise ValueError("graph scale must be a finite Python number")
