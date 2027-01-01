# Copyright (c) 2023-2027, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from __future__ import annotations

from inspect import unwrap
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from fla.backends import TritonAscendBackend, register
from fla.ops.gated_delta_rule.chunk import chunk_gated_delta_rule
from fla.utils import is_ascend_950

if TYPE_CHECKING:
    from fla.ops.cp import FLACPContext


# Bypass only the entry-point dispatch; internal kernels still use Ascend dispatch.
_chunk_gated_delta_rule = unwrap(chunk_gated_delta_rule)


@register(chunk_gated_delta_rule)
class ChunkGatedDeltaRuleAscendBackend(TritonAscendBackend):

    def chunk_gated_delta_rule_verifier(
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
        use_beta_sigmoid_in_kernel: bool = False,
        allow_neg_eigval: bool = False,
        state_v_first: bool = False,
        cu_seqlens: torch.LongTensor | None = None,
        cu_seqlens_cpu: torch.LongTensor | None = None,
        chunk_indices: torch.LongTensor | None = None,
        cp_context: FLACPContext | None = None,
        return_intermediate_states: bool = False,
        disable_recompute: bool = False,
        use_graph: bool = False,
        max_num_seqs: int | None = None,
        **kwargs,
    ) -> tuple[bool, str | None]:
        chunk_size = kwargs.get('chunk_size', 64)
        # Tail padding is independent of batch size, sequence length, and head dimensions.
        align_dense_tail = (
            is_ascend_950 and chunk_size in (16, 32, 64) and q.shape[1] % chunk_size != 0
            and q.dtype == k.dtype == v.dtype == torch.bfloat16 and g is not None
            and cu_seqlens is None and cp_context is None and not state_v_first
            and not kwargs.get('transpose_state_layout', False)
            and not kwargs.get('use_gate_in_kernel', False) and not use_beta_sigmoid_in_kernel
            and not return_intermediate_states and not use_graph
        )
        if not align_dense_tail:
            return False, 'Dense tail alignment requires Ascend 950 BF16 inputs with an unaligned sequence'
        return True, None

    def chunk_gated_delta_rule(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *args,
        **kwargs,
    ):
        original_T = q.shape[1]
        pad = -original_T % kwargs.get('chunk_size', 64)
        # Zero log-decay and zero beta leave the recurrent state unchanged.
        # Keep pad/slice outside the custom Function so autograd handles their gradients.
        q, k, v, g, beta = (
            F.pad(x, (0, 0) * (x.ndim - 2) + (0, pad))
            for x in (q, k, v, g, beta)
        )
        o, final_state = _chunk_gated_delta_rule(q, k, v, g, beta, *args, **kwargs)
        return o[:, :original_T], final_state
