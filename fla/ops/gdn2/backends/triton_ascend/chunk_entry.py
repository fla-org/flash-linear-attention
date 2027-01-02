# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from __future__ import annotations

from inspect import unwrap
from typing import TYPE_CHECKING

import torch

from fla.backends import TritonAscendBackend, register
from fla.ops.gdn2.chunk import chunk_gdn2
from fla.utils import is_ascend_950

if TYPE_CHECKING:
    from fla.ops.cp import FLACPContext


def _masked_four_slabs(
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.LongTensor | None,
    chunk_size: int,
) -> bool:
    return k.shape[-1] == 256 and v.shape[-1] % 64 == 0 and (cu_seqlens is not None or k.shape[1] % chunk_size != 0)


_chunk_gdn2 = unwrap(chunk_gdn2)


@register(chunk_gdn2)
class ChunkGDN2AscendBackend(TritonAscendBackend):

    @classmethod
    def is_available(cls) -> bool:
        return is_ascend_950 and super().is_available()

    def chunk_gdn2(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        b: torch.Tensor,
        w: torch.Tensor,
        scale: float | None = None,
        initial_state: torch.Tensor | None = None,
        output_final_state: bool = False,
        use_qk_l2norm_in_kernel: bool = False,
        use_gate_in_kernel: bool = False,
        cu_seqlens: torch.LongTensor | None = None,
        cu_seqlens_cpu: torch.LongTensor | None = None,
        safe_gate: bool = False,
        lower_bound: float | None = None,
        disable_recompute: bool = False,
        return_intermediate_states: bool = False,
        state_v_first: bool = False,
        cp_context: FLACPContext | None = None,
        **kwargs,
    ):
        # keep the public entry responsible for rejecting conflicting flags and warning on legacy calls.
        legacy = 'transpose_state_layout' in kwargs
        transpose = (
            k.device.type == 'npu' and kwargs.get('chunk_size', 64) == 64
            and kwargs.get('transpose_state_layout', state_v_first) and not (legacy and state_v_first)
            and _masked_four_slabs(k, v, cp_context.cu_seqlens if cp_context is not None else cu_seqlens, 64)
        )
        if transpose:
            # a masked V-first update on 950 needs 223 KiB for the four key slabs, exceeding the 216 KiB UB.
            if legacy:
                kwargs['transpose_state_layout'] = False
            if initial_state is not None:
                initial_state = initial_state.transpose(-1, -2).contiguous()
        outputs = _chunk_gdn2(
            q, k, v, g, b, w, scale, initial_state, output_final_state, use_qk_l2norm_in_kernel,
            use_gate_in_kernel, cu_seqlens, cu_seqlens_cpu, safe_gate, lower_bound, disable_recompute,
            return_intermediate_states, state_v_first and not transpose, cp_context, **kwargs,
        )
        if not transpose:
            return outputs
        o, *states = outputs
        return (o, *(s.transpose(-1, -2).contiguous() if s is not None else None for s in states))
