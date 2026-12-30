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
from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_bwd_dhu
from fla.ops.gdn2.backends.triton_ascend.chunk_dense import bwd_state_k32, can_use_state_k32
from fla.ops.gdn2.chunk import chunk_gdn2
from fla.ops.gdn2.chunk_bwd import chunk_gdn2_bwd_state
from fla.utils import get_device_arch, is_ascend_950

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
            # on 950 a masked V-first update needs 223 KiB, exceeding the 216 KiB UB.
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


@register(chunk_gdn2_bwd_state, backend=TritonAscendBackend)
def chunk_gdn2_bwd_state_npu(
    k: torch.Tensor,
    v: torch.Tensor,
    qg: torch.Tensor,
    kg: torch.Tensor,
    w: torch.Tensor,
    do: torch.Tensor,
    dv: torch.Tensor,
    gk: torch.Tensor,
    h0: torch.Tensor | None,
    dht: torch.Tensor | None,
    scale: float,
    state_v_first: bool,
    cu_seqlens: torch.LongTensor | None,
    chunk_size: int,
    chunk_indices: torch.LongTensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    arch = get_device_arch().lower() if k.device.type == 'npu' else ''
    if arch.startswith('ascend910_93') and can_use_state_k32(
        k=k, v=v, qg=qg, kg=kg, w=w, do=do, dv=dv, gk=gk, h0=h0, dht=dht,
        state_v_first=state_v_first, cu_seqlens=cu_seqlens, chunk_size=chunk_size, chunk_indices=chunk_indices,
    ):
        return bwd_state_k32(q=qg, k=kg, w=w, do=do, dv=dv, gk=gk, h0=h0, dht=dht, scale=scale)

    # on 910 the masked V-first state gradient needs 232 KiB with four key slabs at BV64.
    transpose_state = (
        state_v_first and v.shape[-1] > 64 and arch.startswith(('ascend910b', 'ascend910_93'))
        and _masked_four_slabs(k, v, cu_seqlens, chunk_size)
    )
    if transpose_state:
        if h0 is not None:
            h0 = h0.transpose(-1, -2).contiguous()
        if dht is not None:
            dht = dht.transpose(-1, -2).contiguous()
    dh, dh0, dv = chunk_gated_delta_rule_bwd_dhu(
        q=qg, k=kg, w=w, do=do, dv=dv, gk=gk, h0=h0, dht=dht, scale=scale,
        state_v_first=state_v_first and not transpose_state, cu_seqlens=cu_seqlens,
        chunk_size=chunk_size, chunk_indices=chunk_indices,
    )
    if transpose_state:
        dh = dh.transpose(-1, -2).contiguous()
        if dh0 is not None:
            dh0 = dh0.transpose(-1, -2).contiguous()
    return dh, dh0, dv
