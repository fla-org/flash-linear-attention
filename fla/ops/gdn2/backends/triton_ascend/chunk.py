# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from __future__ import annotations

import torch

from fla.backends import TritonAscendBackend, register
from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_bwd_dhu
from fla.ops.common.gate import chunk_gate_cumsum_bwd
from fla.ops.gdn2.backends.triton_ascend.chunk_dense import bwd_state_k32, can_use_state_k32
from fla.ops.gdn2.chunk import chunk_gdn2_supports_v_first
from fla.ops.gdn2.chunk_bwd import chunk_gdn2_bwd_gate, chunk_gdn2_bwd_state
from fla.utils import get_device_arch, is_ascend_950


def _masked_four_slabs(
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.LongTensor | None,
    chunk_size: int,
) -> bool:
    return k.shape[-1] == 256 and v.shape[-1] % 64 == 0 and (cu_seqlens is not None or k.shape[1] % chunk_size != 0)


@register(chunk_gdn2_supports_v_first, backend=TritonAscendBackend)
def chunk_gdn2_supports_v_first_npu(
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.LongTensor | None,
    chunk_size: int,
) -> bool:
    # on 950 the masked V-first update needs 223 KiB, exceeding the 216 KiB UB.
    return not (is_ascend_950 and k.device.type == 'npu' and _masked_four_slabs(k, v, cu_seqlens, chunk_size))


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


@register(chunk_gdn2_bwd_gate, backend=TritonAscendBackend)
def chunk_gdn2_bwd_gate_npu(
    k: torch.Tensor,
    gate_dtype: torch.dtype,
    use_gate: bool,
    cu_seqlens: torch.LongTensor | None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    # the dense reverse scan accumulates in FP32 and can fuse the final cast to the external gate dtype.
    store_bf16 = (
        not use_gate and cu_seqlens is None and k.device.type == 'npu' and k.dtype == gate_dtype == torch.bfloat16
        and get_device_arch().lower().startswith('ascend910_93')
    )
    return chunk_gate_cumsum_bwd(
        use_gate=use_gate, cu_seqlens=cu_seqlens, output_dtype=gate_dtype if store_bf16 else None, **kwargs,
    )
