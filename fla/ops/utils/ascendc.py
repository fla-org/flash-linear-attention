# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Opt-in NPU Graph static chunk-index adapter backed by ``fla_npu``."""

from __future__ import annotations

import torch

from fla.backends import AscendCBackend, register
from fla.ops.utils.index import prepare_chunk_indices_static
from fla.utils import ascendc as ascendc_utils


def _prepare_chunk_indices_static_verifier(
    cu_seqlens: torch.LongTensor,
    chunk_size: int,
    nt_max: int,
) -> tuple[bool, str | None]:
    if cu_seqlens.device.type != 'npu':
        return False, 'fla_npu static chunk-index builder requires an NPU tensor'
    if ascendc_utils.get_npu_arch(cu_seqlens.device) != 'arch22':
        return False, 'fla_npu static chunk-index builder currently supports Ascend A2/A3 (910B/910C/910_93) only'
    if cu_seqlens.ndim != 1 or cu_seqlens.numel() == 0:
        return False, 'cu_seqlens must be a nonempty 1D tensor'
    if cu_seqlens.dtype not in (torch.int32, torch.int64):
        return False, f'cu_seqlens must be int32 or int64, got {cu_seqlens.dtype}'
    if chunk_size <= 0 or nt_max < 0:
        return False, 'chunk_size must be positive and nt_max must be nonnegative'
    return ascendc_utils.has_fla_npu_entrypoint('fla_npu.ops.triton', 'prepare_chunk_indices_static')


@register(
    prepare_chunk_indices_static,
    backend=AscendCBackend,
    verifier=_prepare_chunk_indices_static_verifier,
    env_var='FLA_GRAPH_ASCENDC',
)
def _prepare_chunk_indices_static_ascendc(
    cu_seqlens: torch.LongTensor,
    chunk_size: int,
    nt_max: int,
) -> tuple[torch.LongTensor, torch.LongTensor]:
    from fla_npu.ops.triton import prepare_chunk_indices_static as npu_prepare_chunk_indices_static

    return npu_prepare_chunk_indices_static(cu_seqlens, chunk_size, nt_max)
