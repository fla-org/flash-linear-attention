# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""TileLang backend for KDA operations."""

from __future__ import annotations

import torch

from fla.backends import TileLangBackend, register
from fla.ops.kda.chunk_bwd_wy import chunk_kda_bwd_wy_dqkg


def chunk_kda_bwd_wy_dqkg_verifier(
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
    dAqk: torch.Tensor | None = None,
    scale: float | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    chunk_offsets: torch.LongTensor | None = None,
    use_graph: bool = False,
    compact_h: bool = False,
    compact_dh: bool = False,
    dht: torch.Tensor | None = None,
    last_sequence_idx: torch.Tensor | None = None,
) -> tuple[bool, str | None]:
    if dAqk is not None:
        return False, "TileLang backend does not support fused dAqk output; fall back to Triton"
    if v.shape[2] != k.shape[2]:
        return False, (
            "TileLang backend does not support GQA (v has more heads than k); "
            "use repeat_interleave on k/q to match v's head count, or fall back to Triton"
        )
    if use_graph:
        return False, "TileLang backend does not support graph capture (use_graph=True); fall back to Triton"
    if compact_h or compact_dh:
        return False, "TileLang backend does not support compact state layouts; fall back to Triton"
    return True, None


@register(
    chunk_kda_bwd_wy_dqkg,
    backend=TileLangBackend,
    verifier=chunk_kda_bwd_wy_dqkg_verifier,
)
def chunk_kda_bwd_wy_dqkg_tilelang(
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
    dAqk: torch.Tensor | None = None,
    scale: float | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    chunk_offsets: torch.LongTensor | None = None,
    use_graph: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from fla.ops.kda.backends.tilelang import chunk_bwd_wy

    return chunk_bwd_wy.chunk_kda_bwd_wy_dqkg_tilelang(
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
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
    )
