# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Intra-card context parallelism for variable-length delta-rule inference."""

from __future__ import annotations

import weakref
from collections import OrderedDict
from inspect import unwrap
from typing import NamedTuple

import torch

from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h
from fla.ops.cp.chunk_fwd import chunk_cp_fwd_h
from fla.ops.cp.chunk_merge import chunk_cp_intracard_merge
from fla.ops.cp.context import _check_cp_device, _validate_cp_kwargs
from fla.utils import get_multiprocessor_count

_INTRACARD_CACHE_MAXSIZE = 32
_MIN_SUBSEQ_CHUNKS = 128


class SplitSeqInfo(NamedTuple):
    split_seq_ids: list[int]
    start_subseq_idx: list[int]
    num_subseqs: list[int]

    @property
    def num_split_seqs(self) -> int:
        return len(self.split_seq_ids)

    def __bool__(self) -> bool:
        return bool(self.split_seq_ids)


class _IntracardPlan(NamedTuple):
    cu_seqlens_ref: weakref.ReferenceType[torch.Tensor]
    split_info: SplitSeqInfo
    total_subseqs: int
    cu_seqlens_subseq: torch.Tensor
    cu_seqlens_prefix: torch.Tensor
    merge_seq_offsets: torch.Tensor
    h0_seq_ids: torch.Tensor
    first_indices: torch.Tensor
    non_first_indices: torch.Tensor
    last_indices: torch.Tensor


_intracard_cache: OrderedDict[tuple, _IntracardPlan] = OrderedDict()


def _compute_subseq_len(seq_len: int, num_sms: int, num_heads: int, chunk_size: int = 64) -> int:
    seq_chunks = (seq_len + chunk_size - 1) // chunk_size
    if seq_chunks < 8:
        return seq_len
    # each subsequence contributes roughly 2 V-blocks per head
    target_splits = max(4, num_sms // (2 * num_heads))
    subseq_chunks = max((seq_chunks + target_splits - 1) // target_splits, _MIN_SUBSEQ_CHUNKS)
    return subseq_chunks * chunk_size


def _prepare_subseq_cu_seqlens(
    cu_seqlens_cpu: torch.Tensor,
    subseq_len: int,
    chunk_size: int = 64,
    max_splits: int = 32,
) -> tuple[list[int], SplitSeqInfo | None, int]:
    N = len(cu_seqlens_cpu) - 1
    if N == 0:
        return cu_seqlens_cpu.tolist(), None, 0

    subseq_chunks = (subseq_len + chunk_size - 1) // chunk_size
    # require enough chunks to amortize the pre-scan and merge passes
    split_threshold = 3 * subseq_len

    split_seq_ids: list[int] = []
    start_subseq_idx: list[int] = []
    num_subseqs_list: list[int] = []
    boundaries: list[int] = [0]
    offset = 0

    for i_n in range(N):
        bos = int(cu_seqlens_cpu[i_n].item())
        eos = int(cu_seqlens_cpu[i_n + 1].item())
        seq_len = eos - bos
        if seq_len >= split_threshold:
            num_chunks = (seq_len + chunk_size - 1) // chunk_size
            num_subseqs = min(max_splits, (num_chunks + subseq_chunks - 1) // subseq_chunks)
            split_len = ((num_chunks + num_subseqs - 1) // num_subseqs) * chunk_size
            split_seq_ids.append(i_n)
            start_subseq_idx.append(offset)
            num_subseqs_list.append(num_subseqs)
            for i_s in range(num_subseqs):
                boundaries.append(min(bos + (i_s + 1) * split_len, eos))
            offset += num_subseqs
        else:
            boundaries.append(eos)
            offset += 1

    if not split_seq_ids:
        return cu_seqlens_cpu.tolist(), None, 0
    return boundaries, SplitSeqInfo(split_seq_ids, start_subseq_idx, num_subseqs_list), offset


def _precompute_intracard_indices(
    cu_seqlens: torch.Tensor,
    split_info: SplitSeqInfo,
    boundaries: list[int],
    total_subseqs: int,
    num_seqs: int,
    dtype: torch.dtype,
    device: torch.device,
) -> _IntracardPlan:
    # omit each split sequence's final subsequence from pre-scan and merge: it seeds no successor
    prefix_ranges: list[tuple[int, int]] = []
    merge_offsets: list[int] = [0]
    non_first_indices: list[int] = []
    for start, count in zip(split_info.start_subseq_idx, split_info.num_subseqs):
        sub_bounds = boundaries[start:start + count]
        prefix_ranges.extend(zip(sub_bounds, sub_bounds[1:]))
        merge_offsets.append(merge_offsets[-1] + count - 1)
        non_first_indices.extend(range(start + 1, start + count))

    counts = [1] * num_seqs
    for seq_id, count in zip(split_info.split_seq_ids, split_info.num_subseqs):
        counts[seq_id] = count

    first_indices: list[int] = []
    last_indices: list[int] = []
    offset = 0
    for count in counts:
        first_indices.append(offset)
        offset += count
        last_indices.append(offset - 1)

    return _IntracardPlan(
        cu_seqlens_ref=weakref.ref(cu_seqlens),
        split_info=split_info,
        total_subseqs=total_subseqs,
        cu_seqlens_subseq=torch.tensor(boundaries, dtype=dtype, device=device),
        cu_seqlens_prefix=torch.tensor(prefix_ranges, dtype=dtype, device=device),
        merge_seq_offsets=torch.tensor(merge_offsets, dtype=torch.int32, device=device),
        h0_seq_ids=torch.tensor(split_info.split_seq_ids, dtype=torch.int32, device=device),
        first_indices=torch.tensor(first_indices, dtype=torch.long, device=device),
        non_first_indices=torch.tensor(non_first_indices, dtype=torch.long, device=device),
        last_indices=torch.tensor(last_indices, dtype=torch.long, device=device),
    )


def intracard_fwd_h(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor | None = None,
    gk: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    chunk_size: int = 64,
    save_new_value: bool = True,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    max_splits: int = 32,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Split long varlen sequences at chunk boundaries and run subsequences in parallel."""
    _validate_cp_kwargs(**kwargs)
    _check_cp_device(k.device)
    assert cu_seqlens is not None, "intracard_fwd_h requires cu_seqlens"

    default_fwd_h = unwrap(chunk_gated_delta_rule_fwd_h)
    K = k.shape[-1]
    HV, V = u.shape[2:]
    device = k.device

    if cu_seqlens_cpu is None:
        cu_seqlens_cpu = cu_seqlens.cpu()
    seq_lens = torch.diff(cu_seqlens_cpu)
    max_seq_len = int(seq_lens.max().item()) if len(seq_lens) else 0
    subseq_len = _compute_subseq_len(
        seq_len=max_seq_len,
        num_sms=get_multiprocessor_count(),
        num_heads=HV,
        chunk_size=chunk_size,
    )

    plan: _IntracardPlan | None = None
    if max_seq_len >= 3 * subseq_len:
        cache_key = (id(cu_seqlens), subseq_len, chunk_size, max_splits, str(device))
        cached = _intracard_cache.get(cache_key)
        if cached is not None and cached.cu_seqlens_ref() is cu_seqlens:
            _intracard_cache.move_to_end(cache_key)
            plan = cached
        else:
            if cached is not None:
                _intracard_cache.pop(cache_key, None)
            boundaries, split_info, total_subseqs = _prepare_subseq_cu_seqlens(
                cu_seqlens_cpu=cu_seqlens_cpu,
                subseq_len=subseq_len,
                chunk_size=chunk_size,
                max_splits=max_splits,
            )
            if split_info is not None:
                plan = _precompute_intracard_indices(
                    cu_seqlens=cu_seqlens,
                    split_info=split_info,
                    boundaries=boundaries,
                    total_subseqs=total_subseqs,
                    num_seqs=len(cu_seqlens_cpu) - 1,
                    dtype=cu_seqlens_cpu.dtype,
                    device=device,
                )
                _intracard_cache[cache_key] = plan
                while len(_intracard_cache) > _INTRACARD_CACHE_MAXSIZE:
                    _intracard_cache.popitem(last=False)

    if plan is None:
        return default_fwd_h(
            k=k,
            w=w,
            u=u,
            g=g,
            gk=gk,
            initial_state=initial_state,
            output_final_state=output_final_state,
            chunk_size=chunk_size,
            save_new_value=save_new_value,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
            cu_seqlens_cpu=cu_seqlens_cpu,
            chunk_indices=chunk_indices,
        )

    hm = k.new_empty(len(plan.cu_seqlens_prefix), HV, K, V + K, dtype=torch.float32)
    chunk_cp_fwd_h(
        k=k,
        w=w,
        u=u,
        hm=hm,
        g=g,
        gk=gk,
        cu_seqlens=plan.cu_seqlens_prefix,
        chunk_size=chunk_size,
        multi_seqs=True,
    )
    merged_h0 = chunk_cp_intracard_merge(
        hm=hm,
        seq_offsets=plan.merge_seq_offsets,
        h0_seq_ids=plan.h0_seq_ids,
        initial_state=initial_state,
        state_v_first=state_v_first,
    )

    h0_shape = (plan.total_subseqs, HV, V, K) if state_v_first else (plan.total_subseqs, HV, K, V)
    subseq_h0 = k.new_zeros(h0_shape, dtype=torch.float32)
    if initial_state is not None:
        subseq_h0[plan.first_indices] = initial_state
    subseq_h0[plan.non_first_indices] = merged_h0

    h, v_new, final_state = default_fwd_h(
        k=k,
        w=w,
        u=u,
        g=g,
        gk=gk,
        initial_state=subseq_h0,
        output_final_state=output_final_state,
        chunk_size=chunk_size,
        save_new_value=save_new_value,
        state_v_first=state_v_first,
        cu_seqlens=plan.cu_seqlens_subseq,
    )
    if output_final_state and final_state is not None:
        final_state = final_state[plan.last_indices]
    return h, v_new, final_state
