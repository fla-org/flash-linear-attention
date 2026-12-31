# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from fla.backends import dispatch
from fla.utils import autotune_cache_kwargs, tensor_cache


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=num_warps)
        for num_warps in [4, 8, 16, 32]
    ],
    key=['B'],
    **autotune_cache_kwargs,
)
@triton.jit
def prepare_position_ids_kernel(
    y,
    cu_seqlens,
    B: tl.constexpr,
):
    i_n = tl.program_id(0).to(tl.int64)
    bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(cu_seqlens + i_n + 1).to(tl.int32)
    T = eos - bos

    o = tl.arange(0, B)
    for i in range(0, tl.cdiv(T, B) * B, B):
        o_i = o + i
        tl.store(y + bos + o_i, o_i, o_i < T)


@tensor_cache
def prepare_lens(cu_seqlens: torch.LongTensor) -> torch.LongTensor:
    return torch.diff(cu_seqlens)


@tensor_cache
def prepare_lens_from_mask(mask: torch.BoolTensor) -> torch.LongTensor:
    return mask.sum(dim=-1, dtype=torch.int32)


@tensor_cache
def prepare_cu_seqlens_from_lens(
    lens: torch.LongTensor,
    dtype: torch.dtype | None = torch.int32,
) -> torch.LongTensor:
    return F.pad(lens.cumsum(dim=0, dtype=dtype), (1, 0))


@tensor_cache
def prepare_cu_seqlens_from_mask(
    mask: torch.BoolTensor,
    dtype: torch.dtype | None = torch.int32,
) -> torch.LongTensor:
    return prepare_cu_seqlens_from_lens(prepare_lens_from_mask(mask), dtype)


@tensor_cache
def prepare_split_cu_seqlens(
    batch_size: int | None = None,
    seq_len: int | None = None,
    split_size: int | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    dtype: torch.dtype | None = torch.int32,
    device: torch.device | None = torch.device('cpu'),
) -> torch.LongTensor:
    """Sub-split a (optionally packed) batch along the token axis.

    Two calling modes:
      - **Rectangular batch**: pass `batch_size` and `seq_len`, leave
        `cu_seqlens=None`. Internally synthesizes `[0, L, 2L, ..., B*L]`.
      - **Packed varlen**: pass `cu_seqlens`. `batch_size` and `seq_len` are
        ignored (kept as optional kwargs for backward-compat with callers
        that used to pass dummies).

    `split_size` is always required.

    The legacy positional signature `(batch_size, seq_len, split_size, ...)`
    continues to work — the first two args retain their position but may now
    be omitted when `cu_seqlens` is supplied.
    """
    if split_size is None:
        raise TypeError("prepare_split_cu_seqlens() requires `split_size`")
    if cu_seqlens is None:
        if batch_size is None or seq_len is None:
            raise TypeError(
                "prepare_split_cu_seqlens() requires either `cu_seqlens`, "
                "or both `batch_size` and `seq_len`"
            )
        total_tokens = batch_size * seq_len
        cu_seqlens = list(range(0, total_tokens, seq_len)) + [total_tokens]
    else:
        cu_seqlens = cu_seqlens.tolist()
    return torch.tensor(
        [
            i
            for bos, eos in zip(cu_seqlens[:-1], cu_seqlens[1:], strict=False)
            for i in range(bos, eos, split_size)
        ] + [cu_seqlens[-1]],
        dtype=dtype,
        device=device,
    )


def _segmented_arange(counts: torch.LongTensor) -> tuple[torch.LongTensor, torch.LongTensor]:
    """Expand per-segment counts into flat per-slot index tensors.

    Given segment sizes ``counts = [c0, c1, ...]``, return two 1-D tensors of
    length ``counts.sum()`` that together label every slot with its segment and
    its position within that segment.

    Example -- ``counts = [2, 3]`` (segment 0 spans 2 slots, segment 1 spans 3)::

        seg_id    = [0, 0, 1, 1, 1]   # which segment each slot belongs to
        intra_idx = [0, 1, 0, 1, 2]   # running index within that segment

    With CUDA ``counts``, ``repeat_interleave`` reads ``counts.sum()`` on the
    host (one device sync). Pass host-side counts to avoid it.
    """
    seg_id = torch.repeat_interleave(
        torch.arange(counts.numel(), device=counts.device, dtype=counts.dtype),
        counts,
    )
    seg_start = F.pad(counts.cumsum(0), (1, 0))[:-1]
    intra_idx = torch.arange(seg_id.shape[0], device=counts.device, dtype=counts.dtype) - seg_start[seg_id]
    return seg_id, intra_idx


@tensor_cache
def prepare_position_ids(cu_seqlens: torch.LongTensor, cu_seqlens_cpu: torch.LongTensor | None = None) -> torch.LongTensor:
    src = cu_seqlens_cpu if cu_seqlens_cpu is not None else cu_seqlens
    _, position_ids = _segmented_arange(prepare_lens(src))
    return position_ids.to(cu_seqlens)


@tensor_cache
def prepare_sequence_ids(cu_seqlens: torch.LongTensor, cu_seqlens_cpu: torch.LongTensor | None = None) -> torch.LongTensor:
    # Empty segments have no position-0 token, so deriving ids from positions shifts them.
    src = cu_seqlens_cpu if cu_seqlens_cpu is not None else cu_seqlens
    return _segmented_arange(prepare_lens(src))[0].to(cu_seqlens)


@tensor_cache
def prepare_token_indices(cu_seqlens: torch.LongTensor, cu_seqlens_cpu: torch.LongTensor | None = None) -> torch.LongTensor:
    position_ids = prepare_position_ids(cu_seqlens, cu_seqlens_cpu)
    return torch.stack([prepare_sequence_ids(cu_seqlens, cu_seqlens_cpu), position_ids], 1).to(cu_seqlens)


@tensor_cache
def prepare_chunk_indices(
    cu_seqlens: torch.LongTensor,
    chunk_size: int,
    cu_seqlens_cpu: torch.LongTensor | None = None,
) -> torch.LongTensor:
    src = cu_seqlens_cpu if cu_seqlens_cpu is not None else cu_seqlens
    chunk_counts = (prepare_lens(src) + (chunk_size - 1)).div(chunk_size, rounding_mode='floor')
    seg_id, intra_chunk_idx = _segmented_arange(chunk_counts)
    return torch.stack([seg_id, intra_chunk_idx], 1).to(cu_seqlens)


@tensor_cache
def prepare_chunk_offsets(
    cu_seqlens: torch.LongTensor,
    chunk_size: int,
) -> torch.LongTensor:
    return F.pad(triton.cdiv(prepare_lens(cu_seqlens), chunk_size), (1, 0), value=0).cumsum(-1)


@tensor_cache
def get_max_num_splits(
    cu_seqlens: torch.LongTensor,
    chunk_size: int,
    cu_seqlens_cpu: torch.LongTensor | None = None
) -> int:
    # reduce over the lengths: the builtin max() iterates the tensor, so a CUDA `cu_seqlens` costs
    # one kernel launch and one host synchronization per sequence.
    if cu_seqlens_cpu is not None:
        return triton.cdiv(int(prepare_lens(cu_seqlens_cpu).max()), chunk_size)
    return triton.cdiv(int(prepare_lens(cu_seqlens).max()), chunk_size)


@tensor_cache
def ensure_cu_seqlens_cpu(
    cu_seqlens: torch.LongTensor | None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
) -> torch.LongTensor | None:
    """Prefer a CPU copy so host-side tail-chunk checks do not sync the device tensor."""
    if cu_seqlens is None:
        return None
    if cu_seqlens_cpu is not None:
        return cu_seqlens_cpu
    if cu_seqlens.device.type == "cpu":
        return cu_seqlens
    return cu_seqlens.cpu()


@tensor_cache
def partition_chunk_indices_full_tail(
    chunk_indices: torch.LongTensor,
    cu_seqlens_cpu: torch.LongTensor,
    chunk_size: int,
) -> tuple[torch.LongTensor | None, torch.LongTensor | None]:
    """Build full/tail chunk indices from host metadata without reading device indices."""
    lens = cu_seqlens_cpu[1:] - cu_seqlens_cpu[:-1]
    full: list[int] = []
    tail: list[int] = []
    for i_n, length in enumerate(lens.tolist()):
        for i_t in range(triton.cdiv(length, chunk_size)):
            pair = (i_n, i_t)
            if length - i_t * chunk_size >= chunk_size:
                full.extend(pair)
            else:
                tail.extend(pair)
    expected = (len(full) + len(tail)) // 2
    available = chunk_indices.numel() // 2
    if available < expected:
        raise ValueError(
            f"chunk_indices must contain the complete packed chunk schedule: "
            f"expected at least {expected} pairs, got {available}"
        )
    dev, dtype = chunk_indices.device, chunk_indices.dtype
    full_t = torch.tensor(full, device=dev, dtype=dtype).reshape(-1, 2) if full else None
    tail_t = torch.tensor(tail, device=dev, dtype=dtype).reshape(-1, 2) if tail else None
    return full_t, tail_t


def _prepare_chunk_indices_static_default(
    cu_seqlens: torch.LongTensor,
    chunk_size: int,
    nt_max: int,
) -> tuple[torch.LongTensor, torch.LongTensor]:
    lens = cu_seqlens[1:] - cu_seqlens[:-1]
    chunks = (lens + (chunk_size - 1)).div(chunk_size, rounding_mode='floor')
    chunk_offsets = F.pad(chunks.cumsum(0), (1, 0))
    slots = torch.arange(nt_max, device=cu_seqlens.device, dtype=chunk_offsets.dtype)
    i_n = torch.searchsorted(chunk_offsets, slots, right=True) - 1
    i_t = slots - chunk_offsets[i_n]
    valid = slots < chunk_offsets[-1]
    i_n = torch.where(valid, i_n, torch.full_like(i_n, -1))
    i_t = torch.where(valid, i_t, torch.zeros_like(i_t))
    return torch.stack([i_n, i_t], 1).to(cu_seqlens), chunk_offsets.to(cu_seqlens)


@dispatch
def _prepare_chunk_indices_static_npu(
    cu_seqlens: torch.LongTensor,
    chunk_size: int,
    nt_max: int,
) -> tuple[torch.LongTensor, torch.LongTensor]:
    return _prepare_chunk_indices_static_default(cu_seqlens, chunk_size, nt_max)


def prepare_chunk_indices_static(
    cu_seqlens: torch.LongTensor,
    chunk_size: int,
    nt_max: int,
) -> tuple[torch.LongTensor, torch.LongTensor]:
    """Device-side, fixed-shape chunk-index construction for graph capture.

    Builds ``chunk_indices`` of shape ``[nt_max, 2]`` and ``chunk_offsets`` of shape
    ``[N_max + 1]`` with on-device ops, so their construction can be recorded in a
    platform graph. ``cu_seqlens`` must be padded with zero-length tail sequences up to
    ``N_max + 1`` entries. Rows beyond the real chunk count carry the sentinel
    ``i_n = -1``; kernels must return immediately on a negative segment id.
    Not cached: the construction runs (and is recorded) on every call.

    Returns both tensors with the same dtype as ``cu_seqlens``.
    """
    if cu_seqlens.device.type == 'npu':
        return _prepare_chunk_indices_static_npu(cu_seqlens, chunk_size, nt_max)
    return _prepare_chunk_indices_static_default(cu_seqlens, chunk_size, nt_max)
