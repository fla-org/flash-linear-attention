# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from fla.ops.cp.comm import all_gather_into_tensor
from fla.utils import ascend_compile_kwargs

if TYPE_CHECKING:
    from fla.ops.cp.grouped_summary_plan import GroupedScan


@triton.jit(do_not_specialize=['n'])
def _scan_kernel(
    maps, seed, output, n,
    H: tl.constexpr, K: tl.constexpr, V: tl.constexpr, C: tl.constexpr,
    BK: tl.constexpr, BC: tl.constexpr, STORE_ALL: tl.constexpr,
):
    # The seed is either a state (C=V) or a packed affine map (C=V+K).
    head = tl.program_id(1).to(tl.int64)
    row = tl.arange(0, BK)
    col = tl.program_id(0).to(tl.int64) * BC + tl.arange(0, BC)
    offset = (head * K + row[:, None]) * C + col[None, :]
    mask = (row[:, None] < K) & (col[None, :] < C)
    acc = tl.load(seed + offset, mask=mask, other=0.0)
    if STORE_ALL:
        tl.store(output + offset, acc, mask=mask)
    for i in range(n):
        base = maps + ((i.to(tl.int64) * H + head) * K + row[:, None]) * (V + K)
        m = tl.load(base + V + row[None, :], mask=(row[:, None] < K) & (row[None, :] < K), other=0.0)
        s = tl.load(base + col[None, :], mask=(row[:, None] < K) & (col[None, :] < V), other=0.0)
        acc = tl.dot(m, acc, input_precision='ieee') + s
        if STORE_ALL:
            tl.store(output + (i.to(tl.int64) + 1) * H * K * C + offset, acc, mask=mask)
    if not STORE_ALL:
        tl.store(output + offset, acc, mask=mask)


def _scan(maps, seed, block, store_all=False):
    """Apply chronological maps to a state or a prior interval, optionally retaining every entry."""
    if not len(maps):
        return seed.unsqueeze(0) if store_all else seed
    heads, k, cols = seed.shape
    out = seed.new_empty((len(maps) + 1, *seed.shape) if store_all else seed.shape)
    _scan_kernel[(triton.cdiv(cols, block), heads)](
        maps,
        seed.contiguous(),
        out,
        len(maps),
        H=heads,
        K=k,
        V=maps.shape[-1] - k,
        C=cols,
        BK=triton.next_power_of_2(k),
        BC=block,
        STORE_ALL=store_all,
        **ascend_compile_kwargs(),
    )
    return out


def _outer_entry(maps, plan: GroupedScan, reverse: bool, block: int):
    """Scan matching head owners in logical order. Only document predecessors contribute."""
    if plan.method == 'local':
        return None
    v = maps.shape[-1] - maps.shape[-2]
    before, after = (plan.after, plan.before) if reverse else (plan.before, plan.after)
    packet = _scan(maps[1:], maps[0], block) if after else None
    if plan.method == 'all_gather':
        exits, _ = all_gather_into_tensor(packet if after else torch.zeros_like(maps[0]), group=plan.outer)
        if not before:
            return None
        rank = plan.position
        earlier = exits[rank + 1:rank + 1 + before].flip(0) if reverse else exits[rank - before:rank]
        return _scan(earlier[1:], earlier[0, ..., :v], block)

    # The incoming interval is earlier than both accumulators. Prepend it
    # to the exclusive entry and only extend the outgoing packet if reused.
    entry = None
    for src, dst, recv_state, send_state, extend in plan.rounds(reverse):
        send = recv = None
        if src is not None:
            cols = v if recv_state else maps.shape[-1]
            received = maps.new_empty((*maps.shape[1:-1], cols))
            recv = dist.irecv(received, src=src, group=plan.outer)
        if dst is not None:
            payload = packet[..., :v].contiguous() if send_state else packet
            send = dist.isend(payload, dst=dst, group=plan.outer)
        try:
            if recv is not None:
                recv.wait()
                entry = received if entry is None else _scan(entry.unsqueeze(0), received, block)
                if extend:
                    packet = _scan(packet.unsqueeze(0), received, block)
        finally:
            if send is not None:
                send.wait()
    return entry


def grouped_scan(context, summary, output, block: int, reverse: bool, state_v_first: bool):
    """Exchange value heads locally, scan owners across groups and return one entry per CP rank."""
    plan = context.summary_plan
    local = plan.local
    width = dist.get_world_size(local)
    heads, k, cols = summary.shape
    v = cols - k
    # Uneven shards keep the same owner in every group, including empty shards.
    counts = shares = None
    owned = heads // width
    if heads % width:
        counts = [(i + 1) * heads // width - i * heads // width for i in range(width)]
        owned = counts[dist.get_rank(local)]
        shares = [owned] * width
    if context.num_seqs > 1:
        # The outgoing document starts on this rank and cannot inherit the incoming state.
        summary[..., v:].zero_()
    maps = summary.new_empty((width * owned, k, cols))
    dist.all_to_all_single(maps, summary, output_split_sizes=shares, input_split_sizes=counts, group=local)
    if owned:
        maps = maps.view(width, owned, k, cols)
        if reverse:
            maps = maps.flip(0)
        entry = _outer_entry(maps, plan, reverse, block)
        if entry is None:
            entry = maps.new_zeros((owned, k, v))
        states = _scan(maps[:-1], entry, block, store_all=True)
        entries = (states.flip(0) if reverse else states).reshape(width * owned, k, v)
    else:
        entries = summary.new_empty((0, k, v))
    result = summary.new_empty((heads, k, v)) if state_v_first else output
    dist.all_to_all_single(result, entries.contiguous(), output_split_sizes=counts, input_split_sizes=shares, group=local)
    if state_v_first:
        output.copy_(result.transpose(-1, -2))
