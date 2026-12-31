# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import torch
import torch.distributed as dist

if TYPE_CHECKING:
    from torch.distributed import ProcessGroup


class GroupedScan(NamedTuple):
    """Dependencies of one CP row in sequence order.

    `before` counts preceding rows of the first document and `after` counts
    subsequent rows of the last one. `through` means both documents coincide.
    """

    local: ProcessGroup
    outer: ProcessGroup
    peers: tuple[int, ...]
    position: int
    method: str
    before: int
    after: int
    through: bool

    def rounds(self, reverse: bool):
        """Yield exclusive scan edges in order, with state-only ends and no adjacent shift."""
        peers = self.peers[::-1] if reverse else self.peers
        before, after = (self.after, self.before) if reverse else (self.before, self.after)
        pos = self.position
        if reverse:
            pos = len(peers) - 1 - pos
        # A reset separates the outgoing suffix from the incoming prefix.
        history = before if self.through else 0
        distance = 1
        while distance <= max(before, after):
            src = peers[pos - distance] if distance <= before else None
            dst = peers[pos + distance] if distance <= after else None
            # A block reaching the document start already has a zero entry.
            # Only its state is needed. Otherwise it must include the transition.
            recv_state = before < 2 * distance
            send_state = history < distance
            extend = not send_state and 2 * distance <= after
            yield src, dst, recv_state, send_state, extend
            distance *= 2


def plan_grouped_scan(group, groups, method, offsets, part_len) -> GroupedScan:
    """Validate row and column order against the parent group before any state communication."""
    local, outer = groups
    if any(g is None or dist.get_world_size(g) < 1 for g in groups):
        raise ValueError("Each rank must belong to both summary groups")
    ranks = dist.get_process_group_ranks(group)
    width = dist.get_world_size(local)
    pos, lane = divmod(dist.get_rank(group), width)
    start = pos * width
    peers = dist.get_process_group_ranks(outer)
    if (
        len(ranks) % width
        or dist.get_process_group_ranks(local) != ranks[start:start + width]
        or peers != ranks[lane::width]
    ):
        raise ValueError("summary_groups must be consecutive rows and matching columns of the CP group in rank order")

    span = part_len * width
    ends = torch.tensor([pos * span, (pos + 1) * span - 1], dtype=offsets.dtype, device='cpu')
    head, tail = torch.searchsorted(offsets, ends, right=True).tolist()
    before = pos - int(offsets[head - 1]) // span
    after = (int(offsets[tail]) - 1) // span - pos
    if method == 'all_gather':
        # Only a decision shared by the entire column can remove a collective.
        cuts = torch.arange(1, len(peers), device='cpu') * span
        if torch.equal(offsets[torch.searchsorted(offsets, cuts)], cuts):
            method = 'local'
    return GroupedScan(local, outer, tuple(peers), pos, method, before, after, head == tail)
