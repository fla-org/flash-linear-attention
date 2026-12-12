# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Ordered, reset-segmented scans of affine state maps."""

import torch.distributed as dist

from fla.ops.cp.comm import initialize_p2p_group


def scan_edges(context, rank: int, size: int, forward: bool):
    """Yield group-relative (source, target) pairs, then an exclusive neighbor shift.

    A document's final rank consumes its entry but need not export its exit.
    With multiple local documents, the outgoing map starts at this rank even
    when its first document still needs a predecessor. Reverse the virtual rank
    order to apply the same rule to the first document's backward map.
    This uses O(log(size)) CPU work, independent of the number of documents.
    """
    position = rank if forward else size - 1 - rank
    before = context.pre_num_ranks if forward else context.post_num_ranks
    after = context.post_num_ranks if forward else context.pre_num_ranks
    first = position - before if context.num_seqs == 1 else position
    last = position + after

    def peer(index):
        return index if forward else size - 1 - index

    distance = 1
    while distance < size:
        source = peer(position - distance) if position < last and position - distance >= first else None
        target = peer(position + distance) if position + distance < last else None
        yield source, target
        distance *= 2
    # `before` describes the receiving document, which can differ from the outgoing one.
    yield peer(position - 1) if before else None, peer(position + 1) if after else None


def recursive_doubling(context, summary, incoming, compose, forward: bool, state_v_first: bool) -> None:
    """Fill an exclusive entry using ordered doubling followed by a neighbor shift.

    Each round sends the previous round's map, then forms current o received.
    Forward and backward use their own local S/M and G/N summaries respectively;
    no inverse, approximation, or persistent per-round tensor cache is used.
    """
    group = context.group
    initialize_p2p_group(group, incoming.device)
    rank, size = dist.get_rank(group), dist.get_world_size(group)
    rounds = list(scan_edges(context, rank, size, forward))
    current = summary
    for source, target in rounds[:-1]:
        ops = []
        if source is not None:
            received = current.new_empty(current.shape)
            ops.append(dist.P2POp(dist.irecv, received, dist.get_global_rank(group, source), group))
        if target is not None:
            ops.append(dist.P2POp(dist.isend, current, dist.get_global_rank(group, target), group))
        if ops:
            for handle in dist.batch_isend_irecv(ops):
                handle.wait()
        if source is not None:
            current = compose(current, received)
    source, target = rounds[-1]
    ops = []
    if source is not None:
        ops.append(dist.P2POp(dist.irecv, incoming, dist.get_global_rank(group, source), group))
    if target is not None:
        V = incoming.shape[-2] if state_v_first else incoming.shape[-1]
        outgoing = current[..., :V]
        if state_v_first:
            outgoing = outgoing.transpose(-1, -2)
        outgoing = outgoing.contiguous()
        ops.append(dist.P2POp(dist.isend, outgoing, dist.get_global_rank(group, target), group))
    if ops:
        for handle in dist.batch_isend_irecv(ops):
            handle.wait()
