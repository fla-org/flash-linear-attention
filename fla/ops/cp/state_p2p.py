# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Actual-state P2P with per-head-group summary production on Ascend."""

import torch
import torch.distributed as dist

from fla.ops.cp.comm import check_p2p_backend


def state_p2p(context, summary, incoming, produce, apply, forward: bool) -> None:
    """Fill the local boundary state without gathering other ranks' summaries.

    `produce(start, count)` writes that head range of `summary`. Prepare tensors
    keep their original strides and head mapping. A separate producer stream
    can run the next group while the current stream receives/applies/sends.
    All work and buffers belong to this invocation, never to the shared context.
    """
    group = context.group
    check_p2p_backend(group, incoming.device)
    rank = dist.get_rank(group)
    receive = not (context.is_first_rank if forward else context.is_last_rank)
    send = not (context.is_last_rank if forward else context.is_first_rank)
    source = rank - 1 if forward else rank + 1
    target = rank + 1 if forward else rank - 1
    heads = summary.shape[0]
    chunks = context.p2p_head_chunks
    if chunks > heads:
        raise ValueError("p2p_head_chunks cannot exceed the number of value heads.")
    device_api = torch.get_device_module(incoming.device)
    current = device_api.current_stream()
    overlap = chunks > 1 and send
    producer = device_api.Stream() if overlap else current
    if overlap:
        producer.wait_stream(current)
    sends = []
    # A reset separates the first document's entry from the last document's exit.
    depends_on_entry = receive and context.num_seqs == 1
    for index in range(chunks):
        start, end = index * heads // chunks, (index + 1) * heads // chunks
        if send:
            with device_api.stream(producer):
                produce(start, end - start)
                if overlap:
                    ready = producer.record_event()
        recv_handle = None
        if receive:
            recv_handle = dist.irecv(incoming[start:end], dist.get_global_rank(group, source), group=group)
        if send:
            if overlap:
                current.wait_event(ready)
            if depends_on_entry:
                recv_handle.wait()
            outgoing = torch.empty_like(incoming[start:end])
            apply(summary[start:end], incoming[start:end] if depends_on_entry else None, outgoing)
            send_handle = dist.isend(outgoing, dist.get_global_rank(group, target), group=group)
            sends.append((send_handle, outgoing))
        if recv_handle is not None and not (send and depends_on_entry):
            recv_handle.wait()
    # Do not enqueue all receives before the first send on a shared HCCL stream.
    # Retain every send buffer until its Work has installed the completion dependency.
    for send_handle, outgoing in sends:
        send_handle.wait()
