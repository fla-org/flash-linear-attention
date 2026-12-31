# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import logging
import os
from datetime import timedelta

import torch
import torch.distributed as dist

from fla.utils import IS_NVIDIA, device_torch_lib


def shard_tensor(tensor: torch.Tensor, rank: int, world_size: int, layout: str = 'contiguous') -> torch.Tensor:
    """Select one rank's tokens without changing their dtype or gradient ownership."""
    parts = world_size * (2 if layout == 'zigzag' else 1)
    assert tensor.shape[1] % parts == 0
    part_len = tensor.shape[1] // parts
    front = tensor[:, rank * part_len:(rank + 1) * part_len]
    if layout == 'contiguous':
        return front
    back_start = (parts - 1 - rank) * part_len
    return torch.cat((front, tensor[:, back_start:back_start + part_len]), dim=1)


def gather_global(tensor: torch.Tensor, world_size: int, layout: str = 'contiguous') -> torch.Tensor:
    tensor = tensor.contiguous()
    gathered = [torch.empty_like(tensor) for _ in range(world_size)]
    dist.all_gather(gathered, tensor)
    if layout == 'zigzag':
        part_len = tensor.shape[1] // 2
        # undo the zigzag permutation: fronts in rank order, then backs reversed
        gathered = [part[:, :part_len] for part in gathered] + [part[:, part_len:] for part in reversed(gathered)]
    return torch.cat(gathered, dim=1)


def run_head_exchange(rank, world_size, run_chunk, **kwargs):
    """Check the real collectives as well as the reference outputs and gradients."""
    from torch.distributed.tensor.debug import CommDebugMode

    with CommDebugMode() as comm:
        run_chunk(rank=rank, world_size=world_size, head_exchange=True, **kwargs)
    counts = comm.get_comm_counts()
    exchange = IS_NVIDIA and kwargs.get('layout', 'contiguous') == 'contiguous'
    assert counts.get(torch.ops.c10d.alltoall_base_, 0) == (4 if exchange else 0)
    assert counts.get(torch.ops.c10d._allgather_base_, 0) == (0 if exchange else 2)


def _run_worker(rank, world_size, init_method, backend, worker, kwargs, destroy_process_group):
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(world_size))
    device_torch_lib.set_device(rank)
    # 910B3's barrier is a socket AllReduce. Its default 120s connect limit expires while
    # rank 0 is still compiling the reference. 910_93 uses SIO and does not need this.
    if backend == 'hccl' and '910B3' in device_torch_lib.get_device_name(rank):
        os.environ.setdefault('HCCL_CONNECT_TIMEOUT', '600')
    try:
        dist.init_process_group(
            backend=backend,
            init_method=init_method,
            rank=rank,
            world_size=world_size,
            timeout=timedelta(minutes=10),
        )
        worker(rank=rank, world_size=world_size, **kwargs)
    finally:
        # graph workers keep captured communicators alive until process exit
        if destroy_process_group and dist.is_initialized():
            dist.destroy_process_group()
