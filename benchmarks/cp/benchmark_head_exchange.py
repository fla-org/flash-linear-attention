# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Compare KDA boundary exchange on contiguous CP groups using synthetic BF16 inputs.

torchrun --standalone --nproc-per-node=4 -m benchmarks.cp.benchmark_head_exchange --case 4,6,8192,128
"""

import argparse
import json
import os
from datetime import timedelta
from statistics import median

import torch
import torch.distributed as dist
import triton

from fla.ops.cp import build_cp_context
from fla.ops.kda import chunk_kda


def make_step(group, heads, tokens, dim, packed, baseline_only):
    size = dist.get_world_size(group)
    rank = dist.get_rank(group)
    local = tokens // size
    cuts = [0, tokens]
    if packed:
        # Irregular cuts, an exact rank boundary and a one-token tail.
        cuts = sorted({0, 17, local + 11, 2 * tokens // 5, (size // 2) * local, tokens - 1, tokens})
    cu_cpu = torch.tensor(cuts, dtype=torch.long)
    cu = cu_cpu.cuda()
    contexts = [build_cp_context(cu_seqlens=cu, group=group, cu_seqlens_cpu=cu_cpu)]
    if not baseline_only:
        contexts.append(build_cp_context(cu_seqlens=cu, group=group, cu_seqlens_cpu=cu_cpu, head_exchange=True))

    torch.manual_seed(1234 + rank)
    shape = (1, local, heads)
    q, k, v, g, do = [torch.randn(*shape, dim, device='cuda', dtype=torch.bfloat16) for _ in range(5)]
    beta = torch.rand(shape, device='cuda', dtype=torch.bfloat16)
    a_log = torch.zeros(heads, device='cuda')
    bias = torch.full((heads * dim,), -9.0, device='cuda')
    inputs = (q, k, v, g, beta, a_log, bias)
    for x in inputs:
        x.requires_grad_()

    def step(index, middle=None):
        y, _ = chunk_kda(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            A_log=a_log,
            dt_bias=bias,
            safe_gate=True,
            lower_bound=-5.0,
            use_gate_in_kernel=True,
            use_qk_l2norm_in_kernel=True,
            cp_context=contexts[index],
        )
        if middle is not None:
            middle.record()
        return (y.detach(), *torch.autograd.grad(y, inputs, do))

    return step


def check(step):
    from torch.distributed.tensor.debug import CommDebugMode

    ref = step(0)
    with CommDebugMode() as comm:
        result = step(1)
    if comm.get_comm_counts().get(torch.ops.c10d.alltoall_base_, 0) != 4:
        raise RuntimeError('Expected two all-to-alls each for forward and backward.')
    checks = []
    for a, b in zip(ref, result, strict=True):
        assert a.dtype == b.dtype and a.shape == b.shape
        same = (a.contiguous().view(torch.uint8) == b.contiguous().view(torch.uint8)).all()
        checks.append(torch.isfinite(a).all() & same)
    passed = torch.stack(checks).int()
    dist.all_reduce(passed, op=dist.ReduceOp.MIN)
    if not passed.all():
        diff = torch.stack([(a.float() - b.float()).abs().amax() for a, b in zip(ref, result, strict=True)])
        dist.all_reduce(diff, op=dist.ReduceOp.MAX)
        raise AssertionError(f'Output or gradient mismatch: {passed.tolist()}, max abs {diff.tolist()}')


def measure(step, args, group):
    modes = ['allgather'] if args.baseline_only else ['allgather', 'head_exchange']
    times = [[] for _ in modes]
    start, middle, end = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    for i in range(-args.warmup, args.steps):
        order = range(len(modes))
        for index in reversed(order) if (i + args.reverse) % 2 else order:
            if i < 0:
                step(index)
                continue
            torch.cuda.synchronize()
            dist.barrier()
            torch.cuda.reset_peak_memory_stats()
            start.record()
            step(index, middle)
            end.record()
            end.synchronize()
            times[index].append([
                start.elapsed_time(middle),
                middle.elapsed_time(end),
                start.elapsed_time(end),
                torch.cuda.max_memory_allocated() / 2**20,
            ])
    local = torch.tensor(times, device='cuda', dtype=torch.float64)
    dist.all_reduce(local, op=dist.ReduceOp.MAX, group=group)
    world = torch.empty(dist.get_world_size(), *local.shape, device='cuda', dtype=local.dtype)
    dist.all_gather_into_tensor(world.view(-1), local.view(-1))
    if dist.get_rank() == 0:
        results = {}
        for mode, groups in zip(modes, world[::dist.get_world_size(group)].transpose(0, 1).tolist(), strict=True):
            results[mode] = [
                dict(
                    fwd_ms=median(fwd),
                    bwd_ms=median(bwd),
                    total_ms=median(total),
                    peak_mib=max(peak),
                    samples=total,
                )
                for fwd, bwd, total, peak in (zip(*samples, strict=True) for samples in groups)
            ]
        return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', action='append', required=True, help='CP,heads,global_tokens,dim (repeatable)')
    parser.add_argument('--warmup', type=int, default=6)
    parser.add_argument('--steps', type=int, default=16)
    parser.add_argument('--reverse', action='store_true', help='Time head exchange first in even steps')
    parser.add_argument('--baseline-only', action='store_true', help='Run on an unmodified checkout')
    args = parser.parse_args()
    device = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(device)
    dist.init_process_group('nccl', timeout=timedelta(minutes=20))
    dist.barrier(device_ids=[device])
    rank, world = dist.get_rank(), dist.get_world_size()
    if rank == 0:
        print(
            'HX_ENV',
            torch.cuda.get_device_name(),
            torch.__version__,
            torch.version.cuda,
            triton.__version__,
            torch.cuda.nccl.version(),
            args,
            flush=True,
        )
    groups = {world: dist.group.WORLD}
    for case in args.case:
        size, heads, tokens, dim = map(int, case.split(','))
        if size < 2 or world % size or tokens % size or tokens // size < 64:
            raise ValueError(f'Invalid shape or CP group for {world} ranks: {case}')
        if size not in groups:
            first = (rank // size) * size
            groups[size] = dist.new_group(ranks=list(range(first, first + size)), use_local_synchronization=True)
        group = groups[size]
        for packed in (False, True):
            if rank == 0:
                print('HX_START', case, packed, flush=True)
            step = make_step(group, heads, tokens, dim, packed, args.baseline_only)
            if not args.baseline_only:
                check(step)
            stats = measure(step, args, group)
            if rank == 0:
                print('HX_RESULT', json.dumps(dict(case=case, packed=packed, stats=stats)), flush=True)
            del step
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
