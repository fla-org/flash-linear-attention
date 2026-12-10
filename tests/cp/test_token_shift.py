# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Compare CP token shift outputs and gradients across packed sequence boundaries."""

import pytest
import torch
import torch.distributed as dist

from fla.modules.token_shift import token_shift
from fla.modules.token_shift.naive import naive_token_shift
from fla.ops.cp import build_cp_context
from fla.utils import assert_close, device
from tests.cp.utils import gather_global, shard_tensor

pytestmark = pytest.mark.skipif(
    device not in ("cuda", "npu"),
    reason="requires CUDA, ROCm, or Ascend devices",
)


def _run_token_shift(
    rank: int,
    world_size: int,
    D: int,
    lengths: list[int],
    dtype: torch.dtype,
    layout: str = 'contiguous',
):
    T = sum(lengths)
    parts = world_size * (2 if layout == 'zigzag' else 1)
    assert T % parts == 0, f"T={T} must be divisible by parts={parts}"

    torch.manual_seed(42)
    B = 1

    x_global = torch.randn(B, T, D, device=device, dtype=dtype) * 10
    dy_global = torch.randn(B, T, D, device=device, dtype=dtype)

    cu_seqlens_list = [0] + torch.cumsum(torch.tensor(lengths), 0).tolist()
    cu_seqlens_global = torch.tensor(cu_seqlens_list, device=device, dtype=torch.int32)

    ref_out, ref_dx = None, None

    if rank == 0:
        x_ref = x_global.clone().detach().requires_grad_(True)
        y_ref = naive_token_shift(x=x_ref, cu_seqlens=cu_seqlens_global)
        y_ref.backward(dy_global)
        ref_out = y_ref.detach()
        ref_dx = x_ref.grad.detach()

    dist.barrier()

    context = build_cp_context(cu_seqlens=cu_seqlens_global, group=dist.group.WORLD, layout=layout)

    x_local = shard_tensor(x_global, rank=rank, world_size=world_size, layout=layout).clone().detach().requires_grad_(True)
    dy_local = shard_tensor(dy_global, rank=rank, world_size=world_size, layout=layout).clone()

    dist.barrier()

    y_local = token_shift(
        x=x_local,
        cp_context=context,
    )

    y_local.backward(dy_local)

    y_cp_global = gather_global(y_local, world_size=world_size, layout=layout)
    dx_cp_global = gather_global(x_local.grad, world_size=world_size, layout=layout)

    if rank == 0:
        assert torch.isfinite(y_cp_global).all()
        assert torch.isfinite(dx_cp_global).all()
        ratio = 0.001 if dtype == torch.float32 else 0.005
        assert_close("Output", ref_out, y_cp_global, ratio=ratio)
        assert_close("dx", ref_dx, dx_cp_global, ratio=ratio)


@pytest.mark.parametrize(
    ('world_size', 'lengths', 'layout', 'dtype'),
    [
        pytest.param(2, [300, 400, 324], 'contiguous', torch.float32, id='cp2-sequence-cut'),
        pytest.param(2, [512, 512], 'contiguous', torch.float32, id='cp2-boundary-aligned'),
        pytest.param(4, [700, 324], 'contiguous', torch.bfloat16, id='cp4-sequence-cut-bf16'),
        pytest.param(4, [1024], 'contiguous', torch.float32, id='cp4-single-sequence'),
        pytest.param(2, [100, 150, 200, 250, 124, 100, 100], 'contiguous', torch.float32, id='cp2-short-sequences'),
        pytest.param(2, [513, 511], 'contiguous', torch.float32, id='cp2-tail-1'),
        pytest.param(2, [300, 400, 324], 'zigzag', torch.bfloat16, id='cp2-zigzag-sequence-cut-bf16'),
        pytest.param(4, [700, 324], 'zigzag', torch.float32, id='cp4-zigzag-sequence-cut'),
        pytest.param(4, [256, 256, 256, 256], 'zigzag', torch.float32, id='cp4-zigzag-boundary-aligned'),
        pytest.param(4, [1024], 'zigzag', torch.float32, id='cp4-zigzag-single-sequence'),
    ],
)
def test_token_shift(run_distributed, world_size: int, lengths: list[int], layout: str, dtype: torch.dtype):
    run_distributed(
        worker=_run_token_shift,
        world_size=world_size,
        D=128,
        lengths=lengths,
        dtype=dtype,
        layout=layout,
    )
