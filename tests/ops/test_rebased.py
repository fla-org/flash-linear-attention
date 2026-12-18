# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch

from fla.ops.rebased import parallel_rebased
from fla.ops.rebased.naive import naive_parallel_rebased
from fla.utils import assert_close, device


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'dtype'),
    [
        pytest.param(*test, id=f"B{test[0]}-T{test[1]}-H{test[2]}-D{test[3]}-{test[4]}")
        for test in [
            (1, 65, 2, 64, torch.float16),   # NV == 1
            (1, 65, 2, 256, torch.float16),  # NV > 1
            (1, 65, 2, 257, torch.float16),  # NV > 1, unaligned V
            (2, 200, 2, 256, torch.float16),  # multi-chunk, NV > 1
        ]
    ],
)
@pytest.mark.smoke
def test_parallel_rebased(
    B: int,
    T: int,
    H: int,
    D: int,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    q = torch.randn((B, T, H, 16), dtype=dtype, device=device).requires_grad_()
    k = torch.randn((B, T, H, 16), dtype=dtype, device=device).requires_grad_()
    v = torch.randn((B, T, H, D), dtype=dtype, device=device).requires_grad_()
    do = torch.randn_like(v)

    ref = naive_parallel_rebased(
        *(x.float().transpose(1, 2) for x in (q, k, v)),
        use_norm=True,
    ).transpose(1, 2)
    ref.backward(do)
    ref_dq, q.grad = q.grad.clone(), None
    ref_dk, k.grad = k.grad.clone(), None
    ref_dv, v.grad = v.grad.clone(), None

    tri = parallel_rebased(q, k, v, use_scale=True, use_normalize=True)
    tri.backward(do)
    tri_dq, q.grad = q.grad.clone(), None
    tri_dk, k.grad = k.grad.clone(), None
    tri_dv, v.grad = v.grad.clone(), None

    assert_close('o', ref, tri, 0.005)
    assert_close('dq', ref_dq, tri_dq, 0.005)
    assert_close('dk', ref_dk, tri_dk, 0.005)
    assert_close('dv', ref_dv, tri_dv, 0.005)
