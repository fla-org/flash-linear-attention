# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch

from fla.ops.common.chunk_o import chunk_bwd_dv
from fla.utils import IS_NPU, assert_close, device


@pytest.mark.skipif(not IS_NPU, reason="Ascend CV workspace regression")
@pytest.mark.parametrize(
    ('B', 'T', 'HV'),
    [
        pytest.param(1, 33, 2, id="equal-heads"),
        pytest.param(2, 65, 4, id="grouped-heads"),
    ],
)
def test_chunk_bwd_dv_gateless(B: int, T: int, HV: int):
    torch.manual_seed(42)
    H, K, V, BT = 2, 33, 35, 16
    q = torch.randn(B, T, H, K) * 0.2
    k = torch.randn_like(q) * 0.2
    do = torch.randn(B, T, HV, V) * 0.2
    dh = torch.randn(B, (T + BT - 1) // BT, HV, K, V) * 0.2
    ref = torch.empty_like(do)
    for i, start in enumerate(range(0, T, BT)):
        rows = slice(start, start + BT)
        qi = q[:, rows].repeat_interleave(HV // H, dim=2).transpose(1, 2)
        ki = k[:, rows].repeat_interleave(HV // H, dim=2).transpose(1, 2)
        a = (ki @ qi.transpose(-1, -2)).triu() * K ** -0.5
        ref[:, rows] = (a @ do[:, rows].transpose(1, 2) + ki @ dh[:, i]).transpose(1, 2)

    dv = chunk_bwd_dv(q=q.to(device), k=k.to(device), do=do.to(device), dh=dh.to(device), chunk_size=BT)
    assert torch.isfinite(dv).all()
    assert_close('dv', ref.to(device), dv, 0.005)
