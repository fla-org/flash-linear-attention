# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import math

import pytest
import torch

from fla.ops.common.chunk_o import chunk_bwd_dv
from fla.utils import IS_NPU, assert_close


def _with_poisoned_tail(x):
    storage = torch.full((x.numel() + 8192,), float('nan'), dtype=x.dtype, device='npu')
    logical = storage[:x.numel()].view(x.shape)
    logical.copy_(x)
    return logical


@pytest.mark.skipif(not IS_NPU, reason='Ascend common dv regression')
@pytest.mark.parametrize('dtype,T,K,V,BT,gate,vfirst,packed', [
    (torch.float16, 64, 64, 64, 32, 'gamma', False, False),
    (torch.float32, 63, 64, 64, 64, 'gamma', False, False),
    (torch.float16, 500, 60, 60, 64, 'gamma', False, False),
    (torch.float16, 65, 48, 60, 32, 'time', True, False),
    (torch.float32, 65, 33, 35, 16, 'none', False, False),
    (torch.bfloat16, 65, 64, 48, 64, 'gamma', True, False),
    (torch.float32, 65, 33, 35, 32, 'time', True, True),
    (torch.float16, 65, 48, 60, 64, 'gamma', False, True),
    (torch.float16, 64, 64, 64, 32, 'time', False, False),
    (torch.float16, 64, 64, 64, 32, 'none', False, False),
    (torch.float16, 64, 32, 64, 32, 'gamma', False, False),
    (torch.float16, 64, 48, 60, 32, 'gamma', False, False),
    (torch.float16, 16385, 64, 64, 32, 'gamma', False, False),
    (torch.float16, 32769, 48, 60, 64, 'gamma', False, True),
], ids=[
    'gamma-exact-fp16',
    'gamma-tail-fp32',
    'gamma-long-partial-features',
    'time-tail-vfirst',
    'gateless-odd-features',
    'gamma-bf16-vfirst',
    'packed-time-empty-sequence',
    'packed-gamma-tail',
    'time-exact-fp16',
    'gateless-exact-fp16',
    'gamma-one-key-tile',
    'gamma-partial-key',
    'dense-launch-chunks',
    'packed-launch-chunks',
])
def test_chunk_bwd_dv(dtype, T, K, V, BT, gate, vfirst, packed):
    torch.manual_seed(42)
    B, H, HV = (1 if packed else 2), 2, 4
    offsets = [0, 0, 1, 17, T] if packed else list(range(0, (B + 1) * T, T))
    chunks = [(b, i, min(i + BT, end)) for b, (start, end) in enumerate(zip(offsets, offsets[1:]))
              for i in range(start, end, BT)]
    q = torch.randn(B, T, H, K, dtype=dtype) * 0.2
    k = torch.randn_like(q) * 0.2
    do = torch.randn(B, T, HV, V, dtype=dtype) * 0.2
    dh = torch.randn(1, len(chunks), HV, K, V) * 0.2
    gamma = -torch.arange(1, HV + 1).float() / 64
    g = torch.zeros(B * T, HV)
    expected = torch.empty(B * T, HV, V)
    qf, kf, dof = (x.reshape(B * T, x.shape[-2], x.shape[-1]).float() for x in (q, k, do))
    for ci, (_, start, end) in enumerate(chunks):
        n = end - start
        local_g = torch.zeros(n, HV)
        if gate == 'gamma':
            local_g = torch.arange(1, n + 1).float()[:, None] * gamma
        elif gate == 'time':
            local_g = (-torch.rand(n, HV) * 0.1).cumsum(0)
        g[start:end] = local_g
        for h in range(HV):
            kh, qh = kf[start:end, h // 2], qf[start:end, h // 2]
            a = (kh @ qh.T) * (local_g[:, h][None, :] - local_g[:, h][:, None]).exp2()
            a = (a.triu() / math.sqrt(K)).to(dtype).float()
            inter = (kh @ dh[0, ci, h].to(dtype).float()) * (local_g[-1, h] - local_g[:, h]).exp2()[:, None]
            expected[start:end, h] = a @ dof[start:end, h] + inter
    dh = dh.reshape(B, -1, HV, K, V)
    if vfirst:
        dh = dh.transpose(-1, -2).contiguous()
    inputs = [_with_poisoned_tail(x) for x in (q, k, do, dh)]
    g_input = _with_poisoned_tail(g.reshape(B, T, HV)) if gate == 'time' else None
    gamma_input = gamma.npu() if gate == 'gamma' else None
    saved = [x.clone() for x in inputs]
    actual = chunk_bwd_dv(
        q=inputs[0], k=inputs[1], do=inputs[2], dh=inputs[3],
        g=g_input,
        g_gamma=gamma_input,
        state_v_first=vfirst, chunk_size=BT,
        cu_seqlens=torch.tensor(offsets, dtype=torch.int32, device='npu') if packed else None,
    )
    assert torch.isfinite(actual).all()
    assert_close('dv', expected.reshape(B, T, HV, V).to(dtype).npu(), actual, 0.005)
    for before, after in zip(saved, inputs):
        torch.testing.assert_close(before, after, rtol=0, atol=0)
