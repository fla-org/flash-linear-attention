# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch
import torch.nn.functional as F

from fla.ops.gla.chunk import chunk_gla_bwd_dv
from fla.utils import IS_NPU, assert_close, device


def padded_tokens(x):
    storage = torch.full((1, x.shape[1] + 64, *x.shape[2:]), float('nan'), dtype=x.dtype, device=x.device)
    logical = storage[:, :x.shape[1]]
    logical.copy_(x)
    return logical


@pytest.mark.skipif(not IS_NPU, reason='Ascend GLA dv tail regression')
@pytest.mark.parametrize(('dtype', 'state_v_first', 'K', 'V'), [
    (torch.float32, False, 32, 48),
    (torch.float16, True, 32, 48),
    (torch.float32, True, 48, 35),
])
def test_gla_dv_packed_poisoned_tail(dtype, state_v_first, K, V):
    torch.manual_seed(42)
    offsets = [0, 1, 17, 65]
    H, BT = 2, 64
    k = padded_tokens(torch.randn(1, 65, H, K, device=device, dtype=dtype))
    do = padded_tokens(torch.randn(1, 65, H, V, device=device, dtype=dtype))
    A = padded_tokens(torch.zeros(1, 65, H, BT, device=device, dtype=dtype))
    g = padded_tokens(torch.zeros_like(k, dtype=torch.float32))
    dh = torch.randn(1, 3, H, K, V, device=device)
    expected = torch.zeros_like(do)
    for i, (bos, eos) in enumerate(zip(offsets[:-1], offsets[1:])):
        length = eos - bos
        local_A = torch.randn(H, length, length, device=device, dtype=dtype).tril().transpose(0, 1)
        A[0, bos:eos, :, :length] = local_A
        local_g = F.logsigmoid(torch.randn(length, H, K, device=device)).cumsum(0) / torch.log(torch.tensor(2., device=device))
        g[0, bos:eos] = local_g
        intra = torch.einsum('jht,jhv->thv', local_A.float(), do[0, bos:eos].float())
        weighted_k = k[0, bos:eos].float() * (local_g[-1:] - local_g).exp2()
        inter = torch.einsum('thk,hkv->thv', weighted_k, dh[0, i])
        expected[0, bos:eos] = (intra + inter).to(dtype)
    dh_input = dh.transpose(-1, -2).contiguous() if state_v_first else dh
    inputs = (k, g, A, do, dh_input)
    saved = tuple(x.clone() for x in inputs)
    actual = chunk_gla_bwd_dv(
        k=k, g=g, A=A, do=do, dh=dh_input, state_v_first=state_v_first,
        cu_seqlens=torch.tensor(offsets, device=device, dtype=torch.int32), chunk_size=BT,
    )
    assert_close('dv', expected, actual, 0.005)
    assert torch.isfinite(actual).all()
    for before, after in zip(saved, inputs):
        torch.testing.assert_close(before, after, rtol=0, atol=0)
