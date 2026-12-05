# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Direct forward and backward coverage for Ascend GSA subchunks."""

import pytest
import torch
import torch.nn.functional as F

from fla.ops.gsa.chunk_bwd import chunk_gsa_bwd_k
from fla.ops.gsa.chunk_fwd import chunk_gsa_fwd_k
from fla.ops.utils import chunk_local_cumsum
from fla.ops.utils.constant import RCP_LN2
from fla.utils import IS_NPU, assert_close, device


@pytest.mark.skipif(not IS_NPU, reason='Ascend GSA forward accumulator regression')
@pytest.mark.parametrize(
    ('T', 'K', 'V', 'dtype', 'state_v_first', 'chunk_size', 'offsets'),
    [
        (63, 64, 32, torch.float16, True, 64, None),
        (65, 33, 48, torch.float32, False, 64, None),
        (65, 33, 48, torch.float16, True, 32, [0, 1, 17, 65]),
        (17, 32, 32, torch.float32, True, 16, None),
        (129, 60, 64, torch.float16, True, 64, None),
    ],
)
def test_chunk_stages(T, K, V, dtype, state_v_first, chunk_size, offsets):
    torch.manual_seed(42)
    B, H = (2 if offsets is None else 1), 2
    q = torch.randn(B, T, H, K, dtype=dtype, device=device)
    k = torch.randn_like(q)
    v = torch.randn(B, T, H, V, dtype=dtype, device=device)
    gates = F.logsigmoid(torch.randn_like(v)).float()
    segments = [(b, 0, T) for b in range(B)] if offsets is None else [
        (0, bos, eos) for bos, eos in zip(offsets[:-1], offsets[1:])
    ]
    h0 = torch.randn(len(segments), H, K, V, device=device)
    q_cpu, k_cpu, v_cpu, g_cpu = (x.float().cpu().requires_grad_() for x in (q, k, v, gates))
    cpu_h0 = h0.cpu().requires_grad_()
    ref = torch.zeros_like(v_cpu)
    states = []
    for n, (b, bos, eos) in enumerate(segments):
        state = cpu_h0[n]
        for t in range(bos, eos):
            state = state * g_cpu[b, t].exp().unsqueeze(-2) + k_cpu[b, t].unsqueeze(-1) * v_cpu[b, t].unsqueeze(-2)
            ref[b, t] = (state * q_cpu[b, t].unsqueeze(-1)).sum(-2) * K**-0.5
        states.append(state)
    do, dht = torch.randn_like(v), torch.randn_like(h0)
    ref_grads = torch.autograd.grad(
        (ref * do.float().cpu()).sum() + (torch.stack(states) * dht.cpu()).sum(),
        (q_cpu, k_cpu, v_cpu, g_cpu, cpu_h0),
    )
    cu_seqlens = torch.tensor(offsets, device=device, dtype=torch.int32) if offsets is not None else None
    cumulative = chunk_local_cumsum(gates, chunk_size=chunk_size, scale=RCP_LN2, cu_seqlens=cu_seqlens)
    initial = h0.transpose(-1, -2).contiguous() if state_v_first else h0
    inputs = (q, k, v, cumulative, initial)
    saved = tuple(x.clone() for x in inputs)
    h, ht, out = chunk_gsa_fwd_k(
        q=q, k=k, v=v, g=cumulative, scale=K**-0.5, h0=initial,
        output_final_state=True, state_v_first=state_v_first,
        cu_seqlens=cu_seqlens, chunk_size=chunk_size,
    )
    actual_grads = chunk_gsa_bwd_k(
        q=q, k=k, v=v, g=cumulative, h=h, h0=initial, o=out, do=do,
        dht=dht.transpose(-1, -2).contiguous() if state_v_first else dht,
        dg=torch.zeros_like(cumulative), scale=K**-0.5,
        state_v_first=state_v_first, cu_seqlens=cu_seqlens, chunk_size=chunk_size,
    )
    if state_v_first:
        actual_grads = (*actual_grads[:-1], actual_grads[-1].transpose(-1, -2))
    for name, expected, actual in zip(('dq', 'dk', 'dv', 'dg', 'dh0'), ref_grads, actual_grads):
        assert torch.isfinite(actual).all(), f"nonfinite {name}"
        assert_close(name, expected, actual.float().cpu(), 0.005)
    ht = ht.transpose(-1, -2) if state_v_first else ht
    assert_close('o', ref, out.float().cpu(), 0.005)
    assert_close('ht', torch.stack(states), ht.cpu(), 0.005)
    assert torch.isfinite(out).all() and torch.isfinite(ht).all()
    for expected, actual in zip(saved, inputs):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
