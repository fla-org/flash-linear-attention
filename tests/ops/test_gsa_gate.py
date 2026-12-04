# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch

from fla.ops.gsa.gate import fused_additive_gate
from fla.utils import IS_NPU, assert_close, device


@pytest.mark.skipif(not IS_NPU, reason='Ascend additive-gate compilation and gradient regression')
@pytest.mark.parametrize(
    ('B', 'T', 'H', 'K', 'dtype', 'has_state', 'offsets', 'amplitude'),
    [
        pytest.param(2, 65, 2, 32, torch.float32, False, None, 1., id='dense-fp32-tail'),
        pytest.param(2, 65, 3, 35, torch.float16, True, None, 20., id='dense-fp16-carry-wide-logits'),
        pytest.param(1, 33, 1, 48, torch.bfloat16, False, None, 1., id='dense-bf16-tail'),
        pytest.param(1, 65, 2, 32, torch.float32, True, [0, 0, 1, 17, 65], 1., id='packed-fp32-empty-carry'),
        pytest.param(1, 65, 2, 33, torch.float16, True, [0, 0, 1, 17, 65], 20., id='packed-fp16-wide-logits'),
    ],
)
def test_additive_gate_state_and_gradients(B, T, H, K, dtype, has_state, offsets, amplitude):
    torch.manual_seed(42)
    x = (torch.randn(B, T, H, K, device=device, dtype=dtype) * amplitude).requires_grad_()
    segments = [(i, 0, T) for i in range(B)] if offsets is None else [(0, a, b) for a, b in zip(offsets[:-1], offsets[1:])]
    state = torch.randn(len(segments), 1, H, K, device=device, requires_grad=True) if has_state else None
    cpu_x = x.detach().float().cpu().requires_grad_()
    cpu_state = state.detach().cpu().requires_grad_() if state is not None else None
    normalized, gates, finals = [], [], []
    for n, (batch, bos, eos) in enumerate(segments):
        values = cpu_x[batch:batch + 1, bos:eos]
        if cpu_state is None:
            z = values.logcumsumexp(1)
            previous = torch.cat((z[:, :1], z[:, :-1]), dim=1)
        else:
            prefix = cpu_state[n:n + 1]
            z = torch.cat((prefix, values), dim=1).logcumsumexp(1)[:, 1:]
            previous = torch.cat((prefix, z), dim=1)[:, :eos - bos]
        normalized.append((values - z).exp().to(dtype))
        gates.append((previous - z).to(dtype))
        finals.append(z[:, -1:] if eos > bos else cpu_state[n:n + 1])
    axis = 0 if offsets is None else 1
    expected = (torch.cat(normalized, dim=axis), torch.cat(gates, dim=axis), torch.cat(finals, dim=0))
    upstream = tuple(torch.randn_like(value) for value in expected)
    cpu_inputs = (cpu_x, cpu_state) if cpu_state is not None else (cpu_x,)
    ref_grads = torch.autograd.grad(sum((value * grad).sum() for value, grad in zip(expected, upstream)), cpu_inputs)
    saved = tuple(value.detach().clone() for value in ((x, state) if state is not None else (x,)))
    actual = fused_additive_gate(
        x, initial_state=state,
        cu_seqlens=torch.tensor(offsets, dtype=torch.int32, device=device) if offsets is not None else None,
    )
    inputs = (x, state) if state is not None else (x,)
    actual_grads = torch.autograd.grad(
        sum((value * grad.to(device)).sum() for value, grad in zip(actual, upstream)), inputs,
    )
    for name, ref, tri in zip(('normalized', 'gates', 'final_state'), expected, actual):
        assert torch.isfinite(tri).all()
        assert_close(name, ref, tri.cpu(), 0.005)
    for name, ref, tri in zip(('dx', 'dinitial_state'), ref_grads, actual_grads):
        assert torch.isfinite(tri).all()
        assert_close(name, ref, tri.float().cpu(), 0.005)
    for before, after in zip(saved, inputs):
        torch.testing.assert_close(before, after, rtol=0, atol=0)
