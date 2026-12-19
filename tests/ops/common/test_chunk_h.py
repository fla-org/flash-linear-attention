# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch
import torch.nn.functional as F

from fla.ops.common.chunk_h import chunk_bwd_dh, chunk_fwd_h
from fla.ops.utils import chunk_local_cumsum
from fla.ops.utils.constant import RCP_LN2
from fla.utils import IS_NPU, assert_close, device


def poison_tail(x: torch.Tensor, chunk_size: int) -> torch.Tensor:
    B, T = x.shape[:2]
    storage = torch.full((B * T + chunk_size, *x.shape[2:]), float('nan'), dtype=x.dtype, device=x.device)
    logical = storage[:B * T].view_as(x)
    logical.copy_(x)
    assert logical.is_contiguous()
    return logical


@pytest.mark.skipif(not IS_NPU, reason='Ascend state-kernel DMA regression')
@pytest.mark.parametrize(
    ('B', 'T', 'H', 'K', 'V', 'gate_kind', 'state_v_first', 'dtype', 'offsets', 'states_in_fp32'),
    [
        pytest.param(1, 65, 4, 32, 32, 'gv', True, torch.float16, None, False, id='value-gate-one-token-tail'),
        pytest.param(1, 15, 4, 64, 64, 'gk', False, torch.float16, [0, 1, 15], True, id='key-gate-packed-tails'),
        pytest.param(2, 33, 2, 17, 48, 'g', False, torch.bfloat16, None, False, id='scalar-gate-odd-dims'),
        pytest.param(1, 64, 2, 32, 32, 'g_gamma', True, torch.float32, None, True, id='gamma-aligned'),
        pytest.param(1, 1025, 2, 64, 60, 'gk', True, torch.float16, None, True, id='key-gate-long-tail'),
        pytest.param(2, 129, 2, 33, 35, 'none', False, torch.float32, None, True, id='ungated-multi-chunk-tail'),
        pytest.param(1, 17, 2, 8, 8, 'gk', False, torch.float16, None, True, id='sub-16-key-value-tail'),
        pytest.param(1, 17, 2, 32, 8, 'gv', True, torch.float32, [0, 1, 17], True, id='sub-16-value-packed'),
    ],
)
def test_chunk_state_poisoned_tail(B, T, H, K, V, gate_kind, state_v_first, dtype, offsets, states_in_fp32, monkeypatch):
    torch.manual_seed(42)
    monkeypatch.setenv('TRITON_F32_DEFAULT', 'ieee')
    chunk_size = 64
    scale = K**-0.5
    q = poison_tail(torch.randn(B, T, H, K, dtype=dtype, device=device), chunk_size)
    k = poison_tail(torch.randn_like(q), chunk_size)
    v = poison_tail(torch.randn(B, T, H, V, dtype=dtype, device=device), chunk_size)
    do = poison_tail(torch.randn_like(v), chunk_size)
    if gate_kind == 'none':
        gate = None
    elif gate_kind == 'g_gamma':
        gate = F.logsigmoid(torch.randn(H, device=device))
    else:
        gate_shape = (B, T, H) if gate_kind == 'g' else (B, T, H, K if gate_kind == 'gk' else V)
        gate = F.logsigmoid(torch.randn(gate_shape, dtype=dtype, device=device))
    segments = [(i, 0, T) for i in range(B)] if offsets is None else [(0, bos, eos)
                                                                      for bos, eos in zip(offsets[:-1], offsets[1:])]
    h0 = torch.randn(len(segments), H, K, V, device=device, requires_grad=True)
    dht = torch.randn_like(h0)
    loss = h0.new_zeros(())
    chunk_states, final_states, boundary_states = [], [], []
    for i_n, (i_b, bos, eos) in enumerate(segments):
        state = h0[i_n]
        states = []
        for i_t in range(bos, eos):
            if (i_t - bos) % chunk_size == 0:
                states.append(state.detach().clone())
            if gate_kind == 'none':
                decay = 1.
            elif gate_kind == 'g_gamma':
                decay = gate.exp2()[:, None, None]
            elif gate_kind == 'g':
                decay = gate[i_b, i_t].float().exp()[:, None, None]
            elif gate_kind == 'gk':
                decay = gate[i_b, i_t].float().exp()[:, :, None]
            else:
                decay = gate[i_b, i_t].float().exp()[:, None, :]
            state = state * decay + k[i_b, i_t].float()[:, :, None] * v[i_b, i_t].float()[:, None, :]
            out = torch.einsum('hk,hkv->hv', q[i_b, i_t].float(), state) * scale
            loss = loss + (out * do[i_b, i_t]).sum()
            if (i_t - bos + 1) % chunk_size == 0 or i_t == eos - 1:
                state = state.clone()
                boundary_states.append(state)
        loss = loss + (state * dht[i_n]).sum()
        chunk_states.append(torch.stack(states))
        final_states.append(state)
    ref_dh0, *ref_dh = torch.autograd.grad(loss, (h0, *boundary_states))
    ref_dh = torch.stack(ref_dh).reshape(B, -1, H, K, V)
    ref_h = torch.stack(chunk_states) if offsets is None else torch.cat(chunk_states).unsqueeze(0)
    ref_ht = torch.stack(final_states)
    cu_seqlens = torch.tensor(offsets, dtype=torch.int32, device=device) if offsets is not None else None
    if gate_kind == 'none':
        gate_kwargs = {}
    else:
        gate_value = gate if gate_kind == 'g_gamma' else poison_tail(
            chunk_local_cumsum(gate, chunk_size=chunk_size, scale=RCP_LN2, cu_seqlens=cu_seqlens), chunk_size,
        )
        gate_kwargs = {gate_kind: gate_value}
    h0_in = h0.transpose(-1, -2).contiguous() if state_v_first else h0
    dht_in = dht.transpose(-1, -2).contiguous() if state_v_first else dht
    h, ht = chunk_fwd_h(
        k=k, v=v, **gate_kwargs, h0=h0_in, output_final_state=True,
        state_v_first=state_v_first, cu_seqlens=cu_seqlens, chunk_size=chunk_size, states_in_fp32=states_in_fp32,
    )
    dh, dh0 = chunk_bwd_dh(
        q=q, k=k, v=v, **gate_kwargs, do=do, h0=h0_in, dht=dht_in, scale=scale,
        state_v_first=state_v_first, cu_seqlens=cu_seqlens, chunk_size=chunk_size, states_in_fp32=states_in_fp32,
    )
    if state_v_first:
        h, ht, dh, dh0 = (x.transpose(-1, -2) for x in (h, ht, dh, dh0))
    assert_close('h', ref_h, h, 0.005)
    assert_close('ht', ref_ht, ht, 0.005)
    assert_close('dh0', ref_dh0, dh0, 0.005)
    assert_close('dh', ref_dh, dh, 0.005)
    assert torch.isfinite(dh).all()
