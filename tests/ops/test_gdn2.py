# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import inspect
import math

import pytest
import torch
import torch.nn.functional as F
import triton

from fla import backends
from fla.ops.gdn2 import (
    chunk_gdn2,
    fused_recurrent_gdn2,
    naive_chunk_gdn2,
    naive_recurrent_gdn2,
    naive_recurrent_gdn2_checkpointed,
)
from fla.ops.gdn2.fused_recurrent import fused_recurrent_gdn2_fwd
from fla.ops.kda import naive_kda_gate, naive_kda_lowerbound_gate
from fla.utils import IS_AMD, IS_NPU, IS_NVIDIA, assert_close, device, device_platform


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'K', 'V', 'scale', 'has_initial_state', 'output_final_state', 'chunk_size', 'dtype'),
    [
        pytest.param(
            *test,
            id='B{}-T{}-H{}-K{}-V{}-scale{}-has_initial_state{}-output_final_state{}-chunk_size{}-{}'.format(*test),
        )
        for test in [
            (2, 65, 2, 16, 24, None, False, False, 32, torch.bfloat16),
            (2, 64, 2, 16, 32, 0.3, True, True, 64, torch.float32),
            (2, 8, 2, 32, 16, None, True, True, 32, torch.bfloat16),
            (2, 160, 3, 48, 64, 0.5, True, True, 64, torch.float32),
        ]
    ],
)
def test_naive_chunk(
    B: int,
    T: int,
    H: int,
    K: int,
    V: int,
    scale: float | None,
    has_initial_state: bool,
    output_final_state: bool,
    chunk_size: int,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    q = F.normalize(torch.randn(B, T, H, K, dtype=torch.float32, device=device), p=2, dim=-1).to(dtype).requires_grad_()
    k = F.normalize(torch.randn(B, T, H, K, dtype=torch.float32, device=device), p=2, dim=-1).to(dtype).requires_grad_()
    v = (torch.randn(B, T, H, V, dtype=dtype, device=device) * 0.5).requires_grad_()
    g = torch.empty(B, T, H, K, dtype=torch.float32, device=device).uniform_(-5.0, -0.1).to(dtype).requires_grad_()
    b = torch.rand(B, T, H, K, dtype=dtype, device=device).requires_grad_()
    w = torch.rand(B, T, H, V, dtype=dtype, device=device).requires_grad_()
    h0 = torch.randn(B, H, K, V, dtype=torch.float32, device=device, requires_grad=True) if has_initial_state else None

    ref, ref_ht = naive_recurrent_gdn2(
        q=q,
        k=k,
        v=v,
        g=g,
        b=b,
        w=w,
        scale=scale,
        initial_state=h0,
        output_final_state=output_final_state,
    )
    chk, chk_ht = naive_recurrent_gdn2_checkpointed(
        q=q,
        k=k,
        v=v,
        g=g,
        b=b,
        w=w,
        scale=scale,
        initial_state=h0,
        output_final_state=output_final_state,
        chunk_size=32,
    )
    tri, tri_ht = naive_chunk_gdn2(
        q=q,
        k=k,
        v=v,
        g=g,
        b=b,
        w=w,
        scale=scale,
        initial_state=h0,
        output_final_state=output_final_state,
        chunk_size=chunk_size,
    )
    assert_close('o', ref, chk, 0.0, err_atol=0.0)
    assert_close('o', ref, tri, 0.005)

    do = torch.randn_like(ref)
    ref_loss = (ref * do).sum()
    chk_loss = (chk * do).sum()
    if output_final_state:
        assert_close('ht', ref_ht, chk_ht, 0.0, err_atol=0.0)
        assert_close('ht', ref_ht, tri_ht, 0.005)
        dht = torch.randn_like(ref_ht)
        ref_loss = ref_loss + (ref_ht * dht).sum()
        chk_loss = chk_loss + (chk_ht * dht).sum()
    else:
        assert ref_ht is None and chk_ht is None and tri_ht is None

    inputs = (q, k, v, g, b, w) + ((h0,) if has_initial_state else ())
    ref_grads = torch.autograd.grad(ref_loss, inputs)
    chk_grads = torch.autograd.grad(chk_loss, inputs)
    for name, ref_grad, chk_grad in zip(('dq', 'dk', 'dv', 'dg', 'db', 'dw', 'dh0'), ref_grads, chk_grads):
        assert_close(name, ref_grad, chk_grad, 0.0, err_atol=0.0)


@pytest.mark.skipif(not (IS_NVIDIA or IS_AMD or IS_NPU), reason='CUDA/ROCm or Ascend NPU required')
@pytest.mark.parametrize(
    (
        'B',
        'T',
        'H',
        'HV',
        'K',
        'V',
        'has_A_log',
        'has_dt_bias',
        'scale',
        'has_initial_state',
        'output_final_state',
        'use_qk_l2norm_in_kernel',
        'use_gate_in_kernel',
        'lower_bound',
        'dtype',
    ),
    [
        pytest.param(
            *test,
            id=(
                'B{}-T{}-H{}-HV{}-K{}-V{}-has_A_log{}-has_dt_bias{}-scale{}-has_initial_state{}'
                '-output_final_state{}-use_qk_l2norm{}-use_gate{}-lower_bound{}-{}'
            ).format(*test),
        )
        for test in [
            (1, 64, 2, 2, 32, 32, False, False, 1.0, False, True, False, False, None, torch.float32),
            # single-step decode with grouped value heads and omitted initial/final state
            (16, 1, 2, 4, 64, 128, True, True, 0.1, False, False, True, True, -5.0, torch.bfloat16),
            (2, 128, 2, 2, 64, 64, False, False, 0.5, True, True, False, False, None, torch.float32),
            (2, 100, 3, 3, 64, 64, True, True, 1.0, True, True, True, True, None, torch.float32),
            (2, 100, 2, 4, 64, 128, True, False, 1.0, True, True, True, True, None, torch.float16),
            (2, 63, 2, 4, 64, 64, False, True, 1.0, False, True, True, True, -5.0, torch.bfloat16),
            (2, 100, 2, 2, 64, 64, False, False, 1.0, True, False, True, True, -5.0, torch.float16),
            (1, 64, 1, 1, 256, 256, False, False, 1.0, False, True, True, False, None, torch.float16),
            (1, 64, 1, 1, 256, 256, False, False, 1.0, True, True, True, False, None, torch.bfloat16),
            # non-power-of-2 head dim exercises masked tail loads against poisoned trailing storage
            (1, 4, 1, 2, 48, 16, False, False, 1.0, True, True, False, False, None, torch.float32),
        ]
    ],
)
def test_fused_recurrent(
    B: int,
    T: int,
    H: int,
    HV: int,
    K: int,
    V: int,
    has_A_log: bool,
    has_dt_bias: bool,
    scale: float,
    has_initial_state: bool,
    output_final_state: bool,
    use_qk_l2norm_in_kernel: bool,
    use_gate_in_kernel: bool,
    lower_bound: float | None,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    q = torch.randn(B, T, H, K, dtype=dtype, device=device)
    k = torch.randn(B, T, H, K, dtype=dtype, device=device)
    v = torch.randn(B, T, HV, V, dtype=dtype, device=device) * 0.5
    b = torch.rand(B, T, HV, K, dtype=dtype, device=device)
    w = torch.rand(B, T, HV, V, dtype=dtype, device=device)
    A_log = (
        torch.log(torch.empty(HV, dtype=torch.float32, device=device).uniform_(1, 16))
        if use_gate_in_kernel and has_A_log
        else None
    )
    dt_bias = torch.randn(HV * K, dtype=torch.float32, device=device) if use_gate_in_kernel and has_dt_bias else None
    if use_gate_in_kernel:
        g = torch.randn(B, T, HV, K, dtype=dtype, device=device)
        if lower_bound is not None:
            g_ref = naive_kda_lowerbound_gate(g=g.float(), A_log=A_log, dt_bias=dt_bias, lower_bound=lower_bound)
        else:
            g_ref = naive_kda_gate(g=g.float(), A_log=A_log, dt_bias=dt_bias)
    else:
        g = torch.empty(B, T, HV, K, dtype=torch.float32, device=device).uniform_(-5.0, -0.1).to(dtype)
        g_ref = g
    h0 = torch.randn(B, HV, K, V, dtype=torch.float32, device=device) if has_initial_state else None

    g_tri = g.clone()
    if not use_gate_in_kernel and triton.next_power_of_2(K) != K:
        buf = torch.full((g.numel() + triton.next_power_of_2(K),), float('nan'), dtype=g.dtype, device=device)
        g_tri = buf[:g.numel()].view_as(g).copy_(g)

    qn = F.normalize(q.float(), p=2, dim=-1).to(dtype)
    kn = F.normalize(k.float(), p=2, dim=-1).to(dtype)

    ref, ref_ht = naive_recurrent_gdn2(
        q=qn.repeat_interleave(HV // H, dim=2),
        k=kn.repeat_interleave(HV // H, dim=2),
        v=v,
        g=g_ref,
        b=b,
        w=w,
        scale=scale,
        initial_state=h0.clone() if h0 is not None else None,
        output_final_state=output_final_state,
    )
    tri, tri_ht = fused_recurrent_gdn2(
        q=q if use_qk_l2norm_in_kernel else qn,
        k=k if use_qk_l2norm_in_kernel else kn,
        v=v,
        g=g_tri,
        b=b,
        w=w,
        A_log=A_log,
        dt_bias=dt_bias,
        scale=scale,
        initial_state=h0.clone() if h0 is not None else None,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        lower_bound=lower_bound,
    )
    assert torch.isfinite(tri).all()
    assert_close('o', ref, tri, 0.005)
    if output_final_state:
        assert torch.isfinite(tri_ht).all()
        assert_close('ht', ref_ht, tri_ht, 0.005)
    else:
        assert tri_ht is None


@pytest.mark.skipif(not (IS_NVIDIA or IS_AMD or IS_NPU), reason='CUDA/ROCm or Ascend NPU required')
@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'K', 'V', 'scale', 'dtype'),
    [
        pytest.param(*test, id='B{}-T{}-H{}-HV{}-K{}-V{}-scale{}-{}'.format(*test))
        for test in [
            (2, 64, 2, 2, 64, 64, 1.0, torch.float32),
            (2, 100, 2, 4, 64, 128, 0.5, torch.bfloat16),
            (1, 64, 2, 2, 128, 64, 1.0, torch.float16),
            (2, 4, 2, 4, 48, 16, 1.0, torch.bfloat16),
        ]
    ],
)
def test_fused_recurrent_state_v_first(
    B: int,
    T: int,
    H: int,
    HV: int,
    K: int,
    V: int,
    scale: float,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    q = F.normalize(torch.randn(B, T, H, K, dtype=torch.float32, device=device), p=2, dim=-1).to(dtype)
    k = F.normalize(torch.randn(B, T, H, K, dtype=torch.float32, device=device), p=2, dim=-1).to(dtype)
    v = torch.randn(B, T, HV, V, dtype=dtype, device=device) * 0.5
    g = torch.empty(B, T, HV, K, dtype=torch.float32, device=device).uniform_(-5.0, -0.1).to(dtype)
    b = torch.rand(B, T, HV, K, dtype=dtype, device=device)
    w = torch.rand(B, T, HV, V, dtype=dtype, device=device)
    h0_kv = torch.randn(B, HV, K, V, dtype=torch.float32, device=device)
    h0_vk = h0_kv.transpose(-1, -2).contiguous()

    ref, ref_ht = fused_recurrent_gdn2(
        q=q,
        k=k,
        v=v,
        g=g,
        b=b,
        w=w,
        scale=scale,
        initial_state=h0_kv.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=False,
        state_v_first=False,
    )
    tri, tri_ht = fused_recurrent_gdn2(
        q=q,
        k=k,
        v=v,
        g=g,
        b=b,
        w=w,
        scale=scale,
        initial_state=h0_vk.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=False,
        state_v_first=True,
    )
    assert_close('o', ref, tri, 1e-4)
    assert_close('ht', ref_ht, tri_ht.transpose(-1, -2), 1e-4)

    with pytest.warns(DeprecationWarning):
        fused_recurrent_gdn2(q=q, k=k, v=v, g=g, b=b, w=w, transpose_state_layout=True)
    with pytest.raises(ValueError):
        fused_recurrent_gdn2(q=q, k=k, v=v, g=g, b=b, w=w, state_v_first=True, transpose_state_layout=True)


@pytest.mark.skipif(not (IS_NVIDIA or IS_AMD or IS_NPU), reason='CUDA/ROCm or Ascend NPU required')
@pytest.mark.smoke
@pytest.mark.parametrize(
    ('H', 'HV', 'K', 'V', 'has_initial_state', 'inplace_final_state', 'state_v_first', 'cu_seqlens', 'has_out', 'dtype'),
    [
        pytest.param(
            *test,
            id=(
                'H{}-HV{}-K{}-V{}-has_initial_state{}-inplace_final_state{}'
                '-state_v_first{}-cu_seqlens{}-has_out{}-{}'
            ).format(*test),
        )
        for test in [
            (2, 2, 64, 64, True, False, False, [0, 64, 128], False, torch.float32),
            # empty sequences at start, middle, and end preserve their initial states
            (2, 4, 48, 32, True, False, True, [0, 0, 2, 2, 6, 6], True, torch.bfloat16),
            (2, 2, 64, 64, True, True, False, [0, 15, 15, 100, 256], False, torch.float16),
            (2, 4, 64, 128, True, True, True, [0, 1, 63, 145], True, torch.float32),
            (1, 1, 16, 16, False, False, True, [0, 1, 1, 3], False, torch.float32),
        ]
    ],
)
def test_fused_recurrent_varlen(
    H: int,
    HV: int,
    K: int,
    V: int,
    has_initial_state: bool,
    inplace_final_state: bool,
    state_v_first: bool,
    cu_seqlens: list[int],
    has_out: bool,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    T = cu_seqlens[-1]
    capacity = T + 4
    N = len(cu_seqlens) - 1
    q = F.normalize(torch.randn(1, capacity, H, K, dtype=torch.float32, device=device), p=2, dim=-1).to(dtype)
    k = F.normalize(torch.randn(1, capacity, H, K, dtype=torch.float32, device=device), p=2, dim=-1).to(dtype)
    v = torch.randn(1, capacity, HV, V, dtype=dtype, device=device) * 0.5
    g = torch.empty(1, capacity, HV, K, dtype=torch.float32, device=device).uniform_(-5.0, -0.1).to(dtype)
    b = torch.rand(1, capacity, HV, K, dtype=dtype, device=device)
    w = torch.rand(1, capacity, HV, V, dtype=dtype, device=device)
    h0 = torch.randn(N, HV, K, V, dtype=torch.float32, device=device) if has_initial_state else None

    expected_output = torch.full_like(v, -3.0 if has_out else 0.0)
    expected_states = []
    for i, (bos, eos) in enumerate(zip(cu_seqlens[:-1], cu_seqlens[1:])):
        init_i = h0[i:i + 1] if h0 is not None else None
        if bos == eos:
            expected_states.append(
                init_i.clone() if init_i is not None else torch.zeros(1, HV, K, V, dtype=torch.float32, device=device)
            )
            continue
        o_i, ht_i = naive_recurrent_gdn2(
            q=q[:, bos:eos].repeat_interleave(HV // H, dim=2),
            k=k[:, bos:eos].repeat_interleave(HV // H, dim=2),
            v=v[:, bos:eos],
            g=g[:, bos:eos],
            b=b[:, bos:eos],
            w=w[:, bos:eos],
            initial_state=init_i,
            output_final_state=True,
        )
        expected_output[:, bos:eos] = o_i
        expected_states.append(ht_i)

    out = torch.full_like(v, -3.0) if has_out else None
    state_pool = (
        (h0.transpose(-1, -2).contiguous() if state_v_first else h0.clone())
        if h0 is not None
        else None
    )
    cu_seqlens_t = torch.tensor(cu_seqlens, device=device, dtype=torch.int32)
    output, state = fused_recurrent_gdn2_fwd(
        q=q,
        k=k,
        v=v,
        g=g,
        b=b,
        w=w,
        initial_state=state_pool,
        output_final_state=not inplace_final_state,
        inplace_final_state=inplace_final_state,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens_t,
        out=out,
    )
    if has_out:
        assert output.data_ptr() == out.data_ptr()
    if inplace_final_state:
        assert state.data_ptr() == state_pool.data_ptr()
    elif state_pool is not None:
        assert torch.equal(state_pool.transpose(-1, -2) if state_v_first else state_pool, h0)
    assert torch.equal(output[:, T:], expected_output[:, T:])
    assert_close('o', expected_output, output, 0.005)
    assert_close('ht', torch.cat(expected_states, dim=0), state.transpose(-1, -2) if state_v_first else state, 0.005)


@pytest.mark.skipif(not (IS_NVIDIA or IS_AMD or IS_NPU), reason='CUDA/ROCm or Ascend NPU required')
@pytest.mark.parametrize(
    ('state_v_first', 'accepted_tokens', 'state_output', 'use_gate_in_kernel'),
    [
        pytest.param(False, 1, 'inplace', True, id='paged-single-step-gate'),
        pytest.param(True, 2, 'inplace', False, id='packed-vfirst-inplace'),
        pytest.param(False, 0, 'empty', False, id='empty-spec-decoding'),
    ],
)
def test_fused_recurrent_indexed_state(
    state_v_first: bool,
    accepted_tokens: int,
    state_output: str,
    use_gate_in_kernel: bool,
):
    torch.manual_seed(42)
    H, HV, K, V = 2, 4, 32, 32 if use_gate_in_kernel else 24
    if state_output == 'empty':
        q = torch.randn(1, 1, H, K, dtype=torch.float32, device=device)
        v = torch.randn(1, 1, HV, V, dtype=torch.float32, device=device)
        g = torch.empty(1, 1, HV, K, dtype=torch.float32, device=device).uniform_(-5.0, -0.1)
        b = torch.rand(1, 1, HV, K, dtype=torch.float32, device=device)
        w = torch.rand(1, 1, HV, V, dtype=torch.float32, device=device)
        state = torch.randn(1, HV, K, V, dtype=torch.float32, device=device)
        state_ref = state.clone()
        state_indices = torch.tensor([1 << 30, 0], dtype=torch.int32, device=device)[1:]
        o, ht = fused_recurrent_gdn2_fwd(
            q=q,
            k=q,
            v=v,
            g=g,
            b=b,
            w=w,
            initial_state=state,
            output_final_state=False,
            inplace_final_state=True,
            cu_seqlens=torch.tensor([0, 0], dtype=torch.int32, device=device),
            ssm_state_indices=state_indices,
            num_accepted_tokens=torch.zeros(1, dtype=torch.int32, device=device),
        )
        assert ht is state
        assert torch.equal(o, torch.zeros_like(o))
        assert torch.equal(state, state_ref)
        return

    lengths = [1, 1, 1, 1] if use_gate_in_kernel else [2, 4]
    N, T = len(lengths), sum(lengths)
    q = F.normalize(torch.randn(1, T, H, K, device=device), dim=-1)
    k = F.normalize(torch.randn(1, T, H, K, device=device), dim=-1)
    v = torch.randn(1, T, HV, V, device=device) * 0.5
    g = (
        torch.randn(1, T, HV, K, device=device)
        if use_gate_in_kernel
        else torch.empty(1, T, HV, K, device=device).uniform_(-5.0, -0.1)
    )
    b = torch.rand(1, T, HV, K, device=device)
    w = torch.rand(1, T, HV, V, device=device)
    A_log = torch.log(torch.empty(HV, dtype=torch.float32, device=device).uniform_(1, 16)) if use_gate_in_kernel else None
    dt_bias = torch.randn(HV * K, dtype=torch.float32, device=device) if use_gate_in_kernel else None

    original_state = torch.randn(16, HV, K, V, device=device)
    indices = torch.arange(16, dtype=torch.int32, device=device).reshape(N, -1)
    untouched = torch.ones(16, dtype=torch.bool, device=device)
    for seq, length in enumerate(lengths):
        untouched[indices[seq, :max(length, accepted_tokens)].long()] = False
    original_state[untouched] = 1e30

    accepted = torch.full((N,), accepted_tokens, dtype=torch.int32, device=device)
    g_ref = naive_kda_gate(g=g, A_log=A_log, dt_bias=dt_bias) if use_gate_in_kernel else g
    expected_pool = original_state.clone()
    expected_outputs = []
    offset = 0
    for sequence, length in enumerate(lengths):
        slot = indices[sequence, accepted_tokens - 1].item()
        state = original_state[slot:slot + 1].clone()
        for token in range(length):
            pos = offset + token
            output, state = naive_recurrent_gdn2(
                q=q[:, pos:pos + 1].repeat_interleave(HV // H, dim=2),
                k=k[:, pos:pos + 1].repeat_interleave(HV // H, dim=2),
                v=v[:, pos:pos + 1],
                g=g_ref[:, pos:pos + 1],
                b=b[:, pos:pos + 1],
                w=w[:, pos:pos + 1],
                initial_state=state,
                output_final_state=True,
            )
            expected_outputs.append(output)
            expected_pool[indices[sequence, token].item()] = state[0]
        offset += length
    expected_output = torch.cat(expected_outputs, dim=1)

    offsets = [0]
    for length in lengths:
        offsets.append(offsets[-1] + length)
    cu_seqlens = torch.tensor(offsets, dtype=torch.int32, device=device)
    pool = original_state.transpose(-1, -2).contiguous() if state_v_first else original_state.clone()
    output, _ = fused_recurrent_gdn2_fwd(
        q=q,
        k=k,
        v=v,
        g=g,
        b=b,
        w=w,
        A_log=A_log,
        dt_bias=dt_bias,
        initial_state=pool,
        output_final_state=False,
        inplace_final_state=True,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=indices[:, 0].contiguous() if use_gate_in_kernel else indices,
        num_accepted_tokens=None if use_gate_in_kernel else accepted,
        use_gate_in_kernel=use_gate_in_kernel,
    )
    assert_close('o', expected_output, output.reshape_as(expected_output), 0.002)
    pool_k_first = pool.transpose(-1, -2) if state_v_first else pool
    assert torch.equal(original_state[untouched], pool_k_first[untouched])
    assert_close('ht', expected_pool[~untouched], pool_k_first[~untouched], 0.002)


def test_chunk_invalid_args():
    q = F.normalize(torch.randn(1, 64, 2, 64, dtype=torch.float32, device=device), dim=-1)
    v = torch.randn(1, 64, 2, 64, dtype=torch.float32, device=device)
    g = F.logsigmoid(torch.randn(1, 64, 2, 64, dtype=torch.float32, device=device))
    b = torch.rand(1, 64, 2, 64, dtype=torch.float32, device=device)
    w = torch.rand(1, 64, 2, 64, dtype=torch.float32, device=device)
    cu_seqlens = torch.tensor([0, 32, 64], dtype=torch.long, device=device)

    for bad_chunk_size in (16, 32):
        with pytest.raises(ValueError, match=r'`chunk_size` must be 64 for GDN-2'):
            chunk_gdn2(q=q, k=q, v=v, g=g, b=b, w=w, chunk_size=bad_chunk_size)
    with pytest.raises(ValueError, match=r'`A_log` must be provided'):
        chunk_gdn2(q=q, k=q, v=v, g=g, b=b, w=w, use_gate_in_kernel=True)
    with pytest.raises(ValueError, match=r'`lower_bound` must be specified'):
        chunk_gdn2(q=q, k=q, v=v, g=g, b=b, w=w, use_gate_in_kernel=True, safe_gate=True, A_log=torch.zeros(2, device=device))
    for bad_lb in (-6.0, 0.0):
        with pytest.raises(ValueError, match=r'`lower_bound` must be in the safe range'):
            chunk_gdn2(q=q, k=q, v=v, g=g, b=b, w=w, use_gate_in_kernel=True, safe_gate=True, lower_bound=bad_lb)
    for fn in (chunk_gdn2, fused_recurrent_gdn2):
        with pytest.raises(ValueError, match=r'batch size is expected to be 1'):
            fn(
                q=q.expand(2, -1, -1, -1),
                k=q.expand(2, -1, -1, -1),
                v=v.expand(2, -1, -1, -1),
                g=g.expand(2, -1, -1, -1),
                b=b.expand(2, -1, -1, -1),
                w=w.expand(2, -1, -1, -1),
                cu_seqlens=cu_seqlens,
            )
        with pytest.raises(ValueError, match=r'number of initial states is expected to be equal'):
            fn(
                q=q,
                k=q,
                v=v,
                g=g,
                b=b,
                w=w,
                initial_state=torch.zeros(1, 2, 64, 64, dtype=torch.float32, device=device),
                cu_seqlens=cu_seqlens,
            )
        with pytest.raises(ValueError, match=r'Cannot pass both `state_v_first` and the deprecated `transpose_state_layout`'):
            fn(q=q, k=q, v=v, g=g, b=b, w=w, state_v_first=True, transpose_state_layout=True)
    with pytest.raises(AssertionError, match=r'return_intermediate_states is only allowed in inference mode'):
        chunk_gdn2(q=q, k=q, v=v, g=g, b=b, w=w, return_intermediate_states=True)
    with torch.inference_mode(), pytest.raises(
        AssertionError,
        match=r'return_intermediate_states must be used with disable_recompute=False',
    ):
        chunk_gdn2(q=q, k=q, v=v, g=g, b=b, w=w, disable_recompute=True, return_intermediate_states=True)


@pytest.mark.skipif(not (IS_NVIDIA or IS_AMD or IS_NPU), reason='CUDA/ROCm or Ascend NPU required')
@pytest.mark.parametrize(
    (
        'B',
        'T',
        'H',
        'K',
        'V',
        'scale',
        'gate_logit_normalizer',
        'mask_p',
        'has_initial_state',
        'output_final_state',
        'use_qk_l2norm_in_kernel',
        'use_gate_in_kernel',
        'safe_gate',
        'lower_bound',
        'disable_recompute',
        'has_A_log',
        'has_dt_bias',
        'dtype',
    ),
    [
        pytest.param(
            *test,
            id=(
                'B{}-T{}-H{}-K{}-V{}-scale{}-gate_logit_normalizer{}-mask_p{}-has_initial_state{}'
                '-output_final_state{}-use_qk_l2norm{}-use_gate{}-safe_gate{}-lower_bound{}'
                '-disable_recompute{}-has_A_log{}-has_dt_bias{}-{}'
            ).format(*test),
        )
        for test in [
            # single-token, sub-block (T=15 with exact zero decay), and chunk-boundary (T=63, 64, 65) shapes
            (2, 1, 2, 64, 64, 1.0, 1.0, 0.0, True, False, True, True, True, -5.0, False, True, True, torch.bfloat16),
            (2, 15, 2, 64, 64, 1.0, 1.0, 1.0, False, False, False, False, True, -5.0, False, False, False, torch.float16),
            (1, 63, 2, 64, 64, 1.0, 1.0, 0.0, True, True, False, False, True, -2.0, False, False, False, torch.float16),
            (1, 64, 2, 32, 32, 1.0, 1.0, 0.0, True, True, False, False, False, None, False, False, False, torch.float32),
            (1, 65, 2, 48, 32, 1.0, 1.0, 0.0, True, True, True, False, False, None, False, False, False, torch.float16),
            # asymmetric K != V, K=V=128/256, disable_recompute, strong decay, and bounded/unbounded in-kernel gates
            (1, 65, 2, 32, 48, 1.0, 1.0, 0.0, True, True, True, False, False, None, True, False, False, torch.float16),
            (2, 100, 3, 64, 64, 1.0, 1.0, 0.5, True, True, True, False, False, None, True, False, False, torch.float16),
            (1, 128, 2, 128, 64, 1.0, 1.0, 0.0, True, True, True, False, False, None, False, False, False, torch.bfloat16),
            (1, 64, 1, 128, 128, 1.0, 1.0, 0.0, True, True, True, False, False, None, False, False, False, torch.bfloat16),
            (1, 64, 1, 256, 256, 1.0, 1.0, 0.0, True, True, True, False, False, None, False, False, False, torch.bfloat16),
            (2, 256, 2, 64, 64, 0.5, 1.0, 0.0, True, True, True, False, False, None, False, False, False, torch.float32),
            (2, 256, 2, 64, 64, 1.0, 0.05, 0.0, True, True, False, False, False, None, False, False, False, torch.float16),
            (2, 256, 2, 64, 64, 1.0, 1.0, 0.0, True, True, True, True, False, None, False, True, True, torch.float32),
            (1, 128, 2, 64, 64, 1.0, 1.0, 0.0, True, True, True, True, True, -5.0, True, True, True, torch.float32),
            (1, 70, 2, 64, 32, 1.0, 1.0, 0.0, True, True, True, True, True, -2.0, False, False, True, torch.bfloat16),
            (1, 70, 2, 64, 32, 1.0, 1.0, 0.0, False, True, True, True, True, -0.01, False, True, False, torch.float16),
        ]
    ],
)
def test_chunk(
    B: int,
    T: int,
    H: int,
    K: int,
    V: int,
    scale: float,
    gate_logit_normalizer: float,
    mask_p: float,
    has_initial_state: bool,
    output_final_state: bool,
    use_qk_l2norm_in_kernel: bool,
    use_gate_in_kernel: bool,
    safe_gate: bool,
    lower_bound: float | None,
    disable_recompute: bool,
    has_A_log: bool,
    has_dt_bias: bool,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    if safe_gate and IS_NPU and lower_bound not in (None, -5.0):
        pytest.skip('Non-default safe_gate lower_bound coverage targets GPU Triton intra kernels')

    q = torch.randn(B, T, H, K, dtype=dtype)
    k = torch.randn(B, T, H, K, dtype=dtype)
    v = torch.randn(B, T, H, V, dtype=dtype) * 0.5
    b = torch.rand(B, T, H, K, dtype=dtype)
    w = torch.rand(B, T, H, V, dtype=dtype)
    A_log = (
        torch.log(torch.empty(H, dtype=torch.float32).uniform_(1, 16))
        if use_gate_in_kernel and has_A_log
        else None
    )
    dt_bias = torch.randn(H * K, dtype=torch.float32) if use_gate_in_kernel and has_dt_bias else None
    if use_gate_in_kernel:
        g = torch.randn(B, T, H, K, dtype=dtype)
    else:
        g = (F.logsigmoid(torch.randn(B, T, H, K, dtype=torch.float32)) / gate_logit_normalizer)
        g = g * (torch.rand_like(g) > mask_p)
        if safe_gate and lower_bound is not None:
            g = g.clamp(lower_bound, 0.0)
        g = g.to(dtype)
    h0 = torch.randn(B, H, K, V, dtype=torch.float32) if has_initial_state else None

    q, k, v, g, b, w = map(lambda x: x.to(device).requires_grad_(True), (q, k, v, g, b, w))
    if h0 is not None:
        h0 = h0.to(device).requires_grad_(True)
    if A_log is not None:
        A_log = A_log.to(device).requires_grad_(True)
    if dt_bias is not None:
        dt_bias = dt_bias.to(device).requires_grad_(True)

    do = torch.randn_like(v)
    dht = torch.randn(B, H, K, V, dtype=torch.float32, device=device) if output_final_state else None

    if use_gate_in_kernel:
        if lower_bound is not None:
            g_ref = naive_kda_lowerbound_gate(g=g.float(), A_log=A_log, dt_bias=dt_bias, lower_bound=lower_bound)
        else:
            g_ref = naive_kda_gate(g=g.float(), A_log=A_log, dt_bias=dt_bias)
    else:
        g_ref = g.clone()
    ref, ref_ht = naive_recurrent_gdn2(
        q=F.normalize(q.clone().float(), p=2, dim=-1).to(dtype),
        k=F.normalize(k.clone().float(), p=2, dim=-1).to(dtype),
        v=v.clone(),
        g=g_ref,
        b=b.clone(),
        w=w.clone(),
        scale=scale,
        initial_state=h0.clone() if h0 is not None else None,
        output_final_state=output_final_state,
    )
    ref_loss = (ref * do).sum() + ((ref_ht * dht).sum() if output_final_state else 0.0)
    ref_loss.backward(retain_graph=True)
    ref_dq, ref_dk, ref_dv, ref_dg, ref_db, ref_dw = q.grad, k.grad, v.grad, g.grad, b.grad, w.grad
    q.grad = k.grad = v.grad = g.grad = b.grad = w.grad = None
    if h0 is not None:
        ref_dh0, h0.grad = h0.grad, None
    if A_log is not None:
        ref_dA, A_log.grad = A_log.grad, None
    if dt_bias is not None:
        ref_dbias, dt_bias.grad = dt_bias.grad, None

    tri, tri_ht = chunk_gdn2(
        q=q.clone() if use_qk_l2norm_in_kernel else F.normalize(q.clone().float(), p=2, dim=-1).to(dtype),
        k=k.clone() if use_qk_l2norm_in_kernel else F.normalize(k.clone().float(), p=2, dim=-1).to(dtype),
        v=v.clone(),
        g=g.clone(),
        b=b.clone(),
        w=w.clone(),
        scale=scale,
        initial_state=h0.clone() if h0 is not None else None,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        safe_gate=safe_gate,
        lower_bound=lower_bound if use_gate_in_kernel else None,
        disable_recompute=disable_recompute,
        A_log=A_log.clone() if A_log is not None else None,
        dt_bias=dt_bias.clone() if dt_bias is not None else None,
    )
    tri_loss = (tri * do).sum() + ((tri_ht * dht).sum() if output_final_state else 0.0)
    tri_loss.backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv, tri_dg, tri_db, tri_dw = q.grad, k.grad, v.grad, g.grad, b.grad, w.grad
    q.grad = k.grad = v.grad = g.grad = b.grad = w.grad = None
    if h0 is not None:
        tri_dh0, h0.grad = h0.grad, None
    if A_log is not None:
        tri_dA, A_log.grad = A_log.grad, None
    if dt_bias is not None:
        tri_dbias, dt_bias.grad = dt_bias.grad, None

    assert torch.isfinite(tri).all()
    assert_close('o', ref, tri, 0.005)
    if output_final_state:
        assert torch.isfinite(tri_ht).all()
        assert_close('ht', ref_ht, tri_ht, 0.005)
    else:
        assert tri_ht is None
    for name, ref_grad, tri_grad, tol in (
        ('dq', ref_dq, tri_dq, 0.01),
        ('dk', ref_dk, tri_dk, 0.01),
        ('dv', ref_dv, tri_dv, 0.01),
        ('dg', ref_dg, tri_dg, 0.02),
        ('db', ref_db, tri_db, 0.02),
        ('dw', ref_dw, tri_dw, 0.02),
    ):
        assert torch.isfinite(tri_grad).all(), name
        assert_close(name, ref_grad, tri_grad, tol)
    if h0 is not None:
        assert torch.isfinite(tri_dh0).all()
        assert_close('dh0', ref_dh0, tri_dh0, 0.01)
    if A_log is not None:
        assert torch.isfinite(tri_dA).all()
        assert_close('dA', ref_dA, tri_dA, 0.02, warning=True)
    if dt_bias is not None:
        assert torch.isfinite(tri_dbias).all()
        assert_close('dbias', ref_dbias, tri_dbias, 0.02)


@pytest.mark.skipif(IS_NPU or device_platform == 'cpu', reason='Requires GPU Triton intra kernel')
@pytest.mark.parametrize(
    ('lower_bound', 'use_gate_in_kernel', 'cu_seqlens', 'gate_pattern', 'dtype'),
    [
        pytest.param(-5.0, False, None, 'lower_bound', torch.bfloat16, id='lb-5.0-precomputed-constant_lb-bf16'),
        pytest.param(-5.0, False, [0, 1, 17, 38], 'alternating', torch.float16,
                     id='lb-5.0-precomputed-alternating-varlen-fp16'),
        pytest.param(-2.0, False, None, 'zero', torch.float16, id='lb-2.0-precomputed-zero-fp16'),
        pytest.param(-5.0, True, [0, 1, 17, 38], 'saturated', torch.bfloat16, id='lb-5.0-fused-saturated-varlen-bf16'),
        pytest.param(-0.01, True, None, 'saturated', torch.float16, id='lb-0.01-fused-saturated-fp16'),
    ],
)
def test_chunk_lower_bound(
    lower_bound: float,
    use_gate_in_kernel: bool,
    cu_seqlens: list[int] | None,
    gate_pattern: str,
    dtype: torch.dtype,
):
    """Bounded gates preserve reference outputs, states, gradients, and precomputed-gate argument parity."""
    torch.manual_seed(42)
    B, T, H, K, V = 1, 38, 2, 64, 32
    shape = (B, T, H, K)
    q = F.normalize(torch.randn(shape), dim=-1).to(dtype)
    k = F.normalize(torch.randn(shape), dim=-1).to(dtype)
    v = (0.5 * torch.randn(B, T, H, V)).to(dtype)
    b = torch.rand(shape).to(dtype)
    w = torch.rand(B, T, H, V).to(dtype)
    g = (10.0 * torch.randn(shape)).to(dtype)
    if not use_gate_in_kernel:
        g = (lower_bound * g.float().sigmoid()).to(dtype)
        if gate_pattern == 'lower_bound':
            g.fill_(lower_bound)
        elif gate_pattern == 'zero':
            g.zero_()
        elif gate_pattern == 'alternating':
            g[..., ::2] = lower_bound
            g[..., 1::2] = 0.0
    A_log = torch.zeros(H, dtype=torch.float32)
    dt_bias = 0.1 * torch.randn(H * K, dtype=torch.float32)
    offsets = cu_seqlens if cu_seqlens is not None else [0, T]
    h0 = torch.randn(len(offsets) - 1, H, K, V, dtype=torch.float32)
    q, k, v, g, b, w, h0, A_log, dt_bias = map(
        lambda x: x.to(device).requires_grad_(True),
        (q, k, v, g, b, w, h0, A_log, dt_bias),
    )
    cu_seqlens_t = torch.tensor(cu_seqlens, dtype=torch.int64, device=device) if cu_seqlens is not None else None

    inputs = (q, k, v, g, b, w, h0) + ((A_log, dt_bias) if use_gate_in_kernel else ())
    names = ('dq', 'dk', 'dv', 'dg', 'db', 'dw', 'dh0') + (('dA', 'dbias') if use_gate_in_kernel else ())
    tolerances = (0.01, 0.01, 0.01, 0.02, 0.02, 0.02, 0.01) + ((0.02, 0.02) if use_gate_in_kernel else ())
    do, dht = torch.randn_like(v), torch.randn_like(h0)

    g_ref = (
        naive_kda_lowerbound_gate(g=g.float(), A_log=A_log, dt_bias=dt_bias, lower_bound=lower_bound)
        if use_gate_in_kernel
        else g
    )
    ref_os, ref_hts = [], []
    for i, (bos, eos) in enumerate(zip(offsets[:-1], offsets[1:])):
        o_i, ht_i = naive_recurrent_gdn2(
            q=q[:, bos:eos],
            k=k[:, bos:eos],
            v=v[:, bos:eos],
            g=g_ref[:, bos:eos],
            b=b[:, bos:eos],
            w=w[:, bos:eos],
            initial_state=h0[i:i + 1],
            output_final_state=True,
        )
        ref_os.append(o_i)
        ref_hts.append(ht_i)
    ref, ref_ht = torch.cat(ref_os, dim=1), torch.cat(ref_hts, dim=0)
    ref_grads = torch.autograd.grad(outputs=(ref * do).sum() + (ref_ht * dht).sum(), inputs=inputs)

    kwargs = dict(
        q=q,
        k=k,
        v=v,
        g=g,
        b=b,
        w=w,
        initial_state=h0,
        output_final_state=True,
        use_gate_in_kernel=use_gate_in_kernel,
        cu_seqlens=cu_seqlens_t,
        safe_gate=True,
    )
    if use_gate_in_kernel:
        kwargs.update(lower_bound=lower_bound, A_log=A_log, dt_bias=dt_bias)
    tri, tri_ht = chunk_gdn2(**kwargs)
    tri_grads = torch.autograd.grad(outputs=(tri * do).sum() + (tri_ht * dht).sum(), inputs=inputs)

    for name, ref_val, tri_val, tol in zip(
        ('o', 'ht') + names,
        (ref, ref_ht) + ref_grads,
        (tri, tri_ht) + tri_grads,
        (0.005, 0.005) + tolerances,
    ):
        assert torch.isfinite(ref_val).all() and torch.isfinite(tri_val).all(), name
        assert_close(name, ref_val, tri_val, tol)

    if not use_gate_in_kernel:
        bound_o, bound_ht = chunk_gdn2(**kwargs, lower_bound=lower_bound)
        bound_grads = torch.autograd.grad(outputs=(bound_o * do).sum() + (bound_ht * dht).sum(), inputs=inputs)
        for name, default_val, explicit_val in zip(
            ('o', 'ht') + names,
            (tri, tri_ht) + tri_grads,
            (bound_o, bound_ht) + bound_grads,
        ):
            assert torch.equal(default_val, explicit_val), f'precomputed-gate lower_bound changed {name}'


@pytest.mark.skipif(IS_NPU or device_platform == 'cpu', reason='Requires GPU Triton intra kernel')
@pytest.mark.parametrize(
    ('T', 'P', 'H', 'K', 'V', 'bos', 'use_gate_in_kernel'),
    [
        pytest.param(*test, id='T{}-P{}-H{}-K{}-V{}-bos{}-use_gate{}'.format(*test))
        for test in [
            (16, 6, 2, 64, 64, 0, False),
            (22, 21, 2, 64, 64, 17, True),
            (40, 33, 2, 64, 32, 0, False),
            (70, 69, 2, 64, 64, 17, True),
        ]
    ],
)
def test_chunk_causality(T: int, P: int, H: int, K: int, V: int, bos: int, use_gate_in_kernel: bool):
    """Future gates must leave prefix outputs and prefix-loss gradients unchanged."""
    torch.manual_seed(42)
    shape = (1, bos + T, H, K)
    q = F.normalize(torch.randn(shape), dim=-1).bfloat16()
    k = F.normalize(torch.randn(shape), dim=-1).bfloat16()
    v = (0.5 * torch.randn(1, bos + T, H, V)).bfloat16()
    b = torch.rand(shape).bfloat16()
    w = torch.rand(1, bos + T, H, V).bfloat16()
    g = (-0.7 * (0.75 + 0.25 * torch.rand(shape))).bfloat16().to(device)
    A_log = torch.log(torch.empty(H).uniform_(1.0, 16.0))
    dt_bias = 0.1 * torch.rand(H * K) - 0.05
    q, k, v, b, w, A_log, dt_bias = map(lambda x: x.to(device).requires_grad_(True), (q, k, v, b, w, A_log, dt_bias))
    cu_seqlens = torch.tensor([0, bos, bos + T], dtype=torch.int64, device=device) if bos else None
    do = torch.randn_like(v[:, :bos + P])

    g_edited = g.clone()
    if use_gate_in_kernel:
        logit = math.log(0.99 / 0.01)
        g_edited[:, bos + P:] = (
            logit / A_log.detach().exp().view(1, 1, H, 1) - dt_bias.detach().view(1, 1, H, K)
        ).to(g.dtype)
    else:
        g_edited[:, bos + P:] = -4.95
    assert not torch.equal(g[:, bos + P:], g_edited[:, bos + P:])

    outputs, grads = [], []
    names = ('dq', 'dk', 'dv', 'dg', 'db', 'dw') + (('dA', 'dbias') if use_gate_in_kernel else ())
    for g_i in (g, g_edited):
        g_i = g_i.requires_grad_(True)
        o, _ = chunk_gdn2(
            q=q,
            k=k,
            v=v,
            g=g_i,
            b=b,
            w=w,
            scale=1.0,
            use_gate_in_kernel=use_gate_in_kernel,
            cu_seqlens=cu_seqlens,
            safe_gate=True,
            lower_bound=-5.0 if use_gate_in_kernel else None,
            A_log=A_log,
            dt_bias=dt_bias,
        )
        prefix = o[:, :bos + P]
        inputs = (q, k, v, g_i, b, w) + ((A_log, dt_bias) if use_gate_in_kernel else ())
        outputs.append(prefix.detach())
        grads.append(torch.autograd.grad(outputs=(prefix.float() * do.float()).sum(), inputs=inputs))

    ref, tri = outputs
    assert torch.isfinite(ref).all() and torch.isfinite(tri).all()
    assert torch.equal(ref, tri), 'future gates changed prefix outputs'
    for name, ref_grad, tri_grad in zip(names, *grads):
        assert torch.isfinite(ref_grad).all() and torch.isfinite(tri_grad).all(), name
        assert torch.equal(ref_grad, tri_grad), f'future gates changed {name} from a prefix-only loss'


@pytest.mark.skipif(not (IS_NVIDIA or IS_AMD or IS_NPU), reason='CUDA/ROCm or Ascend NPU required')
@pytest.mark.parametrize(
    ('B', 'T', 'H', 'K', 'V', 'scale', 'disable_recompute', 'dtype'),
    [
        pytest.param(*test, id='B{}-T{}-H{}-K{}-V{}-scale{}-disable_recompute{}-{}'.format(*test))
        for test in [
            (1, 63, 2, 64, 64, 1.0, False, torch.float16),
            (2, 128, 2, 48, 32, 1.0, False, torch.float16),
            (2, 160, 2, 128, 64, 0.1, True, torch.bfloat16),
            (1, 128, 2, 256, 256, 0.1, False, torch.bfloat16),
            (2, 256, 2, 64, 128, 0.5, True, torch.float32),
        ]
    ],
)
def test_chunk_state_v_first(
    B: int,
    T: int,
    H: int,
    K: int,
    V: int,
    scale: float,
    disable_recompute: bool,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    q = torch.randn(B, T, H, K, dtype=dtype)
    k = torch.randn(B, T, H, K, dtype=dtype)
    v = torch.randn(B, T, H, V, dtype=dtype) * 0.5
    g = torch.empty(B, T, H, K, dtype=torch.float32).uniform_(-5.0, -0.1).to(dtype)
    b = torch.rand(B, T, H, K, dtype=dtype)
    w = torch.rand(B, T, H, V, dtype=dtype)
    h0_kv = torch.randn(B, H, K, V, dtype=torch.float32)
    h0_vk = h0_kv.transpose(-1, -2).contiguous()
    q, k, v, g, b, w, h0_kv, h0_vk = map(
        lambda x: x.to(device).requires_grad_(True),
        (q, k, v, g, b, w, h0_kv, h0_vk),
    )

    do = torch.randn_like(v)
    dht_vk = torch.randn(B, H, V, K, dtype=torch.float32, device=device)
    dht_kv = dht_vk.transpose(-1, -2).contiguous()

    tri, tri_ht = chunk_gdn2(
        q=F.normalize(q.clone().float(), p=2, dim=-1).to(dtype),
        k=F.normalize(k.clone().float(), p=2, dim=-1).to(dtype),
        v=v.clone(),
        g=g.clone(),
        b=b.clone(),
        w=w.clone(),
        scale=scale,
        initial_state=h0_vk.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=False,
        disable_recompute=disable_recompute,
        state_v_first=True,
    )
    ((tri * do).sum() + (tri_ht * dht_vk).sum()).backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv, tri_dg, tri_db, tri_dw, tri_dh0 = (
        q.grad, k.grad, v.grad, g.grad, b.grad, w.grad, h0_vk.grad,
    )
    q.grad = k.grad = v.grad = g.grad = b.grad = w.grad = h0_vk.grad = None

    ref, ref_ht = chunk_gdn2(
        q=F.normalize(q.clone().float(), p=2, dim=-1).to(dtype),
        k=F.normalize(k.clone().float(), p=2, dim=-1).to(dtype),
        v=v.clone(),
        g=g.clone(),
        b=b.clone(),
        w=w.clone(),
        scale=scale,
        initial_state=h0_kv.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=False,
        disable_recompute=disable_recompute,
        state_v_first=False,
    )
    ((ref * do).sum() + (ref_ht * dht_kv).sum()).backward(retain_graph=True)
    ref_dq, ref_dk, ref_dv, ref_dg, ref_db, ref_dw, ref_dh0 = (
        q.grad, k.grad, v.grad, g.grad, b.grad, w.grad, h0_kv.grad,
    )

    assert_close('o', ref, tri, 1e-4)
    assert_close('ht', ref_ht, tri_ht.transpose(-1, -2), 1e-4)
    assert_close('dq', ref_dq, tri_dq, 1e-4)
    assert_close('dk', ref_dk, tri_dk, 1e-4)
    assert_close('dv', ref_dv, tri_dv, 1e-4)
    assert_close('dg', ref_dg, tri_dg, 1e-4)
    assert_close('db', ref_db, tri_db, 1e-4)
    assert_close('dw', ref_dw, tri_dw, 1e-4)
    assert_close('dh0', ref_dh0, tri_dh0.transpose(-1, -2), 1e-4)


@pytest.mark.skipif(not (IS_NVIDIA or IS_AMD or IS_NPU), reason='CUDA/ROCm or Ascend NPU required')
@pytest.mark.parametrize(
    (
        'H',
        'K',
        'V',
        'mask_p',
        'use_qk_l2norm_in_kernel',
        'use_gate_in_kernel',
        'safe_gate',
        'lower_bound',
        'disable_recompute',
        'state_v_first',
        'cu_seqlens',
        'dtype',
    ),
    [
        pytest.param(
            *test,
            id=(
                'H{}-K{}-V{}-mask_p{}-use_qk_l2norm{}-use_gate{}-safe_gate{}-lower_bound{}'
                '-disable_recompute{}-state_v_first{}-cu_seqlens{}-{}'
            ).format(*test),
        )
        for test in [
            # single-token, sub-block, zero-length empty segments, and -1000 full-reset gate mask
            (2, 64, 64, 0.0, True, True, True, -5.0, False, False, [0, 1], torch.bfloat16),
            (2, 48, 32, 0.0, True, False, False, None, False, False, [0, 15], torch.float16),
            (2, 64, 128, 0.0, True, True, True, -5.0, False, True, [0, 0, 1, 64, 64, 129, 129], torch.float16),
            (2, 64, 64, 0.0, True, False, False, None, False, False, [0, 64, 128], torch.float32),
            (2, 64, 64, 0.0, True, False, False, None, False, False, [0, 15, 100, 256], torch.float16),
            (2, 64, 64, 0.0, True, True, False, None, False, False, [0, 100, 300, 512], torch.float16),
            (2, 48, 32, 0.0, True, False, False, None, True, True, [0, 15, 80, 145], torch.float16),
            (2, 128, 256, 0.0, True, False, False, None, True, True, [0, 15, 80, 145], torch.bfloat16),
            (2, 64, 32, 0.0, False, True, True, -2.0, False, False, [0, 1, 17, 38], torch.bfloat16),
            (2, 256, 256, 0.5, False, False, False, None, True, False, [0, 100, 260], torch.float16),
        ]
    ],
)
@pytest.mark.smoke
def test_chunk_varlen(
    H: int,
    K: int,
    V: int,
    mask_p: float,
    use_qk_l2norm_in_kernel: bool,
    use_gate_in_kernel: bool,
    safe_gate: bool,
    lower_bound: float | None,
    disable_recompute: bool,
    state_v_first: bool,
    cu_seqlens: list[int],
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    if safe_gate and IS_NPU and lower_bound not in (None, -5.0):
        pytest.skip('Non-default safe_gate lower_bound coverage targets GPU Triton intra kernels')

    has_empty_segment = any(bos == eos for bos, eos in zip(cu_seqlens[:-1], cu_seqlens[1:]))
    cu_seqlens_t = torch.tensor(cu_seqlens, dtype=torch.long, device=device)
    cu_seqlens_cpu = cu_seqlens_t.cpu()
    T = cu_seqlens[-1]
    capacity = T + (16 if has_empty_segment else 0)
    N = len(cu_seqlens) - 1

    q = torch.randn(1, capacity, H, K, dtype=dtype)
    k = (
        torch.randn(1, capacity, H, K, dtype=dtype)
        if use_qk_l2norm_in_kernel
        else F.normalize(torch.randn(1, capacity, H, K, dtype=torch.float32), p=2, dim=-1).to(dtype)
    )
    v = torch.randn(1, capacity, H, V, dtype=dtype) * 0.5
    b = torch.rand(1, capacity, H, K, dtype=dtype)
    w = torch.rand(1, capacity, H, V, dtype=dtype)
    if use_gate_in_kernel:
        g = torch.randn(1, capacity, H, K, dtype=dtype)
        A_log = torch.log(torch.empty(H, dtype=torch.float32, device=device).uniform_(1, 16))
        dt_bias = torch.randn(H * K, dtype=torch.float32, device=device)
    else:
        g = torch.empty(1, capacity, H, K, dtype=torch.float32).uniform_(-5.0, -0.1)
        if mask_p > 0 and not safe_gate:
            mask = torch.rand_like(g) > mask_p
            g = g * mask + (~mask) * (-1000.0)
        g = g.to(dtype)
        A_log, dt_bias = None, None
    if capacity > T:
        q[:, T:] = 50.0
        k[:, T:] = -50.0
        v[:, T:] = 50.0
        g[:, T:] = 50.0
        b[:, T:] = 0.99
        w[:, T:] = 0.99
    h0 = torch.randn(N, H, K, V, dtype=torch.float32)

    q, k, v, g, b, w, h0 = map(lambda x: x.to(device).requires_grad_(True), (q, k, v, g, b, w, h0))
    if use_gate_in_kernel:
        A_log, dt_bias = map(lambda x: x.requires_grad_(True), (A_log, dt_bias))
    do = torch.randn_like(v)
    if capacity > T:
        do[:, T:] = 0.0
    dht = torch.randn_like(h0)

    tri, tri_ht = chunk_gdn2(
        q=q.clone() if use_qk_l2norm_in_kernel else F.normalize(q.clone().float(), p=2, dim=-1).to(dtype),
        k=k.clone(),
        v=v.clone(),
        g=g.clone(),
        b=b.clone(),
        w=w.clone(),
        initial_state=h0.transpose(-1, -2).contiguous() if state_v_first else h0.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        cu_seqlens=cu_seqlens_t,
        cu_seqlens_cpu=cu_seqlens_cpu,
        safe_gate=safe_gate,
        lower_bound=lower_bound,
        disable_recompute=disable_recompute,
        state_v_first=state_v_first,
        A_log=A_log.clone() if use_gate_in_kernel else None,
        dt_bias=dt_bias.clone() if use_gate_in_kernel else None,
    )
    if state_v_first:
        tri_ht = tri_ht.transpose(-1, -2)
    ((tri * do).sum() + (tri_ht * dht).sum()).backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv, tri_dg, tri_db, tri_dw, tri_dh0 = q.grad, k.grad, v.grad, g.grad, b.grad, w.grad, h0.grad
    q.grad = k.grad = v.grad = g.grad = b.grad = w.grad = h0.grad = None
    if use_gate_in_kernel:
        tri_dA, A_log.grad = A_log.grad, None
        tri_dbias, dt_bias.grad = dt_bias.grad, None

    ref, ref_ht = [], []
    for i, (s, e) in enumerate(zip(cu_seqlens[:-1], cu_seqlens[1:])):
        if s == e:
            ref_ht.append(h0[i:i + 1].clone())
            continue
        if use_gate_in_kernel:
            if lower_bound is not None:
                g_i = naive_kda_lowerbound_gate(
                    g=g[:, s:e].float(),
                    A_log=A_log.float(),
                    dt_bias=dt_bias.float(),
                    lower_bound=lower_bound,
                )
            else:
                g_i = naive_kda_gate(g=g[:, s:e].float(), A_log=A_log.float(), dt_bias=dt_bias.float())
        else:
            g_i = g[:, s:e]
        ref_i, ref_ht_i = naive_recurrent_gdn2(
            q=F.normalize(q[:, s:e].float(), p=2, dim=-1).to(dtype),
            k=F.normalize(k[:, s:e].float(), p=2, dim=-1).to(dtype) if use_qk_l2norm_in_kernel else k[:, s:e],
            v=v[:, s:e],
            g=g_i,
            b=b[:, s:e],
            w=w[:, s:e],
            initial_state=h0[i:i + 1],
            output_final_state=True,
        )
        ref.append(ref_i)
        ref_ht.append(ref_ht_i)
    ref = torch.cat(ref, dim=1)
    ref_ht = torch.cat(ref_ht, dim=0)

    ((ref * do[:, :T]).sum() + (ref_ht * dht).sum()).backward(retain_graph=True)
    ref_dq, ref_dk, ref_dv, ref_dg, ref_db, ref_dw, ref_dh0 = q.grad, k.grad, v.grad, g.grad, b.grad, w.grad, h0.grad
    if use_gate_in_kernel:
        ref_dA, A_log.grad = A_log.grad, None
        ref_dbias, dt_bias.grad = dt_bias.grad, None

    assert torch.isfinite(tri[:, :T]).all() and torch.isfinite(tri_ht).all()
    assert_close('o', ref, tri[:, :T], 0.006)
    assert_close('ht', ref_ht, tri_ht, 0.006)
    assert_close('dq', ref_dq[:, :T], tri_dq[:, :T], 0.012)
    assert_close('dk', ref_dk[:, :T], tri_dk[:, :T], 0.012)
    assert_close('dv', ref_dv[:, :T], tri_dv[:, :T], 0.012)
    assert_close('dg', ref_dg[:, :T], tri_dg[:, :T], 0.02)
    assert_close('db', ref_db[:, :T], tri_db[:, :T], 0.02)
    assert_close('dw', ref_dw[:, :T], tri_dw[:, :T], 0.02)
    assert_close('dh0', ref_dh0, tri_dh0, 0.012)
    if use_gate_in_kernel:
        assert_close('dA', ref_dA, tri_dA, 0.02)
        assert_close('dbias', ref_dbias, tri_dbias, 0.02)


@pytest.mark.skipif(not (IS_NVIDIA or IS_AMD or IS_NPU), reason='CUDA/ROCm or Ascend NPU required')
@pytest.mark.parametrize(
    ('K', 'V', 'has_initial_state', 'state_v_first', 'cu_seqlens'),
    [
        pytest.param(128, 128, True, False, None, id='dense-D128'),
        pytest.param(64, 128, False, True, None, id='dense-K64-V128-no_initial_state-state_v_first'),
        pytest.param(48, 32, True, False, [0, 0, 15, 100, 100, 260], id='varlen-K48-V32-empty_seq'),
        pytest.param(128, 64, True, True, [0, 1, 64, 130], id='varlen-K128-V64-state_v_first'),
    ],
)
@torch.inference_mode()
def test_chunk_return_intermediate_states(
    K: int,
    V: int,
    has_initial_state: bool,
    state_v_first: bool,
    cu_seqlens: list[int] | None,
):
    """Verify inference-mode chunk_gdn2 outputs, final states, and per-chunk intermediate states."""
    torch.manual_seed(42)
    dtype = torch.bfloat16
    chunk_size = 64
    B, T, H = (1, cu_seqlens[-1], 2) if cu_seqlens is not None else (2, 160, 2)
    offsets = cu_seqlens if cu_seqlens is not None else [0, T]
    N = len(offsets) - 1 if cu_seqlens is not None else B
    cu_seqlens_t = torch.tensor(cu_seqlens, dtype=torch.long, device=device) if cu_seqlens is not None else None

    q = F.normalize(torch.randn(B, T, H, K, dtype=torch.float32, device=device), p=2, dim=-1).to(dtype)
    k = F.normalize(torch.randn(B, T, H, K, dtype=torch.float32, device=device), p=2, dim=-1).to(dtype)
    v = torch.randn(B, T, H, V, dtype=dtype, device=device) * 0.5
    g = torch.randn(B, T, H, K, dtype=dtype, device=device)
    b = torch.rand(B, T, H, K, dtype=dtype, device=device)
    w = torch.rand(B, T, H, V, dtype=dtype, device=device)
    A_log = torch.log(torch.empty(H, dtype=torch.float32, device=device).uniform_(1, 16))
    dt_bias = torch.randn(H * K, dtype=torch.float32, device=device)
    h0_kv = torch.randn(N, H, K, V, dtype=torch.float32, device=device) if has_initial_state else None
    h0 = h0_kv.transpose(-1, -2).contiguous() if h0_kv is not None and state_v_first else h0_kv

    tri_o, tri_ht, tri_h = chunk_gdn2(
        q=q,
        k=k,
        v=v,
        g=g,
        b=b,
        w=w,
        initial_state=h0,
        output_final_state=True,
        use_gate_in_kernel=True,
        cu_seqlens=cu_seqlens_t,
        disable_recompute=False,
        return_intermediate_states=True,
        state_v_first=state_v_first,
        A_log=A_log,
        dt_bias=dt_bias,
    )
    assert tri_h.dtype == dtype

    g_ref = naive_kda_gate(g=g.float(), A_log=A_log, dt_bias=dt_bias)
    ref_os, ref_hts, ref_hs = [], [], []
    for i, (bos, eos) in enumerate(zip(offsets[:-1], offsets[1:])):
        if h0_kv is not None:
            state = h0_kv[i:i + 1] if cu_seqlens is not None else h0_kv
        else:
            state = q.new_zeros((1 if cu_seqlens is not None else B), H, K, V, dtype=torch.float32)
        for start in range(bos, eos, chunk_size):
            end = min(start + chunk_size, eos)
            ref_hs.append((state.transpose(-1, -2) if state_v_first else state).to(dtype))
            o_chunk, state = naive_recurrent_gdn2(
                q=q[:, start:end],
                k=k[:, start:end],
                v=v[:, start:end],
                g=g_ref[:, start:end],
                b=b[:, start:end],
                w=w[:, start:end],
                initial_state=state,
                output_final_state=True,
            )
            ref_os.append(o_chunk)
        ref_hts.append(state.transpose(-1, -2) if state_v_first else state)

    assert_close('o', torch.cat(ref_os, dim=1), tri_o, 0.005)
    assert_close('ht', torch.cat(ref_hts, dim=0), tri_ht, 0.005)
    assert_close('h', torch.stack(ref_hs, dim=1), tri_h, 0.005)


@pytest.mark.skipif(not IS_NPU, reason='Triton-Ascend GDN-2 backend routing is only exercised on NPU')
def test_triton_ascend_backend_routing():
    from fla.ops.common.gate import chunk_gate_cumsum_bwd, chunk_gate_cumsum_fwd
    from fla.ops.gdn2.chunk_bwd_wy import chunk_gdn2_bwd_wy_dqkg
    from fla.ops.gdn2.chunk_fwd_intra import chunk_gdn2_fwd_intra
    from fla.ops.gdn2.chunk_fwd_wy import chunk_gdn2_fwd_wy

    for entry in (
        chunk_gate_cumsum_fwd,
        chunk_gate_cumsum_bwd,
        fused_recurrent_gdn2_fwd,
        chunk_gdn2_fwd_intra,
        chunk_gdn2_fwd_wy,
        chunk_gdn2_bwd_wy_dqkg,
    ):
        backend = backends._function_registries[inspect.unwrap(entry)]._backends.get('triton_ascend')
        assert backend is not None, f'Triton-Ascend GDN-2 backend is not registered for {entry.__name__}'


@pytest.mark.skipif(backends._DISPATCH_DISABLED, reason='Backend dispatch was disabled before import')
def test_triton_ascend_verifier():
    from fla.ops.gdn2.backends import triton_ascend  # noqa: F401
    from fla.ops.gdn2.backends.triton_ascend.chunk_bwd_wy import (
        chunk_gdn2_bwd_wy_dqkg_npu,
        chunk_gdn2_bwd_wy_dqkg_verifier,
    )
    from fla.ops.gdn2.backends.triton_ascend.chunk_fwd_intra import (
        chunk_gdn2_fwd_intra_npu,
        chunk_gdn2_fwd_intra_verifier,
    )
    from fla.ops.gdn2.backends.triton_ascend.chunk_fwd_wy import (
        chunk_gdn2_fwd_wy_npu,
        chunk_gdn2_fwd_wy_verifier,
        get_fwd_tiles,
    )
    from fla.ops.gdn2.backends.triton_ascend.fused_recurrent import (
        fused_recurrent_gdn2_fwd_npu,
        fused_recurrent_gdn2_fwd_verifier,
    )
    from fla.ops.gdn2.chunk_bwd_wy import chunk_gdn2_bwd_wy_dqkg
    from fla.ops.gdn2.chunk_fwd_intra import chunk_gdn2_fwd_intra
    from fla.ops.gdn2.chunk_fwd_wy import chunk_gdn2_fwd_wy
    from fla.utils.ascend_ub_manager import get_ub_manager

    for op, npu_fn, verifier in (
        (chunk_gdn2_fwd_intra, chunk_gdn2_fwd_intra_npu, chunk_gdn2_fwd_intra_verifier),
        (chunk_gdn2_fwd_wy, chunk_gdn2_fwd_wy_npu, chunk_gdn2_fwd_wy_verifier),
        (chunk_gdn2_bwd_wy_dqkg, chunk_gdn2_bwd_wy_dqkg_npu, chunk_gdn2_bwd_wy_dqkg_verifier),
        (fused_recurrent_gdn2_fwd, fused_recurrent_gdn2_fwd_npu, fused_recurrent_gdn2_fwd_verifier),
    ):
        assert 'triton_ascend' in backends._function_registries[inspect.unwrap(op)]._backends, op.__name__
        expected = list(inspect.signature(op).parameters)
        assert list(inspect.signature(npu_fn).parameters) == expected
        assert list(inspect.signature(verifier).parameters) == expected

    x = torch.empty(1, 64, 2, 64)
    A = torch.empty(1, 64, 2, 64)
    assert chunk_gdn2_fwd_intra_verifier(q=x, k=x, v=x, gk=x, b=x, w_gate=x, scale=1.0, chunk_size=32) == (
        False,
        'GDN-2 Ascend intra requires chunk_size=64, got 32',
    )
    x_wide = torch.empty(1, 64, 2, 257)
    assert chunk_gdn2_fwd_intra_verifier(q=x_wide, k=x_wide, v=x, gk=x_wide, b=x_wide, w_gate=x, scale=1.0) == (
        False,
        'GDN-2 Ascend intra requires next_power_of_2(K) <= 256 for UB capacity, got K=257 (BK=512)',
    )
    assert chunk_gdn2_fwd_wy_verifier(k=x, v=x, b=x, w_gate=x, A=A, q=x, gk=None) == (
        False,
        'GDN-2 Ascend WY requires gk',
    )
    assert chunk_gdn2_fwd_wy_verifier(k=x, v=x, b=x, w_gate=x, A=torch.empty(1, 64, 2, 32), q=x, gk=x) == (
        False,
        'GDN-2 Ascend WY requires chunk_size=64, got 32',
    )
    assert chunk_gdn2_bwd_wy_dqkg_verifier(
        q=x, k=x, v=x, v_new=x, g=x, b=x, w_gate=x, A=A, h=x, do=x, dh=x, dv=x, chunk_size=32,
    ) == (
        False,
        'GDN-2 Ascend backward requires chunk_size=64, got 32',
    )
    assert fused_recurrent_gdn2_fwd_verifier(q=x, k=x, v=x, g=x, b=x, w=x)[0] is False
    ub_bits = get_ub_manager().ub_capacity_bits
    bk_qg, bv_qg = get_fwd_tiles(64, 256, 512, output_qg=True, ub_capacity_bits=ub_bits)
    bk_no_qg, bv_no_qg = get_fwd_tiles(64, 256, 512, output_qg=False, ub_capacity_bits=ub_bits)
    assert 16 <= bk_qg <= bk_no_qg <= 128
    assert 16 <= bv_qg == bv_no_qg <= 128
