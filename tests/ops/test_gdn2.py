# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import inspect
import math
from types import SimpleNamespace
from unittest.mock import Mock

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
from fla.ops.gdn2.chunk_bwd_wy import chunk_gdn2_bwd_wy_dqkg
from fla.ops.gdn2.fused_recurrent import fused_recurrent_gdn2_fwd
from fla.ops.kda import naive_kda_gate, naive_kda_lowerbound_gate
from fla.utils import IS_NPU, assert_close, device, is_ascend_950, testing


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'K', 'V', 'scale', 'gate_logit_normalizer', 'chunk_size', 'dtype'),
    [
        pytest.param(
            *test,
            id='B{}-T{}-H{}-K{}-V{}-scale{}-gate_logit_normalizer{}-chunk_size{}-{}'.format(*test),
        )
        for test in [
            (2, 65, 2, 16, 24, 1.0, 1.0, 32, torch.float32),
            (2, 64, 2, 16, 32, 0.3, 1.0, 64, torch.float32),
            (2, 8, 2, 32, 16, 1.0, 10.0, 32, torch.float32),
            (2, 160, 3, 48, 64, 0.5, 1.0, 64, torch.float32),
        ]
    ],
)
def test_naive_chunk(
    B: int,
    T: int,
    H: int,
    K: int,
    V: int,
    scale: float,
    gate_logit_normalizer: float,
    chunk_size: int,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    q = F.normalize(torch.randn(B, T, H, K, dtype=torch.float32, device=device), p=2, dim=-1).to(dtype).requires_grad_(True)
    k = F.normalize(torch.randn(B, T, H, K, dtype=torch.float32, device=device), p=2, dim=-1).to(dtype).requires_grad_(True)
    v = (torch.randn(B, T, H, V, dtype=dtype, device=device) * 0.5).requires_grad_(True)
    g = (F.logsigmoid(torch.randn(B, T, H, K, dtype=torch.float32, device=device)) / gate_logit_normalizer).requires_grad_(True)
    b = torch.rand(B, T, H, K, dtype=dtype, device=device).requires_grad_(True)
    w = torch.rand(B, T, H, V, dtype=dtype, device=device).requires_grad_(True)
    h0 = torch.randn(B, H, K, V, dtype=torch.float32, device=device, requires_grad=True)
    do = torch.randn_like(v)
    dht = torch.randn_like(h0)
    inputs = (q, k, v, g, b, w, h0)

    ref, ref_ht = naive_recurrent_gdn2(
        q=q,
        k=k,
        v=v,
        g=g,
        b=b,
        w=w,
        scale=scale,
        initial_state=h0,
        output_final_state=True,
    )
    ref_grads = torch.autograd.grad((ref * do).sum() + (ref_ht * dht).sum(), inputs)

    chk, chk_ht = naive_recurrent_gdn2_checkpointed(
        q=q,
        k=k,
        v=v,
        g=g,
        b=b,
        w=w,
        scale=scale,
        initial_state=h0,
        output_final_state=True,
        chunk_size=chunk_size,
    )
    chk_grads = torch.autograd.grad((chk * do).sum() + (chk_ht * dht).sum(), inputs)

    tri, tri_ht = naive_chunk_gdn2(
        q=q,
        k=k,
        v=v,
        g=g,
        b=b,
        w=w,
        scale=scale,
        initial_state=h0,
        output_final_state=True,
        chunk_size=chunk_size,
    )
    tri_grads = torch.autograd.grad((tri * do).sum() + (tri_ht * dht).sum(), inputs)

    assert_close('o', ref, chk, 1e-5)
    assert_close('ht', ref_ht, chk_ht, 1e-5)
    assert_close('o', ref, tri, 0.005)
    assert_close('ht', ref_ht, tri_ht, 0.005)
    for name, ref_grad, chk_grad, tri_grad in zip(('dq', 'dk', 'dv', 'dg', 'db', 'dw', 'dh0'), ref_grads, chk_grads, tri_grads):
        assert_close(name, ref_grad, chk_grad, 1e-5)
        assert_close(name, ref_grad, tri_grad, 0.005)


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
        'state_v_first',
        'dtype',
    ),
    [
        pytest.param(
            *test,
            id=(
                'B{}-T{}-H{}-HV{}-K{}-V{}-has_A_log{}-has_dt_bias{}-scale{}-has_initial_state{}'
                '-output_final_state{}-use_qk_l2norm{}-use_gate{}-lower_bound{}-state_v_first{}-{}'
            ).format(*test),
        )
        for test in [
            (1, 64, 2, 2, 32, 32, False, False, 1.0, False, True, False, False, None, False, torch.float32),
            # single-step decode with grouped value heads and omitted initial/final state
            (16, 1, 2, 4, 64, 128, True, True, 0.1, False, False, True, True, -5.0, False, torch.bfloat16),
            (2, 128, 2, 2, 64, 64, False, False, 0.5, True, True, False, False, None, True, torch.float32),
            (2, 100, 3, 3, 64, 64, True, True, 1.0, True, True, True, True, None, False, torch.float32),
            (2, 100, 2, 4, 64, 128, True, False, 1.0, True, True, True, True, None, True, torch.float16),
            (2, 63, 2, 4, 64, 64, False, True, 1.0, False, True, True, True, -5.0, False, torch.bfloat16),
            (2, 100, 2, 2, 64, 64, False, False, 1.0, True, False, True, True, -5.0, False, torch.float16),
            (1, 64, 2, 2, 128, 64, False, False, 1.0, True, True, False, False, None, True, torch.float16),
            (1, 64, 1, 1, 256, 256, False, False, 1.0, True, True, True, False, None, False, torch.bfloat16),
            # non-power-of-2 head dim exercises masked tail loads against poisoned trailing storage
            (2, 4, 2, 4, 48, 16, False, False, 1.0, True, True, False, False, None, True, torch.float32),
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
    state_v_first: bool,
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
        g = F.logsigmoid(torch.randn(B, T, HV, K, dtype=torch.float32, device=device)).to(dtype)
        g_ref = g
    h0 = torch.randn(B, HV, K, V, dtype=torch.float32, device=device) if has_initial_state else None

    g_tri = g.clone()
    if not use_gate_in_kernel and triton.next_power_of_2(K) != K:
        buf = torch.full((g.numel() + triton.next_power_of_2(K),), 1e30, dtype=g.dtype, device=device)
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
    tri_h0 = (
        (h0.transpose(-1, -2).contiguous() if state_v_first else h0.clone())
        if h0 is not None
        else None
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
        initial_state=tri_h0,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        lower_bound=lower_bound,
        state_v_first=state_v_first,
    )
    assert torch.isfinite(tri).all()
    assert_close('o', ref, tri, 0.005)
    if output_final_state:
        assert torch.isfinite(tri_ht).all()
        assert_close('ht', ref_ht, tri_ht.transpose(-1, -2) if state_v_first else tri_ht, 0.005)
    else:
        assert tri_ht is None


@pytest.mark.smoke
@pytest.mark.parametrize(
    ('H', 'HV', 'K', 'V', 'inplace_final_state', 'state_v_first', 'cu_seqlens', 'has_out', 'dtype'),
    [
        pytest.param(
            *test,
            id='H{}-HV{}-K{}-V{}-inplace_final_state{}-state_v_first{}-cu_seqlens{}-has_out{}-{}'.format(*test),
        )
        for test in [
            (2, 2, 64, 64, False, False, [0, 64, 128], False, torch.float32),
            # empty sequences at start, middle, and end preserve their initial states
            (2, 4, 48, 32, False, True, [0, 0, 2, 2, 6, 6], True, torch.bfloat16),
            (2, 2, 64, 64, True, False, [0, 15, 15, 100, 256], False, torch.float16),
            (2, 4, 64, 128, True, True, [0, 1, 63, 145], True, torch.float32),
            (2, 2, 64, 128, False, True, [0, 0, 1], False, torch.bfloat16),
        ]
    ],
)
def test_fused_recurrent_varlen(
    H: int,
    HV: int,
    K: int,
    V: int,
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
    g = F.logsigmoid(torch.randn(1, capacity, HV, K, dtype=torch.float32, device=device)).to(dtype)
    b = torch.rand(1, capacity, HV, K, dtype=dtype, device=device)
    w = torch.rand(1, capacity, HV, V, dtype=dtype, device=device)
    h0 = torch.randn(N, HV, K, V, dtype=torch.float32, device=device)

    expected_output = torch.full_like(v, -3.0 if has_out else 0.0)
    expected_states = []
    for i, (bos, eos) in enumerate(zip(cu_seqlens[:-1], cu_seqlens[1:])):
        if bos == eos:
            expected_states.append(h0[i:i + 1].clone())
            continue
        o_i, ht_i = naive_recurrent_gdn2(
            q=q[:, bos:eos].repeat_interleave(HV // H, dim=2),
            k=k[:, bos:eos].repeat_interleave(HV // H, dim=2),
            v=v[:, bos:eos],
            g=g[:, bos:eos],
            b=b[:, bos:eos],
            w=w[:, bos:eos],
            initial_state=h0[i:i + 1],
            output_final_state=True,
        )
        expected_output[:, bos:eos] = o_i
        expected_states.append(ht_i)

    out = torch.full_like(v, -3.0) if has_out else None
    state_pool = h0.transpose(-1, -2).contiguous() if state_v_first else h0.clone()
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
    else:
        assert torch.equal(state_pool.transpose(-1, -2) if state_v_first else state_pool, h0)
    assert torch.equal(output[:, T:], expected_output[:, T:])
    assert_close('o', expected_output, output, 0.005)
    assert_close('ht', torch.cat(expected_states, dim=0), state.transpose(-1, -2) if state_v_first else state, 0.005)


@pytest.mark.parametrize(
    ('lengths', 'accepted_tokens', 'state_v_first', 'use_gate_in_kernel'),
    [
        pytest.param([1, 1, 1, 1], None, False, True, id='paged-single-step-gate'),
        pytest.param([2, 4], 2, True, False, id='spec-decoding-vfirst'),
        pytest.param([0], 0, False, False, id='spec-decoding-empty'),
    ],
)
def test_fused_recurrent_indexed_state(
    lengths: list[int],
    accepted_tokens: int | None,
    state_v_first: bool,
    use_gate_in_kernel: bool,
):
    torch.manual_seed(42)
    H, HV, K, V = 2, 4, 32, 24
    N, T = len(lengths), sum(lengths)
    capacity = max(T, 1)
    q = F.normalize(torch.randn(1, capacity, H, K, device=device), dim=-1)
    k = F.normalize(torch.randn(1, capacity, H, K, device=device), dim=-1)
    v = torch.randn(1, capacity, HV, V, device=device) * 0.5
    g = (
        torch.randn(1, capacity, HV, K, device=device)
        if use_gate_in_kernel
        else F.logsigmoid(torch.randn(1, capacity, HV, K, device=device))
    )
    b = torch.rand(1, capacity, HV, K, device=device)
    w = torch.rand(1, capacity, HV, V, device=device)
    A_log = torch.log(torch.empty(HV, dtype=torch.float32, device=device).uniform_(1, 16)) if use_gate_in_kernel else None
    dt_bias = torch.randn(HV * K, dtype=torch.float32, device=device) if use_gate_in_kernel else None

    original_state = torch.randn(16, HV, K, V, device=device)
    if T == 0:
        ssm_state_indices = torch.tensor([1 << 30, 0], dtype=torch.int32, device=device)[1:]
        untouched = torch.ones(16, dtype=torch.bool, device=device)
    else:
        indices = torch.arange(16, dtype=torch.int32, device=device).reshape(N, -1)
        untouched = torch.ones(16, dtype=torch.bool, device=device)
        step_span = 1 if accepted_tokens is None else accepted_tokens
        for seq, length in enumerate(lengths):
            untouched[indices[seq, :max(length, step_span)].long()] = False
        original_state[untouched] = 1e30
        ssm_state_indices = indices[:, 0].contiguous() if accepted_tokens is None else indices

    num_accepted_tokens = (
        None if accepted_tokens is None else torch.full((N,), accepted_tokens, dtype=torch.int32, device=device)
    )
    g_ref = naive_kda_gate(g=g, A_log=A_log, dt_bias=dt_bias) if use_gate_in_kernel else g
    expected_pool = original_state.clone()
    expected_output = torch.zeros_like(v)
    offset = 0
    for seq, length in enumerate(lengths):
        if length == 0:
            continue
        init_col = 0 if accepted_tokens is None else accepted_tokens - 1
        slot = indices[seq, init_col].item()
        state = original_state[slot:slot + 1].clone()
        for token in range(length):
            pos = offset + token
            output_step, state = naive_recurrent_gdn2(
                q=q[:, pos:pos + 1].repeat_interleave(HV // H, dim=2),
                k=k[:, pos:pos + 1].repeat_interleave(HV // H, dim=2),
                v=v[:, pos:pos + 1],
                g=g_ref[:, pos:pos + 1],
                b=b[:, pos:pos + 1],
                w=w[:, pos:pos + 1],
                initial_state=state,
                output_final_state=True,
            )
            expected_output[:, pos:pos + 1] = output_step
            expected_pool[indices[seq, token].item()] = state[0]
        offset += length

    offsets = [0]
    for length in lengths:
        offsets.append(offsets[-1] + length)
    cu_seqlens = torch.tensor(offsets, dtype=torch.int32, device=device)
    pool = original_state.transpose(-1, -2).contiguous() if state_v_first else original_state.clone()
    output, state_out = fused_recurrent_gdn2_fwd(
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
        ssm_state_indices=ssm_state_indices,
        num_accepted_tokens=num_accepted_tokens,
        use_gate_in_kernel=use_gate_in_kernel,
    )
    assert state_out is pool
    assert_close('o', expected_output, output, 0.002)
    pool_k_first = pool.transpose(-1, -2) if state_v_first else pool
    assert torch.equal(original_state[untouched], pool_k_first[untouched])
    if (~untouched).any():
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
    with pytest.raises(AssertionError, match=r'return_intermediate_states is only allowed in inference mode'):
        chunk_gdn2(q=q, k=q, v=v, g=g, b=b, w=w, return_intermediate_states=True)
    with torch.inference_mode(), pytest.raises(
        AssertionError,
        match=r'return_intermediate_states must be used with disable_recompute=False',
    ):
        chunk_gdn2(q=q, k=q, v=v, g=g, b=b, w=w, disable_recompute=True, return_intermediate_states=True)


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
        'state_v_first',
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
                '-disable_recompute{}-state_v_first{}-has_A_log{}-has_dt_bias{}-{}'
            ).format(*test),
        )
        for test in [
            # single-token, exact zero decay (mask_p=1.0), constant lower_bound (gln=0.01), and chunk boundaries
            (2, 1, 2, 64, 64, 1.0, 1.0, 0.0, True, False, True, True, True, -5.0, False, False, True, True, torch.bfloat16),
            (2, 15, 2, 64, 64, 1.0, 1.0, 1.0, False, False, False, False, True, -2.0, False, False, False, False, torch.float16),
            (1, 63, 2, 64, 64, 1.0, 0.01, 0.0, True, True, False, False, True, -5.0, False, False, False, False, torch.float16),
            (1, 64, 2, 32, 32, 1.0, 1.0, 0.0, True, True, False, False, False, None, False, False, False, False, torch.float32),
            (1, 256, 1, 32, 32, 1.0, 1.0, 0.0, False, False, True, False, False, None, False, False, False, False, torch.bfloat16),
            (2, 128, 2, 32, 64, 0.1, 1.0, 0.0, True, True, True, False, False, None, True, False, False, False, torch.float16),
            (1, 65, 2, 48, 32, 1.0, 1.0, 0.0, True, True, True, False, False, None, False, True, False, False, torch.float16),
            # asymmetric K != V, K=V=128/256, state_v_first, disable_recompute, mixed [-5, 0] gates, and saturated lower_bound
            (1, 65, 2, 32, 48, 1.0, 1.0, 0.0, True, True, True, False, False, None, True, False, False, False, torch.float16),
            (2, 100, 3, 64, 64, 1.0, 0.01, 0.5, True, True, False, False, True, -5.0, True, True, False, False, torch.float16),
            (2, 160, 2, 128, 64, 0.1, 1.0, 0.0, True, True, True, False, False, None, True, True, False, False, torch.bfloat16),
            (1, 64, 1, 128, 128, 1.0, 1.0, 0.0, True, True, True, False, False, None, False, False, False, False, torch.bfloat16),
            (1, 128, 2, 256, 256, 0.1, 1.0, 0.0, True, True, True, False, False, None, False, True, False, False, torch.bfloat16),
            (1, 129, 2, 256, 256, 0.1, 1.0, 0.0, True, True, True, False, False, None, False, True, False, False, torch.bfloat16),
            (1, 129, 2, 256, 256, 0.1, 1.0, 0.0, False, False, True, False, False, None, False, True, False, False, torch.bfloat16),
            (2, 256, 2, 64, 128, 0.5, 1.0, 0.0, True, True, False, False, False, None, True, True, False, False, torch.float32),
            (2, 256, 2, 64, 64, 1.0, 0.05, 0.0, True, True, False, False, False, None, False, False, False, False, torch.float16),
            (2, 256, 2, 64, 64, 1.0, 1.0, 0.0, True, True, True, True, False, None, False, False, True, True, torch.float32),
            (1, 128, 2, 64, 64, 1.0, 1.0, 0.0, True, True, True, True, True, -5.0, True, False, True, True, torch.float32),
            (1, 70, 2, 64, 32, 1.0, 1.0, 0.0, True, True, True, True, True, -2.0, False, False, False, True, torch.bfloat16),
            (1, 70, 2, 64, 32, 1.0, 1.0, 0.0, False, True, True, True, True, -0.01, False, False, True, False, torch.float16),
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
    state_v_first: bool,
    has_A_log: bool,
    has_dt_bias: bool,
    dtype: torch.dtype,
):
    _assert_chunk_matches_reference(
        B, T, H, K, V, scale, gate_logit_normalizer, mask_p, has_initial_state, output_final_state,
        use_qk_l2norm_in_kernel, use_gate_in_kernel, safe_gate, lower_bound, disable_recompute,
        state_v_first, has_A_log, has_dt_bias, dtype,
    )


def _assert_chunk_matches_reference(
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
    state_v_first: bool,
    has_A_log: bool,
    has_dt_bias: bool,
    dtype: torch.dtype,
):
    if safe_gate and IS_NPU and lower_bound not in (None, -5.0):
        pytest.skip('Non-default safe_gate lower_bound coverage targets GPU Triton intra kernels')

    torch.manual_seed(42)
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
        g = (10.0 if safe_gate else 1.0) * torch.randn(B, T, H, K, dtype=dtype)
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

    qn = F.normalize(q.clone().float(), p=2, dim=-1).to(dtype)
    kn = F.normalize(k.clone().float(), p=2, dim=-1).to(dtype)
    tri_h0 = (h0.transpose(-1, -2).contiguous() if state_v_first else h0.clone()) if h0 is not None else None
    tri, tri_ht = chunk_gdn2(
        q=q.clone() if use_qk_l2norm_in_kernel else qn,
        k=k.clone() if use_qk_l2norm_in_kernel else kn,
        v=v.clone(),
        g=g.clone(),
        b=b.clone(),
        w=w.clone(),
        scale=scale,
        initial_state=tri_h0,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        safe_gate=safe_gate,
        lower_bound=lower_bound if use_gate_in_kernel else None,
        disable_recompute=disable_recompute,
        state_v_first=state_v_first,
        A_log=A_log.clone() if A_log is not None else None,
        dt_bias=dt_bias.clone() if dt_bias is not None else None,
    )
    if output_final_state and state_v_first:
        tri_ht = tri_ht.transpose(-1, -2)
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

    if safe_gate and not use_gate_in_kernel and lower_bound is not None and not IS_NPU:
        bound_o, bound_ht = chunk_gdn2(
            q=q.clone() if use_qk_l2norm_in_kernel else qn,
            k=k.clone() if use_qk_l2norm_in_kernel else kn,
            v=v.clone(),
            g=g.clone(),
            b=b.clone(),
            w=w.clone(),
            scale=scale,
            initial_state=(h0.transpose(-1, -2).contiguous() if state_v_first else h0.clone()) if h0 is not None else None,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            safe_gate=True,
            lower_bound=lower_bound,
            disable_recompute=disable_recompute,
            state_v_first=state_v_first,
        )
        if output_final_state and state_v_first:
            bound_ht = bound_ht.transpose(-1, -2)
        ((bound_o * do).sum() + ((bound_ht * dht).sum() if output_final_state else 0.0)).backward()
        assert torch.equal(tri, bound_o)
        if output_final_state:
            assert torch.equal(tri_ht, bound_ht)
        for default_grad, explicit_grad in (
            (tri_dq, q.grad),
            (tri_dk, k.grad),
            (tri_dv, v.grad),
            (tri_dg, g.grad),
            (tri_db, b.grad),
            (tri_dw, w.grad),
        ) + (((tri_dh0, h0.grad),) if h0 is not None else ()):
            assert torch.equal(default_grad, explicit_grad)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'K', 'V', 'strict'),
    [
        pytest.param(
            *shape, strict,
            id=case_id,
            marks=pytest.mark.skipif(not supported, reason=f'Ascend {reason}'),
        )
        for shape, case_id, supported, reason, strict in [
            ((2, 80, 2, 64, 64), 'dense-inter-product-tail', IS_NPU, 'inter-product tail regression', True),
            ((1, 129, 2, 128, 128), 'dense-state-tail-T129-K128-V128-float16', is_ascend_950, '950 state tail retiling', True),
            ((1, 129, 1, 256, 256), 'dense-state-tail-T129-K256-V256-float16', is_ascend_950, '950 state tail fallback', True),
            ((1, 65, 2, 64, 24), 'wy-v24-wide-k', is_ascend_950, '950 WY backward regression', True),
        ]
    ],
)
def test_chunk_ascend_regression(B: int, T: int, H: int, K: int, V: int, strict: bool, monkeypatch):
    if strict:
        monkeypatch.setattr(testing, 'FLA_CI_ENV', False)
    _assert_chunk_matches_reference(
        B, T, H, K, V,
        scale=1.0,
        gate_logit_normalizer=1.0,
        mask_p=0.0,
        has_initial_state=True,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=False,
        safe_gate=False,
        lower_bound=None,
        disable_recompute=False,
        state_v_first=False,
        has_A_log=False,
        has_dt_bias=False,
        dtype=torch.float16,
    )


@pytest.mark.parametrize(
    ('K', 'V', 'state_v_first', 'dtype'),
    [
        pytest.param(128, 128, False, torch.float16, id='K128-V128-kfirst-float16'),
        pytest.param(128, 256, True, torch.float16, id='K128-V256-vfirst-float16'),
        pytest.param(256, 128, False, torch.bfloat16, id='K256-V128-kfirst-bfloat16'),
        pytest.param(128, 128, True, torch.bfloat16, id='K128-V128-vfirst-bfloat16'),
    ],
)
def test_chunk_bwd_wy_dqkg_gate_reduction(K: int, V: int, state_v_first: bool, dtype: torch.dtype, monkeypatch):
    """WY backward must accumulate h * dh in FP32 to avoid FP16 overflow and BF16 gate drift."""
    monkeypatch.setattr(testing, 'FLA_CI_ENV', False)
    torch.manual_seed(42)
    B, T, H, BT = 2, 128, 2, 64
    NT = T // BT
    scale = K ** -0.5

    q = torch.randn(B, T, H, K, device=device, dtype=dtype)
    k = torch.randn(B, T, H, K, device=device, dtype=dtype)
    v = torch.randn(B, T, H, V, device=device, dtype=dtype) * 0.5
    v_new = torch.randn(B, T, H, V, device=device, dtype=dtype)
    # per-chunk cumulative log2 decay
    g = -0.05 * torch.rand(B, T, H, K, device=device, dtype=torch.float32).to(dtype)
    b = torch.rand(B, T, H, K, device=device, dtype=dtype)
    w_gate = torch.rand(B, T, H, V, device=device, dtype=dtype)
    do = torch.randn(B, T, H, V, device=device, dtype=dtype)
    dv = torch.randn(B, T, H, V, device=device, dtype=dtype)
    A = torch.tril(torch.randn(B, NT, H, BT, BT, device=device) * 0.02, -1) + torch.eye(BT, device=device)
    A = A.transpose(1, 2).reshape(B, T, H, BT).to(dtype)
    # large states saturate FP16 h * dh products and expose BF16 reduction drift
    h_kv = (torch.randn(B, NT, H, K, V, device=device) * 128).to(dtype)
    dh_kv = (torch.randn(B, NT, H, K, V, device=device) * 128).to(dtype)
    h = h_kv.transpose(-1, -2).contiguous() if state_v_first else h_kv
    dh = dh_kv.transpose(-1, -2).contiguous() if state_v_first else dh_kv

    _, _, _, _, _, tri_dg, _ = chunk_gdn2_bwd_wy_dqkg(
        q=q,
        k=k,
        v=v,
        v_new=v_new,
        g=g,
        b=b,
        w_gate=w_gate,
        A=A,
        h=h,
        do=do,
        dh=dh,
        dv=dv,
        scale=scale,
        state_v_first=state_v_first,
    )

    # compute the fp64 reference on CPU to avoid NPU fp64 matmul limitations
    q64 = q.cpu().double().transpose(1, 2).view(B, H, NT, BT, K)
    k64 = k.cpu().double().transpose(1, 2).view(B, H, NT, BT, K)
    b64 = b.cpu().double().transpose(1, 2).view(B, H, NT, BT, K)
    g64 = g.cpu().double().transpose(1, 2).view(B, H, NT, BT, K)
    v_new64 = v_new.cpu().double().transpose(1, 2).view(B, H, NT, BT, V)
    do64 = do.cpu().double().transpose(1, 2).view(B, H, NT, BT, V)
    dv64 = dv.cpu().double().transpose(1, 2).view(B, H, NT, BT, V)
    A64 = A.cpu().double().transpose(1, 2).view(B, H, NT, BT, BT)
    h64 = h_kv.cpu().double().transpose(1, 2)
    dh64 = dh_kv.cpu().double().transpose(1, 2)

    ref_dg = torch.empty(B, H, NT, BT, K, dtype=torch.float64)
    for n in range(NT):
        g_cum = g64[:, :, n]
        g_last = g_cum[:, :, -1]
        dq = (do64[:, :, n] @ h64[:, :, n].transpose(-1, -2)) * torch.exp2(g_cum) * scale
        dk = (v_new64[:, :, n] @ dh64[:, :, n].transpose(-1, -2)) * torch.exp2(g_last.unsqueeze(-2) - g_cum)
        kg = k64[:, :, n] * torch.exp2(g_cum)
        kdk = k64[:, :, n] * dk
        dw_flow = -(dv64[:, :, n] @ h64[:, :, n].transpose(-1, -2))
        dkgb = A64[:, :, n].transpose(-1, -2) @ dw_flow
        dgk = (h64[:, :, n] * dh64[:, :, n]).sum(-1) * torch.exp2(g_last) + kdk.sum(-2)
        dg = q64[:, :, n] * dq - kdk + kg * dkgb * b64[:, :, n]
        dg[:, :, -1] += dgk
        ref_dg[:, :, n] = dg

    ref_dg = ref_dg.reshape(B, H, T, K).transpose(1, 2).to(device)
    assert torch.isfinite(tri_dg).all()
    assert_close('dg', ref_dg, tri_dg, 0.002, err_atol=0)


@pytest.mark.skipif(IS_NPU, reason='Ascend uses separate intra kernels whose anchors are unchanged')
@pytest.mark.parametrize(
    ('T', 'P', 'H', 'K', 'V', 'cu_seqlens', 'use_gate_in_kernel'),
    [
        pytest.param(16, 6, 2, 64, 64, None, False, id='T16-P6-dense-precomputed'),
        pytest.param(39, 38, 2, 64, 64, [0, 17, 39], True, id='T39-P38-varlen-fused'),
        pytest.param(40, 33, 2, 64, 32, None, False, id='T40-P33-K64-V32-dense-precomputed'),
        pytest.param(87, 86, 2, 64, 64, [0, 17, 87], True, id='T87-P86-varlen-fused'),
    ],
)
def test_chunk_causality(
    T: int,
    P: int,
    H: int,
    K: int,
    V: int,
    cu_seqlens: list[int] | None,
    use_gate_in_kernel: bool,
):
    """Future gates must leave prefix outputs and prefix-loss gradients unchanged."""
    torch.manual_seed(42)
    shape = (1, T, H, K)
    q = F.normalize(torch.randn(shape), dim=-1).bfloat16()
    k = F.normalize(torch.randn(shape), dim=-1).bfloat16()
    v = (0.5 * torch.randn(1, T, H, V)).bfloat16()
    b = torch.rand(shape).bfloat16()
    w = torch.rand(1, T, H, V).bfloat16()
    g = (-0.7 * (0.75 + 0.25 * torch.rand(shape))).bfloat16().to(device)
    A_log = torch.log(torch.empty(H).uniform_(1.0, 16.0))
    dt_bias = 0.1 * torch.rand(H * K) - 0.05
    q, k, v, b, w, A_log, dt_bias = map(lambda x: x.to(device).requires_grad_(True), (q, k, v, b, w, A_log, dt_bias))
    cu_seqlens_t = torch.tensor(cu_seqlens, dtype=torch.int64, device=device) if cu_seqlens is not None else None
    do = torch.randn_like(v[:, :P])

    g_edited = g.clone()
    if use_gate_in_kernel:
        logit = math.log(0.99 / 0.01)
        g_edited[:, P:] = (logit / A_log.detach().exp().view(1, 1, H, 1) - dt_bias.detach().view(1, 1, H, K)).to(g.dtype)
    else:
        g_edited[:, P:] = -4.95
    assert not torch.equal(g[:, P:], g_edited[:, P:])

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
            cu_seqlens=cu_seqlens_t,
            safe_gate=True,
            lower_bound=-5.0 if use_gate_in_kernel else None,
            A_log=A_log,
            dt_bias=dt_bias,
        )
        prefix = o[:, :P]
        inputs = (q, k, v, g_i, b, w) + ((A_log, dt_bias) if use_gate_in_kernel else ())
        outputs.append(prefix.detach())
        grads.append(torch.autograd.grad(outputs=(prefix.float() * do.float()).sum(), inputs=inputs))

    ref, tri = outputs
    assert torch.isfinite(ref).all() and torch.isfinite(tri).all()
    assert torch.equal(ref, tri), 'future gates changed prefix outputs'
    for name, ref_grad, tri_grad in zip(names, *grads):
        assert torch.isfinite(ref_grad).all() and torch.isfinite(tri_grad).all(), name
        assert torch.equal(ref_grad, tri_grad), f'future gates changed {name} from a prefix-only loss'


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
            # single-token, sub-block, empty segments, alternating [-5, 0] gates, saturated lower_bound, and -1000 reset mask
            (2, 64, 64, 0.0, True, True, True, -5.0, False, False, [0, 1], torch.bfloat16),
            (2, 48, 32, 0.0, True, False, False, None, False, False, [0, 15], torch.float16),
            (2, 64, 128, 0.0, True, True, True, -5.0, False, True, [0, 0, 1, 64, 64, 129, 129], torch.float16),
            # the packed length is chunk-aligned, but the two sequences have only subchunk alignment.
            (2, 64, 64, 0.0, True, False, False, None, False, False, [0, 16, 64], torch.float16),
            (2, 64, 64, 0.0, True, False, False, None, False, False, [0, 64, 128], torch.float32),
            (2, 64, 32, 0.5, False, False, True, -5.0, False, False, [0, 1, 17, 38], torch.float16),
            (2, 64, 64, 0.0, True, True, False, None, False, False, [0, 100, 300, 512], torch.float16),
            (2, 48, 32, 0.0, True, False, False, None, True, True, [0, 15, 80, 145], torch.float16),
            (2, 128, 256, 0.0, True, False, False, None, True, True, [0, 15, 80, 145], torch.bfloat16),
            (2, 64, 32, 0.0, False, True, True, -2.0, False, False, [0, 1, 17, 38], torch.bfloat16),
            (2, 256, 256, 0.5, False, False, False, None, True, False, [0, 100, 260], torch.float16),
            (2, 256, 256, 0.0, True, False, False, None, False, True, [0, 15, 80, 145], torch.bfloat16),
            (2, 256, 256, 0.0, True, False, False, None, True, True, [0, 15, 80, 145], torch.bfloat16),
            (2, 256, 128, 0.0, True, False, False, None, False, True, [0, 15, 80, 145], torch.float16),
            (2, 256, 64, 0.0, True, False, False, None, False, True, [0, 15, 80, 145], torch.bfloat16),
            (2, 256, 512, 0.0, True, False, False, None, False, True, [0, 15, 80, 145], torch.bfloat16),
            (2, 256, 256, 0.0, True, False, False, None, False, True, [0, 15, 80, 145], torch.float32),
            (2, 192, 256, 0.0, True, False, False, None, False, True, [0, 15, 80, 145], torch.bfloat16),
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
    monkeypatch,
):
    if safe_gate and IS_NPU and lower_bound not in (None, -5.0):
        pytest.skip('Non-default safe_gate lower_bound coverage targets GPU Triton intra kernels')

    if IS_NPU and cu_seqlens in ([0, 16, 64], [0, 64, 128]):
        monkeypatch.setattr(testing, 'FLA_CI_ENV', False)

    torch.manual_seed(42)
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
        g = (10.0 if safe_gate else 1.0) * torch.randn(1, capacity, H, K, dtype=dtype)
        A_log = torch.log(torch.empty(H, dtype=torch.float32, device=device).uniform_(1, 16))
        dt_bias = torch.randn(H * K, dtype=torch.float32, device=device)
    else:
        g = F.logsigmoid(torch.randn(1, capacity, H, K, dtype=torch.float32))
        if safe_gate and lower_bound is not None:
            g = (g / 0.01).clamp(lower_bound, 0.0)
            if mask_p > 0:
                g = g * (torch.rand_like(g) > mask_p)
        elif mask_p > 0:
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
        lower_bound=lower_bound if use_gate_in_kernel else None,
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


@pytest.mark.parametrize(
    ('K', 'V', 'has_initial_state', 'state_v_first', 'cu_seqlens', 'dtype'),
    [
        pytest.param(128, 128, True, False, None, torch.bfloat16, id='dense-D128'),
        pytest.param(64, 128, False, True, None, torch.bfloat16, id='dense-K64-V128-no_initial_state-state_v_first'),
        pytest.param(48, 32, True, False, [0, 0, 15, 100, 100, 260], torch.bfloat16, id='varlen-K48-V32-empty_seq'),
        pytest.param(128, 64, True, True, [0, 1, 64, 130], torch.float16, id='varlen-K128-V64-state_v_first'),
    ],
)
@torch.inference_mode()
def test_chunk_return_intermediate_states(
    K: int,
    V: int,
    has_initial_state: bool,
    state_v_first: bool,
    cu_seqlens: list[int] | None,
    dtype: torch.dtype,
):
    """Verify inference-mode chunk_gdn2 outputs, final states, and per-chunk intermediate states."""
    torch.manual_seed(42)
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
    assert tri_h.dtype == k.dtype
    assert tri_ht.dtype == torch.float32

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

    ref_h = torch.stack(ref_hs, dim=1)
    assert tri_h.shape == ref_h.shape
    assert_close('o', torch.cat(ref_os, dim=1), tri_o, 0.005)
    assert_close('ht', torch.cat(ref_hts, dim=0), tri_ht, 0.005)
    assert_close('h', ref_h, tri_h, 0.005)


@pytest.mark.skipif(not IS_NPU, reason='Ascend inter-product mask coverage')
@pytest.mark.skipif(backends._DISPATCH_DISABLED, reason='Backend dispatch was disabled before import')
@pytest.mark.parametrize(
    ('B', 'T', 'cu_seqlens', 'dtype', 'expected'),
    [
        pytest.param(2, 80, None, torch.float16, True, id='dense-tail'),
        pytest.param(1, 64, [0, 16, 64], torch.float16, True, id='packed-tail'),
        pytest.param(1, 128, [0, 64, 128], torch.float32, False, id='packed-aligned'),
    ],
)
def test_triton_ascend_inter_product_mask(
    B: int,
    T: int,
    cu_seqlens: list[int] | None,
    dtype: torch.dtype,
    expected: bool,
    monkeypatch,
):
    from fla.ops.gdn2.backends.triton_ascend import chunk_fwd_intra
    from fla.ops.gdn2.chunk_fwd_intra import chunk_gdn2_fwd_intra

    launch_inter_kernel = chunk_fwd_intra.launch_inter_kernel
    masks = []

    def record_launch(kernel, *, nt, bh_total, kernel_kwargs):
        if kernel is chunk_fwd_intra.chunk_gdn2_fwd_kernel_inter_products_npu:
            masks.append(kernel_kwargs['MASK_DMA'])
        launch_inter_kernel(kernel, nt=nt, bh_total=bh_total, kernel_kwargs=kernel_kwargs)

    monkeypatch.setattr(chunk_fwd_intra, 'launch_inter_kernel', record_launch)
    x = torch.zeros(B, T, 2, 64, dtype=dtype, device=device)
    offsets = torch.tensor(cu_seqlens, dtype=torch.long, device=device) if cu_seqlens is not None else None
    chunk_gdn2_fwd_intra(q=x, k=x, v=x, gk=x, b=x, w_gate=x, scale=1.0, cu_seqlens=offsets)
    assert masks and all(mask is expected for mask in masks), f'expected MASK_DMA={expected}, got {masks}'


@pytest.mark.skipif(backends._DISPATCH_DISABLED, reason='Backend dispatch was disabled before import')
def test_triton_ascend_backend(monkeypatch):
    from fla.ops.common.backends.triton_ascend import gate as common_ascend_gate  # noqa: F401
    from fla.ops.common.gate import chunk_gate_cumsum_bwd, chunk_gate_cumsum_fwd
    from fla.ops.gdn2.backends import triton_ascend  # noqa: F401
    from fla.ops.gdn2.backends.triton_ascend.chunk_bwd_intra import (
        chunk_gdn2_bwd_intra_npu,
        chunk_gdn2_bwd_intra_verifier,
    )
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
    )
    from fla.ops.gdn2.backends.triton_ascend.fused_recurrent import (
        fused_recurrent_gdn2_fwd_npu,
        fused_recurrent_gdn2_fwd_verifier,
    )
    from fla.ops.gdn2.chunk_bwd_intra import chunk_gdn2_bwd_intra
    from fla.ops.gdn2.chunk_bwd_wy import chunk_gdn2_bwd_wy_dqkg
    from fla.ops.gdn2.chunk_fwd_intra import chunk_gdn2_fwd_intra
    from fla.ops.gdn2.chunk_fwd_wy import chunk_gdn2_fwd_wy

    for op in (chunk_gate_cumsum_fwd, chunk_gate_cumsum_bwd):
        assert 'triton_ascend' in backends._function_registries[inspect.unwrap(op)]._backends, op.__name__

    for op, npu_fn, verifier in (
        (chunk_gdn2_fwd_intra, chunk_gdn2_fwd_intra_npu, chunk_gdn2_fwd_intra_verifier),
        (chunk_gdn2_fwd_wy, chunk_gdn2_fwd_wy_npu, chunk_gdn2_fwd_wy_verifier),
        (chunk_gdn2_bwd_wy_dqkg, chunk_gdn2_bwd_wy_dqkg_npu, chunk_gdn2_bwd_wy_dqkg_verifier),
        (chunk_gdn2_bwd_intra, chunk_gdn2_bwd_intra_npu, chunk_gdn2_bwd_intra_verifier),
        (fused_recurrent_gdn2_fwd, fused_recurrent_gdn2_fwd_npu, fused_recurrent_gdn2_fwd_verifier),
    ):
        assert 'triton_ascend' in backends._function_registries[inspect.unwrap(op)]._backends, op.__name__
        expected = list(inspect.signature(op).parameters)
        assert list(inspect.signature(npu_fn).parameters) == expected
        assert list(inspect.signature(verifier).parameters) == expected

    x = torch.empty(1, 64, 2, 64)
    x_wide = torch.empty(1, 64, 2, 257)
    A = torch.empty(1, 64, 2, 64)
    assert not chunk_gdn2_fwd_intra_verifier(q=x, k=x, v=x, gk=x, b=x, w_gate=x, scale=1.0, chunk_size=32)[0]
    assert not chunk_gdn2_fwd_intra_verifier(q=x_wide, k=x_wide, v=x, gk=x_wide, b=x_wide, w_gate=x, scale=1.0)[0]
    assert not chunk_gdn2_fwd_wy_verifier(k=x, v=x, b=x, w_gate=x, A=A, q=x, gk=None)[0]
    assert not chunk_gdn2_fwd_wy_verifier(k=x, v=x, b=x, w_gate=x, A=torch.empty(1, 64, 2, 32), q=x, gk=x)[0]
    assert not chunk_gdn2_bwd_wy_dqkg_verifier(
        q=x, k=x, v=x, v_new=x, g=x, b=x, w_gate=x, A=A, h=x, do=x, dh=x, dv=x, chunk_size=32,
    )[0]
    assert not chunk_gdn2_bwd_intra_verifier(
        q=x, k=x, g=x, b=x, dAqk=A, dAkk=A, dq=x, dk=x, db=x, dg=x, chunk_size=32,
    )[0]
    assert not fused_recurrent_gdn2_fwd_verifier(q=x, k=x, v=x, g=x, b=x, w=x)[0]

    if IS_NPU:
        calls = []
        for entry in (
            chunk_gate_cumsum_fwd,
            chunk_gate_cumsum_bwd,
            fused_recurrent_gdn2_fwd,
            chunk_gdn2_fwd_intra,
            chunk_gdn2_fwd_wy,
            chunk_gdn2_bwd_wy_dqkg,
            chunk_gdn2_bwd_intra,
        ):
            backend = backends._function_registries[inspect.unwrap(entry)]._backends['triton_ascend']
            op_name = entry.__name__
            fn = backend.implementation
            monkeypatch.setattr(backend, 'implementation', lambda *a, fn=fn,
                                n=op_name, **kw: (calls.append(n), fn(*a, **kw))[1])

        B, T, H, D = 2, 128, 2, 64
        q = torch.rand(B, T, H, D, device=device, requires_grad=True)
        k = torch.rand(B, T, H, D, device=device, requires_grad=True)
        v = torch.rand(B, T, H, D, device=device, requires_grad=True)
        g = torch.randn(B, T, H, D, device=device, requires_grad=True)
        b = torch.rand(B, T, H, D, device=device, requires_grad=True)
        w = torch.rand(B, T, H, D, device=device, requires_grad=True)
        h0 = torch.randn(B, H, D, D, device=device, requires_grad=True)
        A_log = torch.randn(H, device=device, requires_grad=True)
        dt_bias = torch.randn(H * D, device=device, requires_grad=True)
        o, ht = chunk_gdn2(
            q=q,
            k=k,
            v=v,
            g=g,
            b=b,
            w=w,
            scale=1.0,
            initial_state=h0,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            safe_gate=True,
            lower_bound=-5.0,
            A_log=A_log,
            dt_bias=dt_bias,
        )
        ((o * torch.randn_like(o)).sum() + (ht * torch.randn_like(ht)).sum()).backward()
        assert {
            'chunk_gate_cumsum_fwd',
            'chunk_gdn2_fwd_intra',
            'chunk_gdn2_fwd_wy',
            'chunk_gdn2_bwd_wy_dqkg',
            'chunk_gate_cumsum_bwd',
        } <= set(calls)
        assert ('chunk_gdn2_bwd_intra' in calls) == (not is_ascend_950)


@pytest.mark.skipif(not IS_NPU, reason='Ascend dispatch and launch splitting require NPU')
@pytest.mark.skipif(backends._DISPATCH_DISABLED, reason='Backend dispatch was disabled before import')
@pytest.mark.parametrize(
    ('varlen', 'aligned', 'K', 'disable_recompute'),
    [
        (False, False, 48, False),
        (False, False, 48, True),
        (True, False, 48, False),
        (True, False, 48, True),
        (False, True, 96, False),
        (False, True, 192, True),
        (False, True, 128, False),
        (False, True, 128, True),
        (True, False, 128, False),
        (True, False, 128, True),
        (False, True, 256, False),
        (False, True, 256, True),
    ],
    ids=[
        'dense-K48-recompute',
        'dense-K48-saved-forward',
        'varlen-K48-recompute',
        'varlen-K48-saved-forward',
        'aligned-K96-narrow-slabs',
        'aligned-K192-wide-slabs',
        'aligned-K128-recompute',
        'aligned-K128-saved-forward',
        'varlen-K128-recompute',
        'varlen-K128-saved-forward',
        'aligned-K256-recompute',
        'aligned-K256-saved-forward',
    ],
)
def test_chunk_npu_launch_splits(varlen, aligned, K, disable_recompute, monkeypatch):
    """Split launches retain reference numerics and select each Ascend intra/WY stage."""
    monkeypatch.setattr(testing, 'FLA_CI_ENV', False)
    from fla.ops.gdn2.backends.triton_ascend import chunk_bwd_intra, chunk_fwd_intra
    from fla.ops.gdn2.chunk_bwd_intra import chunk_gdn2_bwd_intra, chunk_gdn2_bwd_kernel_intra
    from fla.ops.gdn2.chunk_bwd_wy import chunk_gdn2_bwd_wy_dqkg
    from fla.ops.gdn2.chunk_fwd_intra import chunk_gdn2_fwd_intra
    from fla.ops.gdn2.chunk_fwd_wy import chunk_gdn2_fwd_wy
    from fla.utils import get_device_arch
    from fla.utils.ascend_ub_manager import get_ub_manager

    # exercise multiple launches and packed sequence boundaries with a small reference workload.
    monkeypatch.setattr(chunk_fwd_intra, 'LAUNCH_BLOCK_BUDGET', 4)
    fwd = backends._function_registries[inspect.unwrap(chunk_gdn2_fwd_intra)]._backends['triton_ascend']
    bwd = backends._function_registries[inspect.unwrap(chunk_gdn2_bwd_wy_dqkg)]._backends['triton_ascend']
    intra = backends._function_registries[inspect.unwrap(chunk_gdn2_bwd_intra)]._backends['triton_ascend']
    wy = backends._function_registries[inspect.unwrap(chunk_gdn2_fwd_wy)]._backends['triton_ascend']
    wy_spy = Mock(wraps=wy.implementation)
    monkeypatch.setattr(wy, 'implementation', wy_spy)
    inter_kernel = chunk_fwd_intra.chunk_gdn2_fwd_kernel_inter_products_npu
    inter_spy = Mock(wraps=inter_kernel.run)
    monkeypatch.setattr(inter_kernel, 'run', inter_spy)
    fwd_spy = Mock(wraps=fwd.implementation)
    bwd_spy = Mock(wraps=bwd.implementation)
    intra_spy = Mock(wraps=intra.implementation)
    monkeypatch.setattr(fwd, 'implementation', fwd_spy)
    monkeypatch.setattr(bwd, 'implementation', bwd_spy)
    monkeypatch.setattr(intra, 'implementation', intra_spy)
    kernel = chunk_gdn2_bwd_kernel_intra if is_ascend_950 else chunk_bwd_intra.chunk_gdn2_bwd_kernel_intra_npu.fn
    kernel_spy = Mock(wraps=kernel.run)
    monkeypatch.setattr(kernel, 'run', kernel_spy)
    if varlen:
        test_chunk_varlen(
            H=2,
            K=K,
            V=32,
            mask_p=0.0,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=False,
            safe_gate=False,
            lower_bound=None,
            disable_recompute=disable_recompute,
            state_v_first=False,
            cu_seqlens=[0, 15, 100, 257],
            dtype=torch.float16,
            monkeypatch=monkeypatch,
        )
    else:
        test_chunk(
            B=2,
            T=256 if aligned else 257,
            H=2,
            K=K,
            V=32,
            scale=1.0,
            gate_logit_normalizer=1.0,
            mask_p=0.0,
            has_initial_state=True,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=False,
            safe_gate=False,
            lower_bound=None,
            disable_recompute=disable_recompute,
            state_v_first=False,
            has_A_log=False,
            has_dt_bias=False,
            dtype=torch.float16,
        )
    fwd_spy.assert_called_once()
    bwd_spy.assert_called_once()
    assert intra_spy.call_count == int(not is_ascend_950)
    kernel_spy.assert_called_once()
    if not is_ascend_950:
        assert kernel_spy.call_args.kwargs['IS_ALIGNED'] is aligned
    if get_ub_manager().ub_capacity_bytes >= 192 * 1024:
        wide = aligned and K % 64 == 0 and get_device_arch().lower().startswith(('ascend910b', 'ascend910_93'))
        assert kernel_spy.call_args.kwargs['BK'] == (64 if wide else 32)
    assert [call.kwargs['q'] is None for call in wy_spy.call_args_list] == (
        [False] if disable_recompute else [True, False]
    )
    assert inter_spy.call_count > 0
    expected_inter_bk = K if aligned and K in (128, 256) and not is_ascend_950 else 64
    assert {call.kwargs['BK'] for call in inter_spy.call_args_list} == {expected_inter_bk}


@pytest.mark.skipif(not IS_NPU, reason='Ascend intra backward routing')
@pytest.mark.skipif(backends._DISPATCH_DISABLED, reason='Backend dispatch was disabled before import')
def test_chunk_bwd_intra_npu_saved_state(monkeypatch):
    """Saved forward intermediates still dispatch intra backward for ragged BF16 training."""
    from fla.ops.gdn2.chunk_bwd_intra import chunk_gdn2_bwd_intra

    monkeypatch.setattr(testing, 'FLA_CI_ENV', False)
    candidate = backends._function_registries[inspect.unwrap(chunk_gdn2_bwd_intra)]._backends['triton_ascend']
    spy = Mock(wraps=candidate.implementation)
    monkeypatch.setattr(candidate, 'implementation', spy)
    test_chunk_varlen(
        H=1,
        K=32,
        V=48,
        mask_p=0.0,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=False,
        safe_gate=False,
        lower_bound=None,
        disable_recompute=True,
        state_v_first=True,
        cu_seqlens=[0, 15, 80],
        dtype=torch.bfloat16,
        monkeypatch=monkeypatch,
    )
    assert spy.call_count == int(not is_ascend_950)


@pytest.mark.skipif(not IS_NPU, reason='Ascend packed WY layout selection')
@pytest.mark.skipif(backends._DISPATCH_DISABLED, reason='Backend dispatch was disabled before import')
@pytest.mark.parametrize(
    ('K', 'V', 'dtype', 'state_v_first', 'disable_recompute'),
    [
        (48, 32, torch.float16, False, False), (32, 48, torch.bfloat16, True, True),
        (256, 256, torch.float16, False, True), (256, 256, torch.bfloat16, False, False),
        (256, 256, torch.float32, False, False),
    ],
)
def test_chunk_bwd_wy_npu_packed_layout(K, V, dtype, state_v_first, disable_recompute, monkeypatch):
    """Small packed WY batches select their input layout and retain reference gradients."""
    from fla.ops.gdn2.backends.triton_ascend import chunk_bwd_wy

    kernel = chunk_bwd_wy.chunk_gdn2_bwd_kernel_wy_v_part_npu
    spy = Mock(wraps=kernel.run)
    layout_spy = Mock(wraps=chunk_bwd_wy.prepare_time_contiguous_input)
    monkeypatch.setattr(kernel, 'run', spy)
    monkeypatch.setattr(chunk_bwd_wy, 'prepare_time_contiguous_input', layout_spy)
    test_chunk_varlen(
        H=2,
        K=K,
        V=V,
        mask_p=0.0,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=False,
        safe_gate=False,
        lower_bound=None,
        disable_recompute=disable_recompute,
        state_v_first=state_v_first,
        cu_seqlens=[0, 15, 80, 145],
        dtype=dtype,
        monkeypatch=monkeypatch,
    )
    assert layout_spy.call_count == 7
    modes = {call.kwargs['transpose'] for call in layout_spy.call_args_list}
    assert len(modes) == 1
    spy.assert_called_once()
    assert spy.call_args.kwargs['T_CONTIG'] is modes.pop()


@pytest.mark.skipif(not IS_NPU, reason='Ascend packed WY layout boundary')
@pytest.mark.skipif(backends._DISPATCH_DISABLED, reason='Backend dispatch was disabled before import')
@pytest.mark.parametrize(
    ('above_wave', 'V'),
    [(False, 32), (True, 32), (False, 512), (True, 512)],
    ids=['below-V32', 'above-V32', 'below-V512', 'above-V512'],
)
def test_chunk_bwd_wy_npu_packed_wave_boundary(above_wave, V, monkeypatch):
    """Both sides of one vector-core wave preserve reference gradients."""
    from fla.ops.gdn2.backends.triton_ascend import chunk_bwd_wy

    tiles = triton.cdiv(V, chunk_bwd_wy.get_bwd_tile(V, 32))
    H = max(1, chunk_bwd_wy.get_npu_properties()['num_vectorcore'] // (5 * tiles)) + int(above_wave)
    kernel = chunk_bwd_wy.chunk_gdn2_bwd_kernel_wy_v_part_npu
    spy = Mock(wraps=kernel.run)
    monkeypatch.setattr(kernel, 'run', spy)
    test_chunk_varlen(
        H=H,
        K=32,
        V=V,
        mask_p=0.0,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=False,
        safe_gate=False,
        lower_bound=None,
        disable_recompute=False,
        state_v_first=False,
        cu_seqlens=[0, 15, 80, 145],
        dtype=torch.bfloat16,
        monkeypatch=monkeypatch,
    )
    spy.assert_called_once()
    assert spy.call_args.kwargs['T_CONTIG'] is (H > 1 and (is_ascend_950 or above_wave))


@pytest.mark.parametrize(
    ('K', 'dtype', 'chunk_size', 'on_npu', 'ub_kib', 'expected'),
    [
        (48, torch.float16, 64, True, 192, True),
        (256, torch.bfloat16, 64, True, 192, True),
        (32, torch.float32, 64, True, 96, True),
        (256, torch.float32, 64, True, 96, True),
        (256, torch.float32, 64, True, 95, False),
        (257, torch.float32, 64, True, 192, False),
        (0, torch.float32, 64, True, 192, False),
        (32, torch.int32, 64, True, 192, False),
        (32, torch.float32, 32, True, 192, False),
        (32, torch.float32, 64, False, 192, False),
    ],
)
def test_chunk_bwd_intra_npu_verifier(K, dtype, chunk_size, on_npu, ub_kib, expected, monkeypatch):
    """Check device, dtype, chunk and K/UB boundaries without an accelerator."""
    from fla.ops.gdn2.backends.triton_ascend import chunk_bwd_intra
    from fla.ops.gdn2.backends.triton_ascend.chunk_bwd_intra import (
        _get_bwd_bk,
        chunk_gdn2_bwd_intra_npu,
        chunk_gdn2_bwd_intra_verifier,
    )
    from fla.utils import ascend_ub_manager

    monkeypatch.setattr(ascend_ub_manager, '_ub_manager', ascend_ub_manager.UBManager(ub_kib * 1024 * 8))
    tensor_device = SimpleNamespace(type='npu' if on_npu else 'cpu', index=0)
    x = SimpleNamespace(shape=(1, 65, 2, K), ndim=4, dtype=dtype, device=tensor_device)
    a = SimpleNamespace(shape=(1, 65, 2, 64), ndim=4, dtype=dtype, device=tensor_device)
    kwargs = dict.fromkeys(('q', 'k', 'g', 'b', 'dq', 'dk', 'db', 'dg'), x)
    kwargs.update(dAqk=a, dAkk=a, chunk_size=chunk_size, safe_gate=True, lower_bound=-2.0)
    monkeypatch.setattr(chunk_bwd_intra, 'is_ascend_950', False)
    accepted, reason = chunk_gdn2_bwd_intra_verifier(**kwargs)
    assert accepted == expected
    assert (reason is None) == expected
    if expected:
        inspect.signature(chunk_gdn2_bwd_intra_npu).bind(**kwargs)
        assert _get_bwd_bk(K) == (16 if ub_kib == 96 else 32)
        monkeypatch.setattr(chunk_bwd_intra, 'is_ascend_950', True)
        assert not chunk_gdn2_bwd_intra_verifier(**kwargs)[0]


@pytest.mark.parametrize(
    ('case', 'reason'),
    [
        ('q_shape', 'matching rank-4'),
        ('score_shape', 'shaped [B, T, H, 64]'),
        ('mixed_device', 'same NPU device'),
        ('packed_batch', 'batch size 1'),
        ('sequence_rank', 'rank-1 cu_seqlens'),
        ('index_shape', 'shaped [NT, 2]'),
        ('index_dtype', 'int32 or int64'),
    ],
)
def test_chunk_bwd_intra_npu_verifier_metadata(case, reason):
    """Reject malformed leaf metadata before the NPU launch."""
    from fla.ops.gdn2.backends.triton_ascend.chunk_bwd_intra import chunk_gdn2_bwd_intra_verifier

    npu = SimpleNamespace(type='npu', index=0)
    batch = 2 if case == 'packed_batch' else 1
    shapes = dict.fromkeys(('q', 'k', 'g', 'b', 'dq', 'dk', 'db', 'dg'), (batch, 65, 2, 32))
    shapes.update(dAqk=(batch, 65, 2, 64), dAkk=(batch, 65, 2, 64))
    inputs = {
        name: SimpleNamespace(shape=shape, ndim=4, dtype=torch.float32, device=npu) for name, shape in shapes.items()
    }
    inputs['cu_seqlens'] = SimpleNamespace(shape=(3,), ndim=1, dtype=torch.int64, device=npu)
    inputs['chunk_indices'] = SimpleNamespace(shape=(4, 2), ndim=2, dtype=torch.int64, device=npu)
    if case == 'q_shape':
        inputs['q'].shape = (batch, 65, 2, 31)
    elif case == 'score_shape':
        inputs['dAkk'].shape = (batch, 65, 2, 63)
    elif case == 'mixed_device':
        inputs['dq'].device = SimpleNamespace(type='npu', index=1)
    elif case == 'sequence_rank':
        inputs['cu_seqlens'].ndim = 2
    elif case == 'index_shape':
        inputs['chunk_indices'].shape = (4, 3)
    elif case == 'index_dtype':
        inputs['chunk_indices'].dtype = torch.float32
    accepted, actual_reason = chunk_gdn2_bwd_intra_verifier(**inputs)
    assert not accepted
    assert reason in actual_reason


@pytest.mark.parametrize(
    ('ub_kib', 'K', 'expected'),
    [(64, 256, 64), (96, 128, 128), (192, 32, 32), (192, 48, 64), (192, 128, 128), (192, 256, 256)],
)
def test_chunk_fwd_inter_npu_tile(ub_kib, K, expected, monkeypatch):
    """Channel tiles respect both the device budget and the supported K range."""
    from fla.ops.gdn2.backends.triton_ascend.chunk_fwd_intra import get_inter_bk
    from fla.utils import ascend_ub_manager

    monkeypatch.setattr(ascend_ub_manager, '_ub_manager', ascend_ub_manager.UBManager(ub_kib * 1024 * 8))
    if is_ascend_950:
        expected = min(expected, 32 if ub_kib == 64 else 64)
    assert get_inter_bk(K) == expected
