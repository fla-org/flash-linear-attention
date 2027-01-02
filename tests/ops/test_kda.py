# Copyright (c) 2023-2027, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import inspect
import math
import os
from contextlib import nullcontext

import pytest
import torch
import torch.nn.functional as F
import triton

from fla import backends
from fla.ops.cp import FLACPContext
from fla.ops.kda import (
    chunk_kda,
    fused_kda_gate,
    fused_recurrent_kda,
    naive_chunk_kda,
    naive_kda_gate,
    naive_kda_lowerbound_gate,
    naive_recurrent_kda,
)
from fla.ops.kda.backends.flash_kda import FlashKDABackend
from fla.ops.kda.chunk import ChunkKDAFunction
from fla.ops.kda.chunk_bwd_intra import chunk_kda_bwd_intra
from fla.ops.kda.fused_recurrent import fused_recurrent_kda_fwd
from fla.ops.utils.cache import FLA_CACHE_MODE
from fla.utils import IS_AMD, IS_INTEL_ALCHEMIST, IS_NPU, IS_NVIDIA, assert_close, device, testing

SKIP_FLASH_KDA = pytest.mark.skipif(
    device == 'cpu' or not FlashKDABackend.is_available() or os.environ.get('FLA_DISABLE_BACKEND_DISPATCH') == '1',
    reason='FlashKDA tests require GPU, the flash_kda package, and backend dispatch',
)

FLASH_KDA_REQUIRED_KWARGS = dict(
    use_qk_l2norm_in_kernel=True,
    use_gate_in_kernel=True,
    use_beta_sigmoid_in_kernel=True,
    safe_gate=True,
    lower_bound=-5.0,
    state_v_first=True,
)
FLASH_KDA_RTOL = 0.006


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'K', 'V', 'scale', 'gate_logit_normalizer', 'chunk_size', 'dtype'),
    [
        pytest.param(
            *test,
            id='B{}-T{}-H{}-HV{}-K{}-V{}-scale{}-gate_logit_normalizer{}-chunk_size{}-{}'.format(*test),
        )
        for test in [
            (1, 64, 1, 1, 64, 64, 1, 1, 64, torch.float32),
            (2, 160, 3, 3, 60, 100, 1, 1, 32, torch.float32),
            (4, 1024, 4, 4, 128, 128, 0.1, 10, 64, torch.float32),
            (2, 512, 2, 4, 60, 60, 1, 1, 64, torch.float32),
        ]
    ],
)
def test_naive_chunk(
    B: int,
    T: int,
    H: int,
    HV: int,
    K: int,
    V: int,
    scale: float,
    gate_logit_normalizer: float,
    chunk_size: int,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    if IS_INTEL_ALCHEMIST and max(K, V) > 128:
        pytest.skip(reason='chunk_kda is not supported on Alchemist for head dimension > 128')

    q = F.normalize(torch.rand(B, T, H, K, dtype=dtype, device=device), p=2, dim=-1)
    k = F.normalize(torch.rand(B, T, H, K, dtype=dtype, device=device), p=2, dim=-1)
    v = torch.rand(B, T, HV, V, dtype=dtype, device=device)
    g = F.logsigmoid(torch.randn(B, T, HV, K, dtype=torch.float32, device=device)) / gate_logit_normalizer
    beta = torch.randn(B, T, HV, dtype=dtype, device=device).sigmoid()
    h0 = torch.randn(B, HV, K, V, dtype=torch.float32, device=device)

    ref, ref_ht = naive_recurrent_kda(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=h0,
        output_final_state=True,
    )
    tri, tri_ht = naive_chunk_kda(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=h0,
        output_final_state=True,
        chunk_size=chunk_size,
    )
    assert_close('o', ref, tri, 0.005)
    assert_close('ht', ref_ht, tri_ht, 0.005)


def test_naive_chunk_strong_decay_backward():
    torch.manual_seed(42)
    q, k = (F.normalize(torch.randn(1, 64, 1, 16, device=device), dim=-1) for _ in range(2))
    v = torch.randn_like(q)
    g = torch.full_like(q, -2.0)
    beta = torch.rand(1, 64, 1, device=device)
    h0 = torch.randn(1, 1, 16, 16, device=device)
    inputs = tuple(t.requires_grad_() for t in (q, k, v, g, beta, h0))
    grads = (torch.randn_like(v), torch.randn_like(h0))

    ref = naive_recurrent_kda(q, k, v, g, beta, initial_state=h0, output_final_state=True)
    out = naive_chunk_kda(q, k, v, g, beta, initial_state=h0, output_final_state=True)
    ref_grads = torch.autograd.grad(ref, inputs, grads)
    out_grads = torch.autograd.grad(out, inputs, grads)
    names = ('o', 'ht', 'dq', 'dk', 'dv', 'dg', 'db', 'dh0')
    for name, expected, actual in zip(names, (*ref, *ref_grads), (*out, *out_grads)):
        assert_close(name, expected, actual, 0.005)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'has_A_log', 'has_dt_bias', 'lower_bound', 'gate_scale', 'grad_scale', 'dtype'),
    [
        pytest.param(
            *test,
            id='B{}-T{}-H{}-D{}-has_A_log{}-has_dt_bias{}-lower_bound{}-gate_scale{}-grad_scale{}-{}'.format(*test),
        )
        for test in [
            (1, 1, 2, 12, True, False, -5.0, 10.0, 1.0, torch.float32),
            (2, 64, 4, 32, True, False, -5.0, 10.0, 1.0, torch.bfloat16),
            (1, 33, 2, 16, True, True, None, 10.0, 1.0, torch.float32),
            (4, 128, 8, 64, True, True, None, 10.0, 1e-8, torch.bfloat16),
            (4, 128, 8, 128, False, True, -5.0, 10.0, 1e-8, torch.bfloat16),
            # saturated raw gate inputs across both lower-bounded sigmoid and unbounded softplus
            (2, 64, 4, 64, True, True, -5.0, 50.0, 1.0, torch.bfloat16),
            (2, 64, 4, 64, True, True, None, 50.0, 1.0, torch.float32),
        ]
    ],
)
def test_gate(
    B: int,
    T: int,
    H: int,
    D: int,
    has_A_log: bool,
    has_dt_bias: bool,
    lower_bound: float | None,
    gate_scale: float,
    grad_scale: float,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    g = (torch.randn(B, T, H, D, dtype=dtype, device=device) * gate_scale).requires_grad_(True)
    A_log = (
        torch.log(torch.empty(1, 1, H, 1, dtype=torch.float32, device=device).uniform_(1, 16)).requires_grad_(True)
        if has_A_log
        else None
    )
    dt_bias = torch.randn(H * D, dtype=torch.float32, device=device, requires_grad=True) if has_dt_bias else None
    do = torch.randn(B, T, H, D, dtype=torch.float32, device=device) * grad_scale

    if lower_bound is not None:
        ref = naive_kda_lowerbound_gate(g=g, A_log=A_log, dt_bias=dt_bias, lower_bound=lower_bound)
    else:
        ref = naive_kda_gate(g=g, A_log=A_log, dt_bias=dt_bias)
    tri = fused_kda_gate(g=g, A_log=A_log, dt_bias=dt_bias, lower_bound=lower_bound)

    inputs = [t for t in (g, A_log, dt_bias) if t is not None]
    ref_grads = torch.autograd.grad((ref * do).sum(), inputs)
    tri_grads = torch.autograd.grad((tri * do).sum(), inputs)

    assert torch.isfinite(tri).all()
    assert all(torch.isfinite(grad).all() for grad in tri_grads)
    assert_close('o', ref, tri, 1e-4)
    assert_close('dg', ref_grads[0], tri_grads[0], 1e-4)
    idx = 1
    if has_A_log:
        assert_close('dA', ref_grads[idx], tri_grads[idx], 1e-4)
        idx += 1
    if has_dt_bias:
        assert_close('dbias', ref_grads[idx] / grad_scale, tri_grads[idx] / grad_scale, 1e-4)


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
        'use_beta_sigmoid_in_kernel',
        'allow_neg_eigval',
        'lower_bound',
        'state_v_first',
        'dtype',
    ),
    [
        pytest.param(
            *test,
            id=(
                'B{}-T{}-H{}-HV{}-K{}-V{}-has_A_log{}-has_dt_bias{}-scale{}-has_initial_state{}'
                '-output_final_state{}-use_qk_l2norm{}-use_gate{}-use_beta_sigmoid{}'
                '-allow_neg_eigval{}-lower_bound{}-state_v_first{}-{}'
            ).format(*test),
        )
        for test in [
            (1, 64, 1, 1, 64, 64, False, False, 1.0, True, True, False, False, False, False, None, True, torch.float32),
            # single-step decode with grouped value heads and omitted initial/final state
            (16, 1, 2, 8, 128, 128, True, True, 0.1, False, False, True, True, True, False, -5.0, False, torch.bfloat16),
            (2, 512, 3, 3, 60, 100, False, False, 1.0, True, True, False, False, False, False, None, True, torch.float32),
            (3, 1000, 4, 4, 100, 100, False, False, 0.1, True, True, True, False, False, False, None, False, torch.float32),
            (2, 63, 2, 4, 64, 64, False, True, 1.0, False, True, True, True, False, False, -5.0, False, torch.bfloat16),
            (2, 256, 4, 4, 64, 64, False, False, 0.1, True, True, False, False, True, True, None, False, torch.float32),
            (2, 128, 2, 4, 64, 128, False, False, 0.5, True, False, True, True, True, False, -5.0, True, torch.bfloat16),
            # non-power-of-2 head dim exercises masked tail loads against poisoned trailing storage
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
    use_beta_sigmoid_in_kernel: bool,
    allow_neg_eigval: bool,
    lower_bound: float | None,
    state_v_first: bool,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    if IS_INTEL_ALCHEMIST and max(K, V) > 128:
        pytest.skip(reason='fused_recurrent_kda is not supported on Alchemist for head dimension > 128')

    q = torch.rand(B, T, H, K, dtype=dtype, device=device)
    k = torch.rand(B, T, H, K, dtype=dtype, device=device)
    v = torch.rand(B, T, HV, V, dtype=dtype, device=device)
    g = torch.randn(B, T, HV, K, dtype=torch.float32, device=device)
    A_log = (
        torch.log(torch.empty(HV, dtype=torch.float32, device=device).uniform_(1, 16))
        if use_gate_in_kernel and has_A_log
        else None
    )
    dt_bias = torch.randn(HV * K, dtype=torch.float32, device=device) if use_gate_in_kernel and has_dt_bias else None
    if use_gate_in_kernel:
        if lower_bound is not None:
            g_ref = naive_kda_lowerbound_gate(g=g, A_log=A_log, dt_bias=dt_bias, lower_bound=lower_bound)
        else:
            g_ref = naive_kda_gate(g=g, A_log=A_log, dt_bias=dt_bias)
    else:
        g = F.logsigmoid(g)
        g_ref = g

    beta_raw = torch.randn(B, T, HV, dtype=dtype, device=device)
    if use_beta_sigmoid_in_kernel:
        beta_ref = beta_raw.float().sigmoid() * (2 if allow_neg_eigval else 1)
        beta_tri = beta_raw
    else:
        beta_ref = beta_raw.float().sigmoid().to(dtype) * (2 if allow_neg_eigval else 1)
        beta_tri = beta_ref
    h0 = torch.randn(B, HV, K, V, dtype=torch.float32, device=device) if has_initial_state else None

    g_tri = g.clone()
    if not use_gate_in_kernel and triton.next_power_of_2(K) != K:
        buf = torch.full((g.numel() + triton.next_power_of_2(K),), 1e30, dtype=torch.float32, device=device)
        g_tri = buf[:g.numel()].view_as(g).copy_(g)

    qn = F.normalize(q.float(), p=2, dim=-1)
    kn = F.normalize(k.float(), p=2, dim=-1)
    if not use_qk_l2norm_in_kernel:
        qn, kn = qn.to(dtype), kn.to(dtype)

    ref, ref_ht = naive_recurrent_kda(
        q=qn,
        k=kn,
        v=v,
        g=g_ref,
        beta=beta_ref,
        scale=scale,
        initial_state=h0.clone() if h0 is not None else None,
        output_final_state=output_final_state,
    )
    tri_h0 = (h0.transpose(-1, -2).contiguous() if state_v_first else h0.clone()) if h0 is not None else None
    tri, tri_ht = fused_recurrent_kda(
        q=q if use_qk_l2norm_in_kernel else qn,
        k=k if use_qk_l2norm_in_kernel else kn,
        v=v,
        g=g_tri,
        beta=beta_tri,
        A_log=A_log,
        dt_bias=dt_bias,
        scale=scale,
        initial_state=tri_h0,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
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


@pytest.mark.parametrize('dt_bias_shape', ['HV', 'H', 'HV*K+1'])
def test_fused_recurrent_dt_bias_shape(dt_bias_shape: str):
    torch.manual_seed(42)
    B, T, H, HV, K, V = 2, 16, 2, 4, 64, 32
    q = F.normalize(torch.randn(B, T, H, K, dtype=torch.float32, device=device), dim=-1)
    k = F.normalize(torch.randn(B, T, H, K, dtype=torch.float32, device=device), dim=-1)
    v = torch.randn(B, T, HV, V, dtype=torch.float32, device=device)
    g = torch.randn(B, T, HV, K, dtype=torch.float32, device=device)
    beta = torch.rand(B, T, HV, dtype=torch.float32, device=device)
    A_log = torch.log(torch.empty(HV, dtype=torch.float32, device=device).uniform_(1, 16))
    numel = {'HV': HV, 'H': H, 'HV*K+1': HV * K + 1}[dt_bias_shape]
    # sizes other than [HV * K] are rejected
    with pytest.raises(ValueError, match=r'`dt_bias` is expected to have shape `\[HV \* K\]`'):
        fused_recurrent_kda(
            q=q, k=k, v=v, g=g, beta=beta, A_log=A_log,
            dt_bias=torch.randn(numel, dtype=torch.float32, device=device), use_gate_in_kernel=True,
        )

    dt_bias = torch.randn(HV * K, dtype=torch.float32, device=device)
    ref, _ = naive_recurrent_kda(q=q, k=k, v=v, g=naive_kda_gate(g=g, A_log=A_log, dt_bias=dt_bias), beta=beta)
    tri, _ = fused_recurrent_kda(q=q, k=k, v=v, g=g, beta=beta, A_log=A_log, dt_bias=dt_bias, use_gate_in_kernel=True)
    assert_close('o', ref, tri, 0.005)


@pytest.mark.smoke
@pytest.mark.parametrize(
    ('H', 'HV', 'K', 'V', 'inplace_final_state', 'state_v_first', 'cu_seqlens', 'has_out', 'dtype'),
    [
        pytest.param(
            *test,
            id='H{}-HV{}-K{}-V{}-inplace_final_state{}-state_v_first{}-cu_seqlens{}-has_out{}-{}'.format(*test),
        )
        for test in [
            (2, 4, 60, 160, False, False, [0, 2, 6], False, torch.bfloat16),
            # empty sequences at start, middle, and end preserve their initial states
            (2, 4, 60, 160, False, True, [0, 0, 2, 2, 6, 6], True, torch.bfloat16),
            (2, 4, 100, 64, True, True, [0, 1, 63, 160], True, torch.float32),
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
    q = F.normalize(torch.randn(1, capacity, H, K, device=device), dim=-1).to(dtype)
    k = F.normalize(torch.randn(1, capacity, H, K, device=device), dim=-1).to(dtype)
    v = torch.randn(1, capacity, HV, V, device=device, dtype=dtype)
    g = F.logsigmoid(torch.randn(1, capacity, HV, K, device=device))
    beta = torch.rand(1, capacity, HV, device=device, dtype=dtype)
    h0 = torch.randn(N, HV, K, V, device=device, dtype=torch.float32)

    expected_output = torch.full_like(v, -3.0 if has_out else 0.0)
    expected_states = []
    for i, (bos, eos) in enumerate(zip(cu_seqlens[:-1], cu_seqlens[1:])):
        if bos == eos:
            expected_states.append(h0[i:i + 1].clone())
            continue
        o_i, ht_i = naive_recurrent_kda(
            q=q[:, bos:eos],
            k=k[:, bos:eos],
            v=v[:, bos:eos],
            g=g[:, bos:eos],
            beta=beta[:, bos:eos],
            initial_state=h0[i:i + 1],
            output_final_state=True,
        )
        expected_output[:, bos:eos] = o_i
        expected_states.append(ht_i)

    out = torch.full_like(v, -3.0) if has_out else None
    state_pool = h0.transpose(-1, -2).contiguous() if state_v_first else h0.clone()
    cu_seqlens_t = torch.tensor(cu_seqlens, device=device, dtype=torch.int32)
    output, state = fused_recurrent_kda_fwd(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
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
    ('state_v_first', 'packed', 'index_stride', 'accepted_tokens', 'state_output', 'use_gate_in_kernel'),
    [
        pytest.param(False, True, 1, 1, 'inplace', True, id='paged-single-step-gate'),
        pytest.param(True, True, 2, 2, 'inplace', False, id='packed-vfirst-strided-inplace'),
        pytest.param(True, False, 1, 1, 'separate', False, id='dense-vfirst-token-states'),
        pytest.param(True, True, 1, 1, 'none', False, id='packed-vfirst-no-state'),
    ],
)
@pytest.mark.skipif(not (IS_NVIDIA or IS_NPU), reason='Indexed KDA requires CUDA or NPU')
def test_fused_recurrent_indexed_state(
    monkeypatch,
    state_v_first: bool,
    packed: bool,
    index_stride: int,
    accepted_tokens: int,
    state_output: str,
    use_gate_in_kernel: bool,
):
    """Verify paged/speculative-decoding state indexing (inplace, separate per-token states, and no-state)."""
    monkeypatch.setattr('fla.utils.testing.FLA_CI_ENV', False)
    torch.manual_seed(42)
    H, HV, K, V = 2, 4, 32, 32 if use_gate_in_kernel else 24
    lengths = [1, 1, 1, 1] if use_gate_in_kernel else ([2, 4] if packed else [3, 3])
    N, T = len(lengths), sum(lengths)

    q = F.normalize(torch.randn(1, T, H, K, device=device), dim=-1)
    k = F.normalize(torch.randn(1, T, H, K, device=device), dim=-1)
    v = torch.randn(1, T, HV, V, device=device)
    g = (
        torch.randn(1, T, HV, K, device=device)
        if use_gate_in_kernel
        else F.logsigmoid(torch.randn(1, T, HV, K, device=device))
    )
    A_log = torch.log(torch.empty(HV, dtype=torch.float32, device=device).uniform_(1, 16)) if use_gate_in_kernel else None
    dt_bias = torch.randn(HV * K, dtype=torch.float32, device=device) if use_gate_in_kernel else None
    beta = torch.rand(1, T, HV, device=device)

    original_state = torch.randn(16, HV, K, V, device=device)
    indices = torch.arange(16, dtype=torch.int32, device=device).reshape(N, -1)[:, ::index_stride]
    indices = indices.contiguous() if index_stride == 1 else indices
    untouched = torch.ones(16, dtype=torch.bool, device=device)
    for seq, length in enumerate(lengths):
        untouched[indices[seq, :max(length, accepted_tokens)].long()] = False
    original_state[untouched] = 1e30

    g_ref = naive_kda_gate(g=g, A_log=A_log, dt_bias=dt_bias) if use_gate_in_kernel else g
    expected_pool = original_state.clone()
    expected_outputs, expected_states = [], []
    offset = 0
    for seq, length in enumerate(lengths):
        state = original_state[indices[seq, accepted_tokens - 1].item():][:1].clone()
        for tok in range(length):
            pos = offset + tok
            out_i, state = naive_recurrent_kda(
                q=q[:, pos:pos + 1],
                k=k[:, pos:pos + 1],
                v=v[:, pos:pos + 1],
                g=g_ref[:, pos:pos + 1],
                beta=beta[:, pos:pos + 1],
                initial_state=state,
                output_final_state=True,
            )
            expected_outputs.append(out_i)
            expected_states.append(state.clone())
            expected_pool[indices[seq, tok].item()] = state[0]
        offset += length
    expected_output = torch.cat(expected_outputs, dim=1)
    expected_states = torch.cat(expected_states, dim=0)

    inputs = dict(q=q, k=k, v=v, g=g, beta=beta)
    if packed:
        cu_seqlens = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32, device=device)
    else:
        cu_seqlens = None
        inputs = {name: t.reshape(N, T // N, *t.shape[2:]) for name, t in inputs.items()}

    pool = original_state.transpose(-1, -2).contiguous() if state_v_first else original_state.clone()
    output, states = fused_recurrent_kda_fwd(
        **inputs,
        A_log=A_log,
        dt_bias=dt_bias,
        initial_state=pool,
        output_final_state=state_output == 'separate',
        inplace_final_state=state_output == 'inplace',
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=indices[:, 0].contiguous() if use_gate_in_kernel else indices,
        num_accepted_tokens=(
            None
            if use_gate_in_kernel
            else torch.full((N,), accepted_tokens, dtype=torch.int32, device=device)
        ),
        use_gate_in_kernel=use_gate_in_kernel,
    )
    assert_close('indexed output', expected_output, output.reshape_as(expected_output), 0.002)
    pool_kv = pool.transpose(-1, -2) if state_v_first else pool
    assert torch.equal(original_state[untouched], pool_kv[untouched])
    if state_output == 'inplace':
        assert_close('updated pool', expected_pool[~untouched], pool_kv[~untouched], 0.002)
        last = torch.tensor(lengths, device=device) - 1
        terminal_states = pool_kv[indices[torch.arange(N, device=device), last].long()]
    else:
        assert torch.equal(original_state, pool_kv)
        if state_output == 'none':
            assert states is None
            return
        states_kv = states.transpose(-1, -2) if state_v_first else states
        assert_close('token states', expected_states, states_kv, 0.002)
        terminal_states = states_kv[torch.tensor(lengths, device=device).cumsum(0) - 1]

    next_inputs = {
        name: tensor[:, :N].reshape(N, 1, *tensor.shape[2:])
        for name, tensor in dict(q=q, k=k, v=v, g=g_ref, beta=beta).items()
    }
    ref_terminal = expected_states[torch.tensor(lengths, device=device).cumsum(0) - 1]
    expected_next, expected_final = naive_recurrent_kda(
        **next_inputs,
        initial_state=ref_terminal,
        output_final_state=True,
    )
    next_output, next_state = fused_recurrent_kda_fwd(
        **next_inputs,
        initial_state=terminal_states.contiguous(),
        output_final_state=True,
        inplace_final_state=False,
    )
    assert_close('resumed output', expected_next, next_output, 0.002)
    assert_close('resumed state', expected_final, next_state, 0.002)

    # empty-sequence speculative decoding must leave state untouched and output zeros
    if state_output == 'inplace' and not use_gate_in_kernel:
        empty_q = torch.zeros(1, 1, H, K, device=device)
        empty_state = torch.randn(1, HV, K, K, device=device)
        empty_state_ref = empty_state.clone()
        empty_o, empty_ht = fused_recurrent_kda_fwd(
            q=empty_q,
            k=empty_q,
            v=empty_q,
            g=empty_q,
            beta=torch.zeros(1, 1, HV, device=device),
            initial_state=empty_state,
            output_final_state=False,
            inplace_final_state=True,
            cu_seqlens=torch.tensor([0, 0], dtype=torch.int32, device=device),
            ssm_state_indices=torch.tensor([1 << 30, 0], dtype=torch.int32, device=device)[1:],
            num_accepted_tokens=torch.zeros(1, dtype=torch.int32, device=device),
        )
        assert empty_ht is empty_state
        assert torch.equal(empty_o, torch.zeros_like(empty_o))
        assert torch.equal(empty_state, empty_state_ref)


def test_chunk_invalid_args():
    q = F.normalize(torch.randn(1, 64, 2, 64, dtype=torch.float32, device=device), dim=-1)
    v = torch.randn(1, 64, 2, 64, dtype=torch.float32, device=device)
    g = F.logsigmoid(torch.randn(1, 64, 2, 64, dtype=torch.float32, device=device))
    beta = torch.rand(1, 64, 2, dtype=torch.float32, device=device)
    cu_seqlens = torch.tensor([0, 32, 64], dtype=torch.long, device=device)

    with pytest.raises(ValueError, match=r'`chunk_size` must be either 32 or 64'):
        chunk_kda(q=q, k=q, v=v, g=g, beta=beta, chunk_size=16)
    with pytest.raises(ValueError, match=r'`lower_bound` must be specified'):
        chunk_kda(q=q, k=q, v=v, g=g, beta=beta, use_gate_in_kernel=True, safe_gate=True)
    for bad_lb in (-6.0, 0.0):
        with pytest.raises(ValueError, match=r'`lower_bound` must be in the safe range'):
            chunk_kda(q=q, k=q, v=v, g=g, beta=beta, use_gate_in_kernel=True, safe_gate=True, lower_bound=bad_lb)
    with pytest.raises(ValueError, match=r'`allow_neg_eigval=True` requires `use_beta_sigmoid_in_kernel=True`'):
        chunk_kda(q=q, k=q, v=v, g=g, beta=beta, allow_neg_eigval=True)
    with pytest.raises(ValueError, match=r'batch size is expected to be 1'):
        chunk_kda(
            q=q.expand(2, -1, -1, -1),
            k=q.expand(2, -1, -1, -1),
            v=v.expand(2, -1, -1, -1),
            g=g.expand(2, -1, -1, -1),
            beta=beta.expand(2, -1, -1),
            cu_seqlens=cu_seqlens,
        )
    with pytest.raises(ValueError, match=r'number of initial states is expected to be equal'):
        chunk_kda(
            q=q,
            k=q,
            v=v,
            g=g,
            beta=beta,
            initial_state=torch.zeros(1, 2, 64, 64, dtype=torch.float32, device=device),
            cu_seqlens=cu_seqlens,
        )
    with pytest.raises(ValueError, match=r'Cannot pass both `state_v_first` and the deprecated `transpose_state_layout`'):
        chunk_kda(q=q, k=q, v=v, g=g, beta=beta, state_v_first=True, transpose_state_layout=True)
    with pytest.warns(DeprecationWarning):
        fused_recurrent_kda(q=q, k=q, v=v, g=g, beta=beta, transpose_state_layout=True)
    with pytest.raises(ValueError):
        fused_recurrent_kda(q=q, k=q, v=v, g=g, beta=beta, state_v_first=True, transpose_state_layout=True)
    with pytest.raises(AssertionError, match=r'return_intermediate_states requires gradients to be disabled'):
        chunk_kda(q=q, k=q, v=v, g=g, beta=beta, return_intermediate_states=True)
    with torch.inference_mode(), pytest.raises(
        AssertionError,
        match=r'return_intermediate_states must be used with disable_recompute=False',
    ):
        chunk_kda(q=q, k=q, v=v, g=g, beta=beta, disable_recompute=True, return_intermediate_states=True)
    if IS_NVIDIA or IS_AMD or IS_NPU:
        with pytest.raises(AssertionError, match=r'max_num_seqs \+ 1 entries'):
            chunk_kda(q=q, k=q, v=v, g=g, beta=beta, cu_seqlens=cu_seqlens, use_graph=True, max_num_seqs=3)
    if IS_NPU:
        with pytest.raises(NotImplementedError, match='does not currently support context parallelism'):
            chunk_kda(q=q, k=q, v=v, g=g, beta=beta, cu_seqlens=cu_seqlens, cp_context=FLACPContext(), use_graph=True)
        with pytest.raises(NotImplementedError, match='requires flattened variable-length inputs'):
            chunk_kda(q=q, k=q, v=v, g=g, beta=beta, cu_seqlens=None, use_graph=True, max_num_seqs=2)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'K', 'safe_gate', 'chunk_size'),
    [
        pytest.param(*test, id='B{}-T{}-H{}-K{}-safe_gate{}-chunk_size{}'.format(*test))
        for test in [
            (1, 64, 1, 128, False, 64 if IS_NPU else 16),
            (1, 65, 2, 128, False, 64 if IS_NPU else 16),
            (2, 40, 2, 48, False, 32 if IS_NPU else 16),
            (1, 33, 2, 64, True, 64 if IS_NPU else 16),
            (2, 40, 2, 48, True, 32 if IS_NPU else 16),
        ]
    ],
)
def test_chunk_bwd_intra_strong_decay_dg(B: int, T: int, H: int, K: int, safe_gate: bool, chunk_size: int):
    torch.manual_seed(42)
    BT = chunk_size
    q, k = (F.normalize(torch.randn(B, T, H, K, device=device), dim=-1) for _ in range(2))
    beta = torch.rand(B, T, H, device=device)
    row = torch.arange(T, device=device) % BT
    col = torch.arange(BT, device=device)
    g = (row + 1).float().mul(-5.0 / math.log(2))[None, :, None, None].expand(B, T, H, K).contiguous()
    dAqk = torch.randn(B, T, H, BT, device=device) * (col <= row[:, None])[None, :, None]
    dAkk = torch.randn(B, T, H, BT, device=device) * (col < row[:, None])[None, :, None]

    def run(dAqk):
        return chunk_kda_bwd_intra(
            q=q,
            k=k,
            g=g,
            beta=beta,
            dAqk=dAqk,
            dAkk=dAkk,
            dq=torch.zeros_like(q),
            dk=torch.zeros_like(k),
            db=torch.zeros_like(beta),
            dg=torch.zeros_like(g),
            chunk_size=BT,
            safe_gate=safe_gate,
        )

    if safe_gate:
        diagonal = (col == row[:, None])[None, :, None]
        full_dg = run(dAqk)[3]
        strict_dg = run(dAqk.masked_fill(diagonal, 0))[3]
        assert torch.equal(full_dg, strict_dg)
        dAqk = dAqk * diagonal
        dAkk.zero_()
    tri_dq, tri_dk, tri_db, tri_dg = run(dAqk)

    q64, k64, beta64 = (x.cpu().double().requires_grad_(True) for x in (q, k, beta))
    g64 = (g.cpu().double() * math.log(2)).requires_grad_(True)
    loss = 0
    for start in range(0, T, BT):
        end = min(start + BT, T)
        decay = (g64[:, start:end, None] - g64[:, None, start:end]).exp()
        A_qk = torch.einsum('bihk,bjhk,bijhk->bihj', q64[:, start:end], k64[:, start:end], decay)
        A_kk = torch.einsum('bihk,bjhk,bijhk->bihj', k64[:, start:end], k64[:, start:end], decay)
        loss = loss + (A_qk * dAqk[:, start:end, :, :end - start].cpu().double()).sum()
        loss = loss + (A_kk * beta64[:, start:end, :, None] * dAkk[:, start:end, :, :end - start].cpu().double()).sum()
    refs = torch.autograd.grad(loss, (q64, k64, beta64, g64))
    for name, ref, tri in zip(('dq', 'dk', 'db'), refs, (tri_dq, tri_dk, tri_db)):
        assert_close(name, ref, tri.cpu().double(), 1e-5)
    assert testing.get_err_ratio(refs[3], tri_dg.cpu().double()) < 1e-6


@pytest.mark.parametrize(
    (
        'B',
        'T',
        'H',
        'HV',
        'K',
        'V',
        'scale',
        'gate_logit_normalizer',
        'mask_p',
        'has_initial_state',
        'output_final_state',
        'use_qk_l2norm_in_kernel',
        'use_gate_in_kernel',
        'use_beta_sigmoid_in_kernel',
        'allow_neg_eigval',
        'safe_gate',
        'disable_recompute',
        'has_A_log',
        'has_dt_bias',
        'state_v_first',
        'chunk_size',
        'dtype',
    ),
    [
        pytest.param(
            *test,
            id=(
                'B{}-T{}-H{}-HV{}-K{}-V{}-scale{}-gate_logit_normalizer{}-mask_p{}-has_initial_state{}'
                '-output_final_state{}-use_qk_l2norm{}-use_gate{}-use_beta_sigmoid{}-allow_neg_eigval{}'
                '-safe_gate{}-disable_recompute{}-has_A_log{}-has_dt_bias{}-state_v_first{}-chunk_size{}-{}'
            ).format(*test),
        )
        for test in [
            # single-token, sub-block (T=15 with exact zero-decay mask_p=1.0), and chunk-boundary (T=63, 64, 65) shapes
            (2, 1, 2, 4, 64, 64, 1.0, 1.0, 0.0, True, False, True, True,
             False, False, True, False, True, True, False, 64, torch.bfloat16),
            (2, 64, 2, 4, 128, 64, 0.1, 1.0, 0.0, False, True, True, True,
             False, False, False, False, True, False, True, 64, torch.bfloat16),
            # fused safe_gate + in-kernel l2norm_bwd (HV == H) with non-pow2 K/V < 64 and optional gate args
            (2, 75, 2, 2, 60, 48, 0.1, 1.0, 0.0, True, True, True, True,
             False, False, True, False, False, True, True, 64, torch.bfloat16),
            # non-power-of-2 K != V, gate masking, strong decay (0.05), GVA, chunk_size=32, neg_eigval, and K=V=256
            (2, 1024, 2, 4, 64, 64, 0.1, 1.0, 0.0, True, True, True, True,
             False, False, True, False, True, True, False, 64, torch.bfloat16),
            (2, 1024, 2, 8, 128, 128, 0.1, 1.0, 0.0, True, True, True, True,
             False, False, False, False, True, True, False, 64, torch.bfloat16),
            (2, 160, 2, 4, 64, 64, 0.1, 1.0, 0.0, True, True, False, True,
             False, False, True, True, True, True, False, 32, torch.bfloat16),
            (2, 256, 4, 4, 128, 128, 0.1, 1.0, 0.0, True, True, False, False,
             True, True, True, False, False, False, False, 64, torch.bfloat16),
            (1, 130, 2, 2, 256, 256, 0.1, 1.0, 0.5, True, True, False, False,
             True, False, False, False, False, False, True, 32, torch.bfloat16),
            # fp32 backward with a head dim narrower than 32, at both chunk sizes
            (2, 130, 2, 2, 16, 64, 0.25, 1.0, 0.0, True, True, False, False,
             False, False, False, False, False, False, False, 64, torch.float32),
            (2, 130, 2, 2, 64, 16, 0.125, 1.0, 0.0, True, True, False, False,
             False, False, False, False, False, False, True, 32, torch.float32),
        ]
    ],
)
def test_chunk(
    B: int,
    T: int,
    H: int,
    HV: int,
    K: int,
    V: int,
    scale: float,
    gate_logit_normalizer: float,
    mask_p: float,
    has_initial_state: bool,
    output_final_state: bool,
    use_qk_l2norm_in_kernel: bool,
    use_gate_in_kernel: bool,
    use_beta_sigmoid_in_kernel: bool,
    allow_neg_eigval: bool,
    safe_gate: bool,
    disable_recompute: bool,
    has_A_log: bool,
    has_dt_bias: bool,
    state_v_first: bool,
    chunk_size: int,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    if IS_INTEL_ALCHEMIST and max(K, V) > 128:
        pytest.skip(reason='chunk_kda is not supported on Alchemist for head dimension > 128')

    q = torch.rand(B, T, H, K, dtype=dtype)
    k = torch.rand(B, T, H, K, dtype=dtype)
    v = torch.rand(B, T, HV, V, dtype=dtype)
    g = torch.randn(B, T, HV, K, dtype=dtype if use_gate_in_kernel else torch.float32)
    A_log = torch.randn(HV, dtype=torch.float32) if use_gate_in_kernel and has_A_log else None
    dt_bias = torch.randn(HV * K, dtype=torch.float32) if use_gate_in_kernel and has_dt_bias else None
    if not use_gate_in_kernel:
        g = (F.logsigmoid(g) / gate_logit_normalizer) * (torch.rand_like(g) > mask_p)
    if safe_gate:
        lower_bound = -2.0 if chunk_size == 32 else -5.0
        if not use_gate_in_kernel:
            g = g.clamp(lower_bound, 0.0)
    else:
        lower_bound = None

    beta = torch.randn(B, T, HV, dtype=dtype)
    if not use_beta_sigmoid_in_kernel:
        beta = beta.sigmoid() * (2 if allow_neg_eigval else 1)
    h0 = torch.randn(B, HV, K, V, dtype=torch.float32) if has_initial_state else None

    q, k, v, g, beta = map(lambda x: x.to(device).requires_grad_(True), (q, k, v, g, beta))
    if h0 is not None:
        h0 = h0.to(device).requires_grad_(True)
    if A_log is not None:
        A_log = A_log.to(device).requires_grad_(True)
    if dt_bias is not None:
        dt_bias = dt_bias.to(device).requires_grad_(True)

    do = torch.randn_like(v)
    dht = torch.randn(B, HV, K, V, dtype=torch.float32, device=device) if output_final_state else None

    if use_gate_in_kernel:
        if lower_bound is not None:
            g_ref = naive_kda_lowerbound_gate(g=g, A_log=A_log, dt_bias=dt_bias, lower_bound=lower_bound)
        else:
            g_ref = naive_kda_gate(g=g, A_log=A_log, dt_bias=dt_bias)
    else:
        g_ref = g.clone()
    beta_ref = beta.float().sigmoid() * (2 if allow_neg_eigval else 1) if use_beta_sigmoid_in_kernel else beta.clone()
    ref, ref_ht = naive_recurrent_kda(
        q=F.normalize(q.clone().float(), p=2, dim=-1).to(dtype),
        k=F.normalize(k.clone().float(), p=2, dim=-1).to(dtype),
        v=v.clone(),
        g=g_ref,
        beta=beta_ref,
        scale=scale,
        initial_state=h0.clone() if h0 is not None else None,
        output_final_state=output_final_state,
    )
    ref_loss = (ref * do).sum() + ((ref_ht * dht).sum() if output_final_state else 0.0)
    ref_loss.backward(retain_graph=True)
    ref_dq, ref_dk, ref_dv, ref_dg, ref_db = q.grad, k.grad, v.grad, g.grad, beta.grad
    q.grad = k.grad = v.grad = g.grad = beta.grad = None
    if h0 is not None:
        ref_dh0, h0.grad = h0.grad, None
    if A_log is not None:
        ref_dA, A_log.grad = A_log.grad, None
    if dt_bias is not None:
        ref_dbias, dt_bias.grad = dt_bias.grad, None

    tri_h0 = (h0.transpose(-1, -2).contiguous() if state_v_first else h0.clone()) if h0 is not None else None
    tri, tri_ht = chunk_kda(
        q=q.clone() if use_qk_l2norm_in_kernel else F.normalize(q.clone().float(), p=2, dim=-1).to(dtype),
        k=k.clone() if use_qk_l2norm_in_kernel else F.normalize(k.clone().float(), p=2, dim=-1).to(dtype),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        scale=scale,
        initial_state=tri_h0,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        safe_gate=safe_gate,
        lower_bound=lower_bound,
        disable_recompute=disable_recompute,
        state_v_first=state_v_first,
        A_log=A_log.clone() if A_log is not None else None,
        dt_bias=dt_bias.clone() if dt_bias is not None else None,
        chunk_size=chunk_size,
    )
    tri_ht_kv = tri_ht.transpose(-1, -2) if (output_final_state and state_v_first) else tri_ht
    tri_loss = (tri * do).sum() + ((tri_ht_kv * dht).sum() if output_final_state else 0.0)
    tri_loss.backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv, tri_dg, tri_db = q.grad, k.grad, v.grad, g.grad, beta.grad
    q.grad = k.grad = v.grad = g.grad = beta.grad = None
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
        assert_close('ht', ref_ht, tri_ht_kv, 0.005)
    else:
        assert tri_ht is None
    for name, ref_grad, tri_grad, tol in (
        ('dq', ref_dq, tri_dq, 0.008),
        ('dk', ref_dk, tri_dk, 0.008),
        ('dv', ref_dv, tri_dv, 0.008),
        ('dg', ref_dg, tri_dg, 0.02),
        ('db', ref_db, tri_db, 0.02),
    ):
        assert torch.isfinite(tri_grad).all(), name
        assert_close(name, ref_grad, tri_grad, tol)
    if h0 is not None:
        assert torch.isfinite(tri_dh0).all()
        assert_close('dh0', ref_dh0, tri_dh0, 0.008)
    if A_log is not None:
        assert torch.isfinite(tri_dA).all()
        assert_close('dA', ref_dA, tri_dA, 0.003, warning=True)
    if dt_bias is not None:
        assert torch.isfinite(tri_dbias).all()
        assert_close('dbias', ref_dbias, tri_dbias, 0.008)


@pytest.mark.parametrize(
    ('T', 'P', 'H', 'D', 'use_gate_in_kernel', 'chunk_size'),
    [
        pytest.param(*test, id='T{}-P{}-H{}-D{}-use_gate{}-chunk_size{}'.format(*test))
        for test in [
            (16, 6, 2, 64, False, 64),
            (32, 6, 2, 64, True, 32),
            (70, 65, 2, 64, True, 64),
        ]
    ],
)
@pytest.mark.skipif(IS_NPU, reason='Ascend uses separate intra kernels whose anchors are unchanged')
def test_chunk_causality(T: int, P: int, H: int, D: int, use_gate_in_kernel: bool, chunk_size: int):
    """Future gates must leave prefix outputs and prefix-loss gradients unchanged."""
    torch.manual_seed(42)
    shape = (1, T, H, D)
    q = F.normalize(torch.randn(shape), dim=-1).bfloat16()
    k = F.normalize(torch.randn(shape), dim=-1).bfloat16()
    v = (0.5 * torch.randn(shape)).bfloat16()
    beta = torch.ones(shape[:-1], dtype=torch.bfloat16)
    g = (-0.7 * (0.75 + 0.25 * torch.rand(shape))).bfloat16().to(device)
    A_log = torch.log(torch.empty(H).uniform_(1.0, 16.0))
    dt_bias = 0.1 * torch.rand(H * D) - 0.05
    q, k, v, beta, A_log, dt_bias = map(lambda x: x.to(device).requires_grad_(True), (q, k, v, beta, A_log, dt_bias))
    do = torch.randn_like(v[:, :P])

    g_edited = g.clone()
    if use_gate_in_kernel:
        logit = math.log(0.99 / 0.01)
        g_edited[:, P:] = (logit / A_log.detach().exp().view(1, 1, H, 1) - dt_bias.detach().view(1, 1, H, D)).to(g.dtype)
    else:
        g_edited[:, P:] = -4.95
    assert not torch.equal(g[:, P:], g_edited[:, P:])

    outputs, grads = [], []
    names = ('dq', 'dk', 'dv', 'dg', 'db') + (('dA', 'dbias') if use_gate_in_kernel else ())
    for g_i in (g, g_edited):
        g_i = g_i.requires_grad_(True)
        o, _ = chunk_kda(
            q=q,
            k=k,
            v=v,
            g=g_i,
            beta=beta,
            use_gate_in_kernel=use_gate_in_kernel,
            safe_gate=True,
            lower_bound=-5.0 if use_gate_in_kernel else None,
            A_log=A_log,
            dt_bias=dt_bias,
            chunk_size=chunk_size,
        )
        loss = (o[:, :P].float() * do.float()).sum()
        outputs.append(o[:, :P].detach())
        inputs = (q, k, v, g_i, beta) + ((A_log, dt_bias) if use_gate_in_kernel else ())
        grads.append(torch.autograd.grad(outputs=loss, inputs=inputs))

    ref, tri = outputs
    assert torch.isfinite(ref).all() and torch.isfinite(tri).all()
    assert torch.equal(ref, tri), 'future gates changed prefix outputs'
    for name, ref_grad, tri_grad in zip(names, *grads):
        assert torch.isfinite(ref_grad).all() and torch.isfinite(tri_grad).all(), name
        assert torch.equal(ref_grad, tri_grad), f'future gates changed {name} from a prefix-only loss'


@pytest.mark.parametrize(
    (
        'H',
        'HV',
        'K',
        'V',
        'mask_p',
        'use_qk_l2norm_in_kernel',
        'use_gate_in_kernel',
        'use_beta_sigmoid_in_kernel',
        'allow_neg_eigval',
        'safe_gate',
        'disable_recompute',
        'cu_seqlens',
        'chunk_size',
        'dtype',
    ),
    [
        pytest.param(
            *test,
            id=(
                'H{}-HV{}-K{}-V{}-mask_p{}-use_qk_l2norm{}-use_gate{}-use_beta_sigmoid{}'
                '-allow_neg_eigval{}-safe_gate{}-disable_recompute{}-cu_seqlens{}-chunk_size{}-{}'
            ).format(*test),
        )
        for test in [
            # single-token, sub-block, zero-length empty segments, and -1000 full-reset gate mask
            (2, 4, 64, 64, 0.0, True, True, True, False, True, False, [0, 1], 64, torch.bfloat16),
            (2, 2, 60, 60, 0.0, True, True, False, False, True, False, [0, 17, 50, 115, 115], 64, torch.bfloat16),
            (4, 4, 60, 60, 0.5, False, False, False, False, False, False, [0, 15, 80, 145], 64, torch.bfloat16),
            (2, 2, 128, 128, 0.0, True, True, True, False, True, True, [0, 65, 193, 256], 64, torch.bfloat16),
            (2, 2, 128, 128, 0.0, True, False, False, False, False, False, [0, 37, 101, 197], 64, torch.bfloat16),
        ]
    ],
)
@pytest.mark.smoke
def test_chunk_varlen(
    H: int,
    HV: int,
    K: int,
    V: int,
    mask_p: float,
    use_qk_l2norm_in_kernel: bool,
    use_gate_in_kernel: bool,
    use_beta_sigmoid_in_kernel: bool,
    allow_neg_eigval: bool,
    safe_gate: bool,
    disable_recompute: bool,
    cu_seqlens: list[int],
    chunk_size: int,
    dtype: torch.dtype,
):
    if FLA_CACHE_MODE.uses_default_config() and max(K, V) in (64, 256):
        pytest.skip(reason='Skipping D=64/256 varlen KDA case with default_config')
    if IS_INTEL_ALCHEMIST and max(K, V) > 128:
        pytest.skip(reason='chunk_kda is not supported on Alchemist for head dimension > 128')

    torch.manual_seed(42)
    has_empty_segment = any(bos == eos for bos, eos in zip(cu_seqlens[:-1], cu_seqlens[1:]))
    cu_seqlens_t = torch.tensor(cu_seqlens, dtype=torch.long, device=device)
    cu_seqlens_cpu = cu_seqlens_t.cpu()
    T = cu_seqlens[-1]
    # exercise unreferenced trailing storage alongside empty segments
    capacity = T + (16 if has_empty_segment else 0)
    N = len(cu_seqlens) - 1

    q = torch.randn(1, capacity, H, K, dtype=dtype)
    k = (
        torch.randn(1, capacity, H, K, dtype=dtype)
        if use_qk_l2norm_in_kernel
        else F.normalize(torch.randn(1, capacity, H, K, dtype=torch.float32), p=2, dim=-1).to(dtype)
    )
    v = torch.randn(1, capacity, HV, V, dtype=dtype)
    g = torch.randn(1, capacity, HV, K, dtype=dtype if use_gate_in_kernel else torch.float32)
    lower_bound = (-2.0 if chunk_size == 32 else -5.0) if safe_gate and use_gate_in_kernel else None
    if use_gate_in_kernel:
        A_log = torch.log(torch.empty(HV, dtype=torch.float32, device=device).uniform_(1, 16))
        dt_bias = torch.randn(HV * K, dtype=torch.float32, device=device)
    else:
        g = F.logsigmoid(g) * (torch.rand_like(g) > mask_p)
    if mask_p > 0 and not safe_gate:
        mask = torch.rand_like(g) > mask_p
        g = g * mask + (~mask) * (-1000.0)
    if safe_gate and not use_gate_in_kernel:
        g = g.clamp(-5.0, 0.0)

    beta = (
        torch.randn(1, capacity, HV, dtype=dtype)
        if use_beta_sigmoid_in_kernel
        else torch.rand(1, capacity, HV, dtype=dtype).sigmoid()
    )
    if capacity > T:
        q[:, T:] = 50.0
        k[:, T:] = -50.0
        v[:, T:] = 50.0
        g[:, T:] = 50.0
        beta[:, T:] = 0.99
    h0 = torch.randn(N, HV, K, V, dtype=torch.float32)

    q, k, v, g, beta, h0 = map(lambda x: x.to(device).requires_grad_(), (q, k, v, g, beta, h0))
    if use_gate_in_kernel:
        A_log, dt_bias = map(lambda x: x.to(device).requires_grad_(), (A_log, dt_bias))
    do = torch.randn_like(v)
    if capacity > T:
        do[:, T:] = 0.0
    dht = torch.rand_like(h0)

    tri, tri_ht = chunk_kda(
        q=q.clone() if use_qk_l2norm_in_kernel else F.normalize(q.clone().float(), p=2, dim=-1).to(dtype),
        k=k.clone(),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        initial_state=h0.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        safe_gate=safe_gate,
        lower_bound=lower_bound,
        disable_recompute=disable_recompute,
        cu_seqlens=cu_seqlens_t,
        cu_seqlens_cpu=cu_seqlens_cpu,
        A_log=A_log.clone() if use_gate_in_kernel else None,
        dt_bias=dt_bias.clone() if use_gate_in_kernel else None,
        chunk_size=chunk_size,
    )
    ((tri * do).sum() + (tri_ht * dht).sum()).backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv, tri_dg, tri_db, tri_dh0 = q.grad, k.grad, v.grad, g.grad, beta.grad, h0.grad
    q.grad = k.grad = v.grad = g.grad = beta.grad = h0.grad = None
    if use_gate_in_kernel:
        tri_dA, A_log.grad = A_log.grad, None
        tri_dbias, dt_bias.grad = dt_bias.grad, None

    beta_scale = 2.0 if allow_neg_eigval else 1.0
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
        ref_i, ref_ht_i = naive_recurrent_kda(
            q=F.normalize(q[:, s:e].float(), p=2, dim=-1).to(dtype),
            k=F.normalize(k[:, s:e].float(), p=2, dim=-1).to(dtype) if use_qk_l2norm_in_kernel else k[:, s:e],
            v=v[:, s:e],
            g=g_i,
            beta=beta[:, s:e].float().sigmoid() * beta_scale if use_beta_sigmoid_in_kernel else beta[:, s:e],
            initial_state=h0[i],
            output_final_state=True,
        )
        ref.append(ref_i)
        ref_ht.append(ref_ht_i)
    ref = torch.cat(ref, dim=1)
    ref_ht = torch.cat(ref_ht, dim=0)

    ((ref * do[:, :T]).sum() + (ref_ht * dht).sum()).backward(retain_graph=True)
    ref_dq, ref_dk, ref_dv, ref_dg, ref_db, ref_dh0 = q.grad, k.grad, v.grad, g.grad, beta.grad, h0.grad
    if use_gate_in_kernel:
        ref_dA, A_log.grad = A_log.grad, None
        ref_dbias, dt_bias.grad = dt_bias.grad, None

    assert torch.isfinite(tri[:, :T]).all() and torch.isfinite(tri_ht).all()
    assert_close('o', ref, tri[:, :T], 0.005)
    assert_close('ht', ref_ht, tri_ht, 0.005)
    assert_close('dq', ref_dq[:, :T], tri_dq[:, :T], 0.007)
    assert_close('dk', ref_dk[:, :T], tri_dk[:, :T], 0.008)
    assert_close('dv', ref_dv[:, :T], tri_dv[:, :T], 0.007)
    assert_close('dg', ref_dg[:, :T], tri_dg[:, :T], 0.015)
    assert_close('db', ref_db[:, :T], tri_db[:, :T], 0.015)
    assert_close('dh0', ref_dh0, tri_dh0, 0.007)
    if use_gate_in_kernel:
        assert torch.isfinite(tri_dA).all()
        assert_close('dA', ref_dA, tri_dA, 0.005, warning=True)
        assert_close('dbias', ref_dbias, tri_dbias, 0.005)


@pytest.mark.parametrize(
    ('K', 'V', 'has_initial_state', 'state_v_first', 'cu_seqlens'),
    [
        pytest.param(128, 128, True, False, None, id='dense-D128'),
        pytest.param(64, 128, False, True, None, id='dense-K64-V128-no_initial_state-state_v_first'),
        pytest.param(60, 60, True, False, [0, 0, 15, 100, 100, 260], id='varlen-D60-empty_seq'),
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
    """Verify inference-mode chunk_kda outputs, final states, and per-chunk intermediate states."""
    torch.manual_seed(42)
    dtype = torch.bfloat16
    chunk_size = 64
    B, T, H, HV = (1, cu_seqlens[-1], 2, 4) if cu_seqlens is not None else (2, 160, 2, 4)
    offsets = cu_seqlens if cu_seqlens is not None else [0, T]
    N = len(offsets) - 1 if cu_seqlens is not None else B
    cu_seqlens_t = torch.tensor(cu_seqlens, dtype=torch.long, device=device) if cu_seqlens is not None else None

    q = F.normalize(torch.randn(B, T, H, K, dtype=torch.float32, device=device), p=2, dim=-1).to(dtype)
    k = F.normalize(torch.randn(B, T, H, K, dtype=torch.float32, device=device), p=2, dim=-1).to(dtype)
    v = torch.randn(B, T, HV, V, dtype=dtype, device=device)
    g = torch.randn(B, T, HV, K, dtype=dtype, device=device)
    beta = torch.rand(B, T, HV, dtype=dtype, device=device).sigmoid()
    A_log = torch.log(torch.empty(HV, dtype=torch.float32, device=device).uniform_(1, 16))
    dt_bias = torch.randn(HV * K, dtype=torch.float32, device=device)
    h0_kv = torch.randn(N, HV, K, V, dtype=torch.float32, device=device) if has_initial_state else None
    h0 = h0_kv.transpose(-1, -2).contiguous() if h0_kv is not None and state_v_first else h0_kv

    tri_o, tri_ht, tri_h = chunk_kda(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=h0,
        output_final_state=True,
        use_gate_in_kernel=True,
        disable_recompute=False,
        return_intermediate_states=True,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens_t,
        A_log=A_log,
        dt_bias=dt_bias,
        chunk_size=chunk_size,
    )
    assert tri_h.dtype == dtype

    g_ref = naive_kda_gate(g=g.float(), A_log=A_log, dt_bias=dt_bias)
    ref_os, ref_hts, ref_hs = [], [], []
    for i, (bos, eos) in enumerate(zip(offsets[:-1], offsets[1:])):
        if h0_kv is not None:
            state = h0_kv[i:i + 1] if cu_seqlens is not None else h0_kv
        else:
            state = q.new_zeros((1 if cu_seqlens is not None else B), HV, K, V, dtype=torch.float32)
        for start in range(bos, eos, chunk_size):
            end = min(start + chunk_size, eos)
            ref_hs.append((state.transpose(-1, -2) if state_v_first else state).to(dtype))
            o_chunk, state = naive_recurrent_kda(
                q=q[:, start:end],
                k=k[:, start:end],
                v=v[:, start:end],
                g=g_ref[:, start:end],
                beta=beta[:, start:end],
                initial_state=state,
                output_final_state=True,
            )
            ref_os.append(o_chunk)
        ref_hts.append(state.transpose(-1, -2) if state_v_first else state)

    assert_close('o', torch.cat(ref_os, dim=1), tri_o, 0.005)
    assert_close('ht', torch.cat(ref_hts, dim=0), tri_ht, 0.005)
    assert_close('h', torch.stack(ref_hs, dim=1), tri_h, 0.005)


@pytest.mark.skipif(not (IS_NVIDIA or IS_AMD or IS_NPU), reason='Graph capture requires CUDA/HIP or Ascend NPU')
@pytest.mark.parametrize(
    (
        'HV',
        'V',
        'use_qk_l2norm_in_kernel',
        'use_gate_in_kernel',
        'safe_gate',
        'return_intermediate_states',
        'state_v_first',
        'chunk_size',
    ),
    [
        pytest.param(2, 64, False, False, False, False, False, 64, id='default'),
        pytest.param(2, 64, True, False, True, False, False, 64, id='safe_gate-qk_l2norm'),
        pytest.param(2, 32, False, True, False, False, False, 32, id='gate_in_kernel-chunk_size32'),
        pytest.param(4, 64, True, True, True, False, True, 64, id='gva-qk_l2norm-gate-safe-state_v_first'),
        pytest.param(4, 64, True, False, False, True, False, 64, id='intermediate_states'),
    ],
)
def test_chunk_varlen_graph(
    monkeypatch,
    HV: int,
    V: int,
    use_qk_l2norm_in_kernel: bool,
    use_gate_in_kernel: bool,
    safe_gate: bool,
    return_intermediate_states: bool,
    state_v_first: bool,
    chunk_size: int,
):
    """Capture a static-shape varlen graph once and verify replay matches eager across varying cu_seqlens."""
    monkeypatch.setenv('FLA_TILELANG', '0')
    # keep eager and graph chunk_kda on the same backend while preserving static graph-index dispatch.
    if IS_NPU and os.environ.get('FLA_ASCENDC', '0') != '0':
        monkeypatch.setenv('FLA_GRAPH_ASCENDC', '1')
        monkeypatch.setenv('FLA_ASCENDC', '0')
    monkeypatch.setenv('FLA_KDA_ASCENDC', '0')
    if IS_NPU and not use_gate_in_kernel and not safe_gate and not return_intermediate_states:
        from fla.ops.gla.backends import triton_ascend as gla_triton_ascend
        from fla.ops.kda.backends.triton_ascend import chunk_bwd, chunk_fwd_wy, chunk_intra

        for mod in (chunk_bwd, chunk_fwd_wy, chunk_intra, gla_triton_ascend):
            props = {**mod.get_npu_properties(), 'num_aicore': 1, 'num_vectorcore': 1}
            monkeypatch.setattr(mod, 'get_npu_properties', lambda props=props: props)

    T, N, H, K, dtype = 256, 4, 2, 64, torch.bfloat16
    lower_bound = (-2.0 if chunk_size == 32 else -5.0) if safe_gate and use_gate_in_kernel else None
    state_shape = (N, HV, V, K) if state_v_first else (N, HV, K, V)
    tol = 3e-3 if IS_NPU else 2e-3
    grad_names = ('dq', 'dk', 'dv', 'dg', 'db', 'dh0', 'dA', 'dbias')
    active_grads = list(range(8 if use_gate_in_kernel else 6))

    def make_inputs(seed: int, requires_grad: bool):
        gen = torch.Generator(device).manual_seed(seed)
        q = torch.randn(1, T, H, K, dtype=dtype, device=device, generator=gen)
        k = torch.randn(1, T, H, K, dtype=torch.float32, device=device, generator=gen)
        if not use_qk_l2norm_in_kernel:
            q = F.normalize(q.float(), p=2, dim=-1).to(dtype)
            k = F.normalize(k, p=2, dim=-1)
        k = k.to(dtype)
        v = torch.randn(1, T, HV, V, dtype=dtype, device=device, generator=gen)
        if use_gate_in_kernel:
            g = torch.randn(1, T, HV, K, dtype=dtype, device=device, generator=gen)
        else:
            g = F.logsigmoid(torch.randn(1, T, HV, K, dtype=torch.float32, device=device, generator=gen))
            if safe_gate:
                g = g.clamp(-5.0, 0.0)
        beta = torch.rand(1, T, HV, dtype=dtype, device=device, generator=gen).sigmoid()
        h0 = torch.randn(*state_shape, dtype=torch.float32, device=device, generator=gen)
        A_log = torch.log(torch.empty(HV, dtype=torch.float32, device=device).uniform_(1, 16, generator=gen))
        dt_bias = torch.randn(HV * K, dtype=torch.float32, device=device, generator=gen)
        return tuple(t.requires_grad_(requires_grad) for t in (q, k, v, g, beta, h0, A_log, dt_bias))

    def run(tensors, cu: torch.Tensor, use_graph: bool = False):
        q, k, v, g, beta, h0, A_log, dt_bias = tensors
        return chunk_kda(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=h0,
            output_final_state=True,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            use_gate_in_kernel=use_gate_in_kernel,
            safe_gate=safe_gate,
            lower_bound=lower_bound,
            return_intermediate_states=return_intermediate_states,
            state_v_first=state_v_first,
            cu_seqlens=cu,
            use_graph=use_graph,
            max_num_seqs=N if use_graph else None,
            A_log=A_log if use_gate_in_kernel else None,
            dt_bias=dt_bias if use_gate_in_kernel else None,
            chunk_size=chunk_size,
        )

    sample = make_inputs(seed=0, requires_grad=not return_intermediate_states)
    cu_static = torch.tensor([0, 64, 128, 192, 256], dtype=torch.long, device=device)
    do_buf = torch.randn(1, T, HV, V, dtype=dtype, device=device)
    dht_buf = torch.randn(*state_shape, dtype=torch.float32, device=device)

    # capture graph once on static buffers (CUDA) or via make_graphed_callables (NPU)
    if IS_NPU:
        with torch.no_grad() if return_intermediate_states else nullcontext():
            graphed = torch.npu.make_graphed_callables(
                lambda *args: run(args[:-1], args[-1], use_graph=True),
                sample + (cu_static,),
                allow_unused_input=True,
            )

        def replay(fresh, cu_ref, do, dht):
            if return_intermediate_states:
                with torch.no_grad():
                    out = graphed(*fresh, cu_ref)
                torch.npu.synchronize()
                return out, None
            out = graphed(*fresh, cu_ref)
            ((out[0] * do).sum() + (out[1] * dht).sum()).backward()
            torch.npu.synchronize()
            return out, [fresh[i].grad for i in active_grads]
    else:
        def capture_step():
            if return_intermediate_states:
                with torch.no_grad():
                    return run(sample, cu_static, use_graph=True)
            for i in active_grads:
                if sample[i].grad is not None:
                    sample[i].grad.zero_()
            o, ht = run(sample, cu_static, use_graph=True)
            ((o * do_buf).sum() + (ht * dht_buf).sum()).backward()
            return o.detach().clone(), ht.detach().clone()

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                capture_step()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = capture_step()

        def replay(fresh, cu_ref, do, dht):
            for dst, src in zip(sample, fresh):
                dst.data.copy_(src)
            cu_static.copy_(cu_ref)
            do_buf.copy_(do)
            dht_buf.copy_(dht)
            graph.replay()
            torch.cuda.synchronize()
            grads = None if return_intermediate_states else [sample[i].grad for i in active_grads]
            return captured, grads

    # replay with different sequence splits, empty segments, and shorter total length (n < T)
    for idx, offsets in enumerate(([0, 75, 150, 210, 256], [0, 0, 128, 256, 256], [0, 37, 110, 110, 110]), start=1):
        n = offsets[-1]
        cu_ref = torch.tensor(offsets, dtype=torch.long, device=device)
        fresh = make_inputs(seed=idx * 17, requires_grad=IS_NPU and not return_intermediate_states)
        gen = torch.Generator(device).manual_seed(idx + 100)
        do = torch.randn(1, T, HV, V, dtype=dtype, device=device, generator=gen)
        dht = torch.randn(*state_shape, dtype=torch.float32, device=device, generator=gen)

        tri, tri_grads = replay(fresh, cu_ref, do, dht)

        ref_in = tuple(
            (t[:, :n] if i < 5 else t).detach().clone().requires_grad_(not return_intermediate_states)
            for i, t in enumerate(fresh)
        )
        if return_intermediate_states:
            with torch.no_grad():
                ref = run(ref_in, cu_ref)
            assert tri[2].shape[1] == (T + chunk_size - 1) // chunk_size + N - 1
            assert_close('o', ref[0], tri[0][:, :n], tol)
            assert_close('ht', ref[1], tri[1], tol)
            assert_close('h', ref[2], tri[2][:, :ref[2].shape[1]], tol)
        else:
            ref = run(ref_in, cu_ref)
            ((ref[0] * do[:, :n]).sum() + (ref[1] * dht).sum()).backward()
            assert_close('o', ref[0], tri[0][:, :n], tol)
            assert_close('ht', ref[1], tri[1], tol)
            for idx_g, got in zip(active_grads, tri_grads):
                assert_close(grad_names[idx_g], ref_in[idx_g].grad, got[:, :n] if idx_g < 5 else got, tol)
            if IS_NPU and n < T:
                for tensor in (tri[0], *(fresh[i].grad for i in range(5))):
                    assert torch.equal(tensor[:, n:], torch.zeros_like(tensor[:, n:]))


def _flash_kda_run(monkeypatch, positional: bool = False, **kwargs):
    import flash_kda

    monkeypatch.setenv('FLA_FLASH_KDA', '1')
    calls = []
    fwd = flash_kda.fwd

    def tracked_fwd(*args, **kw):
        calls.append(True)
        return fwd(*args, **kw)

    with monkeypatch.context() as patch:
        patch.setattr(flash_kda, 'fwd', tracked_fwd)
        with torch.inference_mode():
            call_kwargs = {**kwargs, **FLASH_KDA_REQUIRED_KWARGS}
            if positional:
                bound = inspect.signature(chunk_kda).bind(**call_kwargs)
                bound.apply_defaults()
                result = chunk_kda(*bound.args, **bound.kwargs)
            else:
                result = chunk_kda(**call_kwargs)
    expected_flash_kda = (
        not kwargs.get('allow_neg_eigval', False)
        and kwargs.get('A_log') is not None
        and kwargs.get('dt_bias') is not None
    )
    assert bool(calls) == expected_flash_kda
    return result


@SKIP_FLASH_KDA
@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'allow_neg_eigval', 'has_A_log', 'has_dt_bias', 'positional'),
    [
        pytest.param(2, 2048, 8, 128, False, True, True, False, id='batched'),
        pytest.param(1, 1024, 4, 128, True, True, True, False, id='negative-eigenvalues'),
        pytest.param(1, 1024, 4, 128, False, False, True, False, id='no-A_log'),
        pytest.param(1, 1024, 4, 128, False, True, False, False, id='no-dt_bias'),
        pytest.param(1, 1024, 4, 128, False, True, True, True, id='positional'),
    ],
)
def test_flash_kda_chunk(
    B: int,
    T: int,
    H: int,
    D: int,
    allow_neg_eigval: bool,
    has_A_log: bool,
    has_dt_bias: bool,
    positional: bool,
    monkeypatch,
):
    torch.manual_seed(42)
    dtype = torch.bfloat16
    q = torch.rand(B, T, H, D, dtype=dtype, device=device)
    k = torch.rand(B, T, H, D, dtype=dtype, device=device)
    v = torch.rand(B, T, H, D, dtype=dtype, device=device)
    g = torch.randn(B, T, H, D, dtype=dtype, device=device)
    beta = torch.randn(B, T, H, dtype=dtype, device=device)
    A_log = torch.log(torch.empty(H, dtype=torch.float32, device=device).uniform_(1, 16)) if has_A_log else None
    dt_bias = torch.randn(H * D, dtype=torch.float32, device=device) if has_dt_bias else None
    h0 = torch.randn(B, H, D, D, dtype=torch.float32, device=device)
    scale = D ** -0.5

    ref_o, ref_ht = naive_recurrent_kda(
        q=F.normalize(q.float(), p=2, dim=-1),
        k=F.normalize(k.float(), p=2, dim=-1),
        v=v,
        g=naive_kda_lowerbound_gate(g=g, A_log=A_log, dt_bias=dt_bias, lower_bound=-5.0),
        beta=torch.sigmoid(beta.float()) * (2 if allow_neg_eigval else 1),
        scale=scale,
        initial_state=h0.transpose(-1, -2),
        output_final_state=True,
    )
    ref_ht = ref_ht.transpose(-1, -2)
    tri_o, tri_ht = _flash_kda_run(
        monkeypatch,
        positional=positional,
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        allow_neg_eigval=allow_neg_eigval,
        A_log=A_log,
        dt_bias=dt_bias,
    )
    assert_close('o', ref_o, tri_o, FLASH_KDA_RTOL)
    assert_close('ht', ref_ht, tri_ht, FLASH_KDA_RTOL)


@SKIP_FLASH_KDA
@pytest.mark.parametrize(
    ('H', 'D', 'allow_neg_eigval', 'cu_seqlens'),
    [
        pytest.param(4, 128, False, [0, 256, 500, 1000], id='varlen'),
        pytest.param(16, 128, False, [0, 101, 303, 1205, 3007, 4096], id='unaligned'),
        pytest.param(4, 128, True, [0, 256, 500, 1000], id='negative-eigenvalues'),
    ],
)
def test_flash_kda_chunk_varlen(
    H: int,
    D: int,
    allow_neg_eigval: bool,
    cu_seqlens: list[int],
    monkeypatch,
):
    torch.manual_seed(42)
    dtype = torch.bfloat16
    cu_seqlens_t = torch.tensor(cu_seqlens, dtype=torch.long, device=device)
    T = cu_seqlens[-1]
    N = len(cu_seqlens) - 1

    q = torch.randn(1, T, H, D, dtype=dtype, device=device)
    k = torch.randn(1, T, H, D, dtype=dtype, device=device)
    v = torch.randn(1, T, H, D, dtype=dtype, device=device)
    g = torch.randn(1, T, H, D, dtype=dtype, device=device)
    beta = torch.randn(1, T, H, dtype=dtype, device=device)
    A_log = torch.log(torch.empty(H, dtype=torch.float32, device=device).uniform_(1, 16))
    dt_bias = torch.randn(H * D, dtype=torch.float32, device=device)
    h0 = torch.randn(N, H, D, D, dtype=torch.float32, device=device)
    scale = D ** -0.5

    q_ref = F.normalize(q.float(), p=2, dim=-1)
    k_ref = F.normalize(k.float(), p=2, dim=-1)
    g_ref = naive_kda_lowerbound_gate(g=g, A_log=A_log, dt_bias=dt_bias, lower_bound=-5.0)
    beta_ref = torch.sigmoid(beta.float()) * (2 if allow_neg_eigval else 1)
    ref_o = torch.empty_like(v)
    ref_ht = torch.empty_like(h0)
    for i, (bos, eos) in enumerate(zip(cu_seqlens[:-1], cu_seqlens[1:], strict=False)):
        o_i, ht_i = naive_recurrent_kda(
            q=q_ref[:, bos:eos],
            k=k_ref[:, bos:eos],
            v=v[:, bos:eos],
            g=g_ref[:, bos:eos],
            beta=beta_ref[:, bos:eos],
            scale=scale,
            initial_state=h0[i:i + 1].transpose(-1, -2),
            output_final_state=True,
        )
        ref_o[:, bos:eos] = o_i
        ref_ht[i:i + 1] = ht_i.transpose(-1, -2)
    tri_o, tri_ht = _flash_kda_run(
        monkeypatch,
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        allow_neg_eigval=allow_neg_eigval,
        cu_seqlens=cu_seqlens_t,
        A_log=A_log,
        dt_bias=dt_bias,
    )
    assert_close('o', ref_o, tri_o, FLASH_KDA_RTOL)
    assert_close('ht', ref_ht, tri_ht, FLASH_KDA_RTOL)


@pytest.mark.skipif(not IS_NPU, reason='Triton-Ascend KDA backend routing is only exercised on NPU')
def test_triton_ascend_backend_routing(monkeypatch):
    """Verify KDA operations dispatch to Triton-Ascend on NPU."""
    from fla.ops.common.gate import chunk_gate_cumsum_bwd, chunk_gate_cumsum_fwd
    from fla.ops.kda.chunk_bwd_intra import chunk_kda_bwd_intra
    from fla.ops.kda.chunk_bwd_o import chunk_kda_bwd_dAv
    from fla.ops.kda.chunk_bwd_wy import chunk_kda_bwd_wy_dqkg
    from fla.ops.kda.chunk_fwd_intra import chunk_kda_fwd_intra, chunk_kda_fwd_intra_token_parallel
    from fla.ops.kda.chunk_fwd_wy import chunk_kda_fwd_wy
    from fla.ops.kda.gate import kda_gate_bwd, kda_gate_fwd

    monkeypatch.setenv('FLA_ASCENDC', '0')
    monkeypatch.setenv('FLA_KDA_ASCENDC', '0')

    calls = []
    for entry in (
        chunk_gate_cumsum_fwd,
        chunk_gate_cumsum_bwd,
        kda_gate_fwd,
        kda_gate_bwd,
        fused_kda_gate,
        fused_recurrent_kda_fwd,
        chunk_kda_fwd_wy,
        chunk_kda_fwd_intra,
        chunk_kda_fwd_intra_token_parallel,
        chunk_kda_bwd_intra,
        chunk_kda_bwd_dAv,
        chunk_kda_bwd_wy_dqkg,
    ):
        name = entry.__name__
        backend = backends._function_registries[inspect.unwrap(entry)]._backends.get('triton_ascend')
        assert backend is not None, f'Triton-Ascend KDA backend is not registered for {name}'

        def make_spy(fn, op_name=name):
            return lambda *args, **kw: (calls.append(op_name), fn(*args, **kw))[1]

        monkeypatch.setattr(backend, 'implementation', make_spy(backend.implementation))

    def run_chunk(safe_gate: bool, use_gate_in_kernel: bool = True, chunk_size: int = 64):
        B, T, H, D = 2, 128, 2, 64
        q = torch.rand(B, T, H, D, device=device, requires_grad=True)
        k = torch.rand(B, T, H, D, device=device, requires_grad=True)
        v = torch.rand(B, T, H, D, device=device, requires_grad=True)
        g = torch.randn(B, T, H, D, device=device, requires_grad=True)
        beta = torch.randn(B, T, H, device=device).sigmoid().requires_grad_(True)
        h0 = torch.randn(B, H, D, D, device=device, requires_grad=True)
        A_log = torch.randn(H, device=device, requires_grad=True) if use_gate_in_kernel else None
        dt_bias = torch.randn(H * D, device=device, requires_grad=True) if use_gate_in_kernel else None
        o, ht = chunk_kda(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=1.0,
            initial_state=h0,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=use_gate_in_kernel,
            safe_gate=safe_gate,
            lower_bound=-5.0 if safe_gate else None,
            A_log=A_log,
            dt_bias=dt_bias,
            chunk_size=chunk_size,
        )
        ((o * torch.randn_like(o)).sum() + (ht * torch.randn_like(ht)).sum()).backward()

    run_chunk(safe_gate=True)
    expected = {
        'chunk_gate_cumsum_fwd',
        'chunk_kda_fwd_intra',
        'chunk_kda_fwd_wy',
        'chunk_kda_bwd_dAv',
        'chunk_kda_bwd_wy_dqkg',
        'chunk_kda_bwd_intra',
        'chunk_gate_cumsum_bwd',
    }
    assert expected <= set(calls), f'missing Triton-Ascend ops: {expected - set(calls)}'

    calls.clear()
    run_chunk(safe_gate=False)
    assert 'chunk_kda_fwd_intra_token_parallel' in calls

    calls.clear()
    with pytest.raises(ValueError, match=r'`chunk_size` must be either 32 or 64'):
        run_chunk(safe_gate=False, use_gate_in_kernel=False, chunk_size=16)
    rejected = {
        'chunk_kda_fwd_intra',
        'chunk_kda_fwd_intra_token_parallel',
        'chunk_kda_bwd_intra',
        'chunk_kda_bwd_wy_dqkg',
    }
    assert rejected.isdisjoint(calls)

    calls.clear()
    q = torch.rand(2, 64, 2, 64, device=device)
    fused_recurrent_kda_fwd(
        q=q,
        k=q,
        v=q,
        g=q,
        beta=torch.rand(2, 64, 2, device=device),
        initial_state=torch.randn(2, 2, 64, 64, device=device),
        scale=1.0,
        output_final_state=False,
        inplace_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    assert 'fused_recurrent_kda_fwd' in calls


@pytest.mark.skipif(backends._DISPATCH_DISABLED, reason='Backend dispatch was disabled before import')
@pytest.mark.parametrize('route', ['accepted', 'disabled', 'unavailable', 'training', 'gate-not-fused'])
def test_flash_kda_dispatch(monkeypatch, route: str):
    monkeypatch.setenv('FLA_FLASH_KDA', '0' if route == 'disabled' else '1')
    monkeypatch.setattr(FlashKDABackend, 'is_available', classmethod(lambda cls: route != 'unavailable'))
    calls = []

    def flash_forward(self, *args, **kwargs):
        calls.append('flash_kda')
        return kwargs['v'] if 'v' in kwargs else args[2], None

    def triton_forward(*args):
        calls.append('triton')
        return args[2], None

    monkeypatch.setattr(FlashKDABackend, 'chunk_kda', flash_forward)
    monkeypatch.setattr(ChunkKDAFunction, 'apply', triton_forward)
    q = torch.ones(1, 2, 1, 128, dtype=torch.bfloat16)
    beta = torch.ones(1, 2, 1, dtype=torch.bfloat16)
    with torch.set_grad_enabled(route == 'training'):
        result = chunk_kda(
            q=q,
            k=q,
            v=q,
            g=q,
            beta=beta,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=route != 'gate-not-fused',
            use_beta_sigmoid_in_kernel=True,
            safe_gate=True,
            lower_bound=-5.0,
            state_v_first=True,
            A_log=torch.ones(1),
            dt_bias=torch.ones(128),
        )
    assert result[0] is q
    assert result[1] is None
    assert calls == ['flash_kda' if route == 'accepted' else 'triton']


@pytest.mark.skipif(backends._DISPATCH_DISABLED, reason='Backend dispatch was disabled before import')
def test_chunk_bwd_wy_verifier():
    from fla.ops.kda.backends import tilelang
    from fla.ops.kda.backends.triton_ascend.chunk_bwd import chunk_kda_bwd_wy_dqkg_verifier
    from fla.ops.kda.chunk_bwd_wy import chunk_kda_bwd_wy_dqkg

    x = torch.empty(1, 64, 2, 64)
    inputs = dict(q=x, k=x, v=x, v_new=x, g=x, beta=x, A=x, h=x, do=x, dh=x, dv=x, chunk_offsets=None)
    assert tilelang.chunk_kda_bwd_wy_dqkg_verifier(**inputs, use_graph=True) == (
        False,
        'TileLang backend does not support graph capture (use_graph=True); fall back to Triton',
    )
    bound = inspect.signature(chunk_kda_bwd_wy_dqkg).bind(**inputs, chunk_size=17)
    bound.apply_defaults()
    expected = (False, 'KDA Ascend bwd requires chunk_size % 16 == 0, got 17')
    assert chunk_kda_bwd_wy_dqkg_verifier(**bound.arguments) == expected
    assert chunk_kda_bwd_wy_dqkg_verifier(*bound.args, **bound.kwargs) == expected
    assert tilelang.chunk_kda_bwd_wy_dqkg_verifier(**inputs, dAqk=x)[0] is False
    assert chunk_kda_bwd_wy_dqkg_verifier(**inputs, dAqk=x)[0] is False
    bound_daqk = inspect.signature(chunk_kda_bwd_wy_dqkg).bind(**inputs, dAqk=x)
    bound_daqk.apply_defaults()
    assert tilelang.chunk_kda_bwd_wy_dqkg_verifier(*bound_daqk.args, **bound_daqk.kwargs)[0] is False
    assert chunk_kda_bwd_wy_dqkg_verifier(*bound_daqk.args, **bound_daqk.kwargs)[0] is False


def _run_ascendc_kda_dispatch_case(monkeypatch, route: str):
    from fla.ops.kda.backends.ascendc import AscendCKDABackend
    from fla.utils import ascendc as ascendc_utils

    monkeypatch.setenv('FLA_ASCENDC', '0')
    monkeypatch.setenv('FLA_KDA_ASCENDC', '0' if route == 'disabled' else '1')
    monkeypatch.setattr(AscendCKDABackend, 'is_available', classmethod(lambda cls: route != 'unavailable'))
    if route != 'non-npu-device':
        arch = 'arch35' if route == 'a5-rejected' else 'arch22'
        monkeypatch.setattr(ascendc_utils, 'get_npu_arch', lambda dev, a=arch: a)

    def fake_has_entry(mod: str, sym: str):
        if route == 'missing-fwd-symbol' and sym == 'chunk_kda_fwd':
            return False, 'missing chunk_kda_fwd'
        if route == 'missing-bwd-symbol' and sym == 'chunk_kda_bwd':
            return False, 'missing chunk_kda_bwd'
        return True, None

    monkeypatch.setattr(ascendc_utils, 'has_fla_npu_entrypoint', fake_has_entry)

    calls = []

    def ascendc_forward(self, *args, **kwargs):
        calls.append('ascendc')
        return kwargs['v'] if 'v' in kwargs else args[2], None

    def triton_forward(*args):
        calls.append('triton')
        return args[2], None

    monkeypatch.setattr(AscendCKDABackend, 'chunk_kda', ascendc_forward)
    monkeypatch.setattr(ChunkKDAFunction, 'apply', triton_forward)

    H = 256 if route == 'heads-over-128' else 2
    D = 192 if route == 'kv192' else 64
    q_dtype = torch.float32 if route == 'c32-fp32-rejected' else torch.bfloat16
    g_dtype = (
        torch.float64
        if route == 'fp64-g'
        else (torch.float16 if route == 'c32-mixed-raw-g-rejected' else torch.bfloat16)
    )
    q = torch.ones(1, 64, H, D, dtype=q_dtype)
    v = torch.ones(1, 64, H, D, dtype=q_dtype)
    g = torch.ones(1, 64, H, D, dtype=g_dtype)
    beta = torch.ones(1, 64, H, dtype=torch.bfloat16)
    cu = torch.tensor([0, 64], dtype=torch.long)

    use_gate = route in ('c32-mixed-raw-g-rejected', 'lower-bound-without-safe-gate', 'dt-bias-2d')
    dt_bias = torch.ones(H, D) if route == 'dt-bias-2d' else (torch.ones(H * D) if use_gate else None)
    chunk_size = 32 if route in ('c32-fp32-rejected', 'c32-mixed-raw-g-rejected') else 64

    with torch.set_grad_enabled(route == 'missing-bwd-symbol'):
        result = chunk_kda(
            q=q,
            k=q,
            v=v,
            g=g,
            beta=beta,
            use_gate_in_kernel=use_gate,
            safe_gate=False,
            lower_bound=-2.0 if route == 'lower-bound-without-safe-gate' else None,
            cu_seqlens=cu if route == 'use-graph' else None,
            cp_context=FLACPContext(cu_seqlens=cu) if route == 'cp-context' else None,
            use_graph=route == 'use-graph',
            max_num_seqs=1 if route == 'use-graph' else None,
            A_log=torch.ones(H) if use_gate else None,
            dt_bias=dt_bias,
            chunk_size=chunk_size,
        )
    assert result[0] is v
    assert result[1] is None
    assert calls == ['ascendc' if route == 'accepted' else 'triton']


@pytest.mark.skipif(backends._DISPATCH_DISABLED, reason='Backend dispatch was disabled before import')
@pytest.mark.parametrize(
    'route',
    ['accepted', 'disabled', 'unavailable', 'non-npu-device', 'a5-rejected'],
)
def test_ascendc_kda_dispatch_selection(monkeypatch, route: str):
    _run_ascendc_kda_dispatch_case(monkeypatch, route)


@pytest.mark.skipif(backends._DISPATCH_DISABLED, reason='Backend dispatch was disabled before import')
@pytest.mark.parametrize(
    'route',
    [
        'c32-fp32-rejected',
        'c32-mixed-raw-g-rejected',
        'lower-bound-without-safe-gate',
        'heads-over-128',
        'dt-bias-2d',
        'fp64-g',
    ],
)
def test_ascendc_kda_dispatch_envelope(monkeypatch, route: str):
    _run_ascendc_kda_dispatch_case(monkeypatch, route)


@pytest.mark.skipif(backends._DISPATCH_DISABLED, reason='Backend dispatch was disabled before import')
@pytest.mark.parametrize(
    'route',
    ['missing-fwd-symbol', 'missing-bwd-symbol', 'use-graph', 'cp-context', 'kv192'],
)
def test_ascendc_kda_dispatch_deferrals(monkeypatch, route: str):
    _run_ascendc_kda_dispatch_case(monkeypatch, route)


@pytest.mark.skipif(
    backends._DISPATCH_DISABLED or not backends.AscendCBackend.is_available(),
    reason='Requires enabled dispatch on NPU with fla_npu installed',
)
def test_ascendc_kda_live_npu_parity(monkeypatch):
    from fla.ops.kda.backends.ascendc import AscendCKDABackend
    from fla.ops.utils.index import prepare_chunk_indices_static
    from fla.utils import ascendc as ascendc_utils

    torch.manual_seed(42)
    is_arch22 = ascendc_utils.get_npu_arch(torch.device(device)) == 'arch22'
    monkeypatch.setenv('FLA_KDA_ASCENDC', '1')
    monkeypatch.setenv('FLA_GRAPH_ASCENDC', '1')

    ascendc_hits = []
    orig_chunk = AscendCKDABackend.chunk_kda

    def spy_chunk(self, *args, **kwargs):
        ascendc_hits.append('chunk_kda')
        return orig_chunk(self, *args, **kwargs)

    monkeypatch.setattr(AscendCKDABackend, 'chunk_kda', spy_chunk)

    def check_case(
        D: int,
        chunk_size: int,
        dtype: torch.dtype,
        *,
        use_gate: bool = False,
        safe_gate: bool = False,
        lower_bound: float | None = None,
        cu_seqlens_cpu: torch.Tensor | None = None,
        expect_ascendc: bool,
    ):
        q = F.normalize(torch.randn(1, 64, 2, D, dtype=dtype, device=device), dim=-1)
        k = F.normalize(torch.randn(1, 64, 2, D, dtype=dtype, device=device), dim=-1)
        v = torch.randn(1, 64, 2, D, dtype=dtype, device=device)
        if use_gate:
            g = torch.randn(1, 64, 2, D, dtype=dtype, device=device)
        else:
            g = F.logsigmoid(torch.randn(1, 64, 2, D, dtype=torch.float32, device=device))
        beta = torch.rand(1, 64, 2, dtype=dtype, device=device)
        A_log = torch.log(torch.empty(2, dtype=torch.float32, device=device).uniform_(1, 8)) if use_gate else None
        dt_bias = torch.randn(2 * D, dtype=torch.float32, device=device) if use_gate else None
        do = torch.randn_like(v)

        ref_t = [t.detach().clone().requires_grad_(True) for t in (q, k, v, g, beta)]
        ref_A = A_log.detach().clone().requires_grad_(True) if use_gate else None
        ref_b = dt_bias.detach().clone().requires_grad_(True) if use_gate else None
        if use_gate:
            if lower_bound is not None:
                ref_g = naive_kda_lowerbound_gate(ref_t[3], ref_A, ref_b, lower_bound=lower_bound)
            else:
                ref_g = naive_kda_gate(ref_t[3], ref_A, ref_b)
        else:
            ref_g = ref_t[3]
        ref_o, _ = naive_recurrent_kda(ref_t[0], ref_t[1], ref_t[2], ref_g, ref_t[4])
        (ref_o * do).sum().backward()

        tri_t = [t.detach().clone().requires_grad_(True) for t in (q, k, v, g, beta)]
        tri_A = A_log.detach().clone().requires_grad_(True) if use_gate else None
        tri_b = dt_bias.detach().clone().requires_grad_(True) if use_gate else None
        ascendc_hits.clear()
        o, _ = chunk_kda(
            *tri_t,
            use_gate_in_kernel=use_gate,
            safe_gate=safe_gate,
            lower_bound=lower_bound,
            A_log=tri_A,
            dt_bias=tri_b,
            cu_seqlens=None,
            cu_seqlens_cpu=cu_seqlens_cpu,
            chunk_size=chunk_size,
        )
        (o * do).sum().backward()

        assert_close('o', ref_o, o, 0.005)
        for name, rt, tt in zip(('dq', 'dk', 'dv', 'dg', 'db'), ref_t, tri_t):
            assert_close(name, rt.grad, tt.grad, 0.01)
        if use_gate:
            assert_close('dA', ref_A.grad, tri_A.grad, 0.01)
            assert_close('dbias', ref_b.grad, tri_b.grad, 0.01)
        assert ascendc_hits == (['chunk_kda'] if (expect_ascendc and is_arch22) else [])

    # accepted A2/A3 paths (C64, C32 BF16, stale cu_seqlens_cpu with cu_seqlens=None, ignored lower_bound)
    check_case(64, 64, torch.bfloat16, expect_ascendc=True)
    check_case(64, 32, torch.bfloat16, expect_ascendc=True)
    check_case(64, 64, torch.bfloat16, cu_seqlens_cpu=torch.tensor([0, 32, 64]), expect_ascendc=True)
    check_case(64, 64, torch.bfloat16, use_gate=False, safe_gate=False, lower_bound=1.0, expect_ascendc=True)

    # fallback paths (K=V=192, C32 FP32, lower_bound without safe_gate)
    check_case(192, 64, torch.bfloat16, expect_ascendc=False)
    check_case(64, 32, torch.float32, expect_ascendc=False)
    check_case(64, 64, torch.bfloat16, use_gate=True, safe_gate=False, lower_bound=-2.0, expect_ascendc=False)

    # recurrent 3D beta (AscendC on A2/A3), 4D headwise beta (fallback), and unsupported arch (fallback)
    import fla_npu.ops.ascendc as fla_npu_ascendc
    import fla_npu.ops.triton as fla_npu_triton

    rec_hits = []
    orig_rec = fla_npu_ascendc.recurrent_kda

    def spy_rec(*args, **kwargs):
        rec_hits.append('recurrent_kda')
        return orig_rec(*args, **kwargs)

    monkeypatch.setattr(fla_npu_ascendc, 'recurrent_kda', spy_rec)

    q = F.normalize(torch.randn(1, 64, 2, 64, dtype=torch.bfloat16, device=device), dim=-1)
    k = F.normalize(torch.randn(1, 64, 2, 64, dtype=torch.bfloat16, device=device), dim=-1)
    v = torch.randn(1, 64, 2, 64, dtype=torch.bfloat16, device=device)
    g = F.logsigmoid(torch.randn(1, 64, 2, 64, dtype=torch.float32, device=device))
    beta = torch.rand(1, 64, 2, dtype=torch.bfloat16, device=device)
    ref_o, _ = naive_recurrent_kda(q, k, v, g, beta)
    rec_hits.clear()
    rec_o, _ = fused_recurrent_kda(q, k, v, g, beta, inplace_final_state=False)
    assert_close('recurrent_3d_beta', ref_o, rec_o, 0.005)
    assert rec_hits == (['recurrent_kda'] if is_arch22 else [])

    beta_4d = torch.rand(1, 64, 2, 64, dtype=torch.bfloat16, device=device)
    with monkeypatch.context() as mp:
        mp.setenv('FLA_ASCENDC', '0')
        mp.setenv('FLA_KDA_ASCENDC', '0')
        ref_o_4d, _ = fused_recurrent_kda(q, k, v, g, beta_4d, inplace_final_state=False)
    rec_hits.clear()
    rec_o_4d, _ = fused_recurrent_kda(q, k, v, g, beta_4d, inplace_final_state=False)
    assert_close('recurrent_4d_beta', ref_o_4d, rec_o_4d, 0.005)
    assert rec_hits == []

    with monkeypatch.context() as mp:
        mp.setattr(ascendc_utils, 'get_npu_arch', lambda _dev: 'arch35')
        rec_hits.clear()
        rec_o_a5, _ = fused_recurrent_kda(q, k, v, g, beta, inplace_final_state=False)
    assert_close('recurrent_3d_beta_a5_fallback', ref_o, rec_o_a5, 0.005)
    assert rec_hits == []

    # static graph index builder matches CPU reference element-for-element including trailing (-1, 0) padding
    idx_hits = []
    orig_static_idx = fla_npu_triton.prepare_chunk_indices_static

    def spy_static_idx(*args, **kwargs):
        idx_hits.append('prepare_chunk_indices_static')
        return orig_static_idx(*args, **kwargs)

    monkeypatch.setattr(fla_npu_triton, 'prepare_chunk_indices_static', spy_static_idx)
    cu_cpu = torch.tensor([0, 32, 64, 64], dtype=torch.int64)
    ref_idx, ref_off = prepare_chunk_indices_static(cu_cpu, 64, 3)
    idx_hits.clear()
    idx, off = prepare_chunk_indices_static(cu_cpu.to(device), 64, 3)
    assert torch.equal(idx.cpu(), ref_idx) and torch.equal(off.cpu(), ref_off)
    assert idx[-1].cpu().tolist() == [-1, 0]
    assert idx_hits == (['prepare_chunk_indices_static'] if is_arch22 else [])


def test_ascendc_varlen_graph_routing(monkeypatch):
    """With FLA_ASCENDC=1, eager hits AscendC chunk_kda while graph capture falls back and calls NPU static index."""
    from fla import backends
    from fla.utils import ascendc as ascendc_utils

    if not IS_NPU or backends._DISPATCH_DISABLED or not backends.AscendCBackend.is_available():
        pytest.skip('Requires enabled dispatch on Ascend NPU with fla_npu installed')
    if ascendc_utils.get_npu_arch(torch.device(device)) != 'arch22':
        pytest.skip('Requires Ascend A2/A3 (arch22)')

    import fla_npu.ops.triton as fla_npu_triton

    from fla.ops.kda.backends.ascendc import AscendCKDABackend

    monkeypatch.setenv('FLA_TILELANG', '0')
    monkeypatch.setenv('FLA_ASCENDC', '1')
    monkeypatch.delenv('FLA_KDA_ASCENDC', raising=False)
    monkeypatch.delenv('FLA_GRAPH_ASCENDC', raising=False)

    chunk_hits = []
    orig_chunk = AscendCKDABackend.chunk_kda

    def spy_chunk(self, *args, **kwargs):
        chunk_hits.append('chunk_kda')
        return orig_chunk(self, *args, **kwargs)

    idx_hits = []
    orig_static_idx = fla_npu_triton.prepare_chunk_indices_static

    def spy_static_idx(*args, **kwargs):
        idx_hits.append('prepare_chunk_indices_static')
        return orig_static_idx(*args, **kwargs)

    monkeypatch.setattr(AscendCKDABackend, 'chunk_kda', spy_chunk)
    monkeypatch.setattr(fla_npu_triton, 'prepare_chunk_indices_static', spy_static_idx)

    T, N, H, K, V, dtype = 256, 4, 2, 64, 64, torch.bfloat16

    def make_inputs(seed: int):
        gen = torch.Generator(device).manual_seed(seed)
        q = torch.randn(1, T, H, K, dtype=dtype, device=device, generator=gen).requires_grad_(True)
        k = torch.randn(1, T, H, K, dtype=dtype, device=device, generator=gen).requires_grad_(True)
        v = torch.randn(1, T, H, V, dtype=dtype, device=device, generator=gen).requires_grad_(True)
        g = torch.randn(1, T, H, K, dtype=dtype, device=device, generator=gen).requires_grad_(True)
        beta = torch.rand(1, T, H, dtype=dtype, device=device, generator=gen).sigmoid().requires_grad_(True)
        h0 = torch.randn(N, H, K, V, dtype=torch.float32, device=device, generator=gen).requires_grad_(True)
        A_log = torch.log(
            torch.empty(H, dtype=torch.float32, device=device).uniform_(1, 16, generator=gen)
        ).requires_grad_(True)
        dt_bias = torch.randn(H * K, dtype=torch.float32, device=device, generator=gen).requires_grad_(True)
        return (q, k, v, g, beta, h0, A_log, dt_bias)

    def run(tensors, cu: torch.Tensor, use_graph: bool):
        q, k, v, g, beta, h0, A_log, dt_bias = tensors
        return chunk_kda(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=h0,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            safe_gate=True,
            lower_bound=-5.0,
            cu_seqlens=cu,
            use_graph=use_graph,
            max_num_seqs=N if use_graph else None,
            A_log=A_log,
            dt_bias=dt_bias,
            chunk_size=64,
        )

    cu_static = torch.tensor([0, 64, 128, 192, 256], dtype=torch.long, device=device)
    sample = make_inputs(seed=0)
    chunk_hits.clear()
    idx_hits.clear()
    graphed = torch.npu.make_graphed_callables(
        lambda *args: run(args[:-1], args[-1], use_graph=True),
        sample + (cu_static,),
        allow_unused_input=True,
    )
    assert chunk_hits == [], f'Expected graph capture to fall back from AscendC chunk_kda, got {chunk_hits}'
    assert len(idx_hits) >= 1, 'Expected graph capture to call fla_npu.ops.triton.prepare_chunk_indices_static'

    cu_ref = torch.tensor([0, 75, 150, 210, 256], dtype=torch.long, device=device)
    fresh = make_inputs(seed=17)
    do = torch.randn(1, T, H, V, dtype=dtype, device=device)
    dht = torch.randn(N, H, K, V, dtype=torch.float32, device=device)

    chunk_hits.clear()
    out_graph = graphed(*fresh, cu_ref)
    ((out_graph[0] * do).sum() + (out_graph[1] * dht).sum()).backward()
    torch.npu.synchronize()
    assert chunk_hits == []

    ref_in = tuple(t.detach().clone().requires_grad_(True) for t in fresh)
    chunk_hits.clear()
    idx_hits.clear()
    out_eager = run(ref_in, cu_ref, use_graph=False)
    ((out_eager[0] * do).sum() + (out_eager[1] * dht).sum()).backward()
    torch.npu.synchronize()
    assert chunk_hits == ['chunk_kda']
    assert idx_hits == []
    assert_close('o', out_eager[0], out_graph[0], 0.005)
    assert_close('ht', out_eager[1], out_graph[1], 0.005)
    for name, ref_t, got_t in zip(('dq', 'dk', 'dv', 'dg', 'db', 'dh0', 'dA', 'dbias'), ref_in, fresh):
        assert_close(name, ref_t.grad, got_t.grad, 0.01)


def test_ascendc_kda_large_shape_parity(monkeypatch):
    """Opt-in A2/A3 large-shape regression for #1531: (B,T,H,D)=(1,8192,96,128) with all 6 combined flags."""
    from fla import backends
    from fla.utils import ascendc as ascendc_utils

    if os.environ.get('FLA_ASCENDC_LARGE_TEST', '0') != '1':
        pytest.skip('Set FLA_ASCENDC_LARGE_TEST=1 to run the (1, 8192, 96, 128) AscendC parity test')
    if not IS_NPU or backends._DISPATCH_DISABLED or not backends.AscendCBackend.is_available():
        pytest.skip('Requires enabled dispatch on Ascend NPU with fla_npu installed')
    if ascendc_utils.get_npu_arch(torch.device(device)) != 'arch22':
        pytest.skip('Requires Ascend A2/A3 (arch22)')

    from fla.ops.kda.backends.ascendc import AscendCKDABackend

    B, T, H, D = 1, 8192, 96, 128
    torch.manual_seed(42)
    q = torch.randn(B, T, H, D, dtype=torch.bfloat16, device=device)
    k = torch.randn(B, T, H, D, dtype=torch.bfloat16, device=device)
    v = torch.randn(B, T, H, D, dtype=torch.bfloat16, device=device)
    g = torch.randn(B, T, H, D, dtype=torch.bfloat16, device=device)
    beta = torch.randn(B, T, H, dtype=torch.float32, device=device)
    A_log = torch.log(torch.empty(H, dtype=torch.float32, device=device).uniform_(1, 16))
    dt_bias = torch.randn(H * D, dtype=torch.float32, device=device)
    do = torch.randn_like(v)
    dht = torch.randn(B, H, D, D, dtype=torch.float32, device=device)

    kwargs = dict(
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        safe_gate=True,
        disable_recompute=True,
        lower_bound=-5.0,
        chunk_size=64,
    )

    ref_in = [t.detach().clone().requires_grad_(True) for t in (q, k, v, g, beta, A_log, dt_bias)]
    with monkeypatch.context() as mp:
        mp.setenv('FLA_ASCENDC', '0')
        mp.setenv('FLA_KDA_ASCENDC', '0')
        ref_o, ref_ht = chunk_kda(
            ref_in[0], ref_in[1], ref_in[2], ref_in[3], ref_in[4],
            A_log=ref_in[5], dt_bias=ref_in[6], **kwargs,
        )
        ((ref_o * do).sum() + (ref_ht * dht).sum()).backward()

    hits = []
    orig_chunk = AscendCKDABackend.chunk_kda

    def spy_chunk(self, *args, **kw):
        hits.append('chunk_kda')
        return orig_chunk(self, *args, **kw)

    monkeypatch.setattr(AscendCKDABackend, 'chunk_kda', spy_chunk)
    monkeypatch.setenv('FLA_KDA_ASCENDC', '1')
    asc_in = [t.detach().clone().requires_grad_(True) for t in (q, k, v, g, beta, A_log, dt_bias)]
    asc_o, asc_ht = chunk_kda(
        asc_in[0], asc_in[1], asc_in[2], asc_in[3], asc_in[4],
        A_log=asc_in[5], dt_bias=asc_in[6], **kwargs,
    )
    ((asc_o * do).sum() + (asc_ht * dht).sum()).backward()

    assert hits == ['chunk_kda']
    assert_close('o', ref_o, asc_o, 0.005)
    assert_close('ht', ref_ht, asc_ht, 0.005)
    for name, rt, at in zip(('dq', 'dk', 'dv', 'dg', 'db', 'dA', 'dbias'), ref_in, asc_in):
        assert_close(name, rt.grad, at.grad, 0.01)
