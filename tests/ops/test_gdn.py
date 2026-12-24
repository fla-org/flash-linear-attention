# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import inspect
import os

import pytest
import torch
import torch.nn.functional as F
import triton
from einops import repeat

from fla import backends
from fla.ops.common.chunk_o import chunk_bwd_dqkwg
from fla.ops.gated_delta_rule import (
    chunk_gated_delta_rule,
    fused_gdn_gate,
    fused_recurrent_gated_delta_rule,
    naive_chunk_gated_delta_rule,
    naive_gdn_gate,
    naive_recurrent_gated_delta_rule,
)
from fla.ops.gated_delta_rule.backends.flash_qla import FlashQLABackend
from fla.ops.gated_delta_rule.chunk_bwd_wy import chunk_gated_delta_rule_bwd_wy
from fla.ops.gated_delta_rule.chunk_fwd_wy import chunk_gated_delta_rule_fwd_wy
from fla.ops.gated_delta_rule.fused_recurrent import fused_recurrent_gated_delta_rule_fwd
from fla.utils import (
    IS_AMD,
    IS_INTEL_ALCHEMIST,
    IS_NPU,
    IS_NVIDIA,
    IS_NVIDIA_HOPPER,
    IS_NVIDIA_SM100,
    IS_NVIDIA_SM120,
    assert_close,
    device,
)

SKIP_FLASH_QLA = pytest.mark.skipif(
    device == 'cpu'
    or not FlashQLABackend.is_available()
    or os.environ.get('FLA_DISABLE_BACKEND_DISPATCH') == '1'
    or not (IS_NVIDIA_HOPPER or IS_NVIDIA_SM100),
    reason='FlashQLA backward tests require SM90/SM100 GPU, the flash_qla package, and backend dispatch',
)
SKIP_FLASH_QLA_FWD = pytest.mark.skipif(
    device == 'cpu'
    or not FlashQLABackend.is_available()
    or os.environ.get('FLA_DISABLE_BACKEND_DISPATCH') == '1'
    or not (IS_NVIDIA_HOPPER or IS_NVIDIA_SM100 or IS_NVIDIA_SM120),
    reason='FlashQLA forward tests require SM90/SM100/SM120 GPU, the flash_qla package, and backend dispatch',
)
FLASH_QLA_RTOL = 0.008


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'K', 'V', 'scale', 'gate_logit_normalizer', 'chunk_size', 'dtype'),
    [
        pytest.param(
            *test,
            id='B{}-T{}-H{}-HV{}-K{}-V{}-scale{}-gate_logit_normalizer{}-chunk_size{}-{}'.format(*test),
        )
        for test in [
            (1, 64, 1, 1, 64, 64, 1.0, 1.0, 64, torch.float32),
            (2, 160, 3, 3, 60, 100, 1.0, 1.0, 32, torch.float32),
            (4, 512, 4, 4, 128, 128, 0.1, 10.0, 64, torch.float32),
            (2, 256, 2, 4, 64, 64, 1.0, 1.0, 16, torch.float32),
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
    q = F.normalize(torch.rand(B, T, H, K, dtype=dtype, device=device), p=2, dim=-1)
    k = F.normalize(torch.rand(B, T, H, K, dtype=dtype, device=device), p=2, dim=-1)
    v = torch.rand(B, T, HV, V, dtype=dtype, device=device)
    g = F.logsigmoid(torch.randn(B, T, HV, dtype=torch.float32, device=device)) / gate_logit_normalizer
    beta = torch.randn(B, T, HV, dtype=dtype, device=device).sigmoid()
    h0 = torch.randn(B, HV, K, V, dtype=torch.float32, device=device)

    q_exp = repeat(q, 'b t h d -> b t (h g) d', g=HV // H)
    k_exp = repeat(k, 'b t h d -> b t (h g) d', g=HV // H)
    ref, ref_ht = naive_recurrent_gated_delta_rule(
        q=q_exp,
        k=k_exp,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=h0,
        output_final_state=True,
    )
    tri, tri_ht = naive_chunk_gated_delta_rule(
        q=q_exp,
        k=k_exp,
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


@pytest.mark.parametrize(
    ('B', 'T', 'HV', 'has_dt_bias', 'gate_scale', 'grad_scale', 'dtype'),
    [
        pytest.param(
            *test,
            id='B{}-T{}-HV{}-has_dt_bias{}-gate_scale{}-grad_scale{}-{}'.format(*test),
        )
        for test in [
            (1, 1, 2, False, 1.0, 1.0, torch.float32),
            (1, 33, 2, False, 1.0, 1.0, torch.float32),
            (2, 64, 4, True, 1.0, 1e-8, torch.float32),
            (2, 64, 4, True, 1.0, 1.0, torch.float16),
            (4, 128, 16, False, 1.0, 1e-8, torch.float16),
            (4, 128, 8, True, 1.0, 1.0, torch.bfloat16),
            (4, 128, 8, True, 1.0, 1e-8, torch.bfloat16),
            # saturated raw gate inputs
            (2, 64, 8, True, 50.0, 1.0, torch.bfloat16),
        ]
    ],
)
def test_gate(
    B: int,
    T: int,
    HV: int,
    has_dt_bias: bool,
    gate_scale: float,
    grad_scale: float,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    g = (torch.randn(B, T, HV, dtype=dtype, device=device) * gate_scale).requires_grad_(True)
    A_log = torch.log(torch.empty(HV, dtype=torch.float32, device=device).uniform_(1, 16)).requires_grad_(True)
    dt_bias = torch.randn(HV, dtype=torch.float32, device=device, requires_grad=True) if has_dt_bias else None
    do = torch.randn(B, T, HV, dtype=torch.float32, device=device) * grad_scale

    ref = naive_gdn_gate(g=g, A_log=A_log, dt_bias=dt_bias)
    tri = fused_gdn_gate(g=g, A_log=A_log, dt_bias=dt_bias)

    inputs = [t for t in (g, A_log, dt_bias) if t is not None]
    ref_grads = torch.autograd.grad((ref * do).sum(), inputs)
    tri_grads = torch.autograd.grad((tri * do).sum(), inputs)

    assert torch.isfinite(tri).all()
    assert all(torch.isfinite(grad).all() for grad in tri_grads)
    assert_close('o', ref, tri, 1e-4)
    assert_close('dg', ref_grads[0], tri_grads[0], 1e-4)
    assert_close('dA', ref_grads[1], tri_grads[1], 1e-4)
    if has_dt_bias:
        assert_close('dbias', ref_grads[2] / grad_scale, tri_grads[2] / grad_scale, 1e-4)


@pytest.mark.parametrize(
    (
        'B',
        'T',
        'H',
        'HV',
        'D',
        'scale',
        'gate_logit_normalizer',
        'has_initial_state',
        'output_final_state',
        'use_qk_l2norm_in_kernel',
        'use_gate_in_kernel',
        'use_beta_sigmoid_in_kernel',
        'allow_neg_eigval',
        'has_dt_bias',
        'has_beta',
        'dtype',
    ),
    [
        pytest.param(
            *test,
            id=(
                'B{}-T{}-H{}-HV{}-D{}-scale{}-gate_logit_normalizer{}-has_initial_state{}'
                '-output_final_state{}-use_qk_l2norm{}-use_gate{}-use_beta_sigmoid{}'
                '-allow_neg_eigval{}-has_dt_bias{}-has_beta{}-{}'
            ).format(*test),
        )
        for test in [
            (1, 63, 1, 1, 64, 1.0, 1.0, True, True, True, False, False, False, False, True, torch.float32),
            # single-token decode with grouped value heads and omitted initial/final state
            (16, 1, 4, 12, 128, 1.0, 1.0, False, False, True, True, True, False, True, True, torch.float16),
            # non-power-of-2 head dim exercises masked gk/gv tail loads against poisoned trailing storage
            (2, 500, 4, 4, 60, 1.0, 1.0, True, True, True, False, False, False, False, True, torch.float32),
            (2, 1000, 2, 8, 128, 1.0, 0.1, True, True, True, False, False, False, False, True, torch.float32),
            # beta=None defaults to ones sized by HV under grouped value attention
            (2, 64, 2, 4, 64, 1.0, 1.0, False, True, False, False, False, False, False, False, torch.float32),
            (2, 512, 2, 4, 64, 0.1, 1.0, True, True, True, True, False, False, True, True, torch.float16),
            (3, 1000, 2, 8, 128, 1.0, 1.0, True, True, True, True, False, False, False, True, torch.float16),
            (2, 512, 2, 4, 64, 0.1, 1.0, True, True, True, False, True, True, False, True, torch.float16),
            (4, 1024, 4, 4, 128, 0.1, 1.0, True, True, True, True, True, True, True, True, torch.bfloat16),
            (4, 2048, 4, 4, 64, 0.1, 10.0, True, True, True, False, False, False, False, True, torch.float16),
        ]
    ],
)
def test_fused_recurrent(
    B: int,
    T: int,
    H: int,
    HV: int,
    D: int,
    scale: float,
    gate_logit_normalizer: float,
    has_initial_state: bool,
    output_final_state: bool,
    use_qk_l2norm_in_kernel: bool,
    use_gate_in_kernel: bool,
    use_beta_sigmoid_in_kernel: bool,
    allow_neg_eigval: bool,
    has_dt_bias: bool,
    has_beta: bool,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    q = torch.randn(B, T, H, D, dtype=dtype, device=device)
    k = torch.randn(B, T, H, D, dtype=dtype, device=device)
    v = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    A_log = (
        torch.log(torch.empty(HV, dtype=torch.float32, device=device).uniform_(1, 16))
        if use_gate_in_kernel
        else None
    )
    dt_bias = torch.randn(HV, dtype=torch.float32, device=device) if use_gate_in_kernel and has_dt_bias else None
    if use_gate_in_kernel:
        g = torch.randn(B, T, HV, dtype=torch.float32, device=device)
        g_ref = naive_gdn_gate(g=g, A_log=A_log, dt_bias=dt_bias)
    else:
        g = F.logsigmoid(torch.rand(B, T, HV, dtype=torch.float32, device=device)) / gate_logit_normalizer
        g_ref = g

    if not has_beta:
        beta_tri = None
        beta_ref = torch.ones(B, T, HV, dtype=torch.float32, device=device)
    elif use_beta_sigmoid_in_kernel:
        beta_tri = torch.randn(B, T, HV, dtype=dtype, device=device)
        beta_ref = beta_tri.float().sigmoid() * (2 if allow_neg_eigval else 1)
    else:
        beta_tri = torch.rand(B, T, HV, dtype=dtype, device=device).sigmoid()
        beta_ref = beta_tri
    h0 = torch.randn(B, HV, D, D, dtype=torch.float32, device=device) if has_initial_state else None

    qn = F.normalize(q.float(), p=2, dim=-1).to(dtype)
    kn = F.normalize(k.float(), p=2, dim=-1).to(dtype)
    ref, ref_ht = naive_recurrent_gated_delta_rule(
        q=repeat(qn, 'b t h d -> b t (h g) d', g=HV // H),
        k=repeat(kn, 'b t h d -> b t (h g) d', g=HV // H),
        v=v,
        g=g_ref,
        beta=beta_ref,
        scale=scale,
        initial_state=h0.clone() if h0 is not None else None,
        output_final_state=output_final_state,
    )
    tri, tri_ht = fused_recurrent_gated_delta_rule(
        q=q if use_qk_l2norm_in_kernel else qn,
        k=k if use_qk_l2norm_in_kernel else kn,
        v=v,
        g=g,
        beta=beta_tri,
        scale=scale,
        initial_state=h0.clone() if h0 is not None else None,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        A_log=A_log,
        dt_bias=dt_bias,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
    )
    assert torch.isfinite(tri).all()
    assert_close('o', ref, tri, 0.005)
    if output_final_state:
        assert torch.isfinite(tri_ht).all()
        assert_close('ht', ref_ht, tri_ht, 0.005)
    else:
        assert tri_ht is None

    if not use_gate_in_kernel and has_beta and triton.next_power_of_2(D) != D:
        numel = B * T * HV * D
        for name in ('gk', 'gv'):
            storage = torch.full((numel + 64,), float('nan'), device=device)
            gg = storage[:numel].view(B, T, HV, D)
            gg.copy_(g.detach()[..., None].expand(B, T, HV, D))
            tri_g, tri_g_ht = fused_recurrent_gated_delta_rule(
                q=q if use_qk_l2norm_in_kernel else qn,
                k=k if use_qk_l2norm_in_kernel else kn,
                v=v,
                **{name: gg},
                beta=beta_tri,
                scale=scale,
                initial_state=h0.clone() if h0 is not None else None,
                output_final_state=output_final_state,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            )
            assert_close(name, ref, tri_g, 0.002)
            if output_final_state:
                assert_close(f'{name}_ht', ref_ht, tri_g_ht, 0.002)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'D', 'scale', 'gate_logit_normalizer', 'dtype'),
    [
        pytest.param(*test, id='B{}-T{}-H{}-HV{}-D{}-scale{}-gate_logit_normalizer{}-{}'.format(*test))
        for test in [
            (1, 63, 1, 1, 64, 1.0, 1.0, torch.float32),
            (2, 500, 4, 4, 60, 1.0, 1.0, torch.float32),
            (2, 1000, 2, 8, 128, 1.0, 0.1, torch.float32),
            (2, 256, 2, 4, 64, 0.5, 1.0, torch.bfloat16),
        ]
    ],
)
def test_fused_recurrent_state_v_first(
    B: int,
    T: int,
    H: int,
    HV: int,
    D: int,
    scale: float,
    gate_logit_normalizer: float,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    q = torch.randn(B, T, H, D, dtype=dtype, device=device)
    k = torch.randn(B, T, H, D, dtype=dtype, device=device)
    v = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    beta = torch.rand(B, T, HV, dtype=dtype, device=device).sigmoid()
    g = F.logsigmoid(torch.rand(B, T, HV, dtype=torch.float32, device=device)) / gate_logit_normalizer
    h0_kv = torch.randn(B, HV, D, D, dtype=torch.float32, device=device)
    h0_vk = h0_kv.transpose(-1, -2).contiguous()

    ref, ref_ht = fused_recurrent_gated_delta_rule(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        scale=scale,
        initial_state=h0_kv.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        state_v_first=False,
    )
    tri, tri_ht = fused_recurrent_gated_delta_rule(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        scale=scale,
        initial_state=h0_vk.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        state_v_first=True,
    )
    assert_close('o', ref, tri, 1e-4)
    assert_close('ht', ref_ht, tri_ht.transpose(-1, -2), 1e-4)


@pytest.mark.smoke
@pytest.mark.parametrize(
    (
        'H',
        'HV',
        'D',
        'use_gate_in_kernel',
        'has_dt_bias',
        'inplace_final_state',
        'state_v_first',
        'cu_seqlens',
        'dtype',
    ),
    [
        pytest.param(
            *test,
            id=(
                'H{}-HV{}-D{}-use_gate{}-has_dt_bias{}-inplace_final_state{}'
                '-state_v_first{}-cu_seqlens{}-{}'
            ).format(*test),
        )
        for test in [
            (2, 2, 64, True, True, False, False, [0, 15, 100, 300], torch.float16),
            # empty segments at start, middle, and end preserve their initial states
            (2, 4, 60, False, False, True, True, [0, 0, 15, 15, 100, 100], torch.bfloat16),
            (2, 4, 64, True, False, False, False, [0, 256, 500, 1000], torch.float16),
            (4, 4, 128, True, True, True, False, [0, 15, 100, 300, 1200, 2000], torch.float16),
            (2, 4, 100, False, False, True, True, [0, 1, 63, 160], torch.float32),
        ]
    ],
)
def test_fused_recurrent_varlen(
    H: int,
    HV: int,
    D: int,
    use_gate_in_kernel: bool,
    has_dt_bias: bool,
    inplace_final_state: bool,
    state_v_first: bool,
    cu_seqlens: list[int],
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    T = cu_seqlens[-1]
    capacity = T + 4
    N = len(cu_seqlens) - 1
    q = torch.randn(1, capacity, H, D, dtype=dtype, device=device)
    k = torch.randn(1, capacity, H, D, dtype=dtype, device=device)
    v = torch.randn(1, capacity, HV, D, dtype=dtype, device=device)
    beta = torch.rand(1, capacity, HV, dtype=dtype, device=device).sigmoid()
    A_log = (
        torch.log(torch.empty(HV, dtype=torch.float32, device=device).uniform_(1, 16))
        if use_gate_in_kernel
        else None
    )
    dt_bias = torch.randn(HV, dtype=torch.float32, device=device) if use_gate_in_kernel and has_dt_bias else None
    if use_gate_in_kernel:
        g = torch.randn(1, capacity, HV, dtype=torch.float32, device=device)
        g_ref = naive_gdn_gate(g=g, A_log=A_log, dt_bias=dt_bias)
    else:
        g = F.logsigmoid(torch.rand(1, capacity, HV, dtype=torch.float32, device=device))
        g_ref = g
    h0 = torch.randn(N, HV, D, D, dtype=torch.float32, device=device)

    qn = F.normalize(q.float(), p=2, dim=-1).to(dtype)
    kn = F.normalize(k.float(), p=2, dim=-1).to(dtype)
    expected_output = torch.zeros_like(v)
    expected_states = []
    for i, (bos, eos) in enumerate(zip(cu_seqlens[:-1], cu_seqlens[1:])):
        if bos == eos:
            expected_states.append(h0[i:i + 1].clone())
            continue
        o_i, ht_i = naive_recurrent_gated_delta_rule(
            q=repeat(qn[:, bos:eos], 'b t h d -> b t (h g) d', g=HV // H),
            k=repeat(kn[:, bos:eos], 'b t h d -> b t (h g) d', g=HV // H),
            v=v[:, bos:eos],
            g=g_ref[:, bos:eos],
            beta=beta[:, bos:eos],
            initial_state=h0[i:i + 1],
            output_final_state=True,
        )
        expected_output[:, bos:eos] = o_i
        expected_states.append(ht_i)

    state_pool = h0.transpose(-1, -2).contiguous() if state_v_first else h0.clone()
    cu_seqlens_t = torch.tensor(cu_seqlens, device=device, dtype=torch.int32)
    if inplace_final_state:
        out = torch.empty_like(v)
        output, state = fused_recurrent_gated_delta_rule_fwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=D ** -0.5,
            initial_state=state_pool,
            output_final_state=False,
            inplace_final_state=True,
            use_qk_l2norm_in_kernel=True,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens_t,
            out=out,
        )
        assert output.data_ptr() == out.data_ptr()
        assert state.data_ptr() == state_pool.data_ptr()
    else:
        output, state = fused_recurrent_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=state_pool,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=use_gate_in_kernel,
            A_log=A_log,
            dt_bias=dt_bias,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens_t,
        )
        assert torch.equal(state_pool.transpose(-1, -2) if state_v_first else state_pool, h0)
    assert_close('o', expected_output[:, :T], output[:, :T], 0.005)
    assert_close('ht', torch.cat(expected_states, dim=0), state.transpose(-1, -2) if state_v_first else state, 0.005)


def test_chunk_invalid_args():
    q = F.normalize(torch.randn(1, 64, 4, 64, dtype=torch.float32, device=device), dim=-1)
    v = torch.randn(1, 64, 4, 64, dtype=torch.float32, device=device)
    g = F.logsigmoid(torch.randn(1, 64, 4, dtype=torch.float32, device=device))
    beta = torch.rand(1, 64, 4, dtype=torch.float32, device=device)
    cu_seqlens = torch.tensor([0, 32, 64], dtype=torch.long, device=device)

    for bad_beta_shape in ((1, 64, 4, 64), (1, 64, 3)):
        with pytest.raises(ValueError, match='beta must have shape'):
            chunk_gated_delta_rule(q=q, k=q, v=v, g=g, beta=torch.ones(bad_beta_shape, device=device))
    for bad_hv in (2, 6):
        v_bad = torch.zeros(1, 64, bad_hv, 64, device=device)
        g_bad = torch.zeros(1, 64, bad_hv, device=device)
        b_bad = torch.ones(1, 64, bad_hv, device=device)
        with pytest.raises(ValueError, match=rf'HV={bad_hv}\).*divisible by[\s\S]*num_heads \(H=4\)'):
            chunk_gated_delta_rule(q=q, k=q, v=v_bad, g=g_bad, beta=b_bad)
        with pytest.raises(ValueError, match=rf'HV={bad_hv}\).*divisible by num_heads \(H=4\)'):
            fused_recurrent_gated_delta_rule(q=q, k=q, v=v_bad)
    with pytest.raises(ValueError, match=r'`chunk_size` must be 16, 32, or 64'):
        chunk_gated_delta_rule(q=q, k=q, v=v, g=g, beta=beta, chunk_size=8)
    with pytest.raises(AssertionError, match='A_log must be provided'):
        chunk_gated_delta_rule(q=q, k=q, v=v, g=g, beta=beta, use_gate_in_kernel=True)
    with pytest.raises(ValueError, match=r'`allow_neg_eigval=True` requires `use_beta_sigmoid_in_kernel=True`'):
        chunk_gated_delta_rule(q=q, k=q, v=v, g=g, beta=beta, allow_neg_eigval=True)
    for fn in (chunk_gated_delta_rule, fused_recurrent_gated_delta_rule):
        with pytest.raises(ValueError, match=r'batch size is expected to be 1'):
            fn(
                q=q.expand(2, -1, -1, -1),
                k=q.expand(2, -1, -1, -1),
                v=v.expand(2, -1, -1, -1),
                g=g.expand(2, -1, -1),
                beta=beta.expand(2, -1, -1),
                cu_seqlens=cu_seqlens,
            )
        with pytest.raises(ValueError, match=r'number of initial states is expected to be equal'):
            fn(
                q=q,
                k=q,
                v=v,
                g=g,
                beta=beta,
                initial_state=torch.zeros(1, 4, 64, 64, dtype=torch.float32, device=device),
                cu_seqlens=cu_seqlens,
            )
    with pytest.raises(AssertionError, match='return_intermediate_states requires gradients to be disabled'):
        chunk_gated_delta_rule(q=q, k=q, v=v, g=g, beta=beta, return_intermediate_states=True)
    with torch.no_grad(), pytest.raises(
        AssertionError,
        match='return_intermediate_states must be used with disable_recompute=False',
    ):
        chunk_gated_delta_rule(q=q, k=q, v=v, g=g, beta=beta, return_intermediate_states=True, disable_recompute=True)
    if IS_NVIDIA or IS_AMD:
        with pytest.raises(ValueError, match=r'max_num_seqs \+ 1 entries'):
            chunk_gated_delta_rule(q=q, k=q, v=v, g=g, beta=beta, cu_seqlens=cu_seqlens, use_graph=True, max_num_seqs=3)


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
        'disable_recompute',
        'has_dt_bias',
        'chunk_size',
        'dtype',
    ),
    [
        pytest.param(
            *test,
            id=(
                'B{}-T{}-H{}-HV{}-K{}-V{}-scale{}-gate_logit_normalizer{}-mask_p{}-has_initial_state{}'
                '-output_final_state{}-use_qk_l2norm{}-use_gate{}-use_beta_sigmoid{}-allow_neg_eigval{}'
                '-disable_recompute{}-has_dt_bias{}-chunk_size{}-{}'
            ).format(*test),
            marks=(
                pytest.mark.filterwarnings(r'error:\s*dg diff:')
                if test[-1] == torch.float32 and test[7] == 1 / 16
                else ()
            ),
        )
        for test in [
            # single-token, sub-block (T=15 with exact zero decay), and chunk-boundary (T=63, 64, 65, 129) shapes
            (2, 1, 2, 4, 64, 64, 1.0, 1.0, 0.0, True, False, True, True, True, False, False, True, 64, torch.bfloat16),
            (2, 15, 2, 2, 64, 64, 1.0, 1.0, 1.0, False, False, False, False, False, False, False, False, 64, torch.float16),
            (1, 63, 2, 2, 64, 64, 1.0, 1.0, 0.0, True, True, False, False, False, False, False, False, 64, torch.float16),
            (2, 64, 4, 4, 16, 16, 0.25, 1 / 16, 0.0, True, True, True, False, False, False, False, False, 64, torch.float32),
            (2, 65, 2, 4, 64, 128, 0.1, 1.0, 0.0, True, True, True, True, False, False, False, False, 64, torch.bfloat16),
            # short-tail mod-64 (1 <= T % 64 <= 15) K=V=128 bf16 cases (#2219)
            (1, 79, 4, 4, 128, 128, 0.1, 1.0, 0.0, False, True, True, False, False, False, False, False, 64, torch.bfloat16),
            (1, 712, 4, 4, 128, 128, 0.1, 1.0, 0.0, False, True, True, False, False, False, False, False, 64, torch.bfloat16),
            (2, 129, 4, 4, 16, 16, 0.25, 1 / 16, 0.0, True, True, True, False, False, False, False, False, 64, torch.float32),
            # strong decay (0.01), non-power-of-2 D, chunk_size=16/32, GVA, in-kernel gate/beta, disable_recompute, K=V=256
            # B=1 T=1000 bf16 D128 is the partial-chunk pad (T % 64 != 0) and the B=1 inline_g path
            (2, 75, 4, 4, 64, 64, 1.0, 0.01, 0.0, False, True, False, False, False, False, False, False, 64, torch.float16),
            (2, 500, 3, 3, 60, 60, 1.0, 1.0, 0.0, True, True, False, True, False, False, True, False, 64, torch.float16),
            (2, 1000, 3, 3, 64, 64, 0.1, 1.0, 0.5, True, True, False, False, False, False, True, False, 64, torch.float16),
            (3, 1024, 4, 4, 100, 100, 1.0, 0.1, 0.0, True, True, True, True, False, False, False, True, 64, torch.float16),
            (1, 1000, 4, 4, 128, 128, 0.1, 1.0, 0.0, True, True, True, False, True, True, False, False, 64, torch.bfloat16),
            (2, 1024, 4, 8, 128, 128, 0.1, 1.0, 0.0, True, True, True, True, True, True, True, True, 64, torch.float16),
            (4, 2048, 8, 8, 64, 64, 0.1, 1.0, 0.0, True, True, True, False, True, False, False, False, 64, torch.float16),
            (1, 64, 2, 4, 32, 32, 0.1, 1.0, 0.0, True, True, False, False, False, False, False, False, 16, torch.float32),
            (1, 96, 2, 4, 64, 32, 0.1, 1.0, 0.0, True, True, True, False, False, False, True, False, 32, torch.float32),
            # fp32 keys wider than 128 must fit Ampere shared memory in bwd_dhu
            (1, 128, 2, 2, 256, 256, 0.1, 1.0, 0.0, True, True, False, False, False, False, False, False, 64, torch.float32),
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
    disable_recompute: bool,
    has_dt_bias: bool,
    chunk_size: int,
    dtype: torch.dtype,
):
    if (
        backends.TileLangBackend.is_available()
        and os.environ.get('FLA_DISABLE_BACKEND_DISPATCH') != '1'
        and HV != H
        and not IS_NPU
    ):
        pytest.skip(reason='GVA (HV != H) is not supported by the tilelang backend')
    if IS_INTEL_ALCHEMIST and max(K, V) > 128:
        pytest.skip(reason='chunk_gated_delta_rule is not supported on Alchemist for head dimension > 128')

    torch.manual_seed(42)
    q = torch.rand(B, T, H, K, dtype=dtype)
    k = torch.rand(B, T, H, K, dtype=dtype)
    v = torch.rand(B, T, HV, V, dtype=dtype)
    A_log = torch.randn(HV, dtype=torch.float32) if use_gate_in_kernel else None
    dt_bias = torch.randn(HV, dtype=torch.float32) if use_gate_in_kernel and has_dt_bias else None
    if use_gate_in_kernel:
        g = torch.randn(B, T, HV, dtype=torch.float32)
    else:
        g = (F.logsigmoid(torch.rand(B, T, HV, dtype=torch.float32)) / gate_logit_normalizer)
        g = g * (torch.rand_like(g) > mask_p)
    beta = (
        torch.randn(B, T, HV, dtype=torch.float32)
        if use_beta_sigmoid_in_kernel
        else torch.rand(B, T, HV, dtype=torch.float32).sigmoid()
    )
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

    g_ref = naive_gdn_gate(g=g, A_log=A_log, dt_bias=dt_bias) if use_gate_in_kernel else g.clone()
    beta_ref = beta.sigmoid() * (2 if allow_neg_eigval else 1) if use_beta_sigmoid_in_kernel else beta.clone()
    qn = F.normalize(q.clone().float(), p=2, dim=-1).to(dtype)
    kn = F.normalize(k.clone().float(), p=2, dim=-1).to(dtype)
    ref, ref_ht = naive_recurrent_gated_delta_rule(
        q=repeat(qn, 'b t h d -> b t (h g) d', g=HV // H),
        k=repeat(kn, 'b t h d -> b t (h g) d', g=HV // H),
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

    tri, tri_ht = chunk_gated_delta_rule(
        q=q.clone() if use_qk_l2norm_in_kernel else F.normalize(q.clone().float(), p=2, dim=-1).to(dtype),
        k=k.clone() if use_qk_l2norm_in_kernel else F.normalize(k.clone().float(), p=2, dim=-1).to(dtype),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        scale=scale,
        initial_state=h0.clone() if h0 is not None else None,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        disable_recompute=disable_recompute,
        use_gate_in_kernel=use_gate_in_kernel,
        A_log=A_log.clone() if A_log is not None else None,
        dt_bias=dt_bias.clone() if dt_bias is not None else None,
        chunk_size=chunk_size,
    )
    tri_loss = (tri * do).sum() + ((tri_ht * dht).sum() if output_final_state else 0.0)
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
        assert_close('ht', ref_ht, tri_ht, 0.005)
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
        assert_close('dA', ref_dA, tri_dA, 0.02)
    if dt_bias is not None:
        assert torch.isfinite(tri_dbias).all()
        assert_close('dbias', ref_dbias, tri_dbias, 0.02)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'K', 'V', 'scale', 'disable_recompute', 'dtype'),
    [
        pytest.param(*test, id='B{}-T{}-H{}-HV{}-K{}-V{}-scale{}-disable_recompute{}-{}'.format(*test))
        for test in [
            (1, 63, 1, 1, 64, 64, 1.0, False, torch.float16),
            (2, 500, 3, 3, 60, 60, 1.0, False, torch.float16),
            (3, 1024, 4, 4, 128, 128, 0.1, True, torch.float16),
            # all four K-slabs
            (1, 128, 2, 2, 256, 256, 0.1, False, torch.bfloat16),
            # asymmetric K != V with GVA
            (2, 128, 2, 4, 100, 60, 0.1, True, torch.bfloat16),
        ]
    ],
)
def test_chunk_state_v_first(
    B: int,
    T: int,
    H: int,
    HV: int,
    K: int,
    V: int,
    scale: float,
    disable_recompute: bool,
    dtype: torch.dtype,
):
    if (
        backends.TileLangBackend.is_available()
        and os.environ.get('FLA_DISABLE_BACKEND_DISPATCH') != '1'
        and HV != H
        and not IS_NPU
    ):
        pytest.skip(reason='GVA (HV != H) is not supported by the tilelang backend')
    if IS_INTEL_ALCHEMIST and max(K, V) > 128:
        pytest.skip(reason='chunk_gated_delta_rule is not supported on Alchemist for head dimension > 128')

    torch.manual_seed(42)
    q = torch.rand(B, T, H, K, dtype=dtype)
    k = torch.rand(B, T, H, K, dtype=dtype)
    v = torch.rand(B, T, HV, V, dtype=dtype)
    beta = torch.rand(B, T, HV, dtype=dtype).sigmoid()
    g = F.logsigmoid(torch.rand(B, T, HV, dtype=torch.float32))
    h0_kv = torch.randn(B, HV, K, V, dtype=torch.float32)
    h0_vk = h0_kv.transpose(-1, -2).contiguous()
    q, k, v, beta, g, h0_kv, h0_vk = map(
        lambda x: x.to(device).requires_grad_(True),
        (q, k, v, beta, g, h0_kv, h0_vk),
    )

    do = torch.randn_like(v)
    dht_vk = torch.randn(B, HV, V, K, dtype=torch.float32, device=device)
    dht_kv = dht_vk.transpose(-1, -2).contiguous()

    tri, tri_ht = chunk_gated_delta_rule(
        q=F.normalize(q.clone().float(), p=2, dim=-1).to(dtype),
        k=F.normalize(k.clone().float(), p=2, dim=-1).to(dtype),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        scale=scale,
        initial_state=h0_vk.clone(),
        output_final_state=True,
        state_v_first=True,
        disable_recompute=disable_recompute,
    )
    ((tri * do).sum() + (tri_ht * dht_vk).sum()).backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv, tri_db, tri_dg, tri_dh0 = q.grad, k.grad, v.grad, beta.grad, g.grad, h0_vk.grad
    q.grad = k.grad = v.grad = beta.grad = g.grad = h0_vk.grad = None

    ref, ref_ht = chunk_gated_delta_rule(
        q=F.normalize(q.clone().float(), p=2, dim=-1).to(dtype),
        k=F.normalize(k.clone().float(), p=2, dim=-1).to(dtype),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        scale=scale,
        initial_state=h0_kv.clone(),
        output_final_state=True,
        state_v_first=False,
        disable_recompute=disable_recompute,
    )
    ((ref * do).sum() + (ref_ht * dht_kv).sum()).backward(retain_graph=True)
    ref_dq, ref_dk, ref_dv, ref_db, ref_dg, ref_dh0 = q.grad, k.grad, v.grad, beta.grad, g.grad, h0_kv.grad

    assert_close('o', ref, tri, 1e-4)
    assert_close('ht', ref_ht, tri_ht.transpose(-1, -2), 1e-4)
    assert_close('dq', ref_dq, tri_dq, 1e-4)
    assert_close('dk', ref_dk, tri_dk, 1e-4)
    assert_close('dv', ref_dv, tri_dv, 1e-4)
    assert_close('db', ref_db, tri_db, 1e-4)
    assert_close('dg', ref_dg, tri_dg, 1e-4)
    assert_close('dh0', ref_dh0, tri_dh0.transpose(-1, -2), 1e-4)


@pytest.mark.parametrize(
    (
        'H',
        'HV',
        'K',
        'V',
        'mask_p',
        'use_qk_l2norm_in_kernel',
        'use_gate_in_kernel',
        'has_dt_bias',
        'use_beta_sigmoid_in_kernel',
        'allow_neg_eigval',
        'state_v_first',
        'disable_recompute',
        'cu_seqlens',
        'chunk_size',
        'dtype',
    ),
    [
        pytest.param(
            *test,
            id=(
                'H{}-HV{}-K{}-V{}-mask_p{}-use_qk_l2norm{}-use_gate{}-has_dt_bias{}'
                '-use_beta_sigmoid{}-allow_neg_eigval{}-state_v_first{}-disable_recompute{}'
                '-cu_seqlens{}-chunk_size{}-{}'
            ).format(*test),
        )
        for test in [
            # single-token, sub-block, and zero-length empty segments with poisoned trailing storage
            (2, 4, 64, 64, 0.0, True, True, True, True, False, False, False, [0, 1], 64, torch.bfloat16),
            (4, 4, 60, 60, 0.0, False, True, True, False, False, False, False, [0, 15], 64, torch.float16),
            (2, 4, 64, 128, 0.0, True, True, True, True, True, True, False, [0, 0, 1, 64, 64, 129, 129], 64, torch.float16),
            (4, 4, 64, 64, 0.0, False, False, False, False, False, False, False, [0, 256, 500, 1000], 64, torch.float16),
            (4, 4, 64, 64, 0.5, False, False, False, False, False, False, True, [0, 256, 500, 1000], 64, torch.float16),
            (4, 4, 64, 64, 0.0, True, True, False, False, False, False, False, [0, 256, 500, 1000], 64, torch.float16),
            (4, 4, 100, 100, 0.0, True, True, True, False, False, True,
             True, [0, 15, 100, 300, 1200, 2000], 64, torch.float16),
            (2, 4, 64, 64, 0.0, True, False, False, False, False, False, True, [0, 256, 500, 1000], 64, torch.bfloat16),
            (2, 8, 64, 64, 0.0, False, False, False, True, True, False, False, [0, 31, 96, 160], 32, torch.float16),
            (4, 4, 256, 256, 0.5, False, False, False, False, False, False, False, [0, 100, 260], 64, torch.bfloat16),
        ]
    ],
)
@pytest.mark.skipif(
    os.getenv('SKIP_TEST_CHUNK_VARLEN') == '1',
    reason='Skipping test_chunk_varlen because SKIP_TEST_CHUNK_VARLEN is set',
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
    has_dt_bias: bool,
    use_beta_sigmoid_in_kernel: bool,
    allow_neg_eigval: bool,
    state_v_first: bool,
    disable_recompute: bool,
    cu_seqlens: list[int],
    chunk_size: int,
    dtype: torch.dtype,
):
    if (
        backends.TileLangBackend.is_available()
        and os.environ.get('FLA_DISABLE_BACKEND_DISPATCH') != '1'
        and HV != H
        and not IS_NPU
    ):
        pytest.skip(reason='GVA (HV != H) is not supported by the tilelang backend')
    if IS_INTEL_ALCHEMIST and max(K, V) > 128:
        pytest.skip(reason='chunk_gated_delta_rule is not supported on Alchemist for head dimension > 128')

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
    v = torch.randn(1, capacity, HV, V, dtype=dtype)
    if use_gate_in_kernel:
        g = torch.randn(1, capacity, HV, dtype=torch.float32)
        A_log = torch.log(torch.empty(HV, dtype=torch.float32, device=device).uniform_(1, 16))
        dt_bias = torch.randn(HV, dtype=torch.float32, device=device) if has_dt_bias else None
    else:
        g = F.logsigmoid(torch.rand(1, capacity, HV, dtype=torch.float32))
        if mask_p > 0:
            mask = torch.rand_like(g) > mask_p
            g = g * mask
        g = g.to(dtype)
        A_log, dt_bias = None, None
    beta = (
        torch.randn(1, capacity, HV, dtype=torch.float32)
        if use_beta_sigmoid_in_kernel
        else torch.rand(1, capacity, HV, dtype=torch.float32).sigmoid()
    )
    if capacity > T:
        q[:, T:] = 50.0
        k[:, T:] = -50.0
        v[:, T:] = 50.0
        g[:, T:] = 50.0
        beta[:, T:] = 0.99
    h0 = torch.randn(N, HV, K, V, dtype=torch.float32)

    q, k, v, g, beta, h0 = map(lambda x: x.to(device).requires_grad_(True), (q, k, v, g, beta, h0))
    if A_log is not None:
        A_log = A_log.requires_grad_(True)
    if dt_bias is not None:
        dt_bias = dt_bias.requires_grad_(True)
    do = torch.randn_like(v)
    if capacity > T:
        do[:, T:] = 0.0
    dht = torch.rand_like(h0)

    tri, tri_ht = chunk_gated_delta_rule(
        q=q.clone() if use_qk_l2norm_in_kernel else F.normalize(q.clone().float(), p=2, dim=-1).to(dtype),
        k=k.clone(),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        initial_state=h0.transpose(-1, -2).contiguous() if state_v_first else h0.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens_t,
        cu_seqlens_cpu=cu_seqlens_cpu,
        disable_recompute=disable_recompute,
        use_gate_in_kernel=use_gate_in_kernel,
        A_log=A_log.clone() if A_log is not None else None,
        dt_bias=dt_bias.clone() if dt_bias is not None else None,
        chunk_size=chunk_size,
    )
    if state_v_first:
        tri_ht = tri_ht.transpose(-1, -2)
    ((tri * do).sum() + (tri_ht * dht).sum()).backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv, tri_dg, tri_db, tri_dh0 = q.grad, k.grad, v.grad, g.grad, beta.grad, h0.grad
    q.grad = k.grad = v.grad = g.grad = beta.grad = h0.grad = None
    if A_log is not None:
        tri_dA, A_log.grad = A_log.grad, None
    if dt_bias is not None:
        tri_dbias, dt_bias.grad = dt_bias.grad, None

    beta_scale = 2.0 if allow_neg_eigval else 1.0
    ref, ref_ht = [], []
    for i, (s, e) in enumerate(zip(cu_seqlens[:-1], cu_seqlens[1:])):
        if s == e:
            ref_ht.append(h0[i:i + 1].clone())
            continue
        g_i = (
            naive_gdn_gate(
                g=g[:, s:e].float(),
                A_log=A_log,
                dt_bias=dt_bias,
            )
            if use_gate_in_kernel
            else g[:, s:e]
        )
        qn_i = F.normalize(q[:, s:e].float(), p=2, dim=-1).to(dtype)
        kn_i = F.normalize(k[:, s:e].float(), p=2, dim=-1).to(dtype) if use_qk_l2norm_in_kernel else k[:, s:e]
        ref_i, ref_ht_i = naive_recurrent_gated_delta_rule(
            q=repeat(qn_i, 'b t h d -> b t (h g) d', g=HV // H),
            k=repeat(kn_i, 'b t h d -> b t (h g) d', g=HV // H),
            v=v[:, s:e],
            g=g_i,
            beta=beta[:, s:e].sigmoid() * beta_scale if use_beta_sigmoid_in_kernel else beta[:, s:e],
            initial_state=h0[i],
            output_final_state=True,
        )
        ref.append(ref_i)
        ref_ht.append(ref_ht_i)
    ref = torch.cat(ref, dim=1)
    ref_ht = torch.cat(ref_ht, dim=0)

    ((ref * do[:, :T]).sum() + (ref_ht * dht).sum()).backward(retain_graph=True)
    ref_dq, ref_dk, ref_dv, ref_dg, ref_db, ref_dh0 = q.grad, k.grad, v.grad, g.grad, beta.grad, h0.grad
    if A_log is not None:
        ref_dA, A_log.grad = A_log.grad, None
    if dt_bias is not None:
        ref_dbias, dt_bias.grad = dt_bias.grad, None

    assert torch.isfinite(tri[:, :T]).all() and torch.isfinite(tri_ht).all()
    assert_close('o', ref, tri[:, :T], 0.005)
    assert_close('ht', ref_ht, tri_ht, 0.005)
    assert_close('dq', ref_dq[:, :T], tri_dq[:, :T], 0.008)
    assert_close('dk', ref_dk[:, :T], tri_dk[:, :T], 0.008)
    assert_close('dv', ref_dv[:, :T], tri_dv[:, :T], 0.008)
    assert_close('dg', ref_dg[:, :T], tri_dg[:, :T], 0.02)
    assert_close('db', ref_db[:, :T], tri_db[:, :T], 0.02)
    assert_close('dh0', ref_dh0, tri_dh0, 0.008)
    if A_log is not None:
        assert_close('dA', ref_dA, tri_dA, 0.02)
    if dt_bias is not None:
        assert_close('dbias', ref_dbias, tri_dbias, 0.02)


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
    """Verify inference-mode chunk_gated_delta_rule outputs, final states, and per-chunk intermediate states."""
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
    g = torch.randn(B, T, HV, dtype=torch.float32, device=device)
    beta = torch.rand(B, T, HV, dtype=dtype, device=device).sigmoid()
    A_log = torch.log(torch.empty(HV, dtype=torch.float32, device=device).uniform_(1, 16))
    dt_bias = torch.randn(HV, dtype=torch.float32, device=device)
    h0_kv = torch.randn(N, HV, K, V, dtype=torch.float32, device=device) if has_initial_state else None
    h0 = h0_kv.transpose(-1, -2).contiguous() if h0_kv is not None and state_v_first else h0_kv

    tri_o, tri_ht, tri_h = chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=h0,
        output_final_state=True,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens_t,
        return_intermediate_states=True,
        disable_recompute=False,
        use_gate_in_kernel=True,
        A_log=A_log,
        dt_bias=dt_bias,
        chunk_size=chunk_size,
    )
    assert tri_h.dtype == dtype

    g_ref = naive_gdn_gate(g=g, A_log=A_log, dt_bias=dt_bias)
    ref_os, ref_hts, ref_hs = [], [], []
    for i, (bos, eos) in enumerate(zip(offsets[:-1], offsets[1:])):
        if h0_kv is not None:
            state = h0_kv[i:i + 1] if cu_seqlens is not None else h0_kv
        else:
            state = q.new_zeros((1 if cu_seqlens is not None else B), HV, K, V, dtype=torch.float32)
        for start in range(bos, eos, chunk_size):
            end = min(start + chunk_size, eos)
            ref_hs.append((state.transpose(-1, -2) if state_v_first else state).to(dtype))
            o_chunk, state = naive_recurrent_gated_delta_rule(
                q=repeat(q[:, start:end], 'b t h d -> b t (h g) d', g=HV // H),
                k=repeat(k[:, start:end], 'b t h d -> b t (h g) d', g=HV // H),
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


@pytest.mark.skipif(not (IS_NVIDIA or IS_AMD), reason='CUDA graph capture requires a CUDA/HIP device')
@pytest.mark.parametrize(
    ('chunk_size', 'use_gate_in_kernel', 'return_intermediate_states'),
    [
        pytest.param(64, False, False, id='chunk_size64'),
        pytest.param(32, True, False, id='chunk_size32-gate_in_kernel'),
        pytest.param(16, False, True, id='chunk_size16-intermediate_states'),
    ],
)
@torch.no_grad()
def test_chunk_varlen_graph(chunk_size: int, use_gate_in_kernel: bool, return_intermediate_states: bool):
    torch.manual_seed(42)
    T, N, H, HV, D, dtype = 256, 4, 2, 4, 64, torch.bfloat16
    q = torch.randn(1, T, H, D, dtype=dtype, device=device)
    k = torch.randn(1, T, H, D, dtype=dtype, device=device)
    v = torch.randn(1, T, HV, D, dtype=dtype, device=device)
    g = torch.empty(1, T, HV, device=device).uniform_(-1, 0)
    beta = torch.rand(1, T, HV, dtype=dtype, device=device)
    h0 = torch.randn(N, HV, D, D, device=device)
    A_log = torch.randn(HV, device=device) if use_gate_in_kernel else None
    dt_bias = torch.randn(HV, device=device) if use_gate_in_kernel else None
    cu_seqlens = torch.tensor([0, 64, 128, 192, 256], dtype=torch.int32, device=device)

    def run(n: int, cu: torch.Tensor, use_graph: bool = False):
        return chunk_gated_delta_rule(
            q=q[:, :n],
            k=k[:, :n],
            v=v[:, :n],
            g=g[:, :n],
            beta=beta[:, :n],
            initial_state=h0,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=cu,
            return_intermediate_states=return_intermediate_states,
            use_graph=use_graph,
            use_gate_in_kernel=use_gate_in_kernel,
            A_log=A_log,
            dt_bias=dt_bias,
            chunk_size=chunk_size,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            run(T, cu_seqlens, use_graph=True)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        tri = run(T, cu_seqlens, use_graph=True)

    for offsets in ([0, 37, 110, 110, 110], [0, 75, 75, 205, 256]):
        n = offsets[-1]
        cu_ref = torch.tensor(offsets, dtype=torch.int32, device=device)
        q.normal_()
        k.normal_()
        v.normal_()
        g.uniform_(-1, 0)
        beta.uniform_(0, 1)
        for x in (q, k, v, g, beta):
            x[:, n:].fill_(float('nan'))
        cu_seqlens.copy_(cu_ref)
        graph.replay()
        ref = run(n, cu_ref)
        assert torch.equal(ref[0], tri[0][:, :n])
        assert torch.equal(ref[1], tri[1])
        if return_intermediate_states:
            assert tri[2].shape[1] == (T + chunk_size - 1) // chunk_size + N - 1
            assert torch.equal(ref[2], tri[2][:, :ref[2].shape[1]])


SKIP_GDN_NPU_GRAPH = pytest.mark.skipif(not IS_NPU, reason='GDN graph replay requires Ascend NPU')


@pytest.fixture
def gdn_graph_inputs(monkeypatch):
    torch.manual_seed(42)
    monkeypatch.setattr('fla.utils.testing.FLA_CI_ENV', False)

    def make_inputs(D=64, dtype=torch.bfloat16, active=None, requires_grad=False, capacity=193):
        shape = (1, capacity, 2, D)
        if active is None:
            active = capacity
        q, k = (F.normalize(torch.randn(shape, device=device), dim=-1).to(dtype) for _ in range(2))
        v = torch.randn(shape, dtype=dtype, device=device)
        g = F.logsigmoid(torch.randn(shape[:3], device=device)) / 8
        beta = torch.rand(shape[:3], dtype=dtype, device=device)
        h0 = torch.randn(4, 2, D, D, device=device)
        for x in (q, k, v, g, beta):
            x[:, active:] = float('nan')
        return tuple(x.requires_grad_(requires_grad) for x in (q, k, v, g, beta, h0))

    return make_inputs


def _gdn_graph_step(q, k, v, g, beta, h0, cu_seqlens, *, scale=None, output_final_state=True, use_graph=True):
    return chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=h0,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        use_graph=use_graph,
        max_num_seqs=4 if use_graph else None,
    )


@SKIP_GDN_NPU_GRAPH
@pytest.mark.parametrize(
    ('dtype', 'D', 'initial', 'final'),
    [
        pytest.param(torch.float16, 64, False, True, id='fp16-d64-zero-initial'),
        pytest.param(torch.bfloat16, 128, True, False, id='bf16-d128-no-final'),
    ],
)
@torch.no_grad()
def test_chunk_varlen_graph_npu(gdn_graph_inputs, dtype, D, initial, final):
    sample = gdn_graph_inputs(D, dtype)
    cu = torch.tensor([0, 64, 128, 192, 193], dtype=torch.int32, device=device)

    def run(inputs, offsets, use_graph=True, n=None):
        return _gdn_graph_step(
            *(x[:, :n] for x in inputs[:5]),
            inputs[-1] if initial else None,
            offsets,
            scale=0.25,
            output_final_state=final,
            use_graph=use_graph,
        )

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for _ in range(3):
            run(sample, cu)
    torch.npu.current_stream().wait_stream(stream)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        o, ht = run(sample, cu)

    for offsets in ([0, 1, 17, 64, 65], [0, 33, 96, 160, 193]):
        n = offsets[-1]
        inputs = gdn_graph_inputs(D, dtype, active=n)
        live_cu = cu.new_tensor(offsets)
        for dst, src in zip(sample, inputs):
            dst.copy_(src)
        cu.copy_(live_cu)
        graph.replay()
        ref, ref_ht = run(inputs, live_cu, use_graph=False, n=n)
        assert_close('o', ref.float(), o[:, :n].float(), 0.003)
        assert torch.count_nonzero(o[:, n:]) == 0
        if final:
            assert_close('ht', ref_ht, ht, 0.003)
        else:
            assert ht is None


@SKIP_GDN_NPU_GRAPH
@pytest.mark.parametrize(
    ('dtype', 'D', 'cu_dtype', 'loss', 'initial', 'split_grid'),
    [
        pytest.param(torch.float16, 64, torch.int32, 'both', True, False, id='fp16-d64-both'),
        pytest.param(torch.bfloat16, 128, torch.int64, 'both', True, True, id='bf16-d128-both-split-grid'),
        pytest.param(torch.float16, 128, torch.int64, 'o', True, False, id='fp16-d128-output-only'),
        pytest.param(torch.bfloat16, 64, torch.int32, 'ht', True, False, id='bf16-d64-state-only'),
        pytest.param(torch.float16, 64, torch.int64, 'both', False, False, id='fp16-d64-no-initial'),
    ],
)
def test_chunk_varlen_graph_npu_backward(gdn_graph_inputs, dtype, D, cu_dtype, loss, initial, split_grid, monkeypatch):
    if split_grid:
        from fla.ops.common.backends.triton_ascend import chunk_o
        from fla.ops.gated_delta_rule.backends.triton_ascend import chunk_fwd_wy
        from fla.ops.utils.triton_ascend import solve_tril

        # force multiple waves so dqkwg replays both full and tail passes at this capacity.
        props = {**chunk_o.get_npu_properties(), 'num_aicore': 1}
        monkeypatch.setattr(chunk_o, 'get_npu_properties', lambda: props)
        # two chunks per launch place a valid chunk and a sentinel together on the shortened replay.
        monkeypatch.setattr(chunk_fwd_wy, 'ASCEND_MAX_GRID_DIM', 4)
        monkeypatch.setattr(solve_tril, 'ASCEND_MAX_GRID_DIM', 4)

    def step(cu_seqlens, q, k, v, g, beta, h0=None):
        o, ht = _gdn_graph_step(q, k, v, g, beta, h0, cu_seqlens, output_final_state=loss != 'o')
        return o if loss == 'o' else (o, ht)

    capacity = 256 if split_grid else 193
    sample = gdn_graph_inputs(D, dtype, requires_grad=True, capacity=capacity)
    if not initial:
        sample = sample[:-1]
    capture_offsets = [0, 64, 128, 192, capacity]
    cu = torch.tensor(capture_offsets, dtype=cu_dtype, device=device)
    replay = torch.npu.make_graphed_callables(step, (cu, *sample), allow_unused_input=True)

    # use all seven chunk slots after aligned capture, then restore capacity after an empty replay.
    first = [0, 1, 66, 131, capacity] if split_grid else [0, 1, 64, 129, capacity]
    replays = [first, [0, 0, 17, 17, 82], [0, 0, 0, 0, 0], [0, 32, 33, 161, capacity]]
    if split_grid:
        replays.append(capture_offsets)
    for offsets in replays:
        n = offsets[-1]
        inputs = gdn_graph_inputs(D, dtype, active=n, requires_grad=True, capacity=capacity)
        q, k, v, g, beta, h0 = inputs
        if offsets == capture_offsets:
            # strong decay would overflow the exponential in the discarded triangle.
            with torch.no_grad():
                g.fill_(-5.0)
        if not initial:
            inputs = inputs[:-1]
            h0 = torch.zeros_like(h0)
        do = torch.randn_like(v)
        do[:, n:] = float('nan')
        dht = torch.randn_like(h0).transpose(-1, -2)
        result = replay(cu.new_tensor(offsets), *inputs)
        o, ht = (result, None) if loss == 'o' else result
        if loss == 'ht':
            grads = torch.autograd.grad(ht, inputs, dht)
        elif loss == 'o':
            grads = torch.autograd.grad(o, inputs, do)
        else:
            grads = torch.autograd.grad((o, ht), inputs, (do, dht))

        for x in (o, *grads[:5]):
            assert torch.count_nonzero(x[:, n:]) == 0
        ref, ref_ht = [], []
        for i, (s, e) in enumerate(zip(offsets, offsets[1:])):
            if s == e:
                if loss != 'o':
                    assert torch.equal(ht[i], h0[i])
                if initial:
                    assert torch.equal(grads[-1][i], dht[i] if loss != 'o' else torch.zeros_like(dht[i]))
                ref_ht.append(h0[i:i + 1])
                continue
            ref_i, ref_ht_i = naive_recurrent_gated_delta_rule(
                q=q[:, s:e],
                k=k[:, s:e],
                v=v[:, s:e],
                beta=beta[:, s:e],
                g=g[:, s:e],
                initial_state=h0[i:i + 1],
                output_final_state=True,
            )
            ref.append(ref_i)
            ref_ht.append(ref_ht_i)
        if n == 0:
            continue
        ref, ref_ht = torch.cat(ref, dim=1), torch.cat(ref_ht, dim=0)
        ref_do = torch.zeros_like(ref) if loss == 'ht' else do[:, :n].float()
        ref_dht = torch.zeros_like(dht) if loss == 'o' else dht
        ref_grads = torch.autograd.grad((ref, ref_ht), inputs, (ref_do, ref_dht))
        assert_close('o', ref, o[:, :n].float(), 0.005)
        if loss != 'o':
            assert_close('ht', ref_ht, ht, 0.005)
        for name, expected, actual, tol in zip(
            ('dq', 'dk', 'dv', 'dg', 'db', 'dh0'), ref_grads, grads,
            (0.007, 0.008, 0.007, 0.015, 0.015, 0.007),
        ):
            assert_close(name, expected.float(), actual.float(), tol)


@SKIP_GDN_NPU_GRAPH
def test_chunk_varlen_graph_npu_accumulation(gdn_graph_inputs):
    inputs = gdn_graph_inputs(requires_grad=True)
    cu = torch.tensor([0, 1, 17, 64, 193], device=device)
    replay = torch.npu.make_graphed_callables(_gdn_graph_step, (*inputs, cu), allow_unused_input=True)
    # the graphed callable reuses its gradient storage across replays.
    for x in inputs:
        x.grad = torch.zeros_like(x)
    buffers = [x.grad for x in inputs]
    totals = [torch.zeros_like(x) for x in inputs]
    for i in range(3):
        if i == 2:
            for buffer, total in zip(buffers, totals):
                buffer.zero_()
                total.zero_()
        upstream = (torch.randn_like(inputs[2]), torch.randn_like(inputs[-1]))
        expected = torch.autograd.grad(_gdn_graph_step(*inputs, cu), inputs, upstream)
        torch.autograd.backward(replay(*inputs, cu), upstream)
        for leaf, buffer, total, grad in zip(inputs, buffers, totals, expected):
            total.add_(grad)
            assert leaf.grad.data_ptr() == buffer.data_ptr()
            torch.testing.assert_close(leaf.grad, total, rtol=0, atol=0)


@SKIP_GDN_NPU_GRAPH
def test_chunk_varlen_graph_npu_invalid_args(gdn_graph_inputs):
    q, k, v, g, beta, h0 = gdn_graph_inputs()
    cu = torch.tensor([0, 1, 17, 64, 193], device=device)
    args = dict(q=q, k=k, v=v, g=g, beta=beta, cu_seqlens=cu, initial_state=h0, use_graph=True)
    with pytest.raises(ValueError, match='cu_seqlens'):
        chunk_gated_delta_rule(**{**args, 'cu_seqlens': None})
    with pytest.raises(ValueError, match='initial_state'):
        chunk_gated_delta_rule(**{**args, 'initial_state': h0[:1]})
    with pytest.raises(ValueError, match='fp32 g'):
        chunk_gated_delta_rule(**{**args, 'g': g.half()})
    with pytest.raises(ValueError, match='contiguous'):
        chunk_gated_delta_rule(**{**args, 'k': k.transpose(-1, -2).contiguous().transpose(-1, -2)})
    with pytest.raises(ValueError, match='max_num_seqs'):
        chunk_gated_delta_rule(**args, max_num_seqs=3)


@SKIP_GDN_NPU_GRAPH
@pytest.mark.parametrize(
    ('name', 'value'),
    [
        ('cp_context', object()),
        ('chunk_indices', object()),
        ('cu_seqlens_cpu', object()),
        ('return_intermediate_states', True),
        ('use_gate_in_kernel', True),
    ],
    ids=['cp', 'precomputed-indices', 'host-offsets', 'intermediate-states', 'fused-gate'],
)
def test_chunk_varlen_graph_npu_unsupported_options(gdn_graph_inputs, name, value):
    q, k, v, g, beta, _ = gdn_graph_inputs()
    cu = torch.tensor([0, 1, 17, 64, 193], device=device)
    with pytest.raises(ValueError, match=name):
        chunk_gated_delta_rule(q=q, k=k, v=v, g=g, beta=beta, cu_seqlens=cu, use_graph=True, **{name: value})


@SKIP_GDN_NPU_GRAPH
def test_chunk_varlen_graph_npu_higher_order(gdn_graph_inputs):
    inputs = gdn_graph_inputs(requires_grad=True)
    cu = torch.tensor([0, 1, 17, 64, 193], device=device)
    o, _ = _gdn_graph_step(*inputs, cu)
    with pytest.raises(RuntimeError, match='first-order'):
        torch.autograd.grad(o, inputs, torch.ones_like(o), create_graph=True)


@pytest.mark.skipif(not IS_NPU, reason="Ascend WY backward regression")
@pytest.mark.parametrize('replay_wy', [False, True], ids=['normal', 'replayed-wy'])
def test_chunk_varlen_wy_gate_gradient(replay_wy, monkeypatch):
    replayed = False
    if replay_wy:
        from fla.ops.gated_delta_rule.backends.triton_ascend import chunk_bwd_wy as wy

        launch = wy.launch_wy_kernel_full_tail

        def replay_finalize(kernel, **kwargs):
            nonlocal replayed
            launch(kernel, **kwargs)
            if kernel is wy.chunk_gated_delta_rule_bwd_kernel_wy_finalize_a2_dg_npu:
                launch(kernel, **kwargs)
                replayed = True

        monkeypatch.setattr(wy, 'launch_wy_kernel_full_tail', replay_finalize)

    torch.manual_seed(42)
    offsets = [0, 256, 500, 1000]
    shape = (1, offsets[-1], 4, 64)
    q, k, v = (torch.randn(shape, dtype=torch.float16) for _ in range(3))
    beta = torch.rand(shape[:-1], dtype=torch.float32).sigmoid()
    g = torch.randn(shape[:-1], dtype=torch.float32)
    A_log = torch.randn(shape[2], dtype=torch.float32)
    h0 = torch.randn(len(offsets) - 1, shape[2], shape[3], shape[3], dtype=torch.float32)
    inputs = tuple(x.to(device).requires_grad_() for x in (q, k, v, beta, g, A_log, h0))
    q, k, v, beta, g, A_log, h0 = inputs
    do, dht = torch.randn_like(v), torch.rand_like(h0)
    cu_seqlens = torch.tensor(offsets, dtype=torch.long, device=device)

    actual, actual_ht = chunk_gated_delta_rule(
        q=q, k=k, v=v, g=g, beta=beta, A_log=A_log, initial_state=h0,
        cu_seqlens=cu_seqlens, output_final_state=True,
        use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
    )
    actual_grads = torch.autograd.grad((actual, actual_ht), inputs, (do, dht))
    if replay_wy:
        assert replayed, "the Ascend WY finalizer did not run"

    q_ref, k_ref = (F.normalize(x.float(), dim=-1).to(x.dtype) for x in (q, k))
    g_ref = naive_gdn_gate(g, A_log)
    segments = [
        naive_recurrent_gated_delta_rule(
            q=q_ref[:, lo:hi], k=k_ref[:, lo:hi], v=v[:, lo:hi],
            beta=beta[:, lo:hi], g=g_ref[:, lo:hi],
            initial_state=h0[i:i + 1], output_final_state=True,
        )
        for i, (lo, hi) in enumerate(zip(offsets, offsets[1:]))
    ]
    ref = torch.cat([o for o, _ in segments], dim=1)
    ref_ht = torch.cat([ht for _, ht in segments], dim=0)
    ref_grads = torch.autograd.grad((ref, ref_ht), inputs, (do.float(), dht))

    assert_close('o', ref, actual, 0.005)
    assert_close('ht', ref_ht, actual_ht, 0.005)
    for name, expected, result, tolerance in zip(
        ('dq', 'dk', 'dv', 'db', 'dg', 'dA', 'dh0'), ref_grads, actual_grads,
        (0.008, 0.008, 0.008, 0.02, 0.02, 0.02, 0.008),
    ):
        assert_close(name, expected, result, tolerance)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'D'),
    [
        pytest.param(*test, id='B{}-T{}-H{}-HV{}-D{}'.format(*test))
        for test in [
            (1, 128, 1, 1, 64),
            (2, 256, 2, 4, 64),
        ]
    ],
)
@pytest.mark.skipif(IS_INTEL_ALCHEMIST, reason='Skipped on Intel Alchemist')
def test_chunk_bwd_wy_no_g(B: int, T: int, H: int, HV: int, D: int):
    """chunk_gated_delta_rule_bwd_wy with g=None must match exp(0)=1 (g=zeros)."""
    torch.manual_seed(42)
    BT = 64
    dtype = torch.float32

    k = torch.randn(B, T, H, D, dtype=dtype, device=device)
    v = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    beta = torch.rand(B, T, HV, dtype=dtype, device=device).sigmoid()
    g_zero = torch.zeros(B, T, HV, dtype=dtype, device=device)

    NT = T // BT
    A = torch.randn(B, NT, HV, BT, BT, dtype=dtype, device=device)
    A = torch.tril(A, diagonal=-1) + torch.eye(BT, dtype=dtype, device=device)
    A = A.permute(0, 1, 3, 2, 4).reshape(B, T, HV, BT).contiguous()
    chunk_gated_delta_rule_fwd_wy(k=k, v=v, beta=beta, A=A, g=None)

    dw = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    du = torch.randn(B, T, HV, D, dtype=dtype, device=device)

    dk_no_g, dv_no_g, db_no_g, dg_no_g = chunk_gated_delta_rule_bwd_wy(
        k=k,
        v=v,
        beta=beta,
        g=None,
        A=A,
        dw=dw,
        du=du,
    )
    dk_zero_g, dv_zero_g, db_zero_g, _ = chunk_gated_delta_rule_bwd_wy(
        k=k,
        v=v,
        beta=beta,
        g=g_zero,
        A=A,
        dw=dw,
        du=du,
    )

    assert dg_no_g is None
    assert_close('dk', dk_zero_g, dk_no_g, 1e-4)
    assert_close('dv', dv_zero_g, dv_no_g, 1e-4)
    assert_close('db', db_zero_g, db_no_g, 1e-4)


@pytest.mark.parametrize(
    ('H', 'HV', 'K', 'V', 'cu_seqlens', 'dtype'),
    [
        pytest.param(*test, id='H{}-HV{}-K{}-V{}-cu_seqlens{}-{}'.format(*test))
        for test in [
            (4, 4, 128, 128, [0, 128, 256, 512], torch.bfloat16),
            (4, 4, 256, 128, None, torch.bfloat16),
            (4, 4, 256, 128, [0, 64, 192, 320], torch.float16),
        ]
    ],
)
def test_chunk_bwd_wy_dqkg(
    H: int,
    HV: int,
    K: int,
    V: int,
    cu_seqlens: list[int] | None,
    dtype: torch.dtype,
):
    """Verify forward+backward autotuning for V>=128 shapes that require BK=64, BV=128 in bwd_wy_dqkg."""
    if IS_INTEL_ALCHEMIST and max(K, V) > 128:
        pytest.skip(reason='chunk_gated_delta_rule is not supported on Alchemist for head dimension > 128')

    torch.manual_seed(42)
    B, T = (1, cu_seqlens[-1]) if cu_seqlens is not None else (2, 256)
    cu_seqlens_t = torch.tensor(cu_seqlens, dtype=torch.long, device=device) if cu_seqlens is not None else None

    q = torch.randn(B, T, H, K, dtype=dtype, device=device).requires_grad_(True)
    k = torch.randn(B, T, H, K, dtype=dtype, device=device).requires_grad_(True)
    v = torch.randn(B, T, HV, V, dtype=dtype, device=device).requires_grad_(True)
    # use_gate_in_kernel keeps K=V=128 on the Triton bwd_wy_dqkg path even when FlashQLA is installed
    g = torch.randn(B, T, HV, dtype=torch.float32, device=device).requires_grad_(True)
    A_log = torch.log(torch.empty(HV, dtype=torch.float32, device=device).uniform_(1, 16)).requires_grad_(True)
    beta = torch.rand(B, T, HV, dtype=torch.float32, device=device).sigmoid().requires_grad_(True)
    do = torch.randn_like(v)

    inputs = (q, k, v, g, beta, A_log)
    tri, _ = chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        A_log=A_log,
        cu_seqlens=cu_seqlens_t,
    )
    tri_grads = torch.autograd.grad(tri, inputs, do)

    q_ref = F.normalize(q.float(), p=2, dim=-1).to(dtype)
    k_ref = F.normalize(k.float(), p=2, dim=-1).to(dtype)
    g_ref = naive_gdn_gate(g=g, A_log=A_log)
    if cu_seqlens is None:
        ref, _ = naive_recurrent_gated_delta_rule(
            q=repeat(q_ref, 'b t h d -> b t (h g) d', g=HV // H),
            k=repeat(k_ref, 'b t h d -> b t (h g) d', g=HV // H),
            v=v,
            g=g_ref,
            beta=beta,
        )
    else:
        ref = torch.cat(
            [
                naive_recurrent_gated_delta_rule(
                    q=repeat(q_ref[:, lo:hi], 'b t h d -> b t (h g) d', g=HV // H),
                    k=repeat(k_ref[:, lo:hi], 'b t h d -> b t (h g) d', g=HV // H),
                    v=v[:, lo:hi],
                    g=g_ref[:, lo:hi],
                    beta=beta[:, lo:hi],
                )[0]
                for lo, hi in zip(cu_seqlens[:-1], cu_seqlens[1:])
            ],
            dim=1,
        )
    ref_grads = torch.autograd.grad(ref, inputs, do)

    assert torch.isfinite(tri).all()
    assert_close('o', ref, tri, 0.005)
    for name, expected, actual, tol in zip(
        ('dq', 'dk', 'dv', 'dg', 'db', 'dA'),
        ref_grads,
        tri_grads,
        (0.008, 0.008, 0.008, 0.02, 0.02, 0.02),
    ):
        assert torch.isfinite(actual).all(), name
        assert_close(name, expected, actual, tol)


@SKIP_FLASH_QLA
@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'D', 'state_v_first', 'dtype'),
    [
        pytest.param(*test, id='B{}-T{}-H{}-HV{}-D{}-state_v_first{}-{}'.format(*test))
        for test in [
            (1, 1024, 4, 4, 128, False, torch.bfloat16),
            (2, 2048, 8, 8, 128, True, torch.bfloat16),
            (1, 1024, 4, 4, 128, False, torch.float16),
            (1, 1024, 2, 8, 128, False, torch.bfloat16),
            (2, 2048, 4, 16, 128, True, torch.bfloat16),
        ]
    ],
)
def test_flash_qla_chunk(B: int, T: int, H: int, HV: int, D: int, state_v_first: bool, dtype: torch.dtype):
    torch.manual_seed(42)
    q = torch.randn(B, T, H, D, dtype=dtype, device=device, requires_grad=True)
    k = torch.randn(B, T, H, D, dtype=dtype, device=device, requires_grad=True)
    v = torch.randn(B, T, HV, D, dtype=dtype, device=device, requires_grad=True)
    g = F.logsigmoid(torch.randn(B, T, HV, dtype=torch.float32, device=device)).requires_grad_(True)
    beta = torch.randn(B, T, HV, dtype=torch.float32, device=device).sigmoid().requires_grad_(True)
    h0 = torch.randn(B, HV, D, D, dtype=torch.float32, device=device, requires_grad=True)
    scale = D ** -0.5

    ref_o, ref_ht = naive_recurrent_gated_delta_rule(
        q=F.normalize(repeat(q.clone(), 'b t h d -> b t (h g) d', g=HV // H), p=2, dim=-1),
        k=F.normalize(repeat(k.clone(), 'b t h d -> b t (h g) d', g=HV // H), p=2, dim=-1),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
    )
    do = torch.randn_like(ref_o)
    dht = torch.randn_like(ref_ht)
    ((ref_o * do).sum() + (ref_ht * dht).sum()).backward(retain_graph=True)
    ref_dq, ref_dk, ref_dv, ref_dg, ref_db, ref_dh0 = q.grad, k.grad, v.grad, g.grad, beta.grad, h0.grad
    q.grad = k.grad = v.grad = g.grad = beta.grad = h0.grad = None

    h0_in = h0.transpose(-1, -2).contiguous().detach().requires_grad_(True) if state_v_first else h0
    tri_o, tri_ht = chunk_gated_delta_rule(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        scale=scale,
        initial_state=h0_in.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        state_v_first=state_v_first,
    )
    dht_in = dht.transpose(-1, -2).contiguous() if state_v_first else dht
    ((tri_o * do).sum() + (tri_ht * dht_in).sum()).backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv, tri_dg, tri_db = q.grad, k.grad, v.grad, g.grad, beta.grad
    tri_dh0 = h0_in.grad.transpose(-1, -2) if state_v_first else h0.grad

    assert_close('o', ref_o, tri_o, FLASH_QLA_RTOL)
    assert_close(
        'ht',
        ref_ht,
        (tri_ht.transpose(-1, -2) if state_v_first else tri_ht).to(ref_ht.dtype),
        FLASH_QLA_RTOL,
    )
    assert_close('dq', ref_dq, tri_dq, FLASH_QLA_RTOL)
    assert_close('dk', ref_dk, tri_dk, FLASH_QLA_RTOL)
    assert_close('dv', ref_dv, tri_dv, FLASH_QLA_RTOL)
    assert_close('dg', ref_dg, tri_dg, 0.035)
    assert_close('db', ref_db, tri_db, 0.008)
    assert_close('dh0', ref_dh0, tri_dh0, FLASH_QLA_RTOL)


@SKIP_FLASH_QLA_FWD
@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'D', 'dtype'),
    [
        pytest.param(*test, id='B{}-T{}-H{}-HV{}-D{}-{}'.format(*test))
        for test in [
            (1, 1024, 4, 4, 128, torch.bfloat16),
            (2, 2048, 8, 8, 128, torch.bfloat16),
            (1, 1024, 4, 4, 128, torch.float16),
            (1, 1024, 2, 8, 128, torch.bfloat16),
        ]
    ],
)
@torch.no_grad()
def test_flash_qla_chunk_forward_only(B: int, T: int, H: int, HV: int, D: int, dtype: torch.dtype):
    if IS_NVIDIA_SM120 and dtype == torch.float16:
        pytest.skip(reason='FlashQLA SM120 forward kernel does not compile for float16')
    torch.manual_seed(42)
    q = torch.randn(B, T, H, D, dtype=dtype, device=device)
    k = torch.randn(B, T, H, D, dtype=dtype, device=device)
    v = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    g = F.logsigmoid(torch.randn(B, T, HV, dtype=torch.float32, device=device))
    beta = torch.randn(B, T, HV, dtype=torch.float32, device=device).sigmoid()
    h0 = torch.randn(B, HV, D, D, dtype=torch.float32, device=device)
    scale = D ** -0.5

    ref_o, ref_ht = naive_recurrent_gated_delta_rule(
        q=F.normalize(repeat(q, 'b t h d -> b t (h g) d', g=HV // H), p=2, dim=-1),
        k=F.normalize(repeat(k, 'b t h d -> b t (h g) d', g=HV // H), p=2, dim=-1),
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=h0,
        output_final_state=True,
    )
    tri_o, tri_ht = chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    assert torch.isfinite(tri_o).all() and torch.isfinite(tri_ht).all()
    assert_close('o', ref_o, tri_o, FLASH_QLA_RTOL)
    assert_close('ht', ref_ht, tri_ht.to(ref_ht.dtype), FLASH_QLA_RTOL)


@SKIP_FLASH_QLA
@pytest.mark.parametrize(
    ('H', 'D', 'cu_seqlens'),
    [
        pytest.param(4, 128, [0, 256, 500, 1000], id='H4-D128-3seqs'),
        pytest.param(8, 128, [0, 100, 300, 1200, 2000], id='H8-D128-4seqs'),
        pytest.param(16, 128, [0, 101, 303, 1205, 3007, 4096], id='H16-D128-unaligned'),
    ],
)
def test_flash_qla_chunk_varlen(H: int, D: int, cu_seqlens: list[int]):
    torch.manual_seed(42)
    dtype = torch.bfloat16
    cu_seqlens_t = torch.tensor(cu_seqlens, dtype=torch.long, device=device)
    T = cu_seqlens[-1]
    N = len(cu_seqlens) - 1

    q = torch.randn(1, T, H, D, dtype=dtype, device=device, requires_grad=True)
    k = torch.randn(1, T, H, D, dtype=dtype, device=device, requires_grad=True)
    v = torch.randn(1, T, H, D, dtype=dtype, device=device, requires_grad=True)
    g = F.logsigmoid(torch.randn(1, T, H, dtype=torch.float32, device=device)).requires_grad_(True)
    beta = torch.randn(1, T, H, dtype=torch.float32, device=device).sigmoid().requires_grad_(True)
    h0 = torch.randn(N, H, D, D, dtype=torch.float32, device=device, requires_grad=True)
    scale = D ** -0.5
    do = torch.randn(1, T, H, D, dtype=dtype, device=device)
    dht = torch.randn(N, H, D, D, dtype=torch.float32, device=device)

    tri_o, tri_ht = chunk_gated_delta_rule(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu_seqlens_t,
    )
    ((tri_o * do).sum() + (tri_ht * dht).sum()).backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv, tri_dg, tri_db, tri_dh0 = q.grad, k.grad, v.grad, g.grad, beta.grad, h0.grad
    q.grad = k.grad = v.grad = g.grad = beta.grad = h0.grad = None

    ref_parts, ref_ht_parts = [], []
    for i, (s, e) in enumerate(zip(cu_seqlens[:-1], cu_seqlens[1:])):
        ref_i, ref_ht_i = naive_recurrent_gated_delta_rule(
            q=F.normalize(q[:, s:e].clone(), p=2, dim=-1),
            k=F.normalize(k[:, s:e].clone(), p=2, dim=-1),
            v=v[:, s:e].clone(),
            g=g[:, s:e].clone(),
            beta=beta[:, s:e].clone(),
            scale=scale,
            initial_state=h0[i].clone(),
            output_final_state=True,
        )
        ref_parts.append(ref_i)
        ref_ht_parts.append(ref_ht_i)
    ref_o = torch.cat(ref_parts, dim=1)
    ref_ht = torch.cat(ref_ht_parts, dim=0)

    ((ref_o * do).sum() + (ref_ht * dht).sum()).backward(retain_graph=True)
    ref_dq, ref_dk, ref_dv, ref_dg, ref_db, ref_dh0 = q.grad, k.grad, v.grad, g.grad, beta.grad, h0.grad

    assert_close('o', ref_o, tri_o, FLASH_QLA_RTOL)
    assert_close('ht', ref_ht, tri_ht.to(ref_ht.dtype), FLASH_QLA_RTOL)
    assert_close('dq', ref_dq, tri_dq, FLASH_QLA_RTOL)
    assert_close('dk', ref_dk, tri_dk, FLASH_QLA_RTOL)
    assert_close('dv', ref_dv, tri_dv, FLASH_QLA_RTOL)
    assert_close('dg', ref_dg, tri_dg, 0.035)
    assert_close('db', ref_db, tri_db, 0.008)
    assert_close('dh0', ref_dh0, tri_dh0, FLASH_QLA_RTOL)


@pytest.mark.skipif(backends._DISPATCH_DISABLED, reason='Backend dispatch was disabled before import')
def test_backend_verifier_and_registration():
    from fla.ops.common.backends.triton_ascend import gate as common_ascend_gate  # noqa: F401
    from fla.ops.common.gate import chunk_gate_cumsum_bwd, chunk_gate_cumsum_fwd
    from fla.ops.gated_delta_rule.backends import triton_ascend  # noqa: F401
    from fla.ops.gated_delta_rule.chunk_bwd_wy import chunk_gated_delta_rule_bwd_wy_dqkg
    from fla.ops.gated_delta_rule.chunk_fwd_intra import chunk_gated_delta_rule_fwd_intra
    from fla.ops.gated_delta_rule.gate import gdn_gate_bwd, gdn_gate_fwd
    from fla.utils import TRITON_ABOVE_3_4_0

    be = FlashQLABackend()
    expected_params = list(inspect.signature(chunk_gated_delta_rule).parameters)
    assert list(inspect.signature(be.chunk_gated_delta_rule_verifier).parameters) == expected_params
    assert list(inspect.signature(be.chunk_gated_delta_rule).parameters) == expected_params

    q128 = torch.empty(1, 64, 4, 128, dtype=torch.bfloat16)
    v128 = torch.empty(1, 64, 4, 128, dtype=torch.bfloat16)
    q64 = torch.empty(1, 64, 4, 64, dtype=torch.bfloat16)
    v64 = torch.empty(1, 64, 4, 64, dtype=torch.bfloat16)
    g = torch.empty(1, 64, 4)
    beta = torch.empty(1, 64, 4)
    ok_kwargs = dict(q=q128, k=q128, v=v128, g=g, beta=beta)

    if IS_NVIDIA_HOPPER or IS_NVIDIA_SM100 or IS_NVIDIA_SM120:
        assert not be.chunk_gated_delta_rule_verifier(q=q64, k=q64, v=v128, g=g, beta=beta)[0]
        assert not be.chunk_gated_delta_rule_verifier(q=q128, k=q128, v=v64, g=g, beta=beta)[0]
        for flag in (
            dict(use_gate_in_kernel=True),
            dict(use_beta_sigmoid_in_kernel=True),
            dict(allow_neg_eigval=True),
            dict(cp_context=object()),
            dict(return_intermediate_states=True),
            dict(disable_recompute=True),
            dict(use_graph=True),
        ):
            assert not be.chunk_gated_delta_rule_verifier(**ok_kwargs, **flag)[0]
    else:
        passed, reason = be.chunk_gated_delta_rule_verifier(**ok_kwargs)
        assert not passed and 'SM90, SM100/SM103 or SM120' in reason

    if backends.TileLangBackend.is_available():
        from fla.ops.common.backends.tilelang import chunk_bwd_dqkwg_tilelang

        candidate = backends._function_registries[inspect.unwrap(chunk_bwd_dqkwg)]._backends['tilelang']
        assert candidate.implementation is chunk_bwd_dqkwg_tilelang
        assert candidate.default_enable is (IS_NVIDIA_HOPPER and TRITON_ABOVE_3_4_0)
        expected = [(p.name, p.kind, p.default) for p in inspect.signature(chunk_bwd_dqkwg).parameters.values()]
        actual = [(p.name, p.kind, p.default) for p in inspect.signature(chunk_bwd_dqkwg_tilelang).parameters.values()]
        assert actual == expected

    for op in (
        chunk_gate_cumsum_fwd,
        chunk_gate_cumsum_bwd,
        gdn_gate_fwd,
        gdn_gate_bwd,
        chunk_gated_delta_rule_fwd_intra,
        chunk_gated_delta_rule_fwd_wy,
        chunk_gated_delta_rule_bwd_wy,
        chunk_gated_delta_rule_bwd_wy_dqkg,
    ):
        assert 'triton_ascend' in backends._function_registries[inspect.unwrap(op)]._backends, op.__name__


def test_fused_recurrent_public_rejects_out_kwarg():
    torch.manual_seed(42)
    B, T, H, D = 2, 1, 4, 64
    q = torch.randn(B, T, H, D, dtype=torch.bfloat16, device=device)
    k = torch.randn(B, T, H, D, dtype=torch.bfloat16, device=device)
    v = torch.randn(B, T, H, D, dtype=torch.bfloat16, device=device)
    g = F.logsigmoid(torch.randn(B, T, H, dtype=torch.float32, device=device))
    beta = torch.rand(B, T, H, dtype=torch.bfloat16, device=device)
    out = torch.empty_like(v)

    with pytest.raises(TypeError, match="Unexpected keyword argument"):
        fused_recurrent_gated_delta_rule(q=q, k=k, v=v, g=g, beta=beta, out=out)


@pytest.mark.skipif(not IS_NVIDIA, reason='Requires NVIDIA Triton CUDA backend')
def test_bwd_wy_dqkg_sm75_smem_budget():
    import subprocess
    import sys

    script = (
        "import triton, triton.language as tl\n"
        "from triton.backends.compiler import GPUTarget\n"
        "from triton.compiler import ASTSource\n"
        "import fla.ops.gated_delta_rule.chunk_bwd_wy as mod\n"
        "mod.DOT_PRECISION = tl.constexpr('ieee')\n"
        "mod.IS_PRE_AMPERE_NVIDIA = tl.constexpr(True)\n"
        "fn = mod.chunk_gated_delta_rule_bwd_kernel_wy_dqkg.fn.fn\n"
        "target = GPUTarget('cuda', 75, 32)\n"
        "consts = {\n"
        "    'cu_seqlens': None, 'chunk_indices': None,\n"
        "    'H': 16, 'HV': 32, 'K': 128, 'V': 128, 'BT': 64,\n"
        "    'BK': 32, 'BV': 32, 'USE_G': True, 'IS_VARLEN': False, 'STATE_V_FIRST': False,\n"
        "}\n"
        "for dt in ('*fp16', '*bf16'):\n"
        "    sig = {\n"
        "        'q': dt, 'k': dt, 'v': dt, 'v_new': dt, 'g': '*fp32', 'beta': dt,\n"
        "        'A': dt, 'h': dt, 'do': dt, 'dh': dt, 'dv': dt, 'dq': dt,\n"
        "        'dk': dt, 'dv2': dt, 'db': '*fp32', 'dg': '*fp32',\n"
        "        'cu_seqlens': 'constexpr', 'chunk_indices': 'constexpr',\n"
        "        'scale': 'fp32', 'T': 'i32',\n"
        "        'H': 'constexpr', 'HV': 'constexpr', 'K': 'constexpr', 'V': 'constexpr',\n"
        "        'BT': 'constexpr', 'BK': 'constexpr', 'BV': 'constexpr',\n"
        "        'USE_G': 'constexpr', 'IS_VARLEN': 'constexpr', 'STATE_V_FIRST': 'constexpr',\n"
        "    }\n"
        "    compiled = triton.compile(\n"
        "        ASTSource(fn=fn, signature=sig, constexprs=consts),\n"
        "        target=target,\n"
        "        options={'num_warps': 4, 'num_stages': 1},\n"
        "    )\n"
        "    assert compiled.metadata.shared <= 65536, (dt, compiled.metadata.shared)\n"
    )
    subprocess.run([sys.executable, '-c', script], check=True)
