# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch
import torch.nn.functional as F
from einops import repeat

from fla.ops.gated_delta_product import (
    chunk_gated_delta_product,
    chunk_gated_delta_product_ref,
    fused_recurrent_gated_delta_product,
    naive_recurrent_gated_delta_product,
)
from fla.ops.gated_delta_product.fused_recurrent import fused_recurrent_gated_delta_product_fwd
from fla.ops.gated_delta_rule import naive_gdn_gate
from fla.utils import IS_INTEL_ALCHEMIST, assert_close, device


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'num_householder', 'has_gate', 'cu_seqlens', 'dtype'),
    [
        pytest.param(
            *test,
            id='B{}-T{}-H{}-D{}-num_householder{}-has_gate{}-cu_seqlens{}-{}'.format(*test),
        )
        for test in [
            (2, 63, 2, 64, 2, True, None, torch.float16),
            (2, 128, 3, 60, 3, False, None, torch.float16),
            (1, 500, 2, 64, 2, True, [0, 63, 100, 100, 500], torch.float16),
            (1, 260, 2, 128, 3, True, [0, 31, 128, 260], torch.float16),
        ]
    ],
)
def test_naive_recurrent(
    B: int,
    T: int,
    H: int,
    D: int,
    num_householder: int,
    has_gate: bool,
    cu_seqlens: list[int] | None,
    dtype: torch.dtype,
):
    if IS_INTEL_ALCHEMIST and D > 128:
        pytest.skip(reason='chunk_gated_delta_product is not supported on Alchemist for D > 128')

    torch.manual_seed(42)
    cu_seqlens_t = torch.tensor(cu_seqlens, dtype=torch.long, device=device) if cu_seqlens is not None else None
    N = len(cu_seqlens) - 1 if cu_seqlens is not None else B

    q = F.normalize(torch.randn(B, T, H, D, dtype=torch.float32), p=2, dim=-1).to(dtype)
    k = F.normalize(torch.randn(B, T * num_householder, H, D, dtype=torch.float32), p=2, dim=-1).to(dtype)
    v = torch.randn(B, T * num_householder, H, D, dtype=dtype)
    g = F.logsigmoid(torch.rand(B, T, H, dtype=torch.float32)).to(dtype) if has_gate else None
    beta = torch.rand(B, T * num_householder, H, dtype=dtype).sigmoid()
    h0 = torch.randn(N, H, D, D, dtype=torch.float32)

    q, k, v, beta, h0 = map(lambda x: x.to(device).requires_grad_(True), (q, k, v, beta, h0))
    if g is not None:
        g = g.to(device).requires_grad_(True)
    do = torch.randn_like(q)
    dht = torch.randn_like(h0)
    scale = D ** -0.5

    tri, tri_ht = chunk_gated_delta_product(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=g.clone() if g is not None else None,
        beta=beta.clone(),
        num_householder=num_householder,
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        cu_seqlens=cu_seqlens_t,
    )
    ((tri * do).sum() + (tri_ht * dht).sum()).backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv, tri_db, tri_dh0 = q.grad, k.grad, v.grad, beta.grad, h0.grad
    q.grad = k.grad = v.grad = beta.grad = h0.grad = None
    if g is not None:
        tri_dg, g.grad = g.grad, None

    ref, ref_ht = naive_recurrent_gated_delta_product(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=g.clone() if g is not None else None,
        beta=beta.clone(),
        scale=scale,
        cu_seqlens=cu_seqlens_t,
        initial_state=h0.clone(),
        output_final_state=True,
        num_householder=num_householder,
    )
    ((ref * do).sum() + (ref_ht * dht).sum()).backward(retain_graph=True)
    ref_dq, ref_dk, ref_dv, ref_db, ref_dh0 = q.grad, k.grad, v.grad, beta.grad, h0.grad
    if g is not None:
        ref_dg, g.grad = g.grad, None

    assert_close('o', ref, tri, 0.005)
    assert_close('ht', ref_ht, tri_ht, 0.005)
    assert_close('dq', ref_dq, tri_dq, 0.008)
    assert_close('dk', ref_dk, tri_dk, 0.008)
    assert_close('dv', ref_dv, tri_dv, 0.008)
    assert_close('db', ref_db, tri_db, 0.02)
    assert_close('dh0', ref_dh0, tri_dh0, 0.008)
    if g is not None:
        assert_close('dg', ref_dg, tri_dg, 0.02)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'scale', 'num_householder', 'gate_logit_normalizer', 'mask_p', 'use_qk_l2norm_in_kernel', 'dtype'),
    [
        pytest.param(
            *test,
            id='B{}-T{}-H{}-D{}-scale{}-num_householder{}-gate_logit_normalizer{}-mask_p{}-use_qk_l2norm{}-{}'.format(*test),
        )
        for test in [
            (1, 63, 1, 64, 0.1, 1, 1.0, 0.0, False, torch.float16),
            (2, 200, 3, 60, 0.1, 1, 1.0, 0.0, False, torch.float16),
            (2, 1000, 4, 64, 0.1, 2, 0.1, 0.5, False, torch.float16),
            (2, 1024, 4, 64, 1.0, 2, 1.0, 0.0, True, torch.float16),
            (2, 1024, 6, 100, 1.0, 2, 10.0, 0.0, False, torch.float16),
            (4, 1500, 8, 128, 0.1, 3, 1.0, 0.5, False, torch.float16),
            (2, 2048, 8, 128, 1.0, 3, 1.0, 0.0, False, torch.float16),
            (2, 2048, 8, 128, 1.0, 3, 1.0, 0.0, True, torch.float16),
        ]
    ],
)
def test_chunk(
    B: int,
    T: int,
    H: int,
    D: int,
    scale: float,
    num_householder: int,
    gate_logit_normalizer: float,
    mask_p: float,
    use_qk_l2norm_in_kernel: bool,
    dtype: torch.dtype,
):
    if IS_INTEL_ALCHEMIST and D > 128:
        pytest.skip(reason='chunk_gated_delta_product is not supported on Alchemist for D > 128')

    torch.manual_seed(42)
    q = torch.randn(B, T, H, D, dtype=dtype)
    k = torch.randn(B, T * num_householder, H, D, dtype=dtype)
    v = torch.randn(B, T * num_householder, H, D, dtype=dtype)
    beta = torch.rand(B, T * num_householder, H, dtype=dtype).sigmoid()
    g = F.logsigmoid(torch.rand(B, T, H, dtype=torch.float32)) / gate_logit_normalizer
    g = g * (torch.rand_like(g) > mask_p)
    h0 = torch.zeros(B, H, D, D, dtype=torch.float32)
    q, k, v, beta, g, h0 = map(lambda x: x.to(device).requires_grad_(True), (q, k, v, beta, g, h0))

    tri, tri_ht = chunk_gated_delta_product(
        q=q.clone() if use_qk_l2norm_in_kernel else F.normalize(q.clone(), p=2, dim=-1),
        k=k.clone() if use_qk_l2norm_in_kernel else F.normalize(k.clone(), p=2, dim=-1),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        num_householder=num_householder,
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )
    do = torch.randn_like(q)
    dht = torch.randn_like(h0)
    ((tri * do).sum() + (tri_ht * dht).sum()).backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv, tri_db, tri_dg, tri_dh0 = q.grad, k.grad, v.grad, beta.grad, g.grad, h0.grad
    q.grad = k.grad = v.grad = beta.grad = g.grad = h0.grad = None

    ref, ref_ht = chunk_gated_delta_product_ref(
        q=F.normalize(q.clone(), p=2, dim=-1),
        k=F.normalize(k.clone(), p=2, dim=-1),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        num_householder=num_householder,
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
    )
    ((ref * do).sum() + (ref_ht * dht).sum()).backward(retain_graph=True)
    ref_dq, ref_dk, ref_dv, ref_db, ref_dg, ref_dh0 = q.grad, k.grad, v.grad, beta.grad, g.grad, h0.grad

    assert_close('o', ref, tri, 0.005)
    assert_close('ht', ref_ht, tri_ht, 0.005)
    assert_close('dq', ref_dq, tri_dq, 0.008)
    assert_close('dk', ref_dk, tri_dk, 0.008)
    assert_close('dv', ref_dv, tri_dv, 0.008)
    assert_close('db', ref_db, tri_db, 0.02)
    assert_close('dg', ref_dg, tri_dg, 0.02)
    assert_close('dh0', ref_dh0, tri_dh0, 0.008)


@pytest.mark.parametrize(
    ('H', 'D', 'num_householder', 'mask_p', 'cu_seqlens', 'dtype'),
    [
        pytest.param(*test, id='H{}-D{}-num_householder{}-mask_p{}-cu_seqlens{}-{}'.format(*test))
        for test in [
            (2, 64, 3, 0.0, [0, 63], torch.float16),
            (2, 100, 2, 0.0, [0, 63, 100, 500, 1000], torch.float16),
            (2, 100, 2, 0.0, [0, 100, 256, 512, 1500, 1500], torch.float16),
            (2, 128, 2, 0.0, [0, 100, 300, 800, 1500, 2000], torch.float16),
            (2, 128, 2, 0.5, [0, 31, 111, 799, 1000, 1500, 1800, 2000], torch.float16),
            (2, 128, 2, 0.5, [0, 63, 300, 800, 1000, 1399, 2048], torch.float16),
            (2, 256, 3, 0.0, [0, 100, 123, 300, 500, 800, 1000, 1500, 2048], torch.float16),
        ]
    ],
)
@pytest.mark.smoke
def test_chunk_varlen(
    H: int,
    D: int,
    num_householder: int,
    mask_p: float,
    cu_seqlens: list[int],
    dtype: torch.dtype,
):
    if IS_INTEL_ALCHEMIST and D > 128:
        pytest.skip(reason='chunk_gated_delta_product is not supported on Alchemist for D > 128')

    torch.manual_seed(42)
    cu_seqlens_t = torch.tensor(cu_seqlens, dtype=torch.long, device=device)
    T = cu_seqlens[-1]
    N = len(cu_seqlens) - 1

    q = F.normalize(torch.randn(1, T, H, D, dtype=dtype), dim=-1, p=2)
    k = F.normalize(torch.randn(1, T * num_householder, H, D, dtype=dtype), dim=-1, p=2)
    v = torch.randn(1, T * num_householder, H, D, dtype=dtype)
    g = F.logsigmoid(torch.rand(1, T, H, dtype=dtype))
    g = g * (torch.rand_like(g) > mask_p)
    beta = torch.rand(1, T * num_householder, H, dtype=dtype).sigmoid()
    h0 = torch.randn(N, H, D, D, dtype=dtype)

    q, k, v, beta, g, h0 = map(lambda x: x.to(device).requires_grad_(True), (q, k, v, beta, g, h0))
    do = torch.randn_like(q)
    dht = torch.rand_like(h0)
    scale = D ** -0.5

    tri, tri_ht = chunk_gated_delta_product(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        num_householder=num_householder,
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        cu_seqlens=cu_seqlens_t,
    )
    ((tri * do).sum() + (tri_ht * dht).sum()).backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv, tri_db, tri_dg, tri_dh0 = q.grad, k.grad, v.grad, beta.grad, g.grad, h0.grad
    q.grad = k.grad = v.grad = beta.grad = g.grad = h0.grad = None

    ref, ref_ht = chunk_gated_delta_product_ref(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        num_householder=num_householder,
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        cu_seqlens=cu_seqlens_t,
    )
    ((ref * do).sum() + (ref_ht * dht).sum()).backward(retain_graph=True)
    ref_dq, ref_dk, ref_dv, ref_db, ref_dg, ref_dh0 = q.grad, k.grad, v.grad, beta.grad, g.grad, h0.grad

    assert_close('o', ref, tri, 0.005)
    assert_close('ht', ref_ht, tri_ht, 0.005)
    assert_close('dq', ref_dq, tri_dq, 0.007)
    assert_close('dk', ref_dk, tri_dk, 0.008)
    assert_close('dv', ref_dv, tri_dv, 0.007)
    assert_close('db', ref_db, tri_db, 0.015)
    assert_close('dg', ref_dg, tri_dg, 0.015)
    assert_close('dh0', ref_dh0, tri_dh0, 0.007)


@pytest.mark.parametrize(
    (
        'B',
        'T',
        'H',
        'HV',
        'K',
        'V',
        'num_householder',
        'has_gate',
        'use_gate_in_kernel',
        'has_dt_bias',
        'use_qk_l2norm_in_kernel',
        'use_beta_sigmoid_in_kernel',
        'allow_neg_eigval',
        'has_beta',
        'has_initial_state',
        'output_final_state',
        'dtype',
    ),
    [
        pytest.param(
            *test,
            id=(
                'B{}-T{}-H{}-HV{}-K{}-V{}-nh{}-gate{}-fused_g{}-dt{}-l2{}-sigb{}-neg{}-beta{}-h0{}-ht{}-{}'
            ).format(*test),
        )
        for test in [
            # basic dense multi-step with pre-computed log gate and post-sigmoid beta
            (2, 63, 2, 2, 64, 64, 2, True, False, False, False, False, False, True, True, True, torch.float32),
            # single-token decode with GVA, K != V, fused gate + dt_bias + beta sigmoid, no states
            (16, 1, 4, 12, 128, 64, 3, True, True, True, True, True, False, True, False, False, torch.bfloat16),
            # non-power-of-2 K and V without forget gate and with beta=None default
            (2, 64, 2, 4, 60, 100, 3, False, False, False, True, False, False, False, True, True, torch.float32),
            # allow_neg_eigval=True with fused gate (no dt_bias) and fp16 inputs
            (3, 128, 2, 8, 128, 128, 2, True, True, False, True, True, True, True, True, True, torch.float16),
            # num_householder=1 boundary case with K != V and bf16
            (4, 32, 4, 4, 64, 128, 1, True, True, True, True, True, True, True, True, True, torch.bfloat16),
            # no initial state while requesting final state
            (2, 16, 4, 8, 128, 64, 3, True, False, False, True, False, False, True, False, True, torch.float16),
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
    num_householder: int,
    has_gate: bool,
    use_gate_in_kernel: bool,
    has_dt_bias: bool,
    use_qk_l2norm_in_kernel: bool,
    use_beta_sigmoid_in_kernel: bool,
    allow_neg_eigval: bool,
    has_beta: bool,
    has_initial_state: bool,
    output_final_state: bool,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    q = torch.randn(B, T, H, K, dtype=dtype, device=device)
    k = torch.randn(B, T * num_householder, H, K, dtype=dtype, device=device)
    v = torch.randn(B, T * num_householder, HV, V, dtype=dtype, device=device)
    A_log = (
        torch.log(torch.empty(HV, dtype=torch.float32, device=device).uniform_(1, 16))
        if use_gate_in_kernel
        else None
    )
    dt_bias = torch.randn(HV, dtype=torch.float32, device=device) if use_gate_in_kernel and has_dt_bias else None
    if not has_gate:
        g = None
        g_ref = None
    elif use_gate_in_kernel:
        g = torch.randn(B, T, HV, dtype=torch.float32, device=device)
        g_ref = naive_gdn_gate(g=g, A_log=A_log, dt_bias=dt_bias)
    else:
        g = F.logsigmoid(torch.rand(B, T, HV, dtype=torch.float32, device=device))
        g_ref = g

    if not has_beta:
        beta_tri = None
        beta_ref = torch.ones(B, T * num_householder, HV, dtype=torch.float32, device=device)
    elif use_beta_sigmoid_in_kernel:
        beta_tri = torch.randn(B, T * num_householder, HV, dtype=dtype, device=device)
        beta_ref = beta_tri.float().sigmoid() * (2 if allow_neg_eigval else 1)
    else:
        beta_tri = torch.rand(B, T * num_householder, HV, dtype=dtype, device=device).sigmoid()
        beta_ref = beta_tri
    h0 = torch.randn(B, HV, K, V, dtype=torch.float32, device=device) if has_initial_state else None
    scale = K ** -0.5

    qn = F.normalize(q.float(), p=2, dim=-1).to(dtype)
    kn = F.normalize(k.float(), p=2, dim=-1).to(dtype)
    ref, ref_ht = naive_recurrent_gated_delta_product(
        q=repeat(qn, 'b t h d -> b t (h g) d', g=HV // H),
        k=repeat(kn, 'b t h d -> b t (h g) d', g=HV // H),
        v=v,
        g=g_ref,
        beta=beta_ref,
        scale=scale,
        initial_state=h0.clone() if h0 is not None else None,
        output_final_state=output_final_state,
        num_householder=num_householder,
    )
    tri, tri_ht = fused_recurrent_gated_delta_product(
        q=q if use_qk_l2norm_in_kernel else qn,
        k=k if use_qk_l2norm_in_kernel else kn,
        v=v,
        g=g,
        beta=beta_tri,
        num_householder=num_householder,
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


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'K', 'V', 'num_householder', 'dtype'),
    [
        pytest.param(*test, id='B{}-T{}-H{}-HV{}-K{}-V{}-nh{}-{}'.format(*test))
        for test in [
            (2, 63, 2, 4, 60, 100, 2, torch.float32),
            (4, 32, 4, 8, 128, 64, 3, torch.bfloat16),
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
    num_householder: int,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    q = torch.randn(B, T, H, K, dtype=dtype, device=device)
    k = torch.randn(B, T * num_householder, H, K, dtype=dtype, device=device)
    v = torch.randn(B, T * num_householder, HV, V, dtype=dtype, device=device)
    g = F.logsigmoid(torch.rand(B, T, HV, dtype=torch.float32, device=device))
    beta = torch.rand(B, T * num_householder, HV, dtype=dtype, device=device).sigmoid()
    h0_kv = torch.randn(B, HV, K, V, dtype=torch.float32, device=device)
    h0_vk = h0_kv.transpose(-1, -2).contiguous()

    ref, ref_ht = fused_recurrent_gated_delta_product(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        num_householder=num_householder,
        initial_state=h0_kv.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        state_v_first=False,
    )
    tri, tri_ht = fused_recurrent_gated_delta_product(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        num_householder=num_householder,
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
        'K',
        'V',
        'num_householder',
        'use_gate_in_kernel',
        'inplace_final_state',
        'state_v_first',
        'cu_seqlens',
        'dtype',
    ),
    [
        pytest.param(
            *test,
            id='H{}-HV{}-K{}-V{}-nh{}-fused_g{}-inplace{}-vfirst{}-cu_seqlens{}-{}'.format(*test),
        )
        for test in [
            (2, 2, 64, 64, 2, True, False, False, [0, 15, 63, 128], torch.float16),
            # empty segments at start, middle, and end preserve their initial states
            (2, 4, 60, 100, 3, False, True, True, [0, 0, 15, 15, 64, 64], torch.bfloat16),
            (4, 8, 128, 64, 3, True, True, False, [0, 1, 17, 63, 100], torch.float16),
            (2, 4, 64, 64, 2, False, False, True, [0, 1, 31, 64], torch.float32),
        ]
    ],
)
def test_fused_recurrent_varlen(
    H: int,
    HV: int,
    K: int,
    V: int,
    num_householder: int,
    use_gate_in_kernel: bool,
    inplace_final_state: bool,
    state_v_first: bool,
    cu_seqlens: list[int],
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    T = cu_seqlens[-1]
    capacity = T + 4
    N = len(cu_seqlens) - 1
    q = torch.randn(1, capacity, H, K, dtype=dtype, device=device)
    k = torch.randn(1, capacity * num_householder, H, K, dtype=dtype, device=device)
    v = torch.randn(1, capacity * num_householder, HV, V, dtype=dtype, device=device)
    beta = torch.rand(1, capacity * num_householder, HV, dtype=dtype, device=device).sigmoid()
    A_log = (
        torch.log(torch.empty(HV, dtype=torch.float32, device=device).uniform_(1, 16))
        if use_gate_in_kernel
        else None
    )
    dt_bias = torch.randn(HV, dtype=torch.float32, device=device) if use_gate_in_kernel else None
    if use_gate_in_kernel:
        g = torch.randn(1, capacity, HV, dtype=torch.float32, device=device)
        g_ref = naive_gdn_gate(g=g, A_log=A_log, dt_bias=dt_bias)
    else:
        g = F.logsigmoid(torch.rand(1, capacity, HV, dtype=torch.float32, device=device))
        g_ref = g
    h0 = torch.randn(N, HV, K, V, dtype=torch.float32, device=device)

    qn = F.normalize(q.float(), p=2, dim=-1).to(dtype)
    kn = F.normalize(k.float(), p=2, dim=-1).to(dtype)
    expected_output = torch.zeros(1, capacity, HV, V, dtype=v.dtype, device=device)
    expected_states = []
    for i, (bos, eos) in enumerate(zip(cu_seqlens[:-1], cu_seqlens[1:], strict=False)):
        if bos == eos:
            expected_states.append(h0[i:i + 1].clone())
            continue
        o_i, ht_i = naive_recurrent_gated_delta_product(
            q=repeat(qn[:, bos:eos], 'b t h d -> b t (h g) d', g=HV // H),
            k=repeat(kn[:, bos * num_householder:eos * num_householder], 'b t h d -> b t (h g) d', g=HV // H),
            v=v[:, bos * num_householder:eos * num_householder],
            g=g_ref[:, bos:eos],
            beta=beta[:, bos * num_householder:eos * num_householder],
            scale=K ** -0.5,
            initial_state=h0[i:i + 1],
            output_final_state=True,
            num_householder=num_householder,
        )
        expected_output[:, bos:eos] = o_i
        expected_states.append(ht_i)

    state_pool = h0.transpose(-1, -2).contiguous() if state_v_first else h0.clone()
    cu_seqlens_t = torch.tensor(cu_seqlens, device=device, dtype=torch.int32)
    if inplace_final_state:
        out = torch.empty(1, capacity, HV, V, dtype=v.dtype, device=device)
        output, state = fused_recurrent_gated_delta_product_fwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=K ** -0.5,
            num_householder=num_householder,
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
        output, state = fused_recurrent_gated_delta_product(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            num_householder=num_householder,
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


def test_fused_recurrent_beta_vectorwise_and_validation():
    torch.manual_seed(42)
    B, T, H, HV, K, V, n = 2, 16, 2, 4, 64, 64, 2
    q = F.normalize(torch.randn(B, T, H, K, dtype=torch.float32, device=device), p=2, dim=-1)
    k = F.normalize(torch.randn(B, T * n, H, K, dtype=torch.float32, device=device), p=2, dim=-1)
    v = torch.randn(B, T * n, HV, V, dtype=torch.float32, device=device)
    g = F.logsigmoid(torch.rand(B, T, HV, dtype=torch.float32, device=device))
    beta_hw = torch.rand(B, T * n, HV, dtype=torch.float32, device=device).sigmoid()
    beta_vw = beta_hw[..., None].expand(B, T * n, HV, V).contiguous()
    h0 = torch.randn(B, HV, K, V, dtype=torch.float32, device=device)

    o_hw, ht_hw = fused_recurrent_gated_delta_product(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta_hw,
        num_householder=n,
        initial_state=h0,
        output_final_state=True,
    )
    o_vw, ht_vw = fused_recurrent_gated_delta_product(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta_vw,
        num_householder=n,
        initial_state=h0,
        output_final_state=True,
    )
    assert_close('o', o_hw, o_vw, 1e-5)
    assert_close('ht', ht_hw, ht_vw, 1e-5)

    q_grad = q.clone().requires_grad_(True)
    o_grad, _ = fused_recurrent_gated_delta_product(q=q_grad, k=k, v=v, g=g, beta=beta_hw, num_householder=n)
    with pytest.raises(NotImplementedError):
        o_grad.sum().backward()

    with pytest.raises(ValueError, match='num_householder'):
        fused_recurrent_gated_delta_product(q=q, k=k, v=v, num_householder=0)
    with pytest.raises(ValueError, match='4D `v`'):
        fused_recurrent_gated_delta_product(q=q, k=k, v=torch.empty(B, T * n, V, device=device), num_householder=n)
    with pytest.raises(ValueError, match='divisible'):
        fused_recurrent_gated_delta_product(q=q, k=k, v=torch.empty(B, T * n, 3, V, device=device), num_householder=n)
    with pytest.raises(ValueError, match='A_log'):
        fused_recurrent_gated_delta_product(q=q, k=k, v=v, g=g, num_householder=n, use_gate_in_kernel=True)
    with pytest.raises(ValueError, match='use_beta_sigmoid_in_kernel'):
        fused_recurrent_gated_delta_product(q=q, k=k, v=v, num_householder=n, allow_neg_eigval=True)
