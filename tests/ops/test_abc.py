# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch

from fla.ops.abc import chunk_abc
from fla.ops.abc.naive import naive_recurrent_abc
from fla.ops.gsa import chunk_gsa, fused_recurrent_gsa
from fla.utils import assert_close, device


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'M', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-D{}-M{}-{}".format(*test))
        for test in [
            (1, 1, 1, 32, 16, torch.float32),
            (2, 64, 2, 32, 16, torch.float32),
            # T not a multiple of the chunk size, so the last chunk is partial
            (2, 100, 2, 32, 32, torch.float32),
            # Non-power-of-2 D with power-of-2 M (required by logcumsumexp_fwd_kernel)
            (2, 100, 2, 48, 16, torch.float16),
            (2, 130, 2, 64, 64, torch.float16),
            # Non-power-of-two slot dimensions
            (2, 64, 2, 32, 24, torch.float32),
            (2, 64, 2, 32, 48, torch.float16),
        ]
    ],
)
def test_chunk_abc(B: int, T: int, H: int, D: int, M: int, dtype: torch.dtype):
    torch.manual_seed(42)
    q = torch.randn((B, T, H, D), dtype=dtype, device=device).requires_grad_()
    k = torch.randn((B, T, H, D), dtype=dtype, device=device).requires_grad_()
    v = torch.randn((B, T, H, D), dtype=dtype, device=device).requires_grad_()
    s = torch.randn((B, T, H, M), dtype=dtype, device=device).requires_grad_()
    do = torch.randn_like(v)

    ref, (ref_hk, ref_hv) = naive_recurrent_abc(
        *(x.float().transpose(1, 2) for x in (q, k, v, s)),
        output_final_state=True,
    )
    ref = ref.transpose(1, 2)
    ref.backward(do.float())
    ref_dq, q.grad = q.grad.clone(), None
    ref_dk, k.grad = k.grad.clone(), None
    ref_dv, v.grad = v.grad.clone(), None
    ref_ds, s.grad = s.grad.clone(), None

    tri, (tri_hk, tri_hv) = chunk_abc(q, k, v, s, output_final_state=True)
    tri.backward(do)
    tri_dq, q.grad = q.grad.clone(), None
    tri_dk, k.grad = k.grad.clone(), None
    tri_dv, v.grad = v.grad.clone(), None
    tri_ds, s.grad = s.grad.clone(), None

    assert_close('  o', ref, tri, 0.005)
    assert_close(' hk', ref_hk, tri_hk, 0.005)
    assert_close(' hv', ref_hv, tri_hv, 0.005)
    assert_close(' dq', ref_dq, tri_dq, 0.005)
    assert_close(' dk', ref_dk, tri_dk, 0.005)
    assert_close(' dv', ref_dv, tri_dv, 0.005)
    assert_close(' ds', ref_ds, tri_ds, 0.005)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'M'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-D{}-M{}".format(*test))
        for test in [
            (1, 1, 1, 32, 16),
            (2, 77, 2, 32, 64),
            (2, 128, 2, 32, 32),
        ]
    ],
)
def test_chunk_abc_initial_state(B: int, T: int, H: int, D: int, M: int):
    torch.manual_seed(42)
    q, k, v = (torch.randn((B, T, H, D), device=device) for _ in range(3))
    s = torch.randn((B, T, H, M), device=device)
    h0 = (torch.randn((B, H, D, M), device=device), torch.randn((B, H, M, D), device=device))

    ref, (ref_hk, ref_hv) = naive_recurrent_abc(
        *(x.transpose(1, 2) for x in (q, k, v, s)),
        initial_state=h0,
        output_final_state=True,
    )
    tri, (tri_hk, tri_hv) = chunk_abc(q, k, v, s, initial_state=h0, output_final_state=True)

    assert_close('  o', ref.transpose(1, 2), tri, 0.005)
    assert_close(' hk', ref_hk, tri_hk, 0.005)
    assert_close(' hv', ref_hv, tri_hv, 0.005)


@pytest.mark.parametrize(
    ('T', 'dtype', 's_shift'),
    [
        pytest.param(10, torch.float16, 12.0, id='T10-fp16-shift12'),
        pytest.param(70, torch.float16, 12.0, id='T70-fp16-shift12'),
        pytest.param(70, torch.bfloat16, 100.0, id='T70-bf16-shift100'),
        pytest.param(85, torch.float32, 100.0, id='T85-fp32-shift100'),
    ],
)
def test_chunk_abc_partial_last_chunk_large_logits(T: int, dtype: torch.dtype, s_shift: float):
    torch.manual_seed(42)
    B, H, D, M = 1, 2, 32, 16
    q = torch.randn((B, T, H, D), dtype=dtype, device=device).requires_grad_()
    k = torch.randn((B, T, H, D), dtype=dtype, device=device).requires_grad_()
    v = torch.randn((B, T, H, D), dtype=dtype, device=device).requires_grad_()
    s = (torch.randn((B, T, H, M), dtype=dtype, device=device) * 0.5 + s_shift).detach().requires_grad_()
    do = torch.randn_like(v)

    ref, (ref_hk, ref_hv) = naive_recurrent_abc(
        *(x.float().transpose(1, 2) for x in (q, k, v, s)),
        output_final_state=True,
    )
    ref = ref.transpose(1, 2)
    ref.backward(do.float())
    ref_dq, q.grad = q.grad.clone(), None
    ref_dk, k.grad = k.grad.clone(), None
    ref_dv, v.grad = v.grad.clone(), None
    ref_ds, s.grad = s.grad.clone(), None

    tri, (tri_hk, tri_hv) = chunk_abc(q, k, v, s, output_final_state=True)
    tri.backward(do)
    tri_dq, q.grad = q.grad.clone(), None
    tri_dk, k.grad = k.grad.clone(), None
    tri_dv, v.grad = v.grad.clone(), None
    tri_ds, s.grad = s.grad.clone(), None

    for name, tensor in [('o', tri), ('dq', tri_dq), ('dk', tri_dk), ('dv', tri_dv), ('ds', tri_ds)]:
        assert torch.isfinite(tensor).all(), f'{name} contains non-finite values'

    tol = 0.01 if dtype == torch.bfloat16 else 0.005
    assert_close('  o', ref, tri, tol)
    assert_close(' hk', ref_hk, tri_hk, tol)
    assert_close(' hv', ref_hv, tri_hv, tol)
    assert_close(' dq', ref_dq, tri_dq, tol)
    assert_close(' dk', ref_dk, tri_dk, tol)
    assert_close(' dv', ref_dv, tri_dv, tol)
    assert_close(' ds', ref_ds, tri_ds, tol)


def test_chunk_abc_bwd_normalizer_clamp_and_tile_mask():
    from fla.ops.abc.chunk import chunk_abc_bwd_kernel_K, chunk_abc_bwd_kernel_V

    # Nonzero dh on a partial final chunk (T = 70, BT = 64): exp(s - z[T - 1]) = exp(0) = 1.
    B, H, T, K, V, BT = 1, 1, 70, 16, 16, 64
    NT = 2
    s = torch.full((B, H, T, K), 2.0, dtype=torch.float32, device=device)
    v = torch.ones((B, H, T, V), dtype=torch.float32, device=device)
    z = torch.full((B, H, T, K), 2.0, dtype=torch.float32, device=device)
    h = torch.zeros((B, H, NT * K, V), dtype=torch.float32, device=device)
    A = torch.zeros((B, H, T, BT), dtype=torch.float32, device=device)
    do = torch.zeros((B, H, T, V), dtype=torch.float32, device=device)
    dh = torch.ones((B, H, NT * K, V), dtype=torch.float32, device=device)
    dq = torch.empty((B, H, T, K), dtype=torch.float32, device=device)
    dk = torch.empty((B, H, T, K), dtype=torch.float32, device=device)
    dv = torch.empty((1, B, H, T, V), dtype=torch.float32, device=device)
    dA = torch.zeros((B, H, T, BT), dtype=torch.float32, device=device)

    chunk_abc_bwd_kernel_V[(NT, B * H)](
        s, v, z, h, A, do, dh, dq, dk, dv, dA,
        scale=1.0, T=T, K=K, V=V, BT=BT, BK=16, BV=16, NT=NT,
        num_warps=2, num_stages=1,
    )
    assert_close('bwd_V tail dv', torch.full_like(dv[0, :, :, 64:], float(K)), dv[0, :, :, 64:], 1e-4)

    q_k = torch.zeros((B, H, T, K), dtype=torch.float32, device=device)
    k_k = torch.ones((B, H, T, K), dtype=torch.float32, device=device)
    Ak_out = torch.zeros((1, B, H, T, BT), dtype=torch.float32, device=device)
    dq_k = torch.empty((B, H, T, K), dtype=torch.float32, device=device)
    dk_k = torch.empty((B, H, T, K), dtype=torch.float32, device=device)
    ds_k = torch.empty((1, B, H, T, V), dtype=torch.float32, device=device)
    dAk = torch.zeros((B, H, T, BT), dtype=torch.float32, device=device)

    chunk_abc_bwd_kernel_K[(NT, B * H)](
        q_k, k_k, s, z, h, Ak_out, do, dh, dq_k, dk_k, ds_k, dAk,
        scale=1.0, T=T, K=K, V=V, BT=BT, BK=16, BV=16, NT=NT,
        num_warps=2, num_stages=1,
    )
    assert_close('bwd_K tail dk', torch.full_like(dk_k[:, :, 64:], float(V)), dk_k[:, :, 64:], 1e-4)

    # Non-power-of-2 slot dim (M = 12 < BM = 16) on an interior chunk:
    # flattened mask o_zc < T * M reads z[64, 0..3] into padded lanes 12..15,
    # overflowing exp(0 - (-20)) to +inf in fp16 and poisoning tl.dot with NaN.
    T2, M2, D2 = 128, 12, 16
    s2 = torch.zeros((B, H, T2, M2), dtype=torch.float16, device=device)
    v2 = torch.ones((B, H, T2, D2), dtype=torch.float16, device=device)
    z2 = torch.zeros((B, H, T2, M2), dtype=torch.float32, device=device)
    z2[:, :, 64:, :] = -20.0
    h2 = torch.zeros((B, H, 2 * M2, D2), dtype=torch.float16, device=device)
    A2 = torch.zeros((B, H, T2, BT), dtype=torch.float16, device=device)
    do2 = torch.zeros((B, H, T2, D2), dtype=torch.float16, device=device)
    dh2 = torch.zeros((B, H, 2 * M2, D2), dtype=torch.float16, device=device)
    dq2 = torch.empty((B, H, T2, M2), dtype=torch.float16, device=device)
    dk2 = torch.empty((B, H, T2, M2), dtype=torch.float16, device=device)
    dv2 = torch.empty((1, B, H, T2, D2), dtype=torch.float16, device=device)
    dA2 = torch.zeros((B, H, T2, BT), dtype=torch.float16, device=device)

    chunk_abc_bwd_kernel_V[(2, B * H)](
        s2, v2, z2, h2, A2, do2, dh2, dq2, dk2, dv2, dA2,
        scale=1.0, T=T2, K=M2, V=D2, BT=BT, BK=16, BV=16, NT=2,
        num_warps=2, num_stages=1,
    )
    assert torch.isfinite(dv2[0, :, :, :64]).all(), 'bwd_V interior chunk dv poisoned by cross-row z load'

    q2 = torch.zeros((B, H, T2, D2), dtype=torch.float16, device=device)
    k2 = torch.ones((B, H, T2, D2), dtype=torch.float16, device=device)
    hk2 = torch.zeros((B, H, 2 * D2, M2), dtype=torch.float16, device=device)
    dhk2 = torch.zeros((B, H, 2 * D2, M2), dtype=torch.float16, device=device)
    do2_k = torch.zeros((B, H, T2, M2), dtype=torch.float16, device=device)
    Ak2 = torch.zeros((1, B, H, T2, BT), dtype=torch.float16, device=device)
    dq2_k = torch.empty((B, H, T2, D2), dtype=torch.float16, device=device)
    dk2_k = torch.empty((B, H, T2, D2), dtype=torch.float16, device=device)
    ds2_k = torch.empty((1, B, H, T2, M2), dtype=torch.float16, device=device)
    dAk2 = torch.zeros((B, H, T2, BT), dtype=torch.float16, device=device)

    chunk_abc_bwd_kernel_K[(2, B * H)](
        q2, k2, s2, z2, hk2, Ak2, do2_k, dhk2, dq2_k, dk2_k, ds2_k, dAk2,
        scale=1.0, T=T2, K=D2, V=M2, BT=BT, BK=16, BV=16, NT=2,
        num_warps=2, num_stages=1,
    )
    assert torch.isfinite(dk2_k[:, :, :64]).all(), 'bwd_K interior chunk dk poisoned by cross-row z load'


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16], ids=["fp32", "fp16"])
def test_chunk_abc_continuation(dtype):
    torch.manual_seed(42)
    q, k, v = (torch.randn(2, 67, 2, 32, dtype=dtype, device=device) for _ in range(3))
    s = torch.randn(2, 67, 2, 24, dtype=dtype, device=device)
    ref, (hk, hv) = naive_recurrent_abc(
        *(x.float().transpose(1, 2) for x in (q, k, v, s)),
        output_final_state=True,
    )
    state = None
    for start, end in [(0, 1), (1, 66), (66, 67)]:
        o, state = chunk_abc(
            *(x[:, start:end] for x in (q, k, v, s)),
            initial_state=state,
            output_final_state=True,
            output_normalizer=True,
        )
        assert_close('o', ref.transpose(1, 2)[:, start:end], o, 0.005)
        torch.testing.assert_close(state[2], s[:, :end].float().logsumexp(1, keepdim=True))
    assert_close('hk', hk, state[0], 0.005)
    assert_close('hv', hv, state[1], 0.005)


@pytest.mark.parametrize("op", [chunk_abc, chunk_gsa, fused_recurrent_gsa])
def test_slot_weight_in_single_token_decode(op):
    # both prefixes produce zero keys and values, but their total weights are 1 and 3.
    x = torch.zeros(2, 1, 1, 16, device=device)
    s = torch.ones_like(x)
    s[1] = 3
    _, state = op(x, x, x, s.log(), output_final_state=True, output_normalizer=True)
    o, _ = op(x, x, torch.ones_like(x), x, initial_state=state)
    torch.testing.assert_close(o, (1 + s).reciprocal())


@pytest.mark.parametrize("op", [chunk_abc, chunk_gsa, fused_recurrent_gsa])
def test_slot_normalizer_validation(op):
    x = torch.zeros(1, 1, 1, 16, device=device)
    h = torch.zeros(1, 1, 16, 16, device=device)
    with pytest.raises(ValueError, match="output_final_state"):
        op(x, x, x, x, output_normalizer=True)
    with pytest.raises(ValueError, match="FP32"):
        op(x, x, x, x, initial_state=(h, h, x.half()))
    with pytest.raises(ValueError, match="shape"):
        op(x, x, x, x, initial_state=(h, h, x.squeeze(1)))
