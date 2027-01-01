# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch

from fla.ops.parattt import (
    chunk_parattt,
    fused_recurrent_step_parattt,
    naive_picard_parattt,
    naive_recurrent_parattt,
    recurrent_step_parattt,
)
from fla.ops.parattt.delta_rule import chunk_shared_gated_delta_rule, prepare_key_factor
from fla.ops.parattt.epilogue import anchored_target, hidden_features, hidden_update
from fla.ops.parattt.kernels import parattt_chunk_bwd_dqkwg
from fla.ops.parattt.kgrad import chunk_gated_delta_rule_kgrad
from fla.ops.parattt.naive import (
    hidden_grad,
    init_state_parattt,
    naive_recurrent_delta_rule,
    naive_recurrent_kgrad,
    unit_ball_proj,
)
from fla.ops.utils.constant import RCP_LN2
from fla.utils import assert_close, device


def rms_norm(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-8)


def make_inputs(B, T, H, K, D, V, readout='centered', dtype=torch.float32, requires_grad=False):
    """Raw inputs and slow weights of one memory; `q` and `k` are unnormalized leaves."""
    lr_readout, lr_hidden = torch.sigmoid(torch.randn(B, T, H)), torch.sigmoid(torch.randn(B, T, H))
    # the clamps: a readout learning rate below 1e-4, hidden learning rates of zero and above one
    lr_readout[0, 0, 0] = 3e-5
    lr_hidden[0, 0, 0], lr_hidden[0, -1, 0] = 0.0, 1.5
    inputs = dict(
        q=torch.randn(B, T, H, K),
        k=torch.randn(B, T, H, K),
        v=torch.randn(B, T, H, V),
        g=torch.nn.functional.logsigmoid(torch.randn(B, T, H) + 3),
        lr_readout=lr_readout,
        lr_hidden=lr_hidden,
        W1=torch.randn(H, D, K) * K ** -0.5,
        b1=torch.randn(H, D) * 0.1,
        gain=torch.rand(H) + 0.5,
    )
    if readout != 'zero':
        inputs['W2'] = torch.randn(H, D, V) * 0.3
    return {name: x.to(device, dtype).requires_grad_(requires_grad) for name, x in inputs.items()}


def normalized(inputs):
    # the learning rates are handed over as non-contiguous views of one tensor, as the layer does
    lr_hidden, lr_readout = torch.cat([inputs['lr_hidden'], inputs['lr_readout']], -1).chunk(2, dim=-1)
    return {
        **inputs, 'q': rms_norm(inputs['q']), 'k': rms_norm(inputs['k']), 'lr_hidden': lr_hidden, 'lr_readout': lr_readout,
    }


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'K', 'D', 'V', 'readout'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-K{}-D{}-V{}-{}".format(*test))
        for test in [
            (2, 12, 2, 8, 8, 6, 'centered'),
            (1, 17, 3, 6, 10, 4, 'uncentered'),
            (2, 9, 2, 8, 8, 8, 'zero'),
        ]
    ],
)
def test_naive_fixed_point(B: int, T: int, H: int, K: int, D: int, V: int, readout: str):
    # undamped, every iteration makes one more token exact: T iterations reproduce the sequential recurrence
    torch.manual_seed(42)
    inputs = normalized(make_inputs(B, T, H, K, D, V, readout, dtype=torch.float64))
    ref, ref_state = naive_recurrent_parattt(**inputs, readout=readout, output_final_state=True)
    out, state = naive_picard_parattt(**inputs, num_iters=T, damping=1.0, readout=readout, output_final_state=True)
    assert_close('o', ref, out, 1e-9)
    for name, r, s in zip(('S', 'M_k', 'M_q'), ref_state, state):
        assert_close(name, r, s, 1e-9)

    # a frozen hidden layer is the zero-iteration case
    ref, _ = naive_recurrent_parattt(**inputs, readout=readout, update_hidden=False)
    out, _ = naive_picard_parattt(**inputs, num_iters=0, readout=readout)
    assert_close('o (frozen)', ref, out, 1e-9)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'shifted', 'share_key_factor'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-D{}-shifted{}-share{}".format(*test))
        for test in [
            (2, 63, 2, 64, True, False),
            (2, 200, 3, 32, True, True),
            (1, 65, 2, 128, False, False),
            (2, 130, 2, 64, False, True),
        ]
    ],
)
def test_chunk_shared_gated_delta_rule(B: int, T: int, H: int, D: int, shifted: bool, share_key_factor: bool):
    torch.manual_seed(42)
    q = torch.randn(B, T, H, D, device=device).requires_grad_(True)
    k = torch.nn.functional.normalize(torch.randn(B, T, H, D, device=device), dim=-1).requires_grad_(True)
    v = torch.randn(B, T, H, D, device=device).requires_grad_(True)
    # g and beta are non-contiguous views, as when they are slices of one projection
    gb = torch.randn(B, T, 2 * H, device=device).requires_grad_(True)
    g, beta = torch.nn.functional.logsigmoid(gb[..., :H] + 3), torch.sigmoid(gb[..., H:])
    do, dht = torch.randn_like(v), torch.randn(B, H, D, D, device=device)

    # a shared key factor is reused by a second scan with other queries and values, as in the ParaTTT iteration
    key_factor = prepare_key_factor(k, g, beta) if share_key_factor else None
    if share_key_factor:
        chunk_shared_gated_delta_rule(q=torch.randn_like(q), k=k, v=torch.randn_like(v), g=g, beta=beta, key_factor=key_factor)
        assert key_factor['w'] is not None
    tri, tri_state = chunk_shared_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        key_factor=key_factor,
        shifted=shifted,
        output_final_state=True,
    )
    tri_grads = torch.autograd.grad((tri * do).sum() + (tri_state * dht).sum(), (q, k, v, gb), retain_graph=True)

    ref, ref_state = naive_recurrent_delta_rule(q=q, k=k, v=v, g=g, beta=beta, shifted=shifted)
    ref_grads = torch.autograd.grad((ref * do).sum() + (ref_state * dht).sum(), (q, k, v, gb))

    assert_close('o', ref, tri, 0.005)
    assert_close('ht', ref_state, tri_state, 0.005)
    for name, r, t in zip(('dq', 'dk', 'dv', 'dgb'), ref_grads, tri_grads):
        assert_close(name, r, t, 0.007)


@pytest.mark.parametrize(
    ('B', 'H', 'D', 'cu_seqlens'),
    [
        pytest.param(*test, id="B{}-H{}-D{}-cu_seqlens{}".format(*test))
        for test in [
            (2, 2, 64, [0, 100]),
            (1, 2, 32, [0, 15, 100, 300]),
        ]
    ],
)
def test_chunk_shared_gated_delta_rule_dv_damping(B: int, H: int, D: int, cu_seqlens: list[int]):
    # the damping divides dv by sqrt(1 + damping * |dv|^2 / (|do|^2 + eps)), with the norms over the tokens of a sequence,
    # and leaves the outputs and the other gradients unchanged
    torch.manual_seed(42)
    T, damping, eps = cu_seqlens[-1], 1.0, 1e-12
    q = torch.randn(B, T, H, D, device=device).requires_grad_(True)
    k = torch.nn.functional.normalize(torch.randn(B, T, H, D, device=device), dim=-1).requires_grad_(True)
    v = torch.randn(B, T, H, D, device=device).requires_grad_(True)
    g = torch.nn.functional.logsigmoid(torch.randn(B, T, H, device=device) + 3).requires_grad_(True)
    beta = torch.sigmoid(torch.randn(B, T, H, device=device)).requires_grad_(True)
    do = torch.randn_like(v)
    kwargs = dict(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        shifted=True,
        cu_seqlens=torch.tensor(cu_seqlens, dtype=torch.long, device=device) if len(cu_seqlens) > 2 else None,
    )

    plain, _ = chunk_shared_gated_delta_rule(**kwargs)
    dq, dk, dv, dg, db = torch.autograd.grad((plain * do).sum(), (q, k, v, g, beta))
    damped, _ = chunk_shared_gated_delta_rule(**kwargs, dv_damping=damping, dv_damping_eps=eps)
    tri_grads = torch.autograd.grad((damped * do).sum(), (q, k, v, g, beta))

    ref_dv = torch.cat([
        dv[:, bos:eos] / torch.sqrt(
            1 + damping * dv[:, bos:eos].square().sum(1, keepdim=True) / (do[:, bos:eos].square().sum(1, keepdim=True) + eps),
        )
        for bos, eos in zip(cu_seqlens[:-1], cu_seqlens[1:])
    ], 1)
    assert torch.equal(plain, damped)
    for name, r, t in zip(('dq', 'dk', 'dv', 'dg', 'db'), (dq, dk, ref_dv, dg, db), tri_grads):
        assert_close(name, r, t, 1e-5)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'use_offset'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-D{}-offset{}".format(*test))
        for test in [
            (2, 63, 2, 64, False),
            (2, 200, 3, 32, True),
            (1, 130, 2, 128, True),
        ]
    ],
)
def test_chunk_kgrad(B: int, T: int, H: int, D: int, use_offset: bool):
    torch.manual_seed(42)
    k = torch.nn.functional.normalize(torch.randn(B, T, H, D, device=device), dim=-1).requires_grad_(True)
    v = torch.randn(B, T, H, D, device=device).requires_grad_(True)
    g = torch.nn.functional.logsigmoid(torch.randn(B, T, H, device=device) + 3).requires_grad_(True)
    beta = torch.sigmoid(torch.randn(B, T, H, device=device)).requires_grad_(True)
    offset = (torch.randn(H, D, D, device=device) * 0.3).requires_grad_(True) if use_offset else None
    leaves = [k, v, g, beta] + ([offset] if use_offset else [])
    names = ['dk', 'dv', 'dg', 'db'] + (['doffset'] if use_offset else [])
    de = torch.randn_like(k)

    tri = chunk_gated_delta_rule_kgrad(k=k, v=v, g=g, beta=beta, readout_offset=offset)
    (tri * de).sum().backward()
    tri_grads = [x.grad.clone() for x in leaves]
    for x in leaves:
        x.grad = None

    ref = naive_recurrent_kgrad(k=k, v=v, g=g, beta=beta, readout_offset=offset)
    (ref * de).sum().backward()
    ref_grads = [x.grad for x in leaves]

    assert_close('e', ref, tri, 0.005)
    for name, r, t in zip(names, ref_grads, tri_grads):
        assert_close(name, r, t, 0.007)


def test_chunk_kgrad_cumsum_gate():
    # with `g_is_cumsum`, `g` is the chunk-local cumulative gate in log2 units
    torch.manual_seed(42)
    B, T, H, D = 2, 130, 2, 64
    k = torch.nn.functional.normalize(torch.randn(B, T, H, D, device=device), dim=-1).requires_grad_(True)
    v = torch.randn(B, T, H, D, device=device).requires_grad_(True)
    beta = torch.sigmoid(torch.randn(B, T, H, device=device)).requires_grad_(True)
    g = torch.nn.functional.logsigmoid(torch.randn(B, T, H, device=device) + 3)
    g_cumsum = torch.cat([chunk.cumsum(1) for chunk in g.split(64, dim=1)], 1).mul(RCP_LN2).requires_grad_(True)
    leaves = (k, v, g_cumsum, beta)
    de = torch.randn_like(k)

    tri = chunk_gated_delta_rule_kgrad(k=k, v=v, g=g_cumsum, beta=beta, g_is_cumsum=True)
    tri_grads = torch.autograd.grad((tri * de).sum(), leaves)

    # the gates of the reference are the differences of the cumulative gate within each chunk
    ref_g = torch.cat([chunk.diff(dim=1, prepend=torch.zeros_like(chunk[:, :1])) for chunk in g_cumsum.split(64, dim=1)], 1)
    ref = naive_recurrent_kgrad(k=k, v=v, g=ref_g / RCP_LN2, beta=beta)
    ref_grads = torch.autograd.grad((ref * de).sum(), leaves)

    assert_close('e', ref, tri, 0.005)
    for name, r, t in zip(('dk', 'dv', 'dg', 'db'), ref_grads, tri_grads):
        assert_close(name, r, t, 0.007)


@pytest.mark.parametrize(
    ('H', 'D', 'use_offset', 'cu_seqlens'),
    [
        pytest.param(*test, id="H{}-D{}-offset{}-cu_seqlens{}".format(*test))
        for test in [
            (2, 64, True, [0, 15, 100, 300]),
            (2, 32, False, [0, 64, 65, 200]),
        ]
    ],
)
def test_chunk_kgrad_varlen(H: int, D: int, use_offset: bool, cu_seqlens: list[int]):
    torch.manual_seed(42)
    T = cu_seqlens[-1]
    k = torch.nn.functional.normalize(torch.randn(1, T, H, D, device=device), dim=-1).requires_grad_(True)
    v = torch.randn(1, T, H, D, device=device).requires_grad_(True)
    g = torch.nn.functional.logsigmoid(torch.randn(1, T, H, device=device) + 3).requires_grad_(True)
    beta = torch.sigmoid(torch.randn(1, T, H, device=device)).requires_grad_(True)
    offset = (torch.randn(H, D, D, device=device) * 0.3).requires_grad_(True) if use_offset else None
    leaves = [k, v, g, beta] + ([offset] if use_offset else [])
    names = ['dk', 'dv', 'dg', 'db'] + (['doffset'] if use_offset else [])
    de = torch.randn_like(k)

    tri = chunk_gated_delta_rule_kgrad(
        k=k,
        v=v,
        g=g,
        beta=beta,
        cu_seqlens=torch.tensor(cu_seqlens, dtype=torch.long, device=device),
        readout_offset=offset,
    )
    tri_grads = torch.autograd.grad((tri * de).sum(), leaves)

    ref = torch.cat([
        naive_recurrent_kgrad(
            k=k[:, bos:eos],
            v=v[:, bos:eos],
            g=g[:, bos:eos],
            beta=beta[:, bos:eos],
            readout_offset=offset,
        )
        for bos, eos in zip(cu_seqlens[:-1], cu_seqlens[1:])
    ], 1)
    ref_grads = torch.autograd.grad((ref * de).sum(), leaves)

    assert_close('e', ref, tri, 0.005)
    for name, r, t in zip(names, ref_grads, tri_grads):
        assert_close(name, r, t, 0.007)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'scale', 'use_a', 'use_bias'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-D{}-scale{}-a{}-bias{}".format(*test))
        for test in [
            (2, 9, 2, 64, 0.1, True, True),
            (2, 9, 2, 64, 3.0, True, True),
            (1, 7, 3, 50, 1.0, False, True),
            (2, 5, 2, 128, 1.0, True, False),
        ]
    ],
)
def test_hidden_features(B: int, T: int, H: int, D: int, scale: float, use_a: bool, use_bias: bool):
    # scale 0.1 keeps the activations inside the unit ball, scale 3 outside
    torch.manual_seed(42)
    a = (torch.randn(B, T, H, D, device=device) * scale).requires_grad_(True) if use_a else None
    z0 = (torch.randn(B, T, H, D, device=device) * scale).requires_grad_(True)
    b1 = (torch.randn(H, D, device=device) * 0.1).requires_grad_(True) if use_bias else None
    leaves = [x for x in (a, z0, b1) if x is not None]
    names = [name for name, x in zip(('da', 'dz0', 'db1'), (a, z0, b1)) if x is not None]
    dphi, dz, dh = (torch.randn(B, T, H, D, device=device) for _ in range(3))

    tri = hidden_features(a, z0, b1, save=True)
    tri_grads = torch.autograd.grad(sum((o * d).sum() for o, d in zip(tri, (dphi, dz, dh))), leaves)

    ref_z = z0 + (a if use_a else 0) + (b1 if use_bias else 0)
    ref_h = torch.nn.functional.silu(ref_z)
    ref = (unit_ball_proj(ref_h), ref_z, ref_h)
    ref_grads = torch.autograd.grad(sum((o * d).sum() for o, d in zip(ref, (dphi, dz, dh))), leaves)

    for name, r, t in zip(('phi', 'z', 'h'), ref, tri):
        assert_close(name, r, t, 1e-5)
    for name, r, t in zip(names, ref_grads, tri_grads):
        assert_close(name, r, t, 1e-5)
    assert_close('phi (no save)', ref[0], hidden_features(a, z0, b1), 1e-5)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'use_r', 'r_scale'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-D{}-r{}-scale{}".format(*test))
        for test in [
            (2, 9, 2, 64, True, 0.125),
            (1, 7, 3, 50, True, 1.0),
            (2, 5, 2, 32, False, 1.0),
        ]
    ],
)
def test_anchored_target(B: int, T: int, H: int, D: int, use_r: bool, r_scale: float):
    torch.manual_seed(42)
    p = torch.randn(B, T, H, D, device=device).requires_grad_(True)
    scale = torch.rand(B, T, H, device=device).add(0.5).requires_grad_(True)
    r = torch.randn(B, T, H, D, device=device).requires_grad_(True) if use_r else None
    leaves = [p, scale] + ([r] if use_r else [])
    names = ['dp', 'ds'] + (['dr'] if use_r else [])
    dy = torch.randn(B, T, H, D, device=device)

    tri = anchored_target(p, scale, r, r_scale=r_scale)
    tri_grads = torch.autograd.grad((tri * dy).sum(), leaves)

    ref = scale.unsqueeze(-1) * p + (r_scale * r if use_r else 0)
    ref_grads = torch.autograd.grad((ref * dy).sum(), leaves)

    assert_close('y', ref, tri, 1e-5)
    for name, r_grad, t_grad in zip(names, ref_grads, tri_grads):
        assert_close(name, r_grad, t_grad, 1e-5)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'scale', 'use_prev'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-D{}-scale{}-prev{}".format(*test))
        for test in [
            (2, 9, 2, 64, 0.1, True),
            (2, 9, 2, 64, 3.0, True),
            (1, 7, 3, 50, 1.0, False),
        ]
    ],
)
def test_hidden_update(B: int, T: int, H: int, D: int, scale: float, use_prev: bool):
    torch.manual_seed(42)
    e = torch.randn(B, T, H, D, device=device).requires_grad_(True)
    z = (torch.randn(B, T, H, D, device=device) * scale).requires_grad_(True)
    lr_hidden = torch.sigmoid(torch.randn(B, T, H, device=device)).requires_grad_(True)
    lr_readout = torch.sigmoid(torch.randn(B, T, H, device=device)).requires_grad_(True)
    p_prev = torch.randn(B, T, H, D, device=device).requires_grad_(True) if use_prev else None
    leaves = [e, z, lr_hidden, lr_readout] + ([p_prev] if use_prev else [])
    names = ['de', 'dz', 'dlr_hidden', 'dlr_readout'] + (['dp_prev'] if use_prev else [])
    dp = torch.randn(B, T, H, D, device=device)
    damping = 0.8

    # h is a function of z here, so that dz also covers the gradient with respect to h
    tri = hidden_update(e, z, torch.nn.functional.silu(z), lr_hidden, lr_readout, p_prev=p_prev, damping=damping)
    tri_grads = torch.autograd.grad((tri * dp).sum(), leaves)

    ref = -lr_hidden.unsqueeze(-1) * hidden_grad(e, z, lr_readout)
    ref = p_prev + damping * (ref - p_prev) if use_prev else damping * ref
    ref_grads = torch.autograd.grad((ref * dp).sum(), leaves)

    assert_close('p', ref, tri, 1e-5)
    for name, r, t in zip(names, ref_grads, tri_grads):
        assert_close(name, r, t, 1e-5)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'K', 'D', 'V', 'num_iters', 'damping', 'readout', 'hidden_grad_damping'),
    [
        pytest.param(
            *test,
            id="B{}-T{}-H{}-K{}-D{}-V{}-N{}-damping{}-{}-grad_damping{}".format(*test),
            marks=pytest.mark.smoke if i == 0 else (),
        )
        for i, test in enumerate([
            (2, 63, 2, 64, 64, 64, 2, 0.8, 'centered', None),
            (2, 200, 3, 32, 32, 32, 2, 0.8, 'centered', 1.0),
            (1, 130, 2, 128, 128, 128, 2, 0.8, 'centered', None),
            (2, 100, 2, 64, 64, 64, 1, 0.8, 'centered', None),
            (2, 100, 2, 64, 64, 64, 3, 1.0, 'centered', None),
            (2, 100, 2, 64, 32, 64, 0, 0.8, 'centered', None),
            (2, 100, 2, 64, 32, 64, 2, 0.8, 'centered', None),
            (2, 100, 2, 64, 64, 128, 2, 0.8, 'centered', None),
            (2, 70, 2, 48, 48, 48, 2, 0.8, 'centered', None),
            (1, 70, 2, 256, 64, 64, 2, 0.8, 'centered', None),
            (2, 5, 2, 64, 64, 64, 2, 0.8, 'centered', None),
            (2, 100, 2, 64, 64, 64, 2, 0.8, 'uncentered', 1.0),
            (2, 100, 2, 64, 64, 64, 2, 0.8, 'zero', None),
        ])
    ],
)
def test_chunk(
    B: int,
    T: int,
    H: int,
    K: int,
    D: int,
    V: int,
    num_iters: int,
    damping: float,
    readout: str,
    hidden_grad_damping: float | None,
):
    torch.manual_seed(42)
    inputs = make_inputs(B, T, H, K, D, V, readout, requires_grad=True)
    leaves = list(inputs.items())
    do = torch.randn(B, T, H, V, device=device)

    tri, tri_state = chunk_parattt(
        **normalized(inputs),
        num_iters=num_iters,
        damping=damping,
        readout=readout,
        output_final_state=True,
        hidden_grad_damping=hidden_grad_damping,
    )
    (tri * do).sum().backward()
    tri_grads = {name: x.grad.clone() if x.grad is not None else None for name, x in leaves}
    for _, x in leaves:
        x.grad = None

    ref, ref_state = naive_picard_parattt(
        **normalized(inputs),
        num_iters=num_iters,
        damping=damping,
        readout=readout,
        output_final_state=True,
        hidden_grad_damping=hidden_grad_damping,
    )
    (ref * do).sum().backward()

    assert_close('o', ref, tri, 0.005)
    for name, r, t in zip(('S', 'M_k', 'M_q'), ref_state, tri_state):
        assert_close(name, r, t, 0.005)
    for name, x in leaves:
        # an input that does not affect the output (e.g. the hidden learning rate with num_iters=0) has no gradient
        ref_grad = torch.zeros_like(x) if x.grad is None else x.grad
        tri_grad = torch.zeros_like(x) if tri_grads[name] is None else tri_grads[name]
        # the per-head gain gradient is a sum over all tokens with heavy cancellation, hence the looser tolerance
        assert_close(f'd{name}', ref_grad, tri_grad, 0.1 if name == 'gain' else 0.015)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'readout'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-D{}-{}".format(*test))
        for test in [
            (2, 24, 2, 64, 'centered'),
            (2, 16, 2, 32, 'uncentered'),
            (2, 16, 2, 32, 'zero'),
            (2, 80, 2, 64, 'centered'),
        ]
    ],
)
def test_chunk_fixed_point(B: int, T: int, H: int, D: int, readout: str):
    # the chunkwise kernels reach the sequential recurrence, outputs and final states, after T undamped iterations
    torch.manual_seed(42)
    inputs = normalized(make_inputs(B, T, H, D, D, D, readout))
    ref, ref_state = naive_recurrent_parattt(**inputs, readout=readout, output_final_state=True)
    tri, tri_state = chunk_parattt(**inputs, num_iters=T, damping=1.0, readout=readout, output_final_state=True)
    assert_close('o', ref, tri, 0.01)
    for name, r, t in zip(('S', 'M_k', 'M_q'), ref_state, tri_state):
        assert_close(name, r, t, 0.01)


@pytest.mark.parametrize(
    ('H', 'D', 'readout', 'hidden_grad_damping', 'cu_seqlens'),
    [
        pytest.param(
            *test,
            id="H{}-D{}-{}-grad_damping{}-cu_seqlens{}".format(*test),
            marks=pytest.mark.smoke if i == 0 else (),
        )
        for i, test in enumerate([
            (2, 64, 'centered', 1.0, [0, 15, 100, 300]),
            (2, 32, 'zero', None, [0, 64, 65, 200]),
            (2, 32, 'centered', 1.0, [0, 0, 40, 40, 100, 100]),
        ])
    ],
)
def test_chunk_varlen(H: int, D: int, readout: str, hidden_grad_damping: float | None, cu_seqlens: list[int]):
    torch.manual_seed(42)
    T = cu_seqlens[-1]
    inputs = make_inputs(1, T, H, D, D, D, readout, requires_grad=True)
    leaves = list(inputs.items())
    per_token = ('q', 'k', 'v', 'g', 'lr_readout', 'lr_hidden')
    do = torch.randn(1, T, H, D, device=device)

    tri, tri_state = chunk_parattt(
        **normalized(inputs),
        readout=readout,
        output_final_state=True,
        cu_seqlens=torch.tensor(cu_seqlens, dtype=torch.long, device=device),
        hidden_grad_damping=hidden_grad_damping,
    )
    tri_grads = torch.autograd.grad((tri * do).sum(), [x for _, x in leaves])

    # sequences without a token are skipped by the reference
    nonempty = [i for i, (bos, eos) in enumerate(zip(cu_seqlens[:-1], cu_seqlens[1:])) if eos > bos]
    refs = [
        naive_picard_parattt(
            **{
                name: x[:, cu_seqlens[i]:cu_seqlens[i + 1]] if name in per_token else x
                for name, x in normalized(inputs).items()
            },
            readout=readout,
            output_final_state=True,
            hidden_grad_damping=hidden_grad_damping,
        )
        for i in nonempty
    ]
    ref = torch.cat([o for o, _ in refs], 1)
    ref_grads = torch.autograd.grad((ref * do).sum(), [x for _, x in leaves])

    assert_close('o', ref, tri, 0.005)
    for i, name in enumerate(('S', 'M_k', 'M_q')):
        assert_close(name, torch.cat([state[i] for _, state in refs], 0), tri_state[i][nonempty], 0.005)
    for (name, _), r, t in zip(leaves, ref_grads, tri_grads):
        assert_close(f'd{name}', r, t, 0.1 if name == 'gain' else 0.015)


def test_chunk_bwd_dqkwg_fp32_dh_h_reduction():
    """`tl.sum(b_h * b_dh)` in `parattt_chunk_bwd_dqkwg` must reduce in fp32."""
    torch.manual_seed(42)
    B, T, H, K = 1, 64, 2, 64
    zeros = torch.zeros(B, T, H, K, dtype=torch.bfloat16, device=device)
    g = torch.zeros(B, T, H, dtype=torch.float32, device=device)
    h = (torch.randn(B, 1, H, K, K, dtype=torch.float32, device=device) * 0.1 + 0.5).to(torch.bfloat16)
    dh = (torch.randn(B, 1, H, K, K, dtype=torch.float32, device=device) * 0.1 + 0.5).to(torch.bfloat16)

    _, _, _, dg = parattt_chunk_bwd_dqkwg(q=zeros, k=zeros, v=zeros, w=zeros, g=g, h=h, dv=zeros, do=zeros, dh=dh)
    dg_last_ref = (h.double() * dh.double()).sum(dim=(-2, -1))[:, 0, :].float()

    assert torch.isfinite(dg).all(), 'dg contains non-finite values'
    assert_close('dg_last', dg_last_ref, dg[:, -1, :], 1e-4)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'readout', 'update_hidden', 'dtype'),
    [
        pytest.param(
            *test,
            id="B{}-T{}-H{}-D{}-{}-update{}-{}".format(*test),
            marks=pytest.mark.smoke if i == 0 else (),
        )
        for i, test in enumerate([
            (2, 20, 2, 64, 'centered', True, torch.float32),
            (3, 20, 4, 128, 'centered', True, torch.bfloat16),
            (2, 20, 2, 32, 'uncentered', True, torch.float32),
            (2, 20, 2, 32, 'zero', True, torch.float32),
            (2, 20, 2, 64, 'centered', False, torch.float32),
            (2, 20, 2, 24, 'centered', True, torch.float32),
            (1, 5, 2, 256, 'centered', True, torch.float32),
        ])
    ],
)
def test_fused_recurrent_step(B: int, T: int, H: int, D: int, readout: str, update_hidden: bool, dtype: torch.dtype):
    # D=24 covers the PyTorch fallback for head dimensions that are not powers of two
    torch.manual_seed(42)
    inputs = normalized(make_inputs(B, T, H, D, D, D, readout))
    weights = {name: inputs.get(name) for name in ('W1', 'b1', 'W2', 'gain')}
    per_token = {name: inputs[name] for name in ('q', 'k', 'v', 'g', 'lr_readout', 'lr_hidden')}
    # the two copies of the fast hidden weights differ, as after a prefill with a finite number of iterations
    ref_state = tri_state = tuple(0.1 * torch.randn_like(x) for x in init_state_parattt(B, H, D, D, D, device=device))
    for t in range(T):
        step = {name: x[:, t] for name, x in per_token.items()}
        ref, ref_state = recurrent_step_parattt(
            **step,
            **weights,
            state=ref_state,
            readout=readout,
            update_hidden=update_hidden,
        )
        # every other token hands over unnormalized queries and keys and lets the kernel normalize them
        normalize = t % 2 == 1
        if normalize:
            step = {**step, 'q': 3 * step['q'], 'k': 0.5 * step['k']}
        tri, tri_state = fused_recurrent_step_parattt(
            **{name: x.to(dtype) for name, x in step.items()},
            **weights,
            state=tri_state,
            readout=readout,
            update_hidden=update_hidden,
            normalize=normalize,
        )
        assert tri.dtype == dtype
    tol = 1e-4 if dtype == torch.float32 else 0.02
    assert_close('o', ref, tri.float(), tol)
    for name, r, s in zip(('S', 'M_k', 'M_q'), ref_state, tri_state):
        assert_close(name, r, s, tol)


def test_fused_recurrent_step_unsupported():
    torch.manual_seed(42)
    B, H, D = 2, 2, 32
    inputs = normalized(make_inputs(B, 1, H, D, D, D, requires_grad=True))
    step = {name: x[:, 0] if name in ('q', 'k', 'v', 'g', 'lr_readout', 'lr_hidden') else x for name, x in inputs.items()}
    o, _ = fused_recurrent_step_parattt(**step, state=init_state_parattt(B, H, D, D, D, device=device))
    with pytest.raises(NotImplementedError, match='inference-only'):
        o.sum().backward()
    with pytest.raises(ValueError, match='The state holds 3 sequences'):
        fused_recurrent_step_parattt(**step, state=init_state_parattt(3, H, D, D, D, device=device))
    state = init_state_parattt(B, H, D, D, D, device=device)
    with pytest.raises(ValueError, match='W2 must be given'):
        fused_recurrent_step_parattt(**{**step, 'W2': None}, state=state)
    for name, shape in (('g', (B, H, 1)), ('b1', (1, H, D)), ('gain', (H, 1))):
        with pytest.raises(ValueError, match=f'{name} must have shape'):
            fused_recurrent_step_parattt(**{**step, name: step[name].reshape(shape)}, state=state)


@pytest.mark.parametrize('D', [24, 64], ids=['D24-fallback', 'D64-kernel'])
def test_fused_recurrent_step_autocast(D: int):
    # the recurrence computes in fp32 under autocast, in the kernel and in the PyTorch fallback
    torch.manual_seed(42)
    B, T, H = 2, 20, 2
    inputs = normalized(make_inputs(B, T, H, D, D, D))
    weights = {name: inputs[name] for name in ('W1', 'b1', 'W2', 'gain')}
    per_token = {name: inputs[name] for name in ('q', 'k', 'v', 'g', 'lr_readout', 'lr_hidden')}
    ref_state = tri_state = tuple(0.1 * torch.randn_like(x) for x in init_state_parattt(B, H, D, D, D, device=device))
    for t in range(T):
        step = {name: x[:, t] for name, x in per_token.items()}
        ref, ref_state = recurrent_step_parattt(**step, **weights, state=ref_state)
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16):
            tri, tri_state = fused_recurrent_step_parattt(**step, **weights, state=tri_state)
    assert tri.dtype == torch.float32
    assert_close('o', ref, tri, 1e-4)
    for name, r, s in zip(('S', 'M_k', 'M_q'), ref_state, tri_state):
        assert s.dtype == torch.float32
        assert_close(name, r, s, 1e-4)


@pytest.mark.parametrize(
    ('v_scale', 'W2_scale'),
    [
        pytest.param(1.0, 1.0, id='generic'),
        # as at the start of training: the hidden layer barely moves, so the readout learns from small feature differences
        pytest.param(0.01, 0.0, id='small-update'),
    ],
)
def test_chunk_autocast(v_scale: float, W2_scale: float):
    torch.manual_seed(42)
    inputs = make_inputs(2, 200, 2, 64, 64, 64, requires_grad=True)
    with torch.no_grad():
        inputs['v'].mul_(v_scale)
        inputs['W2'].mul_(W2_scale)
    leaves = list(inputs.items())
    do = torch.randn(2, 200, 2, 64, device=device)
    ref, _ = naive_picard_parattt(**normalized(inputs))
    ref_grads = torch.autograd.grad((ref * do).sum(), [x for _, x in leaves])
    with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16):
        # a layer under autocast hands over bf16 queries, keys and values
        cast = {name: x.to(torch.bfloat16) if name in ('q', 'k', 'v') else x for name, x in normalized(inputs).items()}
        tri, _ = chunk_parattt(**cast)
        assert tri.dtype == torch.bfloat16
        tri_grads = torch.autograd.grad((tri.float() * do).sum(), [x for _, x in leaves])
    # bf16 queries, keys and values carry a rounding error of 4e-3 into two iterations
    assert_close('o', ref, tri.float(), 0.03)
    for (name, _), r, t in zip(leaves, ref_grads, tri_grads):
        assert_close(f'd{name}', r, t, 0.1 if name == 'gain' else 0.05)


def test_chunk_optional_args_and_states():
    torch.manual_seed(42)
    B, T, H, D = 2, 70, 2, 64

    # 1. gain=None and b1=None with full backward (covers non-aliased da_fk/dz_k path)
    inputs = make_inputs(B, T, H, D, D, D, 'centered', requires_grad=True)
    inputs.pop('gain')
    inputs.pop('b1')
    leaves = list(inputs.items())
    do = torch.randn(B, T, H, D, device=device)
    dS = torch.randn(B, H, D, D, device=device)
    dM_k = torch.randn(B, H, D, D, device=device)
    dM_q = torch.randn(B, H, D, D, device=device)

    tri, tri_state = chunk_parattt(**normalized(inputs), output_final_state=True)
    loss_tri = (tri * do).sum() + sum((s * ds).sum() for s, ds in zip(tri_state, (dS, dM_k, dM_q)))
    tri_grads = torch.autograd.grad(loss_tri, [x for _, x in leaves])

    ref, ref_state = naive_picard_parattt(**normalized(inputs), output_final_state=True)
    loss_ref = (ref * do).sum() + sum((s * ds).sum() for s, ds in zip(ref_state, (dS, dM_k, dM_q)))
    ref_grads = torch.autograd.grad(loss_ref, [x for _, x in leaves])

    assert_close('o (gain=None, b1=None)', ref, tri, 0.005)
    for (name, _), r, t in zip(leaves, ref_grads, tri_grads):
        assert_close(f'd{name} (gain=None, b1=None)', r, t, 0.015)

    # 2. Final-state-only backward (do is None; q does not affect final state)
    state_grads = (dS, dM_k, dM_q)
    tri2, tri_state2 = chunk_parattt(**normalized(inputs), output_final_state=True)
    tri_grads2 = torch.autograd.grad(
        sum((s * ds).sum() for s, ds in zip(tri_state2, state_grads)),
        [x for _, x in leaves],
        allow_unused=True,
    )
    ref2, ref_state2 = naive_picard_parattt(**normalized(inputs), output_final_state=True)
    ref_grads2 = torch.autograd.grad(
        sum((s * ds).sum() for s, ds in zip(ref_state2, state_grads)),
        [x for _, x in leaves],
        allow_unused=True,
    )
    for (name, x), r, t in zip(leaves, ref_grads2, tri_grads2):
        r_g = torch.zeros_like(x) if r is None else r
        t_g = torch.zeros_like(x) if t is None else t
        assert_close(f'd{name} (state-only)', r_g, t_g, 0.015)

    # 3. Single-token sequence (T=1)
    t1_in = make_inputs(B, 1, H, D, D, D, 'centered', requires_grad=True)
    t1_do = torch.randn(B, 1, H, D, device=device)
    t1_tri, t1_tri_st = chunk_parattt(**normalized(t1_in), output_final_state=True)
    t1_tri_g = torch.autograd.grad((t1_tri * t1_do).sum(), list(t1_in.values()), allow_unused=True)
    t1_ref, t1_ref_st = naive_picard_parattt(**normalized(t1_in), output_final_state=True)
    t1_ref_g = torch.autograd.grad((t1_ref * t1_do).sum(), list(t1_in.values()), allow_unused=True)
    assert_close('o (T=1)', t1_ref, t1_tri, 0.005)
    for name, r, t in zip(('S', 'M_k', 'M_q'), t1_ref_st, t1_tri_st):
        assert_close(f'{name} (T=1)', r, t, 0.005)
    for (name, x), r, t in zip(t1_in.items(), t1_ref_g, t1_tri_g):
        r_g = torch.zeros_like(x) if r is None else r
        t_g = torch.zeros_like(x) if t is None else t
        if name == 'g':
            # for T=1 with zero initial state, exact dg=0; allow TF32 cancellation noise
            assert (t_g - r_g).abs().max().item() < 1e-3
        else:
            assert_close(f'd{name} (T=1)', r_g, t_g, 0.1 if name == 'gain' else 0.015)

    # 3. no_grad / inference_mode fast path and partial requires_grad
    with torch.no_grad():
        o_ng, st_ng = chunk_parattt(**normalized(inputs), output_final_state=True)
    assert_close('o (no_grad)', tri.detach(), o_ng, 1e-5)
    for name, s0, s1 in zip(('S', 'M_k', 'M_q'), tri_state, st_ng):
        assert_close(f'{name} (no_grad)', s0.detach(), s1, 1e-5)

    partial = {k: v.detach().clone().requires_grad_(k in ('W1', 'v')) for k, v in inputs.items()}
    o_p, _ = chunk_parattt(**normalized(partial))
    dw1_p, dv_p = torch.autograd.grad((o_p * do).sum(), (partial['W1'], partial['v']))
    o_r, _ = naive_picard_parattt(**normalized(partial))
    dw1_r, dv_r = torch.autograd.grad((o_r * do).sum(), (partial['W1'], partial['v']))
    assert_close('dW1 (partial)', dw1_r, dw1_p, 0.015)
    assert_close('dv (partial)', dv_r, dv_p, 0.015)

    # 4. B > 1 with cu_seqlens must raise ValueError
    with pytest.raises(ValueError, match='batch size is expected to be 1'):
        chunk_parattt(**normalized(inputs), cu_seqlens=torch.tensor([0, T], dtype=torch.long, device=device))

    # 5. per-token and per-head arguments of another shape must raise ValueError
    full = normalized(make_inputs(B, T, H, D, D, D, 'centered'))
    for name, shape in (('lr_readout', (B, T, H, 1)), ('g', (B, T, H, 1)), ('b1', (1, H, D)), ('gain', (H, 1))):
        with pytest.raises(ValueError, match=f'{name} must have shape'):
            chunk_parattt(**{**full, name: full[name].reshape(shape)})


def test_hidden_features_extended():
    torch.manual_seed(42)
    B, T, H, D = 2, 11, 2, 64
    a = torch.randn(B, T, H, D, device=device, requires_grad=True)
    z0 = torch.randn(B, T, H, D, device=device, requires_grad=True)
    b1 = (torch.randn(H, D, device=device) * 0.1).requires_grad_(True)
    gain = (torch.rand(H, device=device) + 0.5).requires_grad_(True)
    dphi, dz, dc = (torch.randn(B, T, H, D, device=device) for _ in range(3))

    phi, z, c = hidden_features(a, z0, b1, save='z_only', gain=gain, centered_diff=True, diff_scale=0.5)
    tri_grads = torch.autograd.grad((phi * dphi).sum() + (z * dz).sum() + (c * dc).sum(), (a, z0, b1, gain))

    z0_b = z0 + b1
    ref_z = z0_b + a * gain.view(1, 1, H, 1)
    ref_phi = unit_ball_proj(torch.nn.functional.silu(ref_z))
    ref_phi0 = unit_ball_proj(torch.nn.functional.silu(z0_b))
    ref_c = (ref_phi - ref_phi0) * 0.5
    ref_grads = torch.autograd.grad((ref_phi * dphi).sum() + (ref_z * dz).sum() + (ref_c * dc).sum(), (a, z0, b1, gain))

    assert_close('phi', ref_phi, phi, 1e-5)
    assert_close('z', ref_z, z, 1e-5)
    assert_close('c', ref_c, c, 1e-5)
    for name, r, t in zip(('da', 'dz0', 'db1', 'dgain'), ref_grads, tri_grads):
        assert_close(name, r, t, 1e-4)

    # hidden_update with h=None (recomputed from z)
    e = torch.randn(B, T, H, D, device=device, requires_grad=True)
    z_in = torch.randn(B, T, H, D, device=device, requires_grad=True)
    lr_h = torch.sigmoid(torch.randn(B, T, H, device=device)).requires_grad_(True)
    lr_r = torch.sigmoid(torch.randn(B, T, H, device=device)).requires_grad_(True)
    dp = torch.randn(B, T, H, D, device=device)
    tri_p = hidden_update(e, z_in, None, lr_h, lr_r, p_prev=None, damping=0.8)
    tri_ug = torch.autograd.grad((tri_p * dp).sum(), (e, z_in, lr_h, lr_r))
    ref_p = 0.8 * (-lr_h.unsqueeze(-1) * hidden_grad(e, z_in, lr_r))
    ref_ug = torch.autograd.grad((ref_p * dp).sum(), (e, z_in, lr_h, lr_r))
    assert_close('p (h=None)', ref_p, tri_p, 1e-5)
    for name, r, t in zip(('de', 'dz', 'dlr_h', 'dlr_r'), ref_ug, tri_ug):
        assert_close(f'{name} (h=None)', r, t, 1e-5)


@pytest.mark.parametrize(
    ('H', 'D', 'num_iters', 'readout', 'hidden_grad_damping', 'cu_seqlens'),
    [
        pytest.param(*test, id="H{}-D{}-N{}-{}-damp{}-cu{}".format(*test))
        for test in [
            (2, 128, 2, 'centered', 1.0, None),
            (2, 64, 5, 'centered', 1.0, None),
            (2, 64, 2, 'uncentered', None, [0, 35, 130]),
            (2, 64, 2, 'zero', None, None),
        ]
    ],
)
def test_chunk_autocast_variants(
    H: int,
    D: int,
    num_iters: int,
    readout: str,
    hidden_grad_damping: float | None,
    cu_seqlens: list[int] | None,
):
    torch.manual_seed(42)
    B, T = (1, cu_seqlens[-1]) if cu_seqlens is not None else (2, 130)
    inputs = make_inputs(B, T, H, D, D, D, readout, requires_grad=True)
    leaves = list(inputs.items())
    do = torch.randn(B, T, H, D, device=device)
    per_token = ('q', 'k', 'v', 'g', 'lr_readout', 'lr_hidden')
    cu = torch.tensor(cu_seqlens, dtype=torch.long, device=device) if cu_seqlens is not None else None

    if cu_seqlens is None:
        ref, _ = naive_picard_parattt(
            **normalized(inputs),
            num_iters=num_iters,
            readout=readout,
            hidden_grad_damping=hidden_grad_damping,
        )
    else:
        refs = [
            naive_picard_parattt(
                **{
                    name: x[:, bos:eos] if name in per_token else x
                    for name, x in normalized(inputs).items()
                },
                num_iters=num_iters,
                readout=readout,
                hidden_grad_damping=hidden_grad_damping,
            )[0]
            for bos, eos in zip(cu_seqlens[:-1], cu_seqlens[1:])
        ]
        ref = torch.cat(refs, 1)
    ref_grads = torch.autograd.grad((ref * do).sum(), [x for _, x in leaves])

    with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16):
        cast = {name: x.to(torch.bfloat16) if name in ('q', 'k', 'v') else x for name, x in normalized(inputs).items()}
        tri, _ = chunk_parattt(
            **cast,
            num_iters=num_iters,
            readout=readout,
            cu_seqlens=cu,
            hidden_grad_damping=hidden_grad_damping,
        )
        assert tri.dtype == torch.bfloat16
        tri_grads = torch.autograd.grad((tri.float() * do).sum(), [x for _, x in leaves])

    assert_close('o', ref, tri.float(), 0.05)
    for (name, _), r, t in zip(leaves, ref_grads, tri_grads):
        assert_close(f'd{name}', r, t, 0.15 if name == 'gain' else 0.08)
