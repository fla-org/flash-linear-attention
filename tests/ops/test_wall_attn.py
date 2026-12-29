# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import math
import os

import pytest
import torch

from fla.ops.utils.constant import RCP_LN2
from fla.ops.utils.cumsum import chunk_global_cumsum
from fla.ops.wall_attn import build_wall_kv_cache, naive_wall_attn, parallel_wall_attn, parallel_wall_attn_decoding
from fla.utils import assert_close, device

# Wall's log-space `R` factoring and the gate-gradient reverse-cumsum are sensitive
# to TF32 matmuls (catastrophic cancellation for small gates), so force IEEE fp32
# dots for these correctness checks -- matching the convention in `test_attn.py`.
# Read by Triton at kernel-launch time, so setting it after imports is sufficient.
os.environ['TRITON_F32_DEFAULT'] = 'ieee'

# Wall scores with a per-block log-space reference `R` for the `exp2(P_i - P_j)`
# rescaling, where `P = cumsum(g)`. The factoring assumes `P` is monotonically
# decreasing, i.e. the gate is a true log-decay (`g <= 0`) -- which is what the
# layer produces via `logsigmoid` (initialized near zero, so per-step decay is
# small). We seed gates as small negatives accordingly; out-of-domain (two-sided)
# gates break the `R` factoring and are not a supported regime.
RTOL_FWD = 5e-3     # Triton prefill vs. exact eager reference (fp32)
RTOL_GRAD = 5e-3    # autograd dq/dk/dv vs. eager autograd (fp32)
RTOL_FD = 2e-2      # finite-difference gate gradients (inherently noisy)
RTOL_DECODE = 2e-2  # cached decode vs. prefill self-consistency (fp32/bf16)


def log_decay(*shape, scale=0.05, dtype=torch.float32):
    """A valid small Wall log-decay gate (`g <= 0`), as `logsigmoid` produces in practice."""
    return (-torch.randn(*shape, device=device, dtype=torch.float32).abs() * scale).to(dtype)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HQ', 'K', 'V'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-HQ{}-K{}-V{}".format(*test))
        for test in [
            (1, 48, 2, 4, 32, 16),
            (2, 31, 1, 1, 24, 8),
            (1, 31, 1, 2, 32, 128),
        ]
    ],
)
@pytest.mark.parametrize('window_size', [None, 8])
def test_parallel_matches_reference(B: int, T: int, H: int, HQ: int, K: int, V: int, window_size, monkeypatch):
    assert HQ % H == 0
    if V == 128:
        # force BV=64 so the forward launches with NV=2: exercises the value-split
        # path (incl. single-writer LSE stores) without the BV=256 giant tiles whose
        # IEEE fp32-dot compilation stalls ptxas for minutes per autotune config.
        monkeypatch.setattr("fla.ops.wall_attn.parallel.check_shared_mem", lambda *args, **kwargs: False)
    torch.manual_seed(0)
    dtype = torch.float32
    q = torch.randn(B, T, HQ, K, device=device, dtype=dtype)
    k = torch.randn(B, T, H, K, device=device, dtype=dtype)
    v = torch.randn(B, T, H, V, device=device, dtype=dtype)
    g = log_decay(B, T, HQ, K, dtype=dtype)
    scale = K**-0.5

    ref = naive_wall_attn(q, k, v, g, scale=scale, window_size=window_size)
    tri = parallel_wall_attn(q, k, v, g, scale=scale, window_size=window_size)
    assert_close(" o", ref, tri, RTOL_FWD)


def test_parallel_gqa_matches_reference():
    dtype = torch.float32
    B, T, H, HQ, K, V = 1, 40, 2, 8, 32, 24
    assert HQ // H == 4
    torch.manual_seed(1)
    q = torch.randn(B, T, HQ, K, device=device, dtype=dtype)
    k = torch.randn(B, T, H, K, device=device, dtype=dtype)
    v = torch.randn(B, T, H, V, device=device, dtype=dtype)
    g = log_decay(B, T, HQ, K, dtype=dtype)
    scale = K**-0.5

    ref = naive_wall_attn(q, k, v, g, scale=scale)
    tri = parallel_wall_attn(q, k, v, g, scale=scale)
    assert_close(" o", ref, tri, RTOL_FWD)


@pytest.mark.smoke
def test_parallel_varlen_matches_reference():
    dtype = torch.float32
    T1, T2 = 17, 23
    T = T1 + T2
    H, HQ, K, V = 1, 2, 16, 12
    torch.manual_seed(2)
    q = torch.randn(1, T, HQ, K, device=device, dtype=dtype)
    k = torch.randn(1, T, H, K, device=device, dtype=dtype)
    v = torch.randn(1, T, H, V, device=device, dtype=dtype)
    g = log_decay(1, T, HQ, K, dtype=dtype)
    cu = torch.tensor([0, T1, T], dtype=torch.long, device=device)
    scale = K**-0.5

    ref = naive_wall_attn(q, k, v, g, scale=scale, cu_seqlens=cu)
    tri = parallel_wall_attn(q, k, v, g, scale=scale, cu_seqlens=cu)
    assert_close(" o", ref, tri, RTOL_FWD)


def test_parallel_sink_bias_matches_reference():
    dtype = torch.float32
    B, T, H, HQ, K, V = 1, 29, 1, 2, 20, 10
    torch.manual_seed(3)
    q = torch.randn(B, T, HQ, K, device=device, dtype=dtype)
    k = torch.randn(B, T, H, K, device=device, dtype=dtype)
    v = torch.randn(B, T, H, V, device=device, dtype=dtype)
    g = log_decay(B, T, HQ, K, dtype=dtype)
    sink_bias = torch.randn(HQ, device=device, dtype=dtype) * 0.1
    scale = K**-0.5

    ref = naive_wall_attn(q, k, v, g, scale=scale, sink_bias=sink_bias)
    tri = parallel_wall_attn(q, k, v, g, scale=scale, sink_bias=sink_bias)
    assert_close(" o", ref, tri, RTOL_FWD)


def test_parallel_aggressive_gates_long_seq():
    """Strong per-timestep decay; exact reference stays in fp32, kernel uses per-block R."""
    dtype = torch.float32
    B, T, H, HQ, K, V = 1, 512, 1, 1, 32, 32
    torch.manual_seed(42)
    q = torch.randn(B, T, HQ, K, device=device, dtype=dtype)
    k = torch.randn(B, T, H, K, device=device, dtype=dtype)
    v = torch.randn(B, T, H, V, device=device, dtype=dtype)
    g = torch.full((B, T, HQ, K), math.log2(0.9), device=device, dtype=dtype)
    scale = K**-0.5

    ref = naive_wall_attn(q, k, v, g, scale=scale)
    tri = parallel_wall_attn(q, k, v, g, scale=scale)
    assert_close(" o", ref, tri, RTOL_FWD)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HQ', 'K', 'V'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-HQ{}-K{}-V{}".format(*test))
        for test in [
            (1, 24, 2, 4, 16, 12),
            (1, 64, 2, 2, 64, 128),
            # multi-chunk fp32 BK=BV=64 dense backward: Ascend must prune UB-overflowing BT=128 tiles
            (1, 256, 1, 1, 64, 64),
        ]
    ],
)
def test_backward_matches_eager_reference(B: int, T: int, H: int, HQ: int, K: int, V: int, monkeypatch):
    if V == 128:
        # force BV=64 in the forward so backward consumes LSE from a split-value launch
        monkeypatch.setattr("fla.ops.wall_attn.parallel.check_shared_mem", lambda *args, **kwargs: False)
    dtype = torch.float32
    torch.manual_seed(11)
    q0 = torch.randn(B, T, HQ, K, device=device, dtype=dtype)
    k0 = torch.randn(B, T, H, K, device=device, dtype=dtype)
    v0 = torch.randn(B, T, H, V, device=device, dtype=dtype)
    g0 = log_decay(B, T, HQ, K, dtype=dtype)
    scale = K**-0.5

    q = q0.clone().requires_grad_(True)
    k = k0.clone().requires_grad_(True)
    v = v0.clone().requires_grad_(True)
    g = g0.clone().requires_grad_(True)

    q2 = q0.clone().requires_grad_(True)
    k2 = k0.clone().requires_grad_(True)
    v2 = v0.clone().requires_grad_(True)
    g2 = g0.clone().requires_grad_(True)

    o = parallel_wall_attn(q, k, v, g, scale=scale)
    ref = naive_wall_attn(q2, k2, v2, g2, scale=scale)
    go = torch.randn_like(o)
    o.backward(go)
    ref.backward(go)

    assert_close(" o", ref, o, RTOL_FWD)
    assert_close("dq", q2.grad, q.grad, RTOL_GRAD)
    assert_close("dk", k2.grad, k.grad, RTOL_GRAD)
    assert_close("dv", v2.grad, v.grad, RTOL_GRAD)
    # The reference does not backprop through `g` (chunk_global_cumsum); the wall
    # `dg` is validated separately in `test_g_gradient_matches_finite_differences`.


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('diag_bf16', [False, True], ids=['diag_fp32', 'diag_bf16'])
@pytest.mark.parametrize(
    ('lengths', 'window_size'),
    [
        pytest.param([1024], None, id='aligned'),
        pytest.param([1025], None, id='dense_tail'),
        pytest.param([17, 1025], None, id='packed_tail'),
        pytest.param([1025], 128, id='windowed_tail'),
    ],
)
def test_backward_dkv_partial_tail_strong_decay(dtype, diag_bf16, lengths, window_size, monkeypatch):
    monkeypatch.setattr('fla.ops.wall_attn.parallel._DKV_DIAG_BF16', diag_bf16)
    monkeypatch.setattr('fla.ops.wall_attn.backends.triton_ascend.parallel._DKV_DIAG_BF16', diag_bf16)
    torch.manual_seed(42)
    T = sum(lengths)
    K = V = 32
    q = torch.randn(1, T, 1, K, device=device, dtype=dtype).requires_grad_()
    k = torch.randn_like(q).requires_grad_()
    v = torch.randn(1, T, 1, V, device=device, dtype=dtype).requires_grad_()
    g = torch.full(q.shape, -0.1, device=device, dtype=torch.float32).requires_grad_()
    cu_seqlens = None
    if len(lengths) > 1:
        cu_seqlens = torch.tensor([0, *lengths], device=device, dtype=torch.long).cumsum(0)

    q_ref, k_ref, v_ref = [x.detach().clone().requires_grad_(dtype == torch.float32) for x in (q, k, v)]
    kwargs = dict(scale=K**-0.5, window_size=window_size, cu_seqlens=cu_seqlens)
    o = parallel_wall_attn(q, k, v, g, **kwargs)
    grad_output = torch.randn_like(o)
    o.backward(grad_output)
    for name, value in [('o', o), ('dq', q.grad), ('dk', k.grad), ('dv', v.grad), ('dg', g.grad)]:
        assert torch.isfinite(value).all(), f'{name} must remain finite under strong tail decay'

    ref = naive_wall_attn(q_ref, k_ref, v_ref, g.detach(), **kwargs)
    assert_close(' o', ref, o, RTOL_FWD)
    # the existing gradient error budget is defined for fp32 inputs.
    if dtype == torch.float32:
        ref.backward(grad_output.float())
        for name, expected, actual in [('dq', q_ref.grad, q.grad), ('dk', k_ref.grad, k.grad), ('dv', v_ref.grad, v.grad)]:
            assert_close(name, expected, actual, RTOL_GRAD)


def test_backward_value_split_matches_single_tile(monkeypatch):
    torch.manual_seed(42)
    dtype = torch.float32
    B, T, H, HQ, K, V = 1, 17, 1, 2, 16, 96
    scale = K**-0.5
    window_size = 8
    cu_seqlens = torch.tensor([0, 7, T], dtype=torch.long, device=device)

    q0 = torch.randn(B, T, HQ, K, device=device, dtype=dtype)
    k0 = torch.randn(B, T, H, K, device=device, dtype=dtype)
    v0 = torch.randn(B, T, H, V, device=device, dtype=dtype)
    g0 = log_decay(B, T, HQ, K, dtype=dtype)
    g_scalar0 = log_decay(B, T, HQ, dtype=dtype)
    sink_bias0 = torch.randn(HQ, device=device, dtype=dtype) * 0.1
    do = torch.randn(B, T, HQ, V, device=device, dtype=dtype)

    def run(single_tile_backward: bool):
        force_single_tile = True
        monkeypatch.setattr(
            "fla.ops.wall_attn.parallel.check_shared_mem",
            lambda arch, *args, **kwargs: force_single_tile and arch == 'hopper',
        )
        inputs = [x.clone().requires_grad_(True) for x in (q0, k0, v0, g0, g_scalar0, sink_bias0)]
        q, k, v, g, g_scalar, sink_bias = inputs
        o = parallel_wall_attn(
            q,
            k,
            v,
            g,
            g_scalar=g_scalar,
            sink_bias=sink_bias,
            scale=scale,
            window_size=window_size,
            cu_seqlens=cu_seqlens,
        )
        force_single_tile = single_tile_backward
        grads = torch.autograd.grad((o * do).sum(), inputs)
        return o, grads

    # keep forward single-tile so this backward regression does not depend on split-LSE ownership.
    # the split backward uses BV=64, so V=96 launches NV=2 with a 32-wide tail.
    # if either slice subtracts the full-V delta, summing its score gradients
    # subtracts delta twice and disagrees with the single-tile result below.
    o_split, grads_split = run(single_tile_backward=False)
    o_single, grads_single = run(single_tile_backward=True)

    assert_close("       o", o_single, o_split, RTOL_FWD)
    for name, single, split in zip(
        ("dq", "dk", "dv", "dg", "dg_scalar", "dsink_bias"),
        grads_single,
        grads_split,
    ):
        assert_close(name, single, split, RTOL_GRAD)


def test_dg_nonzero_after_backward():
    torch.manual_seed(3)
    B, T, H, HQ, K, V = 1, 16, 1, 1, 8, 8
    q = torch.randn(B, T, HQ, K, device=device, requires_grad=True)
    k = torch.randn(B, T, H, K, device=device, requires_grad=True)
    v = torch.randn(B, T, H, V, device=device, requires_grad=True)
    g = log_decay(B, T, HQ, K).requires_grad_(True)
    o = parallel_wall_attn(q, k, v, g, scale=K**-0.5)
    o.sum().backward()
    assert g.grad is not None and torch.isfinite(g.grad).all()


def test_g_gradient_matches_finite_differences():
    """dL/dg for the Triton Wall path vs central finite differences.

    The loss is accumulated in fp64; the step is sized for fp32 softmax logits.
    """
    torch.manual_seed(7)
    dtype = torch.float32
    B, T, H, HQ, K, V = 1, 4, 1, 1, 3, 3
    scale = K**-0.5
    eps = 3e-3

    q = torch.randn(B, T, HQ, K, device=device, dtype=dtype)
    k = torch.randn(B, T, H, K, device=device, dtype=dtype)
    v = torch.randn(B, T, H, V, device=device, dtype=dtype)
    g0 = log_decay(B, T, HQ, K, dtype=dtype)
    go = torch.randn(B, T, HQ, V, device=device, dtype=dtype)

    g = g0.clone().requires_grad_(True)
    o = parallel_wall_attn(q, k, v, g, scale=scale)
    (o * go).sum().backward()
    assert g.grad is not None
    dg_ana = g.grad.detach().clone()

    g_flat = g0.reshape(-1)
    dg_fd = torch.empty_like(g_flat)
    for i in range(g_flat.numel()):
        gp = g_flat.clone()
        gm = g_flat.clone()
        gp[i] += eps
        gm[i] -= eps
        op = parallel_wall_attn(q, k, v, gp.view_as(g0), scale=scale)
        om = parallel_wall_attn(q, k, v, gm.view_as(g0), scale=scale)
        Lp = (op * go).sum().double()
        Lm = (om * go).sum().double()
        dg_fd[i] = ((Lp - Lm) / (2.0 * eps)).to(dtype)

    dg_fd = dg_fd.view_as(dg_ana)
    assert_close("dg", dg_fd, dg_ana, RTOL_FD)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HQ', 'K', 'V'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-HQ{}-K{}-V{}".format(*test))
        for test in [
            (1, 48, 2, 4, 32, 16),
            (2, 31, 1, 1, 24, 8),
        ]
    ],
)
def test_scalar_gate_matches_reference(B: int, T: int, H: int, HQ: int, K: int, V: int):
    """Wall + FoX-style additive scalar gate: Triton vs reference."""
    dtype = torch.float32
    torch.manual_seed(42)
    q = torch.randn(B, T, HQ, K, device=device, dtype=dtype)
    k = torch.randn(B, T, H, K, device=device, dtype=dtype)
    v = torch.randn(B, T, H, V, device=device, dtype=dtype)
    g = log_decay(B, T, HQ, K, dtype=dtype)
    g_scalar = log_decay(B, T, HQ, dtype=dtype)
    scale = K**-0.5

    ref = naive_wall_attn(q, k, v, g, scale=scale, g_scalar=g_scalar)
    tri = parallel_wall_attn(q, k, v, g, scale=scale, g_scalar=g_scalar)
    assert_close(" o", ref, tri, RTOL_FWD)


def test_scalar_gate_gradient_finite_differences():
    """dL/dg_scalar for Wall + scalar gate via central differences."""
    torch.manual_seed(13)
    dtype = torch.float32
    B, T, H, HQ, K, V = 1, 4, 1, 1, 3, 3
    scale = K**-0.5
    eps = 3e-3

    q = torch.randn(B, T, HQ, K, device=device, dtype=dtype)
    k = torch.randn(B, T, H, K, device=device, dtype=dtype)
    v = torch.randn(B, T, H, V, device=device, dtype=dtype)
    g0 = log_decay(B, T, HQ, K, dtype=dtype)
    gs0 = log_decay(B, T, HQ, dtype=dtype)
    go = torch.randn(B, T, HQ, V, device=device, dtype=dtype)

    gs = gs0.clone().requires_grad_(True)
    o = parallel_wall_attn(q, k, v, g0, scale=scale, g_scalar=gs)
    (o * go).sum().backward()
    assert gs.grad is not None
    dgs_ana = gs.grad.detach().clone()

    gs_flat = gs0.reshape(-1)
    dgs_fd = torch.empty_like(gs_flat)
    for i in range(gs_flat.numel()):
        gsp = gs_flat.clone()
        gsm = gs_flat.clone()
        gsp[i] += eps
        gsm[i] -= eps
        op = parallel_wall_attn(q, k, v, g0, scale=scale, g_scalar=gsp.view_as(gs0))
        om = parallel_wall_attn(q, k, v, g0, scale=scale, g_scalar=gsm.view_as(gs0))
        Lp = (op * go).sum().double()
        Lm = (om * go).sum().double()
        dgs_fd[i] = ((Lp - Lm) / (2.0 * eps)).to(dtype)

    dgs_fd = dgs_fd.view_as(dgs_ana)
    assert_close("dg_scalar", dgs_fd, dgs_ana, RTOL_FD)


def _decode_at(t, q, k, v, P, scale, C, *, T_q=1, g_scalar_cumsum=None, window_size=None):
    """Decode the last `T_q` queries of the cache ending at position `t`."""
    k_c = k[:, : t + 1].contiguous()
    v_c = v[:, : t + 1].contiguous()
    P_c = P[:, : t + 1].contiguous()
    gsc = g_scalar_cumsum[:, : t + 1].contiguous() if g_scalar_cumsum is not None else None

    k_tilde, r_cache = build_wall_kv_cache(k=k_c, g_cumsum=P_c, chunk_size=C)
    o_dec, _ = parallel_wall_attn_decoding(
        q=q[:, t + 1 - T_q: t + 1].contiguous(),
        v=v_c,
        p_curr=P[:, t + 1 - T_q: t + 1].contiguous(),
        k_tilde=k_tilde,
        r_cache=r_cache,
        sink_bias=None,
        scale=scale,
        cache_chunk_size=C,
        g_scalar_cumsum=gsc,
        window_size=window_size,
    )
    return o_dec


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    ('B', 'T', 'T_q', 'H', 'HQ', 'K', 'V', 'C', 'window_size'),
    [
        pytest.param(*test, id="B{}-T{}-Tq{}-H{}-HQ{}-K{}-V{}-C{}-W{}".format(*test))
        for test in [
            (1, 256, 1, 4, 4, 64, 64, 64, None),
            (1, 256, 1, 2, 8, 64, 64, 64, None),
            (2, 128, 1, 1, 2, 32, 32, 32, None),
            (1, 128, 1, 1, 2, 32, 320, 32, None),
            (2, 160, 5, 2, 4, 64, 64, 32, None),
            (2, 160, 48, 2, 4, 64, 64, 32, None),
            (2, 160, 5, 2, 4, 64, 64, 32, 32),
            (2, 160, 48, 2, 4, 64, 64, 32, 32),
            (2, 161, 33, 2, 4, 64, 64, 32, 17),
        ]
    ],
)
def test_decode_matches_training_forward(
    B: int,
    T: int,
    T_q: int,
    H: int,
    HQ: int,
    K: int,
    V: int,
    C: int,
    window_size: int | None,
    dtype: torch.dtype,
):
    """Cached continuation matches the corresponding training forward outputs."""
    torch.manual_seed(42)
    scale = K**-0.5
    q = torch.randn(B, T, HQ, K, device=device, dtype=dtype)
    k = torch.randn(B, T, H, K, device=device, dtype=dtype)
    v = torch.randn(B, T, H, V, device=device, dtype=dtype)
    g = log_decay(B, T, HQ, K, dtype=dtype)

    o_ref = parallel_wall_attn(q=q, k=k, v=v, g=g, scale=scale, window_size=window_size)
    P = chunk_global_cumsum(g, scale=RCP_LN2)

    for t in (T - 1, (T // 2 // C) * C + C - 1):
        o_dec = _decode_at(t=t, q=q, k=k, v=v, P=P, scale=scale, C=C, T_q=T_q, window_size=window_size)
        assert_close("o_dec", o_ref[:, t + 1 - T_q: t + 1], o_dec, RTOL_DECODE)


def test_decode_matches_training_forward_long():
    """Long-context stability: per-block reference must keep exp2 finite."""
    dtype = torch.bfloat16
    torch.manual_seed(1)
    B, T, H, HQ, K, V, C = 1, 4096, 2, 4, 64, 64, 128
    scale = K**-0.5
    q = torch.randn(B, T, HQ, K, device=device, dtype=dtype)
    k = torch.randn(B, T, H, K, device=device, dtype=dtype)
    v = torch.randn(B, T, H, V, device=device, dtype=dtype)
    g = log_decay(B, T, HQ, K, dtype=dtype)

    o_ref = parallel_wall_attn(q, k, v, g, scale=scale)
    P = chunk_global_cumsum(g, scale=RCP_LN2)

    t = T - 1
    o_dec = _decode_at(t, q, k, v, P, scale, C)
    assert torch.isfinite(o_dec).all(), "decode output must be finite at long context"
    assert_close("o_dec_long", o_ref[:, t: t + 1], o_dec, RTOL_DECODE)


@pytest.mark.parametrize('T_q', [1, 5, 48], ids=["Tq1", "Tq5", "Tq48"])
@pytest.mark.parametrize('window_size', [None, 32], ids=["full", "windowed"])
def test_decode_with_scalar_gate(window_size: int | None, T_q: int):
    """Wall + FoX-style scalar gate: decode matches training forward."""
    torch.manual_seed(42)
    dtype = torch.float32
    B, T, H, HQ, K, V, C = 1, 256, 2, 4, 64, 64, 64
    scale = K**-0.5
    q = torch.randn(B, T, HQ, K, device=device, dtype=dtype)
    k = torch.randn(B, T, H, K, device=device, dtype=dtype)
    v = torch.randn(B, T, H, V, device=device, dtype=dtype)
    g = log_decay(B, T, HQ, K, dtype=dtype)
    g_scalar = log_decay(B, T, HQ, dtype=dtype)

    o_ref = parallel_wall_attn(q=q, k=k, v=v, g=g, scale=scale, g_scalar=g_scalar, window_size=window_size)
    P = chunk_global_cumsum(g, scale=RCP_LN2)
    c = chunk_global_cumsum(g_scalar, scale=RCP_LN2)

    t = T - 1
    o_dec = _decode_at(t=t, q=q, k=k, v=v, P=P, scale=scale, C=C, T_q=T_q, g_scalar_cumsum=c, window_size=window_size)
    assert_close("o_dec_scalar", o_ref[:, t + 1 - T_q: t + 1], o_dec, RTOL_DECODE)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_decode_streaming_matches_full_forward(dtype):
    """End-to-end serving pattern: prefill the cache, then decode token-by-token,
    appending each new (k_tilde, v) to a pre-allocated buffer, and compare each
    step against the batched training forward at that position.
    """
    torch.manual_seed(123)
    B, T_prefill, T_gen, H, HQ, K, V, C = 1, 96, 16, 2, 4, 64, 64, 32
    T = T_prefill + T_gen
    G = HQ // H
    scale = K**-0.5

    q = torch.randn(B, T, HQ, K, device=device, dtype=dtype)
    k = torch.randn(B, T, H, K, device=device, dtype=dtype)
    v = torch.randn(B, T, H, V, device=device, dtype=dtype)
    g = log_decay(B, T, HQ, K, dtype=dtype)

    o_ref = parallel_wall_attn(q, k, v, g, scale=scale)
    P = chunk_global_cumsum(g, scale=RCP_LN2)

    NC_max = (T + C - 1) // C
    k_tilde_buf = torch.zeros(B, T, HQ, K, device=device, dtype=dtype)
    v_buf = torch.zeros(B, T, H, V, device=device, dtype=dtype)
    r_cache_buf = torch.zeros(B, NC_max, HQ, K, device=device, dtype=P.dtype)

    # Prefill: bulk-build the cache for the first T_prefill tokens.
    k_tilde_pre, r_cache_pre = build_wall_kv_cache(
        k[:, :T_prefill].contiguous(), P[:, :T_prefill].contiguous(), chunk_size=C,
    )
    NC_pre = r_cache_pre.shape[1]
    k_tilde_buf[:, :T_prefill] = k_tilde_pre
    v_buf[:, :T_prefill] = v[:, :T_prefill]
    r_cache_buf[:, :NC_pre] = r_cache_pre

    for t in range(T_prefill, T):
        c = t // C
        if t % C == 0:
            r_cache_buf[:, c] = P[:, t]  # new chunk: freeze anchor R_c = P[t]
        R_c = r_cache_buf[:, c: c + 1]
        k_q_t = k[:, t: t + 1].repeat_interleave(G, dim=2)
        k_tilde_buf[:, t: t + 1] = (
            k_q_t.float() * torch.exp2(R_c.float() - P[:, t: t + 1].float())
        ).to(dtype)
        v_buf[:, t: t + 1] = v[:, t: t + 1]

        T_kv = t + 1
        NC_t = (T_kv + C - 1) // C
        o_t, _ = parallel_wall_attn_decoding(
            q=q[:, t: t + 1].contiguous(),
            v=v_buf[:, :T_kv].contiguous(),
            p_curr=P[:, t: t + 1].contiguous(),
            k_tilde=k_tilde_buf[:, :T_kv].contiguous(),
            r_cache=r_cache_buf[:, :NC_t].contiguous(),
            sink_bias=None,
            scale=scale,
            cache_chunk_size=C,
        )
        assert_close("o_stream", o_ref[:, t: t + 1], o_t, RTOL_DECODE)


def test_decode_cache_layout_shapes():
    """Pre-rescaled cache has documented shapes; r_cache size == ceil(T/C)."""
    torch.manual_seed(3)
    B, T, H, HQ, K = 2, 200, 2, 8, 32
    k = torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16)
    g = log_decay(B, T, HQ, K, dtype=torch.bfloat16)
    P = chunk_global_cumsum(g, scale=RCP_LN2)
    for C in (32, 64, 128):
        k_tilde, r_cache = build_wall_kv_cache(k, P, chunk_size=C)
        NC = (T + C - 1) // C
        assert k_tilde.shape == (B, T, HQ, K)
        assert r_cache.shape == (B, NC, HQ, K)


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float32])
@pytest.mark.parametrize('T_q', [1, 5], ids=['Tq1', 'Tq5'])
@pytest.mark.parametrize('window_size', [None, 16], ids=['full', 'windowed'])
def test_decode_noncontiguous_strides(dtype: torch.dtype, T_q: int, window_size: int | None):
    """Sliced static KV-cache views and transposed query/cache views must match contiguous inputs."""
    torch.manual_seed(42)
    B, T_kv, max_seq, H, HQ, K, V, C = 2, 32, 128, 2, 4, 64, 64, 16
    NC = T_kv // C
    scale = K ** -0.5

    # Transposed [B, HQ, T_q, K].transpose(1, 2) views (stride(-1) == 1, non-contiguous dims 1 & 2)
    q = torch.randn(B, HQ, T_q, K, device=device, dtype=dtype).transpose(1, 2)
    p_curr = -torch.rand(B, HQ, T_q, K, device=device, dtype=dtype).transpose(1, 2)
    # Pre-allocated static KV-cache buffers sliced along the sequence dim (non-contiguous batch stride, PACKED_SEQ=True)
    v_buf = torch.randn(B, max_seq, H, V, device=device, dtype=dtype)
    kt_buf = torch.randn(B, max_seq, HQ, K, device=device, dtype=dtype)
    r_buf = -torch.rand(B, max_seq // C, HQ, K, device=device, dtype=dtype)
    p_all = -torch.rand(B, max_seq, HQ, K, device=device, dtype=dtype)
    gs_buf = -torch.rand(B, max_seq, HQ, device=device, dtype=torch.float32)
    sink_buf = torch.randn(2 * HQ, device=device, dtype=torch.float32)

    v_slice = v_buf[:, :T_kv]
    kt_slice = kt_buf[:, :T_kv]
    r_packed_slice = r_buf[:, :NC]
    r_strided_slice = p_all[:, :T_kv:C]
    gs_slice = gs_buf[:, :T_kv]
    sink_slice = sink_buf[::2]

    # Exercise both PACKED_SEQ=True (sliced static cache) and PACKED_SEQ=False (strided chunk/transposed KV)
    kt_transposed = kt_slice.transpose(1, 2).contiguous().transpose(1, 2)
    v_transposed = v_slice.transpose(1, 2).contiguous().transpose(1, 2)

    cases = [
        (kt_slice, v_slice, r_packed_slice, gs_slice),
        (kt_slice, v_slice, r_packed_slice, None),
        (kt_transposed, v_transposed, r_strided_slice, gs_slice),
    ]
    for kt_in, v_in, r_in, gs_in in cases:
        out_ref, lse_ref = parallel_wall_attn_decoding(
            q=q.contiguous(),
            v=v_in.contiguous(),
            p_curr=p_curr.contiguous(),
            k_tilde=kt_in.contiguous(),
            r_cache=r_in.contiguous(),
            sink_bias=sink_slice.contiguous(),
            scale=scale,
            cache_chunk_size=C,
            g_scalar_cumsum=None if gs_in is None else gs_in.contiguous(),
            window_size=window_size,
        )
        out_strided, lse_strided = parallel_wall_attn_decoding(
            q=q,
            v=v_in,
            p_curr=p_curr,
            k_tilde=kt_in,
            r_cache=r_in,
            sink_bias=sink_slice,
            scale=scale,
            cache_chunk_size=C,
            g_scalar_cumsum=gs_in,
            window_size=window_size,
        )

        torch.testing.assert_close(out_strided, out_ref, rtol=0, atol=0)
        torch.testing.assert_close(lse_strided, lse_ref, rtol=0, atol=0)


def test_parallel_wall_attn_sink_bias_extreme_logits(monkeypatch):
    from fla.ops.wall_attn.parallel import parallel_wall_attn_fwd

    torch.manual_seed(42)
    B, T, H, HQ, K, V = 1, 32, 2, 4, 64, 64
    scale = K**-0.5

    # Part A: non-trivial bf16 output and gradients via public parallel_wall_attn with
    # non-zero negative log-decay and moderate sink_bias above typical key logits.
    # Use a differentiable cumsum in naive_wall_attn so dg is also checked numerically.
    monkeypatch.setattr(
        'fla.ops.wall_attn.naive.chunk_global_cumsum',
        lambda x, cu_seqlens=None, scale=1.0: x.cumsum(dim=1) * scale,
    )
    q = torch.randn((B, T, HQ, K), dtype=torch.bfloat16, device=device, requires_grad=True)
    k = torch.randn((B, T, H, K), dtype=torch.bfloat16, device=device, requires_grad=True)
    v = torch.randn((B, T, H, V), dtype=torch.bfloat16, device=device, requires_grad=True)
    g = (-torch.empty((B, T, HQ, K), dtype=torch.float32, device=device).uniform_(0.01, 0.08)).requires_grad_(True)
    sink_bias = torch.linspace(2.0, 4.0, HQ, dtype=torch.float32, device=device).requires_grad_(True)
    do = torch.randn((B, T, HQ, V), dtype=torch.bfloat16, device=device)

    ref = naive_wall_attn(q.float(), k.float(), v.float(), g, scale=scale, sink_bias=sink_bias)
    ref_grads = torch.autograd.grad((ref.to(torch.bfloat16) * do).sum(), (q, k, v, g, sink_bias))
    tri = parallel_wall_attn(q, k, v, g, scale=scale, sink_bias=sink_bias)
    tri_grads = torch.autograd.grad((tri * do).sum(), (q, k, v, g, sink_bias))
    assert tri.abs().max() > 1e-2
    assert tri_grads[4].abs().max() > 1e-3
    assert_close('o', ref.to(tri.dtype), tri, 0.01)
    for name, ref_g, tri_g in zip(('dq', 'dk', 'dv', 'dg', 'dsink_bias'), ref_grads, tri_grads):
        assert_close(name, ref_g, tri_g, 0.01)

    # Part B: extreme overflow via parallel_wall_attn_fwd with real log2 g_cumsum and sink_bias.
    q_ext = torch.full((1, 16, HQ, K), -4.0, dtype=torch.bfloat16, device=device)
    k_ext = torch.full((1, 16, H, K), 4.0, dtype=torch.bfloat16, device=device)
    v_ext = torch.ones((1, 16, H, V), dtype=torch.bfloat16, device=device)
    g_ext = -torch.full((1, 16, HQ, K), 0.02, dtype=torch.float32, device=device)
    g_cumsum = chunk_global_cumsum(g_ext, scale=RCP_LN2)

    sb_zero_log2 = torch.zeros((HQ,), dtype=torch.float32, device=device)
    o_ov, lse_ov = parallel_wall_attn_fwd(q_ext, k_ext, v_ext, g_cumsum, sink_bias=sb_zero_log2, scale=scale)
    assert torch.isfinite(o_ov).all() and torch.isfinite(lse_ov).all()
    torch.testing.assert_close(o_ov, torch.zeros_like(o_ov), atol=0, rtol=0)
    torch.testing.assert_close(lse_ov, torch.zeros_like(lse_ov), atol=1e-4, rtol=1e-4)

    sb_pos_log2 = torch.full((HQ,), 150.0, dtype=torch.float32, device=device) * RCP_LN2
    o_pos, lse_pos = parallel_wall_attn_fwd(q_ext, k_ext, v_ext, g_cumsum, sink_bias=sb_pos_log2, scale=scale)
    assert torch.isfinite(o_pos).all() and torch.isfinite(lse_pos).all()
    torch.testing.assert_close(o_pos, torch.zeros_like(o_pos), atol=0, rtol=0)
    torch.testing.assert_close(lse_pos, sb_pos_log2.view(1, 1, HQ).expand_as(lse_pos), atol=1e-3, rtol=1e-3)

    # Part C: empty row (window_size=0) with negative log2 sink_bias <= -128.
    sb_neg_log2 = torch.full((HQ,), -100.0, dtype=torch.float32, device=device) * RCP_LN2
    o_emp, lse_emp = parallel_wall_attn_fwd(
        q_ext, k_ext, v_ext, g_cumsum, sink_bias=sb_neg_log2, scale=scale, window_size=0
    )
    assert torch.isfinite(o_emp).all() and torch.isfinite(lse_emp).all()
    torch.testing.assert_close(o_emp, torch.zeros_like(o_emp), atol=0, rtol=0)
    torch.testing.assert_close(lse_emp, sb_neg_log2.view(1, 1, HQ).expand_as(lse_emp), atol=1e-3, rtol=1e-3)
