# Copyright (c) 2023-2027, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
# HDA contributions (c) 2027 Vladislav Balashov (XRedMzK), available under MIT or CC BY 4.0.

import pytest
import torch

from fla.ops import HDAState, chunk_hda, fused_recurrent_hda, naive_recurrent_hda
from fla.utils import IS_NVIDIA, assert_close, device


def inputs(B, T, H, HV, D, dtype):
    q, k, v = [torch.randn(B, T, h, D, device=device, dtype=dtype) for h in (H, H, HV)]
    g = -torch.rand(v.shape, device=device) * 0.008
    beta = torch.rand(B, T, HV, device=device)
    q[:, ::3] = k[:, ::3]
    v[:, ::5] *= 0.04
    beta[:, 0] = 0.95
    v[:, 0] = 1.
    k[:, 1:4] = k[:, :1].clone()
    q[:, 1:4] = k[:, :1].clone()
    v[:, 1:4] = 0.
    return q, k, v, g, beta


def check_state(ref, out, tol):
    assert isinstance(out, HDAState)
    assert ref.matrix.dtype == out.matrix.dtype
    assert_close('matrix', ref.matrix, out.matrix, tol)
    assert torch.equal(out.meta, ref.meta)
    assert torch.equal(out.tags[:, :, :3], ref.tags[:, :, :3])
    start = 5 if out.matrix.dtype == torch.float64 else 4
    assert torch.equal(out.tags[:, :, start:], ref.tags[:, :, start:])
    actual = out.tags[:, :, 3:start].contiguous().view(out.matrix.dtype)
    expected = ref.tags[:, :, 3:start].contiguous().view(out.matrix.dtype)
    torch.testing.assert_close(actual, expected, rtol=3e-6, atol=2e-7)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'D', 'dtype', 'offsets'),
    [
        pytest.param(2, 63, 1, 2, 64, torch.float32, None, id='dense-grouped-tail'),
        pytest.param(1, 95, 1, 2, 64, torch.bfloat16, None, id='bf16-retrieval'),
        pytest.param(2, 137, 2, 4, 128, torch.bfloat16, None, id='dense-bf16-d128-tail'),
        pytest.param(
            2, 225, 8, 64, 128, torch.bfloat16, None,
            id='dense-bf16-d128-wide',
            marks=pytest.mark.skipif(not IS_NVIDIA, reason='Wide CUDA backward tile at 1024 per-head chunks'),
        ),
        pytest.param(1, 131, 1, 2, 128, torch.bfloat16, [0, 5, 130, 131], id='packed-one-token-tail'),
        pytest.param(1, 66, 2, 2, 128, torch.float32, [0, 1, 33, 66], id='packed-boundaries'),
        pytest.param(1, 9, 1, 1, 64, torch.float64, None, id='double'),
    ],
)
def test_chunk(B, T, H, HV, D, dtype, offsets):
    torch.manual_seed(42)
    cu = None if offsets is None else torch.tensor(offsets, device=device)
    n = len(offsets) - 1 if offsets is not None else B
    xs = [x.requires_grad_() for x in inputs(B, T, H, HV, D, dtype)]
    _, prefix = naive_recurrent_hda(*inputs(n, 6, H, HV, D, dtype), output_final_state=True)
    state = HDAState(prefix.matrix.requires_grad_(), prefix.tags, prefix.meta)
    before = [x.detach().clone() for x in state]
    kwargs = dict(scale=0.2, initial_state=state, output_final_state=True, cu_seqlens=cu)
    ref, hr = naive_recurrent_hda(*xs, **kwargs)
    out, ht = chunk_hda(*xs, **kwargs)
    tol = {torch.float64: 1e-10, torch.float32: 3e-5, torch.bfloat16: 0.008}[dtype]
    assert out.dtype == dtype and out.shape == xs[2].shape
    assert_close('output', ref, out, 0.007 if dtype == torch.bfloat16 else tol)
    check_state(hr, ht, tol)
    do, ds = torch.randn_like(out), torch.randn_like(ht.matrix)
    expected = torch.autograd.grad((ref, hr.matrix), (*xs, state.matrix), (do, ds))
    actual = torch.autograd.grad((out, ht.matrix), (*xs, state.matrix), (do, ds))
    for label, x, y in zip(('dq', 'dk', 'dv', 'dg', 'dbeta', 'dh0'), expected, actual, strict=True):
        assert torch.isfinite(y).all()
        assert_close(label, x, y, tol)
    assert all(torch.equal(x, y) for x, y in zip(state, before, strict=True))


@pytest.mark.parametrize(
    ('T', 'D', 'dtype', 'offsets'),
    [
        pytest.param(1, 128, torch.bfloat16, None, id='decode'),
        pytest.param(97, 64, torch.float32, [0, 1, 37, 97], id='varlen'),
        pytest.param(257, 128, torch.bfloat16, [0, 127, 257], id='varlen-bf16'),
        pytest.param(145, 64, torch.float32, None, id='lru-eviction'),
    ],
)
@torch.no_grad()
def test_fused_recurrent(T, D, dtype, offsets):
    torch.manual_seed(42)
    B = 2 if offsets is None else 1
    cu = None if offsets is None else torch.tensor(offsets, device=device, dtype=torch.int32)
    xs = inputs(B, T, 1, 2, D, dtype)
    if T == 145:
        xs[0].copy_(xs[1])
        xs[4].fill_(0.97)
        xs[3][:, -2] = -105
    n = B if offsets is None else len(offsets) - 1
    _, h0 = naive_recurrent_hda(*inputs(n, 8, 1, 2, D, dtype), output_final_state=True)
    ref, hr = naive_recurrent_hda(*xs, initial_state=h0, output_final_state=True, cu_seqlens=cu)
    y, ht = fused_recurrent_hda(*xs, initial_state=h0, output_final_state=True, cu_seqlens=cu)
    assert y.dtype == dtype and torch.isfinite(y).all()
    assert_close('output', ref, y, 0.007 if dtype == torch.bfloat16 else 3e-5)
    check_state(hr, ht, 3e-5)
    assert ht.nbytes == n * 2 * (4 * D**2 + (4 + D // 32) * 256 + 8)
    if T == 145:
        assert ht.tags[:, :, 2].max() == 64


def test_packed_independence():
    torch.manual_seed(42)
    xs = [x.requires_grad_() for x in inputs(1, 131, 1, 2, 128, torch.bfloat16)]
    cu = torch.tensor([0, 5, 130, 131], device=device)
    y, ht = chunk_hda(*xs, output_final_state=True, cu_seqlens=cu)
    for i, (start, end) in enumerate([(0, 5), (5, 130), (130, 131)]):
        ref, hr = naive_recurrent_hda(*(x[:, start:end] for x in xs), output_final_state=True)
        assert_close('sequence', ref, y[:, start:end], 0.007)
        check_state(hr, HDAState(*(x[i:i+1] for x in ht)), 0.008)
    grads = torch.autograd.grad(y[:, 5:130].sum() + ht.matrix[1].sum(), xs)
    for grad in grads:
        assert not grad[:, :5].count_nonzero() and not grad[:, 130:].count_nonzero()


@torch.no_grad()
def test_correction_and_continuation():
    torch.manual_seed(42)
    q = torch.zeros(1, 4, 1, 64, device=device)
    q[..., 0] = 1.
    v = torch.zeros_like(q)
    v[:, 0] = 1.
    v[:, 2] = -2.
    beta = q.new_tensor([0.95, 0.04, 0.65, 0.04]).view(1, 4, 1)
    args = q, q, v, torch.zeros_like(q), beta
    ref, hr = naive_recurrent_hda(*args, output_final_state=True)
    first, h0 = chunk_hda(*(x[:, :2] for x in args), output_final_state=True)
    snap = [x.clone() for x in h0]
    last, ht = fused_recurrent_hda(*(x[:, 2:] for x in args), initial_state=h0, output_final_state=True)
    assert all(torch.equal(x, y) for x, y in zip(h0, snap, strict=True))
    assert_close('continuation', ref, torch.cat([first, last], 1), 3e-5)
    check_state(hr, ht, 3e-5)
    assert (first[:, 1] > 0.875 / 8).all() and (last[:, 1] < -1.75 / 8).all()
    assert (ht.tags[:, :, 2] > 0).sum() == 1
    assert ht.tags[0, 0, 3, 0].view(torch.float32) == 2.
    assert (ht.tags[0, 0, 4:, 0] == -1).all()
    y, empty = fused_recurrent_hda(*args)
    assert empty is None
    assert_close('no-cache', ref, y, 3e-5)


def test_validation():
    torch.manual_seed(42)
    q, k, v, g, b = inputs(1, 8, 1, 1, 64, torch.float32)
    with pytest.raises(ValueError, match='D = 64'):
        chunk_hda(q[..., :32], k[..., :32], v, g, b)
    with pytest.raises(ValueError, match='cu_seqlens'):
        fused_recurrent_hda(q, k, v, g, b, cu_seqlens=q.new_tensor([0, 5, 5, 8], dtype=torch.long))
    with pytest.raises(TypeError, match='HDAState'):
        chunk_hda(q, k, v, g, b, initial_state=q)
    with pytest.raises(TypeError, match='matching'):
        chunk_hda(q, k, v.double(), g, b)
    with pytest.raises(TypeError, match='cu_seqlens'):
        chunk_hda(q, k, v, g, b, cu_seqlens=[0, 8])
    _, state = chunk_hda(q, k, v, g, b, output_final_state=True)
    with pytest.raises(ValueError, match='state.tags'):
        fused_recurrent_hda(q, k, v, g, b, initial_state=state._replace(tags=state.tags[..., :63]))
    with pytest.raises(ValueError, match='state.matrix'):
        chunk_hda(q, k, v, g, b, initial_state=state, cu_seqlens=b.new_tensor([0, 1, 8], dtype=torch.int32))
    with pytest.raises(RuntimeError, match='inference-only'):
        fused_recurrent_hda(q, k, v, g, b, initial_state=state._replace(matrix=state.matrix.requires_grad_()))
    with pytest.raises(RuntimeError, match='inference-only'):
        fused_recurrent_hda(q.requires_grad_(), k, v, g, b)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_gates_without_cache(dtype):
    torch.manual_seed(42)
    q, k, v, g, b = inputs(1, 67, 1, 2, 64, dtype)
    g[:, :12] = 0.
    g[:, 12::3] = -110.
    g[:, -12:] = 0.1
    k[:, 5] = 0.
    q[:, 6] = 0.
    b[:, 5::7] = 0.
    b[:, 9::7] = 1.
    xs = [x.requires_grad_() for x in (q, k, v, g, b)]
    ref, _ = naive_recurrent_hda(*xs)
    out, state = chunk_hda(*xs)
    assert state is None
    assert_close('output', ref, out, 0.007 if dtype == torch.bfloat16 else 3e-5)
    dy = torch.randn_like(out)
    expected = torch.autograd.grad(ref, xs, dy)
    actual = torch.autograd.grad(out, xs, dy)
    for name, a, z in zip(('q', 'k', 'v', 'g', 'beta'), expected, actual, strict=True):
        assert a.isfinite().all() and z.isfinite().all()
        assert_close(name, a, z, 0.008 if dtype == torch.bfloat16 else 3e-5)


def test_gradcheck_across_boundary():
    torch.manual_seed(42)
    # Keep routing closed and gates away from discontinuities for finite differences.
    q, k, v = [torch.randn(1, 3, 1, 64, dtype=torch.float64) for _ in range(3)]
    g = -0.05 - torch.rand_like(v) * 0.01
    b = torch.full((1, 3, 1), 0.65, dtype=torch.float64)
    xs = [x.requires_grad_() for x in (q, k, v, g, b)]

    def continuation(*args):
        _, state = chunk_hda(*(x[:, :1] for x in args), output_final_state=True)
        return chunk_hda(*(x[:, 1:] for x in args), initial_state=state)[0]

    assert torch.autograd.gradcheck(continuation, xs, fast_mode=True)


@pytest.mark.parametrize('D', [64, 128])
@torch.no_grad()
def test_packed_prefill_to_decode(D):
    torch.manual_seed(42)
    # Padded storage, noncontiguous int32 offsets and repeated reads spanning two calls.
    xs = [x[:, ::2] for x in inputs(1, 142, 1, 2, D, torch.bfloat16)]
    if D == 128:
        xs[3:] = [x.bfloat16() for x in xs[3:]]
    cu = torch.tensor([0, -1, 1, -1, 65, -1, 71], device=device, dtype=torch.int32)[::2]
    first, cache = chunk_hda(*xs, cu_seqlens=cu, output_final_state=True)
    token = inputs(3, 1, 1, 2, D, torch.bfloat16)
    last, state = fused_recurrent_hda(*token, initial_state=cache, output_final_state=True)
    for i, (start, end) in enumerate(((0, 1), (1, 65), (65, 71))):
        args = [torch.cat((x[:, start:end], z[i:i+1]), dim=1) for x, z in zip(xs, token, strict=True)]
        expected, final = naive_recurrent_hda(*args, output_final_state=True)
        assert_close('sequence', expected, torch.cat([first[:, start:end], last[i:i+1]], dim=1), 0.007)
        check_state(final, HDAState(*(x[i:i+1] for x in state)), 0.008)


@pytest.mark.parametrize(
    ('D', 'T', 'decay'),
    [
        pytest.param(64, 64, 0.008, id='first-full-blocks'),
        pytest.param(128, 137, 2., id='moderate-decay'),
        pytest.param(128, 97, 104., id='strong-decay'),
        pytest.param(64, 519, 0.008, id='long-tail'),
    ],
)
@torch.no_grad()
def test_dense_prefill(D, T, decay):
    torch.manual_seed(42)
    q, k, v, g, b = inputs(2, T, 1, 2, D, torch.bfloat16)
    g[:, 32:64].fill_(-decay)
    g[:, :4] = 0.
    b[:, -4:] = 1.1
    v[:, -1] = 131072.
    _, prefix = naive_recurrent_hda(*inputs(2, 8, 1, 2, D, torch.bfloat16), output_final_state=True)
    args = q, k, v, g, b
    kwargs = dict(initial_state=prefix, scale=0.25, output_final_state=True)
    ref, hr = naive_recurrent_hda(*args, **kwargs)
    y, ht = chunk_hda(*args, **kwargs)
    assert_close('prefill', ref[:, :-1], y[:, :-1], 0.007)
    assert_close('wide value', ref[:, -1], y[:, -1], 0.007)
    check_state(hr, ht, 0.008)
    out, empty = chunk_hda(*args, initial_state=prefix, scale=0.25)
    assert empty is None
    torch.testing.assert_close(y, out, rtol=0., atol=0.)


@torch.no_grad()
def test_long_packed_history():
    torch.manual_seed(42)
    # A two-token tail after the 1024-token prefix scan and a neighbouring independent stream.
    xs = inputs(1, 1063, 1, 1, 64, torch.bfloat16)
    _, state = naive_recurrent_hda(*inputs(2, 34, 1, 1, 64, torch.bfloat16), output_final_state=True)
    offsets = torch.tensor([0, 1026, 1063], dtype=torch.long, device=device)
    kwargs = dict(initial_state=state, cu_seqlens=offsets, output_final_state=True)
    ref, hr = naive_recurrent_hda(*xs, **kwargs)
    y, ht = chunk_hda(*xs, **kwargs)
    assert_close('packed long', ref, y, 0.007)
    check_state(hr, ht, 0.008)


@pytest.mark.parametrize('state_only', [True, False], ids=['state-only', 'continuation'])
def test_chunk_backward_boundary(state_only):
    torch.manual_seed(42)
    dtype = torch.bfloat16
    q, k, v, g, beta = inputs(1, 97, 1, 2, 64, dtype)
    # Partially aligned queries exercise the differentiable overlap gate.
    q = (k.float() + 0.28 * q.float()).to(dtype)
    g = -0.009 + 0.625 * g
    xs = [x.requires_grad_() for x in (q, k, v * 0.37, g, beta)]
    _, prefix = naive_recurrent_hda(*inputs(1, 7, 1, 2, 64, dtype), output_final_state=True)
    prefix.matrix.requires_grad_()
    ref, hr = naive_recurrent_hda(*xs, initial_state=prefix, output_final_state=True)
    _, mid = chunk_hda(*(x[:, :35] for x in xs), initial_state=prefix, output_final_state=True)
    out, ht = chunk_hda(*(x[:, 35:] for x in xs), initial_state=mid, output_final_state=True)
    check_state(hr, ht, 0.008)
    assert_close('suffix', ref[:, 35:], out, 0.007)
    src, dst = (hr.matrix, ht.matrix) if state_only else (ref[:, 35:], out)
    grad = torch.randn_like(src)
    params = (*xs, prefix.matrix)
    expected = torch.autograd.grad(src, params, grad)
    assert expected[0][:, :35].abs().max() > 1e-5
    actual = torch.autograd.grad(dst, params, grad, retain_graph=True)
    repeat = torch.autograd.grad(dst, params, grad)
    for name, a, b, c in zip(('dq', 'dk', 'dv', 'dg', 'dbeta', 'dh0'), expected, actual, repeat, strict=True):
        assert torch.isfinite(b).all()
        assert_close(name, a, b, 0.008)
        assert torch.equal(b, c)


def test_chunk_only_initial_matrix_requires_grad():
    torch.manual_seed(42)
    args = inputs(2, 37, 1, 1, 64, torch.bfloat16)
    _, prefix = naive_recurrent_hda(*inputs(2, 5, 1, 1, 64, torch.bfloat16), output_final_state=True)
    prefix.matrix.requires_grad_()
    ref, _ = naive_recurrent_hda(*args, initial_state=prefix)
    out, _ = chunk_hda(*args, initial_state=prefix)
    grad = torch.randn_like(ref)
    expected, = torch.autograd.grad(ref, prefix.matrix, grad)
    actual, = torch.autograd.grad(out, prefix.matrix, grad)
    assert actual.dtype == expected.dtype == torch.float32
    assert_close('dh0', expected, actual, 0.008)


@pytest.mark.skipif(not IS_NVIDIA, reason='CUDA Graph')
@pytest.mark.parametrize('D', [64, 128])
def test_graph_replay(D):
    # Reuse input addresses but change scores, retrievals and upstream gradient.
    torch.manual_seed(42)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        args = (2, 193, 1, 2, D, torch.bfloat16)
        xs = tuple(x.requires_grad_() for x in inputs(*args))
        dy = torch.randn_like(xs[2])

        def run(save):
            out = chunk_hda(*xs, output_final_state=save)[0]
            return out, *torch.autograd.grad(out, xs, dy)

        for _ in range(3):
            run(False)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = run(False)
        for mode in ("quiet", "evict", "repeat"):
            fresh = inputs(*args)
            q, k, v, g, beta = fresh
            if mode == "evict":
                # Fill and evict, with repeated matches, weak updates and reads.
                beta[:, :96] = .95
                k[:, 96:] = k[:, 32:129].clone()
                q.copy_(k)
                v[:, 96::2] = 0.
                beta[:, 97::2] = .4
            elif mode == "repeat":
                k.copy_(k[:, :8].index_select(1, torch.arange(k.size(1), device=device) % 8))
                q.copy_(k)
                v[:, 8::3] = 0.
                beta[:, :8] = .95
            else:
                g.fill_(-.5)
            with torch.no_grad():
                for x, y in zip(xs, fresh, strict=True):
                    x.copy_(y)
                dy.normal_()
            graph.replay()
            # Exporting a cache forces the complete chronological trace.
            for expected, result in zip(run(True), actual, strict=True):
                torch.testing.assert_close(result, expected, rtol=0., atol=0.)
    stream.synchronize()


@pytest.mark.skipif(not IS_NVIDIA, reason='CUDA slot trace')
def test_compact_slot_boundaries():
    torch.manual_seed(42)
    q, k, v, g, beta = inputs(2, 4101, 1, 2, 64, torch.bfloat16)
    for i in (2048, 4096):
        # A nonzero value must cross a tile boundary even if there are no
        # previous probes for this key in the new tile.
        q[:, i - 1] = k[:, i - 1]
        k[:, i] = q[:, i] = k[:, i - 1]
        beta[:, i - 1] = .95
        v[:, i - 1] = -1.
        v[:, i] = 0.
    xs = [x.requires_grad_() for x in (q, k, v, g, beta)]
    dy = torch.randn_like(v)

    def evaluate(save):
        y = chunk_hda(*xs, output_final_state=save)[0]
        return y, *torch.autograd.grad(y, xs, dy)

    for ref, out in zip(evaluate(True), evaluate(False), strict=True):
        torch.testing.assert_close(out, ref, rtol=0., atol=0.)


@pytest.mark.skipif(not IS_NVIDIA, reason='CUDA slot trace')
@pytest.mark.parametrize('bits', [0, 10, 11, 13, 14])
def test_slot_distance_boundary(bits):
    # With equal magnitudes the normalized distance is the sign bit count.
    torch.manual_seed(42)
    q, k, v, g, beta = inputs(1, 157, 2, 2, 64, torch.bfloat16)
    k.fill_(1.)
    k[:, 1::2, :, :bits] = -1.
    q.copy_(k)
    beta.fill_(.33)
    beta[:, 3:6] = .95
    v[:, :4] = 1.
    v[:, 7::3] = 0.
    beta[:, 8::5] = .05
    xs = [x.requires_grad_() for x in (q, k, v, g, beta)]
    dy = torch.randn_like(v)

    def evaluate(save):
        y = chunk_hda(*xs, output_final_state=save)[0]
        return y, *torch.autograd.grad(y, xs, dy)

    for ref, out in zip(evaluate(True), evaluate(False), strict=True):
        torch.testing.assert_close(out, ref, rtol=0., atol=0.)
