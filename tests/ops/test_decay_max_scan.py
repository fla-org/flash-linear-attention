# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import math
import warnings

import pytest
import torch

from fla.ops.decay_max_scan import chunk_decay_max_scan, fused_recurrent_decay_max_scan
from fla.ops.decay_max_scan.chunk import torch_decay_max_scan
from fla.ops.decay_max_scan.naive import naive_decay_max_scan
from fla.utils import FLA_CI_ENV, IS_NVIDIA, assert_close, device


def assert_close_double(prefix, ref, tri, ratio):
    # Same contract as `assert_close`, with the RMS ratio taken after both tensors are scaled by the largest reference
    # magnitude. The gradients of the huge cold start reach ~1e31, whose square overflows float32, and casting to
    # float64 does not help on devices without float64 compute (Ascend NPU). Scaling leaves the ratio unchanged.
    ref, tri = ref.detach().double(), tri.detach().double()
    abs_atol = (ref - tri).abs().max().item()
    if abs_atol <= 1e-6:
        return
    assert not torch.isnan(ref).any(), f"{prefix}: NaN detected in ref"
    assert not torch.isnan(tri).any(), f"{prefix}: NaN detected in tri"
    scale = ref.abs().max().clamp(min=1.0)
    ref, tri = ref / scale, tri / scale
    error_rate = ((ref - tri).flatten().square().mean().sqrt() / (ref.flatten().square().mean().sqrt() + 1e-8)).item()
    msg = f"{prefix:>16} diff: {abs_atol:.6f} ratio: {error_rate:.6f}"
    if FLA_CI_ENV and (error_rate < 0.01 or abs_atol <= 0.3):
        if error_rate > ratio:
            warnings.warn(msg)
    else:
        assert error_rate < ratio, msg


@pytest.mark.parametrize(
    ('B', 'T', 'D', 'H', 'dtype', 'has_decay', 'has_state'),
    [
        pytest.param(*test, id="B{}-T{}-D{}-H{}-{}-decay{}-state{}".format(*test))
        for test in [
            (1, 63, 32, 2, torch.float32, True, False),
            (2, 200, 64, 4, torch.float32, True, False),
            (2, 1000, 64, 4, torch.float32, True, False),
            (2, 500, 48, 8, torch.float16, True, False),
            (2, 200, 64, 4, torch.float32, False, False),
            (2, 1000, 64, 4, torch.float32, True, True),
            (1, 129, 48, 8, torch.bfloat16, False, True),
        ]
    ],
)
def test_chunk(
    B: int,
    T: int,
    D: int,
    H: int,
    dtype: torch.dtype,
    has_decay: bool,
    has_state: bool,
):
    torch.manual_seed(42)
    x = torch.randn(B, T, D, H, dtype=dtype, device=device).requires_grad_(True)
    v = (torch.randn(D, dtype=dtype, device=device) * 0.05).requires_grad_(True) if has_decay else None
    b = (torch.randn(D, dtype=dtype, device=device) * 0.05).requires_grad_(True) if has_decay else None
    h0 = torch.randn(B, D, H, device=device).requires_grad_(True) if has_state else None
    do = torch.rand(B, T, D, H, device=device)
    dh = torch.rand(B, D, H, device=device) if has_state else None

    ref, ref_s = naive_decay_max_scan(x=x, decay_v=v, decay_b=b, initial_state=h0)
    ((ref * do).sum() + (ref_s * dh).sum() if has_state else (ref * do).sum()).backward()
    ref_dx, x.grad = x.grad.clone(), None
    ref_dh0 = None
    if has_decay:
        ref_dv, v.grad = v.grad.clone(), None
        ref_db, b.grad = b.grad.clone(), None
    if has_state:
        ref_dh0, h0.grad = h0.grad.clone(), None

    tri, tri_s = chunk_decay_max_scan(x=x, decay_v=v, decay_b=b, initial_state=h0)
    assert tri.dtype == x.dtype and tri_s.dtype == torch.float32
    ((tri * do).sum() + (tri_s * dh).sum() if has_state else (tri * do).sum()).backward()

    assert_close('o', ref, tri, 0.006)
    assert_close('state', ref_s, tri_s, 0.006)
    assert_close('dx', ref_dx, x.grad, 0.006)
    if has_decay:
        assert_close('dv', ref_dv, v.grad, 0.006)
        assert_close('db', ref_db, b.grad, 0.006)
    if has_state:
        assert_close('dh0', ref_dh0, h0.grad, 0.006)


@pytest.mark.parametrize(
    ('scan', 'cu', 'D', 'H', 'has_state'),
    [
        pytest.param(scan, *test, id="{}-cu{}-D{}-H{}-state{}".format(scan.__name__.replace('_decay_max_scan', ''), *test))
        for scan in (chunk_decay_max_scan, torch_decay_max_scan)
        for test in [
            ([0, 40, 63], 32, 2, False),
            ([0, 128, 129, 377, 500], 64, 4, False),
            ([0, 600, 1000], 48, 8, True),
        ]
    ],
)
def test_chunk_varlen(
    scan,
    cu: list[int],
    D: int,
    H: int,
    has_state: bool,
):
    # `chunk_decay_max_scan` takes the Triton route on NVIDIA and the fallback elsewhere; the fallback is also called directly,
    # so every runner checks the packed path of `torch_decay_max_scan` (its last chunk of a sequence must stop at the sequence end)
    torch.manual_seed(42)
    N = len(cu) - 1
    T = cu[-1]
    cu_seqlens = torch.tensor(cu, dtype=torch.long, device=device)

    x = torch.randn(1, T, D, H, device=device).requires_grad_(True)
    v = (torch.randn(D, device=device) * 0.05).requires_grad_(True)
    b = (torch.randn(D, device=device) * 0.05).requires_grad_(True)
    h0 = torch.randn(N, D, H, device=device).requires_grad_(True) if has_state else None
    do = torch.rand(1, T, D, H, device=device)
    dh = torch.rand(N, D, H, device=device) if has_state else None

    ref, ref_s = naive_decay_max_scan(x=x, decay_v=v, decay_b=b, initial_state=h0, cu_seqlens=cu_seqlens)
    ((ref * do).sum() + (ref_s * dh).sum() if has_state else (ref * do).sum()).backward()
    ref_dx, x.grad = x.grad.clone(), None
    ref_dv, v.grad = v.grad.clone(), None
    ref_db, b.grad = b.grad.clone(), None
    ref_dh0 = None
    if has_state:
        ref_dh0, h0.grad = h0.grad.clone(), None

    tri, tri_s = scan(x=x, decay_v=v, decay_b=b, initial_state=h0, cu_seqlens=cu_seqlens)
    assert tri.shape == (1, T, D, H) and tri_s.shape == (N, D, H)
    ((tri * do).sum() + (tri_s * dh).sum() if has_state else (tri * do).sum()).backward()

    assert_close('o', ref, tri, 0.006)
    assert_close('state', ref_s, tri_s, 0.006)
    assert_close('dx', ref_dx, x.grad, 0.006)
    assert_close('dv', ref_dv, v.grad, 0.006)
    assert_close('db', ref_db, b.grad, 0.006)
    if has_state:
        assert_close('dh0', ref_dh0, h0.grad, 0.006)


def test_chunk_invalid_inputs():
    torch.manual_seed(42)
    D, H = 4, 2
    v, b = torch.randn(D, device=device), torch.randn(D, device=device)

    # decay parameters come in pairs
    with pytest.raises(ValueError):
        chunk_decay_max_scan(x=torch.randn(2, 16, D, H, device=device), decay_v=v)
    # a packed batch has a batch size of 1
    with pytest.raises(ValueError):
        chunk_decay_max_scan(
            x=torch.randn(2, 16, D, H, device=device),
            decay_v=v,
            decay_b=b,
            cu_seqlens=torch.tensor([0, 8, 16], device=device),
        )
    # offsets start at zero, increase strictly and end at the sequence length
    for cu in ([0, 8, 4, 16], [0, 8], [1, 8, 16]):
        with pytest.raises(ValueError):
            chunk_decay_max_scan(
                x=torch.randn(1, 16, D, H, device=device),
                decay_v=v,
                decay_b=b,
                cu_seqlens=torch.tensor(cu, device=device),
            )
    # one state per input sequence
    with pytest.raises(ValueError):
        chunk_decay_max_scan(x=torch.randn(1, 16, D, H, device=device), initial_state=torch.randn(2, D, H, device=device))
    # the single-step update takes one token
    with pytest.raises(ValueError):
        fused_recurrent_decay_max_scan(x=torch.randn(2, 16, D, H, device=device))


@pytest.mark.parametrize(
    ('scan', 'T', 'D', 'H', 'decay', 'has_state', 'skip', 'x_fn'),
    [
        pytest.param(torch_decay_max_scan, 128, 4, 2, 0.5, False, 0, lambda T: torch.full((T, 1), -5.0),
                     id="torch-T128-decayed-cold-start"),
        pytest.param(torch_decay_max_scan, 500, 8, 3, 1e-4, True, 0, lambda T: torch.randn(T, 1) * 3,
                     id="torch-T500-saturated-gate"),
        pytest.param(torch_decay_max_scan, 128, 4, 2, 0.1, False, 32,
                     lambda T: torch.cat([torch.full((1, 1), 1e31), torch.full((T - 1, 1), -5.0)]),
                     id="torch-T128-huge-cold-start"),
        pytest.param(chunk_decay_max_scan, 500, 8, 3, 1e-4, True, 0, lambda T: torch.randn(T, 1) * 3,
                     id="chunk-T500-saturated-gate"),
        pytest.param(chunk_decay_max_scan, 128, 4, 2, 0.1, False, 32,
                     lambda T: torch.cat([torch.full((1, 1), 1e31), torch.full((T - 1, 1), -5.0)]),
                     id="chunk-T128-huge-cold-start"),
    ],
)
def test_chunk_boundaries(
    scan,
    T: int,
    D: int,
    H: int,
    decay: float,
    has_state: bool,
    skip: int,
    x_fn,
):
    # the gate is held at the per-channel value `decay`, i.e. decay_b = softplus^-1(-log(decay)) with decay_v = 0
    torch.manual_seed(42)
    B = 2
    x = (x_fn(T) * torch.linspace(0.5, 1.5, D * H)).repeat(B, 1, 1).view(B, T, D, H).to(device).requires_grad_(True)
    v = torch.zeros(D, device=device).requires_grad_(True)
    b = torch.full((D,), math.log(1.0 / decay - 1.0), device=device).requires_grad_(True)
    h0 = torch.randn(B, D, H, device=device).requires_grad_(True) if has_state else None
    do = torch.rand(B, T, D, H, device=device)
    dh = torch.rand(B, D, H, device=device) if has_state else None

    ref, ref_s = naive_decay_max_scan(x=x, decay_v=v, decay_b=b, initial_state=h0)
    ((ref * do).sum() + (ref_s * dh).sum() if has_state else (ref * do).sum()).backward()
    ref_dx, x.grad = x.grad.clone(), None
    ref_dv, v.grad = v.grad.clone(), None
    ref_db, b.grad = b.grad.clone(), None
    ref_dh0 = None
    if has_state:
        ref_dh0, h0.grad = h0.grad.clone(), None

    tri, tri_s = scan(x=x, decay_v=v, decay_b=b, initial_state=h0)
    assert tri.dtype == x.dtype and tri_s.dtype == torch.float32
    assert torch.isfinite(tri).all() and torch.isfinite(tri_s).all()
    ((tri * do).sum() + (tri_s * dh).sum() if has_state else (tri * do).sum()).backward()
    grads = (x.grad, v.grad, b.grad, h0.grad if h0 is not None else None)
    assert all(torch.isfinite(g).all() for g in grads if g is not None)

    # for the huge cold start only the tail is compared, where a decay product floored at 1e-30 would keep the history alive
    assert_close_double('o', ref[:, skip:], tri[:, skip:], 0.006)
    assert_close_double('state', ref_s, tri_s, 0.006)
    assert_close_double('dx', ref_dx, x.grad, 0.006)
    assert_close_double('dv', ref_dv, v.grad, 0.006)
    assert_close_double('db', ref_db, b.grad, 0.006)
    if has_state:
        assert_close_double('dh0', ref_dh0, h0.grad, 0.006)


@pytest.mark.skipif(
    device != 'cuda' or not IS_NVIDIA or torch.cuda.mem_get_info()[0] < 20 * 1024**3,
    reason='Crossing 2^31 elements needs the Triton backend and 20 GB of free memory',
)
def test_chunk_large():
    # more than 2^31 elements, so token offsets do not fit in int32
    T, D, H = 16384, 16896, 8
    torch.manual_seed(42)
    x = torch.full((1, T, D, H), -1.0, dtype=torch.bfloat16, device=device)
    x[:, 1000] = 0.5
    with torch.no_grad():
        tri, tri_s = chunk_decay_max_scan(x=x)
    assert (tri[:, :1000] == -1).all()
    assert (tri[:, 1000:] == 0.5).all()
    assert (tri_s == 0.5).all()


@pytest.mark.parametrize(('B', 'D', 'H'), [(2, 32, 2), (2, 48, 8)])
def test_fused_recurrent(B: int, D: int, H: int):
    torch.manual_seed(42)
    T = 50
    x = torch.randn(B, T, D, H, device=device).requires_grad_(True)
    v = (torch.randn(D, device=device) * 0.05).requires_grad_(True)
    b = (torch.randn(D, device=device) * 0.05).requires_grad_(True)
    do = torch.rand(B, T, D, H, device=device)
    dh = torch.rand(B, D, H, device=device)

    ref, ref_s = naive_decay_max_scan(x=x, decay_v=v, decay_b=b)
    ((ref * do).sum() + (ref_s * dh).sum()).backward()
    ref_dx, x.grad = x.grad.clone(), None
    ref_dv, v.grad = v.grad.clone(), None
    ref_db, b.grad = b.grad.clone(), None

    # decode step by step from a cold start, differentiating through the unrolled recurrence
    s, loss = None, torch.zeros((), device=device)
    for t in range(T):
        e_t, s = fused_recurrent_decay_max_scan(x=x[:, t:t + 1], decay_v=v, decay_b=b, initial_state=s)
        assert e_t.dtype == x.dtype and s.dtype == torch.float32
        assert_close(f'o_t{t}', ref[:, t], e_t[:, 0], 0.006)
        loss = loss + (e_t * do[:, t:t + 1]).sum()
    assert_close('state', ref_s, s, 0.006)
    (loss + (s * dh).sum()).backward()

    assert_close('dx', ref_dx, x.grad, 0.006)
    assert_close('dv', ref_dv, v.grad, 0.006)
    assert_close('db', ref_db, b.grad, 0.006)
