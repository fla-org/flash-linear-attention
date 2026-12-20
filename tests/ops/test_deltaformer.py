# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import math

import pytest
import torch

from fla.ops.deltaformer import deltaformer_attn
from fla.ops.deltaformer.naive import naive_deltaformer_attn, tril_softmax
from fla.ops.deltaformer.parallel import ParallelDeltaformerFunction
from fla.utils import IS_INTEL_ALCHEMIST, assert_close, device, find_spec_cached

# Only the public deltaformer_attn needs flash-attn (to consume u); the u computation itself
# does not, so the mark sits on individual tests rather than the module. A module-level
# importorskip would also exit pytest with code 5 (no tests collected), which breaks CI's
# per-file `pytest "$f" || exit 1` loop.
requires_flash_attn = pytest.mark.skipif(
    find_spec_cached("flash_attn") is None,
    reason="deltaformer_attn requires flash-attn (`pip install flash-attn --no-build-isolation`).",
)


def _make_qkv_beta(B: int, T: int, H: int, D: int, dtype: torch.dtype, layout: str):
    if layout == 'packed':
        q, k, v = torch.randn(B, T, 3 * H, D, dtype=dtype, device=device).chunk(3, dim=2)
        q, k, v = (x.detach().requires_grad_(True) for x in (q, k, v))
        beta = torch.randn(B, T, H, 2, dtype=dtype, device=device).sigmoid()[..., 0].requires_grad_(True)
    elif layout == 'transposed':
        q, k, v = (torch.randn(B, H, T, D, dtype=dtype, device=device).transpose(1, 2).requires_grad_(True) for _ in range(3))
        beta = torch.randn(B, H, T, dtype=dtype, device=device).sigmoid().transpose(1, 2).requires_grad_(True)
    else:
        q = torch.randn((B, T, H, D), dtype=dtype, device=device).requires_grad_(True)
        k = torch.randn((B, T, H, D), dtype=dtype, device=device).requires_grad_(True)
        v = torch.randn((B, T, H, D), dtype=dtype, device=device).requires_grad_(True)
        beta = torch.randn((B, T, H), dtype=dtype, device=device).sigmoid().requires_grad_(True)
    return q, k, v, beta


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'C', 'dtype', 'layout'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-D{}-C{}-{}-{}".format(*test))
        for test in [
            (2, 128, 2, 64, 512, torch.float16, 'contiguous'),
            (1, 256, 4, 64, 512, torch.float16, 'contiguous'),
            (2, 512, 4, 64, 512, torch.float16, 'contiguous'),
            (4, 1024, 4, 128, 512, torch.float16, 'contiguous'),
            # chunk sizes the autotuned BLOCK_T values (64, 32) do not divide, so a key
            # tile straddles the chunk boundary
            (2, 192, 2, 64, 48, torch.float16, 'contiguous'),
            (1, 384, 2, 64, 96, torch.float16, 'contiguous'),
            # packed and transposed views exercise the contiguity guard on Q/K/V/beta
            (2, 192, 2, 64, 48, torch.float16, 'packed'),
            (2, 256, 4, 64, 512, torch.float16, 'transposed'),
        ]
    ],
)
@requires_flash_attn
@pytest.mark.skipif(
    IS_INTEL_ALCHEMIST,
    reason="Skipping test on Intel Alchemist due to known issues with SRAM.",
)
def test_deltaformer_attn(
    B: int,
    T: int,
    H: int,
    D: int,
    C: int,
    dtype: torch.dtype,
    layout: str,
):
    """
    Test DeltaFormer pre-attention by comparing fused implementation with naive reference.
    """
    torch.manual_seed(42)

    q, k, v, beta = _make_qkv_beta(B, T, H, D, dtype, layout)

    do = torch.randn((B, T, H, D), dtype=dtype, device=device)

    ref = naive_deltaformer_attn(q, k, v, beta)
    ref.backward(do)
    ref_dq, q.grad = q.grad.clone(), None
    ref_dk, k.grad = k.grad.clone(), None
    ref_dv, v.grad = v.grad.clone(), None
    ref_dbeta, beta.grad = beta.grad.clone(), None

    tri = deltaformer_attn(q, k, v, beta, C=C)
    tri.backward(do)
    tri_dq, q.grad = q.grad.clone(), None
    tri_dk, k.grad = k.grad.clone(), None
    tri_dv, v.grad = v.grad.clone(), None
    tri_dbeta, beta.grad = beta.grad.clone(), None

    assert_close('o', ref, tri, 0.006)
    assert_close('dq', ref_dq, tri_dq, 0.008)
    assert_close('dk', ref_dk, tri_dk, 0.008)
    assert_close('dv', ref_dv, tri_dv, 0.008)
    assert_close('dbeta', ref_dbeta, tri_dbeta, 0.008)


@pytest.mark.parametrize('with_beta', [False, True])
@requires_flash_attn
@pytest.mark.skipif(IS_INTEL_ALCHEMIST, reason="Skipping test on Intel Alchemist due to known issues with SRAM.")
def test_deltaformer_attn_padding_mask(with_beta: bool):
    torch.manual_seed(42)
    B, T, H, D = 4, 96, 2, 64
    mask = torch.ones((B, T), dtype=torch.bool, device=device)
    mask[0, :19] = False
    mask[1] = False
    mask[2, 25:48] = False
    mask[3, 70:] = False

    q, k, v = [torch.randn((B, T, H, D), dtype=torch.float16, device=device).requires_grad_() for _ in range(3)]
    beta = torch.rand((B, T, H), dtype=q.dtype, device=device).requires_grad_() if with_beta else None
    inputs = (q, k, v) + ((beta,) if beta is not None else ())
    do = torch.randn_like(q)

    ref = torch.zeros_like(q)
    for i in range(B):
        if mask[i].any():
            ref[i, mask[i]] = naive_deltaformer_attn(*(tensor[i:i+1, mask[i]] for tensor in inputs)).squeeze(0)
    ref_grads = torch.autograd.grad(ref, inputs, do)
    actual = deltaformer_attn(q, k, v, beta, attention_mask=mask, C=64)
    actual_grads = torch.autograd.grad(actual, inputs, do)

    assert torch.isfinite(actual).all()
    assert_close('o', ref, actual, 0.006)
    assert torch.count_nonzero(actual[~mask]) == 0
    for name, ref_grad, actual_grad in zip(('dq', 'dk', 'dv', 'dbeta'), ref_grads, actual_grads):
        assert torch.isfinite(actual_grad).all()
        assert_close(name, ref_grad, actual_grad, 0.008)
        assert torch.count_nonzero(actual_grad[~mask]) == 0

    actual = deltaformer_attn(q, k, v, beta, attention_mask=torch.zeros_like(mask))
    assert actual.shape == q.shape
    assert torch.count_nonzero(actual) == 0
    for grad in torch.autograd.grad(actual, inputs, do):
        assert torch.count_nonzero(grad) == 0


def naive_deltaformer_u(q, k, v, beta):
    """
    Stage 1 of naive_deltaformer_attn (which only returns o), sequence-first layout:
    u[t] = v[t] - beta[t] * sum_{j<t} softmax(q[t] @ k[:t]^T)[j] * u[j], computed in fp32.
    """
    qf, kf, vf = (t.float().transpose(1, 2) for t in (q, k, v))
    betaf = beta.float().transpose(1, 2)
    scores = qf @ kf.transpose(-1, -2) * (1.0 / math.sqrt(q.shape[-1]))
    probs = tril_softmax(scores, strict=True)
    us = []
    for t in range(q.shape[1]):
        u_t = vf[:, :, t]
        if t > 0:
            u_prev = torch.stack(us, dim=-2)
            u_t = u_t - betaf[:, :, t, None] * (probs[:, :, t, :t, None] * u_prev).sum(-2)
        us.append(u_t)
    return torch.stack(us, dim=2).transpose(1, 2).to(q.dtype)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'C', 'dtype', 'layout'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-D{}-C{}-{}-{}".format(*test))
        for test in [
            # chunk sizes the autotuned BLOCK_T values (64, 32) do not divide, so a key
            # tile straddles the chunk boundary; C=64 is the aligned control
            (2, 192, 2, 64, 16, torch.float16, 'contiguous'),
            (2, 192, 2, 64, 48, torch.float16, 'contiguous'),
            (2, 192, 2, 64, 64, torch.float16, 'contiguous'),
            # T not a multiple of C, so the last chunk is shorter than C
            (2, 200, 2, 64, 64, torch.float16, 'contiguous'),
            (2, 200, 2, 64, 48, torch.float16, 'contiguous'),
            # T < BLOCK_C and a one-token tail, where the last bwd_qk tile runs past T
            (2, 17, 2, 64, 64, torch.float16, 'contiguous'),
            (2, 65, 2, 64, 64, torch.float16, 'contiguous'),
            # packed and transposed views exercise the contiguity guard on Q/K/V/beta
            (2, 192, 2, 64, 48, torch.float16, 'packed'),
            (2, 200, 2, 64, 64, torch.float16, 'transposed'),
        ]
    ],
)
@pytest.mark.skipif(
    IS_INTEL_ALCHEMIST,
    reason="Skipping test on Intel Alchemist due to known issues with SRAM.",
)
def test_parallel_deltaformer_u(
    B: int,
    T: int,
    H: int,
    D: int,
    C: int,
    dtype: torch.dtype,
    layout: str,
):
    """
    Test the u-computation stage (ParallelDeltaformerFunction) against the naive recurrence.

    Unlike test_deltaformer_attn this needs no flash-attn, so it also runs on CI runners
    without a flash-attn build.
    """
    torch.manual_seed(42)

    q, k, v, beta = _make_qkv_beta(B, T, H, D, dtype, layout)

    du = torch.randn((B, T, H, D), dtype=dtype, device=device)

    ref = naive_deltaformer_u(q, k, v, beta)
    ref.backward(du)
    ref_dq, q.grad = q.grad.clone(), None
    ref_dk, k.grad = k.grad.clone(), None
    ref_dv, v.grad = v.grad.clone(), None
    ref_dbeta, beta.grad = beta.grad.clone(), None

    tri = ParallelDeltaformerFunction.apply(q, k, v, beta, C, None)
    tri.backward(du)
    tri_dq, q.grad = q.grad.clone(), None
    tri_dk, k.grad = k.grad.clone(), None
    tri_dv, v.grad = v.grad.clone(), None
    tri_dbeta, beta.grad = beta.grad.clone(), None

    assert_close('u', ref, tri, 0.006)
    assert_close('dq', ref_dq, tri_dq, 0.008)
    assert_close('dk', ref_dk, tri_dk, 0.008)
    assert_close('dv', ref_dv, tri_dv, 0.008)
    assert_close('dbeta', ref_dbeta, tri_dbeta, 0.008)


@pytest.mark.parametrize(
    ('H', 'D', 'cu_seqlens', 'dtype', 'layout'),
    [
        pytest.param(*test, id="H{}-D{}-cu_seqlens{}-{}-{}".format(*test))
        for test in [
            (2, 64, [0, 63], torch.float16, 'contiguous'),
            (4, 64, [0, 256, 500, 1000], torch.float16, 'contiguous'),
            (4, 128, [0, 15, 100, 300, 1200, 2000], torch.float16, 'contiguous'),
            (2, 128, [0, 100, 123, 300, 500, 800, 1000, 1500, 2048], torch.float16, 'contiguous'),
            (2, 64, [0, 63, 200], torch.float16, 'packed'),
            (4, 64, [0, 100, 300], torch.float16, 'transposed'),
        ]
    ],
)
@requires_flash_attn
@pytest.mark.skipif(
    IS_INTEL_ALCHEMIST,
    reason="Skipping test on Intel Alchemist due to known issues with SRAM.",
)
@pytest.mark.smoke
def test_deltaformer_attn_varlen(
    H: int,
    D: int,
    cu_seqlens: list[int],
    dtype: torch.dtype,
    layout: str,
):
    torch.manual_seed(42)

    T = cu_seqlens[-1]
    N = len(cu_seqlens) - 1
    cu_seqlens = torch.tensor(cu_seqlens, dtype=torch.int32, device=device)

    q, k, v, beta = _make_qkv_beta(1, T, H, D, dtype, layout)

    do = torch.randn((1, T, H, D), dtype=dtype, device=device)

    refs = []
    for i in range(N):
        ref = naive_deltaformer_attn(
            q[:, cu_seqlens[i]:cu_seqlens[i+1]],
            k[:, cu_seqlens[i]:cu_seqlens[i+1]],
            v[:, cu_seqlens[i]:cu_seqlens[i+1]],
            beta[:, cu_seqlens[i]:cu_seqlens[i+1]],
        )
        refs.append(ref)
    ref = torch.cat(refs, dim=1)

    ref.backward(do)
    ref_dq, q.grad = q.grad.clone(), None
    ref_dk, k.grad = k.grad.clone(), None
    ref_dv, v.grad = v.grad.clone(), None
    ref_dbeta, beta.grad = beta.grad.clone(), None

    tri = deltaformer_attn(q, k, v, beta, cu_seqlens=cu_seqlens)
    tri.backward(do)
    tri_dq, q.grad = q.grad.clone(), None
    tri_dk, k.grad = k.grad.clone(), None
    tri_dv, v.grad = v.grad.clone(), None
    tri_dbeta, beta.grad = beta.grad.clone(), None

    assert_close('o', ref, tri, 0.006)
    assert_close('dq', ref_dq, tri_dq, 0.008)
    assert_close('dk', ref_dk, tri_dk, 0.008)
    assert_close('dv', ref_dv, tri_dv, 0.008)
    assert_close('dbeta', ref_dbeta, tri_dbeta, 0.008)


class _SyncCountingTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, data: torch.Tensor, counts: dict[str, int]):
        obj = torch.Tensor._make_subclass(cls, data, require_grad=False)
        obj._counts = counts
        return obj

    def item(self):
        self._counts["item"] += 1
        return super().item()

    def tolist(self):
        self._counts["tolist"] += 1
        return super().tolist()

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        counts = next((a._counts for a in args if isinstance(a, cls) and hasattr(a, "_counts")), None)
        res = super().__torch_function__(func, types, args, kwargs or {})
        if isinstance(res, torch.Tensor) and counts is not None and res.ndim <= 1:
            if not isinstance(res, cls):
                return cls(res, counts)
            if not hasattr(res, "_counts"):
                res._counts = counts
        return res


@pytest.mark.parametrize(
    ("H", "D", "C", "cu_seqlens_vals"),
    [
        (2, 64, 64, [0, 63]),
        (2, 64, 64, [0, 0, 17, 17, 81, 81]),
        (2, 64, 48, [0, 15, 100, 200]),
    ],
    ids=["single", "empty-sequences", "multi-chunk"],
)
@pytest.mark.skipif(
    IS_INTEL_ALCHEMIST,
    reason="Skipping test on Intel Alchemist due to known issues with SRAM.",
)
def test_parallel_deltaformer_u_varlen_single_host_sync(
    H: int,
    D: int,
    C: int,
    cu_seqlens_vals: list[int],
):
    """Verify varlen u parity (incl. empty sequences) and at most one host sync per forward/backward."""
    torch.manual_seed(42)
    T = cu_seqlens_vals[-1]
    N = len(cu_seqlens_vals) - 1
    cu_raw = torch.tensor(cu_seqlens_vals, dtype=torch.int32, device=device)
    q, k, v, beta = _make_qkv_beta(1, T, H, D, torch.float16, "contiguous")
    du = torch.randn((1, T, H, D), dtype=torch.float16, device=device)

    refs = []
    for i in range(N):
        s, e = cu_seqlens_vals[i], cu_seqlens_vals[i + 1]
        if e > s:
            refs.append(naive_deltaformer_u(q[:, s:e], k[:, s:e], v[:, s:e], beta[:, s:e]))
    ref = torch.cat(refs, dim=1)
    ref.backward(du)
    ref_grads = (q.grad.clone(), k.grad.clone(), v.grad.clone(), beta.grad.clone())
    q.grad = k.grad = v.grad = beta.grad = None

    counts = {"item": 0, "tolist": 0}
    cu_tracked = _SyncCountingTensor(cu_raw, counts)
    tri = ParallelDeltaformerFunction.apply(q, k, v, beta, C, cu_tracked)
    fwd_syncs = counts["item"] + counts["tolist"]
    assert fwd_syncs <= 1, f"expected <=1 host sync in varlen forward, got {counts}"

    counts["item"] = counts["tolist"] = 0
    tri.backward(du)
    bwd_syncs = counts["item"] + counts["tolist"]
    assert bwd_syncs <= 1, f"expected <=1 host sync in varlen backward, got {counts}"

    assert_close("u", ref, tri, 0.006)
    for name, expected, actual in zip(("dq", "dk", "dv", "dbeta"), ref_grads, (q.grad, k.grad, v.grad, beta.grad), strict=True):
        assert_close(name, expected, actual, 0.008)
