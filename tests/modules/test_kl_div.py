# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch
import torch.nn.functional as F

from fla.modules import FusedKLDivLoss
from fla.utils import assert_close, device, device_platform


@pytest.mark.parametrize("B", [2])
@pytest.mark.parametrize("T", [16, 32])
@pytest.mark.parametrize("D", [1024, 2048])
@pytest.mark.parametrize("V", [32000, 100000])
@pytest.mark.parametrize("reduction", ["batchmean"])
@pytest.mark.parametrize("accumulate_grad_in_fp32", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.skipif(
    device_platform == 'intel',
    reason="Intel Triton Failure",
)
def test_fused(
    B: int,
    T: int,
    D: int,
    V: int,
    reduction: str,
    accumulate_grad_in_fp32: bool,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    x = torch.randn(B * T, D).to(device).to(dtype=dtype).requires_grad_()
    x_weight = torch.randn(V, D).to(device).to(dtype=dtype).requires_grad_()
    target_x = torch.randn(B * T, D).to(device).to(dtype=dtype)
    target_weight = torch.randn(V, D).to(device).to(dtype=dtype)

    ref = F.kl_div(
        F.linear(x, x_weight).log_softmax(-1),
        F.linear(target_x, target_weight).softmax(-1),
        reduction=reduction,
    ).to(dtype)
    do = torch.randn_like(ref).to(device)
    ref.backward(do)
    ref_dx, x.grad = x.grad.clone(), None
    ref_dw, x_weight.grad = x_weight.grad.clone(), None

    tri = FusedKLDivLoss(
        reduction=reduction,
        accumulate_grad_in_fp32=accumulate_grad_in_fp32,
    )(x, target_x, x_weight, target_weight).to(dtype=dtype)
    tri.backward(do)
    tri_dx, x.grad = x.grad.clone(), None
    tri_dw, x_weight.grad = x_weight.grad.clone(), None

    assert_close("  o", ref, tri, 1e-2)
    assert_close(" dx", ref_dx, tri_dx, 1e-2)
    assert_close(" dw", ref_dw, tri_dw, 1e-2)


@pytest.mark.parametrize('n', [1, 13])
@pytest.mark.parametrize(
    ('x_grad', 'weight_grad', 'context'),
    [(True, False, torch.enable_grad), (False, True, torch.enable_grad), (False, False, torch.enable_grad),
     (True, True, torch.no_grad), (True, True, torch.inference_mode)],
    ids=['input', 'weight', 'frozen', 'no_grad', 'inference'],
)
@pytest.mark.skipif(device_platform == 'intel', reason='Intel Triton Failure')
def test_fused_grad_requirements(n, x_grad, weight_grad, context):
    torch.manual_seed(42)
    x = torch.randn(n, 64, device=device)[:, ::2].requires_grad_(x_grad)
    weight = torch.randn(128, 64, device=device)[:, ::2].requires_grad_(weight_grad)
    target_x, target_weight = torch.randn_like(x), torch.randn_like(weight)
    ref = F.kl_div(
        F.linear(x, weight).log_softmax(-1),
        F.linear(target_x, target_weight).softmax(-1),
        reduction='batchmean',
    )
    with context():
        tri = FusedKLDivLoss()(x, target_x, weight, target_weight)
    assert_close('loss', ref, tri, 1e-2)
    assert tri.requires_grad == (context is torch.enable_grad and (x_grad or weight_grad))
    if not tri.requires_grad:
        return

    dx, dw = tri.grad_fn.saved_tensors
    assert (dx is not None) == x_grad
    assert (dw is not None) == weight_grad
    do = torch.randn_like(ref)
    ref.backward(do)
    ref_dx, ref_dw = x.grad, weight.grad
    x.grad = weight.grad = None
    tri.backward(do)
    for name, expected, actual in [('dx', ref_dx, x.grad), ('dw', ref_dw, weight.grad)]:
        if expected is None:
            assert actual is None
        else:
            assert_close(name, expected, actual, 1e-2)


def test_fused_rejects_trainable_teacher():
    torch.manual_seed(42)
    x = torch.randn(2, 4)
    weight = torch.randn(8, 4)
    target_x = torch.randn(2, 4, requires_grad=True)
    target_weight = torch.randn(8, 4)

    with pytest.raises(RuntimeError, match="frozen teacher"):
        FusedKLDivLoss()(x, target_x, weight, target_weight)

    target_x = target_x.detach()
    target_weight = target_weight.requires_grad_()
    with pytest.raises(RuntimeError, match="frozen teacher"):
        FusedKLDivLoss()(x, target_x, weight, target_weight)


@pytest.mark.parametrize(('N', 'H', 'V'), [(4096, 128, 32000), (4096, 128, 65536)])
@pytest.mark.parametrize('accumulate_grad_in_fp32', [True, False])
@pytest.mark.skipif(device_platform == 'intel', reason='Intel Triton Failure')
def test_fused_fp16_large_batch_no_grad_underflow(N: int, H: int, V: int, accumulate_grad_in_fp32: bool):
    """Realistic fp16 batch sizes must not underflow per-logit gradients to zero before GEMM."""
    torch.manual_seed(42)
    x = (torch.randn(N, H, device=device, dtype=torch.float16) * 0.25).detach().requires_grad_(True)
    tx = (torch.randn(N, H, device=device, dtype=torch.float16) * 0.25).detach()
    w = (torch.randn(V, H, device=device, dtype=torch.float16) * 0.05).detach().requires_grad_(True)
    tw = (torch.randn(V, H, device=device, dtype=torch.float16) * 0.05).detach()
    do = torch.tensor(1024.0, device=device, dtype=torch.float32)

    loss = FusedKLDivLoss(reduction='batchmean', accumulate_grad_in_fp32=accumulate_grad_in_fp32)(x, tx, w, tw)
    loss.backward(do)
    tri_dx, tri_dw = x.grad[:256].detach().float(), w.grad.detach().float()

    ref_loss = 0.0
    ref_dx = None
    ref_dw = torch.zeros(V, H, device=device, dtype=torch.float32)
    for start in range(0, N, 512):
        end = min(start + 512, N)
        xr = x[start:end].detach().float().requires_grad_(True)
        wr = w.detach().float().requires_grad_(True)
        chunk_loss = (
            F.kl_div(
                F.linear(xr, wr).log_softmax(-1),
                F.linear(tx[start:end].float(), tw.float()).log_softmax(-1),
                reduction='sum',
                log_target=True,
            )
            / N
        )
        ref_loss += chunk_loss.item()
        chunk_loss.backward(do)
        if start == 0:
            ref_dx = xr.grad[:256].detach()
        ref_dw += wr.grad.detach()

    tol = 1e-2 if accumulate_grad_in_fp32 else 5e-2
    assert_close('loss', torch.tensor(ref_loss, device=device), loss.detach().float(), 1e-3)
    assert_close('dx', ref_dx, tri_dx, 1e-2)
    assert_close('dw', ref_dw, tri_dw, tol)


@pytest.mark.skipif(device_platform == 'intel', reason='Intel Triton Failure')
def test_fused_direct_fwd_bwd_compat():
    """Direct calls to `fused_kl_div_fwd` / `fused_kl_div_bwd` preserve their scaled-gradient contract."""
    from fla.modules.fused_kl_div.ops import fused_kl_div_bwd, fused_kl_div_fwd

    torch.manual_seed(42)
    N, H, V = 1024, 64, 8192
    x = torch.randn(N, H, device=device, dtype=torch.float16) * 0.5
    tx = torch.randn(N, H, device=device, dtype=torch.float16) * 0.5
    w = torch.randn(V, H, device=device, dtype=torch.float16) * 0.2
    tw = torch.randn(V, H, device=device, dtype=torch.float16) * 0.2

    loss, dx, dw = fused_kl_div_fwd(x, tx, w, tw, reduction='batchmean')
    assert dx.dtype == x.dtype
    assert dw.dtype == w.dtype
    do = torch.tensor(100.0, device=device, dtype=torch.float32)
    dx_bwd, dw_bwd = fused_kl_div_bwd(do, dx.clone(), dw.clone())

    xr = x.float().requires_grad_(True)
    wr = w.float().requires_grad_(True)
    ref_loss = F.kl_div(
        F.linear(xr, wr).log_softmax(-1),
        F.linear(tx.float(), tw.float()).log_softmax(-1),
        reduction='batchmean',
        log_target=True,
    )
    ref_loss.backward(do)
    assert_close('loss', ref_loss, loss.float(), 1e-3, err_atol=0.0)
    assert_close('dx', xr.grad, dx_bwd.float(), 2e-2, err_atol=0.0)
    assert_close('dw', wr.grad, dw_bwd.float(), 2e-2, err_atol=0.0)


@pytest.mark.parametrize('case', ['leading_neg_inf', 'masked_token'])
@pytest.mark.skipif(device_platform == 'intel', reason='Intel Triton Failure')
def test_kl_div_kernel_neg_inf(case: str):
    """Leading -inf vocab blocks and jointly masked -inf tokens must not produce NaN."""
    from fla.modules.fused_kl_div.ops import kl_div_kernel

    torch.manual_seed(42)
    N = 2
    if case == 'leading_neg_inf':
        V, BV = 2048, 1024
        s = torch.randn(N, V, device=device, dtype=torch.float32)
        t = torch.randn(N, V, device=device, dtype=torch.float32)
        s[:, :BV] = float('-inf')
        t[:, :BV] = float('-inf')
        ref = F.kl_div(s[:, BV:].log_softmax(-1), t[:, BV:].log_softmax(-1), reduction='batchmean', log_target=True)
    else:
        V, BV = 256, 256
        s = torch.randn(N, V, device=device, dtype=torch.float32)
        t = torch.randn(N, V, device=device, dtype=torch.float32)
        s[:, 0] = float('-inf')
        t[:, 0] = float('-inf')
        ref = F.kl_div(s[:, 1:].log_softmax(-1), t[:, 1:].log_softmax(-1), reduction='batchmean', log_target=True)

    loss = torch.empty(N, device=device, dtype=torch.float32)
    kl_div_kernel[(N,)](
        logits=s,
        target_logits=t,
        loss=loss,
        s_logits=s.stride(-2),
        s_loss=loss.stride(-1),
        reduction='batchmean',
        N=N,
        V=V,
        BV=BV,
        num_warps=4,
    )
    assert torch.isfinite(loss).all() and torch.isfinite(s).all()
    assert_close(case, ref, loss.sum(), 1e-5)


@pytest.mark.parametrize('accumulate_grad_in_fp32', [True, False])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float16])
@pytest.mark.skipif(device_platform == 'intel', reason='Intel Triton Failure')
def test_fused_retain_graph_repeated_backward(accumulate_grad_in_fp32: bool, dtype: torch.dtype):
    """Repeated backward passes with retain_graph=True must not mutate saved gradients in-place."""
    torch.manual_seed(42)
    N, H, V = 16, 128, 1024
    x = torch.randn(N, H, device=device, dtype=dtype, requires_grad=True)
    w = torch.randn(V, H, device=device, dtype=dtype, requires_grad=True)
    tx = torch.randn(N, H, device=device, dtype=dtype)
    tw = torch.randn(V, H, device=device, dtype=dtype)

    ref = F.kl_div(
        F.linear(x.float(), w.float()).log_softmax(-1),
        F.linear(tx.float(), tw.float()).log_softmax(-1),
        reduction='batchmean',
        log_target=True,
    )
    tri = FusedKLDivLoss(reduction='batchmean', accumulate_grad_in_fp32=accumulate_grad_in_fp32)(x, tx, w, tw)

    for scale in (0.0, 2.5, -1.25):
        do_tri = torch.full_like(tri, scale)
        do_ref = torch.full_like(ref, scale)
        ref_dx, ref_dw = torch.autograd.grad(ref, (x, w), grad_outputs=do_ref, retain_graph=True)
        tri_dx, tri_dw = torch.autograd.grad(tri, (x, w), grad_outputs=do_tri, retain_graph=True)
        assert_close('dx', ref_dx, tri_dx, 2e-2)
        assert_close('dw', ref_dw, tri_dw, 2e-2)


@pytest.mark.parametrize(
    ('accumulate_grad_in_fp32', 'dtype', 'x_grad', 'w_grad'),
    [
        pytest.param(True, torch.bfloat16, True, True, id='bf16-fp32_acc-both'),
        pytest.param(False, torch.float16, True, True, id='fp16-native_acc-both'),
        pytest.param(True, torch.float32, False, True, id='fp32-weight_only'),
        pytest.param(True, torch.bfloat16, True, False, id='bf16-input_only'),
    ],
)
@pytest.mark.skipif(device_platform == 'intel', reason='Intel Triton Failure')
def test_fused_empty_batch(
    accumulate_grad_in_fp32: bool,
    dtype: torch.dtype,
    x_grad: bool,
    w_grad: bool,
):
    """Empty batches (N == 0) must return finite zero loss and zero-initialized gradients."""
    from fla.modules.fused_kl_div.ops import fused_kl_div_bwd, fused_kl_div_fwd

    torch.manual_seed(42)
    H, V = 64, 128
    x = torch.empty(0, H, device=device, dtype=dtype, requires_grad=x_grad)
    tx = torch.empty(0, H, device=device, dtype=dtype)
    w = torch.randn(V, H, device=device, dtype=dtype, requires_grad=w_grad)
    tw = torch.randn(V, H, device=device, dtype=dtype)

    loss = FusedKLDivLoss(reduction='batchmean', accumulate_grad_in_fp32=accumulate_grad_in_fp32)(x, tx, w, tw)
    assert loss.shape == ()
    assert loss.dtype == torch.float32
    assert torch.isfinite(loss)
    assert loss.item() == 0.0

    do = torch.tensor(2.5, device=device, dtype=torch.float32)
    loss.backward(do)
    if x_grad:
        assert x.grad is not None
        assert x.grad.shape == (0, H)
        assert x.grad.dtype == dtype
    else:
        assert x.grad is None
    if w_grad:
        assert w.grad is not None
        assert w.grad.shape == (V, H)
        assert w.grad.dtype == dtype
        assert torch.isfinite(w.grad).all()
        assert torch.count_nonzero(w.grad).item() == 0
    else:
        assert w.grad is None

    # also verify direct fwd/bwd with unit upstream grad (exercises INPLACE=True early exit)
    if x_grad and w_grad:
        direct_loss, direct_dx, direct_dw = fused_kl_div_fwd(
            x=x.detach(),
            target_x=tx,
            weight=w.detach(),
            target_weight=tw,
            reduction='batchmean',
            accumulate_grad_in_fp32=accumulate_grad_in_fp32,
        )
        assert direct_loss.shape == () and direct_loss.item() == 0.0
        assert direct_dx.shape == (0, H) and direct_dx.dtype == dtype
        assert direct_dw.shape == (V, H) and direct_dw.dtype == dtype
        assert torch.isfinite(direct_dw).all() and torch.count_nonzero(direct_dw).item() == 0
        bwd_dx, bwd_dw = fused_kl_div_bwd(
            do=torch.tensor(1.0, device=device, dtype=torch.float32),
            dx=direct_dx,
            dw=direct_dw,
        )
        assert bwd_dx.shape == (0, H)
        assert torch.isfinite(bwd_dw).all() and torch.count_nonzero(bwd_dw).item() == 0
