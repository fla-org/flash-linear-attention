# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch
import torch.nn.functional as F

from fla.ops.slstm import fused_recurrent_slstm, naive_recurrent_slstm
from fla.utils import assert_close, device


def make_inputs(B, T, H, D, dtype, use_h0, scale=1.0):
    torch.manual_seed(42)
    x = (torch.randn(B, T, 4, H, D, dtype=dtype, device=device) * scale).detach().requires_grad_()
    recurrent_weight = (torch.randn(H, 4, D, D, dtype=dtype, device=device) / D ** 0.5).detach().requires_grad_()
    h0 = None
    if use_h0:
        h0 = (
            torch.randn(B, H, D, device=device).tanh(),
            torch.randn(B, H, D, device=device),
            torch.rand(B, H, D, device=device) + 0.5,
            torch.randn(B, H, D, device=device),
        )
        h0 = tuple(s.requires_grad_() for s in h0[:3]) + (h0[3],)
    return x, recurrent_weight, h0


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'use_h0', 'output_final_state', 'dtype'),
    [
        pytest.param(1, 1, 1, 16, False, True, torch.float, id='B1-T1-H1-D16-h0False-ofsTrue-fp32', marks=pytest.mark.smoke),
        pytest.param(2, 63, 2, 32, True, True, torch.float, id='B2-T63-H2-D32-h0True-ofsTrue-fp32', marks=pytest.mark.smoke),
        pytest.param(2, 50, 2, 25, True, False, torch.float, id='B2-T50-H2-D25-h0True-ofsFalse-fp32'),
        pytest.param(2, 100, 4, 24, True, True, torch.float, id='B2-T100-H4-D24-h0True-ofsTrue-fp32'),
        pytest.param(3, 50, 2, 64, False, False, torch.float, id='B3-T50-H2-D64-h0False-ofsFalse-fp32'),
        pytest.param(2, 256, 4, 64, True, True, torch.bfloat16, id='B2-T256-H4-D64-h0True-ofsTrue-bf16'),
    ],
)
def test_fused_recurrent(B, T, H, D, use_h0, output_final_state, dtype):
    x, recurrent_weight, h0 = make_inputs(B, T, H, D, dtype, use_h0)
    dy = torch.randn(B, T, H, D, dtype=dtype, device=device)
    leaves = [x, recurrent_weight] + (list(h0[:3]) if use_h0 else [])

    def run(fn):
        y, ht = fn(x, recurrent_weight, initial_state=h0, output_final_state=output_final_state)
        (y * dy).sum().backward()
        grads = [t.grad for t in leaves]
        for t in leaves:
            t.grad = None
        return y, ht, grads

    ref, ref_ht, ref_grads = run(naive_recurrent_slstm)
    tri, tri_ht, tri_grads = run(fused_recurrent_slstm)
    tol = 1e-4 if dtype == torch.float else 0.01
    assert_close('y', ref, tri, tol)
    if output_final_state:
        for name, r, t in zip('hcnm', ref_ht, tri_ht):
            assert_close(f'h{name}', r, t, tol)
    else:
        assert tri_ht is None
    for name, r, t in zip(['dx', 'd_recurrent_weight', 'dh0', 'dc0', 'dn0'], ref_grads, tri_grads):
        assert_close(name, r, t, tol)


def test_saturated_gates():
    x, recurrent_weight, h0 = make_inputs(2, 48, 2, 19, torch.float, True, scale=10.0)
    dy = torch.randn(2, 48, 2, 19, device=device)
    leaves = [x, recurrent_weight] + list(h0[:3])

    def run(fn):
        y, ht = fn(x, recurrent_weight, initial_state=h0, output_final_state=True)
        (y * dy).sum().backward()
        grads = [t.grad for t in leaves]
        for t in leaves:
            t.grad = None
        return y, ht, grads

    ref, ref_ht, ref_grads = run(naive_recurrent_slstm)
    tri, tri_ht, tri_grads = run(fused_recurrent_slstm)
    assert_close('y', ref, tri, 1e-4)
    for name, r, t in zip('hcnm', ref_ht, tri_ht):
        assert_close(f'h{name}', r, t, 1e-4)
    for name, r, t in zip(['dx', 'd_recurrent_weight', 'dh0', 'dc0', 'dn0'], ref_grads, tri_grads):
        assert_close(name, r, t, 1e-4)


@pytest.mark.parametrize(
    ('cu_seqlens', 'H', 'D', 'use_h0', 'dtype'),
    [
        pytest.param([0, 1, 17, 40, 65], 2, 25, True, torch.float, id='varlen-h0True-D25-fp32', marks=pytest.mark.smoke),
        pytest.param([0, 5, 5, 10], 2, 25, True, torch.float, id='varlen-empty-h0True-D25-fp32'),
        pytest.param([0, 1, 12, 13, 45], 2, 32, False, torch.float, id='varlen-h0False-D32-fp32'),
        pytest.param([0, 1, 32, 64, 128], 2, 32, True, torch.bfloat16, id='varlen-h0True-D32-bf16'),
    ],
)
def test_fused_recurrent_varlen(cu_seqlens, H, D, use_h0, dtype):
    N, T = len(cu_seqlens) - 1, cu_seqlens[-1]
    _, recurrent_weight, h0 = make_inputs(N, 1, H, D, dtype, use_h0)
    x = torch.randn(1, T, 4, H, D, dtype=dtype, device=device, requires_grad=True)
    dy = torch.randn(1, T, H, D, dtype=dtype, device=device)
    cu = torch.tensor(cu_seqlens, dtype=torch.long, device=device)
    leaves = [x, recurrent_weight] + (list(h0[:3]) if use_h0 else [])

    def run(fn, **kwargs):
        y, ht = fn(x, recurrent_weight, initial_state=h0, output_final_state=True, **kwargs)
        (y * dy).sum().backward()
        grads = [t.grad for t in leaves]
        for t in leaves:
            t.grad = None
        return y, ht, grads

    def run_independent():
        ys, hts = [], []
        for i, (bos, eos) in enumerate(zip(cu_seqlens[:-1], cu_seqlens[1:])):
            h0_i = tuple(s[i:i + 1] for s in h0) if use_h0 else None
            y_i, ht_i = naive_recurrent_slstm(x[:, bos:eos], recurrent_weight, initial_state=h0_i, output_final_state=True)
            ys.append(y_i)
            hts.append(ht_i)
        y = torch.cat(ys, dim=1)
        ht = tuple(torch.cat(s, dim=0) for s in zip(*hts))
        (y * dy).sum().backward()
        grads = [t.grad for t in leaves]
        for t in leaves:
            t.grad = None
        return y, ht, grads

    ref, ref_ht, ref_grads = run_independent()
    naive_var, naive_var_ht, naive_var_grads = run(naive_recurrent_slstm, cu_seqlens=cu)
    tri, tri_ht, tri_grads = run(fused_recurrent_slstm, cu_seqlens=cu)
    tol = 1e-4 if dtype == torch.float else 0.01
    assert_close('naive_var_y', ref, naive_var, 1e-6)
    for name, r, nv in zip('hcnm', ref_ht, naive_var_ht):
        assert_close(f'naive_var_h{name}', r, nv, 1e-6)
    for name, r, nv in zip(['dx', 'd_recurrent_weight', 'dh0', 'dc0', 'dn0'], ref_grads, naive_var_grads):
        assert_close(f'naive_var_{name}', r, nv, 1e-6)

    assert_close('y', ref, tri, tol)
    for name, r, t in zip('hcnm', ref_ht, tri_ht):
        assert_close(f'h{name}', r, t, tol)
    for name, r, t in zip(['dx', 'd_recurrent_weight', 'dh0', 'dc0', 'dn0'], ref_grads, tri_grads):
        assert_close(name, r, t, tol)


def test_state_passing():
    x, recurrent_weight, _ = make_inputs(2, 80, 2, 32, torch.float, False)
    with torch.no_grad():
        ref, ref_ht = fused_recurrent_slstm(x, recurrent_weight, output_final_state=True)
        y1, h1 = fused_recurrent_slstm(x[:, :33], recurrent_weight, output_final_state=True)
        y2, h2 = fused_recurrent_slstm(x[:, 33:], recurrent_weight, initial_state=h1, output_final_state=True)
    assert_close('y', ref, torch.cat([y1, y2], 1), 1e-5)
    for name, r, t in zip('hcnm', ref_ht, h2):
        assert_close(f'h{name}', r, t, 1e-5)


def test_input_validation():
    x, rw, h0 = make_inputs(2, 8, 2, 16, torch.float, True)
    with pytest.raises(ValueError, match='shape'):
        fused_recurrent_slstm(x[:, :, :3], rw)
    with pytest.raises(ValueError, match='recurrent_weight'):
        fused_recurrent_slstm(x, rw[:, :, :8, :8])
    with pytest.raises(ValueError, match='4-tuple'):
        fused_recurrent_slstm(x, rw, initial_state=h0[:3])
    with pytest.raises(ValueError, match='torch.Tensor'):
        fused_recurrent_slstm(x, rw, initial_state=(None, h0[1], h0[2], h0[3]))
    with pytest.raises(ValueError, match='initial_state'):
        fused_recurrent_slstm(x, rw, initial_state=tuple(s[:1] for s in h0))
    cu = torch.tensor([0, 4, 8], dtype=torch.long, device=device)
    with pytest.raises(ValueError, match='batch size'):
        fused_recurrent_slstm(x, rw, cu_seqlens=cu)
    with pytest.raises(ValueError, match='initial_state'):
        fused_recurrent_slstm(x[:1], rw, initial_state=tuple(s[:1] for s in h0), cu_seqlens=cu)


def official_slstm(x, recurrent_weight):
    """The vanilla sLSTM loop of the xLSTM reference code, with its [H, 4 * D, D] recurrent kernel."""
    B, T, _, H, D = x.shape
    R_official = recurrent_weight.permute(0, 1, 3, 2).reshape(H, 4 * D, D)
    y, c, n, m = (x.new_zeros(B, H * D) for _ in range(4))
    ys = []
    for t in range(T):
        Ry = y.view(B, H, 1, D).matmul(R_official.transpose(1, 2).view(1, H, D, 4 * D))
        Ry = Ry.view(B, H, 4, D).transpose(1, 2).reshape(B, -1)
        iraw, fraw, zraw, oraw = (x[:, t].reshape(B, -1) + Ry).view(B, 4, -1).unbind(1)
        logfplusm = m + F.logsigmoid(fraw)
        mnew = iraw if torch.all(n == 0.0) else torch.max(iraw, logfplusm)
        igate = torch.minimum(torch.exp(iraw - mnew), torch.ones_like(iraw))
        fgate = torch.minimum(torch.exp(logfplusm - mnew), torch.ones_like(iraw))
        c = fgate * c + igate * torch.tanh(zraw)
        n = fgate * n + igate
        m = mnew
        y = torch.sigmoid(oraw) * c / n
        ys.append(y.view(B, H, D))
    return torch.stack(ys, 1)


def test_official_reference():
    x, recurrent_weight, _ = make_inputs(2, 40, 2, 16, torch.float, False)
    with torch.no_grad():
        assert_close('y', official_slstm(x, recurrent_weight), fused_recurrent_slstm(x, recurrent_weight)[0], 1e-5)


def test_saturated_gate_grads():
    torch.manual_seed(42)
    B, T, H, D = 2, 4, 2, 16
    x = torch.randn(B, T, 4, H, D, device=device, dtype=torch.float32)
    with torch.no_grad():
        x[:, :, 1].add_(18.0)
        x[:, :, 3].add_(18.0)
    x.requires_grad_()
    recurrent_weight = (torch.randn(H, 4, D, D, device=device, dtype=torch.float32) / D ** 0.5).requires_grad_()
    dy = torch.randn(B, T, H, D, device=device, dtype=torch.float32)

    y = fused_recurrent_slstm(x, recurrent_weight)[0]
    y.backward(dy)

    # NPU fp64 sigmoid/tanh evaluate in fp32 internally, so compute the reference on CPU.
    ref_x = x.detach().cpu().double().requires_grad_()
    ref_rw = recurrent_weight.detach().cpu().double().requires_grad_()
    ref_dx, ref_drw = torch.autograd.grad(official_slstm(ref_x, ref_rw), (ref_x, ref_rw), dy.cpu().double())

    assert (x.grad[:, :, 3] != 0).all()
    assert (x.grad[:, 1:, 1] != 0).all()
    torch.testing.assert_close(x.grad[:, :, 3], ref_dx[:, :, 3].float().to(device), rtol=1e-4, atol=0)
    torch.testing.assert_close(x.grad[:, 1:, 1], ref_dx[:, 1:, 1].float().to(device), rtol=1e-4, atol=0)
    assert_close('d_recurrent_weight', ref_drw.to(device), recurrent_weight.grad, 1e-4)


@pytest.mark.parametrize(
    ('cu_seqlens', 'H', 'D', 'dtype'),
    [
        pytest.param(None, 2, 16, torch.float32, id='dense-H2-D16-fp32'),
        pytest.param(None, 2, 16, torch.bfloat16, id='dense-H2-D16-bf16'),
        pytest.param([0, 0, 2, 5], 2, 16, torch.float32, id='varlen-empty-prefix-H2-D16-fp32'),
    ],
)
def test_negative_input_gate_without_initial_state(cu_seqlens, H, D, dtype):
    torch.manual_seed(42)
    if cu_seqlens is None:
        B, T = 1, 2
        cu = None
        starts = [0]
    else:
        B, T = 1, cu_seqlens[-1]
        cu = torch.tensor(cu_seqlens, dtype=torch.long, device=device)
        starts = cu_seqlens[:-1]

    x = torch.zeros(B, T, 4, H, D, dtype=dtype, device=device)
    for start in starts:
        if start < T:
            x[:, start, 0] = -105.0
            x[:, start, 2] = 1.0
            x[:, start, 3] = 1.0
    recurrent_weight = torch.zeros(H, 4, D, D, dtype=dtype, device=device)
    dy = torch.randn(B, T, H, D, dtype=dtype, device=device)

    # compare both naive and fused implementations against the fp64 official reference
    ref_x = x.detach().cpu().double().requires_grad_(True)
    ref_rw = recurrent_weight.detach().cpu().double().requires_grad_(True)
    ref_ys = []
    for bos, eos in ([(0, T)] if cu_seqlens is None else list(zip(cu_seqlens[:-1], cu_seqlens[1:], strict=True))):
        if bos == eos:
            continue
        y_seg = official_slstm(ref_x[:, bos:eos], ref_rw)
        ref_ys.append((bos, eos, y_seg))
    ref_y = torch.cat([seg for _, _, seg in ref_ys], dim=1)
    ref_dx, ref_drw = torch.autograd.grad(ref_y, (ref_x, ref_rw), dy.cpu().double())

    for fn in (naive_recurrent_slstm, fused_recurrent_slstm):
        xi = x.clone().requires_grad_(True)
        rwi = recurrent_weight.clone().requires_grad_(True)
        y, ht = fn(xi, rwi, initial_state=None, output_final_state=True, cu_seqlens=cu)
        y.backward(dy)

        tol = 1e-4 if dtype == torch.float32 else 0.01
        assert torch.isfinite(y).all()
        assert torch.isfinite(xi.grad).all()
        assert torch.isfinite(rwi.grad).all()
        for s in ht[:3]:
            assert torch.isfinite(s).all()
        assert not torch.isnan(ht[3]).any()
        assert_close(f'{fn.__name__}_y', ref_y.to(dtype).to(device), y, tol)
        assert_close(f'{fn.__name__}_dx', ref_dx.to(dtype).to(device), xi.grad, tol)
        assert_close(f'{fn.__name__}_drw', ref_drw.to(dtype).to(device), rwi.grad, tol)

    # verify empty-sequence final state passes cleanly into a subsequent step
    if cu_seqlens is not None:
        cu_empty = torch.tensor([0, 0, 0, 2], dtype=torch.long, device=device)
        _, h_empty = fused_recurrent_slstm(x[:, :2], recurrent_weight, output_final_state=True, cu_seqlens=cu_empty)
        h_empty_0 = tuple(s[:1].clone() for s in h_empty)
        x_single = torch.zeros(1, 2, 4, H, D, dtype=dtype, device=device)
        x_single[:, 0, 0] = -105.0
        x_single[:, 0, 2] = 1.0
        x_single[:, 0, 3] = 1.0
        y_cont, _ = fused_recurrent_slstm(x_single, recurrent_weight, initial_state=h_empty_0, output_final_state=True)
        y_single_ref = official_slstm(x_single.cpu().double(), recurrent_weight.cpu().double()).to(dtype).to(device)
        assert torch.isfinite(y_cont).all()
        assert_close('empty_prefix_cont_y', y_single_ref, y_cont, 1e-4)
