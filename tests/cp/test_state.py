# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Check CP state summaries against FP64 recurrences."""

from types import SimpleNamespace

import pytest
import torch
import triton

from fla.ops.cp.chunk_bwd import chunk_cp_bwd_dh
from fla.ops.cp.chunk_fwd import chunk_cp_fwd_h
from fla.utils import IS_NPU, IS_TF32_SUPPORTED, assert_close, device

pytestmark = pytest.mark.skipif(not (IS_TF32_SUPPORTED or IS_NPU), reason="requires NVIDIA Ampere or newer, or Ascend")


def _summary_reference(q, k, w, u, v, do, dv, g, gk, bg, scale, bos, T, BT):
    """Return FP64 [h_local | M] and [dh_local | dM] on the host, rounding operands to bf16 where the kernels do."""
    H, K = k.shape[2:]
    HV, V = u.shape[2:]

    def rows(x, head, start, end):
        return x[0, bos + start:bos + end, head].cpu().double()

    def bf16(x):
        return x.to(torch.bfloat16).double()

    hm, dhm = (torch.empty(HV, K, V + K, dtype=torch.float64) for _ in range(2))
    chunks = [(start, min(start + BT, T)) for start in range(0, T, BT)]
    for i_h in range(HV):
        i_k = i_h // (HV // H)
        i_w = i_k if bg is not None else i_h
        h, m = torch.zeros(K, V, dtype=torch.float64), torch.eye(K, dtype=torch.float64)
        dh, dm = torch.zeros_like(h), torch.eye(K, dtype=torch.float64)
        decays = {}
        for start, end in chunks:
            factor = torch.ones(end - start, dtype=torch.float64)
            diag = torch.ones(K, dtype=torch.float64)
            if g is not None:
                g_c = rows(g, i_h, start, end)
                factor, diag = torch.exp2(g_c[-1] - g_c), torch.exp2(g_c[-1]).expand(K)
            elif gk is not None:
                diag = torch.exp2(rows(gk, i_h, start, end)[-1])
            decays[start] = (factor, diag)
            k_c, w_c, u_c = rows(k, i_k, start, end), rows(w, i_w, start, end), rows(u, i_h, start, end)
            if bg is None:
                h = diag[:, None] * h + k_c.T @ bf16((u_c - w_c @ bf16(h)) * factor[:, None])
                m = (torch.diag(diag) - (k_c * factor[:, None]).T @ w_c) @ m
            else:
                bg_c = rows(bg, i_k, start, end)
                v_new = bf16((w_c @ bf16(h) + u_c) * factor[:, None])
                h = diag[:, None] * h + k_c.T @ rows(v, i_h, start, end) + bg_c.T @ v_new
                m = (torch.diag(diag) + (bg_c * factor[:, None]).T @ w_c) @ m
        for start, end in reversed(chunks):
            factor, diag = decays[start]
            # the backward summary reads bg in place of k for DPLR
            q_c, k_c, w_c = rows(q, i_k, start, end), rows(k if bg is None else bg, i_k, start, end), rows(w, i_w, start, end)
            if g is not None:
                q_c = q_c * torch.exp2(rows(g, i_h, start, end))[:, None]
            dv_c = (k_c @ bf16(dh)) * factor[:, None] + rows(dv, i_h, start, end)
            local, update = q_c.T @ rows(do, i_h, start, end), w_c.T @ bf16(dv_c)
            if bg is None:
                dh = diag[:, None] * dh + local * scale - update
                dm = (torch.diag(diag) - w_c.T @ (k_c * factor[:, None])) @ dm
            else:
                dh = diag[:, None] * dh + local + update
                dm = (torch.diag(diag) + w_c.T @ (k_c * factor[:, None])) @ dm
        hm[i_h], dhm[i_h] = torch.cat((h, m), dim=-1), torch.cat((dh, dm), dim=-1)
    return hm, dhm


@pytest.mark.parametrize(
    ('T', 'H', 'HV', 'K', 'V', 'gate', 'use_bg'),
    [
        pytest.param(*p, id='T{}-H{}-HV{}-K{}-V{}-{}-{}'.format(*p[:6], 'dplr' if p[6] else 'delta'))
        for p in [
            # four full 64-row strips with the KDA vector gate
            (300, 2, 2, 256, 128, 'vector', False),
            # three strips with the GDN scalar gate and grouped value heads
            (200, 1, 2, 192, 64, 'scalar', False),
            # DPLR with a partial fourth strip and a partial value block
            (150, 2, 2, 200, 80, 'vector', True),
            # two ungated strips ending in a one-token chunk
            (129, 2, 2, 128, 128, None, False),
            # narrow states keep the [K, K] chunk transform
            (100, 2, 4, 64, 64, 'vector', False),
        ]
    ],
)
def test_chunk_summary(T: int, H: int, HV: int, K: int, V: int, gate: str | None, use_bg: bool):
    """Forward and backward summaries match FP64 recurrences across state widths, gates, and DPLR."""
    torch.manual_seed(42)
    BT, bos = 64, 37
    # the prefix gives the summarized sequence a nonzero varlen offset
    q, k = (torch.randn(1, bos + T, H, K, device=device, dtype=torch.bfloat16) * 0.05 for _ in range(2))
    w = torch.randn(1, bos + T, H if use_bg else HV, K, device=device, dtype=torch.bfloat16) * 0.05
    bg = torch.randn_like(k) * 0.05 if use_bg else None
    u, v, do, dv = (torch.randn(1, bos + T, HV, V, device=device, dtype=torch.bfloat16) for _ in range(4))
    # chunk-local cumulative log2 decays, aligned with the chunks of the offset sequence
    NT = triton.cdiv(T, BT)
    decay = torch.zeros(1, NT * BT, HV, K if gate == 'vector' else 1, device=device)
    decay[:, :T] = -0.05 * torch.rand(1, T, HV, decay.shape[-1], device=device)
    decay = decay.view(1, NT, BT, HV, -1).cumsum(2).view(1, NT * BT, HV, -1)[:, :T]
    gates = torch.zeros(1, bos + T, HV, decay.shape[-1], device=device)
    gates[:, bos:] = decay
    g = gates[..., 0] if gate == 'scalar' else None
    gk = gates if gate == 'vector' else None
    cu_seqlens = torch.tensor([bos, bos + T], device=device, dtype=torch.long)
    scale = K ** -0.5

    # NaN-filled outputs expose any summary element the kernels leave unwritten
    hm = torch.full((HV, K, V + K), float('nan'), device=device)
    dhm = torch.full_like(hm, float('nan'))
    chunk_cp_fwd_h(k=k, w=w, u=u, hm=hm, g=g, gk=gk, bg=bg, v=v if use_bg else None, cu_seqlens=cu_seqlens, chunk_size=BT)
    chunk_cp_bwd_dh(
        q=q,
        k=k,
        w=w,
        do=do,
        dv=dv,
        dhm=dhm,
        g=g,
        gk=gk,
        bg=bg,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_size=BT,
    )
    ref_hm, ref_dhm = _summary_reference(
        q=q,
        k=k,
        w=w,
        u=u,
        v=v,
        do=do,
        dv=dv,
        g=g,
        gk=gk,
        bg=bg,
        scale=scale,
        bos=bos,
        T=T,
        BT=BT,
    )

    hm, dhm = hm.cpu(), dhm.cpu()
    assert hm.isfinite().all() and dhm.isfinite().all()
    assert_close('h', ref_hm[..., :V], hm[..., :V], 0.006)
    assert_close('M', ref_hm[..., V:], hm[..., V:], 1e-4)
    assert_close('dh', ref_dhm[..., :V], dhm[..., :V], 0.006)
    assert_close('dM', ref_dhm[..., V:], dhm[..., V:], 1e-4)


SUMMARY_CASES = [
    pytest.param(1, torch.float16, 'none', id='k1-fp16-none'),
    pytest.param(60, torch.bfloat16, 'scalar', id='k60-bf16-scalar'),
    pytest.param(63, torch.float16, 'dplr-vector', id='k63-fp16-dplr-vector'),
    pytest.param(64, torch.bfloat16, 'vector', id='k64-bf16-vector'),
    pytest.param(65, torch.bfloat16, 'vector', id='k65-bf16-vector'),
    pytest.param(80, torch.float16, 'none', id='k80-fp16-none'),
    pytest.param(100, torch.float16, 'dplr', id='k100-fp16-dplr'),
    pytest.param(112, torch.bfloat16, 'dplr-vector', id='k112-bf16-dplr-vector'),
    pytest.param(127, torch.float16, 'scalar', id='k127-fp16-scalar'),
    pytest.param(128, torch.bfloat16, 'vector', id='k128-bf16-vector'),
    pytest.param(129, torch.float16, 'vector', id='k129-fp16-vector'),
    pytest.param(160, torch.bfloat16, 'none', id='k160-bf16-none'),
    pytest.param(192, torch.float16, 'dplr-vector', id='k192-fp16-dplr-vector'),
    pytest.param(193, torch.bfloat16, 'scalar', id='k193-bf16-scalar'),
    pytest.param(255, torch.float16, 'vector', id='k255-fp16-vector'),
    pytest.param(256, torch.bfloat16, 'dplr', id='k256-bf16-dplr'),
]


def _check_chunk_summary(K, dtype, gate, launch, forward=False, chunk_size=32):
    """Compare a forward or backward affine summary with an independent CPU recurrence."""
    torch.manual_seed(42)
    T, H, V, BT = 96, 2, 80, chunk_size
    is_dplr = gate.startswith('dplr')
    HV = H if is_dplr else 2 * H
    q = torch.randn(1, T, H, K, device=device, dtype=dtype) * 0.1
    k = torch.randn_like(q) * 0.1
    w = torch.randn(1, T, HV, K, device=device, dtype=dtype) * 0.05
    do = torch.randn(1, T, HV, V, device=device, dtype=dtype) * 0.1
    dv = torch.randn_like(do) * 0.1
    g = -torch.rand(1, T, HV, device=device).cumsum(1) * 0.01 if gate == 'scalar' else None
    gk = -torch.rand(1, T, HV, K, device=device).cumsum(1) * 0.01 if gate in ('vector', 'dplr-vector') else None
    bg = torch.randn_like(k) * 0.1 if is_dplr else None
    cu = torch.tensor([7, 84], dtype=torch.long, device=device)
    actual = torch.empty(HV, K, V + K, dtype=torch.float32, device=device)
    scale = K ** -0.5
    launch(
        q=q,
        k=k,
        w=w,
        do=do,
        dv=dv,
        dhm=actual,
        g=g,
        gk=gk,
        bg=bg,
        scale=scale,
        cu_seqlens=cu,
        chunk_size=BT,
    )

    q, k = (tensor[0].cpu().float().repeat_interleave(HV // H, dim=1) for tensor in (q, k))
    bg = bg[0].cpu().float() if bg is not None else None
    w, do, dv = (tensor[0].cpu().float() for tensor in (w, do, dv))
    g = g[0].cpu() if g is not None else None
    gk = gk[0].cpu() if gk is not None else None
    response = torch.zeros(HV, K, V)
    transform = torch.eye(K).expand(HV, K, K).clone()
    chunks = range(7, 84, BT)
    for start in chunks if forward else reversed(chunks):
        end = min(start + BT, 84)
        qi, ki, wi, doi, dvi = (tensor[start:end].transpose(0, 1) for tensor in (q, k, w, do, dv))
        bgi = bg[start:end].transpose(0, 1) if bg is not None else None
        if is_dplr and not forward:
            ki = bgi
        diagonal = torch.ones(HV, K)
        if g is not None:
            qi = qi * g[start:end].T.exp2()[..., None]
            ki = ki * (g[end - 1] - g[start:end]).T.exp2()[..., None]
            diagonal *= g[end - 1].exp2()[:, None]
        elif gk is not None:
            diagonal = gk[end - 1].exp2()
        sign = 1 if is_dplr else -1
        if forward:
            transition_key = bgi if is_dplr else ki
            step = torch.diag_embed(diagonal) + sign * (transition_key.transpose(-1, -2) @ wi)
            local = ki.transpose(-1, -2) @ doi
            if is_dplr:
                local = ki.transpose(-1, -2) @ dvi + bgi.transpose(-1, -2) @ doi
        else:
            step = torch.diag_embed(diagonal) + sign * (wi.transpose(-1, -2) @ ki)
            local = qi.transpose(-1, -2) @ doi * (1 if is_dplr else scale) + sign * (wi.transpose(-1, -2) @ dvi)
        response = step @ response + local
        transform = step @ transform
    expected = torch.cat((response, transform), dim=-1)
    assert torch.isfinite(actual).all()
    assert torch.isfinite(expected).all()
    observed = actual.cpu()
    assert_close('partial-key dh', expected[..., :V], observed[..., :V], ratio=8e-3, strict=True)
    assert_close('partial-key M', expected[..., V:], observed[..., V:], ratio=8e-3, strict=True)


def _native_summary(monkeypatch, forward=False):
    """Return a launcher that exposes the local Ascend summary for CPU reference checks."""
    from fla.ops.cp.backends.triton_ascend import chunk_delta_h

    context = SimpleNamespace(group=object(), layout='contiguous', is_first_rank=forward, is_last_rank=not forward)
    monkeypatch.setattr(chunk_delta_h.dist, 'get_rank', lambda *args, **kwargs: 0)

    def launch(**kwargs):
        """Run Ascend preprocessing and expose its summary before any cross-rank merge."""
        target = kwargs.pop('dhm')

        def capture(summary, group):
            """Expose the local affine summary as a single-rank gather result for the CPU comparison."""
            target.copy_(summary)
            return summary.unsqueeze(0), None

        # compare the actual local kernel against the CPU recurrence before any cross-rank merge.
        monkeypatch.setattr(chunk_delta_h, 'all_gather_into_tensor', capture)
        if forward:
            kwargs.pop('q')
            kwargs.pop('scale')
            kwargs['u'] = kwargs.pop('do')
            value = kwargs.pop('dv')
            kwargs['v'] = value if kwargs['bg'] is not None else None
            chunk_delta_h.chunk_gated_delta_rule_fwd_h_pre_process_npu(**kwargs, context=context)
        else:
            chunk_delta_h.chunk_gated_delta_rule_bwd_dhu_pre_process_npu(**kwargs, context=context)
    return launch


@pytest.mark.skipif(not IS_NPU, reason="requires Ascend summary kernels")
@pytest.mark.parametrize(('K', 'dtype', 'gate'), SUMMARY_CASES)
def test_chunk_bwd_summary(monkeypatch, K, dtype, gate):
    """Compare the native Ascend backward state summary with a CPU recurrence before cross-rank merge."""
    launch = _native_summary(monkeypatch)
    for chunk_size in (32, 64):
        _check_chunk_summary(K, dtype, gate, launch, chunk_size=chunk_size)


@pytest.mark.skipif(not IS_NPU, reason="requires Ascend summary kernels")
@pytest.mark.parametrize(('K', 'dtype', 'gate'), SUMMARY_CASES)
def test_chunk_fwd_summary(monkeypatch, K, dtype, gate):
    """Compare the native Ascend forward state summary with a CPU recurrence before cross-rank merge."""
    launch = _native_summary(monkeypatch, forward=True)
    for chunk_size in (32, 64):
        _check_chunk_summary(K, dtype, gate, launch, forward=True, chunk_size=chunk_size)


@pytest.mark.skipif(not IS_NPU, reason="requires Ascend summary kernels")
@pytest.mark.parametrize(
    ('forward', 'gate'),
    [
        pytest.param(True, 'vector', id='forward-grouped-heads'),
        pytest.param(False, 'vector', id='backward-grouped-heads'),
        pytest.param(True, 'dplr-vector', id='forward-dplr-separate-values'),
    ],
)
def test_chunk_summary_row_padded(monkeypatch, forward, gate):
    """Keep independent physical strides on WY operands with the original logical dimensions."""
    from fla.ops.cp.backends.triton_ascend import chunk_delta_h

    launch = _native_summary(monkeypatch, forward=forward)
    launch_kernel = chunk_delta_h._launch_preprocess_kernel
    expected_operands = {}
    launches = 0

    def check_kernel(kernel, *, kernel_kwargs, **kwargs):
        """Verify that summary kernels reuse operand storage with each operand's own physical stride."""
        nonlocal launches
        for name, expected in expected_operands.items():
            actual = kernel_kwargs[name]
            assert actual.data_ptr() == expected.data_ptr(), f'{name} storage was copied'
            assert actual.shape == expected.shape, f'{name} logical shape changed'
            assert kernel_kwargs[f'{name.upper()}_HEAD_STRIDE'] == expected.stride(-2), name
        launches += 1
        return launch_kernel(kernel, kernel_kwargs=kernel_kwargs, **kwargs)

    monkeypatch.setattr(chunk_delta_h, '_launch_preprocess_kernel', check_kernel)

    def launch_padded(**kwargs):
        """Run summaries with distinct operand strides and NaN padding to catch invalid reads."""
        for name, padding in (('q', 60), ('k', 28), ('w', 92), ('do', 48)):
            x = kwargs[name]
            kwargs[name] = torch.nn.functional.pad(x, (0, padding), value=float('nan'))[..., :x.shape[-1]]
        expected_operands.update(k=kwargs['k'], w=kwargs['w'])
        if forward:
            expected_operands.update(u=kwargs['do'], v=kwargs['dv'] if kwargs['bg'] is not None else kwargs['do'])
        else:
            expected_operands.update(q=kwargs['q'])
        launch(**kwargs)

    _check_chunk_summary(100, torch.float16, gate, launch_padded, forward=forward)
    assert launches > 0
