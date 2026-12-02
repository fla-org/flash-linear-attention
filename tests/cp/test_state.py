# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Check CP state summaries against FP64 recurrences."""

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


@pytest.mark.parametrize(
    ('layout', 'gate', 'H', 'HV', 'K', 'V', 'use_bg'),
    [
        pytest.param('dense', 'scalar', 2, 4, 128, 80, False, id='dense-gdn-gva2'),
        pytest.param('dense', 'vector', 2, 2, 128, 128, False, id='dense-kda'),
        pytest.param('packed', 'scalar', 1, 3, 64, 64, False, id='packed-gdn-empty-window'),
        pytest.param('windows', 'vector', 2, 2, 128, 96, False, id='separate-kda-windows'),
        pytest.param('windows', 'vector', 1, 1, 128, 64, True, id='separate-dplr-windows'),
    ],
)
def test_chunk_bwd_multi_seqs(layout, gate, H, HV, K, V, use_bg):
    """Independent summaries preserve the existing single-window program, including empty windows."""
    torch.manual_seed(42)
    BT = 64
    if layout == 'dense':
        B, T = 2, 129
        windows = [(0, T), (T, 2 * T)]
        cu_seqlens = None
    else:
        B, T = 1, 400
        if layout == 'packed':
            offsets = [37, 102, 102, 231]
            windows = list(zip(offsets[:-1], offsets[1:]))
            cu_seqlens = torch.tensor(offsets, device=device, dtype=torch.long)
        else:
            windows = [(37, 100), (173, 303), (331, 396)]
            # a noncontiguous row stride must not change the start/end pairing
            pairs = torch.zeros(len(windows), 4, device=device, dtype=torch.long)
            pairs[:, :2] = torch.tensor(windows, device=device)
            cu_seqlens = pairs[:, :2]
    q, k = (torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16) * 0.05 for _ in range(2))
    w = torch.randn(B, T, H if use_bg else HV, K, device=device, dtype=torch.bfloat16) * 0.05
    do, dv = (torch.randn(B, T, HV, V, device=device, dtype=torch.bfloat16) for _ in range(2))
    bg = torch.randn_like(k) * 0.05 if use_bg else None
    gates = torch.zeros(1, B * T, HV, K if gate == 'vector' else 1, device=device)
    for bos, eos in windows:
        for start in range(bos, eos, BT):
            end = min(start + BT, eos)
            gates[:, start:end] = (-0.05 * torch.rand_like(gates[:, start:end])).cumsum(1)
    gates = gates.view(B, T, HV, -1)
    g, gk = (gates[..., 0], None) if gate == 'scalar' else (None, gates)
    scale = K ** -0.5
    tensors = dict(q=q, k=k, w=w, do=do, dv=dv, g=g, gk=gk, bg=bg)
    actual = torch.full((len(windows), HV, K, V + K), float('nan'), device=device)
    expected = torch.full_like(actual, float('nan'))
    with pytest.raises(ValueError, match='contiguous output'):
        chunk_cp_bwd_dh(
            **tensors,
            dhm=actual.new_empty(len(windows), HV, V + K, K).transpose(-1, -2),
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_size=BT,
            multi_seqs=True,
        )
    chunk_cp_bwd_dh(
        **tensors,
        dhm=actual,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_size=BT,
        multi_seqs=True,
    )
    for i, (bos, eos) in enumerate(windows):
        local = {name: value[i:i + 1] if value is not None else None for name, value in tensors.items()}
        window = None if layout == 'dense' else torch.tensor([bos, eos], device=device, dtype=torch.long)
        chunk_cp_bwd_dh(
            **(local if layout == 'dense' else tensors),
            dhm=expected[i],
            scale=scale,
            cu_seqlens=window,
            chunk_size=BT,
        )
        if bos == eos:
            assert (actual[i, ..., :V] == 0).all()
            identity = torch.eye(K, device=device).expand(HV, K, K)
            torch.testing.assert_close(actual[i, ..., V:], identity, rtol=0, atol=0)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    compact = actual.new_full((len(windows), HV, K, V), float('nan'))
    full_layout = torch.full_like(actual, float('nan'))
    for output in (compact, full_layout):
        chunk_cp_bwd_dh(
            **tensors,
            dhm=output,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_size=BT,
            multi_seqs=True,
            compute_m=False,
        )
        torch.testing.assert_close(output[..., :V], expected[..., :V], rtol=0, atol=0)
    assert torch.isnan(full_layout[..., V:]).all()


@pytest.mark.parametrize(
    ('gate', 'bos'),
    [
        pytest.param('scalar', 0, id='dense-gdn'),
        pytest.param('scalar', 37, id='packed-gdn'),
        pytest.param('vector', 0, id='dense-kda'),
        pytest.param('vector', 37, id='packed-kda'),
    ],
)
def test_chunk_bwd_state_only(gate, bos):
    """Skipping dM preserves dh_local and leaves unused output columns untouched."""
    torch.manual_seed(42)
    T, H, HV, K, V, BT = 129, 2, 4, 128, 128, 64
    q, k = (torch.randn(1, bos + T, H, K, device=device, dtype=torch.bfloat16) * 0.05 for _ in range(2))
    w = torch.randn(1, bos + T, HV, K, device=device, dtype=torch.bfloat16) * 0.05
    do, dv = (torch.randn(1, bos + T, HV, V, device=device, dtype=torch.bfloat16) for _ in range(2))
    gates = torch.zeros(1, bos + T, HV, K if gate == 'vector' else 1, device=device)
    for start in range(bos, bos + T, BT):
        end = min(start + BT, bos + T)
        gates[:, start:end] = (-0.05 * torch.rand_like(gates[:, start:end])).cumsum(1)
    g, gk = (gates[..., 0], None) if gate == 'scalar' else (None, gates)
    cu_seqlens = torch.tensor([bos, bos + T], device=device, dtype=torch.long) if bos else None
    inputs = dict(q=q, k=k, w=w, do=do, dv=dv, g=g, gk=gk, scale=K ** -0.5, cu_seqlens=cu_seqlens, chunk_size=BT)
    full = torch.full((HV, K, V + K), float('nan'), device=device)
    packed = torch.full_like(full, float('nan'))
    state = torch.full((HV, K, V), float('nan'), device=device)
    chunk_cp_bwd_dh(**inputs, dhm=full)
    chunk_cp_bwd_dh(**inputs, dhm=packed, compute_m=False)
    chunk_cp_bwd_dh(**inputs, dhm=state, compute_m=False)
    assert torch.isfinite(full).all() and torch.isfinite(state).all()
    assert torch.isnan(packed[..., V:]).all()
    torch.testing.assert_close(state, full[..., :V], rtol=0, atol=0)
    torch.testing.assert_close(packed[..., :V], full[..., :V], rtol=0, atol=0)
