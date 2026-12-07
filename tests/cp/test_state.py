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


@pytest.mark.skipif(not IS_NPU, reason="requires Ascend NPU")
@pytest.mark.parametrize('varlen', [False, True], ids=['dense', 'varlen'])
@pytest.mark.parametrize(
    ('T', 'H', 'HV', 'K', 'V', 'gate'),
    [
        pytest.param(129, 1, 2, 128, 64, 'scalar', id='T129-H1-HV2-K128-V64-scalar'),
        pytest.param(150, 2, 2, 128, 128, 'vector', id='T150-H2-HV2-K128-V128-vector'),
    ],
)
def test_ascend_preprocess_summary(varlen: bool, T: int, H: int, HV: int, K: int, V: int, gate: str):
    """Ascend CP pre-process kernels match FP64 recurrences in both dense and varlen modes."""
    from fla.ops.cp.backends.triton_ascend.chunk_delta_h import (
        _contig_gate,
        _get_block_size,
        _h_block_size,
        _launch_preprocess_kernel,
        _m_tiles_per_program,
        pre_process_bwd_kernel_merged_npu,
        pre_process_fwd_kernel_merged_npu,
    )

    torch.manual_seed(42)
    BT, bos = 64, 37 if varlen else 0
    total_T = bos + T
    q, k = (torch.randn(1, total_T, H, K, device=device, dtype=torch.bfloat16) * 0.05 for _ in range(2))
    w = torch.randn(1, total_T, HV, K, device=device, dtype=torch.bfloat16) * 0.05
    u, do, dv = (torch.randn(1, total_T, HV, V, device=device, dtype=torch.bfloat16) for _ in range(3))
    NT = triton.cdiv(T, BT)
    decay = torch.zeros(1, NT * BT, HV, K if gate == 'vector' else 1, device=device)
    decay[:, :T] = -0.05 * torch.rand(1, T, HV, decay.shape[-1], device=device)
    decay = decay.view(1, NT, BT, HV, -1).cumsum(2).view(1, NT * BT, HV, -1)[:, :T]
    gates = torch.zeros(1, total_T, HV, decay.shape[-1], device=device)
    gates[:, bos:] = decay
    g = gates[..., 0] if gate == 'scalar' else None
    gk = gates if gate == 'vector' else None
    cu_seqlens = torch.tensor([bos, total_T], device=device, dtype=torch.long) if varlen else None
    scale = K ** -0.5

    hm = torch.full((HV, K, V + K), float('nan'), device=device)
    dhm = torch.full_like(hm, float('nan'))
    g_contig = _contig_gate(g, HV)
    block_size, h_block, BK = _get_block_size(K, V), _h_block_size(K, V), triton.next_power_of_2(K)
    m_group = _m_tiles_per_program(K, block_size)

    fwd_base = dict(
        k=k, v=u, w=w, g=g_contig, gk=gk, bg=None, u=u, hm=hm, cu_seqlens=cu_seqlens,
        T=total_T, H=H, HV=HV, K=K, V=V, BT=BT, BK1=BK,
        MULTI_SEQS=False, V_OFFSET=0, NH_OFFSET=0, AFFINE_CHAIN_PRECISION='ieee',
    )
    if h_block == block_size:
        nv_chunks = triton.cdiv(V, block_size) + triton.cdiv(triton.cdiv(K, block_size), m_group)
        _launch_preprocess_kernel(
            pre_process_fwd_kernel_merged_npu,
            nv_chunks=nv_chunks,
            nh_total=HV,
            kernel_kwargs={**fwd_base, 'BLOCK_SIZE': block_size, 'M_GROUP': m_group, 'PART': 0},
        )
    else:
        _launch_preprocess_kernel(
            pre_process_fwd_kernel_merged_npu,
            nv_chunks=triton.cdiv(V, h_block),
            nh_total=HV,
            kernel_kwargs={**fwd_base, 'BLOCK_SIZE': h_block, 'M_GROUP': 1, 'PART': 1},
        )
        _launch_preprocess_kernel(
            pre_process_fwd_kernel_merged_npu,
            nv_chunks=triton.cdiv(triton.cdiv(K, block_size), m_group),
            nh_total=HV,
            kernel_kwargs={**fwd_base, 'BLOCK_SIZE': block_size, 'M_GROUP': m_group, 'PART': 2},
        )

    _launch_preprocess_kernel(
        pre_process_bwd_kernel_merged_npu,
        nv_chunks=triton.cdiv(V, block_size) + triton.cdiv(K, block_size),
        nh_total=HV,
        kernel_kwargs=dict(
            q=q, k=k, w=w, g=g_contig, gk=gk, do=do, dhm=dhm, dv=dv, cu_seqlens=cu_seqlens,
            scale=scale, T=total_T, H=H, HV=HV, K=K, V=V, BT=BT, BK1=BK, BLOCK_SIZE=block_size,
            USE_BG=False, V_OFFSET=0, NH_OFFSET=0, AFFINE_CHAIN_PRECISION='ieee',
        ),
    )

    ref_hm, ref_dhm = _summary_reference(
        q=q, k=k, w=w, u=u, v=None, do=do, dv=dv, g=g, gk=gk, bg=None,
        scale=scale, bos=bos, T=T, BT=BT,
    )

    hm, dhm = hm.cpu(), dhm.cpu()
    assert hm.isfinite().all() and dhm.isfinite().all()
    assert_close('h', ref_hm[..., :V], hm[..., :V], 0.006)
    assert_close('M', ref_hm[..., V:], hm[..., V:], 1e-4)
    assert_close('dh', ref_dhm[..., :V], dhm[..., :V], 0.006)
    assert_close('dM', ref_dhm[..., V:], dhm[..., V:], 1e-4)
