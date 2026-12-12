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

from fla.ops.cp import build_cp_context
from fla.ops.cp.chunk_bwd import chunk_cp_bwd_dh
from fla.ops.cp.chunk_delta_h import (
    chunk_gated_delta_rule_bwd_dhu_pre_process,
    chunk_gated_delta_rule_fwd_h_pre_process,
)
from fla.ops.cp.chunk_fwd import chunk_cp_fwd_h
from fla.utils import IS_NPU, IS_TF32_SUPPORTED, assert_close, device
from tests.cp.utils import shard_tensor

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


def _run_pre_process_boundary(rank: int, world_size: int, layout: str, lengths: list[int], state_v_first: bool):
    torch.manual_seed(42)
    T = sum(lengths)
    H, HV, K, V = 2, 4, 64, 48
    q_global = torch.randn(1, T, H, K, device=device, dtype=torch.bfloat16) * 0.05
    k_global = torch.randn(1, T, H, K, device=device, dtype=torch.bfloat16) * 0.05
    w_global = torch.randn(1, T, HV, K, device=device, dtype=torch.bfloat16) * 0.05
    u_global = torch.randn(1, T, HV, V, device=device, dtype=torch.bfloat16)
    do_global = torch.randn(1, T, HV, V, device=device, dtype=torch.bfloat16)
    dv_global = torch.randn(1, T, HV, V, device=device, dtype=torch.bfloat16)
    gk_global = -0.05 * torch.rand(1, T, HV, K, device=device, dtype=torch.float32)

    cu_seqlens_global = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], device=device, dtype=torch.long)
    context = build_cp_context(cu_seqlens_global, group=torch.distributed.group.WORLD, layout=layout)

    q_local = shard_tensor(q_global, rank=rank, world_size=world_size, layout=layout)
    k_local = shard_tensor(k_global, rank=rank, world_size=world_size, layout=layout)
    w_local = shard_tensor(w_global, rank=rank, world_size=world_size, layout=layout)
    u_local = shard_tensor(u_global, rank=rank, world_size=world_size, layout=layout)
    do_local = shard_tensor(do_global, rank=rank, world_size=world_size, layout=layout)
    dv_local = shard_tensor(dv_global, rank=rank, world_size=world_size, layout=layout)
    gk_local = shard_tensor(gk_global, rank=rank, world_size=world_size, layout=layout)

    initial_state = chunk_gated_delta_rule_fwd_h_pre_process(
        k=k_local,
        w=w_local,
        u=u_local,
        gk=gk_local,
        cu_seqlens=context.cu_seqlens,
        context=context,
        state_v_first=state_v_first,
    )
    dht, bwd_h0 = chunk_gated_delta_rule_bwd_dhu_pre_process(
        q=q_local,
        k=k_local,
        w=w_local,
        do=do_local,
        dv=dv_local,
        gk=gk_local,
        scale=K ** -0.5,
        cu_seqlens=context.cu_seqlens,
        context=context,
        state_v_first=state_v_first,
    )
    assert bwd_h0 is None

    num_local_seqs = len(context.cu_seqlens) - 1
    expected_shape = (num_local_seqs, HV, V, K) if state_v_first else (num_local_seqs, HV, K, V)

    if layout == 'contiguous':
        fwd_nonzero = set() if context.is_first_rank else {0}
        bwd_nonzero = set() if context.is_last_rank else {num_local_seqs - 1}
    else:
        fwd_nonzero = {
            idx for idx, is_first in zip((0, context.front_num_seqs), context.is_first_by_part) if not is_first
        }
        bwd_nonzero = {
            idx
            for idx, is_last in zip((context.front_num_seqs - 1, num_local_seqs - 1), context.is_last_by_part)
            if not is_last
        }

    for state, expected_nonzero in ((initial_state, fwd_nonzero), (dht, bwd_nonzero)):
        if not expected_nonzero:
            assert state is None
            continue
        assert state is not None and state.shape == expected_shape
        assert state.isfinite().all()
        for seq_idx in range(num_local_seqs):
            if seq_idx in expected_nonzero:
                assert torch.count_nonzero(state[seq_idx]).item() > 0
            else:
                assert torch.count_nonzero(state[seq_idx]).item() == 0


@pytest.mark.parametrize(
    ('layout', 'lengths', 'state_v_first'),
    [
        pytest.param('contiguous', [128, 128], False, id='contiguous-chain-first-both-ranks'),
        pytest.param('contiguous', [192, 64], True, id='contiguous-cut-v-first'),
        pytest.param('zigzag', [64, 64, 64, 64], False, id='zigzag-chain-first-all-parts'),
        pytest.param('zigzag', [40, 56, 64, 96], False, id='zigzag-cut-packed'),
    ],
)
def test_pre_process_boundary_states(run_distributed, layout: str, lengths: list[int], state_v_first: bool):
    run_distributed(
        worker=_run_pre_process_boundary,
        world_size=2,
        layout=layout,
        lengths=lengths,
        state_v_first=state_v_first,
    )
