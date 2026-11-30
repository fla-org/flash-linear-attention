# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch
import torch.nn.functional as F

from fla.ops.common.gate import chunk_gate_cumsum, chunk_gate_cumsum_bwd, chunk_gate_cumsum_fwd
from fla.ops.utils.constant import RCP_LN2
from fla.ops.utils.index import prepare_chunk_indices_static
from fla.utils import assert_close, device


def _chunk_gate_cumsum_ref(
    g: torch.Tensor,
    chunk_size: int,
    scale: float | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    lower_bound: float | None = None,
    reverse: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    use_gate: bool = True,
) -> torch.Tensor:
    x = g.float()
    if use_gate:
        H = x.shape[2]
        if dt_bias is not None:
            bias = dt_bias.float().view(H, -1) if x.ndim == 4 else dt_bias.float().view(H)
            x = x + bias
        a = A_log.float().view(H, 1).exp() if (A_log is not None and x.ndim == 4) else (
            A_log.float().view(H).exp() if A_log is not None else 1.0
        )
        if lower_bound is None:
            x = -a * F.softplus(x)
        else:
            x = lower_bound * torch.sigmoid(a * x)

    def _local_cumsum(seg: torch.Tensor) -> torch.Tensor:
        chunks = []
        for start in range(0, seg.shape[1], chunk_size):
            c = seg[:, start:start + chunk_size]
            if reverse:
                c = c.flip(1).cumsum(1).flip(1)
            else:
                c = c.cumsum(1)
            chunks.append(c)
        return torch.cat(chunks, dim=1) if chunks else seg

    if cu_seqlens is None:
        out = _local_cumsum(x)
    else:
        segs = [
            _local_cumsum(x[:, start:end])
            for start, end in zip(cu_seqlens[:-1].tolist(), cu_seqlens[1:].tolist(), strict=False)
            if end > start
        ]
        out = torch.cat(segs, dim=1) if segs else x.clone()
    if scale is not None:
        out = out * scale
    return out


@pytest.mark.parametrize(
    ('shape', 'chunk_size', 'use_gate', 'has_a', 'has_bias', 'lower_bound', 'scale', 'reverse', 'dtype'),
    [
        # 3D scalar (GDN-style)
        ((2, 130, 8), 64, True, True, True, None, RCP_LN2, False, torch.bfloat16),
        ((2, 130, 8), 64, True, True, False, -5.0, RCP_LN2, False, torch.float16),
        ((2, 95, 6), 32, True, False, True, None, None, True, torch.float32),
        ((2, 100, 4), 64, False, False, False, None, RCP_LN2, False, torch.bfloat16),
        # 4D vector (KDA / GDN2 / Precond-KDA-style), incl. non-power-of-2 K and K > 64
        ((2, 130, 4, 128), 64, True, True, True, None, RCP_LN2, False, torch.bfloat16),
        ((2, 130, 4, 100), 64, True, True, True, -5.0, RCP_LN2, False, torch.bfloat16),
        ((1, 75, 4, 256), 64, True, False, True, -5.0, None, True, torch.float32),
        ((2, 95, 4, 48), 32, True, True, False, None, RCP_LN2, False, torch.float16),
        ((2, 100, 4, 64), 64, False, False, False, None, RCP_LN2, False, torch.bfloat16),
    ],
)
def test_chunk_gate_cumsum_dense_fwd_bwd(
    shape: tuple[int, ...],
    chunk_size: int,
    use_gate: bool,
    has_a: bool,
    has_bias: bool,
    lower_bound: float | None,
    scale: float | None,
    reverse: bool,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    H = shape[2]
    g = torch.randn(shape, device=device, dtype=dtype)
    A_log = torch.randn(H, device=device, dtype=torch.float32) if (use_gate and has_a) else None
    if use_gate and has_bias:
        dt_bias = torch.randn(H * shape[3] if len(shape) == 4 else H, device=device, dtype=torch.float32)
    else:
        dt_bias = None
    dy = torch.randn(shape, device=device, dtype=torch.float32)

    g_ref = g.detach().clone().requires_grad_(True)
    A_ref = A_log.detach().clone().requires_grad_(True) if A_log is not None else None
    b_ref = dt_bias.detach().clone().requires_grad_(True) if dt_bias is not None else None
    out_ref = _chunk_gate_cumsum_ref(
        g=g_ref,
        chunk_size=chunk_size,
        scale=scale,
        A_log=A_ref,
        dt_bias=b_ref,
        lower_bound=lower_bound,
        reverse=reverse,
        use_gate=use_gate,
    )
    (out_ref * dy).sum().backward()

    g_tri = g.detach().clone().requires_grad_(True)
    A_tri = A_log.detach().clone().requires_grad_(True) if A_log is not None else None
    b_tri = dt_bias.detach().clone().requires_grad_(True) if dt_bias is not None else None
    out_tri = chunk_gate_cumsum(
        g=g_tri,
        chunk_size=chunk_size,
        scale=scale,
        A_log=A_tri,
        dt_bias=b_tri,
        lower_bound=lower_bound,
        reverse=reverse,
        output_dtype=torch.float32,
        use_gate=use_gate,
    )
    (out_tri * dy).sum().backward()

    assert_close('out', out_ref, out_tri, 5e-3)
    assert_close('dg', g_ref.grad, g_tri.grad, 5e-3)
    if A_log is not None:
        assert_close('dA', A_ref.grad, A_tri.grad, 5e-3)
    if dt_bias is not None:
        assert_close('dbias', b_ref.grad, b_tri.grad, 5e-3)


@pytest.mark.parametrize(
    ('H', 'K', 'cu_seqlens', 'lower_bound', 'dtype'),
    [
        (4, None, [0, 15, 100, 100, 260], None, torch.bfloat16),
        (4, None, [0, 64, 193], -5.0, torch.float32),
        (4, 128, [0, 15, 100, 100, 260], None, torch.bfloat16),
        (4, 100, [0, 1, 65, 193, 300], -5.0, torch.bfloat16),
    ],
)
def test_chunk_gate_cumsum_varlen_fwd_bwd(
    H: int,
    K: int | None,
    cu_seqlens: list[int],
    lower_bound: float | None,
    dtype: torch.dtype,
):
    torch.manual_seed(7)
    T = cu_seqlens[-1]
    cu = torch.tensor(cu_seqlens, dtype=torch.long, device=device)
    shape = (1, T, H) if K is None else (1, T, H, K)
    g = torch.randn(shape, device=device, dtype=dtype)
    A_log = torch.randn(H, device=device, dtype=torch.float32)
    dt_bias = torch.randn(H if K is None else H * K, device=device, dtype=torch.float32)
    dy = torch.randn(shape, device=device, dtype=torch.float32)

    g_ref = g.detach().clone().requires_grad_(True)
    A_ref = A_log.detach().clone().requires_grad_(True)
    b_ref = dt_bias.detach().clone().requires_grad_(True)
    out_ref = _chunk_gate_cumsum_ref(
        g=g_ref,
        chunk_size=64,
        scale=RCP_LN2,
        A_log=A_ref,
        dt_bias=b_ref,
        lower_bound=lower_bound,
        cu_seqlens=cu,
        use_gate=True,
    )
    (out_ref * dy).sum().backward()

    g_tri = g.detach().clone().requires_grad_(True)
    A_tri = A_log.detach().clone().requires_grad_(True)
    b_tri = dt_bias.detach().clone().requires_grad_(True)
    out_tri = chunk_gate_cumsum(
        g=g_tri,
        chunk_size=64,
        scale=RCP_LN2,
        A_log=A_tri,
        dt_bias=b_tri,
        lower_bound=lower_bound,
        cu_seqlens=cu,
        use_gate=True,
    )
    (out_tri * dy).sum().backward()

    assert_close('out', out_ref, out_tri, 5e-3)
    assert_close('dg', g_ref.grad, g_tri.grad, 5e-3)
    assert_close('dA', A_ref.grad, A_tri.grad, 5e-3)
    assert_close('dbias', b_ref.grad, b_tri.grad, 5e-3)


@pytest.mark.parametrize('K', [None, 128])
def test_chunk_gate_cumsum_graph_partial_tokens(K: int | None):
    """Inactive graph chunks and tail padding rows must not pollute dA/dbias."""
    torch.manual_seed(13)
    T_static, H, BT, max_num_seqs = 256, 4, 64, 4
    cu = torch.tensor([0, 64, 150, 150, 150], dtype=torch.long, device=device)
    nt_max = (T_static + BT - 1) // BT + max_num_seqs - 1
    chunk_indices, _ = prepare_chunk_indices_static(cu, BT, nt_max)
    n_active = int(cu[-1].item())

    shape = (1, T_static, H) if K is None else (1, T_static, H, K)
    g = torch.randn(shape, device=device, dtype=torch.bfloat16)
    dy = torch.randn(shape, device=device, dtype=torch.float32)
    # Poison padding rows with large values to prove inactive chunks/rows are ignored.
    g[:, n_active:] = 50.0
    dy[:, n_active:] = 1e4
    A_log = torch.randn(H, device=device, dtype=torch.float32)
    dt_bias = torch.randn(H if K is None else H * K, device=device, dtype=torch.float32)

    dg_graph, dA_graph, db_graph = chunk_gate_cumsum_bwd(
        dg=dy,
        chunk_size=BT,
        g=g,
        A_log=A_log,
        dt_bias=dt_bias,
        lower_bound=-5.0,
        cu_seqlens=cu,
        chunk_indices=chunk_indices,
        use_gate=True,
        use_graph=True,
    )
    dg_eager, dA_eager, db_eager = chunk_gate_cumsum_bwd(
        dg=dy[:, :n_active].contiguous(),
        chunk_size=BT,
        g=g[:, :n_active].contiguous(),
        A_log=A_log,
        dt_bias=dt_bias,
        lower_bound=-5.0,
        cu_seqlens=cu,
        use_gate=True,
        use_graph=False,
    )

    assert_close('dg', dg_eager, dg_graph[:, :n_active], 1e-4)
    assert_close('dA', dA_eager, dA_graph, 1e-4)
    assert_close('dbias', db_eager, db_graph, 1e-4)


def test_chunk_gate_cumsum_large_bh_grid():
    """B * H > 65535 must not hit CUDA's 2D grid.y limit."""
    torch.manual_seed(0)
    B, T, H = 2050, 64, 32
    g = torch.randn(B, T, H, device=device, dtype=torch.bfloat16)
    dy = torch.randn(B, T, H, device=device, dtype=torch.float32)
    A_log = torch.randn(H, device=device, dtype=torch.float32)

    out = chunk_gate_cumsum_fwd(g=g, chunk_size=64, A_log=A_log, use_gate=True)
    dg, dA, dbias = chunk_gate_cumsum_bwd(dg=dy, chunk_size=64, g=g, A_log=A_log, use_gate=True)
    assert out.shape == g.shape and torch.isfinite(out).all()
    assert dg.shape == g.shape and torch.isfinite(dg).all()
    assert dA.shape == A_log.shape and torch.isfinite(dA).all()
    assert dbias is None


def test_chunk_gate_cumsum_param_shapes_and_empty_varlen():
    """Supports reshaped A_log/dt_bias (e.g. [1,1,H,1], [H,K]) and empty varlen sequences."""
    torch.manual_seed(3)
    B, T, H, K = 1, 128, 4, 64
    g = torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16)
    dy = torch.randn(B, T, H, K, device=device, dtype=torch.float32)
    A_log = torch.randn(1, 1, H, 1, device=device, dtype=torch.float32)
    dt_bias = torch.randn(H, K, device=device, dtype=torch.float32)

    out = chunk_gate_cumsum_fwd(g=g, chunk_size=64, scale=RCP_LN2, A_log=A_log, dt_bias=dt_bias, use_gate=True)
    dg, dA, db = chunk_gate_cumsum_bwd(dg=dy, chunk_size=64, g=g, A_log=A_log, dt_bias=dt_bias, use_gate=True)
    assert out.shape == g.shape
    assert dg.shape == g.shape and dg.dtype == g.dtype
    assert dA.shape == A_log.shape and dA.dtype == A_log.dtype
    assert db.shape == dt_bias.shape and db.dtype == dt_bias.dtype

    cu_empty = torch.tensor([0, 0], dtype=torch.long, device=device)
    g_empty = torch.empty(1, 0, H, K, device=device, dtype=torch.bfloat16)
    dy_empty = torch.empty(1, 0, H, K, device=device, dtype=torch.float32)
    out_empty = chunk_gate_cumsum_fwd(g=g_empty, chunk_size=64, A_log=A_log, dt_bias=dt_bias, cu_seqlens=cu_empty)
    dg_e, dA_e, db_e = chunk_gate_cumsum_bwd(
        dg=dy_empty,
        chunk_size=64,
        g=g_empty,
        A_log=A_log,
        dt_bias=dt_bias,
        cu_seqlens=cu_empty,
    )
    assert out_empty.shape == g_empty.shape
    assert dg_e.shape == g_empty.shape
    assert torch.equal(dA_e, torch.zeros_like(A_log))
    assert torch.equal(db_e, torch.zeros_like(dt_bias))


def test_chunk_gate_cumsum_npu_verifiers():
    """Ascend verifier accepts supported 3D/4D paths and rejects unsupported combinations."""
    from fla.ops.common.backends.triton_ascend.gate import (
        _chunk_gate_cumsum_bwd_npu_verifier,
        _chunk_gate_cumsum_fwd_npu_verifier,
    )

    g3 = torch.empty(1, 64, 4)
    g4 = torch.empty(1, 64, 4, 64)
    A = torch.empty(4)

    assert _chunk_gate_cumsum_fwd_npu_verifier(g4, 64, A_log=A, lower_bound=-5.0)[0]
    assert _chunk_gate_cumsum_fwd_npu_verifier(g3, 64, A_log=A)[0]
    assert not _chunk_gate_cumsum_fwd_npu_verifier(g3, 64, A_log=None)[0]
    assert not _chunk_gate_cumsum_fwd_npu_verifier(g3, 64, A_log=A, lower_bound=-5.0)[0]
    assert not _chunk_gate_cumsum_fwd_npu_verifier(g4, 64, A_log=A, reverse=True)[0]
    assert _chunk_gate_cumsum_fwd_npu_verifier(g4, 64, use_gate=False, reverse=True)[0]

    assert _chunk_gate_cumsum_bwd_npu_verifier(g4, 64, g=g4, A_log=A, lower_bound=-5.0)[0]
    assert _chunk_gate_cumsum_bwd_npu_verifier(g3, 64, g=g3, A_log=A)[0]
    assert not _chunk_gate_cumsum_bwd_npu_verifier(g3, 64, g=g3, A_log=None)[0]
    assert not _chunk_gate_cumsum_bwd_npu_verifier(g3, 64, g=g3, A_log=A, lower_bound=-5.0)[0]
    assert not _chunk_gate_cumsum_bwd_npu_verifier(g4, 64, g=None, A_log=A)[0]
    assert _chunk_gate_cumsum_bwd_npu_verifier(g4, 64, g=None, use_gate=False)[0]
