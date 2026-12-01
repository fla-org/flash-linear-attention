# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""
Per-kernel tests for the Gated Delta Net (GDN) Triton kernels.

Each test compares a single Triton kernel against a pure-PyTorch (torch) baseline
that implements the same math, so that every kernel can be validated in isolation.
"""

import pytest
import torch
import torch.nn.functional as F

from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_bwd_dhu, chunk_gated_delta_rule_fwd_h
from fla.ops.common.chunk_o import chunk_bwd_dqkwg, chunk_bwd_dv_local, chunk_fwd_o
from fla.ops.common.gate import chunk_gate_cumsum_fwd
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from fla.ops.gated_delta_rule.chunk_fwd import chunk_gated_delta_rule_fwd_intra
from fla.ops.gated_delta_rule.gate import gdn_gate_bwd, gdn_gate_fwd
from fla.ops.gated_delta_rule.naive import naive_recurrent_gated_delta_rule
from fla.ops.gated_delta_rule.wy_fast import prepare_wy_repr_bwd, recompute_w_u_fwd
from fla.ops.utils.constant import RCP_LN2
from fla.utils import IS_NVIDIA_BLACKWELL, assert_close, device


def _make_wy_inverse(B: int, T: int, HV: int, BT: int, dtype: torch.dtype) -> torch.Tensor:
    """Build a realistic per-chunk (I + strictly-lower-triangular)^{-1} matrix A.

    Shape: [B, T, HV, BT]. Within each chunk of length BT, A is lower-triangular
    with 1s on the diagonal and small random values below the diagonal.
    """
    A = torch.randn(B, T, HV, BT, dtype=dtype, device=device) * 0.1
    mask = torch.tril(torch.ones(BT, BT, device=device, dtype=dtype)).view(1, BT, 1, BT)
    eye = torch.eye(BT, device=device, dtype=dtype).view(1, BT, 1, BT)
    for it in range(0, T, BT):
        A[:, it:it + BT] = A[:, it:it + BT] * mask + eye
    return A


def _make_gate(B: int, T: int, HV: int, chunk_size: int = 64) -> torch.Tensor:
    """Build a realistic GDN log-space chunk-cumsum gate (monotonically
    decreasing within each chunk, reset at chunk boundaries), matching what the
    real GDN op feeds into the chunk kernels. Generated via the already-tested
    `chunk_gate_cumsum_fwd` so the values are faithful to the kernel's contract.
    """
    raw = torch.randn(B, T, HV, device=device)
    A_log = torch.randn(HV, device=device)
    g = chunk_gate_cumsum_fwd(g=raw, A_log=A_log, chunk_size=chunk_size, scale=1.0 / 0.6931471805599453)
    return g.float()


def recompute_w_u_fwd_ref(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    g: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Torch baseline for `recompute_w_u_fwd_kernel`.

    For each chunk [i_t*BT, (i_t+1)*BT):
        u[t] = sum_s A[t, s] * (v[s] * beta[s])
        w[t] = sum_s A[t, s] * (k[s] * beta[s] [* exp2(g[s])])

    where `s` indexes the position within the chunk. For GVA (HV > H), each key
    head is shared by `HV // H` value heads.
    """
    B, T, H, K = k.shape
    HV = v.shape[2]
    V = v.shape[3]
    BT = A.shape[-1]
    assert T % BT == 0, "the reference only supports T divisible by BT"

    if HV != H:
        k_hv = k.repeat_interleave(HV // H, dim=2)
    else:
        k_hv = k

    w = torch.empty(B, T, HV, K, dtype=k.dtype, device=k.device)
    u = torch.empty(B, T, HV, V, dtype=v.dtype, device=v.device)

    beta_f = beta.float()
    g_f = torch.exp2(g.float()) if g is not None else None

    for it in range(0, T, BT):
        s, e = it, it + BT
        # [B, BT, HV, BT] -> [B, HV, BT, BT]
        A_c = A[:, s:e].permute(0, 2, 1, 3).float()

        v_c = v[:, s:e].float() * beta_f[:, s:e, :, None]
        v_c = v_c.permute(0, 2, 1, 3)  # [B, HV, BT, V]
        u_c = torch.matmul(A_c, v_c)  # [B, HV, BT, V]
        u[:, s:e] = u_c.permute(0, 2, 1, 3).to(v.dtype)

        k_c = k_hv[:, s:e].float() * beta_f[:, s:e, :, None]
        if g_f is not None:
            k_c = k_c * g_f[:, s:e, :, None]
        k_c = k_c.permute(0, 2, 1, 3)  # [B, HV, BT, K]
        w_c = torch.matmul(A_c, k_c)  # [B, HV, BT, K]
        w[:, s:e] = w_c.permute(0, 2, 1, 3).to(k.dtype)

    return w, u


def recompute_w_u_fwd_varlen_ref(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    g: torch.Tensor | None,
    cu_seqlens: torch.LongTensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-sequence torch baseline for varlen `recompute_w_u_fwd`."""
    assert k.shape[0] == 1
    w = k.new_empty(k.shape[0], k.shape[1], v.shape[2], k.shape[-1])
    u = torch.empty_like(v)
    for i in range(len(cu_seqlens) - 1):
        s, e = cu_seqlens[i].item(), cu_seqlens[i + 1].item()
        g_seq = g[:, s:e] if g is not None else None
        w_seq, u_seq = recompute_w_u_fwd_ref(k[:, s:e], v[:, s:e], beta[:, s:e], A[:, s:e], g_seq)
        w[:, s:e] = w_seq
        u[:, s:e] = u_seq
    return w, u


def prepare_wy_repr_bwd_varlen_ref(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    dw: torch.Tensor,
    du: torch.Tensor,
    g: torch.Tensor | None,
    cu_seqlens: torch.LongTensor,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-sequence torch baseline for varlen `prepare_wy_repr_bwd`."""
    assert k.shape[0] == 1
    dk = k.new_zeros(k.shape)
    dv = torch.zeros_like(v)
    db = torch.zeros_like(beta)
    for i in range(len(cu_seqlens) - 1):
        s, e = cu_seqlens[i].item(), cu_seqlens[i + 1].item()
        g_seq = g[:, s:e] if g is not None else None
        dk_seq, dv_seq, db_seq = prepare_wy_repr_bwd_ref(
            k[:, s:e], v[:, s:e], beta[:, s:e], A[:, s:e],
            dw[:, s:e], du[:, s:e], g_seq, chunk_size,
        )
        dk[:, s:e] = dk_seq
        dv[:, s:e] = dv_seq
        db[:, s:e] = db_seq
    return dk, dv, db


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'D', 'use_g', 'dtype'),
    [
        pytest.param(B, T, H, HV, D, use_g, dtype,
                     id=f"B{B}-T{T}-H{H}-HV{HV}-D{D}-use_g{use_g}-{dtype}")
        for (B, T, H, HV, D, use_g, dtype) in [
            (2, 128, 2, 2, 64, False, torch.bfloat16),
            (2, 128, 2, 4, 64, False, torch.bfloat16),
            (2, 128, 2, 2, 64, True, torch.bfloat16),
            (1, 256, 4, 4, 32, True, torch.float16),
        ]
    ],
)
def test_recompute_w_u_fwd(
    B: int,
    T: int,
    H: int,
    HV: int,
    D: int,
    use_g: bool,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    BT = 64
    k = torch.randn(B, T, H, D, dtype=dtype, device=device)
    v = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    beta = torch.rand(B, T, HV, dtype=dtype, device=device).sigmoid()
    A = _make_wy_inverse(B, T, HV, BT, dtype)
    g = torch.randn(B, T, HV, dtype=torch.float32, device=device) * 0.1 if use_g else None

    w_ref, u_ref = recompute_w_u_fwd_ref(k, v, beta, A, g)
    w_tri, u_tri = recompute_w_u_fwd(k, v, beta, A, g)

    assert_close('u', u_ref, u_tri, 0.005)
    assert_close('w', w_ref, w_tri, 0.005)


def chunk_kkt_solve_ref(
    k: torch.Tensor,
    g: torch.Tensor | None,
    beta: torch.Tensor,
    chunk_size: int = 64,
    use_exp2: bool = True,
) -> torch.Tensor:
    """Torch baseline for `chunk_gated_delta_rule_fwd_kkt_solve_kernel`.

    For each chunk:
        L[i, j] = beta[i] * <k[i], k[j]> * exp2(g[i] - g[j])   (i > j)
        L[i, j] = 0                                              (i <= j)
        A = (I + L)^{-1}
    """
    B, T, H, K = k.shape
    HV = beta.shape[2]
    BT = chunk_size
    assert T % BT == 0

    if HV != H:
        k_hv = k.repeat_interleave(HV // H, dim=2)
    else:
        k_hv = k

    A_out = torch.zeros(B, T, HV, BT, dtype=k.dtype, device=k.device)
    m = torch.tril(torch.ones(BT, BT, device=k.device), diagonal=-1)
    I = torch.eye(BT, device=k.device, dtype=torch.float32)

    for it in range(0, T, BT):
        s, e = it, it + BT
        k_c = k_hv[:, s:e].float().permute(0, 2, 1, 3)  # [B, HV, BT, K]
        kkt = torch.matmul(k_c, k_c.transpose(-1, -2))  # [B, HV, BT, BT]

        if g is not None:
            g_c = g[:, s:e].float().permute(0, 2, 1)  # [B, HV, BT]
            gdiff = g_c[:, :, :, None] - g_c[:, :, None, :]  # [B, HV, BT, BT]
            # strictly mask the upper-triangular part to 0 *before* exp2, so that
            # exp2 never sees a large positive value (which would overflow to inf
            # and turn into NaN after the zero mask is applied).
            gate = torch.exp2(gdiff.masked_fill(~m.bool(), 0.0)) if use_exp2 \
                else torch.exp(gdiff.masked_fill(~m.bool(), 0.0))
        else:
            gate = 1.0

        beta_c = beta[:, s:e].float().permute(0, 2, 1)  # [B, HV, BT]
        L = kkt * gate * beta_c[:, :, :, None] * m
        A_c = torch.linalg.inv(I + L)  # [B, HV, BT, BT]
        A_out[:, s:e] = A_c.permute(0, 2, 1, 3).to(k.dtype)

    return A_out


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'D', 'use_g', 'dtype'),
    [
        pytest.param(B, T, H, HV, D, use_g, dtype,
                     id=f"B{B}-T{T}-H{H}-HV{HV}-D{D}-use_g{use_g}-{dtype}")
        for (B, T, H, HV, D, use_g, dtype) in [
            (2, 128, 2, 2, 64, True, torch.bfloat16),
            (2, 128, 2, 4, 64, True, torch.bfloat16),
            (1, 256, 4, 4, 32, True, torch.float16),
            (2, 128, 2, 2, 64, False, torch.bfloat16),
        ]
    ],
)
def test_chunk_kkt_solve(
    B: int,
    T: int,
    H: int,
    HV: int,
    D: int,
    use_g: bool,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    BT = 64
    k = torch.randn(B, T, H, D, dtype=dtype, device=device)
    k = torch.nn.functional.normalize(k, p=2, dim=-1)
    beta = torch.rand(B, T, HV, dtype=dtype, device=device).sigmoid()
    g = torch.randn(B, T, HV, dtype=torch.float32, device=device) * 0.1 if use_g else None

    A_ref = chunk_kkt_solve_ref(k, g, beta, BT)
    # `chunk_gated_delta_rule_fwd_kkt_solve_kernel` is launched inside the
    # supported wrapper (for chunk_size == 64); only its A output is checked here.
    # The kernel always uses exp2 for the gate on main.
    v = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    _, _, A_tri = chunk_gated_delta_rule_fwd_intra(
        k=k,
        v=v,
        g=g,
        beta=beta,
        chunk_size=BT,
    )

    assert_close('A', A_ref, A_tri, 0.005)


def gdn_gate_fwd_ref(
    g: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Torch baseline for `gdn_gate_fwd_kernel`: yg = -exp(A_log) * softplus(g + dt_bias)."""
    x = g.float()
    if dt_bias is not None:
        x = x + dt_bias.float()
    return -torch.exp(A_log.float()) * F.softplus(x)


def gdn_gate_chunk_cumsum_ref(
    g: torch.Tensor,
    A_log: torch.Tensor,
    chunk_size: int = 64,
    scale: float | None = None,
    dt_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Torch baseline for 3D `chunk_gate_cumsum_fwd` (forward, REVERSE=False).

    Computes the per-chunk cumulative sum of the gate activation.
    """
    gate = gdn_gate_fwd_ref(g, A_log, dt_bias)  # [B, T, H]
    B, T, H = g.shape
    BT = chunk_size
    assert T % BT == 0
    o = torch.cumsum(gate.reshape(B, T // BT, BT, H), dim=2).reshape(B, T, H)
    if scale is not None:
        o = o * scale
    return o


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'use_bias', 'dtype'),
    [
        pytest.param(B, T, H, use_bias, dtype,
                     id=f"B{B}-T{T}-H{H}-use_bias{use_bias}-{dtype}")
        for (B, T, H, use_bias, dtype) in [
            (2, 128, 4, False, torch.bfloat16),
            (2, 128, 4, True, torch.bfloat16),
            (1, 256, 8, True, torch.float32),
        ]
    ],
)
def test_gdn_gate_fwd(B: int, T: int, H: int, use_bias: bool, dtype: torch.dtype):
    torch.manual_seed(42)
    g = torch.randn(B, T, H, dtype=dtype, device=device)
    A_log = torch.randn(H, dtype=torch.float32, device=device)
    dt_bias = torch.randn(H, dtype=torch.float32, device=device) if use_bias else None

    ref = gdn_gate_fwd_ref(g, A_log, dt_bias).to(dtype)
    tri = gdn_gate_fwd(g, A_log, dt_bias, output_dtype=dtype)

    assert_close('yg', ref, tri, 0.005)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'chunk_size', 'use_scale', 'use_bias', 'dtype'),
    [
        pytest.param(B, T, H, chunk_size, use_scale, use_bias, dtype,
                     id=f"B{B}-T{T}-H{H}-BT{chunk_size}-scale{use_scale}-bias{use_bias}-{dtype}")
        for (B, T, H, chunk_size, use_scale, use_bias, dtype) in [
            (2, 128, 4, 64, False, False, torch.float32),
            (2, 128, 4, 64, True, True, torch.float32),
            (1, 256, 8, 64, True, False, torch.float32),
        ]
    ],
)
def test_gdn_gate_chunk_cumsum(
    B: int,
    T: int,
    H: int,
    chunk_size: int,
    use_scale: bool,
    use_bias: bool,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    g = torch.randn(B, T, H, dtype=dtype, device=device)
    A_log = torch.randn(H, dtype=torch.float32, device=device)
    dt_bias = torch.randn(H, dtype=torch.float32, device=device) if use_bias else None
    scale = 1.442695041 if use_scale else None  # RCP_LN2

    ref = gdn_gate_chunk_cumsum_ref(g, A_log, chunk_size, scale, dt_bias).to(dtype)
    tri = chunk_gate_cumsum_fwd(
        g=g,
        A_log=A_log,
        dt_bias=dt_bias,
        chunk_size=chunk_size,
        scale=scale,
        output_dtype=dtype,
    )

    assert_close('g_cumsum', ref, tri, 0.005)


def chunk_fwd_o_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    h: torch.Tensor,
    g: torch.Tensor | None,
    scale: float,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Torch baseline for `chunk_fwd_kernel_o`.

    For each chunk [i_t*BT, (i_t+1)*BT) with hidden state h[i_t] (shape [K, V]):
        o_inter[t] = (q[t] @ h[i_t]) * exp2(g[t])
        A[t, s]    = (q[t] @ k[s]) * exp2(g[t] - g[s])   (s <= t)
        o_intra[t] = sum_{s <= t} A[t, s] * v[s]
        o[t]       = (o_inter[t] + o_intra[t]) * scale
    """
    B, T, H, K = q.shape
    HV = v.shape[2]
    V = v.shape[3]
    BT = chunk_size
    assert T % BT == 0
    NT = T // BT

    if HV != H:
        q_hv = q.repeat_interleave(HV // H, dim=2)
        k_hv = k.repeat_interleave(HV // H, dim=2)
    else:
        q_hv, k_hv = q, k

    o = torch.empty(B, T, HV, V, dtype=v.dtype, device=v.device)
    m = torch.tril(torch.ones(BT, BT, device=v.device))

    for it in range(NT):
        s, e = it * BT, (it + 1) * BT
        q_c = q_hv[:, s:e].float()  # [B, BT, HV, K]
        k_c = k_hv[:, s:e].float()
        v_c = v[:, s:e].float()
        h_c = h[:, it].float()      # [B, HV, K, V]

        # inter-chunk: (q @ h) * exp2(g)
        o_inter = torch.einsum('bthk,bhkv->bthv', q_c, h_c)
        if g is not None:
            g_c = g[:, s:e].float()
            o_inter = o_inter * torch.exp2(g_c)[:, :, :, None]

        # intra-chunk attention scores
        scores = torch.matmul(q_c.permute(0, 2, 1, 3), k_c.permute(0, 2, 1, 3).transpose(-1, -2))
        if g is not None:
            g_ch = g[:, s:e].float().permute(0, 2, 1)  # [B, HV, BT]
            gdiff = g_ch[:, :, :, None] - g_ch[:, :, None, :]
            scores = scores * torch.exp2(gdiff.masked_fill(~m.bool(), 0.0))
        scores = scores * m

        o_intra = torch.matmul(scores, v_c.permute(0, 2, 1, 3))  # [B, HV, BT, V]
        o_c = (o_inter.permute(0, 2, 1, 3) + o_intra) * scale
        o[:, s:e] = o_c.permute(0, 2, 1, 3).to(v.dtype)

    return o


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'D', 'use_g', 'dtype'),
    [
        pytest.param(B, T, H, HV, D, use_g, dtype,
                     id=f"B{B}-T{T}-H{H}-HV{HV}-D{D}-use_g{use_g}-{dtype}")
        for (B, T, H, HV, D, use_g, dtype) in [
            (2, 128, 2, 2, 64, True, torch.bfloat16),
            (2, 128, 2, 4, 64, True, torch.bfloat16),
            (1, 256, 4, 4, 32, True, torch.float16),
            (2, 128, 2, 2, 64, False, torch.bfloat16),
        ]
    ],
)
def test_chunk_fwd_o(B: int, T: int, H: int, HV: int, D: int, use_g: bool, dtype: torch.dtype):
    torch.manual_seed(42)
    BT = 64
    NT = T // BT
    scale = D ** -0.5
    q = torch.randn(B, T, H, D, dtype=dtype, device=device)
    k = torch.randn(B, T, H, D, dtype=dtype, device=device)
    v = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    # chunk_fwd_kernel_o expects h to share q/k's dtype (tl.dot has no cast).
    h = torch.randn(B, NT, HV, D, D, dtype=dtype, device=device)
    g = torch.randn(B, T, HV, dtype=torch.float32, device=device) * 0.1 if use_g else None

    ref = chunk_fwd_o_ref(q, k, v, h, g, scale, BT)
    tri = chunk_fwd_o(q=q, k=k, v=v, h=h, g=g, scale=scale, chunk_size=BT)

    assert_close('o', ref, tri, 0.005)


def chunk_gated_delta_rule_fwd_h_ref(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    chunk_size: int = 64,
    gk: torch.Tensor | None = None,
    state_v_first: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Torch baseline for `chunk_gated_delta_rule_fwd_kernel_h_blockdim64`.

    Recurrence over chunks. For each chunk [s, e) with last gate g_last = g[e-1]:
        h[it]          = h_state                         (state at chunk start)
        v_new[t]       = u[t] - w[t] @ h_state
        b_v[t]         = v_new[t] * exp2(g_last - g[t])  (if g is not None)
        h_state        = h_state * exp2(g_last) [* exp2(gk_last)] + k^T @ b_v
    With `state_v_first=True`, `h`/`initial_state`/`final_state` are `[..., V, K]`
    and contractions are transposed accordingly.
    The final `h_state` is the returned final state (fp32).
    """
    B, T, H, K = k.shape
    HV = u.shape[2]
    V = u.shape[3]
    BT = chunk_size
    assert T % BT == 0
    NT = T // BT

    if HV != H:
        k_hv = k.repeat_interleave(HV // H, dim=2)
    else:
        k_hv = k

    if state_v_first:
        h_all = torch.zeros(B, NT, HV, V, K, dtype=k.dtype, device=k.device)
        h_shape = (B, HV, V, K)
        wh_eq, kv_eq = 'bthk,bhvk->bthv', 'bthv,bthk->bhvk'
    else:
        h_all = torch.zeros(B, NT, HV, K, V, dtype=k.dtype, device=k.device)
        h_shape = (B, HV, K, V)
        wh_eq, kv_eq = 'bthk,bhkv->bthv', 'bthk,bthv->bhkv'
    v_new = torch.zeros(B, T, HV, V, dtype=u.dtype, device=u.device)
    if initial_state is not None:
        h_state = initial_state.float().clone()
    else:
        h_state = torch.zeros(*h_shape, device=k.device)

    for it in range(NT):
        s, e = it * BT, (it + 1) * BT
        h_all[:, it] = h_state.to(k.dtype)
        w_c = w[:, s:e].float()       # [B, BT, HV, K]
        u_c = u[:, s:e].float()       # [B, BT, HV, V]
        k_c = k_hv[:, s:e].float()    # [B, BT, HV, K]

        b_v = u_c - torch.einsum(wh_eq, w_c, h_state)
        # v_new is the *ungated* residual (stored before the gate is applied to b_v).
        v_new[:, s:e] = b_v.to(u.dtype)
        if g is not None:
            g_c = g[:, s:e].float()   # [B, BT, HV]
            g_last = g_c[:, -1]       # [B, HV]
            b_v = b_v * torch.exp2(g_last[:, None, :, None] - g_c[:, :, :, None])
            h_state = h_state * torch.exp2(g_last)[:, :, None, None]
        if gk is not None:
            gk_last = torch.exp2(gk[:, e - 1].float())  # [B, HV, K]
            if state_v_first:
                h_state = h_state * gk_last[:, :, None, :]
            else:
                h_state = h_state * gk_last[:, :, :, None]
        h_state = h_state + torch.einsum(kv_eq, b_v, k_c) if state_v_first else h_state + torch.einsum(kv_eq, k_c, b_v)

    return h_all, v_new, h_state


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'K', 'V', 'use_h0', 'use_g', 'use_gk', 'state_v_first', 'dtype'),
    [
        pytest.param(
            B, T, H, HV, K, V, use_h0, use_g, use_gk, state_v_first, dtype,
            id=f"B{B}-T{T}-H{H}-HV{HV}-K{K}-V{V}-h0{use_h0}-g{use_g}-gk{use_gk}-svf{state_v_first}-{dtype}",
        )
        for (B, T, H, HV, K, V, use_h0, use_g, use_gk, state_v_first, dtype) in [
            (2, 128, 2, 2, 64, 64, True, True, False, False, torch.bfloat16),
            (2, 128, 2, 4, 64, 64, False, True, False, False, torch.bfloat16),
            (1, 256, 4, 4, 32, 32, True, True, False, False, torch.float16),
            # K=V=256 + state_v_first + USE_GK exercises all 4 K-slabs
            (1, 128, 1, 1, 256, 256, True, False, True, True, torch.bfloat16),
            # K=V=192 fp32 + state_v_first exercises 3 K-slabs in fp32
            (1, 128, 1, 1, 192, 192, True, True, False, True, torch.float32),
            # asymmetric non-power-of-2 K > V + GVA + state_v_first + USE_G
            (2, 128, 2, 4, 100, 60, True, True, False, True, torch.bfloat16),
            # asymmetric non-power-of-2 K < V + state_v_first + USE_GK + no h0
            (2, 128, 2, 2, 60, 100, False, False, True, True, torch.float16),
        ]
    ],
)
def test_chunk_gated_delta_rule_fwd_h(
    B: int,
    T: int,
    H: int,
    HV: int,
    K: int,
    V: int,
    use_h0: bool,
    use_g: bool,
    use_gk: bool,
    state_v_first: bool,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    BT = 64
    k = torch.randn(B, T, H, K, dtype=dtype, device=device)
    w = torch.randn(B, T, HV, K, dtype=dtype, device=device)
    u = torch.randn(B, T, HV, V, dtype=dtype, device=device)
    g = _make_gate(B, T, HV) if use_g else None
    gk = torch.randn(B, T, HV, K, dtype=torch.float32, device=device) * 0.1 if use_gk else None
    h0_shape = (B, HV, V, K) if state_v_first else (B, HV, K, V)
    h0 = torch.randn(*h0_shape, dtype=torch.float32, device=device) if use_h0 else None

    h_ref, vn_ref, fs_ref = chunk_gated_delta_rule_fwd_h_ref(
        k, w, u, g, h0, BT, gk=gk, state_v_first=state_v_first,
    )
    h_tri, vn_tri, fs_tri = chunk_gated_delta_rule_fwd_h(
        k=k,
        w=w,
        u=u,
        g=g,
        gk=gk,
        initial_state=h0,
        output_final_state=True,
        chunk_size=BT,
        state_v_first=state_v_first,
    )

    assert_close('h', h_ref, h_tri, 0.005)
    assert_close('v_new', vn_ref, vn_tri, 0.005)
    assert_close('final_state', fs_ref, fs_tri, 0.005)


def _uniform_cu_seqlens(n_docs: int, doc_len: int) -> torch.Tensor:
    return torch.arange(n_docs + 1, dtype=torch.long, device=device) * doc_len


def test_chunk_gated_delta_rule_fwd_h_varlen_many_documents():
    """A packed batch with N*HV > 65535 must launch and stay per-document exact.

    Sequences are independent, so running the same batch as two halves must reproduce
    the single launch; only the grid geometry differs between the two.
    """
    torch.manual_seed(42)
    BT, H, HV, D, dtype = 64, 32, 32, 32, torch.bfloat16
    n_docs, doc_len = 2050, 16
    T, split = n_docs * doc_len, n_docs // 2

    cu_seqlens = _uniform_cu_seqlens(n_docs, doc_len)
    k = torch.randn(1, T, H, D, dtype=dtype, device=device)
    w = torch.randn(1, T, HV, D, dtype=dtype, device=device)
    u = torch.randn(1, T, HV, D, dtype=dtype, device=device)
    g = torch.randn(1, T, HV, dtype=torch.float32, device=device) * 0.1
    h0 = torch.randn(n_docs, HV, D, D, dtype=torch.float32, device=device)

    h_tri, vn_tri, fs_tri = chunk_gated_delta_rule_fwd_h(
        k=k, w=w, u=u, g=g, initial_state=h0, output_final_state=True,
        cu_seqlens=cu_seqlens, chunk_size=BT,
    )

    halves = [(0, split), (split, n_docs)]
    parts = [
        chunk_gated_delta_rule_fwd_h(
            k=k[:, lo * doc_len:hi * doc_len],
            w=w[:, lo * doc_len:hi * doc_len],
            u=u[:, lo * doc_len:hi * doc_len],
            g=g[:, lo * doc_len:hi * doc_len],
            initial_state=h0[lo:hi],
            output_final_state=True,
            cu_seqlens=_uniform_cu_seqlens(hi - lo, doc_len),
            chunk_size=BT,
        )
        for lo, hi in halves
    ]

    assert_close('h', torch.cat([p[0] for p in parts], dim=1), h_tri, 0.005)
    assert_close('v_new', torch.cat([p[1] for p in parts], dim=1), vn_tri, 0.005)
    assert_close('final_state', torch.cat([p[2] for p in parts], dim=0), fs_tri, 0.005)


def chunk_bwd_dv_local_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    do: torch.Tensor,
    g: torch.Tensor | None,
    scale: float,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Torch baseline for `chunk_bwd_kernel_dv_local`.

    For each chunk, for t <= s:
        A[t, s] = scale * <k[t], q[s]> * exp2(g[s] - g[t])
        dv[t]   = sum_{s >= t} A[t, s] * do[s]
    """
    B, T, H, K = q.shape
    HV = do.shape[2]
    BT = chunk_size
    assert T % BT == 0

    if HV != H:
        q_hv = q.repeat_interleave(HV // H, dim=2)
        k_hv = k.repeat_interleave(HV // H, dim=2)
    else:
        q_hv, k_hv = q, k

    dv = torch.empty(B, T, HV, do.shape[-1], dtype=do.dtype, device=do.device)
    m = torch.triu(torch.ones(BT, BT, device=do.device))

    for it in range(0, T, BT):
        s, e = it, it + BT
        q_c = q_hv[:, s:e].float()
        k_c = k_hv[:, s:e].float()
        do_c = do[:, s:e].float()

        scores = torch.matmul(k_c.permute(0, 2, 1, 3), q_c.permute(0, 2, 1, 3).transpose(-1, -2)) * scale
        if g is not None:
            g_c = g[:, s:e].float().permute(0, 2, 1)  # [B, HV, BT]
            gdiff = g_c[:, :, None, :] - g_c[:, :, :, None]  # g[s] - g[t]
            scores = scores * torch.exp2(gdiff.masked_fill(~m.bool(), 0.0))
        scores = scores * m

        dv_c = torch.matmul(scores, do_c.permute(0, 2, 1, 3))
        dv[:, s:e] = dv_c.permute(0, 2, 1, 3).to(do.dtype)

    return dv


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'D', 'use_g', 'dtype'),
    [
        pytest.param(B, T, H, HV, D, use_g, dtype,
                     id=f"B{B}-T{T}-H{H}-HV{HV}-D{D}-use_g{use_g}-{dtype}")
        for (B, T, H, HV, D, use_g, dtype) in [
            (2, 128, 2, 2, 64, True, torch.bfloat16),
            (2, 128, 2, 4, 64, True, torch.bfloat16),
            (1, 256, 4, 4, 32, True, torch.float16),
            (2, 128, 2, 2, 64, False, torch.bfloat16),
        ]
    ],
)
def test_chunk_bwd_dv_local(B: int, T: int, H: int, HV: int, D: int, use_g: bool, dtype: torch.dtype):
    torch.manual_seed(42)
    BT = 64
    scale = D ** -0.5
    q = torch.randn(B, T, H, D, dtype=dtype, device=device)
    k = torch.randn(B, T, H, D, dtype=dtype, device=device)
    do = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    g = torch.randn(B, T, HV, dtype=torch.float32, device=device) * 0.1 if use_g else None

    ref = chunk_bwd_dv_local_ref(q, k, do, g, scale, BT)
    tri = chunk_bwd_dv_local(q=q, k=k, do=do, g=g, scale=scale, chunk_size=BT)

    assert_close('dv', ref, tri, 0.005)


@pytest.mark.skipif(not IS_NVIDIA_BLACKWELL, reason='Blackwell determinism regression')
@pytest.mark.parametrize('kernel', ['fwd_o', 'bwd_dv_local'])
def test_chunk_o_deterministic(kernel: str, monkeypatch):
    from fla.ops.common import chunk_o
    from fla.ops.utils import cache, chunk_local_cumsum, prepare_chunk_indices

    monkeypatch.setattr(cache, 'FLA_CACHE_MODE', cache.FlaCacheMode.DISABLED)
    torch.manual_seed(42)
    T, H, D = 8192, 8, 128
    q, k, v = (torch.randn(1, T, H, D, device=device, dtype=torch.bfloat16) for _ in range(3))
    cu_seqlens = torch.tensor([0, 5000, T], dtype=torch.int32, device=device)
    g = chunk_local_cumsum(-torch.rand(1, T, H, device=device), chunk_size=64, cu_seqlens=cu_seqlens)
    if kernel == 'fwd_o':
        h = torch.randn(1, len(prepare_chunk_indices(cu_seqlens, 64)), H, D, D, device=device, dtype=torch.bfloat16) * 0.01
        tuner = chunk_o.chunk_fwd_kernel_o
        def run(): return chunk_fwd_o(q=q, k=k, v=v, h=h, g=g, scale=D ** -0.5, cu_seqlens=cu_seqlens)
    else:
        tuner = chunk_o.chunk_bwd_kernel_dv_local
        def run(): return chunk_bwd_dv_local(q=q, k=k, do=v, g=g, scale=D ** -0.5, cu_seqlens=cu_seqlens)
    while not hasattr(tuner, 'configs'):
        tuner = tuner.fn
    try:
        for config in list(tuner.configs):
            monkeypatch.setattr(tuner, 'configs', [config])
            tuner.cache.clear()
            first = run()
            assert all(torch.equal(first, run()) for _ in range(19)), config
    finally:
        tuner.cache.clear()


def chunk_bwd_dqkwg_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v_new: torch.Tensor,
    do: torch.Tensor,
    h: torch.Tensor,
    dh: torch.Tensor,
    w: torch.Tensor | None,
    dv: torch.Tensor | None,
    g: torch.Tensor | None,
    scale: float,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Torch baseline for the `chunk_bwd_dqkwg` wrapper (gated, state_v_first=False).

    Obtained by reverse-mode autodiff of the forward sub-loss that the kernel
    differentiates:

        o      = chunk_fwd_o(q, k, v_new, h_start, g, scale)   # local output
        h_end  = state_update(h_start, k, v_new, g)            # state at chunk end
        L      = <do, o> + <dh, h_end>

    with `v_new`, `h_start` (= the chunk-start states `h`), `do` and `dh` treated
    as constants. `dh` is the gradient of the total loss w.r.t. the state at the
    END of each chunk (as produced by `chunk_gated_delta_rule_bwd_dhu`), so it
    already folds in all downstream propagation; the kernel only has to backprop
    through the local chunk_fwd_o and the local state update.

    Returns (dq, dk, dw, dg) matching the wrapper's output contract:
        dq, dk : [B, T, H, K]    (summed over the GVA head group)
        dw     : [B, T, HV, K]   (= -dv @ h_start, if w is not None)
        dg     : [B, T, HV]      (gradient w.r.t. the chunk-cumsum gate)
    """
    B, T, H, K = q.shape
    HV = do.shape[2]
    V = v_new.shape[3]
    BT = chunk_size
    assert T % BT == 0
    NT = T // BT

    q_r = q.detach().float().requires_grad_()
    k_r = k.detach().float().requires_grad_()
    g_r = g.detach().float().requires_grad_() if g is not None else None

    if HV != H:
        q_hv = q_r.repeat_interleave(HV // H, dim=2)
        k_hv = k_r.repeat_interleave(HV // H, dim=2)
    else:
        q_hv, k_hv = q_r, k_r

    v_new_c = v_new.detach().float()
    h_start = h.detach().float()          # [B, NT, HV, K, V]
    dh_c = dh.detach().float()            # [B, NT, HV, K, V], dL/d(state at chunk end)
    do_c = do.detach().float()

    # local output (q_hv/k_hv are HV-shaped, so the ref sees H == HV)
    o = chunk_fwd_o_ref(q_hv, k_hv, v_new_c, h_start, g_r, scale, BT)

    # per-chunk state update: h_end[it] = exp2(g_last)*h_start[it] + k^T @ (v_new * exp2(g_last - g))
    h_end = torch.empty(B, NT, HV, K, V, dtype=torch.float32, device=q.device)
    for it in range(NT):
        s, e = it * BT, (it + 1) * BT
        hs = h_start[:, it]               # [B, HV, K, V]
        kc = k_hv[:, s:e]                 # [B, BT, HV, K]
        vc = v_new_c[:, s:e]              # [B, BT, HV, V]
        if g_r is not None:
            gc = g_r[:, s:e]              # [B, BT, HV]
            gl = gc[:, -1]                # [B, HV]
            bv = vc * torch.exp2(gl[:, None, :, None] - gc[:, :, :, None])
            he = hs * torch.exp2(gl)[:, :, None, None]
        else:
            bv = vc
            he = hs
        he = he + torch.einsum('bthk,bthv->bhkv', kc, bv)
        h_end[:, it] = he

    loss = (do_c * o.float()).sum() + (dh_c * h_end).sum()
    vars_ = [q_r, k_r] + ([g_r] if g_r is not None else [])
    grads = torch.autograd.grad(loss, vars_, allow_unused=True)
    dq = grads[0]
    dk = grads[1]
    dg = grads[2] if g_r is not None else None
    # The kernel computes dg via the identity sum(dq*q) - sum(dk*k), which drops the
    # ln2 factor that autodiff through exp2(g) produces. The missing RCP_LN2 is
    # compensated by the orchestration's reverse cumsum (see chunk_gated_delta_rule_bwd),
    # so the per-kernel dg contract is dL/d(g_cumsum) * RCP_LN2.
    if dg is not None:
        dg = dg * RCP_LN2

    # dw = -dv @ h_start (the kernel computes this from the `dv` input; `w` only sets the shape)
    if w is not None and dv is not None:
        du_c = dv.detach().float()        # [B, T, HV, V]
        dw = torch.empty(B, T, HV, K, dtype=torch.float32, device=q.device)
        for it in range(NT):
            s, e = it * BT, (it + 1) * BT
            dw[:, s:e] = -torch.einsum('bthv,bhkv->bthk', du_c[:, s:e], h_start[:, it])
        dw = dw.to(w.dtype)
    else:
        dw = None

    return dq.to(q.dtype), dk.to(k.dtype), dw, dg


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'D', 'use_g', 'use_w', 'dtype'),
    [
        pytest.param(B, T, H, HV, D, use_g, use_w, dtype,
                     id=f"B{B}-T{T}-H{H}-HV{HV}-D{D}-use_g{use_g}-use_w{use_w}-{dtype}")
        for (B, T, H, HV, D, use_g, use_w, dtype) in [
            (2, 128, 2, 2, 64, True, True, torch.bfloat16),
            (2, 128, 2, 4, 64, True, True, torch.bfloat16),
            (1, 256, 4, 4, 32, True, True, torch.float16),
            (2, 128, 2, 2, 64, False, True, torch.bfloat16),
            (2, 128, 2, 2, 64, False, False, torch.bfloat16),
        ]
    ],
)
def test_chunk_bwd_dqkwg(B: int, T: int, H: int, HV: int, D: int, use_g: bool, use_w: bool, dtype: torch.dtype):
    torch.manual_seed(42)
    BT = 64
    NT = T // BT
    scale = D ** -0.5
    q = torch.randn(B, T, H, D, dtype=dtype, device=device)
    k = torch.randn(B, T, H, D, dtype=dtype, device=device)
    v_new = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    do = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    h = torch.randn(B, NT, HV, D, D, dtype=dtype, device=device)
    dh = torch.randn(B, NT, HV, D, D, dtype=dtype, device=device)
    w = torch.randn(B, T, HV, D, dtype=dtype, device=device) if use_w else None
    dv = torch.randn(B, T, HV, D, dtype=dtype, device=device) if use_w else None
    g = torch.randn(B, T, HV, dtype=torch.float32, device=device) * 0.1 if use_g else None

    dq_ref, dk_ref, dw_ref, dg_ref = chunk_bwd_dqkwg_ref(q, k, v_new, do, h, dh, w, dv, g, scale, BT)
    dq_tri, dk_tri, dw_tri, dg_tri = chunk_bwd_dqkwg(
        q=q, k=k, v=v_new, do=do, h=h, dh=dh, w=w, dv=dv, g=g, scale=scale, chunk_size=BT,
    )

    assert_close('dq', dq_ref, dq_tri, 0.006)
    assert_close('dk', dk_ref, dk_tri, 0.006)
    if use_w:
        assert_close('dw', dw_ref, dw_tri, 0.006)
    else:
        assert dw_ref is None and dw_tri is None
    if use_g:
        assert_close('dg', dg_ref, dg_tri, 0.006)
    else:
        assert dg_ref is None and dg_tri is None


@pytest.mark.parametrize(
    ('dtype', 'shift'),
    [
        pytest.param(torch.bfloat16, 0.05, id='bf16-accumulation'),
        pytest.param(torch.float16, 4.5, id='fp16-overflow'),
    ],
)
def test_chunk_bwd_dqkwg_dg_last_fp32_reduction(dtype: torch.dtype, shift: float):
    torch.manual_seed(42)
    B, T, H, HV, D, BT = 1, 128, 2, 2, 128, 64
    NT = T // BT
    scale = D ** -0.5
    q = torch.randn(B, T, H, D, dtype=dtype, device=device) * 0.2
    k = torch.randn(B, T, H, D, dtype=dtype, device=device) * 0.2
    v_new = torch.randn(B, T, HV, D, dtype=dtype, device=device) * 0.2
    do = torch.randn(B, T, HV, D, dtype=dtype, device=device) * 0.2
    h = (torch.randn(B, NT, HV, D, D, dtype=torch.float32, device=device) + shift).to(dtype)
    dh = (torch.randn(B, NT, HV, D, D, dtype=torch.float32, device=device) + shift).to(dtype)
    w = torch.randn(B, T, HV, D, dtype=dtype, device=device) * 0.2
    dv = torch.randn(B, T, HV, D, dtype=dtype, device=device) * 0.2
    g = -torch.rand(B, T, HV, dtype=torch.float32, device=device) * 0.1

    dq_ref, dk_ref, dw_ref, dg_ref = chunk_bwd_dqkwg_ref(q, k, v_new, do, h, dh, w, dv, g, scale, BT)
    dq_tri, dk_tri, dw_tri, dg_tri = chunk_bwd_dqkwg(
        q=q, k=k, v=v_new, do=do, h=h, dh=dh, w=w, dv=dv, g=g, scale=scale, chunk_size=BT,
    )

    assert torch.isfinite(dg_tri).all(), 'dg contains non-finite values'
    assert_close('dq', dq_ref, dq_tri, 0.006)
    assert_close('dk', dk_ref, dk_tri, 0.006)
    assert_close('dw', dw_ref, dw_tri, 0.006)
    assert_close('dg', dg_ref, dg_tri, 0.006)


def gdn_fwd_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor | None,
    h0: torch.Tensor | None,
    scale: float,
    chunk_size: int = 64,
):
    """Full differentiable GDN forward in torch (chains the per-kernel torch
    baselines). Returns (o, final_state, intermediates) so that torch.autograd can
    produce reference gradients for every backward kernel and intermediate."""
    A = chunk_kkt_solve_ref(k, g, beta, chunk_size)
    w, u = recompute_w_u_fwd_ref(k, v, beta, A, g)
    h, v_new, final_state = chunk_gated_delta_rule_fwd_h_ref(k, w, u, g, h0, chunk_size)
    o = chunk_fwd_o_ref(q, k, v_new, h, g, scale, chunk_size)
    return o, final_state, dict(A=A, w=w, u=u, h=h, v_new=v_new)


def gdn_bwd_autograd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    h0: torch.Tensor | None,
    do: torch.Tensor,
    dht: torch.Tensor | None,
    scale: float,
) -> dict[str, torch.Tensor]:
    """Reference input gradients for the GDN backward, obtained by
    torch.autograd on the gold-standard `naive_recurrent_gated_delta_rule`
    forward (the same reference used by `tests/ops/test_gdn.py`).

    Returns gradients of ``sum(do*o) + sum(dht*final_state)`` w.r.t. the inputs.
    These serve as the ground truth both for the end-to-end backward test and for
    cross-checking the per-kernel backward baselines.
    """
    q_r = q.detach().requires_grad_()
    k_r = k.detach().requires_grad_()
    v_r = v.detach().requires_grad_()
    beta_r = beta.detach().requires_grad_()
    g_r = g.detach().requires_grad_()
    h0_r = h0.detach().requires_grad_() if h0 is not None else None

    H, HV = q.shape[2], v.shape[2]
    # The naive reference does not handle GVA internally; expand q/k to HV heads
    # (as tests/ops/test_gdn.py does). torch.autograd folds the expanded-head
    # gradients back into q_r.grad / k_r.grad automatically.
    gqa = HV // H
    if gqa > 1:
        q_in = q_r.repeat_interleave(gqa, dim=2)
        k_in = k_r.repeat_interleave(gqa, dim=2)
    else:
        q_in, k_in = q_r, k_r

    o, final_state = naive_recurrent_gated_delta_rule(
        q_in, k_in, v_r, beta_r, g_r, scale, h0_r, output_final_state=True,
    )
    loss = (do * o).sum()
    if dht is not None:
        loss = loss + (dht * final_state).sum()
    loss.backward()

    return dict(
        dq=q_r.grad, dk=k_r.grad, dv=v_r.grad, dbeta=beta_r.grad,
        dg=g_r.grad, dh0=h0_r.grad if h0_r is not None else None,
    )


def gdn_gate_bwd_ref(
    g: torch.Tensor,
    A_log: torch.Tensor,
    dyg: torch.Tensor,
    dt_bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Torch baseline for `gdn_gate_bwd_kernel`.

    gate = -exp(A_log) * softplus(g + dt_bias) = yg
    dg       = -exp(A_log) * dyg * sigmoid(g + dt_bias)
    dA_log[h] = sum_t dyg[t, h] * yg[t, h]
    dbias[h]  = sum_t dg[t, h]   (if dt_bias is not None)
    """
    x = g.float()
    if dt_bias is not None:
        x = x + dt_bias.float()
    neg_expA = -torch.exp(A_log.float())
    yg = neg_expA * F.softplus(x)
    dg = neg_expA * dyg.float() * torch.sigmoid(x)
    reduce_dims = tuple(range(dyg.ndim - 1))
    dA_log = (dyg.float() * yg).sum(dim=reduce_dims)
    dbias = dg.sum(dim=reduce_dims) if dt_bias is not None else None
    return dg, dA_log, dbias


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'use_bias', 'dtype'),
    [
        pytest.param(B, T, H, use_bias, dtype, id=f"B{B}-T{T}-H{H}-use_bias{use_bias}-{dtype}")
        for (B, T, H, use_bias, dtype) in [
            (2, 128, 4, False, torch.bfloat16),
            (2, 128, 4, True, torch.bfloat16),
            (1, 256, 8, True, torch.float32),
        ]
    ],
)
def test_gdn_gate_bwd(B: int, T: int, H: int, use_bias: bool, dtype: torch.dtype):
    torch.manual_seed(42)
    g = torch.randn(B, T, H, dtype=dtype, device=device)
    A_log = torch.randn(H, dtype=torch.float32, device=device)
    dyg = torch.randn(B, T, H, dtype=dtype, device=device)
    dt_bias = torch.randn(H, dtype=torch.float32, device=device) if use_bias else None

    dg_ref, dA_ref, db_ref = gdn_gate_bwd_ref(g, A_log, dyg, dt_bias)
    dg_tri, dA_tri, db_tri = gdn_gate_bwd(g=g, A_log=A_log, dt_bias=dt_bias, dyg=dyg)

    assert_close('dg', dg_ref.to(dtype), dg_tri, 0.005)
    assert_close('dA_log', dA_ref, dA_tri, 0.005)
    if use_bias:
        assert_close('dt_bias', db_ref.to(dtype), db_tri, 0.005)


def prepare_wy_repr_bwd_ref(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    dw: torch.Tensor,
    du: torch.Tensor,
    g: torch.Tensor | None = None,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Torch baseline for the `prepare_wy_repr_bwd` wrapper (state_v_first=False).

    The kernel is the exact backward of `recompute_w_u_fwd`, including the gradient
    through the WY inverse ``A = (I + L)^{-1}`` (which depends on k, beta, g). We
    therefore recompute the *true* A from (k, g, beta) and let reverse-mode
    autodiff flow through it:

        A      = (I + L(k, g, beta))^{-1}
        w, u   = recompute_w_u_fwd(k, v, beta, A, g)
        L_loss = <dw, w> + <du, u>
        dk, dv, dbeta = autograd(L_loss, [k, v, beta])

    The passed `A` is intentionally not used for the gradient (the kernel likewise
    assumes A is the true inverse of (I + L)); the test feeds the same true A to
    the kernel so the forward values agree. Returns (dk, dv, dbeta) matching the
    wrapper's output contract: dk is summed over the GVA head group.
    """
    k_r = k.detach().float().requires_grad_()
    v_r = v.detach().float().requires_grad_()
    beta_r = beta.detach().float().requires_grad_()
    g_r = g.detach().float().requires_grad_() if g is not None else None

    # true WY inverse, differentiable w.r.t. k, beta, g
    A_r = chunk_kkt_solve_ref(k_r, g_r, beta_r, chunk_size)
    w, u = recompute_w_u_fwd_ref(k_r, v_r, beta_r, A_r, g_r)

    loss = (dw.detach().float() * w.float()).sum() + (du.detach().float() * u.float()).sum()
    dk, dv, db = torch.autograd.grad(loss, [k_r, v_r, beta_r])
    return dk.to(k.dtype), dv.to(v.dtype), db


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'D', 'use_g', 'dtype'),
    [
        pytest.param(B, T, H, HV, D, use_g, dtype,
                     id=f"B{B}-T{T}-H{H}-HV{HV}-D{D}-use_g{use_g}-{dtype}")
        for (B, T, H, HV, D, use_g, dtype) in [
            (2, 128, 2, 2, 64, True, torch.bfloat16),
            (2, 128, 2, 4, 64, True, torch.bfloat16),
            (1, 256, 4, 4, 32, True, torch.float16),
            (2, 128, 2, 2, 64, False, torch.bfloat16),
            (2, 128, 2, 4, 64, False, torch.bfloat16),
            (1, 128, 1, 1, 64, False, torch.bfloat16),
        ]
    ],
)
def test_prepare_wy_repr_bwd(B: int, T: int, H: int, HV: int, D: int, use_g: bool, dtype: torch.dtype):
    torch.manual_seed(42)
    BT = 64
    k = torch.randn(B, T, H, D, dtype=dtype, device=device)
    # normalize k so the (I + L) inverse is well-conditioned (production always
    # L2-normalizes q/k before the op, as in test_gdn_full_bwd); random k makes
    # the inverse ill-conditioned and blows up autodiff through it.
    k = F.normalize(k, p=2, dim=-1)
    v = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    beta = torch.rand(B, T, HV, dtype=dtype, device=device).sigmoid()
    g = torch.randn(B, T, HV, dtype=torch.float32, device=device) * 0.1 if use_g else None
    # the kernel's backward assumes A is the true (I + L)^{-1}; feed the true A so
    # the kernel and the autograd baseline see identical forward values.
    A = chunk_kkt_solve_ref(k, g, beta, BT)
    dw = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    du = torch.randn(B, T, HV, D, dtype=dtype, device=device)

    dk_ref, dv_ref, db_ref = prepare_wy_repr_bwd_ref(k, v, beta, A, dw, du, g, BT)
    dk_tri, dv_tri, db_tri, dg_tri = prepare_wy_repr_bwd(k=k, v=v, beta=beta, A=A, dw=dw, du=du, g=g)

    assert_close('dk', dk_ref, dk_tri, 0.006)
    assert_close('dv', dv_ref, dv_tri, 0.006)
    assert_close('db', db_ref, db_tri, 0.006)
    if use_g:
        assert dg_tri is not None
    else:
        assert dg_tri is None


@pytest.mark.parametrize(
    ('H', 'HV', 'D', 'cu_seqlens', 'use_g', 'dtype'),
    [
        pytest.param(H, HV, D, cu_seqlens, use_g, dtype,
                     id=f"H{H}-HV{HV}-D{D}-cu{cu_seqlens}-use_g{use_g}-{dtype}")
        for (H, HV, D, cu_seqlens, use_g, dtype) in [
            (2, 2, 64, [0, 64, 128], False, torch.bfloat16),
            (2, 4, 64, [0, 128, 256], False, torch.bfloat16),
            (1, 1, 64, [0, 64, 128], False, torch.bfloat16),
            (2, 2, 64, [0, 64, 128], True, torch.bfloat16),
        ]
    ],
)
def test_recompute_w_u_fwd_varlen(
    H: int,
    HV: int,
    D: int,
    cu_seqlens: list[int],
    use_g: bool,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    BT = 64
    cu_seqlens = torch.LongTensor(cu_seqlens).to(device)
    T = cu_seqlens[-1].item()
    k = torch.randn(1, T, H, D, dtype=dtype, device=device)
    v = torch.randn(1, T, HV, D, dtype=dtype, device=device)
    beta = torch.rand(1, T, HV, dtype=dtype, device=device).sigmoid()
    g = torch.randn(1, T, HV, dtype=torch.float32, device=device) * 0.1 if use_g else None
    A = _make_wy_inverse(1, T, HV, BT, dtype)

    w_ref, u_ref = recompute_w_u_fwd_varlen_ref(k, v, beta, A, g, cu_seqlens)
    w_tri, u_tri = recompute_w_u_fwd(k, v, beta, A, g, cu_seqlens=cu_seqlens)

    assert_close('u', u_ref, u_tri, 0.005)
    assert_close('w', w_ref, w_tri, 0.005)


@pytest.mark.parametrize(
    ('H', 'HV', 'D', 'cu_seqlens', 'dtype'),
    [
        pytest.param(H, HV, D, cu_seqlens, dtype,
                     id=f"H{H}-HV{HV}-D{D}-cu{cu_seqlens}-{dtype}")
        for (H, HV, D, cu_seqlens, dtype) in [
            (2, 2, 64, [0, 64, 128], torch.bfloat16),
            (2, 4, 64, [0, 128, 256], torch.bfloat16),
            (1, 1, 64, [0, 64, 128], torch.bfloat16),
        ]
    ],
)
def test_prepare_wy_repr_bwd_varlen(
    H: int,
    HV: int,
    D: int,
    cu_seqlens: list[int],
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    BT = 64
    cu_seqlens = torch.LongTensor(cu_seqlens).to(device)
    T = cu_seqlens[-1].item()
    k = torch.randn(1, T, H, D, dtype=dtype, device=device)
    k = F.normalize(k, p=2, dim=-1)
    v = torch.randn(1, T, HV, D, dtype=dtype, device=device)
    beta = torch.rand(1, T, HV, dtype=dtype, device=device).sigmoid()
    A = chunk_kkt_solve_ref(k, None, beta, BT)
    dw = torch.randn(1, T, HV, D, dtype=dtype, device=device)
    du = torch.randn(1, T, HV, D, dtype=dtype, device=device)

    dk_ref, dv_ref, db_ref = prepare_wy_repr_bwd_varlen_ref(
        k, v, beta, A, dw, du, None, cu_seqlens, BT,
    )
    dk_tri, dv_tri, db_tri, dg_tri = prepare_wy_repr_bwd(
        k=k, v=v, beta=beta, A=A, dw=dw, du=du, g=None, cu_seqlens=cu_seqlens,
    )

    assert_close('dk', dk_ref, dk_tri, 0.006)
    assert_close('dv', dv_ref, dv_tri, 0.006)
    assert_close('db', db_ref, db_tri, 0.006)
    assert dg_tri is None


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'D', 'use_h0', 'dtype'),
    [
        pytest.param(B, T, H, HV, D, use_h0, dtype,
                     id=f"B{B}-T{T}-H{H}-HV{HV}-D{D}-use_h0{use_h0}-{dtype}")
        for (B, T, H, HV, D, use_h0, dtype) in [
            (2, 128, 2, 2, 64, True, torch.bfloat16),
            (2, 128, 2, 4, 64, False, torch.bfloat16),
            (1, 128, 4, 4, 32, True, torch.float16),
        ]
    ],
)
def test_gdn_full_bwd(
    B: int,
    T: int,
    H: int,
    HV: int,
    D: int,
    use_h0: bool,
    dtype: torch.dtype,
):
    """Validate the full GDN backward pipeline against torch-fwd + autograd.

    This is the same reference style as `tests/ops/test_gdn.py` (torch forward
    + autograd), and is used here as the ground truth to (a) validate the whole
    backward pipeline end-to-end and (b) cross-check the per-kernel backward
    baselines. A real Triton kernel bug (e.g. the prepare_wy_repr_bwd issue from
    #984) shows up here as a mismatched input gradient.
    """
    torch.manual_seed(42)
    scale = D ** -0.5
    q = torch.randn(B, T, H, D, dtype=dtype, device=device)
    k = torch.randn(B, T, H, D, dtype=dtype, device=device)
    v = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    beta = torch.rand(B, T, HV, dtype=dtype, device=device).sigmoid()
    g = _make_gate(B, T, HV)
    h0 = torch.randn(B, HV, D, D, dtype=torch.float32, device=device) if use_h0 else None
    do = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    dht = torch.randn(B, HV, D, D, dtype=torch.float32, device=device)

    # match tests/ops/test_gdn.py: L2-normalize q and k before the op so the
    # gradients are comparable and the chunk-kernel inputs stay bounded.
    q = F.normalize(q, p=2, dim=-1)
    k = F.normalize(k, p=2, dim=-1)

    ref = gdn_bwd_autograd(q, k, v, beta, g, h0, do, dht, scale)

    q_t = q.detach().requires_grad_()
    k_t = k.detach().requires_grad_()
    v_t = v.detach().requires_grad_()
    beta_t = beta.detach().requires_grad_()
    g_t = g.detach().requires_grad_()
    h0_t = h0.detach().requires_grad_() if h0 is not None else None
    o, final_state = chunk_gated_delta_rule(
        q_t, k_t, v_t, g_t, beta_t, scale, h0_t, output_final_state=True,
    )
    loss = (do * o).sum() + (dht * final_state).sum()
    loss.backward()

    assert_close('dq', ref['dq'].to(dtype), q_t.grad, 0.006)
    assert_close('dk', ref['dk'].to(dtype), k_t.grad, 0.008)
    assert_close('dv', ref['dv'].to(dtype), v_t.grad, 0.006)
    assert_close('dbeta', ref['dbeta'].to(dtype), beta_t.grad, 0.008)
    assert_close('dg', ref['dg'].to(dtype), g_t.grad, 0.008)
    if use_h0:
        assert_close('dh0', ref['dh0'], h0_t.grad, 0.006)


def chunk_gated_delta_rule_bwd_dhu_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor | None,
    h0: torch.Tensor | None,
    do: torch.Tensor,
    dht: torch.Tensor | None,
    dv_local: torch.Tensor,
    scale: float,
    chunk_size: int = 64,
    gk: torch.Tensor | None = None,
    state_v_first: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Torch baseline for `chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64`.

    The kernel's `dh` is the gradient w.r.t. the chunk-*end* states, produced by a
    reverse recurrence that autodiff on the forward states cannot reproduce
    directly (the reverse-pass gradient flows through a running accumulator, not
    through the stored forward states). We therefore evaluate that same reverse
    recurrence in plain torch:

        b_dh = dht
        for it = NT-1 ... 0:
            dh[it]  = b_dh
            b_dv    = (k[it] @ b_dh) * exp2(g_last[it] - g[it]) + dv_local[it]
            dv2[it] = b_dv
            b_dh    = b_dh * exp2(g_last[it]) [* exp2(gk_last[it])]
                      + (q_gated[it]^T @ do[it]) * scale
                      - w[it]^T @ b_dv
        dh0   = b_dh

    With `state_v_first=True`, `b_dh`/`dh`/`dht`/`dh0` are `[..., V, K]` and the
    contractions are transposed accordingly. `gk` is the per-key vector gate
    `[B, T, HV, K]`. `u` is unused (the kernel consumes `dv_local`) and kept only
    for a uniform call signature.
    """
    del u  # unused: the kernel differentiates w.r.t. dv_local, not u
    B, T, H, K = k.shape
    HV = do.shape[2]
    V = do.shape[3]
    BT = chunk_size
    assert T % BT == 0
    NT = T // BT

    if HV != H:
        q_hv = q.float().repeat_interleave(HV // H, dim=2)
        k_hv = k.float().repeat_interleave(HV // H, dim=2)
    else:
        q_hv = q.float()
        k_hv = k.float()
    w_f = w.float()
    do_f = do.float()
    dv_f = dv_local.float()
    g_f = g.float() if g is not None else None
    gk_f = gk.float() if gk is not None else None

    if state_v_first:
        dh = torch.zeros(B, NT, HV, V, K, dtype=torch.float32, device=k.device)
        dh_shape = (B, HV, V, K)
        kdh_eq, qdo_eq, wdv_eq = 'bthk,bhvk->bthv', 'bthk,bthv->bhvk', 'bthk,bthv->bhvk'
    else:
        dh = torch.zeros(B, NT, HV, K, V, dtype=torch.float32, device=k.device)
        dh_shape = (B, HV, K, V)
        kdh_eq, qdo_eq, wdv_eq = 'bthk,bhkv->bthv', 'bthk,bthv->bhkv', 'bthk,bthv->bhkv'
    dv2 = torch.zeros(B, T, HV, V, dtype=torch.float32, device=k.device)
    if dht is not None:
        b_dh = dht.float().clone()
    else:
        b_dh = torch.zeros(*dh_shape, dtype=torch.float32, device=k.device)

    for it in range(NT - 1, -1, -1):
        s, e = it * BT, (it + 1) * BT
        dh[:, it] = b_dh
        q_c = q_hv[:, s:e]            # [B, BT, HV, K]
        k_c = k_hv[:, s:e]            # [B, BT, HV, K]
        w_c = w_f[:, s:e]             # [B, BT, HV, K]
        do_c = do_f[:, s:e]           # [B, BT, HV, V]
        dv_c = dv_f[:, s:e]           # [B, BT, HV, V]
        kdh = torch.einsum(kdh_eq, k_c, b_dh)   # [B, BT, HV, V]
        if g_f is not None:
            g_c = g_f[:, s:e]         # [B, BT, HV]
            g_last = g_c[:, -1]       # [B, HV]
            b_dv = kdh * torch.exp2(g_last[:, None, :, None] - g_c[:, :, :, None]) + dv_c
            q_gated = q_c * torch.exp2(g_c)[:, :, :, None]
            b_dh = b_dh * torch.exp2(g_last)[:, :, None, None]
        else:
            b_dv = kdh + dv_c
            q_gated = q_c
        dv2[:, s:e] = b_dv
        if gk_f is not None:
            gk_last = torch.exp2(gk_f[:, e - 1])  # [B, HV, K]
            if state_v_first:
                b_dh = b_dh * gk_last[:, :, None, :]
            else:
                b_dh = b_dh * gk_last[:, :, :, None]
        b_dh = b_dh + torch.einsum(qdo_eq, q_gated, do_c) * scale
        b_dh = b_dh - torch.einsum(wdv_eq, w_c, b_dv)

    dh0 = b_dh if h0 is not None else None
    return dh, dh0, dv2


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'D', 'use_h0', 'use_g', 'dtype'),
    [
        pytest.param(B, T, H, HV, D, use_h0, use_g, dtype,
                     id=f"B{B}-T{T}-H{H}-HV{HV}-D{D}-use_h0{use_h0}-use_g{use_g}-{dtype}")
        for (B, T, H, HV, D, use_h0, use_g, dtype) in [
            (2, 128, 2, 2, 64, True, True, torch.bfloat16),
            (2, 128, 2, 4, 64, False, True, torch.bfloat16),
            (1, 256, 4, 4, 32, True, True, torch.float16),
            (2, 128, 2, 2, 64, True, False, torch.bfloat16),
            (1, 128, 2, 2, 96, True, True, torch.bfloat16),
            (1, 128, 2, 2, 100, True, False, torch.float16),
            # fp32 keys wider than 128 need a config that fits Ampere's shared memory
            (1, 128, 2, 2, 192, True, True, torch.float32),
            (1, 128, 2, 2, 256, True, True, torch.float32),
        ]
    ],
)
def test_chunk_gated_delta_rule_bwd_dhu(
    B: int,
    T: int,
    H: int,
    HV: int,
    D: int,
    use_h0: bool,
    use_g: bool,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    BT = 64
    scale = D ** -0.5
    q = torch.randn(B, T, H, D, dtype=dtype, device=device)
    k = torch.randn(B, T, H, D, dtype=dtype, device=device)
    w = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    u = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    do = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    g = _make_gate(B, T, HV) if use_g else None
    h0 = torch.randn(B, HV, D, D, dtype=torch.float32, device=device) if use_h0 else None
    dht = torch.randn(B, HV, D, D, dtype=torch.float32, device=device)

    # the kernel takes dv_local as input; compute it via its own baseline
    dv_local = chunk_bwd_dv_local_ref(q, k, do, g, scale, BT)
    dh_ref, dh0_ref, dv2_ref = chunk_gated_delta_rule_bwd_dhu_ref(
        q, k, w, u, g, h0, do, dht, dv_local, scale, BT,
    )
    dh_tri, dh0_tri, dv2_tri = chunk_gated_delta_rule_bwd_dhu(
        q=q, k=k, w=w, g=g, h0=h0, dht=dht, do=do, dv=dv_local, scale=scale, chunk_size=BT,
    )

    assert_close('dh', dh_ref.to(dtype), dh_tri, 0.006)
    assert_close('dv2', dv2_ref.to(dtype), dv2_tri, 0.006)
    if use_h0:
        assert_close('dh0', dh0_ref, dh0_tri, 0.006)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'K', 'V', 'use_g', 'use_gk', 'dtype'),
    [
        pytest.param(
            B, T, H, HV, K, V, use_g, use_gk, dtype,
            id=f"B{B}-T{T}-H{H}-HV{HV}-K{K}-V{V}-g{use_g}-gk{use_gk}-{dtype}",
        )
        for (B, T, H, HV, K, V, use_g, use_gk, dtype) in [
            # K=V=256 + state_v_first + USE_GK so K-slabs 3/4 actually run
            (1, 128, 1, 1, 256, 256, False, True, torch.bfloat16),
            # K=V=192 fp32 + state_v_first exercises 3 K-slabs in fp32
            (1, 128, 1, 1, 192, 192, True, False, torch.float32),
            # asymmetric non-power-of-2 K > V + GVA + state_v_first + USE_G
            (2, 128, 2, 4, 100, 60, True, False, torch.bfloat16),
            # asymmetric non-power-of-2 K < V + state_v_first + USE_GK
            (2, 128, 2, 2, 60, 100, False, True, torch.float16),
        ]
    ],
)
def test_chunk_gated_delta_rule_bwd_dhu_k256_state_v_first_gk(
    B: int,
    T: int,
    H: int,
    HV: int,
    K: int,
    V: int,
    use_g: bool,
    use_gk: bool,
    dtype: torch.dtype,
):
    """Exercise state_v_first=True across K-slabs 3/4, asymmetric K != V, and both g/gk gates."""
    torch.manual_seed(42)
    BT = 64
    scale = K ** -0.5
    q = torch.randn(B, T, H, K, dtype=dtype, device=device)
    k = torch.randn(B, T, H, K, dtype=dtype, device=device)
    w = torch.randn(B, T, HV, K, dtype=dtype, device=device)
    u = torch.randn(B, T, HV, V, dtype=dtype, device=device)
    do = torch.randn(B, T, HV, V, dtype=dtype, device=device)
    g = _make_gate(B, T, HV) if use_g else None
    gk = torch.randn(B, T, HV, K, dtype=torch.float32, device=device) * 0.1 if use_gk else None
    h0 = torch.randn(B, HV, V, K, dtype=torch.float32, device=device)
    dht = torch.randn(B, HV, V, K, dtype=torch.float32, device=device)

    dv_local = torch.randn(B, T, HV, V, dtype=dtype, device=device)
    dh_ref, dh0_ref, dv2_ref = chunk_gated_delta_rule_bwd_dhu_ref(
        q, k, w, u, g, h0, do, dht, dv_local, scale, BT,
        gk=gk, state_v_first=True,
    )
    dh_tri, dh0_tri, dv2_tri = chunk_gated_delta_rule_bwd_dhu(
        q=q, k=k, w=w, g=g, gk=gk, h0=h0, dht=dht, do=do, dv=dv_local,
        scale=scale, chunk_size=BT, state_v_first=True,
    )

    assert_close('dh', dh_ref.to(dtype), dh_tri, 0.006)
    assert_close('dv2', dv2_ref.to(dtype), dv2_tri, 0.006)
    assert_close('dh0', dh0_ref, dh0_tri, 0.006)


def test_chunk_gated_delta_rule_bwd_dhu_varlen_many_documents():
    """The backward counterpart of `test_chunk_gated_delta_rule_fwd_h_varlen_many_documents`."""
    torch.manual_seed(42)
    BT, H, HV, D, dtype = 64, 32, 32, 32, torch.bfloat16
    n_docs, doc_len = 2050, 16
    T, split = n_docs * doc_len, n_docs // 2
    scale = D ** -0.5

    cu_seqlens = _uniform_cu_seqlens(n_docs, doc_len)
    q = torch.randn(1, T, H, D, dtype=dtype, device=device)
    k = torch.randn(1, T, H, D, dtype=dtype, device=device)
    w = torch.randn(1, T, HV, D, dtype=dtype, device=device)
    do = torch.randn(1, T, HV, D, dtype=dtype, device=device)
    dv = torch.randn(1, T, HV, D, dtype=dtype, device=device)
    g = torch.randn(1, T, HV, dtype=torch.float32, device=device) * 0.1
    h0 = torch.randn(n_docs, HV, D, D, dtype=torch.float32, device=device)
    dht = torch.randn(n_docs, HV, D, D, dtype=torch.float32, device=device)

    dh_tri, dh0_tri, dv2_tri = chunk_gated_delta_rule_bwd_dhu(
        q=q, k=k, w=w, g=g, h0=h0, dht=dht, do=do, dv=dv, scale=scale,
        cu_seqlens=cu_seqlens, chunk_size=BT,
    )

    halves = [(0, split), (split, n_docs)]
    parts = [
        chunk_gated_delta_rule_bwd_dhu(
            q=q[:, lo * doc_len:hi * doc_len],
            k=k[:, lo * doc_len:hi * doc_len],
            w=w[:, lo * doc_len:hi * doc_len],
            g=g[:, lo * doc_len:hi * doc_len],
            h0=h0[lo:hi],
            dht=dht[lo:hi],
            do=do[:, lo * doc_len:hi * doc_len],
            dv=dv[:, lo * doc_len:hi * doc_len],
            scale=scale,
            cu_seqlens=_uniform_cu_seqlens(hi - lo, doc_len),
            chunk_size=BT,
        )
        for lo, hi in halves
    ]

    assert_close('dh', torch.cat([p[0] for p in parts], dim=1), dh_tri, 0.006)
    assert_close('dh0', torch.cat([p[1] for p in parts], dim=0), dh0_tri, 0.006)
    assert_close('dv2', torch.cat([p[2] for p in parts], dim=1), dv2_tri, 0.006)
