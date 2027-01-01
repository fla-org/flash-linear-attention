# Copyright (c) 2023-2027, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import os

import numpy as np
import pytest
import torch
import triton

from fla.ops.log_linear_attn import chunk_log_linear_attn
from fla.ops.log_linear_attn.chunk import chunkwise_bwd_kernel_dkg
from fla.ops.log_linear_attn.naive import naive_log_linear_attn
from fla.utils import assert_close, device, device_platform


@pytest.mark.parametrize(
    ("B", "T", "G", "H", "D", "dtype", "scale"),
    [
        pytest.param(*test, id="B{}-T{}-G{}-H{}-D{}-{}-scale{}".format(*test))
        for test in [
            (2, 1024, 1, 8, 128, torch.float32, 1.0),
            (4, 2048, 1, 8, 64, torch.float32, 1.0),
            (2, 70, 2, 4, 64, torch.float32, None),
            (1, 130, 4, 4, 128, torch.float32, 0.37),
            (1, 63, 2, 4, 64, torch.float32, 1.0),
        ]
    ],
)
@pytest.mark.skipif(device_platform == "intel", reason="Intel Triton Failure")
def test_chunk(
    B: int,
    T: int,
    G: int,
    H: int,
    D: int,
    dtype: torch.dtype,
    scale: float | None,
):
    torch.manual_seed(42)
    os.environ["TRITON_F32_DEFAULT"] = "ieee"

    L = int(np.ceil(np.log2(T))) + 1
    x = torch.randn(B, T, H, D, dtype=dtype, device=device)
    dt = torch.nn.functional.softplus(
        torch.randn(B, T, H, dtype=torch.float32, device=device) - 4,
    )
    a = -torch.exp(torch.rand(H, dtype=torch.float32, device=device))
    q = torch.randn(B, T, G, D, dtype=dtype, device=device)
    k = torch.randn(B, T, G, D, dtype=dtype, device=device)
    level_scales = torch.randn(B, T, H, L, dtype=dtype, device=device)
    v = (x * dt.unsqueeze(-1)).to(dtype=dtype)
    g = a * dt

    kwargs = {} if scale == 1.0 else {"scale": scale}
    out, _ = chunk_log_linear_attn(q, k, v, g, level_scales, **kwargs)

    ref = naive_log_linear_attn(q, k, v, g, level_scales, scale=scale)

    assert_close("o", ref, out, 0.004)


@pytest.mark.parametrize(
    ("varlen", "prefix_lengths", "G", "H"),
    [
        pytest.param(False, [64, 64], 1, 1, id="dense-aligned"),
        pytest.param(False, [70, 70], 2, 4, id="dense-partial"),
        pytest.param(True, [64, 128], 4, 4, id="varlen-aligned"),
        pytest.param(True, [64, 70, 75, 128], 2, 4, id="varlen-mixed"),
        pytest.param(True, [63, 65], 1, 1, id="varlen-tile-edges"),
    ],
)
@pytest.mark.skipif(device_platform == "intel", reason="Intel Triton Failure")
def test_chunk_initial_state(varlen: bool, prefix_lengths: list[int], G: int, H: int):
    torch.manual_seed(42)
    K, V, L = 64, 32, 15
    sequences = [
        (
            torch.randn(1, length + 1, G, K, dtype=torch.float32, device=device),
            torch.randn(1, length + 1, G, K, dtype=torch.float32, device=device),
            torch.randn(1, length + 1, H, V, dtype=torch.float32, device=device),
            -torch.rand(1, length + 1, H, dtype=torch.float32, device=device),
            torch.rand(1, length + 1, H, L, dtype=torch.float32, device=device),
        )
        for length in prefix_lengths
    ]
    cat_dim = 1 if varlen else 0
    prefix = tuple(torch.cat([x[index][:, :length] for x, length in zip(sequences, prefix_lengths)], cat_dim)
                   for index in range(len(sequences[0])))
    new_tokens = tuple(torch.cat([x[index][:, length:] for x, length in zip(sequences, prefix_lengths)], cat_dim)
                       for index in range(len(sequences[0])))
    prefix_cu_seqlens = (
        torch.tensor([0, *prefix_lengths], dtype=torch.long, device=device).cumsum(0) if varlen else None
    )
    decode_cu_seqlens = torch.arange(len(sequences) + 1, dtype=torch.long, device=device) if varlen else None

    _, state = chunk_log_linear_attn(
        *prefix,
        output_final_state=True,
        cu_seqlens=prefix_cu_seqlens,
    )
    torch.testing.assert_close(state.offsets, state.offsets.new_tensor(prefix_lengths))
    # The next continuation adds the entire cached tile, including its zero tail.
    for index, prev in enumerate((state.q_prev, state.k_prev, state.v_prev, state.g_prev, state.level_scales_prev)):
        expected_tile = torch.zeros_like(prev)
        for i, length in enumerate(prefix_lengths):
            remainder = length % 64
            expected_tile[i, :remainder] = sequences[i][index][0, length - remainder:length]
        torch.testing.assert_close(prev, expected_tile, atol=0, rtol=0)

    suffix, _ = chunk_log_linear_attn(
        *new_tokens,
        initial_state=state,
        cu_seqlens=decode_cu_seqlens,
    )

    expected = [naive_log_linear_attn(*sequence)[:, -1:] for sequence in sequences]

    assert_close("suffix", torch.cat(expected, dim=cat_dim), suffix, 0.004)


@pytest.mark.parametrize(
    ("B", "T", "G", "H", "D", "dtype", "scale"),
    [
        pytest.param(*test, id="B{}-T{}-G{}-H{}-D{}-{}-scale{}".format(*test))
        for test in [
            (2, 512, 1, 8, 64, torch.float32, 1.0),
            (2, 1024, 1, 8, 128, torch.float32, 1.0),
            (2050, 1, 2, 32, 64, torch.float32, 1.0),
            (1, 64, 2, 4, 64, torch.bfloat16, 1.0),
            (1, 897, 2, 4, 64, torch.float32, 1.0),
            (2, 70, 2, 4, 64, torch.float32, None),
            (1, 130, 4, 4, 128, torch.float32, 0.37),
            (1, 63, 2, 4, 64, torch.float32, 1.0),
        ]
    ],
)
@pytest.mark.skipif(device_platform == "intel", reason="Intel Triton Failure")
def test_chunk_bwd(
    B: int,
    T: int,
    G: int,
    H: int,
    D: int,
    dtype: torch.dtype,
    scale: float | None,
):
    torch.manual_seed(42)
    os.environ["TRITON_F32_DEFAULT"] = "ieee"

    L = max(7, int(np.ceil(np.log2(T))) + 1)
    x = torch.randn(B, T, H, D, dtype=dtype, device=device)
    dt = torch.nn.functional.softplus(
        torch.randn(B, T, H, dtype=torch.float32, device=device) - 4,
    )
    a = -torch.exp(torch.rand(H, dtype=torch.float32, device=device))
    q = torch.randn(B, T, G, D, dtype=dtype, device=device)
    k = torch.randn(B, T, G, D, dtype=dtype, device=device)
    level_scales = torch.randn(B, T, H, L, dtype=dtype, device=device)
    v = (x * dt.unsqueeze(-1)).to(dtype=dtype)
    g = a * dt
    do = torch.randn_like(v)
    q, k, v, g, level_scales = map(lambda x: x.to(device).requires_grad_(), (q, k, v, g, level_scales))

    kwargs = {} if scale == 1.0 else {"scale": scale}
    out, _ = chunk_log_linear_attn(q, k, v, g, level_scales, **kwargs)
    (out * do).sum().backward()
    tri_dq, tri_dk, tri_dv, tri_dg, tri_dl = q.grad, k.grad, v.grad, g.grad, level_scales.grad
    q.grad = k.grad = v.grad = g.grad = level_scales.grad = None

    ref = naive_log_linear_attn(q.float(), k.float(), v.float(), g, level_scales.float(), scale=scale)
    (ref * do).sum().backward()
    ref_dq, ref_dk, ref_dv, ref_dg, ref_dl = q.grad, k.grad, v.grad, g.grad, level_scales.grad

    assert_close("o", ref, out, 0.004)
    assert_close("dq", ref_dq, tri_dq, 0.007)
    assert_close("dk", ref_dk, tri_dk, 0.008)
    assert_close("dv", ref_dv, tri_dv, 0.007)
    assert_close("dg", ref_dg, tri_dg, 0.015)
    assert_close("dl", ref_dl, tri_dl, 0.015)


@pytest.mark.skipif(device_platform == "intel", reason="Intel Triton Failure")
def test_chunk_non_power_of_two_k():
    """K divisible by 64 but not a power of two must work for state I/O and backward."""
    torch.manual_seed(42)
    os.environ["TRITON_F32_DEFAULT"] = "ieee"

    B, T, G, H, K, V = 1, 130, 1, 2, 192, 32
    L = max(7, int(np.ceil(np.log2(T))) + 1)
    dtype = torch.float32
    x = torch.randn(B, T, H, V, dtype=dtype, device=device)
    dt = torch.nn.functional.softplus(
        torch.randn(B, T, H, dtype=torch.float32, device=device) - 4,
    )
    a = -torch.exp(torch.rand(H, dtype=torch.float32, device=device))
    q = torch.randn(B, T, G, K, dtype=dtype, device=device)
    k = torch.randn(B, T, G, K, dtype=dtype, device=device)
    level_scales = torch.randn(B, T, H, L, dtype=dtype, device=device)
    v = (x * dt.unsqueeze(-1)).to(dtype=dtype)
    g = a * dt

    out_final, _ = chunk_log_linear_attn(q, k, v, g, level_scales, output_final_state=True)
    ref_o = naive_log_linear_attn(q, k, v, g, level_scales)
    assert_close("o_final", ref_o, out_final, 0.004)

    prefix_len = 70
    _, state = chunk_log_linear_attn(
        q[:, :prefix_len], k[:, :prefix_len], v[:, :prefix_len],
        g[:, :prefix_len], level_scales[:, :prefix_len],
        output_final_state=True,
    )
    suffix, _ = chunk_log_linear_attn(
        q[:, prefix_len:], k[:, prefix_len:], v[:, prefix_len:],
        g[:, prefix_len:], level_scales[:, prefix_len:],
        initial_state=state,
    )
    assert_close("suffix", ref_o[:, prefix_len:], suffix, 0.004)

    q, k, v, g, level_scales = map(lambda x: x.requires_grad_(), (q, k, v, g, level_scales))
    do = torch.randn_like(v)
    out, _ = chunk_log_linear_attn(q, k, v, g, level_scales)
    (out * do).sum().backward()
    tri_dq, tri_dk, tri_dv, tri_dg, tri_dl = q.grad, k.grad, v.grad, g.grad, level_scales.grad
    q.grad = k.grad = v.grad = g.grad = level_scales.grad = None

    ref = naive_log_linear_attn(q.float(), k.float(), v.float(), g, level_scales.float())
    (ref * do).sum().backward()
    ref_dq, ref_dk, ref_dv, ref_dg, ref_dl = q.grad, k.grad, v.grad, g.grad, level_scales.grad

    assert_close("o", ref, out, 0.004)
    assert_close("dq", ref_dq, tri_dq, 0.007)
    assert_close("dk", ref_dk, tri_dk, 0.008)
    assert_close("dv", ref_dv, tri_dv, 0.007)
    assert_close("dg", ref_dg, tri_dg, 0.015)
    assert_close("dl", ref_dl, tri_dl, 0.015)


@pytest.mark.parametrize(
    ("G", "H", "D", "cu_seqlens", "dtype", "scale"),
    [
        pytest.param(*test, id="G{}-H{}-D{}-cu_seqlens{}-{}-scale{}".format(*test))
        for test in [
            (1, 4, 64, [0, 15], torch.float32, None),
            (1, 4, 64, [0, 256, 500, 1000], torch.float32, None),
            (1, 4, 128, [0, 15, 100, 300, 1200, 2000], torch.float32, None),
            (2, 4, 64, [0, 15, 85, 215], torch.float32, None),
            (2, 4, 64, [0, 1, 65, 68, 327], torch.float32, None),
            (4, 4, 64, [0, 15, 85, 215], torch.float32, 0.37),
        ]
    ],
)
@pytest.mark.skipif(device_platform == "intel", reason="Intel Triton Failure")
@pytest.mark.smoke
def test_chunk_varlen(
    G: int,
    H: int,
    D: int,
    cu_seqlens: list[int],
    dtype: torch.dtype,
    scale: float | None,
):
    torch.manual_seed(42)
    os.environ["TRITON_F32_DEFAULT"] = "ieee"

    cu_seqlens = torch.LongTensor(cu_seqlens).to(device)
    T = cu_seqlens[-1].item()

    L = max(7, int(np.ceil(np.log2(T))) + 1)
    x = torch.randn(1, T, H, D, dtype=dtype, device=device)
    dt = torch.nn.functional.softplus(
        torch.randn(1, T, H, dtype=torch.float32, device=device) - 4,
    )
    a = -torch.exp(torch.rand(H, dtype=torch.float32, device=device))
    q = torch.randn(1, T, G, D, dtype=dtype, device=device)
    k = torch.randn(1, T, G, D, dtype=dtype, device=device)
    level_scales = torch.randn(1, T, H, L, dtype=dtype, device=device)
    v = (x * dt.unsqueeze(-1)).to(dtype=dtype)
    g = a * dt

    do = torch.randn_like(v)
    q, k, v, g, level_scales = map(lambda x: x.requires_grad_(), (q, k, v, g, level_scales))
    out, _ = chunk_log_linear_attn(q, k, v, g, level_scales, cu_seqlens=cu_seqlens, scale=scale)
    (out * do).sum().backward()
    tri_dq, tri_dk, tri_dv, tri_dg, tri_dl = q.grad, k.grad, v.grad, g.grad, level_scales.grad
    q.grad = k.grad = v.grad = g.grad = level_scales.grad = None

    o = []
    for i in range(cu_seqlens.shape[0] - 1):
        bos, eos = cu_seqlens[i], cu_seqlens[i + 1]
        v_s = v[:, bos:eos]
        g_s = g[:, bos:eos]
        k_s = k[:, bos:eos]
        q_s = q[:, bos:eos]
        level_scales_s = level_scales[:, bos:eos]

        o.append(naive_log_linear_attn(q_s, k_s, v_s, g_s, level_scales_s, scale=scale))
    ref = torch.cat(o, dim=1)

    assert_close("o", ref, out, 0.004)
    (ref * do).sum().backward()
    assert_close("dq", q.grad, tri_dq, 0.007)
    assert_close("dk", k.grad, tri_dk, 0.008)
    assert_close("dv", v.grad, tri_dv, 0.007)
    assert_close("dg", g.grad, tri_dg, 0.015)
    assert_close("dl", level_scales.grad, tri_dl, 0.015)


@pytest.mark.parametrize(
    ("B", "T", "H", "D", "dtype"),
    [
        pytest.param(*test, id="B{}-T{}-H{}-D{}-{}".format(*test))
        for test in [
            (2, 16, 1, 64, torch.float32),
            (1, 70, 4, 64, torch.float32),
            (1, 200, 4, 64, torch.float32),
            (2, 320, 4, 64, torch.float32),  # divisible by the chunk size: control
        ]
    ],
)
@pytest.mark.skipif(device_platform == "intel", reason="Intel Triton Failure")
def test_chunk_partial_last_chunk(
    B: int,
    T: int,
    H: int,
    D: int,
    dtype: torch.dtype,
):
    """The rows of a last chunk shorter than the chunk size must not read `level_scales`.

    `level_scales` is a view into a longer buffer whose tail is NaN, so any read past its end
    lands on a NaN and shows up in the gradients.
    """
    torch.manual_seed(42)
    os.environ["TRITON_F32_DEFAULT"] = "ieee"

    L = int(np.ceil(np.log2(T))) + 1
    x = torch.randn(B, T, H, D, dtype=dtype, device=device)
    dt = torch.nn.functional.softplus(
        torch.randn(B, T, H, dtype=torch.float32, device=device) - 4,
    )
    a = -torch.exp(torch.rand(H, dtype=torch.float32, device=device))
    q = torch.randn(B, T, 1, D, dtype=dtype, device=device)
    k = torch.randn(B, T, 1, D, dtype=dtype, device=device)
    v = (x * dt.unsqueeze(-1)).to(dtype=dtype)
    g = a * dt
    do = torch.randn_like(v)

    # level_scales sits at the front of a buffer whose tail holds NaN
    numel = B * T * H * L
    buffer = torch.full((numel + 64 * H * L,), float("nan"), dtype=dtype, device=device)
    level_scales = buffer[:numel].view(B, T, H, L)
    level_scales.copy_(torch.randn(B, T, H, L, dtype=dtype, device=device))

    q, k, v, g, level_scales = map(lambda x: x.requires_grad_(), (q, k, v, g, level_scales))

    out, _ = chunk_log_linear_attn(q, k, v, g, level_scales)
    (out * do).sum().backward()

    assert torch.isfinite(out).all(), "forward output is not finite"
    for name, tensor in zip(
        ("dq", "dk", "dv", "dg", "dl"), (q, k, v, g, level_scales),
    ):
        assert torch.isfinite(tensor.grad).all(), (
            f"{name} is not finite: {(~torch.isfinite(tensor.grad)).sum().item()} of "
            f"{tensor.grad.numel()} elements read past the end of level_scales"
        )

    tri_dq, tri_dk, tri_dv, tri_dg, tri_dl = q.grad, k.grad, v.grad, g.grad, level_scales.grad
    q.grad = k.grad = v.grad = g.grad = level_scales.grad = None
    ref = naive_log_linear_attn(q, k, v, g, level_scales)
    assert_close("o", ref, out, 0.004)
    (ref * do).sum().backward()
    assert_close("dq", q.grad, tri_dq, 0.007)
    assert_close("dk", k.grad, tri_dk, 0.008)
    assert_close("dv", v.grad, tri_dv, 0.007)
    assert_close("dg", g.grad, tri_dg, 0.015)
    assert_close("dl", level_scales.grad, tri_dl, 0.015)


@pytest.mark.parametrize(
    ("T", "H", "D"),
    [
        pytest.param(*test, id="T{}-H{}-D{}".format(*test))
        for test in [(70, 4, 64), (200, 4, 64), (128, 4, 64)]
    ],
)
@pytest.mark.skipif(device_platform == "intel", reason="Intel Triton Failure")
def test_chunkwise_bwd_dkg_last_chunk_fold(T: int, H: int, D: int):
    """The chunk-scalar gate gradient must land on the chunk's last LIVE row.

    Driven directly because the wrapper hands the kernel a zero `dg_last` for the only chunk
    that can be partial, which hides the misplaced deposit.  `dh` is zeroed so the fold is the
    kernel's only contribution to `dg`.
    """
    torch.manual_seed(42)
    B, BT = 1, 64
    NT = triton.cdiv(T, BT)

    g = torch.randn(B, T, H, dtype=torch.float32, device=device) * 0.1
    dg = torch.zeros(B, T, H, dtype=torch.float32, device=device)
    dg_last = torch.zeros(B, NT, H, dtype=torch.float32, device=device)
    dg_last[:, NT - 1, :] = 1.0
    dh = torch.zeros(B, NT, H, D, D, dtype=torch.float32, device=device)
    k = torch.zeros(B, T, 1, D, dtype=torch.float32, device=device)
    v = torch.zeros(B, T, H, D, dtype=torch.float32, device=device)
    dk = torch.zeros(B, T, H, D, dtype=torch.float32, device=device)

    chunkwise_bwd_kernel_dkg[(NT * B * H,)](
        dh=dh, k=k, v=v, g=g, dg_last=dg_last, dk=dk, dg=dg, cu_seqlens=None,
        T=T, G=1, H=H, K=D, V=D, L=int(np.ceil(np.log2(T))) + 1, BT=BT, NT=NT,
    )

    ref = torch.zeros_like(dg)
    ref[:, T - 1] = dg_last[:, NT - 1] * torch.exp(g[:, T - 1])
    assert_close("dg", ref, dg, 0.002)


@pytest.mark.parametrize(
    ("B", "T", "G", "H", "D", "varlen"),
    [
        pytest.param(*test, id="B{}-T{}-G{}-H{}-D{}-varlen{}".format(*test))
        for test in [
            (2, 256, 1, 4, 64, False),
            (1, 512, 2, 4, 64, False),
            (1, 210, 2, 4, 64, True),
        ]
    ],
)
@pytest.mark.skipif(device_platform == "intel", reason="Intel Triton Failure")
def test_chunk_bf16_fp32_level_scales(
    B: int,
    T: int,
    G: int,
    H: int,
    D: int,
    varlen: bool,
):
    """BF16 q/k/v with FP32 level_scales (as produced under BF16 autocast) must compile and match reference."""
    torch.manual_seed(42)
    os.environ["TRITON_F32_DEFAULT"] = "ieee"

    L = max(7, int(np.ceil(np.log2(T))) + 1)
    cu_seqlens = torch.LongTensor([0, 70, T]).to(device) if varlen else None
    x = torch.randn(B, T, H, D, dtype=torch.bfloat16, device=device)
    dt = torch.nn.functional.softplus(
        torch.randn(B, T, H, dtype=torch.float32, device=device) - 4,
    )
    a = -torch.exp(torch.rand(H, dtype=torch.float32, device=device))
    q = torch.randn(B, T, G, D, dtype=torch.bfloat16, device=device)
    k = torch.randn(B, T, G, D, dtype=torch.bfloat16, device=device)
    level_scales = torch.randn(B, T, H, L, dtype=torch.float32, device=device)
    v = (x * dt.unsqueeze(-1)).to(dtype=torch.bfloat16)
    g = a * dt
    do = torch.randn_like(v)

    if not varlen:
        prefix_len = 130
        _, state = chunk_log_linear_attn(
            q[:, :prefix_len], k[:, :prefix_len], v[:, :prefix_len],
            g[:, :prefix_len], level_scales[:, :prefix_len],
            output_final_state=True,
        )
        suffix, _ = chunk_log_linear_attn(
            q[:, prefix_len:], k[:, prefix_len:], v[:, prefix_len:],
            g[:, prefix_len:], level_scales[:, prefix_len:],
            initial_state=state,
        )
        ref_full = naive_log_linear_attn(q.float(), k.float(), v.float(), g, level_scales.float())
        assert_close("suffix", ref_full[:, prefix_len:], suffix, 0.004)

    q, k, v, g, level_scales = map(lambda t: t.requires_grad_(), (q, k, v, g, level_scales))
    out, _ = chunk_log_linear_attn(q, k, v, g, level_scales, cu_seqlens=cu_seqlens)
    (out * do).sum().backward()
    tri_dq, tri_dk, tri_dv, tri_dg, tri_dl = q.grad, k.grad, v.grad, g.grad, level_scales.grad
    assert tri_dl.dtype == torch.float32
    q.grad = k.grad = v.grad = g.grad = level_scales.grad = None

    if varlen:
        ref_parts = []
        for i in range(cu_seqlens.shape[0] - 1):
            bos, eos = cu_seqlens[i], cu_seqlens[i + 1]
            ref_parts.append(
                naive_log_linear_attn(
                    q[:, bos:eos].float(),
                    k[:, bos:eos].float(),
                    v[:, bos:eos].float(),
                    g[:, bos:eos],
                    level_scales[:, bos:eos].float(),
                ),
            )
        ref = torch.cat(ref_parts, dim=1)
    else:
        ref = naive_log_linear_attn(q.float(), k.float(), v.float(), g, level_scales.float())
    (ref * do.float()).sum().backward()

    assert_close("o", ref, out, 0.004)
    assert_close("dq", q.grad, tri_dq, 0.007)
    assert_close("dk", k.grad, tri_dk, 0.008)
    assert_close("dv", v.grad, tri_dv, 0.007)
    assert_close("dg", g.grad, tri_dg, 0.015)
    assert_close("dl", level_scales.grad, tri_dl, 0.015)
