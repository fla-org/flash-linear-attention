# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import importlib
import importlib.util
import inspect
import logging
import math
import os
from functools import wraps
from types import SimpleNamespace
from unittest.mock import create_autospec

import pytest
import torch
import torch.nn.functional as F
import triton

from fla import backends
from fla.ops.kda import chunk_kda, fused_recurrent_kda
from fla.ops.kda.backends import tilelang
from fla.ops.kda.fused_recurrent import fused_recurrent_kda_fwd
from fla.ops.kda.gate import fused_kda_gate, naive_kda_gate, naive_kda_lowerbound_gate
from fla.ops.kda.naive import naive_chunk_kda, naive_recurrent_kda
from fla.ops.utils.cache import FLA_CACHE_MODE
from fla.ops.utils.index import partition_chunk_indices_full_tail
from fla.utils import IS_INTEL_ALCHEMIST, IS_NPU, IS_NVIDIA, IS_NVIDIA_HOPPER, assert_close, device


@pytest.mark.parametrize(
    ("B", "T", "H", "HV", "D", "scale", "gate_logit_normalizer", "dtype"),
    [
        pytest.param(*test, id="B{}-T{}-H{}-HV{}-D{}-scale{}-gate_logit_normalizer{}-{}".format(*test))
        for test in [
            (1, 64, 1, 1, 64, 1, 1, torch.float),
            (2, 512, 3, 3, 60, 1, 1, torch.float),
            (4, 1024, 4, 4, 128, 0.1, 1, torch.float),
            (4, 1024, 4, 4, 128, 1, 10, torch.float),

            (1, 64, 1, 2, 64, 1, 1, torch.float),
            (2, 512, 2, 4, 60, 1, 1, torch.float),
        ]
    ],
)
def test_naive_chunk(B: int, T: int, H: int, HV: int, D: int, scale: float, gate_logit_normalizer: float, dtype: torch.dtype):
    torch.manual_seed(42)
    if IS_INTEL_ALCHEMIST and D > 128:
        pytest.skip(reason="chunk_gated_delta_rule is not supported on alchemist for D>128")

    q = torch.rand(B, T, H, D, dtype=dtype)
    k = torch.rand(B, T, H, D, dtype=dtype)
    v = torch.rand(B, T, HV, D, dtype=dtype)
    g = F.logsigmoid(torch.randn(B, T, HV, D, dtype=torch.float)) / gate_logit_normalizer
    beta = torch.randn(B, T, HV, dtype=dtype).sigmoid()
    h0 = torch.randn(B, HV, D, D, dtype=torch.float32)
    q, k, v, g, beta, h0 = map(lambda x: x.to(device).requires_grad_(True), (q, k, v, g, beta, h0))

    ref, ref_ht = naive_recurrent_kda(
        q=F.normalize(q.clone(), p=2, dim=-1),
        k=F.normalize(k.clone(), p=2, dim=-1),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
    )

    tri, tri_ht = naive_chunk_kda(
        q=F.normalize(q.clone(), p=2, dim=-1),
        k=F.normalize(k.clone(), p=2, dim=-1),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
    )
    assert_close("o", ref, tri, 0.005)
    assert_close("ht", ref_ht, tri_ht, 0.005)


def test_chunk_invalid_chunk_size():
    B, T, H, D = 1, 64, 1, 64
    q = torch.randn(B, T, H, D, dtype=torch.float, device=device)
    k = torch.randn(B, T, H, D, dtype=torch.float, device=device)
    v = torch.randn(B, T, H, D, dtype=torch.float, device=device)
    g = torch.randn(B, T, H, D, dtype=torch.float, device=device)
    beta = torch.randn(B, T, H, dtype=torch.float, device=device)

    with pytest.raises(ValueError, match=r"`chunk_size` must be either 32 or 64"):
        chunk_kda(q, k, v, g, beta, chunk_size=16)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
def test_chunk_graph_grad_accumulation(dtype):
    torch.manual_seed(42)
    q = torch.zeros((1, 1, 1, 32), device=device, dtype=dtype)
    q[..., 0] = 1
    q.requires_grad_()
    k = q.detach().clone().requires_grad_()
    v = torch.ones_like(q, requires_grad=True)
    g = torch.full_like(q, -0.1, dtype=torch.float32)
    beta = torch.ones((1, 1, 1), device=device, dtype=torch.float32)
    cu_seqlens = torch.tensor([0, 1], device=device, dtype=torch.int32)

    outputs = [
        chunk_kda(q=q, k=k, v=v, g=g, beta=beta, scale=scale, cu_seqlens=cu_seqlens, use_graph=True)[0]
        for scale in (2.0, 3.0)
    ]
    sum(o.float().sum() for o in outputs).backward()

    assert_close("dq", q.detach() * 160, q.grad, 0)
    assert_close("dk", k.detach() * 160, k.grad, 0)
    assert_close("dv", torch.full_like(v, 5), v.grad, 0)


@pytest.mark.parametrize(
    ("B", "T", "H", "HV", "D", "scale", "gate_logit_normalizer", "use_qk_l2norm_in_kernel", "dtype"),
    [
        pytest.param(*test, id="B{}-T{}-H{}-HV{}-D{}-scale{}-gate_logit_normalizer{}-use_qk_l2norm{}-{}".format(*test))
        for test in [
            (1, 64, 1, 1, 64, 1, 1, False, torch.float),
            (2, 512, 3, 3, 60, 1, 1, False, torch.float),
            (3, 1000, 4, 4, 100, 0.1, 1, True, torch.float),
            (4, 1024, 4, 4, 128, 0.1, 1, False, torch.float),
            (2, 512, 2, 4, 60, 1, 1, False, torch.float),
            (2, 1024, 2, 8, 128, 0.1, 1, True, torch.float),
            (2, 4, 2, 4, 7, 1, 1, False, torch.float),
            (2, 4, 2, 4, 8, 1, 1, False, torch.bfloat16),
            (2, 4, 2, 4, 9, 1, 1, False, torch.float16),
        ]
    ],
)
def test_fused_recurrent(
    B: int,
    T: int,
    H: int,
    HV: int,
    D: int,
    scale: float,
    gate_logit_normalizer: float,
    use_qk_l2norm_in_kernel: bool,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    if IS_INTEL_ALCHEMIST and D > 128:
        pytest.skip(reason="chunk_gated_delta_rule is not supported on alchemist for D>128")

    q = torch.rand(B, T, H, D, dtype=dtype)
    k = torch.rand(B, T, H, D, dtype=dtype)
    v = torch.rand(B, T, HV, D, dtype=dtype)
    g = F.logsigmoid(torch.randn(B, T, HV, D, dtype=torch.float)) / gate_logit_normalizer
    beta = torch.randn(B, T, HV, dtype=dtype).sigmoid()
    h0 = torch.randn(B, HV, D, D, dtype=torch.float32)
    q, k, v, g, beta, h0 = map(lambda x: x.to(device).requires_grad_(True), (q, k, v, g, beta, h0))

    g_tri = g.clone()
    if triton.next_power_of_2(D) != D:
        # the kernel loads g in next_power_of_2(D) blocks;
        # poison the memory right after g so any read past D shows up as NaN instead of a silent no-op
        buf = torch.full((g.numel() + triton.next_power_of_2(D),), 1e30, dtype=torch.float, device=device)
        g_tri = buf[:g.numel()].view_as(g).copy_(g)

    ref, ref_ht = naive_recurrent_kda(
        q=F.normalize(q.clone(), p=2, dim=-1),
        k=F.normalize(k.clone(), p=2, dim=-1),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
    )

    tri, tri_ht = fused_recurrent_kda(
        q=F.normalize(q.clone(), p=2, dim=-1) if not use_qk_l2norm_in_kernel else q.clone(),
        k=F.normalize(k.clone(), p=2, dim=-1) if not use_qk_l2norm_in_kernel else k.clone(),
        v=v.clone(),
        g=g_tri,
        beta=beta.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )
    assert_close("o", ref, tri, 0.005)
    assert_close("ht", ref_ht, tri_ht, 0.005)


@pytest.mark.smoke
@pytest.mark.parametrize(
    ('packed', 'supplied_output', 'state_v_first'),
    [
        pytest.param(False, False, False, id='dense-allocated'),
        pytest.param(False, True, True, id='dense-supplied'),
        pytest.param(True, False, False, id='packed-zero-tail'),
        pytest.param(True, True, True, id='packed-preserved-tail'),
    ],
)
def test_fused_recurrent_output_buffer(packed, supplied_output, state_v_first):
    torch.manual_seed(42)
    H, HV, K, V = 2, 4, 60, 160
    lengths = [2, 4] if packed else [3, 3]
    capacity = 8 if packed else 6
    q, k = [F.normalize(torch.randn(1, capacity, H, K, device=device), dim=-1).bfloat16() for _ in range(2)]
    v = torch.randn(1, capacity, HV, V, device=device, dtype=torch.bfloat16)
    g = F.logsigmoid(torch.randn(1, capacity, HV, K, device=device))
    beta = torch.rand(1, capacity, HV, device=device, dtype=torch.bfloat16)
    initial_state = torch.randn(2, HV, K, V, device=device)
    expected_output = torch.full_like(v, -3 if supplied_output else 0)
    expected_states = []
    offset = 0
    inputs = dict(q=q, k=k, v=v, g=g, beta=beta)
    for sequence, length in enumerate(lengths):
        output, state = naive_recurrent_kda(
            **{name: tensor[:, offset:offset + length] for name, tensor in inputs.items()},
            initial_state=initial_state[sequence:sequence + 1],
            output_final_state=True,
        )
        expected_output[:, offset:offset + length] = output
        expected_states.append(state)
        offset += length
    if packed:
        inputs['cu_seqlens'] = torch.tensor([0, lengths[0], sum(lengths)], device=device, dtype=torch.int32)
    else:
        inputs = {name: tensor.reshape(2, 3, *tensor.shape[2:]) for name, tensor in inputs.items()}
    out = torch.full_like(inputs['v'], -3) if supplied_output else None
    state_pool = initial_state.transpose(-1, -2).contiguous() if state_v_first else initial_state.clone()
    output, state = fused_recurrent_kda_fwd(
        **inputs,
        initial_state=state_pool,
        output_final_state=True,
        inplace_final_state=False,
        state_v_first=state_v_first,
        out=out,
    )
    if supplied_output and output.data_ptr() != out.data_ptr():
        pytest.fail('The recurrent call replaced the supplied output buffer')
    output = output.reshape_as(expected_output)
    if not torch.isfinite(output).all():
        pytest.fail('The recurrent output contains unwritten or nonfinite values')
    if packed and not torch.equal(output[:, sum(lengths):], expected_output[:, sum(lengths):]):
        pytest.fail('Unused packed output capacity changed')
    if not torch.equal(state_pool.transpose(-1, -2) if state_v_first else state_pool, initial_state):
        pytest.fail('Out-of-place recurrence changed the input state')
    assert_close('o', expected_output, output, 0.005)
    assert_close('ht', torch.cat(expected_states), state.transpose(-1, -2) if state_v_first else state, 0.005)


@pytest.mark.parametrize('state_v_first', [False, True], ids=['kv', 'vk'])
def test_fused_recurrent_empty_varlen_state(state_v_first):
    torch.manual_seed(42)
    N, T, H, D = 3, 3, 1, 16
    q = torch.rand(1, T, H, D, device=device)
    k = torch.rand(1, T, H, D, device=device)
    v = torch.rand(1, T, H, D, device=device)
    g = F.logsigmoid(torch.randn(1, T, H, D, device=device))
    beta = torch.rand(1, T, H, device=device)
    h0 = torch.randn(N, H, D, D, device=device)
    if state_v_first:
        h0 = h0.transpose(-1, -2).contiguous()
    h0_ref = h0.clone()
    cu_seqlens = torch.tensor([0, 1, 1, T], dtype=torch.long, device=device)

    for initial_state in (None, h0):
        _, ht = fused_recurrent_kda(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=initial_state,
            output_final_state=True,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
        )
        expected = torch.zeros_like(h0_ref[1]) if initial_state is None else h0_ref[1]
        torch.testing.assert_close(ht[1], expected, rtol=0, atol=0)
    assert torch.equal(h0, h0_ref)


def test_fused_recurrent_empty_spec_decoding():
    torch.manual_seed(42)
    H, D = 1, 16
    q = torch.zeros(1, 1, H, D, device=device)
    k = torch.zeros_like(q)
    v = torch.zeros_like(q)
    g = torch.zeros_like(q)
    beta = torch.zeros(1, 1, H, device=device)
    state = torch.randn(1, H, D, D, device=device)
    state_ref = state.clone()
    invalid_state_guard = 1 << 30
    state_indices = torch.tensor([invalid_state_guard, 0], dtype=torch.int32, device=device)[1:]

    o, ht = fused_recurrent_kda_fwd(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=state,
        output_final_state=False,
        inplace_final_state=True,
        cu_seqlens=torch.tensor([0, 0], dtype=torch.int32, device=device),
        ssm_state_indices=state_indices,
        num_accepted_tokens=torch.zeros(1, dtype=torch.int32, device=device),
    )

    assert ht is state
    assert torch.equal(o, torch.zeros_like(o))
    assert torch.equal(state, state_ref)


@pytest.mark.parametrize(
    ("B", "T", "H", "D", "allow_neg_eigval", "dtype"),
    [
        pytest.param(*test, id="B{}-T{}-H{}-D{}-allow_neg_eigval{}-{}".format(*test))
        for test in [
            (2, 256, 4, 64, False, torch.float),
            (2, 256, 4, 64, True, torch.float),
            (1, 512, 3, 60, True, torch.float),
        ]
    ],
)
def test_fused_recurrent_use_beta_sigmoid_in_kernel(
    B: int,
    T: int,
    H: int,
    D: int,
    allow_neg_eigval: bool,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    q = torch.rand(B, T, H, D, dtype=dtype)
    k = torch.rand(B, T, H, D, dtype=dtype)
    v = torch.rand(B, T, H, D, dtype=dtype)
    g = F.logsigmoid(torch.randn(B, T, H, D, dtype=torch.float))
    beta_post = torch.randn(B, T, H, dtype=dtype).sigmoid()
    beta_raw = torch.logit(beta_post.float().clamp_(1e-4, 1 - 1e-4)).to(dtype)
    h0 = torch.randn(B, H, D, D, dtype=torch.float32)
    q, k, v, g, beta_post, beta_raw, h0 = map(lambda x: x.to(device), (q, k, v, g, beta_post, beta_raw, h0))

    ref, ref_ht = fused_recurrent_kda(
        q=F.normalize(q.clone(), p=2, dim=-1),
        k=F.normalize(k.clone(), p=2, dim=-1),
        v=v.clone(),
        g=g.clone(),
        beta=beta_post.clone() * (2 if allow_neg_eigval else 1),
        scale=None,
        initial_state=h0.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=False,
    )
    tri, tri_ht = fused_recurrent_kda(
        q=F.normalize(q.clone(), p=2, dim=-1),
        k=F.normalize(k.clone(), p=2, dim=-1),
        v=v.clone(),
        g=g.clone(),
        beta=beta_raw.clone(),
        scale=None,
        initial_state=h0.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=False,
        use_beta_sigmoid_in_kernel=True,
        allow_neg_eigval=allow_neg_eigval,
    )
    assert_close("o", ref, tri, 0.005)
    assert_close("ht", ref_ht, tri_ht, 0.005)


@pytest.mark.parametrize(
    ("B", "T", "H", "D", "scale", "gate_logit_normalizer", "dtype"),
    [
        pytest.param(*test, id="B{}-T{}-H{}-D{}-scale{}-gate_logit_normalizer{}-{}".format(*test))
        for test in [
            (1, 64, 1, 64, 1, 1, torch.float),
            (2, 512, 3, 60, 1, 1, torch.float),
            (3, 1000, 4, 100, 0.1, 1, torch.float),
            (4, 1024, 4, 128, 0.1, 1, torch.float),
            (2, 4, 4, 9, 1, 1, torch.bfloat16),
        ]
    ],
)
def test_fused_recurrent_state_v_first(
    B: int,
    T: int,
    H: int,
    D: int,
    scale: float,
    gate_logit_normalizer: float,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    q = torch.rand(B, T, H, D, dtype=dtype)
    k = torch.rand(B, T, H, D, dtype=dtype)
    v = torch.rand(B, T, H, D, dtype=dtype)
    g = F.logsigmoid(torch.randn(B, T, H, D, dtype=torch.float)) / gate_logit_normalizer
    beta = torch.randn(B, T, H, dtype=dtype).sigmoid()
    h0_kv = torch.randn(B, H, D, D, dtype=torch.float32)
    h0_vk = h0_kv.transpose(-1, -2).contiguous()
    q, k, v, g, beta, h0_kv, h0_vk = map(lambda x: x.to(device), (q, k, v, g, beta, h0_kv, h0_vk))

    ref, ref_ht = fused_recurrent_kda(
        q=F.normalize(q.clone(), p=2, dim=-1),
        k=F.normalize(k.clone(), p=2, dim=-1),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        scale=scale,
        initial_state=h0_kv.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=False,
        state_v_first=False,
    )
    tri, tri_ht = fused_recurrent_kda(
        q=F.normalize(q.clone(), p=2, dim=-1),
        k=F.normalize(k.clone(), p=2, dim=-1),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        scale=scale,
        initial_state=h0_vk.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=False,
        state_v_first=True,
    )
    assert_close("o", ref, tri, 1e-4)
    assert_close("ht", ref_ht, tri_ht.transpose(-1, -2), 1e-4)

    # the legacy `transpose_state_layout` kwarg maps to `state_v_first` with a warning,
    # and passing both names at once is rejected
    with pytest.warns(DeprecationWarning):
        fused_recurrent_kda(q=q, k=k, v=v, g=g, beta=beta, transpose_state_layout=True)
    with pytest.raises(ValueError):
        fused_recurrent_kda(q=q, k=k, v=v, g=g, beta=beta, state_v_first=True, transpose_state_layout=True)


@pytest.mark.parametrize(
    ("B", "T", "H", "HV", "D", "scale", "has_a_log", "has_dt_bias", "safe_gate", "dtype"),
    [
        pytest.param(*test, id="B{}-T{}-H{}-HV{}-D{}-scale{}-has_a_log{}-has_dt_bias{}-safe_gate{}-{}".format(*test))
        for test in [
            (1, 64, 1, 1, 64, 1, True, False, False, torch.float),
            (2, 256, 2, 2, 64, 1, True, True, False, torch.float),
            (2, 512, 2, 4, 64, 0.1, True, True, True, torch.float16),
            (3, 1000, 2, 8, 128, 1, True, False, False, torch.float16),
            (4, 1024, 4, 4, 128, 0.1, True, True, True, torch.float16),
            (1, 64, 1, 1, 64, 1, False, False, True, torch.float),
            (2, 256, 2, 4, 64, 1, False, True, True, torch.float),
            (2, 63, 2, 4, 64, 1, False, True, False, torch.bfloat16),
        ]
    ],
)
def test_fused_recurrent_gate_in_kernel(
    B: int,
    T: int,
    H: int,
    HV: int,
    D: int,
    scale: float,
    has_a_log: bool,
    has_dt_bias: bool,
    safe_gate: bool,
    dtype: torch.dtype,
):
    """fused_recurrent_kda with use_gate_in_kernel=True matches manual gate path."""
    torch.manual_seed(42)
    if IS_INTEL_ALCHEMIST and D > 128:
        pytest.skip(reason="fused_recurrent_kda is not supported on alchemist for D>128")

    q = torch.rand(B, T, H, D, dtype=dtype, device=device)
    k = torch.rand(B, T, H, D, dtype=dtype, device=device)
    v = torch.rand(B, T, HV, D, dtype=dtype, device=device)
    beta = torch.rand(B, T, HV, dtype=dtype, device=device).sigmoid()
    g_raw = torch.randn(B, T, HV, D, dtype=torch.float32, device=device)
    A_log = torch.log(torch.empty(HV, dtype=torch.float32, device=device).uniform_(1, 16)) if has_a_log else None
    dt_bias = torch.randn(HV * D, dtype=torch.float32, device=device) if has_dt_bias else None
    h0 = torch.randn(B, HV, D, D, dtype=torch.float32, device=device)

    lower_bound = -5.0 if safe_gate else None
    naive_gate_fn = naive_kda_lowerbound_gate if safe_gate else naive_kda_gate
    g_ref = naive_gate_fn(g_raw, A_log, dt_bias)

    ref, ref_ht = fused_recurrent_kda(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=g_ref,
        beta=beta.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    tri, tri_ht = fused_recurrent_kda(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=g_raw.clone(),
        beta=beta.clone(),
        A_log=A_log.clone() if A_log is not None else None,
        dt_bias=dt_bias.clone() if dt_bias is not None else None,
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        lower_bound=lower_bound,
    )
    assert_close("o", ref, tri, 0.002)
    assert_close("ht", ref_ht, tri_ht, 0.002)


@pytest.mark.parametrize(
    ("B", "H", "D", "scale", "gate_logit_normalizer", "use_qk_l2norm_in_kernel", "use_gate_in_kernel", "safe_gate", "dtype"),
    [
        pytest.param(*test, id="B{}-H{}-D{}-scale{}-norm{}-qk_l2{}-gate{}-safe_gate{}-dtype{}".format(*test))
        for test in [
            (16, 16, 128, 0.1, 1.0, True, False, False, torch.bfloat16),
            (32, 8, 64, 1.0, 1.0, False, False, False, torch.float16),
            (7, 32, 128, 0.5, 0.5, True, False, False, torch.bfloat16),
            (16, 16, 128, 0.1, 1.0, True, True, False, torch.bfloat16),
            (32, 8, 64, 1.0, 1.0, False, True, False, torch.float16),
            (7, 32, 128, 0.5, 0.5, True, True, True, torch.bfloat16),
        ]
    ],
)
@pytest.mark.skipif(not (IS_NVIDIA or IS_NPU), reason='test_fused_recurrent_vllm_decode requires CUDA or NPU')
def test_fused_recurrent_vllm_decode(
    B: int,
    H: int,
    D: int,
    scale: float,
    gate_logit_normalizer: float,
    use_qk_l2norm_in_kernel: bool,
    use_gate_in_kernel: bool,
    safe_gate: bool,
    dtype: torch.dtype,
):
    """Test vLLM-style decoding with continuous batching and paged state storage."""
    torch.manual_seed(42)
    device = torch.device("npu" if IS_NPU else "cuda")

    max_cache_slots = B * 3
    state_pool = torch.randn(max_cache_slots, H, D, D, dtype=torch.float32, device=device)
    state_indices = torch.randperm(max_cache_slots, device=device)[:B].int()

    # fill unaccessed slots with a huge value to detect out-of-bounds access.
    HUGE_VALUE = 1e30
    mask = torch.ones(max_cache_slots, dtype=torch.bool, device=device)
    mask[state_indices.long()] = False
    state_pool[mask] = HUGE_VALUE

    T = 1
    total_tokens = B * T

    q = torch.rand(1, total_tokens, H, D, dtype=dtype, device=device)
    k = torch.rand(1, total_tokens, H, D, dtype=dtype, device=device)
    v = torch.rand(1, total_tokens, H, D, dtype=dtype, device=device)
    g = torch.randn(1, total_tokens, H, D, dtype=torch.float if not use_gate_in_kernel else dtype, device=device)

    if use_gate_in_kernel:
        A_log = torch.log(torch.randn(1, 1, H, 1, dtype=torch.float32, device=device).uniform_(1, 16)).squeeze()
        dt_bias = torch.randn(H * D, dtype=torch.float32, device=device)
        lower_bound = -5.0 if safe_gate else None
        naive_kda_gate_fn = naive_kda_lowerbound_gate if safe_gate else naive_kda_gate
    else:
        g = F.logsigmoid(g) / gate_logit_normalizer
        A_log = None
        dt_bias = None
        lower_bound = None
        naive_kda_gate_fn = None

    beta = torch.randn(1, total_tokens, H, dtype=dtype, device=device).sigmoid()

    cu_seqlens = torch.arange(0, total_tokens + 1, step=T, device=device, dtype=torch.int32)
    ref_state_pool = state_pool.clone()
    tri_state_pool = state_pool.clone()

    ref_outputs = []
    for i in range(B):
        start, end = i, i + 1
        slot_idx = state_indices[i].item()

        q_i = q[:, start:end].clone()
        k_i = k[:, start:end].clone()
        v_i = v[:, start:end].clone()
        g_i = g[:, start:end].clone()
        beta_i = beta[:, start:end].clone()

        h_init = ref_state_pool[slot_idx].clone().unsqueeze(0)
        ref_o_i, ref_ht_i = naive_recurrent_kda(
            q=F.normalize(q_i, p=2, dim=-1),
            k=F.normalize(k_i, p=2, dim=-1),
            v=v_i,
            g=(naive_kda_gate_fn(g_i, A_log, dt_bias) if use_gate_in_kernel else g_i),
            beta=beta_i,
            scale=scale,
            initial_state=h_init,
            output_final_state=True
        )
        ref_outputs.append(ref_o_i)
        ref_state_pool[slot_idx] = ref_ht_i.squeeze(0)

    ref_out = torch.cat(ref_outputs, dim=1)

    q_in = q.clone()
    k_in = k.clone()
    if not use_qk_l2norm_in_kernel:
        q_in = F.normalize(q_in, p=2, dim=-1)
        k_in = F.normalize(k_in, p=2, dim=-1)

    tri_out, _ = fused_recurrent_kda_fwd(
        q=q_in,
        k=k_in,
        v=v,
        g=g,
        beta=beta,
        A_log=A_log,
        dt_bias=dt_bias,
        initial_state=tri_state_pool,
        scale=scale,
        output_final_state=False,
        inplace_final_state=True,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=state_indices,
        num_accepted_tokens=None,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        lower_bound=lower_bound,
    )

    assert_close("o", ref_out, tri_out, 0.005)
    assert_close("ht", ref_state_pool[state_indices.long()], tri_state_pool[state_indices.long()], 0.005)

    mask = torch.ones(max_cache_slots, dtype=torch.bool, device=device)
    mask[state_indices.long()] = False
    assert_close("Untouched ht", ref_state_pool[mask], tri_state_pool[mask], 0.0)


@pytest.mark.parametrize(
    ('state_v_first', 'packed', 'index_stride', 'accepted_tokens'),
    [
        pytest.param(False, False, 2, 2, id='dense-strided-accepted'),
        pytest.param(True, True, 2, 2, id='packed-vfirst-strided-accepted'),
        pytest.param(False, True, 1, 1, id='packed-contiguous-first'),
    ],
)
@pytest.mark.skipif(not (IS_NVIDIA or IS_NPU), reason='Indexed KDA requires CUDA or NPU')
def test_fused_recurrent_indexed_state(state_v_first, packed, index_stride, accepted_tokens, monkeypatch):
    _check_fused_recurrent_indexed_state(
        state_v_first=state_v_first,
        packed=packed,
        index_stride=index_stride,
        accepted_tokens=accepted_tokens,
        state_output='inplace',
        monkeypatch=monkeypatch,
    )


@pytest.mark.parametrize(
    ('state_v_first', 'packed', 'index_stride', 'accepted_tokens', 'state_output'),
    [
        pytest.param(True, False, 1, 1, 'separate', id='dense-vfirst-token-states'),
        pytest.param(False, True, 2, 2, 'separate', id='packed-strided-token-states'),
        pytest.param(False, False, 2, 2, 'none', id='dense-strided-no-state'),
        pytest.param(True, True, 1, 1, 'none', id='packed-vfirst-no-state'),
    ],
)
@pytest.mark.skipif(not (IS_NVIDIA or IS_NPU), reason='Indexed KDA requires CUDA or NPU')
def test_fused_recurrent_indexed_output(state_v_first, packed, index_stride, accepted_tokens, state_output, monkeypatch):
    _check_fused_recurrent_indexed_state(
        state_v_first=state_v_first,
        packed=packed,
        index_stride=index_stride,
        accepted_tokens=accepted_tokens,
        state_output=state_output,
        monkeypatch=monkeypatch,
    )


def _check_fused_recurrent_indexed_state(state_v_first, packed, index_stride, accepted_tokens, state_output, monkeypatch):
    monkeypatch.setattr("fla.utils.testing.FLA_CI_ENV", False)
    torch.manual_seed(42)
    H, HV, K, V = 2, 4, 32, 24
    lengths = [2, 4] if packed else [3, 3]
    q, k = [F.normalize(torch.randn(1, 6, H, K, device=device), dim=-1) for _ in range(2)]
    v = torch.randn(1, 6, HV, V, device=device)
    g = F.logsigmoid(torch.randn(1, 6, HV, K, device=device))
    beta = torch.rand(1, 6, HV, device=device)
    original_state = torch.randn(16, HV, K, V, device=device)
    indices = torch.arange(16, dtype=torch.int32, device=device).reshape(2, 8)[:, ::2]
    if index_stride == 1:
        indices = indices.contiguous()
    accepted = torch.full((2,), accepted_tokens, dtype=torch.int32, device=device)
    expected_pool = original_state.clone()
    expected_outputs, expected_states = [], []
    offset = 0
    for sequence, length in enumerate(lengths):
        slot = indices[sequence, accepted_tokens - 1].item()
        state = original_state[slot:slot + 1].clone()
        for token in range(length):
            position = offset + token
            output, state = naive_recurrent_kda(
                q=q[:, position:position + 1],
                k=k[:, position:position + 1],
                v=v[:, position:position + 1],
                g=g[:, position:position + 1],
                beta=beta[:, position:position + 1],
                initial_state=state,
                output_final_state=True,
            )
            expected_outputs.append(output)
            expected_states.append(state.clone())
            expected_pool[indices[sequence, token].item()] = state[0]
        offset += length
    expected_output = torch.cat(expected_outputs, dim=1)
    expected_states = torch.cat(expected_states, dim=0)
    inputs = dict(q=q, k=k, v=v, g=g, beta=beta)
    if packed:
        inputs['cu_seqlens'] = torch.tensor([0, lengths[0], sum(lengths)], dtype=torch.int32, device=device)
    else:
        inputs = {name: tensor.reshape(2, 3, *tensor.shape[2:]) for name, tensor in inputs.items()}
    pool = original_state.transpose(-1, -2).contiguous() if state_v_first else original_state.clone()
    output, states = fused_recurrent_kda_fwd(
        **inputs,
        initial_state=pool,
        output_final_state=state_output == 'separate',
        inplace_final_state=state_output == 'inplace',
        state_v_first=state_v_first,
        ssm_state_indices=indices,
        num_accepted_tokens=accepted,
    )
    assert_close('indexed output', expected_output, output.reshape_as(expected_output), 0.002)
    pool_k_first = pool.transpose(-1, -2) if state_v_first else pool
    if state_output == 'inplace':
        untouched = torch.ones(16, dtype=torch.bool, device=device)
        for sequence, length in enumerate(lengths):
            untouched[indices[sequence, :length].long()] = False
        if not torch.equal(original_state[untouched], pool_k_first[untouched]):
            changed = (original_state != pool_k_first).flatten(1).any(1)
            unexpected_slots = torch.nonzero(untouched & changed).flatten().tolist()
            pytest.fail(f'Unaddressed state slots changed during indexed updates: {unexpected_slots}')
        try:
            assert_close('updated pool', expected_pool, pool_k_first, 0.002)
        except AssertionError:
            for sequence, length in enumerate(lengths):
                for token in range(length):
                    slot = indices[sequence, token].item()
                    error = (expected_pool[slot] - pool_k_first[slot]).abs()
                    head_errors = error.amax(dim=(-2, -1)).tolist()
                    head, offset = divmod(error.argmax().item(), K * V)
                    key, value = divmod(offset, V)
                    logging.getLogger(__name__).error(
                        f'Indexed state sequence={sequence} token={token} slot={slot} '
                        f'terminal={token == length - 1} head_max_abs={head_errors} '
                        f'head={head} key={key} value={value} '
                        f'expected={expected_pool[slot, head, key, value].item()} '
                        f'actual={pool_k_first[slot, head, key, value].item()}',
                    )
            raise
        terminal_states = pool_k_first[indices[torch.arange(2, device=device),
                                               torch.tensor(lengths, device=device) - 1].long()]
    else:
        if not torch.equal(original_state, pool_k_first):
            pytest.fail('The input state pool changed during out-of-place execution')
        if state_output == 'none':
            if states is not None:
                pytest.fail('State output must be None when state storage is disabled')
            return
        states = states.transpose(-1, -2) if state_v_first else states
        if states.shape != expected_states.shape:
            pytest.fail(f'Expected token states {expected_states.shape}, received {states.shape}')
        assert_close('token states', expected_states, states, 0.002)
        terminal_states = states[torch.tensor(lengths, device=device).cumsum(0) - 1]
    next_inputs = {name: tensor[:, :2].reshape(2, 1, *tensor.shape[2:])
                   for name, tensor in dict(q=q, k=k, v=v, g=g, beta=beta).items()}
    reference_terminal = expected_states[torch.tensor(lengths, device=device).cumsum(0) - 1]
    expected_next, expected_final = naive_recurrent_kda(
        **next_inputs,
        initial_state=reference_terminal,
        output_final_state=True,
    )
    next_output, next_state = fused_recurrent_kda_fwd(
        **next_inputs,
        initial_state=terminal_states.contiguous(),
        output_final_state=True,
        inplace_final_state=False,
    )
    assert_close('resumed output', expected_next, next_output, 0.002)
    assert_close('resumed state', expected_final, next_state, 0.002)


@pytest.mark.parametrize(
    (
        "B",
        "T",
        "H",
        "HV",
        "D",
        "scale",
        "gate_logit_normalizer",
        "mask_p",
        "use_qk_l2norm_in_kernel",
        "use_gate_in_kernel",
        "has_a_log",
        "dtype",
        "safe_gate",
        "disable_recompute",
        "chunk_size",
    ),
    [
        pytest.param(
            *test,
            id=(
                "B{}-T{}-H{}-HV{}-D{}-scale{}-gate_logit_normalizer{}-mask_p{}"
                "-use_qk_l2norm{}-use_gate{}-has_a_log{}-{}-safe_gate{}-disable_recompute{}-chunk_size{}"
            ).format(*test),
        )
        for test in [
            (1, 63, 1, 1, 64, 1, 1, 0, False, False, False, torch.float16, True, False, 64),
            (2, 500, 3, 3, 60, 1, 1, 0, False, False, False, torch.float16, True, True, 64),
            (2, 1000, 3, 3, 64, 0.1, 1, 0.5, False, False, False, torch.float16, False, True, 64),
            (3, 1024, 4, 4, 100, 1, 0.1, 0, False, False, False, torch.float16, False, False, 64),
            (4, 1024, 4, 4, 128, 0.1, 1, 0, False, False, False, torch.float16, True, True, 64),
            (4, 1024, 4, 4, 128, 0.1, 1, 0, True, False, False, torch.float16, True, False, 64),
            (2, 1500, 4, 4, 128, 0.1, 10, 0, False, True, True, torch.float16, False, True, 64),
            (4, 2048, 8, 8, 64, 0.1, 1, 0, False, True, True, torch.float16, True, True, 64),

            (2, 1024, 2, 4, 64, 0.1, 1, 0, False, False, False, torch.float16, False, False, 64),
            (2, 1024, 2, 8, 64, 0.1, 1, 0, False, True, True, torch.float16, False, False, 64),
            (2, 1024, 4, 8, 128, 0.1, 1, 0, True, True, True, torch.float16, False, False, 64),
            (2, 160, 2, 4, 64, 0.1, 1, 0, False, True, True, torch.float16, True, True, 32),

            (2, 1024, 2, 4, 64, 0.1, 1, 0, True, True, True, torch.bfloat16, True, False, 64),
            (2, 1024, 2, 4, 64, 0.1, 1, 0, False, True, True, torch.bfloat16, False, False, 64),
            (2, 160, 2, 4, 64, 0.1, 1, 0, False, True, True, torch.bfloat16, True, True, 32),
            (2, 1024, 2, 8, 128, 0.1, 1, 0, True, True, True, torch.bfloat16, False, False, 64),
            (1, 65, 1, 1, 64, 1, 1, 0, False, True, False, torch.float16, False, False, 64),
        ]
    ],
)
def test_chunk(
    B: int,
    T: int,
    H: int,
    HV: int,
    D: int,
    scale: float,
    gate_logit_normalizer: float,
    mask_p: float,
    use_qk_l2norm_in_kernel: bool,
    use_gate_in_kernel: bool,
    has_a_log: bool,
    dtype: torch.dtype,
    safe_gate: bool,
    disable_recompute: bool,
    chunk_size: int,
):
    torch.manual_seed(42)
    q = torch.rand(B, T, H, D, dtype=dtype)
    k = torch.rand(B, T, H, D, dtype=dtype)
    v = torch.rand(B, T, HV, D, dtype=dtype)
    g = torch.randn(B, T, HV, D, dtype=torch.float if not use_gate_in_kernel else dtype)
    A_log = None
    if use_gate_in_kernel:
        A_log = torch.randn(HV, dtype=torch.float) if has_a_log else None
        dt_bias = torch.randn(HV * D, dtype=torch.float)
    else:
        g = F.logsigmoid(g) / gate_logit_normalizer
        g = g * (torch.rand_like(g) > mask_p)
    if safe_gate:
        lower_bound = -5.0
        if not use_gate_in_kernel:
            g = g.clamp(-5, 0)
        naive_kda_gate_fn = naive_kda_lowerbound_gate
    else:
        lower_bound = None
        naive_kda_gate_fn = naive_kda_gate

    beta = torch.randn(B, T, HV, dtype=dtype).sigmoid()
    h0 = torch.randn(B, HV, D, D, dtype=torch.float32)
    if A_log is not None:
        A_log = A_log.to(device).requires_grad_(True)
    if use_gate_in_kernel:
        dt_bias = dt_bias.to(device).requires_grad_(True)
    q, k, v, g, beta, h0 = map(lambda x: x.to(device).requires_grad_(True), (q, k, v, g, beta, h0))

    do = torch.randn_like(v)
    dht = torch.randn_like(h0)

    ref, ref_ht = naive_recurrent_kda(
        q=F.normalize(q.clone(), p=2, dim=-1),
        k=F.normalize(k.clone(), p=2, dim=-1),
        v=v.clone(),
        g=(naive_kda_gate_fn(g, A_log, dt_bias) if use_gate_in_kernel else g.clone()),
        beta=beta.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
    )
    ((ref * do).sum() + (ref_ht * dht).sum()).backward(retain_graph=True)
    if A_log is not None:
        ref_dA, A_log.grad = A_log.grad, None
    if use_gate_in_kernel:
        ref_dbias, dt_bias.grad = dt_bias.grad, None
    ref_dq, ref_dk, ref_dv, ref_dg, ref_db, ref_dh0 = q.grad, k.grad, v.grad, g.grad, beta.grad, h0.grad
    q.grad = k.grad = v.grad = g.grad = beta.grad = h0.grad = None

    tri, tri_ht = chunk_kda(
        q=F.normalize(q.clone(), p=2, dim=-1) if not use_qk_l2norm_in_kernel else q.clone(),
        k=F.normalize(k.clone(), p=2, dim=-1) if not use_qk_l2norm_in_kernel else k.clone(),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        A_log=(A_log.clone() if A_log is not None else None),
        dt_bias=(dt_bias.clone() if use_gate_in_kernel else None),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        safe_gate=safe_gate,
        lower_bound=lower_bound,
        disable_recompute=disable_recompute,
        chunk_size=chunk_size,
    )
    ((tri * do).sum() + (tri_ht * dht).sum()).backward(retain_graph=True)
    if A_log is not None:
        tri_dA, A_log.grad = A_log.grad, None
    if use_gate_in_kernel:
        tri_dbias, dt_bias.grad = dt_bias.grad, None
    tri_dq, tri_dk, tri_dv, tri_dg, tri_db, tri_dh0 = q.grad, k.grad, v.grad, g.grad, beta.grad, h0.grad
    q.grad = k.grad = v.grad = g.grad = beta.grad = h0.grad = None

    assert_close("o", ref, tri, 0.005)
    assert_close("ht", ref_ht, tri_ht, 0.005)
    assert_close("dq", ref_dq, tri_dq, 0.008)
    assert_close("dk", ref_dk, tri_dk, 0.008)
    assert_close("dv", ref_dv, tri_dv, 0.008)
    assert_close("dg", ref_dg, tri_dg, 0.02)
    assert_close("db", ref_db, tri_db, 0.02)
    if A_log is not None:
        assert_close("dA", ref_dA, tri_dA, 0.003, warning=True)
    if use_gate_in_kernel:
        assert_close("dbias", ref_dbias, tri_dbias, 0.008)
    assert_close("dh0", ref_dh0, tri_dh0, 0.008)


@pytest.mark.parametrize(
    ("T", "P", "H", "D", "chunk_size", "use_gate_in_kernel"),
    [
        pytest.param(
            *test,
            use_gate_in_kernel,
            id="T{}-P{}-H{}-D{}-chunk_size{}-use_gate{}".format(*test, use_gate_in_kernel),
        )
        for use_gate_in_kernel in [False, True]
        for test in [
            (16, 6, 2, 64, 64),
            (32, 6, 2, 64, 32),
            (22, 21, 4, 128, 64),
            (40, 33, 2, 64, 32),
            (70, 65, 2, 64, 64),
        ]
    ],
)
@pytest.mark.skipif(IS_NPU, reason="Ascend uses separate intra kernels whose anchors are unchanged")
def test_chunk_causality(T: int, P: int, H: int, D: int, chunk_size: int, use_gate_in_kernel: bool):
    """Future gates must leave prefix outputs and prefix-loss gradients unchanged."""
    torch.manual_seed(42)
    shape = (1, T, H, D)
    q = F.normalize(torch.randn(shape), dim=-1).bfloat16()
    k = F.normalize(torch.randn(shape), dim=-1).bfloat16()
    v = (0.5 * torch.randn(shape)).bfloat16()
    beta = torch.ones(shape[:-1], dtype=torch.bfloat16)
    g = (-0.7 * (0.75 + 0.25 * torch.rand(shape))).bfloat16().to(device)
    A_log = torch.log(torch.empty(H).uniform_(1.0, 16.0))
    dt_bias = 0.1 * torch.rand(H * D) - 0.05
    q, k, v, beta, A_log, dt_bias = map(lambda x: x.to(device).requires_grad_(True), (q, k, v, beta, A_log, dt_bias))
    do = torch.randn_like(v[:, :P])

    g_edited = g.clone()
    if use_gate_in_kernel:
        logit = math.log(0.99 / 0.01)
        g_edited[:, P:] = (logit / A_log.detach().exp().view(1, 1, H, 1) - dt_bias.detach().view(1, 1, H, D)).to(g.dtype)
    else:
        g_edited[:, P:] = -4.95
    assert not torch.equal(g[:, P:], g_edited[:, P:])

    outputs, grads = [], []
    names = ("dq", "dk", "dv", "dg", "db") + (("dA", "dbias") if use_gate_in_kernel else ())
    for g_i in (g, g_edited):
        g_i = g_i.requires_grad_(True)
        o, _ = chunk_kda(
            q=q,
            k=k,
            v=v,
            g=g_i,
            beta=beta,
            use_gate_in_kernel=use_gate_in_kernel,
            safe_gate=True,
            lower_bound=-5.0 if use_gate_in_kernel else None,
            A_log=A_log,
            dt_bias=dt_bias,
            chunk_size=chunk_size,
        )
        loss = (o[:, :P].float() * do.float()).sum()
        outputs.append(o[:, :P].detach())
        inputs = (q, k, v, g_i, beta) + ((A_log, dt_bias) if use_gate_in_kernel else ())
        grads.append(torch.autograd.grad(outputs=loss, inputs=inputs))

    ref, tri = outputs
    assert torch.isfinite(ref).all() and torch.isfinite(tri).all()
    assert torch.equal(ref, tri), "future gates changed prefix outputs"
    for name, ref, tri in zip(names, *grads):
        assert torch.isfinite(ref).all() and torch.isfinite(tri).all(), name
        assert torch.equal(ref, tri), f"future gates changed {name} from a prefix-only loss"


@pytest.mark.parametrize(
    ("lower_bound", "dtype", "use_gate_in_kernel", "cu_seqlens", "gate_pattern"),
    [
        pytest.param(
            lower_bound,
            dtype,
            use_gate_in_kernel,
            cu_seqlens,
            gate_pattern,
            id=f"lower_bound{lower_bound}-{dtype}-use_gate{use_gate_in_kernel}-cu_seqlens{cu_seqlens}-{gate_pattern}",
        )
        for cu_seqlens in [None, [0, 1, 17, 38]]
        for use_gate_in_kernel in [False, True]
        for dtype in [torch.bfloat16, torch.float16]
        for lower_bound in [-5.0, -2.0, -0.01]
        for gate_pattern in (
            ["random", "lower_bound", "zero", "mixed"] if not use_gate_in_kernel and lower_bound == -5.0 else ["random"]
        )
    ],
)
@pytest.mark.skipif(IS_NPU, reason="Ascend uses separate intra kernels whose anchors are unchanged")
def test_chunk_lower_bound(
    lower_bound: float,
    dtype: torch.dtype,
    use_gate_in_kernel: bool,
    cu_seqlens: list[int] | None,
    gate_pattern: str,
):
    torch.manual_seed(42)
    B, T, H, D = 1, 38, 2, 64
    shape = (B, T, H, D)
    q, k = (F.normalize(torch.randn(shape), dim=-1).to(dtype) for _ in range(2))
    v = torch.randn(shape, dtype=dtype)
    g = (10 * torch.randn(shape)).to(dtype)
    if not use_gate_in_kernel:
        g = lower_bound * g.float().sigmoid()
        if gate_pattern == "lower_bound":
            g.fill_(lower_bound)
        elif gate_pattern == "zero":
            g.zero_()
        elif gate_pattern == "mixed":
            g[..., ::2] = lower_bound
            g[..., 1::2] = 0.
    beta = torch.randn(B, T, H, dtype=dtype).sigmoid()
    A_log = torch.zeros(H)
    dt_bias = 0.1 * torch.randn(H * D)
    N = len(cu_seqlens) - 1 if cu_seqlens is not None else B
    h0 = torch.randn(N, H, D, D)
    q, k, v, g, beta, h0, A_log, dt_bias = (
        x.to(device).requires_grad_(True) for x in (q, k, v, g, beta, h0, A_log, dt_bias)
    )
    offsets = cu_seqlens if cu_seqlens is not None else [0, T]
    cu_seqlens = torch.tensor(cu_seqlens, dtype=torch.int64, device=device) if cu_seqlens is not None else None
    inputs = (q, k, v, g, beta, h0)
    names = ("dq", "dk", "dv", "dg", "db", "dh0")
    tolerances = (0.008, 0.008, 0.008, 0.02, 0.02, 0.008)
    if use_gate_in_kernel:
        inputs += (A_log, dt_bias)
        names += ("dA", "dbias")
        tolerances += (0.003, 0.008)
    do, dht = torch.randn_like(v), torch.randn_like(h0)
    g_ref = naive_kda_lowerbound_gate(g=g, A_log=A_log, dt_bias=dt_bias, lower_bound=lower_bound) if use_gate_in_kernel else g
    ref, ref_ht = [], []
    for i, (bos, eos) in enumerate(zip(offsets[:-1], offsets[1:])):
        ref_i, ref_ht_i = naive_recurrent_kda(
            q=q[:, bos:eos],
            k=k[:, bos:eos],
            v=v[:, bos:eos],
            g=g_ref[:, bos:eos],
            beta=beta[:, bos:eos],
            initial_state=h0[i:i+1],
            output_final_state=True,
        )
        ref.append(ref_i)
        ref_ht.append(ref_ht_i)
    ref, ref_ht = torch.cat(ref, dim=1), torch.cat(ref_ht, dim=0)
    ref_grads = torch.autograd.grad(outputs=(ref * do).sum() + (ref_ht * dht).sum(), inputs=inputs)
    kwargs = dict(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=h0,
        output_final_state=True,
        use_gate_in_kernel=use_gate_in_kernel,
        safe_gate=True,
        cu_seqlens=cu_seqlens,
    )
    if use_gate_in_kernel:
        kwargs.update(lower_bound=lower_bound, A_log=A_log, dt_bias=dt_bias)
    tri, tri_ht = chunk_kda(**kwargs)
    tri_grads = torch.autograd.grad(outputs=(tri * do).sum() + (tri_ht * dht).sum(), inputs=inputs)
    for name, ref_value, tri_value, tolerance in zip(
        ("o", "ht") + names, (ref, ref_ht) + ref_grads, (tri, tri_ht) + tri_grads, (0.005, 0.005) + tolerances,
    ):
        assert torch.isfinite(tri_value).all(), name
        assert_close(name, ref_value, tri_value, tolerance)
    if not use_gate_in_kernel:
        tri_bound, tri_bound_ht = chunk_kda(**kwargs, lower_bound=lower_bound)
        tri_bound_grads = torch.autograd.grad(outputs=(tri_bound * do).sum() + (tri_bound_ht * dht).sum(), inputs=inputs)
        for name, ref_value, tri_value, tolerance in zip(
            ("o", "ht") + names,
            (ref, ref_ht) + ref_grads,
            (tri_bound, tri_bound_ht) + tri_bound_grads,
            (0.005, 0.005) + tolerances,
        ):
            assert torch.isfinite(tri_value).all(), name
            assert_close(name, ref_value, tri_value, tolerance)


@pytest.mark.parametrize(
    ("B", "T", "H", "D", "scale", "gate_logit_normalizer", "dtype"),
    [
        pytest.param(*test, id="B{}-T{}-H{}-D{}-scale{}-gate_logit_normalizer{}-{}".format(*test))
        for test in [
            (1, 63, 1, 64, 1, 1, torch.float16),
            (2, 500, 3, 60, 1, 1, torch.float16),
            (3, 1024, 4, 128, 0.1, 1, torch.float16),
            (4, 2048, 8, 64, 0.1, 1, torch.float16),
        ]
    ],
)
def test_chunk_state_v_first(B: int, T: int, H: int, D: int, scale: float, gate_logit_normalizer: float, dtype: torch.dtype):
    torch.manual_seed(42)
    q = torch.rand(B, T, H, D, dtype=dtype)
    k = torch.rand(B, T, H, D, dtype=dtype)
    v = torch.rand(B, T, H, D, dtype=dtype)
    g = F.logsigmoid(torch.randn(B, T, H, D, dtype=torch.float)) / gate_logit_normalizer
    beta = torch.randn(B, T, H, dtype=dtype).sigmoid()
    h0_kv = torch.randn(B, H, D, D, dtype=torch.float32)
    h0_vk = h0_kv.transpose(-1, -2).contiguous()
    q, k, v, g, beta, h0_kv, h0_vk = map(lambda x: x.to(device).requires_grad_(True), (q, k, v, g, beta, h0_kv, h0_vk))

    do = torch.randn_like(v)
    dht_vk = torch.randn(B, H, D, D, dtype=torch.float32, device=device)
    dht_kv = dht_vk.transpose(-1, -2).contiguous()

    tri, tri_ht = chunk_kda(
        q=F.normalize(q.clone(), p=2, dim=-1),
        k=F.normalize(k.clone(), p=2, dim=-1),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        scale=scale,
        initial_state=h0_vk.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=False,
        state_v_first=True,
    )
    ((tri * do).sum() + (tri_ht * dht_vk).sum()).backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv, tri_dg, tri_db, tri_dh0 = q.grad, k.grad, v.grad, g.grad, beta.grad, h0_vk.grad
    q.grad = k.grad = v.grad = g.grad = beta.grad = h0_vk.grad = None

    ref, ref_ht = chunk_kda(
        q=F.normalize(q.clone(), p=2, dim=-1),
        k=F.normalize(k.clone(), p=2, dim=-1),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        scale=scale,
        initial_state=h0_kv.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=False,
        state_v_first=False,
    )
    ((ref * do).sum() + (ref_ht * dht_kv).sum()).backward(retain_graph=True)
    ref_dq, ref_dk, ref_dv, ref_dg, ref_db, ref_dh0 = q.grad, k.grad, v.grad, g.grad, beta.grad, h0_kv.grad

    assert_close("o", ref, tri, 1e-4)
    assert_close("ht", ref_ht, tri_ht.transpose(-1, -2), 1e-4)
    assert_close("dq", ref_dq, tri_dq, 1e-4)
    assert_close("dk", ref_dk, tri_dk, 1e-4)
    assert_close("dv", ref_dv, tri_dv, 1e-4)
    assert_close("dg", ref_dg, tri_dg, 1e-4)
    assert_close("db", ref_db, tri_db, 1e-4)
    assert_close("dh0", ref_dh0, tri_dh0.transpose(-1, -2), 1e-4)


@pytest.mark.parametrize(
    ("B", "T", "H", "D", "allow_neg_eigval", "dtype"),
    [
        pytest.param(*test, id="B{}-T{}-H{}-D{}-allow_neg_eigval{}-{}".format(*test))
        for test in [
            (1, 8192, 96, 128, False, torch.bfloat16),
            (1, 8192, 96, 128, True, torch.bfloat16),
            (2, 96, 2, 64, True, torch.float16),
        ]
    ],
)
def test_chunk_use_beta_sigmoid_in_kernel(B: int, T: int, H: int, D: int, allow_neg_eigval: bool, dtype: torch.dtype):
    torch.manual_seed(42)
    q = torch.rand(B, T, H, D, dtype=dtype)
    k = torch.rand(B, T, H, D, dtype=dtype)
    v = torch.rand(B, T, H, D, dtype=dtype)
    g = F.logsigmoid(torch.randn(B, T, H, D, dtype=torch.float))
    beta_raw = torch.randn(B, T, H, dtype=dtype)
    beta_post = beta_raw.float().sigmoid()
    h0 = torch.randn(B, H, D, D, dtype=torch.float32)

    q, k, v, g, beta_post, beta_raw, h0 = map(
        lambda x: x.to(device).requires_grad_(True),
        (q, k, v, g, beta_post, beta_raw, h0),
    )

    do = torch.randn_like(v)
    dht = torch.randn_like(h0)

    ref, ref_ht = chunk_kda(
        q=F.normalize(q.clone(), p=2, dim=-1),
        k=F.normalize(k.clone(), p=2, dim=-1),
        v=v.clone(),
        g=g.clone(),
        beta=beta_post.clone() * (2 if allow_neg_eigval else 1),
        scale=None,
        initial_state=h0.clone(),
        output_final_state=True,
    )
    ((ref * do).sum() + (ref_ht * dht).sum()).backward(retain_graph=True)
    ref_dq, ref_dk, ref_dv, ref_dg, ref_db, ref_dh0 = (q.grad, k.grad, v.grad, g.grad, beta_post.grad, h0.grad)
    q.grad = k.grad = v.grad = g.grad = beta_post.grad = h0.grad = None

    tri, tri_ht = chunk_kda(
        q=F.normalize(q.clone(), p=2, dim=-1),
        k=F.normalize(k.clone(), p=2, dim=-1),
        v=v.clone(),
        g=g.clone(),
        beta=beta_raw.clone(),
        scale=None,
        initial_state=h0.clone(),
        output_final_state=True,
        use_beta_sigmoid_in_kernel=True,
        allow_neg_eigval=allow_neg_eigval,
    )
    ((tri * do).sum() + (tri_ht * dht).sum()).backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv, tri_dg, tri_db_raw, tri_dh0 = (q.grad, k.grad, v.grad, g.grad, beta_raw.grad, h0.grad)

    ref_db_raw = ref_db * beta_post.detach().float() * (1 - beta_post.detach().float())
    ref_db_raw = ref_db_raw.to(tri_db_raw.dtype)

    rtol = 1e-4
    assert_close("o", ref, tri, rtol)
    assert_close("ht", ref_ht, tri_ht, rtol)
    assert_close("dq", ref_dq, tri_dq, rtol)
    assert_close("dk", ref_dk, tri_dk, rtol)
    assert_close("dv", ref_dv, tri_dv, rtol)
    assert_close("dg", ref_dg, tri_dg, rtol)
    assert_close("db_raw", ref_db_raw, tri_db_raw, rtol)
    assert_close("dh0", ref_dh0, tri_dh0, rtol)


@pytest.mark.parametrize(
    ("H", "D", "mask_p", "cu_seqlens", "dtype", "use_gate_in_kernel", "safe_gate", "disable_recompute", "chunk_size"),
    [
        pytest.param(
            *test,
            id=("H{}-D{}-mask_p{}-cu_seqlens{}-{}-gate{}" "-safe_gate{}-disable_recompute{}-chunk_size{}").format(*test),
        )
        for test in [
            (4, 60, 0.1, [0, 15], torch.float16, True, False, False, 64),
            (4, 64, 0.9, [0, 256, 500, 1000], torch.float16, True, False, False, 64),
            (4, 128, 0.5, [0, 256, 500, 1000], torch.float16, False, False, False, 64),
            (4, 100, 0, [0, 15, 100, 300, 1200, 2000], torch.float16, True, False, False, 64),
            (4, 256, 0, [0, 100, 300, 1200, 3000, 4096], torch.float16, False, True, True, 64),
            (4, 60, 0.1, [0, 31, 96, 160], torch.float16, True, False, True, 32),
        ]
    ],
)
@pytest.mark.smoke
def test_chunk_varlen(
    H: int,
    D: int,
    mask_p: float,
    cu_seqlens: list[int],
    dtype: torch.dtype,
    use_gate_in_kernel: bool,
    safe_gate: bool,
    disable_recompute: bool,
    chunk_size: int,
):
    if FLA_CACHE_MODE.uses_default_config() and D in (64, 256):
        pytest.skip(reason="Skipping D=64/256 varlen KDA case with default_config")
    torch.manual_seed(42)
    cu_seqlens = torch.LongTensor(cu_seqlens).to(device)
    cu_seqlens_cpu = cu_seqlens.cpu()
    T = cu_seqlens[-1]
    N = len(cu_seqlens) - 1

    # seq-first required for inputs with variable lengths
    q = torch.randn((1, T, H, D), dtype=dtype)
    k = F.normalize(torch.randn(1, T, H, D, dtype=torch.float32), p=2, dim=-1).to(dtype)
    v = torch.randn((1, T, H, D), dtype=dtype)
    g = torch.randn(1, T, H, D, dtype=torch.float if not use_gate_in_kernel else dtype)
    if use_gate_in_kernel:
        A_log = torch.log(torch.randn(1, 1, H, 1, dtype=torch.float32, device=device).uniform_(1, 16))
        dt_bias = torch.randn(H * D, dtype=torch.float32, device=device)
    else:
        g = F.logsigmoid(g)
        g = g * (torch.rand_like(g) > mask_p)
    mask = torch.rand_like(g) > mask_p
    g = g * mask + (~mask) * (-1000)
    if safe_gate:
        assert use_gate_in_kernel is False
        g = g.clamp(-5, 0)

    beta = torch.rand(1, T, H, dtype=dtype).sigmoid()
    h0 = torch.randn((N, H, D, D), dtype=torch.float32)

    q, k, v, g, beta, h0 = map(lambda x: x.to(device).requires_grad_(), (q, k, v, g, beta, h0))
    if use_gate_in_kernel:
        A_log, dt_bias = map(lambda x: x.to(device).requires_grad_(), (A_log, dt_bias))
    do = torch.randn_like(v)
    dht = torch.rand_like(h0)

    tri, tri_ht = chunk_kda(
        q=F.normalize(q.clone(), p=2, dim=-1),
        # k is already normalized.
        k=k.clone(),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        A_log=(A_log.clone() if use_gate_in_kernel else None),
        dt_bias=(dt_bias.clone() if use_gate_in_kernel else None),
        initial_state=h0.clone(),
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
        use_gate_in_kernel=use_gate_in_kernel,
        safe_gate=safe_gate,
        disable_recompute=disable_recompute,
        chunk_size=chunk_size,
    )
    ((tri * do).sum() + (tri_ht * dht).sum()).backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv, tri_dg, tri_db, tri_dh0 = q.grad, k.grad, v.grad, g.grad, beta.grad, h0.grad
    q.grad = k.grad = v.grad = g.grad = beta.grad = h0.grad = None
    if use_gate_in_kernel:
        tri_dA, A_log.grad = A_log.grad, None
        tri_dbias, dt_bias.grad = dt_bias.grad, None

    ref = []
    ref_ht = []
    for i in range(N):
        ref_i, ref_ht_i = naive_recurrent_kda(
            q=F.normalize(q[:, cu_seqlens[i]: cu_seqlens[i + 1]], p=2, dim=-1),
            # k is already normalized.
            k=k[:, cu_seqlens[i]: cu_seqlens[i + 1]],
            v=v[:, cu_seqlens[i]: cu_seqlens[i + 1]],
            g=(
                naive_kda_gate(
                    g=g[:, cu_seqlens[i]: cu_seqlens[i + 1]].to(torch.float),
                    A_log=A_log.to(torch.float),
                    dt_bias=dt_bias.to(torch.float),
                )
                if use_gate_in_kernel else g[:, cu_seqlens[i]: cu_seqlens[i + 1]]
            ),
            beta=beta[:, cu_seqlens[i]: cu_seqlens[i + 1]],
            initial_state=h0[i],
            output_final_state=True,
        )
        ref.append(ref_i)
        ref_ht.append(ref_ht_i)
    ref = torch.cat(ref, 1)
    ref_ht = torch.cat(ref_ht, 0)

    ((ref * do).sum() + (ref_ht * dht).sum()).backward(retain_graph=True)
    ref_dq, ref_dk, ref_dv, ref_dg, ref_db, ref_dh0 = q.grad, k.grad, v.grad, g.grad, beta.grad, h0.grad
    if use_gate_in_kernel:
        ref_dA, A_log.grad = A_log.grad, None
        ref_dbias, dt_bias.grad = dt_bias.grad, None
    assert_close("o", ref, tri, 0.005)
    assert_close("ht", ref_ht, tri_ht, 0.005)
    assert_close("dq", ref_dq, tri_dq, 0.007)
    assert_close("dk", ref_dk, tri_dk, 0.008)
    assert_close("dv", ref_dv, tri_dv, 0.007)
    assert_close("dg", ref_dg, tri_dg, 0.015)
    assert_close("db", ref_db, tri_db, 0.015)
    assert_close("dh0", ref_dh0, tri_dh0, 0.007)
    if use_gate_in_kernel:
        assert_close("dA", ref_dA, tri_dA, 0.008, warning=True)
        assert_close("dbias", ref_dbias, tri_dbias, 0.005)


@pytest.mark.parametrize(
    ("H", "D", "mask_p", "cu_seqlens", "dtype", "use_gate_in_kernel", "safe_gate", "disable_recompute"),
    [
        pytest.param(*test, id="H{}-D{}-mask_p{}-cu_seqlens{}-{}-gate{}-safe_gate{}-disable_recompute{}".format(*test))
        for test in [
            (4, 60, 0.1, [0, 8192], torch.float16, True, False, False),
            (4, 64, 0.9, [0, 256, 500, 1000], torch.float16, True, False, False),
            (4, 128, 0.5, [0, 256, 500, 1000], torch.float16, False, False, False),
            (4, 100, 0, [0, 15, 100, 300, 1200, 2000], torch.float16, True, False, False),
            (4, 256, 0, [0, 100, 300, 1200, 3000, 4096], torch.float16, False, True, True),
        ]
    ],
)
@torch.inference_mode()
def test_chunk_varlen_prefill(
    H: int,
    D: int,
    mask_p: float,
    cu_seqlens: list[int],
    dtype: torch.dtype,
    use_gate_in_kernel: bool,
    safe_gate: bool,
    disable_recompute: bool,
):
    if FLA_CACHE_MODE.uses_default_config() and D == 256:
        pytest.skip(reason="Skipping D=256 varlen KDA prefill case with default_config")
    torch.manual_seed(42)
    cu_seqlens = torch.LongTensor(cu_seqlens).to(device)
    cu_seqlens_cpu = cu_seqlens.cpu()
    T = cu_seqlens[-1]
    N = len(cu_seqlens) - 1

    # seq-first required for inputs with variable lengths
    q = torch.randn((1, T, H, D), dtype=dtype).to(device)
    k = F.normalize(torch.randn(1, T, H, D, dtype=torch.float32), p=2, dim=-1).to(dtype).to(device)
    v = torch.randn((1, T, H, D), dtype=dtype).to(device)
    g = torch.randn(1, T, H, D, dtype=torch.float if not use_gate_in_kernel else dtype).to(device)
    if use_gate_in_kernel:
        A_log = torch.log(torch.randn(1, 1, H, 1, dtype=torch.float32, device=device).uniform_(1, 16)).to(device)
        dt_bias = torch.randn(H * D, dtype=torch.float32, device=device).to(device)
    else:
        g = F.logsigmoid(g)
        g = g * (torch.rand_like(g) > mask_p)
    mask = torch.rand_like(g) > mask_p
    g = g * mask + (~mask) * (-1000)
    if safe_gate:
        assert use_gate_in_kernel is False
        g = g.clamp(-5, 0)

    beta = torch.rand(1, T, H, dtype=dtype).sigmoid().to(device)
    h0 = torch.randn((N, H, D, D), dtype=torch.float32).to(device)

    tri, tri_ht = chunk_kda(
        q=F.normalize(q.clone(), p=2, dim=-1),
        # k is already normalized.
        k=k.clone(),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        A_log=(A_log.clone() if use_gate_in_kernel else None),
        dt_bias=(dt_bias.clone() if use_gate_in_kernel else None),
        initial_state=h0.clone(),
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
        use_gate_in_kernel=use_gate_in_kernel,
        safe_gate=safe_gate,
        disable_recompute=disable_recompute
    )

    ref = []
    ref_ht = []
    for i in range(N):
        ref_i, ref_ht_i = naive_recurrent_kda(
            q=F.normalize(q[:, cu_seqlens[i]: cu_seqlens[i + 1]], p=2, dim=-1),
            # k is already normalized.
            k=k[:, cu_seqlens[i]: cu_seqlens[i + 1]],
            v=v[:, cu_seqlens[i]: cu_seqlens[i + 1]],
            g=(
                naive_kda_gate(
                    g=g[:, cu_seqlens[i]: cu_seqlens[i + 1]].to(torch.float),
                    A_log=A_log.to(torch.float),
                    dt_bias=dt_bias.to(torch.float),
                )
                if use_gate_in_kernel else g[:, cu_seqlens[i]: cu_seqlens[i + 1]]
            ),
            beta=beta[:, cu_seqlens[i]: cu_seqlens[i + 1]],
            initial_state=h0[i],
            output_final_state=True,
        )
        ref.append(ref_i)
        ref_ht.append(ref_ht_i)
    ref = torch.cat(ref, 1)
    ref_ht = torch.cat(ref_ht, 0)

    assert_close("o", ref, tri, 0.005)
    assert_close("ht", ref_ht, tri_ht, 0.005)


@pytest.mark.parametrize(
    ("H", "D", "cu_seqlens", "use_qk_l2norm_in_kernel", "dtype"),
    [
        pytest.param(
            *test,
            id=f"H{test[0]}-D{test[1]}-cu{test[2]}-l2norm{test[3]}-{test[4]}",
        )
        for test in [
            (8, 128, [0, 256, 512], False, torch.bfloat16),
            (8, 128, [0, 256, 512], True, torch.bfloat16),
            (4, 128, [0, 17, 81, 212], True, torch.bfloat16),
            (4, 128, None, True, torch.bfloat16),
            (4, 128, [0, 256, 512], True, torch.float16),
        ]
    ],
)
def test_chunk_collinear_keys_l2norm(
    H: int,
    D: int,
    cu_seqlens: list[int] | None,
    use_qk_l2norm_in_kernel: bool,
    dtype: torch.dtype,
):
    """Stress-test fused Q/K L2Norm and triangular solve under strongly collinear keys.

    When keys are nearly collinear (cos_sim >= 0.995) with high beta (~0.98) and mild decay,
    any inaccuracy in fused L2Norm or intra-chunk Akk solve amplifies exponentially into
    out-of-range states or NaNs. Verifies finiteness and parity against FP32 naive_recurrent_kda.
    """
    torch.manual_seed(46)
    is_varlen = cu_seqlens is not None
    if is_varlen:
        cu_seqlens_cpu = torch.LongTensor(cu_seqlens)
        cu_seqlens_dev = cu_seqlens_cpu.to(device)
        B, T = 1, int(cu_seqlens[-1])
        N = len(cu_seqlens) - 1
    else:
        cu_seqlens_cpu = None
        cu_seqlens_dev = None
        B, T, N = 2, 256, 2

    base_k = torch.randn(B, 1, H, D, dtype=torch.float32)
    k = (base_k.expand(B, T, H, D) + 0.02 * torch.randn(B, T, H, D, dtype=torch.float32)).to(dtype)
    q = (base_k.expand(B, T, H, D) + 0.05 * torch.randn(B, T, H, D, dtype=torch.float32)).to(dtype)
    v = torch.randn(B, T, H, D, dtype=dtype)
    g = torch.full((B, T, H, D), -3.0, dtype=dtype)
    beta_raw = torch.full((B, T, H), 4.0, dtype=dtype)
    A_log = torch.randn(H, dtype=torch.float32) * 0.2
    dt_bias = torch.randn(H * D, dtype=torch.float32) * 0.3 - 1.5

    q, k, v, g, beta_raw, A_log, dt_bias = map(
        lambda x: x.to(device).requires_grad_(True),
        (q, k, v, g, beta_raw, A_log, dt_bias),
    )
    do = torch.randn_like(v)

    tri, _ = chunk_kda(
        q=q.clone() if use_qk_l2norm_in_kernel else F.normalize(q.clone(), p=2, dim=-1),
        k=k.clone() if use_qk_l2norm_in_kernel else F.normalize(k.clone(), p=2, dim=-1),
        v=v.clone(),
        g=g.clone(),
        beta=beta_raw.clone(),
        A_log=A_log.clone(),
        dt_bias=dt_bias.clone(),
        cu_seqlens=cu_seqlens_dev,
        cu_seqlens_cpu=cu_seqlens_cpu,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        safe_gate=True,
        lower_bound=-5.0,
        disable_recompute=True,
    )
    (tri * do).sum().backward()
    tri_grads = (q.grad, k.grad, v.grad, g.grad, beta_raw.grad, A_log.grad, dt_bias.grad)
    q.grad = k.grad = v.grad = g.grad = beta_raw.grad = A_log.grad = dt_bias.grad = None

    assert torch.isfinite(tri).all(), "chunk_kda output contains non-finite values under collinear keys"
    for name, grad in zip(("dq", "dk", "dv", "dg", "db", "dA", "dbias"), tri_grads):
        assert grad is not None and torch.isfinite(grad).all(), f"{name} contains non-finite values under collinear keys"

    g_ref = naive_kda_lowerbound_gate(g.float(), A_log.float(), dt_bias.float(), lower_bound=-5.0)
    beta_ref = beta_raw.float().sigmoid()
    if is_varlen:
        ref_chunks = []
        for i in range(N):
            s, e = cu_seqlens[i], cu_seqlens[i + 1]
            ref_i, _ = naive_recurrent_kda(
                q=F.normalize(q[:, s:e].float(), p=2, dim=-1),
                k=F.normalize(k[:, s:e].float(), p=2, dim=-1),
                v=v[:, s:e].float(),
                g=g_ref[:, s:e],
                beta=beta_ref[:, s:e],
            )
            ref_chunks.append(ref_i)
        ref = torch.cat(ref_chunks, dim=1)
    else:
        ref, _ = naive_recurrent_kda(
            q=F.normalize(q.float(), p=2, dim=-1),
            k=F.normalize(k.float(), p=2, dim=-1),
            v=v.float(),
            g=g_ref,
            beta=beta_ref,
        )
    (ref * do.float()).sum().backward()
    ref_dq, ref_dk, ref_dv, ref_dg, ref_db = q.grad, k.grad, v.grad, g.grad, beta_raw.grad

    # Under cos_sim >= 0.995 the (I + Akk) solve is higher-condition-number in BF16;
    # enforce tight bounds on well-conditioned outputs (o, dv, db) and finite + bounded error on dq/dk.
    assert_close("o", ref.to(dtype), tri, 0.025)
    assert_close("dv", ref_dv.to(dtype), tri_grads[2], 0.025)
    assert_close("db", ref_db.to(dtype), tri_grads[4], 0.05)
    assert_close("dq", ref_dq.to(dtype), tri_grads[0], 0.12)
    assert_close("dk", ref_dk.to(dtype), tri_grads[1], 0.12)
    assert_close("dg", ref_dg.to(dtype), tri_grads[3], 0.50, warning=True)


@pytest.mark.parametrize(
    ("H", "D", "cu_seqlens", "disable_recompute", "dtype"),
    [
        pytest.param(
            *test,
            id=f"H{test[0]}-D{test[1]}-cu{test[2]}-no_recompute{test[3]}-{test[4]}",
        )
        for test in [
            (8, 128, [0, 1, 14, 78, 256], True, torch.bfloat16),
            (8, 128, [0, 1, 14, 78, 256], False, torch.bfloat16),
            (16, 128, [0, 19, 147, 512], True, torch.bfloat16),
        ]
    ],
)
def test_chunk_varlen_fused_training_contract(
    H: int,
    D: int,
    cu_seqlens: list[int],
    disable_recompute: bool,
    dtype: torch.dtype,
):
    """Cover packed varlen training with all fused switches active simultaneously:
    use_qk_l2norm_in_kernel + use_gate_in_kernel + safe_gate (lower_bound=-5)
    + use_beta_sigmoid_in_kernel + ragged short-tail chunks (L=1, 13, 19).
    """
    torch.manual_seed(42)
    cu_seqlens_cpu = torch.LongTensor(cu_seqlens)
    cu_seqlens_dev = cu_seqlens_cpu.to(device)
    T = int(cu_seqlens[-1])
    N = len(cu_seqlens) - 1

    q = torch.randn((1, T, H, D), dtype=dtype) * 0.5
    k = torch.randn((1, T, H, D), dtype=dtype) * 0.5
    v = torch.randn((1, T, H, D), dtype=dtype) * 0.5
    g = torch.randn((1, T, H, D), dtype=dtype) * 0.5
    beta_raw = torch.randn((1, T, H), dtype=dtype) * 0.5
    A_log = torch.randn(H, dtype=torch.float32) * 0.2
    dt_bias = torch.randn(H * D, dtype=torch.float32) * 0.3 - 1.5

    q, k, v, g, beta_raw, A_log, dt_bias = map(
        lambda x: x.to(device).requires_grad_(True),
        (q, k, v, g, beta_raw, A_log, dt_bias),
    )
    do = torch.randn_like(v)

    tri, _ = chunk_kda(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=g.clone(),
        beta=beta_raw.clone(),
        A_log=A_log.clone(),
        dt_bias=dt_bias.clone(),
        cu_seqlens=cu_seqlens_dev,
        cu_seqlens_cpu=cu_seqlens_cpu,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        safe_gate=True,
        lower_bound=-5.0,
        disable_recompute=disable_recompute,
    )
    (tri * do).sum().backward()
    tri_dq, tri_dk, tri_dv, tri_dg, tri_db, tri_dA, tri_dbias = (
        q.grad, k.grad, v.grad, g.grad, beta_raw.grad, A_log.grad, dt_bias.grad,
    )
    q.grad = k.grad = v.grad = g.grad = beta_raw.grad = A_log.grad = dt_bias.grad = None

    g_ref = naive_kda_lowerbound_gate(g.float(), A_log.float(), dt_bias.float(), lower_bound=-5.0)
    beta_ref = beta_raw.float().sigmoid()
    ref_chunks = []
    for i in range(N):
        s, e = cu_seqlens[i], cu_seqlens[i + 1]
        ref_i, _ = naive_recurrent_kda(
            q=F.normalize(q[:, s:e].float(), p=2, dim=-1),
            k=F.normalize(k[:, s:e].float(), p=2, dim=-1),
            v=v[:, s:e].float(),
            g=g_ref[:, s:e],
            beta=beta_ref[:, s:e],
        )
        ref_chunks.append(ref_i)
    ref = torch.cat(ref_chunks, dim=1)
    (ref * do.float()).sum().backward()

    assert_close("o", ref.to(dtype), tri, 0.008)
    assert_close("dq", q.grad.to(dtype), tri_dq, 0.015)
    assert_close("dk", k.grad.to(dtype), tri_dk, 0.015)
    assert_close("dv", v.grad.to(dtype), tri_dv, 0.015)
    assert_close("dg", g.grad.to(dtype), tri_dg, 0.025)
    assert_close("db", beta_raw.grad.to(dtype), tri_db, 0.025)
    assert_close("dA", A_log.grad, tri_dA, 0.02, warning=True)
    assert_close("dbias", dt_bias.grad, tri_dbias, 0.02)


@pytest.mark.parametrize(
    ("B", "T", "H", "D", "HAS_A_LOG", "HAS_BIAS", "LOWER_BOUND"),
    [
        pytest.param(*test, id="B{}-T{}-H{}-D{}-a_log{}-bias{}-lowerbound{}".format(*test))
        for test in [
            (1, 2, 2, 12, True, False, -5.0),
            (1, 32, 2, 16, True, False, -5.0),
            (2, 64, 4, 32, True, False, -5.0),
            (4, 128, 8, 64, True, False, -5.0),
            (4, 128, 8, 128, True, False, None),
            (1, 2, 2, 12, True, True, None),
            (1, 32, 2, 16, True, True, None),
            (2, 64, 4, 32, True, True, None),
            (4, 128, 8, 64, True, True, None),
            (4, 128, 8, 128, True, True, None),
            (1, 2, 2, 12, False, False, -5.0),
            (2, 64, 4, 32, False, False, -5.0),
            (4, 128, 8, 64, False, True, -5.0),
            (4, 128, 8, 128, False, True, -5.0),
            (1, 32, 2, 16, False, True, None),
        ]
    ],
)
@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize('grad_scale', [1., 1e-8])
def test_gate(
    B: int,
    T: int,
    H: int,
    D: int,
    HAS_A_LOG: bool,
    HAS_BIAS: bool,
    LOWER_BOUND: float | None,
    dtype: torch.dtype,
    grad_scale: float,
):
    torch.manual_seed(42)
    g = torch.randn(B, T, H, D, dtype=dtype) * 10
    A_log = torch.log(torch.randn(1, 1, H, 1, dtype=torch.float32).uniform_(1, 16)) if HAS_A_LOG else None
    dt_bias = torch.randn(H * D, dtype=torch.float32) if HAS_BIAS else None
    g = g.to(device).requires_grad_(True)
    if A_log is not None:
        A_log = A_log.to(device).requires_grad_(True)
    if dt_bias is not None:
        dt_bias = dt_bias.to(device).requires_grad_(True)
    do = torch.randn_like(g, dtype=torch.float32).view(B, T, H, D) * grad_scale

    if LOWER_BOUND is not None:
        ref = naive_kda_lowerbound_gate(
            g=g.clone(),
            A_log=A_log.clone() if A_log is not None else None,
            dt_bias=dt_bias.clone() if dt_bias is not None else None,
            lower_bound=LOWER_BOUND,
        )
    else:
        ref = naive_kda_gate(
            g=g.clone(),
            A_log=A_log.clone() if A_log is not None else None,
            dt_bias=dt_bias.clone() if dt_bias is not None else None,
        )
    tri = fused_kda_gate(
        g=g.clone(),
        A_log=A_log.clone() if A_log is not None else None,
        dt_bias=dt_bias.clone() if dt_bias is not None else None,
        lower_bound=LOWER_BOUND,
    )
    (ref * do).sum().backward(retain_graph=True)

    ref_dg = g.grad
    ref_dA = A_log.grad if A_log is not None else None
    ref_dbias = dt_bias.grad if dt_bias is not None else None
    g.grad = None
    if A_log is not None:
        A_log.grad = None
    if dt_bias is not None:
        dt_bias.grad = None

    ((tri * do).sum()).backward(retain_graph=True)
    tri_dg = g.grad
    tri_dA = A_log.grad if A_log is not None else None
    tri_dbias = dt_bias.grad if dt_bias is not None else None

    assert_close("o", ref, tri, 1e-4)
    assert_close("dg", ref_dg, tri_dg, 1e-4)
    if HAS_A_LOG:
        assert_close("dA", ref_dA, tri_dA, 1e-4)
    if HAS_BIAS:
        assert_close("dbias", ref_dbias / grad_scale, tri_dbias / grad_scale, 1e-4)


@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_chunk_return_intermediate_states(dtype):
    """Test that return_intermediate_states=True works in inference mode and returns h with correct shape."""
    torch.manual_seed(42)
    B, T, H, D = 2, 1024, 4, 128
    chunk_size = 64

    q = torch.randn(B, T, H, D, dtype=dtype, device=device)
    k = torch.randn(B, T, H, D, dtype=dtype, device=device)
    v = torch.randn(B, T, H, D, dtype=dtype, device=device)
    g = torch.randn(B, T, H, D, dtype=dtype, device=device)
    beta = torch.rand(B, T, H, dtype=dtype, device=device)

    with torch.inference_mode():
        o, final_state, h = chunk_kda(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=None,
            output_final_state=True,
            return_intermediate_states=True,
            disable_recompute=False,
        )

        assert o.shape == (B, T, H, D), f"Output shape mismatch: {o.shape}"
        assert final_state.shape == (B, H, D, D), f"Final state shape mismatch: {final_state.shape}"

        expected_nt = (T + chunk_size - 1) // chunk_size
        assert h.shape == (B, expected_nt, H, D, D), f"h shape mismatch: {h.shape}, expected: {(B, expected_nt, H, D, D)}"
        assert h.dtype == dtype, f"h dtype should be bfloat16, got: {h.dtype}"

        total_tokens = 1024
        N = 2
        seq_len = total_tokens // N
        cu_seqlens = torch.tensor([0, seq_len, total_tokens], dtype=torch.long, device=device)

        q_varlen = torch.randn(1, total_tokens, H, D, dtype=dtype, device=device)
        k_varlen = torch.randn(1, total_tokens, H, D, dtype=dtype, device=device)
        v_varlen = torch.randn(1, total_tokens, H, D, dtype=dtype, device=device)
        g_varlen = torch.randn(1, total_tokens, H, D, dtype=dtype, device=device)
        beta_varlen = torch.rand(1, total_tokens, H, dtype=dtype, device=device)

        o_varlen, final_state_varlen, h_varlen = chunk_kda(
            q=q_varlen,
            k=k_varlen,
            v=v_varlen,
            g=g_varlen,
            beta=beta_varlen,
            initial_state=None,
            output_final_state=True,
            cu_seqlens=cu_seqlens,
            return_intermediate_states=True,
            disable_recompute=False,
        )

        assert o_varlen.shape == (1, total_tokens, H, D), f"Varlen output shape mismatch: {o_varlen.shape}"
        assert final_state_varlen.shape == (N, H, D, D), f"Varlen final state shape mismatch: {final_state_varlen.shape}"

        assert h_varlen.shape[0] == 1, f"Varlen h batch dim should be 1, got: {h_varlen.shape[0]}"
        assert h_varlen.shape[2:] == (H, D, D), f"Varlen h dims mismatch: {h_varlen.shape[2:]}"
        assert h_varlen.dtype == dtype, f"Varlen h dtype should be {dtype}, got: {h_varlen.dtype}"


_FLASH_KDA_AVAILABLE = importlib.util.find_spec("flash_kda") is not None
_SKIP_FLASH_KDA = pytest.mark.skipif(
    device == "cpu" or not _FLASH_KDA_AVAILABLE or os.environ.get("FLA_DISABLE_BACKEND_DISPATCH") == "1",
    reason="FlashKDA tests require GPU, the flash_kda package, and backend dispatch",
)

_FLASH_KDA_REQUIRED_KWARGS = dict(
    use_qk_l2norm_in_kernel=True,
    use_gate_in_kernel=True,
    use_beta_sigmoid_in_kernel=True,
    safe_gate=True,
    lower_bound=-5.0,
    state_v_first=True,
)

_FLASH_KDA_RTOL = 0.006


def _flash_kda_make_gate_params(H, D):
    A_log = torch.log(torch.empty(H, dtype=torch.float32, device=device).uniform_(1, 16))
    dt_bias = torch.randn(H * D, dtype=torch.float32, device=device)
    return A_log, dt_bias


def _flash_kda_run(monkeypatch, positional=False, **kwargs):
    import flash_kda

    monkeypatch.setenv("FLA_FLASH_KDA", "1")
    calls = []
    fwd = flash_kda.fwd

    def tracked_fwd(*args, **kwargs):
        calls.append(True)
        return fwd(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(flash_kda, "fwd", tracked_fwd)
        with torch.inference_mode():
            if positional:
                bound = inspect.signature(chunk_kda).bind(**kwargs, **_FLASH_KDA_REQUIRED_KWARGS)
                bound.apply_defaults()
                result = chunk_kda(*bound.args, **bound.kwargs)
            else:
                result = chunk_kda(**kwargs, **_FLASH_KDA_REQUIRED_KWARGS)
    expected_flash_kda = (
        not kwargs.get('allow_neg_eigval', False)
        and kwargs.get('A_log') is not None
        and kwargs.get('dt_bias') is not None
    )
    assert bool(calls) == expected_flash_kda
    return result


def _flash_kda_gold(
    q,
    k,
    v,
    g,
    beta_raw,
    A_log,
    dt_bias,
    scale,
    initial_state,
    lower_bound=-5.0,
    cu_seqlens=None,
    allow_neg_eigval=False,
):
    kwargs = {}
    if cu_seqlens is not None:
        kwargs["cu_seqlens"] = cu_seqlens
    return fused_recurrent_kda(
        q=q.to(torch.float64),
        k=k.to(torch.float64),
        v=v.to(torch.float64),
        g=g.to(torch.float64),
        beta=torch.sigmoid(beta_raw.to(torch.float64)) * (2 if allow_neg_eigval else 1),
        A_log=A_log.to(torch.float64) if A_log is not None else None,
        dt_bias=dt_bias.to(torch.float64) if dt_bias is not None else None,
        scale=scale,
        initial_state=initial_state.to(torch.float64),
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        lower_bound=lower_bound,
        state_v_first=True,
        **kwargs,
    )


@_SKIP_FLASH_KDA
@pytest.mark.parametrize(
    ("B", "T", "H", "D", "allow_neg_eigval", "has_A", "has_bias", "positional"),
    [
        pytest.param(1, 1024, 4, 128, False, True, True, False, id="dense"),
        pytest.param(2, 2048, 8, 128, False, True, True, False, id="batched"),
        pytest.param(1, 4096, 16, 128, False, True, True, False, id="long"),
        pytest.param(1, 1024, 4, 128, True, True, True, False, id="negative-eigenvalues"),
        pytest.param(1, 1024, 4, 128, False, False, True, False, id="no-A"),
        pytest.param(1, 1024, 4, 128, False, True, False, False, id="no-bias"),
        pytest.param(1, 1024, 4, 128, False, True, True, True, id="positional"),
        pytest.param(1, 1024, 4, 128, True, True, True, True, id="positional-negative-eigenvalues"),
    ],
)
def test_flash_kda_chunk(B, T, H, D, allow_neg_eigval, has_A, has_bias, positional, monkeypatch):
    torch.manual_seed(42)
    dtype = torch.bfloat16
    q = torch.rand(B, T, H, D, dtype=dtype, device=device)
    k = torch.rand(B, T, H, D, dtype=dtype, device=device)
    v = torch.rand(B, T, H, D, dtype=dtype, device=device)
    g = torch.randn(B, T, H, D, dtype=dtype, device=device)
    beta = torch.randn(B, T, H, dtype=dtype, device=device)
    A_log, dt_bias = _flash_kda_make_gate_params(H, D)
    A_log = A_log if has_A else None
    dt_bias = dt_bias if has_bias else None
    h0 = torch.randn(B, H, D, D, dtype=torch.float32, device=device)
    scale = D ** -0.5

    ref_o, ref_ht = _flash_kda_gold(q, k, v, g, beta, A_log, dt_bias, scale, h0.clone(), allow_neg_eigval=allow_neg_eigval)

    tri_o, tri_ht = _flash_kda_run(
        monkeypatch,
        positional=positional,
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        A_log=A_log,
        dt_bias=dt_bias,
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        allow_neg_eigval=allow_neg_eigval,
    )
    assert_close("o", ref_o, tri_o, _FLASH_KDA_RTOL)
    assert_close("ht", ref_ht, tri_ht.to(ref_ht.dtype), _FLASH_KDA_RTOL)


@_SKIP_FLASH_KDA
@pytest.mark.parametrize(
    ("H", "D", "cu_seqlens", "allow_neg_eigval", "has_A", "has_bias"),
    [
        pytest.param(4, 128, [0, 256, 500, 1000], False, True, True, id="varlen"),
        pytest.param(8, 128, [0, 100, 300, 1200, 2000], False, True, True, id="multi-sequence"),
        pytest.param(16, 128, [0, 101, 303, 1205, 3007, 4096], False, True, True, id="unaligned"),
        pytest.param(4, 128, [0, 256, 500, 1000], True, True, True, id="negative-eigenvalues"),
        pytest.param(4, 128, [0, 256, 500, 1000], False, False, True, id="no-A"),
        pytest.param(4, 128, [0, 256, 500, 1000], False, True, False, id="no-bias"),
    ],
)
def test_flash_kda_chunk_varlen(H, D, cu_seqlens, allow_neg_eigval, has_A, has_bias, monkeypatch):
    torch.manual_seed(42)
    dtype = torch.bfloat16
    cu_seqlens_t = torch.LongTensor(cu_seqlens).to(device)
    T = cu_seqlens[-1]
    N = len(cu_seqlens) - 1

    q = torch.randn(1, T, H, D, dtype=dtype, device=device)
    k = torch.randn(1, T, H, D, dtype=dtype, device=device)
    v = torch.randn(1, T, H, D, dtype=dtype, device=device)
    g = torch.randn(1, T, H, D, dtype=dtype, device=device)
    beta = torch.randn(1, T, H, dtype=dtype, device=device)
    A_log, dt_bias = _flash_kda_make_gate_params(H, D)
    A_log = A_log if has_A else None
    dt_bias = dt_bias if has_bias else None
    h0 = torch.randn(N, H, D, D, dtype=torch.float32, device=device)
    scale = D ** -0.5

    ref_o, ref_ht = _flash_kda_gold(
        q=q,
        k=k,
        v=v,
        g=g,
        beta_raw=beta,
        A_log=A_log,
        dt_bias=dt_bias,
        scale=scale,
        initial_state=h0.clone(),
        cu_seqlens=cu_seqlens_t,
        allow_neg_eigval=allow_neg_eigval,
    )
    tri_o, tri_ht = _flash_kda_run(
        monkeypatch,
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        A_log=A_log,
        dt_bias=dt_bias,
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        cu_seqlens=cu_seqlens_t,
        allow_neg_eigval=allow_neg_eigval,
    )
    assert_close("o", ref_o, tri_o, _FLASH_KDA_RTOL)
    assert_close("ht", ref_ht, tri_ht.to(ref_ht.dtype), _FLASH_KDA_RTOL)


_SKIP_TILELANG_FUSED = pytest.mark.skipif(
    device == "cpu" or importlib.util.find_spec("tilelang") is None or not IS_NVIDIA_HOPPER,
    reason="the fused TileLang KDA backend requires a Hopper GPU and the tilelang package",
)


def _tilelang_fused_run(monkeypatch, unsafe_gate=False, **kwargs):
    from fla.ops.kda.backends.tilelang import FusedChunkKDATileLangBackend
    monkeypatch.setenv("FLA_KDA_TILELANG_FUSED", "1")
    monkeypatch.setenv("FLA_KDA_TILELANG_FUSED_UNSAFE_GATE", "1" if unsafe_gate else "0")
    dispatched = []
    impl = FusedChunkKDATileLangBackend.chunk_kda

    def spy(self, *args, **kw):
        dispatched.append(True)
        return impl(self, *args, **kw)

    monkeypatch.setattr(FusedChunkKDATileLangBackend, "chunk_kda", spy)
    out = chunk_kda(**kwargs)
    assert dispatched, "the fused TileLang backend was not dispatched; the test would only compare the Triton fallback"
    return out


@_SKIP_TILELANG_FUSED
@pytest.mark.parametrize(
    (
        "B", "T", "H", "HV", "D", "gate_logit_normalizer", "use_qk_l2norm_in_kernel", "use_gate_in_kernel",
        "allow_neg_eigval", "safe_gate", "state_v_first", "dtype",
    ),
    [
        pytest.param(
            *test,
            id="B{}-T{}-H{}-HV{}-D{}-gate_logit_normalizer{}-use_qk_l2norm{}-use_gate{}-neg_eigval{}-safe_gate{}"
               "-state_v_first{}-{}".format(*test),
        )
        for test in [
            (2, 1024, 4, 4, 128, 1, True, False, False, True, False, torch.bfloat16),
            # partial last chunk; a sequence shorter than one chunk with beta in (0, 2)
            (2, 1000, 4, 4, 128, 1, True, False, False, True, False, torch.bfloat16),
            (1, 63, 2, 2, 128, 1, False, False, True, True, False, torch.float16),
            # GVA with the gate activation
            (2, 1024, 2, 4, 128, 1, True, True, False, True, False, torch.bfloat16),
            (2, 512, 2, 2, 256, 1, True, False, False, True, False, torch.bfloat16),
            (1, 700, 2, 2, 256, 1, False, True, False, False, False, torch.bfloat16),
            # strong decay: per-token log gates far below the diagonal-block clamp
            (2, 1024, 4, 4, 128, 0.05, True, False, False, False, False, torch.bfloat16),
            (2, 1024, 4, 4, 128, 1, True, False, False, True, True, torch.float16),
        ]
    ],
)
def test_chunk_tilelang_fused(
    B: int,
    T: int,
    H: int,
    HV: int,
    D: int,
    gate_logit_normalizer: float,
    use_qk_l2norm_in_kernel: bool,
    use_gate_in_kernel: bool,
    allow_neg_eigval: bool,
    safe_gate: bool,
    state_v_first: bool,
    dtype: torch.dtype,
    monkeypatch,
):
    torch.manual_seed(42)
    q = torch.rand(B, T, H, D, dtype=dtype)
    k = torch.rand(B, T, H, D, dtype=dtype)
    v = torch.rand(B, T, HV, D, dtype=dtype)
    g = torch.randn(B, T, HV, D, dtype=torch.float if not use_gate_in_kernel else dtype)
    A_log, dt_bias = None, None
    lower_bound = -5.0 if safe_gate else None
    if use_gate_in_kernel:
        A_log = torch.randn(HV, dtype=torch.float).to(device).requires_grad_(True)
        dt_bias = torch.randn(HV * D, dtype=torch.float).to(device).requires_grad_(True)
    else:
        g = F.logsigmoid(g) / gate_logit_normalizer
        if safe_gate:
            g = g.clamp(-5, 0)
    beta = torch.randn(B, T, HV, dtype=dtype)
    if not allow_neg_eigval:
        beta = beta.sigmoid()
    h0 = torch.randn(B, HV, D, D, dtype=torch.float32)
    q, k, v, g, beta, h0 = map(lambda x: x.to(device).requires_grad_(True), (q, k, v, g, beta, h0))
    do = torch.randn_like(v)
    dht = torch.randn_like(h0)

    ref, ref_ht = naive_recurrent_kda(
        q=F.normalize(q.repeat_interleave(HV // H, dim=2), p=2, dim=-1),
        k=F.normalize(k.repeat_interleave(HV // H, dim=2), p=2, dim=-1),
        v=v.clone(),
        g=(
            (naive_kda_lowerbound_gate(g, A_log, dt_bias, lower_bound) if safe_gate else naive_kda_gate(g, A_log, dt_bias))
            if use_gate_in_kernel else g.clone()
        ),
        beta=beta.sigmoid() * 2 if allow_neg_eigval else beta.clone(),
        initial_state=h0.clone(),
        output_final_state=True,
    )
    ((ref * do).sum() + (ref_ht * dht).sum()).backward()
    grads = (q, k, v, g, beta, h0) + ((A_log, dt_bias) if use_gate_in_kernel else ())
    ref_grads = [x.grad for x in grads]
    for x in grads:
        x.grad = None

    tri, tri_ht = _tilelang_fused_run(
        monkeypatch,
        unsafe_gate=not safe_gate,
        q=q.clone() if use_qk_l2norm_in_kernel else F.normalize(q.clone(), p=2, dim=-1),
        k=k.clone() if use_qk_l2norm_in_kernel else F.normalize(k.clone(), p=2, dim=-1),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        A_log=A_log,
        dt_bias=dt_bias,
        initial_state=h0.transpose(-1, -2) if state_v_first else h0.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        use_beta_sigmoid_in_kernel=allow_neg_eigval,
        allow_neg_eigval=allow_neg_eigval,
        safe_gate=safe_gate,
        lower_bound=lower_bound,
        state_v_first=state_v_first,
    )
    if state_v_first:
        tri_ht = tri_ht.transpose(-1, -2)
    ((tri * do).sum() + (tri_ht * dht).sum()).backward()
    tri_grads = [x.grad for x in grads]

    assert_close("o", ref, tri, 0.005)
    assert_close("ht", ref_ht, tri_ht, 0.005)
    names = ("dq", "dk", "dv", "dg", "db", "dh0", "dA", "dbias")
    tolerances = (0.008, 0.008, 0.008, 0.02, 0.02, 0.008, 0.003, 0.008)
    for name, ref_grad, tri_grad, tol in zip(names, ref_grads, tri_grads, tolerances):
        assert_close(name, ref_grad, tri_grad, tol, warning=name == "dA")


@_SKIP_TILELANG_FUSED
@pytest.mark.parametrize(
    ("H", "D", "mask_p", "cu_seqlens", "safe_gate", "dtype"),
    [
        pytest.param(*test, id="H{}-D{}-mask_p{}-cu_seqlens{}-safe_gate{}-{}".format(*test))
        for test in [
            (4, 128, 0, [0, 256, 500, 1000], True, torch.bfloat16),
            # one-token and empty sequences, chunk-aligned and unaligned boundaries
            (3, 128, 0.1, [0, 1, 15, 15, 100, 300, 1200, 2000], False, torch.float16),
            (2, 256, 0, [0, 100, 300, 1200, 3000, 4096], True, torch.bfloat16),
            (4, 128, 0, [0, 64, 64, 1024], True, torch.bfloat16),
        ]
    ],
)
def test_chunk_tilelang_fused_varlen(
    H: int,
    D: int,
    mask_p: float,
    cu_seqlens: list[int],
    safe_gate: bool,
    dtype: torch.dtype,
    monkeypatch,
):
    torch.manual_seed(42)
    cu_seqlens = torch.LongTensor(cu_seqlens).to(device)
    T = cu_seqlens[-1]
    N = len(cu_seqlens) - 1
    q = torch.randn((1, T, H, D), dtype=dtype)
    k = F.normalize(torch.randn(1, T, H, D, dtype=torch.float32), p=2, dim=-1).to(dtype)
    v = torch.randn((1, T, H, D), dtype=dtype)
    g = F.logsigmoid(torch.randn(1, T, H, D, dtype=torch.float))
    # masked tokens fully reset the state of their channels
    mask = torch.rand_like(g) > mask_p
    g = g * mask + (~mask) * (-1000)
    if safe_gate:
        g = g.clamp(-5, 0)
    beta = torch.rand(1, T, H, dtype=dtype).sigmoid()
    h0 = torch.randn((N, H, D, D), dtype=torch.float32)
    q, k, v, g, beta, h0 = map(lambda x: x.to(device).requires_grad_(), (q, k, v, g, beta, h0))
    do = torch.randn_like(v)
    dht = torch.rand_like(h0)

    tri, tri_ht = _tilelang_fused_run(
        monkeypatch,
        unsafe_gate=not safe_gate,
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        initial_state=h0.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        safe_gate=safe_gate,
        cu_seqlens=cu_seqlens,
    )
    ((tri * do).sum() + (tri_ht * dht).sum()).backward()
    tri_dq, tri_dk, tri_dv, tri_dg, tri_db, tri_dh0 = q.grad, k.grad, v.grad, g.grad, beta.grad, h0.grad
    q.grad = k.grad = v.grad = g.grad = beta.grad = h0.grad = None

    ref, ref_ht = [], []
    for i in range(N):
        bos, eos = cu_seqlens[i], cu_seqlens[i + 1]
        ref_i, ref_ht_i = naive_recurrent_kda(
            q=F.normalize(q[:, bos:eos], p=2, dim=-1),
            k=F.normalize(k[:, bos:eos], p=2, dim=-1),
            v=v[:, bos:eos],
            g=g[:, bos:eos],
            beta=beta[:, bos:eos],
            initial_state=h0[i:i + 1],
            output_final_state=True,
        )
        ref.append(ref_i)
        ref_ht.append(ref_ht_i)
    ref, ref_ht = torch.cat(ref, 1), torch.cat(ref_ht, 0)
    ((ref * do).sum() + (ref_ht * dht).sum()).backward()

    assert_close("o", ref, tri, 0.005)
    assert_close("ht", ref_ht, tri_ht, 0.005)
    assert_close("dq", q.grad, tri_dq, 0.007)
    assert_close("dk", k.grad, tri_dk, 0.008)
    assert_close("dv", v.grad, tri_dv, 0.007)
    assert_close("dg", g.grad, tri_dg, 0.015)
    assert_close("db", beta.grad, tri_db, 0.015)
    assert_close("dh0", h0.grad, tri_dh0, 0.007)


@pytest.mark.skipif(backends._DISPATCH_DISABLED, reason='Backend dispatch was disabled before import')
@pytest.mark.parametrize(
    ('route', 'expected'),
    [
        ('accepted', 'tilelang'),
        ('disabled', 'triton'),
        ('unsafe-gate', 'triton'),
        ('unsafe-gate-allowed', 'tilelang'),
        ('unsupported-head-dim', 'triton'),
    ],
)
def test_chunk_tilelang_fused_dispatch(monkeypatch, route, expected):
    from fla.ops.kda.backends.tilelang import FusedChunkKDATileLangBackend
    from fla.ops.kda.chunk import ChunkKDAFunction

    monkeypatch.setenv('FLA_TILELANG', '0')
    monkeypatch.setenv('FLA_KDA_TILELANG_FUSED', '0' if route == 'disabled' else '1')
    monkeypatch.setenv('FLA_KDA_TILELANG_FUSED_UNSAFE_GATE', '1' if route == 'unsafe-gate-allowed' else '0')
    monkeypatch.setattr(FusedChunkKDATileLangBackend, 'is_available', classmethod(lambda cls: True))
    monkeypatch.setattr(tilelang, 'IS_NVIDIA_HOPPER', True)
    calls = []

    def fused_forward(self, *args, **kwargs):
        calls.append('tilelang')
        return args[2], None

    def triton_forward(*args):
        calls.append('triton')
        return args[2], None

    monkeypatch.setattr(FusedChunkKDATileLangBackend, 'chunk_kda', fused_forward)
    monkeypatch.setattr(ChunkKDAFunction, 'apply', triton_forward)
    D = 64 if route == 'unsupported-head-dim' else 128
    q = torch.ones(1, 2, 1, D, dtype=torch.bfloat16, device=device)
    beta = torch.ones(1, 2, 1, dtype=torch.bfloat16, device=device)
    chunk_kda(q, q, q, q.float(), beta, safe_gate=route not in ('unsafe-gate', 'unsafe-gate-allowed'))
    assert calls == [expected]


def _spy_on_triton_ascend_kda_backend():
    """Patch every op of the Triton-Ascend KDA backend to record dispatched calls."""
    from fla.ops.common.gate import chunk_gate_cumsum_bwd, chunk_gate_cumsum_fwd
    from fla.ops.kda.chunk_bwd import chunk_kda_bwd_dAv, chunk_kda_bwd_wy_dqkg_fused
    from fla.ops.kda.chunk_intra import chunk_kda_bwd_intra, chunk_kda_fwd_intra
    from fla.ops.kda.chunk_intra_token_parallel import chunk_kda_fwd_intra_token_parallel
    from fla.ops.kda.gate import kda_gate_bwd, kda_gate_fwd
    from fla.ops.kda.wy_fast import recompute_w_u_fwd

    candidates, calls = {}, []
    for entry in (
        chunk_gate_cumsum_fwd,
        chunk_gate_cumsum_bwd,
        kda_gate_fwd,
        kda_gate_bwd,
        fused_kda_gate,
        fused_recurrent_kda_fwd,
        recompute_w_u_fwd,
        chunk_kda_fwd_intra,
        chunk_kda_fwd_intra_token_parallel,
        chunk_kda_bwd_intra,
        chunk_kda_bwd_dAv,
        chunk_kda_bwd_wy_dqkg_fused,
    ):
        name = entry.__name__
        backend = backends._function_registries[inspect.unwrap(entry)]._backends.get('triton_ascend')
        assert backend is not None, f'Triton-Ascend KDA backend is not registered for {name}'
        candidates[name] = backend
        original = backend.implementation

        def make_spy(name, original):
            @wraps(original)
            def spy(*args, **kwargs):
                calls.append(name)
                return original(*args, **kwargs)
            return spy

        backend.implementation = make_spy(name, original)
    return candidates, calls


def test_partition_chunk_indices_full_tail_uses_host_metadata():
    cu_seqlens_cpu = torch.tensor([0, 65, 128, 128, 200], dtype=torch.int32)
    chunk_indices = torch.empty((5, 2), dtype=torch.int32)

    full, tail = partition_chunk_indices_full_tail(chunk_indices, cu_seqlens_cpu, 64)

    assert full.tolist() == [[0, 0], [3, 0]]
    assert tail.tolist() == [[0, 1], [1, 0], [3, 1]]


@pytest.mark.skipif(not IS_NPU, reason='Triton-Ascend strided tail gather requires NPU')
@pytest.mark.parametrize('rank', [2, 3, 4])
def test_ascend_tail_padding_strided_gather(rank):
    from fla.ops.common.backends.triton_ascend.chunk_delta_h import _pad_recurrence_tokens

    if rank == 2:
        x = torch.arange(20, device=device, dtype=torch.float32).reshape(2, 10)[:, ::2]
    elif rank == 3:
        x = torch.arange(30, device=device, dtype=torch.float32).reshape(2, 5, 3).transpose(1, 2)
    else:
        x = torch.arange(120, device=device, dtype=torch.float32).reshape(2, 5, 3, 4).transpose(-1, -2)
    indices = torch.tensor([0, 2, 1, 2], device=device, dtype=torch.int64)
    valid = torch.tensor([True, True, False, True], device=device)

    actual = _pad_recurrence_tokens(x, indices, valid)
    expected = x.index_select(1, indices)
    expected = expected.masked_fill(~valid.view(1, -1, *([1] * (x.ndim - 2))), 0)

    torch.testing.assert_close(actual, expected)


def _run_chunk_kda(safe_gate: bool, chunk_size: int = 64, use_gate_in_kernel: bool = True):
    B, T, H, HV, D = 2, 128, 2, 2, 64
    dtype = torch.float
    q = torch.rand(B, T, H, D, dtype=dtype, device=device)
    k = torch.rand(B, T, H, D, dtype=dtype, device=device)
    v = torch.rand(B, T, HV, D, dtype=dtype, device=device)
    g = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    beta = torch.randn(B, T, HV, dtype=dtype, device=device).sigmoid()
    h0 = torch.randn(B, HV, D, D, dtype=torch.float32, device=device)
    tensors = [q, k, v, g, beta, h0]
    if use_gate_in_kernel:
        A_log = torch.randn(HV, dtype=torch.float, device=device)
        dt_bias = torch.randn(HV * D, dtype=torch.float, device=device)
        tensors += [A_log, dt_bias]
    else:
        A_log = dt_bias = None
    for x in tensors:
        x.requires_grad_(True)

    o, ht = chunk_kda(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        A_log=A_log,
        dt_bias=dt_bias,
        scale=1.,
        initial_state=h0,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=use_gate_in_kernel,
        safe_gate=safe_gate,
        lower_bound=-5.0 if safe_gate else None,
        disable_recompute=False,
        chunk_size=chunk_size,
    )
    ((o * torch.randn_like(o)).sum() + (ht * torch.randn_like(ht)).sum()).backward()


def _run_fused_recurrent_kda_fwd():
    B, T, H, D = 2, 64, 2, 64
    dtype = torch.float
    q = torch.rand(B, T, H, D, dtype=dtype, device=device)
    k = torch.rand(B, T, H, D, dtype=dtype, device=device)
    v = torch.rand(B, T, H, D, dtype=dtype, device=device)
    g = torch.randn(B, T, H, D, dtype=dtype, device=device)
    beta = torch.randn(B, T, H, dtype=dtype, device=device).sigmoid()
    h0 = torch.randn(B, H, D, D, dtype=torch.float32, device=device)
    fused_recurrent_kda_fwd(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=h0,
        scale=1.0,
        output_final_state=False,
        inplace_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )


@pytest.mark.skipif(not IS_NPU, reason='Triton-Ascend KDA backend routing is only exercised on NPU')
def test_triton_ascend_backend_routing():
    """Verify KDA operations dispatch to Triton-Ascend on NPU.

    Numerical parity can pass through the fallback, so record which implementations actually run.
    """
    candidates, calls = _spy_on_triton_ascend_kda_backend()
    try:
        # safe_gate=True: forward and backward must hit the NPU kernels
        calls.clear()
        _run_chunk_kda(safe_gate=True)
        expected = {
            'chunk_gate_cumsum_fwd',
            'chunk_kda_fwd_intra',
            'recompute_w_u_fwd',
            'chunk_kda_bwd_dAv',
            'chunk_kda_bwd_wy_dqkg_fused',
            'chunk_kda_bwd_intra',
            'chunk_gate_cumsum_bwd',
        }
        missing = expected - set(calls)
        assert not missing, f'ops not routed to the Triton-Ascend backend: {missing} (dispatched: {calls})'

        # safe_gate=False: the intra kernel delegates to the token-parallel variant
        calls.clear()
        _run_chunk_kda(safe_gate=False)
        assert 'chunk_kda_fwd_intra_token_parallel' in calls, (
            'chunk_kda_fwd_intra_token_parallel not routed to the Triton-Ascend backend '
            f'(dispatched: {calls})'
        )

        # chunk_size=16 must fall back to the default implementation and raise before any NPU kernel runs.
        calls.clear()
        with pytest.raises(ValueError, match=r"`chunk_size` must be either 32 or 64"):
            _run_chunk_kda(safe_gate=False, chunk_size=16, use_gate_in_kernel=False)
        rejected = {
            'chunk_kda_fwd_intra',
            'chunk_kda_fwd_intra_token_parallel',
            'chunk_kda_bwd_intra',
            'chunk_kda_bwd_wy_dqkg_fused',
        }
        assert rejected.isdisjoint(calls), (
            f'verifier-rejected ops were still routed to the Triton-Ascend backend: {rejected & set(calls)}'
        )

        calls.clear()
        _run_fused_recurrent_kda_fwd()
        assert 'fused_recurrent_kda_fwd' in calls, (
            'fused_recurrent_kda_fwd not routed to the Triton-Ascend backend '
            f'(dispatched: {calls})'
        )
    finally:
        for backend in candidates.values():
            backend.implementation = backend.implementation.__wrapped__


@pytest.mark.skipif(not IS_NPU, reason='Triton-Ascend KDA autotuning is only exercised on NPU')
@pytest.mark.parametrize(
    ('capacity_kib', 'D', 'expected_blocks'),
    [
        pytest.param(64, 256, {8}, id='fallback-64kib'),
        pytest.param(192, 60, {8, 16, 32}, id='padded-k64'),
        pytest.param(192, 100, {8, 16}, id='padded-k128'),
        pytest.param(192, 256, {8}, id='limited-192kib'),
        pytest.param(256, 256, {8, 16}, id='expanded-256kib'),
    ],
)
def test_triton_ascend_kda_autotune_pruning(monkeypatch, capacity_kib, D, expected_blocks):
    from fla.utils import ascend_ub_manager

    intra = importlib.import_module('fla.ops.kda.backends.triton_ascend.chunk_intra')
    manager = ascend_ub_manager.UBManager(ub_capacity_bits=capacity_kib * 1024 * 8)
    monkeypatch.setattr(ascend_ub_manager, '_ub_manager', manager)
    configs = [triton.Config({'BC': bc}) for bc in (8, 16, 32, 64)]
    configs = intra.prune_bwd_intra_configs(configs, {}, BK=triton.next_power_of_2(D), BT=64)
    retained = {config.kwargs['BC'] for config in configs}
    assert retained == expected_blocks


@pytest.mark.skipif(not IS_NPU, reason='Triton-Ascend KDA autotuning is only exercised on NPU')
@pytest.mark.parametrize(
    ('config', 'accepted'),
    [
        pytest.param({'BC': 8}, True, id='legacy-defaults'),
        pytest.param({'BC': 8, 'LOOP_UNROLL': 2, 'multibuffer': False, 'set_workspace_multibuffer': 1},
                     True, id='joint-config'),
        pytest.param({'BC': 8, 'LOOP_UNROLL': 3}, False, id='invalid-unroll'),
        pytest.param({'BC': 8, 'multibuffer': False, 'set_workspace_multibuffer': 4}, False, id='invalid-workspace'),
        pytest.param({'BC': 8, 'multibuffer': True, 'set_workspace_multibuffer': 1}, False, id='mixed-compile-options'),
    ],
)
def test_triton_ascend_kda_config_validation(monkeypatch, config, accepted):
    from fla.utils import ascend_ub_manager

    intra = importlib.import_module('fla.ops.kda.backends.triton_ascend.chunk_intra')
    monkeypatch.setattr(ascend_ub_manager, '_ub_manager', ascend_ub_manager.UBManager(ub_capacity_bits=192 * 1024 * 8))
    cfg = triton.Config(config)
    assert intra.prune_bwd_intra_configs([cfg], {}, BK=256, BT=64) == ([cfg] if accepted else [])


@pytest.mark.skipif(not IS_NPU, reason='Triton-Ascend KDA tiling is only exercised on NPU')
@pytest.mark.parametrize(
    ('module_path', 'helper_name', 'args', 'expected'),
    [
        pytest.param(
            'fla.ops.kda.backends.triton_ascend.chunk_intra',
            '_get_inter_bk',
            (256,),
            (128, 32, 128),
            id='inter-tile',
        ),
        pytest.param(
            'fla.ops.common.backends.triton_ascend.gate',
            'get_chunk_cumsum_bs',
            (64, 256),
            (64, 16, 64),
            id='gate-tile',
        ),
    ],
)
def test_triton_ascend_kda_resource_cache(monkeypatch, module_path, helper_name, args, expected):
    from fla.utils import ascend_ub_manager

    module = importlib.import_module(module_path)
    helper = getattr(module, helper_name)
    helper.cache_clear()
    try:
        for capacity_kib, block in zip((192, 64, 192), expected):
            capacity = capacity_kib * 1024 * 8
            monkeypatch.setattr(ascend_ub_manager, '_ub_manager', ascend_ub_manager.UBManager(ub_capacity_bits=capacity))
            assert helper(*args, ub_capacity_bits=capacity) == block
        assert helper.cache_info().misses == 2
        assert helper.cache_info().hits == 1
    finally:
        helper.cache_clear()


@pytest.mark.skipif(not IS_NPU, reason='Triton-Ascend KDA launches are only exercised on NPU')
@pytest.mark.parametrize(
    ('tg_total', 'hv_total'),
    [
        pytest.param(65, 9, id='time-split'),
        pytest.param(3, 257, id='head-split'),
    ],
)
def test_triton_ascend_kda_launch_grid(monkeypatch, tg_total, hv_total):
    token_parallel = importlib.import_module('fla.ops.kda.backends.triton_ascend.chunk_intra_token_parallel')
    monkeypatch.setattr(token_parallel, 'ASCEND_MAX_GRID_DIM', 63)

    for bh in token_parallel.HEAD_TILES:
        covered = set()

        class Kernel:
            def __getitem__(self, grid):
                def launch(**kwargs):
                    nt, nh = grid({'BH': bh})
                    assert nt * nh <= token_parallel.ASCEND_MAX_GRID_DIM
                    for t in range(kwargs['TG_OFFSET'], kwargs['TG_OFFSET'] + nt):
                        for h in range(kwargs['HEAD_OFFSET'], min(kwargs['HEAD_OFFSET'] + nh * bh, hv_total)):
                            assert (t, h) not in covered
                            covered.add((t, h))
                return launch

        token_parallel.launch_token_parallel_kernel(Kernel(), tg_total=tg_total, hv_total=hv_total, kernel_kwargs={})
        assert covered == {(t, h) for t in range(tg_total) for h in range(hv_total)}


@pytest.mark.skipif(backends._DISPATCH_DISABLED, reason='Backend dispatch was disabled before import')
@pytest.mark.skipif(not IS_NPU, reason='Triton-Ascend KDA autotuning is only exercised on NPU')
@pytest.mark.parametrize(
    ('packed', 'D', 'T', 'H', 'HV'),
    [
        pytest.param(False, 60, 65, 3, 9, id='dense-padded-k64'),
        pytest.param(False, 64, 128, 4, 32, id='dense-aligned-k64'),
        pytest.param(False, 128, 128, 4, 32, id='dense-aligned-k128'),
        pytest.param(True, 256, 65, 3, 3, id='packed-k256'),
    ],
)
def test_triton_ascend_kda_autotune_candidates(monkeypatch, packed, D, T, H, HV):
    intra = importlib.import_module('fla.ops.kda.backends.triton_ascend.chunk_intra')
    token_parallel = importlib.import_module('fla.ops.kda.backends.triton_ascend.chunk_intra_token_parallel')
    cache = importlib.import_module('fla.ops.utils.cache')
    monkeypatch.setattr(cache, 'FLA_CACHE_MODE', cache.FlaCacheMode.DISABLED)
    monkeypatch.setitem(globals(), 'FLA_CACHE_MODE', cache.FlaCacheMode.DISABLED)
    forward_configs = token_parallel.prune_head_tiles(token_parallel._autotuned_token_parallel.configs, {}, K=D)
    backward_configs = intra.prune_bwd_intra_configs(
        intra._autotuned_bwd_intra.configs, {}, BK=triton.next_power_of_2(D), BT=64,
    )
    assert forward_configs and backward_configs

    candidates, calls = _spy_on_triton_ascend_kda_backend()
    try:
        for i in range(max(len(forward_configs), len(backward_configs))):
            forward = forward_configs[i % len(forward_configs)]
            backward = backward_configs[i % len(backward_configs)]
            monkeypatch.setattr(token_parallel._autotuned_token_parallel, 'configs', [forward])
            monkeypatch.setattr(intra._autotuned_bwd_intra, 'configs', [backward])
            calls.clear()
            if packed:
                test_chunk_varlen(
                    H=H, D=D, mask_p=0, cu_seqlens=[0, 1, 17, T], dtype=torch.bfloat16,
                    use_gate_in_kernel=False, safe_gate=False, disable_recompute=False, chunk_size=64,
                )
            else:
                test_chunk(
                    B=1, T=T, H=H, HV=HV, D=D, scale=1, gate_logit_normalizer=10, mask_p=0,
                    use_qk_l2norm_in_kernel=False, use_gate_in_kernel=False, has_a_log=False,
                    dtype=torch.float16, safe_gate=False, disable_recompute=False, chunk_size=64,
                )
            assert {'chunk_kda_fwd_intra_token_parallel', 'chunk_kda_bwd_intra'} <= set(calls)
            assert token_parallel._autotuned_token_parallel.best_config is forward
            assert intra._autotuned_bwd_intra.best_config is backward
    finally:
        for backend in candidates.values():
            backend.implementation = backend.implementation.__wrapped__


@pytest.mark.skipif(backends._DISPATCH_DISABLED, reason='Backend dispatch was disabled before import')
@pytest.mark.parametrize('route', ['accepted', 'disabled', 'unavailable', 'training', 'gate-not-fused'])
def test_flash_kda_dispatch(monkeypatch, route):
    from fla.ops.kda.backends.flash_kda import FlashKDABackend
    from fla.ops.kda.chunk import ChunkKDAFunction, chunk_kda

    monkeypatch.setenv('FLA_FLASH_KDA', '0' if route == 'disabled' else '1')
    monkeypatch.setattr(FlashKDABackend, 'is_available', classmethod(lambda cls: route != 'unavailable'))
    calls = []

    def flash_forward(self, *args, **kwargs):
        calls.append('flash_kda')
        return args[2], None

    def triton_forward(*args):
        calls.append('triton')
        return args[2], None

    monkeypatch.setattr(FlashKDABackend, 'chunk_kda', flash_forward)
    monkeypatch.setattr(ChunkKDAFunction, 'apply', triton_forward)
    q = torch.ones(1, 2, 1, 128, dtype=torch.bfloat16)
    beta = torch.ones(1, 2, 1, dtype=torch.bfloat16)
    with torch.set_grad_enabled(route == 'training'):
        result = chunk_kda(
            q,
            q,
            q,
            q,
            beta,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=route != 'gate-not-fused',
            use_beta_sigmoid_in_kernel=True,
            safe_gate=True,
            lower_bound=-5,
            state_v_first=True,
            A_log=torch.ones(1),
            dt_bias=torch.ones(128),
        )
    assert result[0] is q
    assert result[1] is None
    assert calls == ['flash_kda' if route == 'accepted' else 'triton']


@pytest.fixture
def chunk_bwd_inputs():
    x = SimpleNamespace(shape=(1, 64, 2, 64))
    return dict(q=x, k=x, v=x, v_new=x, g=x, beta=x, A=x, h=x, do=x, dh=x, dv=x, chunk_offsets=None)


@pytest.mark.skipif(backends._DISPATCH_DISABLED, reason='Backend dispatch was disabled before import')
def test_chunk_bwd_tilelang_dispatch(monkeypatch, chunk_bwd_inputs):
    from fla.ops.kda.chunk_bwd import chunk_kda_bwd_wy_dqkg_fused

    monkeypatch.setattr(backends.TritonAscendBackend, 'is_available', classmethod(lambda cls: False))
    monkeypatch.setattr(backends.TileLangBackend, 'is_available', classmethod(lambda cls: True))
    monkeypatch.setenv('FLA_TILELANG', '1')
    registry = backends._function_registries[inspect.unwrap(chunk_kda_bwd_wy_dqkg_fused)]
    candidate = registry._backends['tilelang']
    result = object()
    implementation = create_autospec(candidate.implementation, return_value=result)
    monkeypatch.setattr(candidate, 'implementation', implementation)

    assert chunk_kda_bwd_wy_dqkg_fused(**chunk_bwd_inputs, use_graph=False) is result
    implementation.assert_called_once()


def test_chunk_bwd_tilelang_verifier_rejects_graph(chunk_bwd_inputs):
    verdict = tilelang.chunk_kda_bwd_wy_dqkg_fused_verifier(**chunk_bwd_inputs, use_graph=True)
    assert verdict == (False, 'TileLang backend does not support graph capture (use_graph=True); fall back to Triton')


def test_chunk_bwd_ascend_verifier(chunk_bwd_inputs):
    from fla.ops.kda.backends.triton_ascend.chunk_bwd import chunk_kda_bwd_wy_dqkg_fused_verifier
    from fla.ops.kda.chunk_bwd import chunk_kda_bwd_wy_dqkg_fused

    arguments = inspect.signature(chunk_kda_bwd_wy_dqkg_fused).bind(**chunk_bwd_inputs, chunk_size=17)
    arguments.apply_defaults()
    expected = (False, 'KDA Ascend bwd requires chunk_size % 16 == 0, got 17')
    assert chunk_kda_bwd_wy_dqkg_fused_verifier(**arguments.arguments) == expected
    assert chunk_kda_bwd_wy_dqkg_fused_verifier(*arguments.args, **arguments.kwargs) == expected
