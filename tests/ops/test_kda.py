# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import importlib.util
import inspect
import math
import os
from functools import wraps

import pytest
import torch
import torch.nn.functional as F
import triton

from fla import backends
from fla.ops.kda import chunk_kda, fused_recurrent_kda
from fla.ops.kda.fused_recurrent import fused_recurrent_kda_fwd
from fla.ops.kda.gate import fused_kda_gate, naive_kda_gate, naive_kda_lowerbound_gate
from fla.ops.kda.naive import naive_chunk_kda, naive_recurrent_kda
from fla.ops.utils.cache import FLA_CACHE_MODE
from fla.utils import IS_INTEL_ALCHEMIST, IS_NPU, IS_NVIDIA, assert_close, device


@pytest.mark.parametrize(
    ("B", "T", "H", "HV", "D", "scale", "gate_logit_normalizer", "dtype"),
    [
        pytest.param(*test, id="B{}-T{}-H{}-HV{}-D{}-scale{}-gate_logit_normalizer{}-{}".format(*test))
        for test in [
            (1, 64, 1, 1, 64, 1, 1, torch.float),
            (2, 512, 3, 3, 60, 1, 1, torch.float),
            (4, 1024, 4, 4, 128, 0.1, 10, torch.float),
            (2, 512, 2, 4, 60, 1, 1, torch.float),
        ]
    ],
)
def test_naive_chunk(B: int, T: int, H: int, HV: int, D: int, scale: float, gate_logit_normalizer: float, dtype: torch.dtype):
    torch.manual_seed(42)
    if IS_INTEL_ALCHEMIST and D > 128:
        pytest.skip(reason="chunk_gated_delta_rule is not supported on alchemist for D>128")

    q = F.normalize(torch.rand(B, T, H, D, dtype=dtype, device=device), p=2, dim=-1)
    k = F.normalize(torch.rand(B, T, H, D, dtype=dtype, device=device), p=2, dim=-1)
    v = torch.rand(B, T, HV, D, dtype=dtype, device=device)
    g = F.logsigmoid(torch.randn(B, T, HV, D, dtype=torch.float, device=device)) / gate_logit_normalizer
    beta = torch.randn(B, T, HV, dtype=dtype, device=device).sigmoid()
    h0 = torch.randn(B, HV, D, D, dtype=torch.float32, device=device)

    ref, ref_ht = naive_recurrent_kda(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=h0,
        output_final_state=True,
    )
    tri, tri_ht = naive_chunk_kda(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=h0,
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


@pytest.mark.parametrize(
    (
        "B",
        "T",
        "H",
        "HV",
        "D",
        "scale",
        "use_qk_l2norm_in_kernel",
        "use_gate_in_kernel",
        "has_a_log",
        "safe_gate",
        "use_beta_sigmoid_in_kernel",
        "allow_neg_eigval",
        "dtype",
    ),
    [
        pytest.param(
            *test,
            id=(
                "B{}-T{}-H{}-HV{}-D{}-scale{}-l2{}-gate{}-a_log{}"
                "-safe{}-beta_sig{}-neg_eig{}-{}"
            ).format(*test),
        )
        for test in [
            (1, 64, 1, 1, 64, 1.0, False, False, False, False, False, False, torch.float32),
            (2, 512, 3, 3, 60, 1.0, False, False, False, False, False, False, torch.float32),
            (3, 1000, 4, 4, 100, 0.1, True, False, False, False, False, False, torch.float32),
            (2, 512, 2, 4, 60, 1.0, False, True, True, True, False, False, torch.float16),
            (2, 1024, 2, 8, 128, 0.1, True, True, True, False, False, False, torch.float16),
            (2, 63, 2, 4, 64, 1.0, True, True, False, True, False, False, torch.bfloat16),
            (2, 256, 4, 4, 64, 0.1, False, False, False, False, True, True, torch.float32),
            (2, 4, 2, 4, 9, 1.0, False, False, False, False, False, False, torch.float16),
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
    use_qk_l2norm_in_kernel: bool,
    use_gate_in_kernel: bool,
    has_a_log: bool,
    safe_gate: bool,
    use_beta_sigmoid_in_kernel: bool,
    allow_neg_eigval: bool,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    if IS_INTEL_ALCHEMIST and D > 128:
        pytest.skip(reason="fused_recurrent_kda is not supported on alchemist for D>128")

    q = torch.rand(B, T, H, D, dtype=dtype, device=device)
    k = torch.rand(B, T, H, D, dtype=dtype, device=device)
    v = torch.rand(B, T, HV, D, dtype=dtype, device=device)
    g = torch.randn(B, T, HV, D, dtype=torch.float32, device=device)
    A_log = torch.log(torch.empty(HV, dtype=torch.float32, device=device).uniform_(1, 16)) if (
        use_gate_in_kernel and has_a_log
    ) else None
    dt_bias = torch.randn(HV * D, dtype=torch.float32, device=device) if use_gate_in_kernel else None
    lower_bound = -5.0 if (use_gate_in_kernel and safe_gate) else None
    if use_gate_in_kernel:
        g_ref = (naive_kda_lowerbound_gate if safe_gate else naive_kda_gate)(g, A_log, dt_bias)
    else:
        g = F.logsigmoid(g)
        g_ref = g

    beta_raw = torch.randn(B, T, HV, dtype=dtype, device=device)
    if use_beta_sigmoid_in_kernel:
        beta_ref = beta_raw.float().sigmoid() * (2 if allow_neg_eigval else 1)
        beta_tri = beta_raw
    else:
        beta_ref = beta_raw.float().sigmoid().to(dtype) * (2 if allow_neg_eigval else 1)
        beta_tri = beta_ref
    h0 = torch.randn(B, HV, D, D, dtype=torch.float32, device=device)

    g_tri = g.clone()
    if not use_gate_in_kernel and triton.next_power_of_2(D) != D:
        buf = torch.full((g.numel() + triton.next_power_of_2(D),), 1e30, dtype=torch.float32, device=device)
        g_tri = buf[:g.numel()].view_as(g).copy_(g)

    ref, ref_ht = naive_recurrent_kda(
        q=F.normalize(q, p=2, dim=-1),
        k=F.normalize(k, p=2, dim=-1),
        v=v,
        g=g_ref,
        beta=beta_ref,
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
    )
    tri, tri_ht = fused_recurrent_kda(
        q=q if use_qk_l2norm_in_kernel else F.normalize(q, p=2, dim=-1),
        k=k if use_qk_l2norm_in_kernel else F.normalize(k, p=2, dim=-1),
        v=v,
        g=g_tri,
        beta=beta_tri,
        A_log=A_log,
        dt_bias=dt_bias,
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        lower_bound=lower_bound,
    )
    assert_close("o", ref, tri, 0.005)
    assert_close("ht", ref_ht, tri_ht, 0.005)


@pytest.mark.parametrize(
    ("B", "T", "H", "D", "scale", "dtype"),
    [
        pytest.param(*test, id="B{}-T{}-H{}-D{}-scale{}-{}".format(*test))
        for test in [
            (1, 64, 1, 64, 1, torch.float),
            (2, 512, 3, 60, 1, torch.float),
            (2, 4, 4, 9, 1, torch.bfloat16),
        ]
    ],
)
def test_fused_recurrent_state_v_first(
    B: int,
    T: int,
    H: int,
    D: int,
    scale: float,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    q = F.normalize(torch.rand(B, T, H, D, dtype=dtype, device=device), p=2, dim=-1)
    k = F.normalize(torch.rand(B, T, H, D, dtype=dtype, device=device), p=2, dim=-1)
    v = torch.rand(B, T, H, D, dtype=dtype, device=device)
    g = F.logsigmoid(torch.randn(B, T, H, D, dtype=torch.float, device=device))
    beta = torch.randn(B, T, H, dtype=dtype, device=device).sigmoid()
    h0_kv = torch.randn(B, H, D, D, dtype=torch.float32, device=device)
    h0_vk = h0_kv.transpose(-1, -2).contiguous()

    ref, ref_ht = fused_recurrent_kda(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=h0_kv.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=False,
        state_v_first=False,
    )
    tri, tri_ht = fused_recurrent_kda(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=h0_vk.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=False,
        state_v_first=True,
    )
    assert_close("o", ref, tri, 1e-4)
    assert_close("ht", ref_ht, tri_ht.transpose(-1, -2), 1e-4)

    with pytest.warns(DeprecationWarning):
        fused_recurrent_kda(q=q, k=k, v=v, g=g, beta=beta, transpose_state_layout=True)
    with pytest.raises(ValueError):
        fused_recurrent_kda(q=q, k=k, v=v, g=g, beta=beta, state_v_first=True, transpose_state_layout=True)


@pytest.mark.smoke
@pytest.mark.parametrize(
    ('H', 'HV', 'K', 'V', 'cu_seqlens', 'supplied_output', 'state_v_first', 'dtype'),
    [
        pytest.param(*test, id="H{}-HV{}-K{}-V{}-cu{}-out{}-vfirst{}-{}".format(*test))
        for test in [
            (2, 4, 60, 160, [0, 2, 6], False, False, torch.bfloat16),
            (2, 4, 60, 160, [0, 2, 2, 6], True, True, torch.bfloat16),
            (4, 4, 64, 64, [0, 15, 15, 100, 250], False, False, torch.float16),
            (2, 4, 100, 64, [0, 1, 63, 160], True, True, torch.float32),
        ]
    ],
)
def test_fused_recurrent_varlen(
    H: int,
    HV: int,
    K: int,
    V: int,
    cu_seqlens: list[int],
    supplied_output: bool,
    state_v_first: bool,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    T = cu_seqlens[-1]
    capacity = T + 4
    N = len(cu_seqlens) - 1
    q, k = [F.normalize(torch.randn(1, capacity, H, K, device=device), dim=-1).to(dtype) for _ in range(2)]
    v = torch.randn(1, capacity, HV, V, device=device, dtype=dtype)
    g = F.logsigmoid(torch.randn(1, capacity, HV, K, device=device))
    beta = torch.rand(1, capacity, HV, device=device, dtype=dtype)
    h0 = torch.randn(N, HV, K, V, device=device)

    expected_output = torch.full_like(v, -3 if supplied_output else 0)
    expected_states = []
    for i, (bos, eos) in enumerate(zip(cu_seqlens[:-1], cu_seqlens[1:])):
        if bos == eos:
            expected_states.append(h0[i:i + 1].clone())
            continue
        o_i, ht_i = naive_recurrent_kda(
            q=q[:, bos:eos],
            k=k[:, bos:eos],
            v=v[:, bos:eos],
            g=g[:, bos:eos],
            beta=beta[:, bos:eos],
            initial_state=h0[i:i + 1],
            output_final_state=True,
        )
        expected_output[:, bos:eos] = o_i
        expected_states.append(ht_i)

    out = torch.full_like(v, -3) if supplied_output else None
    state_pool = h0.transpose(-1, -2).contiguous() if state_v_first else h0.clone()
    cu_t = torch.tensor(cu_seqlens, device=device, dtype=torch.int32)
    output, state = fused_recurrent_kda_fwd(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=state_pool,
        output_final_state=True,
        inplace_final_state=False,
        state_v_first=state_v_first,
        cu_seqlens=cu_t,
        out=out,
    )
    if supplied_output:
        assert output.data_ptr() == out.data_ptr()
    assert torch.equal(output[:, T:], expected_output[:, T:])
    assert torch.equal(state_pool.transpose(-1, -2) if state_v_first else state_pool, h0)
    assert_close('o', expected_output, output, 0.005)
    assert_close('ht', torch.cat(expected_states), state.transpose(-1, -2) if state_v_first else state, 0.005)


@pytest.mark.parametrize(
    ('state_v_first', 'packed', 'index_stride', 'accepted_tokens', 'state_output', 'use_gate_in_kernel'),
    [
        pytest.param(False, True, 1, 1, 'inplace', True, id='paged-single-step-gate'),
        pytest.param(True, True, 2, 2, 'inplace', False, id='packed-vfirst-strided-inplace'),
        pytest.param(True, False, 1, 1, 'separate', False, id='dense-vfirst-token-states'),
        pytest.param(True, True, 1, 1, 'none', False, id='packed-vfirst-no-state'),
        pytest.param(False, True, 1, 0, 'empty', False, id='empty-spec-decoding'),
    ],
)
@pytest.mark.skipif(not (IS_NVIDIA or IS_NPU), reason='Indexed KDA requires CUDA or NPU')
def test_fused_recurrent_indexed_state(
    monkeypatch,
    state_v_first: bool,
    packed: bool,
    index_stride: int,
    accepted_tokens: int,
    state_output: str,
    use_gate_in_kernel: bool,
):
    monkeypatch.setattr("fla.utils.testing.FLA_CI_ENV", False)
    torch.manual_seed(42)
    H, HV, K, V = 2, 4, 32, 32 if use_gate_in_kernel else 24
    if state_output == 'empty':
        q = torch.zeros(1, 1, H, K, device=device)
        beta = torch.zeros(1, 1, HV, device=device)
        state = torch.randn(1, HV, K, K, device=device)
        state_ref = state.clone()
        state_indices = torch.tensor([1 << 30, 0], dtype=torch.int32, device=device)[1:]
        o, ht = fused_recurrent_kda_fwd(
            q=q,
            k=q,
            v=q,
            g=q,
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
        return

    lengths = [1, 1, 1, 1] if use_gate_in_kernel else ([2, 4] if packed else [3, 3])
    N, T = len(lengths), sum(lengths)
    q, k = [F.normalize(torch.randn(1, T, H, K, device=device), dim=-1) for _ in range(2)]
    v = torch.randn(1, T, HV, V, device=device)
    g = torch.randn(1, T, HV, K, device=device) if use_gate_in_kernel else F.logsigmoid(
        torch.randn(1, T, HV, K, device=device))
    A_log = torch.log(torch.empty(HV, dtype=torch.float32, device=device).uniform_(1, 16)) if use_gate_in_kernel else None
    dt_bias = torch.randn(HV * K, dtype=torch.float32, device=device) if use_gate_in_kernel else None
    beta = torch.rand(1, T, HV, device=device)
    original_state = torch.randn(16, HV, K, V, device=device)
    indices = torch.arange(16, dtype=torch.int32, device=device).reshape(N, -1)[:, ::index_stride]
    if index_stride == 1:
        indices = indices.contiguous()
    untouched = torch.ones(16, dtype=torch.bool, device=device)
    for seq, length in enumerate(lengths):
        untouched[indices[seq, :max(length, accepted_tokens)].long()] = False
    original_state[untouched] = 1e30

    accepted = torch.full((N,), accepted_tokens, dtype=torch.int32, device=device)
    g_ref = naive_kda_gate(g, A_log, dt_bias) if use_gate_in_kernel else g
    expected_pool = original_state.clone()
    expected_outputs, expected_states = [], []
    offset = 0
    for sequence, length in enumerate(lengths):
        slot = indices[sequence, accepted_tokens - 1].item()
        state = original_state[slot:slot + 1].clone()
        for token in range(length):
            pos = offset + token
            output, state = naive_recurrent_kda(
                q=q[:, pos:pos + 1],
                k=k[:, pos:pos + 1],
                v=v[:, pos:pos + 1],
                g=g_ref[:, pos:pos + 1],
                beta=beta[:, pos:pos + 1],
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
        offsets = [0]
        for length in lengths:
            offsets.append(offsets[-1] + length)
        inputs['cu_seqlens'] = torch.tensor(offsets, dtype=torch.int32, device=device)
    else:
        inputs = {name: tensor.reshape(N, T // N, *tensor.shape[2:]) for name, tensor in inputs.items()}
    pool = original_state.transpose(-1, -2).contiguous() if state_v_first else original_state.clone()
    output, states = fused_recurrent_kda_fwd(
        **inputs,
        A_log=A_log,
        dt_bias=dt_bias,
        initial_state=pool,
        output_final_state=state_output == 'separate',
        inplace_final_state=state_output == 'inplace',
        state_v_first=state_v_first,
        ssm_state_indices=indices[:, 0].contiguous() if use_gate_in_kernel else indices,
        num_accepted_tokens=None if use_gate_in_kernel else accepted,
        use_gate_in_kernel=use_gate_in_kernel,
    )
    assert_close('indexed output', expected_output, output.reshape_as(expected_output), 0.002)
    pool_k_first = pool.transpose(-1, -2) if state_v_first else pool
    assert torch.equal(original_state[untouched], pool_k_first[untouched])
    if state_output == 'inplace':
        assert_close('updated pool', expected_pool[~untouched], pool_k_first[~untouched], 0.002)
        last = torch.tensor(lengths, device=device) - 1
        terminal_states = pool_k_first[indices[torch.arange(N, device=device), last].long()]
    else:
        assert torch.equal(original_state, pool_k_first)
        if state_output == 'none':
            assert states is None
            return
        states = states.transpose(-1, -2) if state_v_first else states
        assert_close('token states', expected_states, states, 0.002)
        terminal_states = states[torch.tensor(lengths, device=device).cumsum(0) - 1]

    next_inputs = {
        name: tensor[:, :N].reshape(N, 1, *tensor.shape[2:])
        for name, tensor in dict(q=q, k=k, v=v, g=g_ref, beta=beta).items()
    }
    ref_terminal = expected_states[torch.tensor(lengths, device=device).cumsum(0) - 1]
    expected_next, expected_final = naive_recurrent_kda(
        **next_inputs,
        initial_state=ref_terminal,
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
        "use_beta_sigmoid_in_kernel",
        "allow_neg_eigval",
        "dtype",
        "safe_gate",
        "disable_recompute",
        "chunk_size",
    ),
    [
        pytest.param(
            *test,
            id=(
                "B{}-T{}-H{}-HV{}-D{}-scale{}-norm{}-mask{}-l2{}-gate{}-a_log{}"
                "-beta_sig{}-neg_eig{}-{}-safe{}-norecomp{}-cs{}"
            ).format(*test),
        )
        for test in [
            (1, 63, 1, 1, 64, 1, 1, 0, False, False, False, False, False, torch.float16, True, False, 64),
            (2, 500, 3, 3, 60, 1, 1, 0, False, False, False, False, False, torch.float16, True, True, 64),
            (2, 1000, 3, 3, 64, 0.1, 1, 0.5, False, False, False, False, False, torch.float16, False, True, 64),
            (3, 1024, 4, 4, 100, 1, 0.1, 0, False, False, False, False, False, torch.float16, False, False, 64),
            (4, 1024, 4, 4, 128, 0.1, 1, 0, True, False, False, False, False, torch.float16, True, False, 64),
            (2, 1500, 4, 4, 128, 0.1, 10, 0, False, True, True, False, False, torch.float16, False, True, 64),
            (4, 2048, 8, 8, 64, 0.1, 1, 0, False, True, True, False, False, torch.float16, True, True, 64),
            (2, 1024, 2, 4, 64, 0.1, 1, 0, False, False, False, False, False, torch.float16, False, False, 64),
            (2, 1024, 2, 8, 64, 0.1, 1, 0, False, True, True, False, False, torch.float16, False, False, 64),
            (2, 1024, 2, 4, 64, 0.1, 1, 0, True, True, True, False, False, torch.bfloat16, True, False, 64),
            (2, 160, 2, 4, 64, 0.1, 1, 0, False, True, True, False, False, torch.bfloat16, True, True, 32),
            (2, 1024, 2, 8, 128, 0.1, 1, 0, True, True, True, False, False, torch.bfloat16, False, False, 64),
            (1, 65, 1, 1, 64, 1, 1, 0, False, True, False, False, False, torch.float16, False, False, 64),
            (2, 256, 4, 4, 128, 0.1, 1, 0, False, False, False, True, True, torch.bfloat16, True, False, 64),
            (2, 130, 4, 4, 128, 0.1, 1, 0.5, False, False, False, True, False, torch.bfloat16, False, False, 32),
            (1, 17, 1, 2, 60, 0.1, 1, 1, False, False, False, False, False, torch.bfloat16, False, False, 32),
            (1, 17, 1, 2, 60, 0.1, 1, 0.5, False, False, False, False, False, torch.bfloat16, False, False, 32),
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
    use_beta_sigmoid_in_kernel: bool,
    allow_neg_eigval: bool,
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
        lower_bound = -2.0 if chunk_size == 32 else -5.0
        if not use_gate_in_kernel:
            g = g.clamp(lower_bound, 0)
        naive_kda_gate_fn = naive_kda_lowerbound_gate
    else:
        lower_bound = None
        naive_kda_gate_fn = naive_kda_gate

    beta = torch.randn(B, T, HV, dtype=dtype)
    if not use_beta_sigmoid_in_kernel:
        beta = beta.sigmoid() * (2 if allow_neg_eigval else 1)
    h0 = torch.randn(B, HV, D, D, dtype=torch.float32)
    if A_log is not None:
        A_log = A_log.to(device).requires_grad_(True)
    if use_gate_in_kernel:
        dt_bias = dt_bias.to(device).requires_grad_(True)
    q, k, v, g, beta, h0 = map(lambda x: x.to(device).requires_grad_(True), (q, k, v, g, beta, h0))

    do = torch.randn_like(v)
    dht = torch.randn_like(h0)

    beta_ref = beta.float().sigmoid() * (2 if allow_neg_eigval else 1) if use_beta_sigmoid_in_kernel else beta.clone()
    gate_ref_kwargs = {'lower_bound': lower_bound} if lower_bound is not None else {}
    ref, ref_ht = naive_recurrent_kda(
        q=F.normalize(q.clone(), p=2, dim=-1),
        k=F.normalize(k.clone(), p=2, dim=-1),
        v=v.clone(),
        g=(naive_kda_gate_fn(g, A_log, dt_bias, **gate_ref_kwargs) if use_gate_in_kernel else g.clone()),
        beta=beta_ref,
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
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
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
        pytest.param(*test, id="T{}-P{}-H{}-D{}-chunk_size{}-use_gate{}".format(*test))
        for test in [
            (16, 6, 2, 64, 64, False),
            (32, 6, 2, 64, 32, True),
            (70, 65, 2, 64, 64, True),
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
    ("B", "T", "H", "HV", "K", "V", "scale", "gate_logit_normalizer", "dtype"),
    [
        pytest.param(*test, id="B{}-T{}-H{}-HV{}-K{}-V{}-scale{}-gate_logit_normalizer{}-{}".format(*test))
        for test in [
            (1, 63, 1, 1, 64, 64, 1, 1, torch.float16),
            (2, 500, 3, 3, 60, 60, 1, 1, torch.float16),
            (3, 1024, 4, 4, 128, 128, 0.1, 1, torch.float16),
            (1, 128, 2, 2, 256, 256, 0.1, 1, torch.bfloat16),
            (2, 128, 2, 4, 60, 100, 0.1, 1, torch.float16),
        ]
    ],
)
def test_chunk_state_v_first(
    B: int,
    T: int,
    H: int,
    HV: int,
    K: int,
    V: int,
    scale: float,
    gate_logit_normalizer: float,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    q = torch.rand(B, T, H, K, dtype=dtype)
    k = torch.rand(B, T, H, K, dtype=dtype)
    v = torch.rand(B, T, HV, V, dtype=dtype)
    g = F.logsigmoid(torch.randn(B, T, HV, K, dtype=torch.float)) / gate_logit_normalizer
    beta = torch.randn(B, T, HV, dtype=dtype).sigmoid()
    h0_kv = torch.randn(B, HV, K, V, dtype=torch.float32)
    h0_vk = h0_kv.transpose(-1, -2).contiguous()
    q, k, v, g, beta, h0_kv, h0_vk = map(lambda x: x.to(device).requires_grad_(True), (q, k, v, g, beta, h0_kv, h0_vk))

    do = torch.randn_like(v)
    dht_vk = torch.randn(B, HV, V, K, dtype=torch.float32, device=device)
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
    (
        "H",
        "D",
        "mask_p",
        "cu_seqlens",
        "dtype",
        "use_qk_l2norm_in_kernel",
        "use_gate_in_kernel",
        "use_beta_sigmoid_in_kernel",
        "safe_gate",
        "disable_recompute",
        "chunk_size",
    ),
    [
        pytest.param(
            *test,
            id=(
                "H{}-D{}-mask_p{}-cu_seqlens{}-{}-l2norm{}-gate{}-beta_sig{}"
                "-safe_gate{}-disable_recompute{}-chunk_size{}"
            ).format(*test),
        )
        for test in [
            (4, 60, 0.1, [0, 15], torch.float16, False, True, False, False, False, 64),
            (4, 64, 0.9, [0, 256, 500, 1000], torch.float16, False, True, False, False, False, 64),
            (4, 128, 0.5, [0, 256, 500, 1000], torch.float16, False, False, False, False, False, 64),
            (4, 100, 0, [0, 15, 100, 300, 1200, 2000], torch.float16, False, True, False, False, False, 64),
            (4, 256, 0, [0, 100, 300, 1200, 3000, 4096], torch.float16, False, False, False, True, True, 64),
            (4, 60, 0.1, [0, 31, 96, 160], torch.float16, False, True, False, False, True, 32),
            (4, 60, 0.5, [0, 15, 80, 145], torch.bfloat16, False, False, False, False, False, 64),
            (8, 128, 0, [0, 1, 14, 78, 256], torch.float16, True, True, True, True, True, 64),
            (2, 60, 0, [0, 1, 16, 33, 98], torch.bfloat16, False, False, False, False, False, 64),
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
    use_qk_l2norm_in_kernel: bool,
    use_gate_in_kernel: bool,
    use_beta_sigmoid_in_kernel: bool,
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

    q = torch.randn((1, T, H, D), dtype=dtype)
    k = torch.randn((1, T, H, D), dtype=dtype) if use_qk_l2norm_in_kernel else F.normalize(
        torch.randn(1, T, H, D, dtype=torch.float32), p=2, dim=-1,
    ).to(dtype)
    v = torch.randn((1, T, H, D), dtype=dtype)
    g = torch.randn(1, T, H, D, dtype=dtype if use_gate_in_kernel else torch.float)
    lower_bound = -5.0 if safe_gate and use_gate_in_kernel else None
    if use_gate_in_kernel:
        A_log = torch.log(torch.empty(H, dtype=torch.float32, device=device).uniform_(1, 16))
        dt_bias = torch.randn(H * D, dtype=torch.float32, device=device)
    else:
        g = F.logsigmoid(g)
        g = g * (torch.rand_like(g) > mask_p)
    if mask_p > 0:
        mask = torch.rand_like(g) > mask_p
        g = g * mask + (~mask) * (-1000)
    if safe_gate and not use_gate_in_kernel:
        g = g.clamp(-5, 0)

    beta = torch.randn(1, T, H, dtype=dtype) if use_beta_sigmoid_in_kernel else torch.rand(1, T, H, dtype=dtype).sigmoid()
    h0 = torch.randn((N, H, D, D), dtype=torch.float32)

    q, k, v, g, beta, h0 = map(lambda x: x.to(device).requires_grad_(), (q, k, v, g, beta, h0))
    if use_gate_in_kernel:
        A_log, dt_bias = map(lambda x: x.to(device).requires_grad_(), (A_log, dt_bias))
    do = torch.randn_like(v)
    dht = torch.rand_like(h0)

    tri, tri_ht = chunk_kda(
        q=q.clone() if use_qk_l2norm_in_kernel else F.normalize(q.clone(), p=2, dim=-1),
        k=k.clone(),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        A_log=A_log.clone() if use_gate_in_kernel else None,
        dt_bias=dt_bias.clone() if use_gate_in_kernel else None,
        initial_state=h0.clone(),
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        safe_gate=safe_gate,
        lower_bound=lower_bound,
        disable_recompute=disable_recompute,
        chunk_size=chunk_size,
    )
    ((tri * do).sum() + (tri_ht * dht).sum()).backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv, tri_dg, tri_db, tri_dh0 = q.grad, k.grad, v.grad, g.grad, beta.grad, h0.grad
    q.grad = k.grad = v.grad = g.grad = beta.grad = h0.grad = None
    if use_gate_in_kernel:
        tri_dA, A_log.grad = A_log.grad, None
        tri_dbias, dt_bias.grad = dt_bias.grad, None

    naive_gate_fn = naive_kda_lowerbound_gate if lower_bound is not None else naive_kda_gate
    ref, ref_ht = [], []
    for i in range(N):
        s, e = cu_seqlens[i], cu_seqlens[i + 1]
        if use_gate_in_kernel:
            gate_kwargs = dict(g=g[:, s:e].float(), A_log=A_log.float(), dt_bias=dt_bias.float())
            if lower_bound is not None:
                gate_kwargs['lower_bound'] = lower_bound
            g_i = naive_gate_fn(**gate_kwargs)
        else:
            g_i = g[:, s:e]
        ref_i, ref_ht_i = naive_recurrent_kda(
            q=F.normalize(q[:, s:e].float(), p=2, dim=-1).to(dtype),
            k=F.normalize(k[:, s:e].float(), p=2, dim=-1).to(dtype) if use_qk_l2norm_in_kernel else k[:, s:e],
            v=v[:, s:e],
            g=g_i,
            beta=beta[:, s:e].float().sigmoid() if use_beta_sigmoid_in_kernel else beta[:, s:e],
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
    ("B", "T", "H", "D", "has_a_log", "has_bias", "lower_bound", "dtype", "grad_scale"),
    [
        pytest.param(*test, id="B{}-T{}-H{}-D{}-a_log{}-bias{}-lb{}-{}-scale{}".format(*test))
        for test in [
            (1, 2, 2, 12, True, False, -5.0, torch.float32, 1.0),
            (2, 64, 4, 32, True, False, -5.0, torch.bfloat16, 1.0),
            (4, 128, 8, 128, True, False, None, torch.float16, 1.0),
            (1, 33, 2, 16, True, True, None, torch.float32, 1.0),
            (4, 128, 8, 64, True, True, None, torch.bfloat16, 1e-8),
            (2, 64, 4, 32, False, False, -2.0, torch.float16, 1.0),
            (4, 128, 8, 128, False, True, -5.0, torch.bfloat16, 1e-8),
            (1, 32, 2, 16, False, True, None, torch.float16, 1e-8),
        ]
    ],
)
def test_gate(
    B: int,
    T: int,
    H: int,
    D: int,
    has_a_log: bool,
    has_bias: bool,
    lower_bound: float | None,
    dtype: torch.dtype,
    grad_scale: float,
):
    torch.manual_seed(42)
    g = (torch.randn(B, T, H, D, dtype=dtype, device=device) * 10).requires_grad_(True)
    A_log = (
        torch.log(torch.empty(1, 1, H, 1, dtype=torch.float32, device=device).uniform_(1, 16)).requires_grad_(True)
        if has_a_log
        else None
    )
    dt_bias = torch.randn(H * D, dtype=torch.float32, device=device, requires_grad=True) if has_bias else None
    do = torch.randn(B, T, H, D, dtype=torch.float32, device=device) * grad_scale

    if lower_bound is not None:
        ref = naive_kda_lowerbound_gate(g=g, A_log=A_log, dt_bias=dt_bias, lower_bound=lower_bound)
    else:
        ref = naive_kda_gate(g=g, A_log=A_log, dt_bias=dt_bias)
    tri = fused_kda_gate(g=g, A_log=A_log, dt_bias=dt_bias, lower_bound=lower_bound)

    inputs = [t for t in (g, A_log, dt_bias) if t is not None]
    ref_grads = torch.autograd.grad((ref * do).sum(), inputs)
    tri_grads = torch.autograd.grad((tri * do).sum(), inputs)

    assert_close("o", ref, tri, 1e-4)
    assert_close("dg", ref_grads[0], tri_grads[0], 1e-4)
    idx = 1
    if has_a_log:
        assert_close("dA", ref_grads[idx], tri_grads[idx], 1e-4)
        idx += 1
    if has_bias:
        assert_close("dbias", ref_grads[idx] / grad_scale, tri_grads[idx] / grad_scale, 1e-4)


@pytest.mark.parametrize(
    ("D", "cu_seqlens"),
    [
        pytest.param(128, None, id="dense-D128"),
        pytest.param(60, [0, 15, 100, 260], id="varlen-D60"),
    ],
)
@torch.inference_mode()
def test_chunk_return_intermediate_states(D: int, cu_seqlens: list[int] | None):
    """Verify inference-mode chunk_kda outputs, final states, and per-chunk intermediate states."""
    torch.manual_seed(42)
    dtype = torch.bfloat16
    chunk_size = 64
    B, T, H = (1, cu_seqlens[-1], 4) if cu_seqlens is not None else (2, 160, 4)
    offsets = cu_seqlens if cu_seqlens is not None else [0, T]
    N = len(offsets) - 1 if cu_seqlens is not None else B
    cu_seqlens_t = torch.tensor(cu_seqlens, dtype=torch.long, device=device) if cu_seqlens is not None else None

    q = F.normalize(torch.randn(B, T, H, D, dtype=torch.float32, device=device), p=2, dim=-1).to(dtype)
    k = F.normalize(torch.randn(B, T, H, D, dtype=torch.float32, device=device), p=2, dim=-1).to(dtype)
    v = torch.randn(B, T, H, D, dtype=dtype, device=device)
    g = torch.randn(B, T, H, D, dtype=dtype, device=device)
    beta = torch.rand(B, T, H, dtype=dtype, device=device).sigmoid()
    A_log = torch.log(torch.empty(H, dtype=torch.float32, device=device).uniform_(1, 16))
    dt_bias = torch.randn(H * D, dtype=torch.float32, device=device)
    h0 = torch.randn(N, H, D, D, dtype=torch.float32, device=device)

    tri_o, tri_ht, tri_h = chunk_kda(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        A_log=A_log,
        dt_bias=dt_bias,
        initial_state=h0,
        output_final_state=True,
        use_gate_in_kernel=True,
        cu_seqlens=cu_seqlens_t,
        return_intermediate_states=True,
        disable_recompute=False,
        chunk_size=chunk_size,
    )
    assert tri_h.dtype == dtype

    g_ref = naive_kda_gate(g.float(), A_log, dt_bias)
    ref_os, ref_hts, ref_hs = [], [], []
    for i, (bos, eos) in enumerate(zip(offsets[:-1], offsets[1:])):
        state = h0[i:i + 1] if cu_seqlens is not None else h0
        for start in range(bos, eos, chunk_size):
            end = min(start + chunk_size, eos)
            ref_hs.append(state.to(dtype))
            o_chunk, state = naive_recurrent_kda(
                q=q[:, start:end],
                k=k[:, start:end],
                v=v[:, start:end],
                g=g_ref[:, start:end],
                beta=beta[:, start:end],
                initial_state=state,
                output_final_state=True,
            )
            ref_os.append(o_chunk)
        ref_hts.append(state)

    assert_close("o", torch.cat(ref_os, dim=1), tri_o, 0.005)
    assert_close("ht", torch.cat(ref_hts, dim=0), tri_ht, 0.005)
    assert_close("h", torch.stack(ref_hs, dim=1), tri_h, 0.005)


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
        pytest.param(2, 2048, 8, 128, False, True, True, False, id="batched"),
        pytest.param(1, 1024, 4, 128, True, True, True, False, id="negative-eigenvalues"),
        pytest.param(1, 1024, 4, 128, False, False, True, False, id="no-A"),
        pytest.param(1, 1024, 4, 128, False, True, False, False, id="no-bias"),
        pytest.param(1, 1024, 4, 128, False, True, True, True, id="positional"),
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
    ("H", "D", "cu_seqlens", "allow_neg_eigval"),
    [
        pytest.param(4, 128, [0, 256, 500, 1000], False, id="varlen"),
        pytest.param(16, 128, [0, 101, 303, 1205, 3007, 4096], False, id="unaligned"),
        pytest.param(4, 128, [0, 256, 500, 1000], True, id="negative-eigenvalues"),
    ],
)
def test_flash_kda_chunk_varlen(H, D, cu_seqlens, allow_neg_eigval, monkeypatch):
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


@pytest.mark.skipif(not IS_NPU, reason='Triton-Ascend KDA backend routing is only exercised on NPU')
def test_triton_ascend_backend_routing():
    """Verify KDA operations dispatch to Triton-Ascend on NPU."""
    def run_chunk(safe_gate: bool, chunk_size: int = 64, use_gate_in_kernel: bool = True):
        B, T, H, D = 2, 128, 2, 64
        q = torch.rand(B, T, H, D, device=device, requires_grad=True)
        k = torch.rand(B, T, H, D, device=device, requires_grad=True)
        v = torch.rand(B, T, H, D, device=device, requires_grad=True)
        g = torch.randn(B, T, H, D, device=device, requires_grad=True)
        beta = torch.randn(B, T, H, device=device).sigmoid().requires_grad_(True)
        h0 = torch.randn(B, H, D, D, device=device, requires_grad=True)
        A_log = torch.randn(H, device=device, requires_grad=True) if use_gate_in_kernel else None
        dt_bias = torch.randn(H * D, device=device, requires_grad=True) if use_gate_in_kernel else None
        o, ht = chunk_kda(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=1.0,
            initial_state=h0,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=use_gate_in_kernel,
            safe_gate=safe_gate,
            lower_bound=-5.0 if safe_gate else None,
            chunk_size=chunk_size,
        )
        ((o * torch.randn_like(o)).sum() + (ht * torch.randn_like(ht)).sum()).backward()

    candidates, calls = _spy_on_triton_ascend_kda_backend()
    try:
        calls.clear()
        run_chunk(safe_gate=True)
        expected = {
            'chunk_gate_cumsum_fwd',
            'chunk_kda_fwd_intra',
            'recompute_w_u_fwd',
            'chunk_kda_bwd_dAv',
            'chunk_kda_bwd_wy_dqkg_fused',
            'chunk_kda_bwd_intra',
            'chunk_gate_cumsum_bwd',
        }
        assert expected <= set(calls), f'missing Triton-Ascend ops: {expected - set(calls)}'

        calls.clear()
        run_chunk(safe_gate=False)
        assert 'chunk_kda_fwd_intra_token_parallel' in calls

        calls.clear()
        with pytest.raises(ValueError, match=r"`chunk_size` must be either 32 or 64"):
            run_chunk(safe_gate=False, chunk_size=16, use_gate_in_kernel=False)
        rejected = {
            'chunk_kda_fwd_intra',
            'chunk_kda_fwd_intra_token_parallel',
            'chunk_kda_bwd_intra',
            'chunk_kda_bwd_wy_dqkg_fused',
        }
        assert rejected.isdisjoint(calls)

        calls.clear()
        q = torch.rand(2, 64, 2, 64, device=device)
        fused_recurrent_kda_fwd(
            q=q,
            k=q,
            v=q,
            g=q,
            beta=torch.rand(2, 64, 2, device=device),
            initial_state=torch.randn(2, 2, 64, 64, device=device),
            scale=1.0,
            output_final_state=False,
            inplace_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        assert 'fused_recurrent_kda_fwd' in calls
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


@pytest.mark.skipif(backends._DISPATCH_DISABLED, reason='Backend dispatch was disabled before import')
def test_chunk_bwd_wy_verifier():
    from fla.ops.kda.backends import tilelang
    from fla.ops.kda.backends.triton_ascend.chunk_bwd import chunk_kda_bwd_wy_dqkg_fused_verifier
    from fla.ops.kda.chunk_bwd import chunk_kda_bwd_wy_dqkg_fused

    x = torch.empty(1, 64, 2, 64)
    inputs = dict(q=x, k=x, v=x, v_new=x, g=x, beta=x, A=x, h=x, do=x, dh=x, dv=x, chunk_offsets=None)
    assert tilelang.chunk_kda_bwd_wy_dqkg_fused_verifier(**inputs, use_graph=True) == (
        False,
        'TileLang backend does not support graph capture (use_graph=True); fall back to Triton',
    )
    bound = inspect.signature(chunk_kda_bwd_wy_dqkg_fused).bind(**inputs, chunk_size=17)
    bound.apply_defaults()
    expected = (False, 'KDA Ascend bwd requires chunk_size % 16 == 0, got 17')
    assert chunk_kda_bwd_wy_dqkg_fused_verifier(**bound.arguments) == expected
    assert chunk_kda_bwd_wy_dqkg_fused_verifier(*bound.args, **bound.kwargs) == expected
