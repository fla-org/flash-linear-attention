# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from fla.ops.generalized_delta_rule.dplr import chunk_dplr_delta_rule
from fla.ops.generalized_delta_rule.dplr.backends import tilelang
from fla.ops.generalized_delta_rule.dplr.backends.tilelang import DPLRTileLangBackend
from fla.ops.generalized_delta_rule.dplr.backends.tilelang.schedules import chunk64_schedule_or_none
from fla.ops.generalized_delta_rule.dplr.chunk import gate_bound_is_safe
from fla.ops.generalized_delta_rule.dplr.naive import dplr_recurrence
from fla.utils import assert_close, device, get_device_capability, get_device_smem_optin

_TILELANG_USABLE = DPLRTileLangBackend.is_available()
_DISPATCH_DISABLED = os.environ.get("FLA_DISABLE_BACKEND_DISPATCH") == "1"
_CUDA_AVAILABLE = torch.cuda.is_available()

requires_cuda = pytest.mark.skipif(
    not _CUDA_AVAILABLE,
    reason='verifier device queries need CUDA',
)
requires_tilelang_route = pytest.mark.skipif(
    _DISPATCH_DISABLED or not _TILELANG_USABLE,
    reason='TileLang backend not available or dispatch disabled',
)


def _cs64_routed(K: int) -> bool:
    if not _CUDA_AVAILABLE:
        return False
    cc_major, cc_minor = get_device_capability(0)
    if cc_major < 12:
        # schedulable but measurably slower than Triton on pre-cc12 devices
        return False
    return chunk64_schedule_or_none(
        K=K, V=K, in_dtype='bfloat16',
        smem_cap=get_device_smem_optin(0), cc=cc_major * 10 + cc_minor,
    ) is not None


def _varlen_cs16_routed() -> bool:
    if not _CUDA_AVAILABLE:
        return False
    cc_major, _ = get_device_capability(0)
    # schedulable but not measurably faster on pre-cc12 devices
    return cc_major >= 12


def _verifier_inputs(
    K: int = 64,
    V: int | None = None,
    dtype: torch.dtype = torch.bfloat16,
    gk_dtype: torch.dtype | None = None,
    B: int = 4,
    H: int = 32,
):
    V = K if V is None else V

    def make(d, dt=dtype):
        return torch.empty(B, 16, H, d, dtype=dt, device=device)

    return make(K), make(K), make(V), make(K), make(K), make(K, gk_dtype or dtype)


@requires_cuda
@pytest.mark.parametrize(('K', 'dtype', 'chunk_size'), [(64, torch.bfloat16, 32), (128, torch.bfloat16, 32), (64, torch.float16, 16)])
def test_chunk_verifier_accepts(K: int, dtype: torch.dtype, chunk_size: int):
    ok, reason = DPLRTileLangBackend().chunk_dplr_delta_rule_verifier(
        *_verifier_inputs(K=K, dtype=dtype), safe_gate=True, chunk_size=chunk_size,
    )
    assert ok and reason is None


@requires_cuda
def test_chunk_verifier_accepts_cp():
    # CP requires a real context: cu_seqlens set, no initial_state, no final state
    cp_context = SimpleNamespace(
        cu_seqlens=torch.tensor([0, 16, 32, 48, 64], dtype=torch.int32, device=device),
    )
    ok, reason = DPLRTileLangBackend().chunk_dplr_delta_rule_verifier(
        *_verifier_inputs(), safe_gate=True, chunk_size=32, cp_context=cp_context,
    )
    assert ok and reason is None


@requires_cuda
def test_chunk_verifier_accepts_fp32_gk():
    # gk may stay fp32 while activations are fp16/bf16 (FLA's own test convention)
    ok, reason = DPLRTileLangBackend().chunk_dplr_delta_rule_verifier(
        *_verifier_inputs(gk_dtype=torch.float32), safe_gate=True, chunk_size=32,
    )
    assert ok and reason is None


@requires_cuda
@pytest.mark.parametrize('K', [64, 128])
def test_chunk_verifier_rejects_chunk64_on_cc90(monkeypatch, K: int):
    # every BT=64 schedule launches on sm_90's 232448B optin, but cs64 measured
    # 0.68-1.05x vs Triton on H800 (rect and varlen, both head dims), so the
    # route is accepted only on cc12x
    monkeypatch.setattr(tilelang, 'get_device_smem_optin', lambda idx: 232448)
    monkeypatch.setattr(tilelang, 'get_device_capability', lambda idx: (9, 0))
    ok, reason = DPLRTileLangBackend().chunk_dplr_delta_rule_verifier(
        *_verifier_inputs(K=K), safe_gate=True, lower_bound=-0.61, chunk_size=64,
    )
    assert not ok and 'slower than Triton at chunk_size 64' in reason


@requires_cuda
def test_chunk_verifier_rejects_safe_gate_chunk64(monkeypatch):
    # safe_gate's documented [-5, 0) range overflows the centered scheme at
    # chunk_size 64 (half-range 231 log2), so the route is rejected even where
    # every K=64 BT=64 stage fits (cc120's 101376B optin)
    monkeypatch.setattr(tilelang, 'get_device_smem_optin', lambda idx: 101376)
    monkeypatch.setattr(tilelang, 'get_device_capability', lambda idx: (12, 0))
    ok, reason = DPLRTileLangBackend().chunk_dplr_delta_rule_verifier(
        *_verifier_inputs(K=64), safe_gate=True, chunk_size=64,
    )
    assert not ok and 'requires safe_gate or a lower_bound' in reason


@requires_cuda
@pytest.mark.parametrize(('cc', 'accepted'), [((9, 0), False), ((12, 0), True)])
def test_chunk_verifier_varlen_cs16_gate(monkeypatch, cc, accepted):
    # varlen cs16 measured 0.83-1.02x vs Triton on sm_90 (no win at any size),
    # while cc12x keeps it (1.08-1.23x at h2560/h4096) — rejected below cc12
    monkeypatch.setattr(tilelang, 'get_device_smem_optin', lambda idx: 232448)
    monkeypatch.setattr(tilelang, 'get_device_capability', lambda idx: cc)
    cu = torch.tensor([0, 256, 500, 760, 1000], dtype=torch.int32, device=device)
    ok, reason = DPLRTileLangBackend().chunk_dplr_delta_rule_verifier(
        *_verifier_inputs(K=64), safe_gate=True, chunk_size=16, cu_seqlens=cu,
    )
    if accepted:
        assert ok and reason is None
    else:
        assert not ok and 'chunk_size 16 on variable-length inputs' in reason


@requires_cuda
def test_chunk_verifier_accepts_lower_bound():
    # a caller-asserted gate bound licenses the route without safe_gate=True:
    # |-1| keeps the cs32 half-range at 23 log2
    ok, reason = DPLRTileLangBackend().chunk_dplr_delta_rule_verifier(
        *_verifier_inputs(), safe_gate=False, lower_bound=-1, chunk_size=32,
    )
    assert ok and reason is None


@requires_cuda
def test_chunk_verifier_accepts_lower_bound_chunk64(monkeypatch):
    # RWKV7's w is architecturally clamped to (-0.61, 0), which keeps the cs64
    # half-range at 28 log2
    monkeypatch.setattr(tilelang, 'get_device_smem_optin', lambda idx: 101376)
    monkeypatch.setattr(tilelang, 'get_device_capability', lambda idx: (12, 0))
    ok, reason = DPLRTileLangBackend().chunk_dplr_delta_rule_verifier(
        *_verifier_inputs(K=64), safe_gate=False, lower_bound=-0.61, chunk_size=64,
    )
    assert ok and reason is None


def test_gate_bound_is_safe_exact_span():
    # the a-side operand spans chunk_size/2 + 1 rows: the exclusive cumsum
    # ge[0] = 0 is centered against the inclusive gi[mid]. The helper must
    # reject bounds whose true exponent overflows fp32 even where the
    # chunk_size/2 estimate still passed (9*10.39*log2(e) = 135 log2)
    assert not gate_bound_is_safe(-10.39, 16)
    # the documented safe_gate range [-5, 0) stays licensed at cs16/cs32
    # (65 / 123 log2) and rejected at cs64 (238 log2)
    assert gate_bound_is_safe(-5, 16)
    assert gate_bound_is_safe(-5, 32)
    assert not gate_bound_is_safe(-5, 64)


@requires_cuda
@pytest.mark.parametrize(
    ('case', 'reason'),
    [
        ('fp32', 'does not support dtype'),
        ('dtype_mismatch', 'dtypes to match'),
        ('kv_mismatch', 'K == V'),
        ('head_dim', 'head dim'),
        ('safe_gate', 'requires safe_gate or a lower_bound'),
        ('lower_bound_unfit', 'requires safe_gate or a lower_bound'),
        ('lower_bound_positive', 'lower_bound < 0'),
        ('chunk64_a100_k128', 'no launchable backward schedule'),
        ('chunk64_small_smem_k128', 'no launchable backward schedule'),
        ('chunk16_k128', 'slower than Triton'),
        ('chunk48', 'chunk_size'),
        ('small_grid', 'small grids'),
        ('low_small_grid', 'low-smem stream backward'),
        ('cp_initial_state', 'initial_state with CP'),
        ('cp_final_state', 'output_final_state with CP'),
        ('cp_no_cu_seqlens', 'cu_seqlens for CP'),
    ],
)
def test_chunk_verifier_rejects(monkeypatch, case: str, reason: str):
    kwargs = {'safe_gate': True}
    if case == 'fp32':
        args = _verifier_inputs(dtype=torch.float32)
    elif case == 'dtype_mismatch':
        args = list(_verifier_inputs())
        args[1] = torch.empty_like(args[1], dtype=torch.float32)
        args = tuple(args)
    elif case == 'kv_mismatch':
        args = _verifier_inputs(K=64, V=128)
    elif case == 'head_dim':
        args = _verifier_inputs(K=100, V=100)
    elif case == 'safe_gate':
        args = _verifier_inputs()
        kwargs['safe_gate'] = False
    elif case == 'lower_bound_unfit':
        # |-5| pushes the cs64 half-range to 231 log2, past the fp32 limit
        args = _verifier_inputs()
        kwargs['safe_gate'] = False
        kwargs['lower_bound'] = -5
        kwargs['chunk_size'] = 64
    elif case == 'lower_bound_positive':
        # a non-negative bound is invalid (gk is a log-decay < 0) even with
        # safe_gate=True, so both routes surface the same ValueError
        args = _verifier_inputs()
        kwargs['lower_bound'] = 0.5
    elif case == 'chunk64_a100_k128':
        # high=297472B, mid=215552B and low=167936B all exceed A100's 166912B optin
        monkeypatch.setattr(tilelang, 'get_device_smem_optin', lambda idx: 166912)
        monkeypatch.setattr(tilelang, 'get_device_capability', lambda idx: (8, 0))
        args = _verifier_inputs(K=128)
        kwargs['lower_bound'] = -0.61
        kwargs['chunk_size'] = 64
    elif case == 'chunk64_small_smem_k128':
        # every K=128 stream schedule (mid=215552B, low=167936B) exceeds the
        # 99KB cap; the fused A-backward (98432B off cc90) is not the binding
        # stage here
        monkeypatch.setattr(tilelang, 'get_device_smem_optin', lambda idx: 101376)
        monkeypatch.setattr(tilelang, 'get_device_capability', lambda idx: (12, 0))
        args = _verifier_inputs(K=128)
        kwargs['lower_bound'] = -0.61
        kwargs['chunk_size'] = 64
    elif case == 'chunk16_k128':
        args = _verifier_inputs(K=128)
        kwargs['chunk_size'] = 16
    elif case == 'small_grid':
        args = _verifier_inputs(B=1, H=1)
    elif case == 'low_small_grid':
        # cc120-class 99KB cap forces the low stream schedule at K=128;
        # N*H=64 below half the (pinned) SM count must fall back
        monkeypatch.setattr(tilelang, 'get_device_smem_optin', lambda idx: 101376)
        monkeypatch.setattr(tilelang, 'get_device_capability', lambda idx: (12, 0))
        monkeypatch.setattr(tilelang, 'get_multiprocessor_count', lambda idx: 188)
        args = _verifier_inputs(B=2, H=32, K=128)
    elif case == 'cp_initial_state':
        args = _verifier_inputs()
        kwargs['initial_state'] = torch.empty(4, 32, 64, 64, device=device)
        kwargs['cp_context'] = SimpleNamespace(
            cu_seqlens=torch.tensor([0, 16, 32, 48, 64], dtype=torch.int32, device=device),
        )
    elif case == 'cp_final_state':
        args = _verifier_inputs()
        kwargs['output_final_state'] = True
        kwargs['cp_context'] = SimpleNamespace(
            cu_seqlens=torch.tensor([0, 16, 32, 48, 64], dtype=torch.int32, device=device),
        )
    elif case == 'cp_no_cu_seqlens':
        args = _verifier_inputs()
        kwargs['cp_context'] = SimpleNamespace()
    else:
        args = _verifier_inputs()
        kwargs['chunk_size'] = 48
    if 'chunk_size' not in kwargs:
        kwargs['chunk_size'] = 32
    ok, why = DPLRTileLangBackend().chunk_dplr_delta_rule_verifier(*args, **kwargs)
    assert not ok and reason in why


@requires_cuda
def test_chunk_lower_bound_must_be_negative():
    with pytest.raises(ValueError, match='lower_bound'):
        chunk_dplr_delta_rule(*_verifier_inputs(), safe_gate=False, lower_bound=0.5)


def _spy_on_tilelang_route(monkeypatch):
    calls = []
    orig = DPLRTileLangBackend.chunk_dplr_delta_rule

    def spy(self, *args, **kwargs):
        calls.append(None)
        return orig(self, *args, **kwargs)

    monkeypatch.setattr(DPLRTileLangBackend, 'chunk_dplr_delta_rule', spy)
    return calls


def _assert_route_parity(monkeypatch, run, names):
    monkeypatch.setenv('FLA_TILELANG', '0')
    ref = run()
    calls = _spy_on_tilelang_route(monkeypatch)
    monkeypatch.setenv('FLA_TILELANG', '1')
    tri = run()
    assert calls, 'TileLang backend route was not taken'
    # cross-backend fp32 accumulation order differs slightly; worst observed 0.0088
    for name, r, t in zip(names, ref, tri):
        assert_close(name, r, t, 0.01)


@requires_tilelang_route
@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'dtype', 'chunk_size', 'disable_recompute', 'use_state'),
    [
        pytest.param(
            *test,
            id="B{}-T{}-H{}-D{}-{}-chunk_size{}-disable_recompute{}-use_state{}".format(*test),
            marks=pytest.mark.skipif(
                test[5] == 64 and not _cs64_routed(test[3]),
                reason='chunk_size 64 is not routed on this device',
            ),
        )
        for test in [
            (8, 512, 32, 64, torch.bfloat16, 32, False, True),
            (8, 512, 32, 64, torch.bfloat16, 32, True, True),
            (8, 512, 32, 128, torch.bfloat16, 32, False, True),
            (8, 512, 32, 64, torch.bfloat16, 16, False, True),
            (8, 512, 32, 64, torch.float16, 32, False, True),
            (8, 63, 32, 64, torch.float16, 16, False, True),
            (8, 512, 32, 64, torch.bfloat16, 64, False, True),
            # RWKV7 training branch: no initial state, no final state
            (8, 512, 32, 64, torch.bfloat16, 32, False, False),
            (8, 512, 32, 64, torch.bfloat16, 64, False, False),
        ]
    ],
)
def test_chunk_tilelang_route_parity(
    monkeypatch,
    B: int,
    T: int,
    H: int,
    D: int,
    dtype: torch.dtype,
    chunk_size: int,
    disable_recompute: bool,
    use_state: bool,
):
    torch.manual_seed(42)
    q = torch.randn(B, T, H, D, dtype=dtype)
    k = torch.randn(B, T, H, D, dtype=dtype)
    v = torch.randn(B, T, H, D, dtype=dtype)
    a = F.normalize(torch.rand(B, T, H, D, dtype=dtype), p=2, dim=-1)
    b = -a
    if chunk_size == 64:
        # safe_gate's [-5, 0) bound does not fit chunk_size 64; RWKV7's
        # architectural clamp on w does
        gk = (-0.61 * torch.sigmoid(5 * torch.randn(B, T, H, D, dtype=torch.float))).to(dtype)
    else:
        gk = F.logsigmoid(torch.randn(B, T, H, D, dtype=torch.float)).to(dtype).clamp(-5, 0)
    h0 = torch.randn(B, H, D, D, dtype=torch.float)
    q, k, v, a, b, gk, h0 = (x.to(device) for x in (q, k, v, a, b, gk, h0))
    do = torch.randn_like(v)
    dht = torch.randn_like(h0)

    def run():
        q_, k_, v_, a_, b_, gk_ = (x.detach().clone().requires_grad_(True) for x in (q, k, v, a, b, gk))
        h0_ = h0.detach().clone().requires_grad_(True) if use_state else None
        o, st = chunk_dplr_delta_rule(
            q=q_, k=k_, v=v_, a=a_, b=b_, gk=gk_,
            scale=1.0,
            initial_state=h0_,
            output_final_state=use_state,
            safe_gate=True,
            lower_bound=-0.61 if chunk_size == 64 else None,
            chunk_size=chunk_size,
            disable_recompute=disable_recompute,
        )
        loss = (o * do).sum()
        if use_state:
            loss = loss + (st * dht).sum()
        loss.backward()
        outs = [o, q_.grad, k_.grad, v_.grad, a_.grad, b_.grad, gk_.grad]
        if use_state:
            outs += [st, h0_.grad]
        return outs

    names = ['o', 'dq', 'dk', 'dv', 'da', 'db', 'dgk'] + (['ht', 'dh0'] if use_state else [])
    _assert_route_parity(monkeypatch, run, names)


@requires_tilelang_route
def test_chunk_tilelang_route_parity_fp32_gk(monkeypatch):
    torch.manual_seed(42)
    B, T, H, D = 8, 512, 32, 64
    dtype = torch.bfloat16
    q = torch.randn(B, T, H, D, dtype=dtype)
    k = torch.randn(B, T, H, D, dtype=dtype)
    v = torch.randn(B, T, H, D, dtype=dtype)
    a = F.normalize(torch.rand(B, T, H, D, dtype=dtype), p=2, dim=-1)
    b = -a
    # FLA's own tests keep gk in fp32 with bf16 activations
    gk = F.logsigmoid(torch.randn(B, T, H, D, dtype=torch.float)).clamp(-5, 0)
    h0 = torch.randn(B, H, D, D, dtype=torch.float)
    q, k, v, a, b, gk, h0 = (x.to(device) for x in (q, k, v, a, b, gk, h0))
    do = torch.randn_like(v)
    dht = torch.randn_like(h0)

    def run():
        q_, k_, v_, a_, b_, gk_, h0_ = (x.detach().clone().requires_grad_(True) for x in (q, k, v, a, b, gk, h0))
        o, st = chunk_dplr_delta_rule(
            q=q_, k=k_, v=v_, a=a_, b=b_, gk=gk_,
            scale=1.0,
            initial_state=h0_,
            output_final_state=True,
            safe_gate=True,
            chunk_size=32,
        )
        ((o * do).sum() + (st * dht).sum()).backward()
        return o, st, q_.grad, k_.grad, v_.grad, a_.grad, b_.grad, gk_.grad, h0_.grad

    _assert_route_parity(monkeypatch, run, ('o', 'ht', 'dq', 'dk', 'dv', 'da', 'db', 'dgk', 'dh0'))


@requires_tilelang_route
@pytest.mark.parametrize('chunk_size', [16, 32, 64])
def test_chunk_tilelang_unsafe_gate_stays_on_triton(monkeypatch, chunk_size: int):
    # safe_gate=False asserts no gate bound, so dispatch must reject the
    # TileLang route and still return the Triton (sub_intra) results. The
    # gates here reach magnitudes that would overflow the mid-chunk-centered
    # tensor-core scheme both backends share.
    torch.manual_seed(42)
    B, T, H, D = 8, 512, 32, 64
    dtype = torch.bfloat16
    q = torch.randn(B, T, H, D, dtype=dtype)
    k = torch.randn(B, T, H, D, dtype=dtype)
    v = torch.randn(B, T, H, D, dtype=dtype)
    a = F.normalize(torch.rand(B, T, H, D, dtype=dtype), p=2, dim=-1)
    b = -a
    gk = (20 * F.logsigmoid(torch.randn(B, T, H, D, dtype=torch.float))).to(dtype)
    q, k, v, a, b, gk = (x.to(device) for x in (q, k, v, a, b, gk))
    do = torch.randn_like(v)

    def run():
        q_, k_, v_, a_, b_, gk_ = (x.detach().clone().requires_grad_(True) for x in (q, k, v, a, b, gk))
        o, _ = chunk_dplr_delta_rule(
            q=q_, k=k_, v=v_, a=a_, b=b_, gk=gk_,
            scale=1.0,
            safe_gate=False,
            chunk_size=chunk_size,
        )
        (o * do).sum().backward()
        return o, q_.grad, k_.grad, v_.grad, a_.grad, b_.grad, gk_.grad

    monkeypatch.setenv('FLA_TILELANG', '0')
    ref = run()
    calls = _spy_on_tilelang_route(monkeypatch)
    monkeypatch.setenv('FLA_TILELANG', '1')
    tri = run()
    assert not calls, 'TileLang route must stay rejected for safe_gate=False'
    assert torch.isfinite(tri[0]).all()
    for name, r, t in zip(('o', 'dq', 'dk', 'dv', 'da', 'db', 'dgk'), ref, tri):
        assert_close(name, r, t, 0.01)


@requires_tilelang_route
@pytest.mark.parametrize('chunk_size', [16, 32])
def test_chunk_tilelang_lower_bound_takes_tilelang_route(monkeypatch, chunk_size: int):
    # safe_gate=False with a fitting lower_bound must take the TileLang route;
    # the Triton reference canonicalizes to the same centered tensor-core
    # scheme, so both sides compute identical math here
    torch.manual_seed(42)
    B, T, H, D = 8, 512, 32, 64
    dtype = torch.bfloat16
    q = torch.randn(B, T, H, D, dtype=dtype)
    k = torch.randn(B, T, H, D, dtype=dtype)
    v = torch.randn(B, T, H, D, dtype=dtype)
    a = F.normalize(torch.rand(B, T, H, D, dtype=dtype), p=2, dim=-1)
    b = -a
    gk = F.logsigmoid(torch.randn(B, T, H, D, dtype=torch.float)).to(dtype).clamp(-1, 0)
    q, k, v, a, b, gk = (x.to(device) for x in (q, k, v, a, b, gk))
    do = torch.randn_like(v)

    def run():
        q_, k_, v_, a_, b_, gk_ = (x.detach().clone().requires_grad_(True) for x in (q, k, v, a, b, gk))
        o, _ = chunk_dplr_delta_rule(
            q=q_, k=k_, v=v_, a=a_, b=b_, gk=gk_,
            scale=1.0,
            safe_gate=False,
            lower_bound=-1,
            chunk_size=chunk_size,
        )
        (o * do).sum().backward()
        return o, q_.grad, k_.grad, v_.grad, a_.grad, b_.grad, gk_.grad

    _assert_route_parity(monkeypatch, run, ('o', 'dq', 'dk', 'dv', 'da', 'db', 'dgk'))


@requires_tilelang_route
@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'dtype', 'chunk_size', 'gate_style'),
    [
        pytest.param(
            *test,
            id="B{}-T{}-H{}-D{}-{}-chunk_size{}-{}".format(*test),
            marks=pytest.mark.skipif(
                test[5] == 64 and not _cs64_routed(test[3]),
                reason='chunk_size 64 is not routed on this device',
            ),
        )
        for test in [
            # gates pushed toward the documented -5 bound: gk is natural-log
            # decay, so the mid-chunk-centered exponents reach up to
            # (BT/2)*5*log2(e) = 115 (BT=32) / 58 (BT=16) log2, the worst
            # spread the safe_gate contract licenses at these chunk sizes
            (8, 512, 32, 64, torch.bfloat16, 32, 'saturated_lb'),
            (8, 512, 32, 64, torch.bfloat16, 16, 'saturated_lb'),
            (8, 512, 32, 128, torch.bfloat16, 32, 'saturated_lb'),
            # RWKV7's w is architecturally clamped to (-0.61, 0), which keeps
            # the BT=64 half-range at 28 log2; saturated to push both ends
            (8, 512, 32, 64, torch.bfloat16, 64, 'rwkv7'),
            (8, 512, 32, 128, torch.bfloat16, 64, 'rwkv7'),
        ]
    ],
)
def test_chunk_tilelang_route_parity_gate_stress(
    monkeypatch,
    B: int,
    T: int,
    H: int,
    D: int,
    dtype: torch.dtype,
    chunk_size: int,
    gate_style: str,
):
    torch.manual_seed(42)
    q = torch.randn(B, T, H, D, dtype=dtype)
    k = torch.randn(B, T, H, D, dtype=dtype)
    v = torch.randn(B, T, H, D, dtype=dtype)
    a = F.normalize(torch.rand(B, T, H, D, dtype=dtype), p=2, dim=-1)
    b = -a
    if gate_style == 'saturated_lb':
        # KDA's convention (tests/ops/test_kda.py): amplify the logits so the
        # clamp pins a fraction of gates at the documented -5 bound. Sustained
        # pinning of most gates is excluded on purpose: at cs32 the Triton
        # reference's dgk diverges from the true recurrence far beyond parity
        # tolerance there (measured err ratio ~0.5 vs TileLang's ~0.17 on
        # sm_120), so parity is undefined
        gk = (F.logsigmoid(torch.randn(B, T, H, D, dtype=torch.float)) / 0.6).clamp(-5, 0).to(dtype)
    else:
        # sigmoid saturates to 0/1, pinning gk at the ends of (-0.61, 0)
        gk = (-0.61 * torch.sigmoid(5 * torch.randn(B, T, H, D, dtype=torch.float))).to(dtype)
    h0 = torch.randn(B, H, D, D, dtype=torch.float)
    q, k, v, a, b, gk, h0 = (x.to(device) for x in (q, k, v, a, b, gk, h0))
    do = torch.randn_like(v)
    dht = torch.randn_like(h0)

    def run():
        q_, k_, v_, a_, b_, gk_, h0_ = (x.detach().clone().requires_grad_(True) for x in (q, k, v, a, b, gk, h0))
        o, st = chunk_dplr_delta_rule(
            q=q_, k=k_, v=v_, a=a_, b=b_, gk=gk_,
            scale=1.0,
            initial_state=h0_,
            output_final_state=True,
            safe_gate=True,
            lower_bound=-0.61 if chunk_size == 64 else None,
            chunk_size=chunk_size,
        )
        ((o * do).sum() + (st * dht).sum()).backward()
        return o, st, q_.grad, k_.grad, v_.grad, a_.grad, b_.grad, gk_.grad, h0_.grad

    _assert_route_parity(monkeypatch, run, ('o', 'ht', 'dq', 'dk', 'dv', 'da', 'db', 'dgk', 'dh0'))


@requires_tilelang_route
def test_chunk_tilelang_safe_gate_chunk64_stays_on_triton(monkeypatch):
    # safe_gate's documented [-5, 0) range overflows the centered scheme at
    # chunk_size 64, so dispatch must reject the route regardless of the
    # (here mild) gates actually supplied
    torch.manual_seed(42)
    B, T, H, D = 8, 512, 32, 64
    dtype = torch.bfloat16
    q = torch.randn(B, T, H, D, dtype=dtype)
    k = torch.randn(B, T, H, D, dtype=dtype)
    v = torch.randn(B, T, H, D, dtype=dtype)
    a = F.normalize(torch.rand(B, T, H, D, dtype=dtype), p=2, dim=-1)
    b = -a
    gk = F.logsigmoid(torch.randn(B, T, H, D, dtype=torch.float)).to(dtype).clamp(-5, 0)
    q, k, v, a, b, gk = (x.to(device) for x in (q, k, v, a, b, gk))
    do = torch.randn_like(v)

    def run():
        q_, k_, v_, a_, b_, gk_ = (x.detach().clone().requires_grad_(True) for x in (q, k, v, a, b, gk))
        o, _ = chunk_dplr_delta_rule(
            q=q_, k=k_, v=v_, a=a_, b=b_, gk=gk_,
            scale=1.0,
            safe_gate=True,
            chunk_size=64,
        )
        (o * do).sum().backward()
        return o, q_.grad, k_.grad, v_.grad, a_.grad, b_.grad, gk_.grad

    monkeypatch.setenv('FLA_TILELANG', '0')
    ref = run()
    calls = _spy_on_tilelang_route(monkeypatch)
    monkeypatch.setenv('FLA_TILELANG', '1')
    tri = run()
    assert not calls, 'TileLang route must stay rejected for safe_gate=True with chunk_size=64'
    for name, r, t in zip(('o', 'dq', 'dk', 'dv', 'da', 'db', 'dgk'), ref, tri):
        assert_close(name, r, t, 0.01)


@requires_tilelang_route
@pytest.mark.parametrize(
    ('chunk_size', 'pin'),
    [
        pytest.param(
            chunk_size,
            pin,
            id=f'chunk_size{chunk_size}-pin{pin}',
            marks=pytest.mark.skipif(
                chunk_size == 64 and not _cs64_routed(64),
                reason='chunk_size 64 is not routed on this device',
            ),
        )
        for chunk_size, pin in [(16, -5.0), (32, -5.0), (64, -2.0), (64, -0.61)]
    ],
)
def test_chunk_tilelang_sustained_gate_pin_stress(monkeypatch, chunk_size: int, pin: float):
    # every gate pinned at the bound for the whole sequence: the licensed
    # half-range must stay finite and track the fp32 recurrence. dgk is
    # ill-conditioned in this regime for any chunked scheme (RMS err ratio vs
    # the baseline at the cs32 -5 pin, measured on sm_120: TileLang ~0.17,
    # the Triton reference ~0.5), so parity is asserted against the baseline
    # with a relaxed dgk tolerance; all other outputs match the usual
    # naive-parity bars
    torch.manual_seed(42)
    B, T, H, D = 8, 512, 16, 64
    dtype = torch.bfloat16
    q = torch.randn(B, T, H, D, dtype=dtype)
    k = torch.randn(B, T, H, D, dtype=dtype)
    v = torch.randn(B, T, H, D, dtype=dtype)
    a = F.normalize(torch.rand(B, T, H, D, dtype=dtype), p=2, dim=-1)
    b = -a
    gk = torch.full((B, T, H, D), pin, dtype=dtype)
    h0 = torch.randn(B, H, D, D, dtype=torch.float)
    q, k, v, a, b, gk, h0 = (x.to(device) for x in (q, k, v, a, b, gk, h0))
    do = torch.randn_like(v)
    dht = torch.randn_like(h0)

    def run(fn):
        q_, k_, v_, a_, b_, gk_, h0_ = (x.detach().clone().requires_grad_(True) for x in (q, k, v, a, b, gk, h0))
        if fn == 'naive':
            o, st = _naive_recurrence(q_, k_, v_, a_, b_, gk_, h0_)
        else:
            o, st = chunk_dplr_delta_rule(
                q=q_, k=k_, v=v_, a=a_, b=b_, gk=gk_,
                initial_state=h0_, output_final_state=True,
                safe_gate=True, lower_bound=pin if chunk_size == 64 else None,
                chunk_size=chunk_size,
            )
        ((o * do).sum() + (st * dht).sum()).backward()
        return o, st, q_.grad, k_.grad, v_.grad, a_.grad, b_.grad, gk_.grad, h0_.grad

    calls = _spy_on_tilelang_route(monkeypatch)
    monkeypatch.setenv('FLA_TILELANG', '1')
    tri = run('op')
    assert calls, 'TileLang backend route was not taken'
    for x in tri:
        assert torch.isfinite(x).all()
    ref = run('naive')
    for name, r, t in zip(_NAIVE_PARITY_NAMES, ref, tri):
        assert_close(name, r, t, 0.007 if name == 'o' else (0.25 if name == 'dgk' else 0.008))


@requires_tilelang_route
@pytest.mark.parametrize(
    ('H', 'D', 'cu_seqlens', 'dtype', 'chunk_size', 'use_state'),
    [
        pytest.param(
            *test,
            id="H{}-D{}-cu_seqlens{}-{}-chunk_size{}-use_state{}".format(*test),
            marks=pytest.mark.skipif(
                test[4] == 16 and not _varlen_cs16_routed(),
                reason='varlen chunk_size 16 is not routed on this device',
            ),
        )
        for test in [
            (32, 64, [0, 256, 500, 760, 1000], torch.bfloat16, 32, True),
            (32, 128, [0, 256, 500, 760, 1000], torch.bfloat16, 32, True),
            (32, 64, [0, 256, 500, 760, 1000], torch.bfloat16, 16, True),
            (32, 64, [0, 256, 500, 760, 1000], torch.float16, 32, True),
            (32, 64, [0, 256, 500, 760, 1000], torch.bfloat16, 32, False),
        ]
    ],
)
def test_chunk_varlen_tilelang_route_parity(
    monkeypatch,
    H: int,
    D: int,
    cu_seqlens: list[int],
    dtype: torch.dtype,
    chunk_size: int,
    use_state: bool,
):
    torch.manual_seed(42)
    N = len(cu_seqlens) - 1
    T = cu_seqlens[-1]
    cu_seqlens = torch.tensor(cu_seqlens, dtype=torch.int32, device=device)

    q = torch.randn(1, T, H, D, dtype=dtype)
    k = torch.randn(1, T, H, D, dtype=dtype)
    v = torch.randn(1, T, H, D, dtype=dtype)
    a = F.normalize(torch.rand(1, T, H, D, dtype=dtype), p=2, dim=-1)
    b = -a
    gk = F.logsigmoid(torch.randn(1, T, H, D, dtype=torch.float)).to(dtype).clamp(-5, 0)
    h0 = torch.randn(N, H, D, D, dtype=torch.float)
    q, k, v, a, b, gk, h0 = (x.to(device) for x in (q, k, v, a, b, gk, h0))
    do = torch.randn_like(v)
    dht = torch.randn_like(h0)

    def run():
        q_, k_, v_, a_, b_, gk_ = (x.detach().clone().requires_grad_(True) for x in (q, k, v, a, b, gk))
        h0_ = h0.detach().clone().requires_grad_(True) if use_state else None
        o, st = chunk_dplr_delta_rule(
            q=q_, k=k_, v=v_, a=a_, b=b_, gk=gk_,
            initial_state=h0_,
            output_final_state=use_state,
            cu_seqlens=cu_seqlens,
            safe_gate=True,
            chunk_size=chunk_size,
        )
        loss = (o * do).sum()
        if use_state:
            loss = loss + (st * dht).sum()
        loss.backward()
        outs = [o, q_.grad, k_.grad, v_.grad, a_.grad, b_.grad, gk_.grad]
        if use_state:
            outs += [st, h0_.grad]
        return outs

    names = ['o', 'dq', 'dk', 'dv', 'da', 'db', 'dgk'] + (['ht', 'dh0'] if use_state else [])
    _assert_route_parity(monkeypatch, run, names)


def _naive_recurrence(q, k, v, a, b, gk, h0):
    # per-token fp32 PyTorch baseline (no chunk math); dplr_recurrence works
    # on [B, H, T, D] and applies the K**-0.5 scale internally
    o, st = dplr_recurrence(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
        a.transpose(1, 2), b.transpose(1, 2), gk.transpose(1, 2),
        initial_state=h0, output_final_state=True,
    )
    return o.transpose(1, 2), st


def _assert_naive_parity(monkeypatch, inputs, do, dht, names, call):
    q, k, v, a, b, gk, h0 = inputs

    def run(fn):
        q_, k_, v_, a_, b_, gk_ = (x.detach().clone().requires_grad_(True) for x in (q, k, v, a, b, gk))
        h0_ = h0.detach().clone().requires_grad_(True)
        o, st = call(fn, q_, k_, v_, a_, b_, gk_, h0_)
        ((o * do).sum() + (st * dht).sum()).backward()
        return o, st, q_.grad, k_.grad, v_.grad, a_.grad, b_.grad, gk_.grad, h0_.grad

    calls = _spy_on_tilelang_route(monkeypatch)
    monkeypatch.setenv('FLA_TILELANG', '1')
    tri = run('op')
    assert calls, 'TileLang backend route was not taken'
    ref = run('naive')
    # same ratios test_dplr_delta uses for the Triton path vs the fp32 ref
    for name, r, t in zip(names, ref, tri):
        assert_close(name, r, t, 0.007 if name == 'o' else 0.008)


_NAIVE_PARITY_NAMES = ('o', 'ht', 'dq', 'dk', 'dv', 'da', 'db', 'dgk', 'dh0')


@requires_tilelang_route
@pytest.mark.parametrize(
    ('T', 'D', 'dtype', 'chunk_size', 'gate_style'),
    [
        pytest.param(
            *test,
            id="T{}-D{}-{}-chunk_size{}-{}".format(*test),
            marks=pytest.mark.skipif(
                test[3] == 64 and not _cs64_routed(test[1]),
                reason='chunk_size 64 is not routed on this device',
            ),
        )
        for test in [
            (256, 64, torch.bfloat16, 32, 'standard'),
            (256, 64, torch.bfloat16, 16, 'standard'),
            (256, 128, torch.bfloat16, 32, 'standard'),
            (256, 64, torch.float16, 32, 'standard'),
            (256, 64, torch.bfloat16, 64, 'standard'),
            (256, 64, torch.bfloat16, 32, 'saturated_lb'),
            (256, 128, torch.bfloat16, 64, 'rwkv7'),
        ]
    ],
)
def test_chunk_tilelang_naive_ref_parity(
    monkeypatch,
    T: int,
    D: int,
    dtype: torch.dtype,
    chunk_size: int,
    gate_style: str,
):
    torch.manual_seed(42)
    B, H = 8, 32
    q = torch.randn(B, T, H, D, dtype=dtype)
    k = torch.randn(B, T, H, D, dtype=dtype)
    v = torch.randn(B, T, H, D, dtype=dtype)
    a = F.normalize(torch.rand(B, T, H, D, dtype=dtype), p=2, dim=-1)
    b = -a
    if gate_style == 'saturated_lb':
        gk = (F.logsigmoid(torch.randn(B, T, H, D, dtype=torch.float)) / 0.6).clamp(-5, 0).to(dtype)
    elif gate_style == 'rwkv7':
        gk = (-0.61 * torch.sigmoid(5 * torch.randn(B, T, H, D, dtype=torch.float))).to(dtype)
    else:
        gk = F.logsigmoid(torch.randn(B, T, H, D, dtype=torch.float)).to(dtype).clamp(-5, 0)
    h0 = torch.randn(B, H, D, D, dtype=torch.float)
    q, k, v, a, b, gk, h0 = (x.to(device) for x in (q, k, v, a, b, gk, h0))
    do = torch.randn_like(v)
    dht = torch.randn_like(h0)

    def call(fn, q_, k_, v_, a_, b_, gk_, h0_):
        if fn == 'naive':
            return _naive_recurrence(q_, k_, v_, a_, b_, gk_, h0_)
        return chunk_dplr_delta_rule(
            q=q_, k=k_, v=v_, a=a_, b=b_, gk=gk_,
            initial_state=h0_, output_final_state=True,
            safe_gate=True, lower_bound=-0.61 if chunk_size == 64 else None,
            chunk_size=chunk_size,
        )

    _assert_naive_parity(monkeypatch, (q, k, v, a, b, gk, h0), do, dht, _NAIVE_PARITY_NAMES, call)


@requires_tilelang_route
@pytest.mark.parametrize(
    ('D', 'cu_seqlens', 'dtype', 'chunk_size'),
    [
        pytest.param(*test, id="D{}-cu_seqlens{}-{}-chunk_size{}".format(*test))
        for test in [
            (64, [0, 130, 260, 390, 512], torch.bfloat16, 32),
            (128, [0, 130, 260, 390, 512], torch.bfloat16, 32),
        ]
    ],
)
def test_chunk_varlen_tilelang_naive_ref_parity(
    monkeypatch,
    D: int,
    cu_seqlens: list[int],
    dtype: torch.dtype,
    chunk_size: int,
):
    torch.manual_seed(42)
    N = len(cu_seqlens) - 1
    T = cu_seqlens[-1]
    H = 32
    cu = torch.tensor(cu_seqlens, dtype=torch.int32, device=device)

    q = torch.randn(1, T, H, D, dtype=dtype)
    k = torch.randn(1, T, H, D, dtype=dtype)
    v = torch.randn(1, T, H, D, dtype=dtype)
    a = F.normalize(torch.rand(1, T, H, D, dtype=dtype), p=2, dim=-1)
    b = -a
    gk = F.logsigmoid(torch.randn(1, T, H, D, dtype=torch.float)).to(dtype).clamp(-5, 0)
    h0 = torch.randn(N, H, D, D, dtype=torch.float)
    q, k, v, a, b, gk, h0 = (x.to(device) for x in (q, k, v, a, b, gk, h0))
    do = torch.randn_like(v)
    dht = torch.randn_like(h0)

    def call(fn, q_, k_, v_, a_, b_, gk_, h0_):
        if fn == 'naive':
            # the baseline has no varlen form; run each sequence and repack
            outs, sts = [], []
            for i in range(N):
                s, e = cu_seqlens[i], cu_seqlens[i + 1]
                o_i, st_i = _naive_recurrence(
                    q_[:, s:e], k_[:, s:e], v_[:, s:e],
                    a_[:, s:e], b_[:, s:e], gk_[:, s:e], h0_[i: i + 1],
                )
                outs.append(o_i)
                sts.append(st_i)
            return torch.cat(outs, 1), torch.cat(sts, 0)
        return chunk_dplr_delta_rule(
            q=q_, k=k_, v=v_, a=a_, b=b_, gk=gk_,
            initial_state=h0_, output_final_state=True,
            cu_seqlens=cu, safe_gate=True, chunk_size=chunk_size,
        )

    _assert_naive_parity(monkeypatch, (q, k, v, a, b, gk, h0), do, dht, _NAIVE_PARITY_NAMES, call)


@requires_tilelang_route
def test_chunk_tilelang_fwd_opcheck():
    torch.manual_seed(42)
    B, T, H, D = 2, 64, 8, 64
    dtype = torch.bfloat16
    q = torch.randn(B, T, H, D, dtype=dtype, device=device)
    k = torch.randn(B, T, H, D, dtype=dtype, device=device)
    v = torch.randn(B, T, H, D, dtype=dtype, device=device)
    a = F.normalize(torch.rand(B, T, H, D, dtype=dtype, device=device), p=2, dim=-1)
    b = -a
    gk = F.logsigmoid(torch.randn(B, T, H, D, dtype=torch.float, device=device)).clamp(-5, 0)
    h0 = torch.randn(B, H, D, D, dtype=torch.float, device=device)
    cu = torch.empty((0,), dtype=torch.int32, device=device)

    torch.library.opcheck(
        torch.ops.fla.chunk_dplr_delta_rule_fwd,
        (q, k, v, a, b, gk, h0, cu, 1.0, True, True, False, 32),
    )


@requires_tilelang_route
def test_chunk_tilelang_torch_compile_fullgraph_smoke():
    from fla.ops.generalized_delta_rule.dplr.backends.tilelang.chunk import chunk_dplr_delta_rule_tilelang

    torch.manual_seed(42)
    B, T, H, D = 2, 256, 8, 64
    dtype = torch.bfloat16
    q = torch.randn(B, T, H, D, dtype=dtype, device=device)
    k = torch.randn(B, T, H, D, dtype=dtype, device=device)
    v = torch.randn(B, T, H, D, dtype=dtype, device=device)
    a = F.normalize(torch.rand(B, T, H, D, dtype=dtype, device=device), p=2, dim=-1)
    b = -a
    gk = F.logsigmoid(torch.randn(B, T, H, D, dtype=torch.float, device=device)).clamp(-5, 0).to(dtype)
    h0 = torch.randn(B, H, D, D, dtype=torch.float, device=device)

    def fn(q, k, v, a, b, gk, h0):
        return chunk_dplr_delta_rule_tilelang(
            q=q, k=k, v=v, a=a, b=b, gk=gk,
            scale=1.0,
            initial_state=h0,
            output_final_state=True,
            safe_gate=True,
            chunk_size=32,
        )

    ref_o, ref_st = fn(q, k, v, a, b, gk, h0)
    compiled = torch.compile(fn, fullgraph=True)
    tri_o, tri_st = compiled(q, k, v, a, b, gk, h0)
    assert_close('o', ref_o, tri_o, 0.005)
    assert_close('ht', ref_st, tri_st, 0.005)


@requires_tilelang_route
def test_chunk_tilelang_checkpoint_elision(monkeypatch):
    from fla.ops.generalized_delta_rule.dplr.backends.tilelang import chunk as tl_chunk
    from fla.ops.generalized_delta_rule.dplr.backends.tilelang.chunk import (
        chunk_dplr_delta_rule_tilelang,
        dplr_checkpoint_context_fn,
    )

    torch.manual_seed(42)
    B, T, H, D = 2, 256, 8, 64
    dtype = torch.bfloat16
    q = torch.randn(B, T, H, D, dtype=dtype, device=device)
    k = torch.randn(B, T, H, D, dtype=dtype, device=device)
    v = torch.randn(B, T, H, D, dtype=dtype, device=device)
    a = F.normalize(torch.rand(B, T, H, D, dtype=dtype, device=device), p=2, dim=-1)
    b = -a
    gk = F.logsigmoid(torch.randn(B, T, H, D, dtype=torch.float, device=device)).clamp(-5, 0).to(dtype)
    h0 = torch.randn(B, H, D, D, dtype=torch.float, device=device)
    do = torch.randn_like(v)
    dht = torch.randn_like(h0)

    elided_calls = []
    orig_elided = tl_chunk._chunk_dplr_delta_rule_fwd_ctx_elided_op

    def elided_spy(*args, **kwargs):
        elided_calls.append(None)
        return orig_elided(*args, **kwargs)

    monkeypatch.setattr(tl_chunk, '_chunk_dplr_delta_rule_fwd_ctx_elided_op', elided_spy)

    def fwd(q, k, v, a, b, gk, h0):
        return chunk_dplr_delta_rule_tilelang(
            q=q, k=k, v=v, a=a, b=b, gk=gk,
            scale=1.0,
            initial_state=h0,
            output_final_state=True,
            safe_gate=True,
            chunk_size=32,
            disable_recompute=True,
        )

    def run(use_checkpoint):
        leaves = (x.detach().clone().requires_grad_(True) for x in (q, k, v, a, b, gk, h0))
        q_, k_, v_, a_, b_, gk_, h0_ = leaves
        if use_checkpoint:
            o, st = torch.utils.checkpoint.checkpoint(
                fwd, q_, k_, v_, a_, b_, gk_, h0_,
                use_reentrant=False,
                context_fn=dplr_checkpoint_context_fn,
            )
        else:
            o, st = fwd(q_, k_, v_, a_, b_, gk_, h0_)
        ((o * do).sum() + (st * dht).sum()).backward()
        return o, st, q_.grad, k_.grad, v_.grad, a_.grad, b_.grad, gk_.grad, h0_.grad

    ref = run(use_checkpoint=False)
    tri = run(use_checkpoint=True)
    assert elided_calls, 'checkpoint forward did not take the ctx-elided route'
    for name, r, t in zip(('o', 'ht', 'dq', 'dk', 'dv', 'da', 'db', 'dgk', 'dh0'), ref, tri):
        assert_close(name, r, t, 0.01)


@pytest.mark.smoke
@requires_cuda
def test_varlen_layout_cache_invalidation_and_inference_mode(monkeypatch):
    from collections import deque

    from fla.ops.generalized_delta_rule.dplr.backends.tilelang import layout as tl_layout

    monkeypatch.setattr(tl_layout, '_VARLEN_LAYOUT_CACHE', deque(maxlen=4))
    cache = tl_layout._VARLEN_LAYOUT_CACHE

    # Normal eager call populates cache and reuses entry while unchanged.
    cu = torch.tensor([0, 16, 32], dtype=torch.int32, device=device)
    layout1 = tl_layout.build_varlen_chunk_layout(cu, 16, 32)
    layout2 = tl_layout.build_varlen_chunk_layout(cu, 16, 32)
    assert layout2 is layout1
    assert len(cache) == 1
    assert not layout1.chunk_indices.is_inference()
    assert not layout1.chunk_offsets.is_inference()

    # In-place mutation with unchanged total_tokens/chunk_size invalidates cache.
    cu.copy_(torch.tensor([0, 32, 32], dtype=torch.int32, device=device))
    layout3 = tl_layout.build_varlen_chunk_layout(cu, 16, 32)
    ref = tl_layout.build_varlen_chunk_layout(cu.clone(), 16, 32)
    assert layout3 is not layout1
    assert torch.equal(layout3.chunk_offsets, ref.chunk_offsets)
    assert torch.equal(layout3.chunk_indices, ref.chunk_indices)

    # Calling under torch.inference_mode() with a normal cu_seqlens must bypass cache.
    cache.clear()
    cu_norm = torch.tensor([0, 16, 32], dtype=torch.int32, device=device)
    with torch.inference_mode():
        inf_layout = tl_layout.build_varlen_chunk_layout(cu_norm, 16, 32)
        assert inf_layout.chunk_indices.is_inference()
        assert inf_layout.chunk_offsets.is_inference()
    assert len(cache) == 0

    grad_layout = tl_layout.build_varlen_chunk_layout(cu_norm, 16, 32)
    assert not grad_layout.chunk_indices.is_inference()
    assert not grad_layout.chunk_offsets.is_inference()
    assert len(cache) == 1

    # Inference tensor inputs must bypass cache without reading _version and reflect in-place updates.
    cache.clear()
    with torch.inference_mode():
        cu_inf = torch.tensor([0, 16, 32], dtype=torch.int32, device=device)
        assert cu_inf.is_inference()
        inf1 = tl_layout.build_varlen_chunk_layout(cu_inf, 16, 32)
        assert len(cache) == 0
        cu_inf.copy_(torch.tensor([0, 32, 32], dtype=torch.int32, device=device))
        inf2 = tl_layout.build_varlen_chunk_layout(cu_inf, 16, 32)
        assert len(cache) == 0
        inf_ref = tl_layout.build_varlen_chunk_layout(cu_inf.clone(), 16, 32)
        assert torch.equal(inf2.chunk_offsets, inf_ref.chunk_offsets)
        assert torch.equal(inf2.chunk_indices, inf_ref.chunk_indices)
        assert not torch.equal(inf1.chunk_offsets, inf2.chunk_offsets)

    # torch.compiler.is_compiling() must bypass cache lookup and insertion.
    cache.clear()
    cached = tl_layout.build_varlen_chunk_layout(cu_norm, 16, 32)
    assert len(cache) == 1
    with monkeypatch.context() as m:
        m.setattr(torch.compiler, 'is_compiling', lambda: True)
        compiling_layout = tl_layout.build_varlen_chunk_layout(cu_norm, 16, 32)
        assert compiling_layout is not cached
        assert len(cache) == 1
    cache.clear()
    with monkeypatch.context() as m:
        m.setattr(torch.compiler, 'is_compiling', lambda: True)
        tl_layout.build_varlen_chunk_layout(cu_norm, 16, 32)
        assert len(cache) == 0


@requires_tilelang_route
def test_chunk_tilelang_varlen_layout_cache_end_to_end(monkeypatch):
    from collections import deque

    from fla.ops.generalized_delta_rule.dplr.backends.tilelang import layout as tl_layout
    from fla.ops.generalized_delta_rule.dplr.backends.tilelang.chunk import chunk_dplr_delta_rule_tilelang

    monkeypatch.setattr(tl_layout, '_VARLEN_LAYOUT_CACHE', deque(maxlen=4))
    torch.manual_seed(42)
    T, H, D = 32, 2, 64
    dtype = torch.bfloat16
    q = torch.randn(1, T, H, D, dtype=dtype, device=device)
    k = torch.randn(1, T, H, D, dtype=dtype, device=device)
    v = torch.randn(1, T, H, D, dtype=dtype, device=device)
    a = F.normalize(torch.rand(1, T, H, D, dtype=dtype, device=device), p=2, dim=-1)
    b = -a
    gk = F.logsigmoid(torch.randn(1, T, H, D, dtype=torch.float, device=device)).clamp(-5, 0).to(dtype)

    # In-place cu_seqlens mutation must not reuse stale cached layout.
    cu = torch.tensor([0, 16, 32], dtype=torch.int32, device=device)
    chunk_dplr_delta_rule_tilelang(
        q=q, k=k, v=v, a=a, b=b, gk=gk,
        output_final_state=True, cu_seqlens=cu, safe_gate=True, chunk_size=16,
    )
    cu.copy_(torch.tensor([0, 32, 32], dtype=torch.int32, device=device))
    o_updated, s_updated = chunk_dplr_delta_rule_tilelang(
        q=q, k=k, v=v, a=a, b=b, gk=gk,
        output_final_state=True, cu_seqlens=cu, safe_gate=True, chunk_size=16,
    )
    tl_layout._VARLEN_LAYOUT_CACHE.clear()
    o_ref, s_ref = chunk_dplr_delta_rule_tilelang(
        q=q, k=k, v=v, a=a, b=b, gk=gk,
        output_final_state=True, cu_seqlens=cu, safe_gate=True, chunk_size=16,
    )
    assert torch.equal(o_updated, o_ref)
    assert torch.equal(s_updated, s_ref)

    # Inference-mode call with a normal cu_seqlens must not poison a subsequent grad call.
    tl_layout._VARLEN_LAYOUT_CACHE.clear()
    cu_inf_test = torch.tensor([0, 16, 32], dtype=torch.int32, device=device)
    with torch.inference_mode():
        chunk_dplr_delta_rule_tilelang(
            q=q, k=k, v=v, a=a, b=b, gk=gk,
            output_final_state=True, cu_seqlens=cu_inf_test, safe_gate=True, chunk_size=16,
        )
    qg = q.detach().clone().requires_grad_(True)
    o_grad, s_grad = chunk_dplr_delta_rule_tilelang(
        q=qg, k=k, v=v, a=a, b=b, gk=gk,
        output_final_state=True, cu_seqlens=cu_inf_test, safe_gate=True, chunk_size=16,
    )
    assert o_grad.requires_grad
    assert s_grad.requires_grad
