# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import importlib.metadata
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from fla import backends, utils
from fla.utils import env

_REAL_PATH_EXISTS = Path.exists


@pytest.fixture(autouse=True)
def clear_nvcc_probe_cache():
    env.has_usable_nvcc.cache_clear()
    yield
    env.has_usable_nvcc.cache_clear()


def _configure_no_nvcc(monkeypatch):
    """Hide every nvcc source probed by has_usable_nvcc (CI runners have a real toolkit)."""
    monkeypatch.delenv("CUDA_HOME", raising=False)
    monkeypatch.delenv("CUDA_PATH", raising=False)
    monkeypatch.setattr(env.shutil, "which", lambda name: None)

    def no_such_dist(name):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "files", no_such_dist)

    def fake_exists(self):
        if str(self).startswith("/usr/local/cuda"):
            return False
        return _REAL_PATH_EXISTS(self)

    monkeypatch.setattr(env.Path, "exists", fake_exists)


def test_nvcc_from_cuda_home_env(monkeypatch, tmp_path):
    _configure_no_nvcc(monkeypatch)
    nvcc = tmp_path / "cuda" / "bin" / "nvcc"
    nvcc.parent.mkdir(parents=True)
    nvcc.touch()
    monkeypatch.setenv("CUDA_HOME", str(tmp_path / "cuda"))

    assert env.has_usable_nvcc() is True


def test_nvcc_from_path(monkeypatch):
    _configure_no_nvcc(monkeypatch)
    monkeypatch.setattr(env.shutil, "which", lambda name: "/usr/local/cuda/bin/nvcc")

    assert env.has_usable_nvcc() is True


def test_nvcc_from_pip_wheel(monkeypatch):
    _configure_no_nvcc(monkeypatch)
    monkeypatch.setattr(
        importlib.metadata,
        "files",
        lambda dist: [SimpleNamespace(name="ptxas"), SimpleNamespace(name="nvcc")],
    )

    assert env.has_usable_nvcc() is True


def test_nvcc_pip_wheel_without_nvcc_binary(monkeypatch):
    # nvidia-cuda-nvcc-cu12 ships only ptxas; it must not count as a usable compiler
    _configure_no_nvcc(monkeypatch)
    monkeypatch.setattr(importlib.metadata, "files", lambda dist: [SimpleNamespace(name="ptxas")])

    assert env.has_usable_nvcc() is False


def test_no_nvcc_logs_fallback_once(monkeypatch, caplog):
    _configure_no_nvcc(monkeypatch)

    with caplog.at_level(logging.INFO, logger=env.__name__):
        assert env.has_usable_nvcc() is False
        assert env.has_usable_nvcc() is False

    fallback_messages = [record.message for record in caplog.records if "falling back to Triton" in record.message]
    assert len(fallback_messages) == 1
    assert "FLA_TILELANG=0" in fallback_messages[0]


@pytest.mark.parametrize(
    ('package_available', 'nvcc_available', 'expected'),
    [(True, False, False), (True, True, True), (False, True, False)],
)
def test_tilelang_available(monkeypatch, package_available, nvcc_available, expected):
    monkeypatch.setattr(backends, 'find_spec_cached', lambda name: object() if package_available else None)
    monkeypatch.setattr(backends, 'has_usable_nvcc', lambda: nvcc_available)
    assert backends.TileLangBackend.is_available() is expected


@pytest.mark.parametrize(
    ('triton_above_3_5_0', 'package_available', 'expected'),
    [(False, True, False), (True, True, True), (True, False, False)],
    ids=['triton-3.4', 'triton-3.5', 'no-gluon'],
)
def test_gluon_available(monkeypatch, triton_above_3_5_0, package_available, expected):
    monkeypatch.setattr(utils, 'IS_NVIDIA', True)
    monkeypatch.setattr(backends, 'TRITON_ABOVE_3_5_0', triton_above_3_5_0)
    monkeypatch.setattr(backends, 'find_spec_cached', lambda name: object() if package_available else None)
    assert backends.GluonBackend.is_available() is expected


@pytest.mark.parametrize(('setting', 'expected'), [(None, True), ('0', False), ('1', True)])
def test_tilelang_enabled(monkeypatch, setting, expected):
    if setting is None:
        monkeypatch.delenv('FLA_TILELANG', raising=False)
    else:
        monkeypatch.setenv('FLA_TILELANG', setting)
    assert backends.TileLangBackend().is_enabled() is expected


@pytest.mark.parametrize(
    ('is_npu', 'package_available', 'expected'),
    [(False, True, False), (True, False, False), (True, True, True)],
    ids=['not-npu', 'no-fla-npu', 'npu-with-fla-npu'],
)
def test_ascendc_available(monkeypatch, is_npu, package_available, expected):
    monkeypatch.setattr(utils, 'IS_NPU', is_npu)
    monkeypatch.setattr(backends, 'find_spec_cached', lambda name: object() if package_available else None)
    assert backends.AscendCBackend.is_available() is expected


@pytest.mark.parametrize(
    ('global_flag', 'op_flag', 'expected'),
    [(None, None, False), (None, '0', False), (None, '1', True), ('1', '0', True)],
    ids=['default-off', 'op-off', 'op-on', 'global-override'],
)
def test_ascendc_enabled_and_priority(monkeypatch, global_flag, op_flag, expected):
    for key, val in (('FLA_ASCENDC', global_flag), ('FLA_KDA_ASCENDC', op_flag)):
        if val is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, val)
    backend = backends.AscendCBackend(env_var='FLA_KDA_ASCENDC')
    assert backend.is_enabled() is expected
    assert backend.priority < backends.TritonAscendBackend.priority


@pytest.mark.skipif(backends._DISPATCH_DISABLED, reason='Backend dispatch was disabled before import')
def test_ascendc_graph_index_dispatch_and_fallback(monkeypatch):
    import sys
    import types

    import torch

    import fla.ops.utils  # noqa: F401
    from fla.ops.utils.index import prepare_chunk_indices_static

    calls = []
    fake_npu = types.ModuleType('fla_npu')
    fake_ops = types.ModuleType('fla_npu.ops')
    fake_triton = types.ModuleType('fla_npu.ops.triton')

    def fake_static(cu_seqlens, chunk_size, nt_max):
        calls.append((chunk_size, nt_max))
        return ('ascendc_indices', 'ascendc_offsets')

    fake_triton.prepare_chunk_indices_static = fake_static
    fake_ops.triton = fake_triton
    fake_npu.ops = fake_ops
    monkeypatch.setitem(sys.modules, 'fla_npu', fake_npu)
    monkeypatch.setitem(sys.modules, 'fla_npu.ops', fake_ops)
    monkeypatch.setitem(sys.modules, 'fla_npu.ops.triton', fake_triton)
    monkeypatch.setattr(utils, 'IS_NPU', True)
    monkeypatch.setattr(backends, 'find_spec_cached', lambda name: object() if name == 'fla_npu' else None)
    monkeypatch.setattr(
        backends.AscendCBackend,
        'get_npu_arch',
        staticmethod(lambda dev: 'arch22' if dev.type == 'npu' else None),
    )

    cpu_cu = torch.tensor([0, 64, 64], dtype=torch.int64)
    npu_stub = SimpleNamespace(
        device=SimpleNamespace(type='npu', index=0),
        ndim=1,
        dtype=torch.int64,
        numel=lambda: 3,
    )

    # disabled by default -> fallback to default PyTorch path
    monkeypatch.delenv('FLA_ASCENDC', raising=False)
    monkeypatch.delenv('FLA_GRAPH_ASCENDC', raising=False)
    idx, off = prepare_chunk_indices_static(cpu_cu, 64, 2)
    assert calls == [] and idx.shape == (2, 2) and off.tolist() == [0, 1, 1]

    # enabled + valid A2/A3 NPU tensor -> routed to fla_npu.ops.triton.prepare_chunk_indices_static
    monkeypatch.setenv('FLA_GRAPH_ASCENDC', '1')
    assert prepare_chunk_indices_static(npu_stub, 64, 2) == ('ascendc_indices', 'ascendc_offsets')
    assert calls == [(64, 2)]

    # enabled + CPU tensor -> verifier rejects and falls back cleanly
    idx2, _ = prepare_chunk_indices_static(cpu_cu, 64, 2)
    assert calls == [(64, 2)] and idx2.shape == (2, 2)

    # enabled + A5 (arch35) -> verifier rejects so unsupported SoCs fall back cleanly
    from fla.ops.utils.ascendc import _prepare_chunk_indices_static_verifier
    monkeypatch.setattr(
        backends.AscendCBackend,
        'get_npu_arch',
        staticmethod(lambda dev: 'arch35' if dev.type == 'npu' else None),
    )
    assert _prepare_chunk_indices_static_verifier(npu_stub, 64, 2)[0] is False


def test_ascendc_kda_and_cp_verifier_contracts(monkeypatch):
    import torch

    import fla.ops.cp.backends  # noqa: F401
    import fla.ops.kda  # noqa: F401
    from fla.ops.cp.backends.ascendc import AscendCCPBackend
    from fla.ops.kda.backends.ascendc import (
        _chunk_kda_bwd_verifier,
        _chunk_kda_fwd_verifier,
        _fused_recurrent_kda_fwd_verifier,
        _host_ints,
    )

    assert _host_ints(torch.tensor([0, 64, 128], dtype=torch.int64)) == (0, 64, 128)

    npu_dev = SimpleNamespace(type='npu', index=0)
    cpu_dev = SimpleNamespace(type='cpu', index=None)

    def fake_tensor(shape, dtype=torch.bfloat16, device=npu_dev, contiguous=True):
        numel = 1
        for dim in shape:
            numel *= dim
        return SimpleNamespace(
            shape=tuple(shape),
            ndim=len(shape),
            dtype=dtype,
            device=device,
            numel=lambda n=numel: n,
            is_contiguous=lambda c=contiguous: c,
        )

    cp_ctx = SimpleNamespace(group=object())
    cu_npu = fake_tensor((3,), dtype=torch.int64)

    # A2/A3 (arch22) chunk KDA contracts
    monkeypatch.setattr(backends.AscendCBackend, 'get_npu_arch', staticmethod(lambda dev: 'arch22'))
    q64 = fake_tensor((1, 64, 2, 64))
    v64 = fake_tensor((1, 64, 4, 64))
    g64 = fake_tensor((1, 64, 4, 64), dtype=torch.float32)
    beta = fake_tensor((1, 64, 4), dtype=torch.bfloat16)
    aqk = fake_tensor((1, 64, 4, 64), dtype=torch.float32)
    assert _chunk_kda_fwd_verifier(q64, q64, v64, g64, beta, 0.1, None, False)[0] is True
    assert _chunk_kda_bwd_verifier(q64, q64, v64, beta, aqk, aqk, 0.1, None, v64, None, g=g64)[0] is True

    # reject CPU, CP, graph, intra-card CP, unsupported K/V, and KV256 GVA on A2/A3
    q_cpu = fake_tensor((1, 64, 2, 64), device=cpu_dev)
    assert _chunk_kda_fwd_verifier(q_cpu, q_cpu, v64, g64, beta, 0.1, None, False)[0] is False
    assert _chunk_kda_fwd_verifier(q64, q64, v64, g64, beta, 0.1, None, False, cp_context=cp_ctx)[0] is False
    assert _chunk_kda_fwd_verifier(q64, q64, v64, g64, beta, 0.1, None, False, use_graph=True)[0] is False
    assert _chunk_kda_bwd_verifier(
        q64, q64, v64, beta, aqk, aqk, 0.1, None, v64, None, g=g64, use_graph=True
    )[0] is False
    monkeypatch.setenv('FLA_INTRACARD_CP', '1')
    with torch.inference_mode():
        assert _chunk_kda_fwd_verifier(
            q64, q64, v64, g64, beta, 0.1, None, False, cu_seqlens=cu_npu
        )[0] is False

    q192 = fake_tensor((1, 64, 2, 192))
    assert _chunk_kda_fwd_verifier(q192, q192, q192, q192, fake_tensor((1, 64, 2)), 0.1, None, False)[0] is False
    q256 = fake_tensor((1, 64, 2, 256))
    v256_gva = fake_tensor((1, 64, 4, 256))
    assert _chunk_kda_fwd_verifier(q256, q256, v256_gva, v256_gva, beta, 0.1, None, False)[0] is False
    assert _chunk_kda_bwd_verifier(
        q256, q256, v256_gva, beta, aqk, aqk, 0.1, None, v256_gva, None, g=v256_gva
    )[0] is False
    # KV256 equal heads is accepted for C64 when recompute restrictions are respected
    b2 = fake_tensor((1, 64, 2))
    aqk2 = fake_tensor((1, 64, 2, 64), dtype=torch.float32)
    assert _chunk_kda_fwd_verifier(q256, q256, q256, q256, b2, 0.1, None, False)[0] is True
    assert _chunk_kda_bwd_verifier(q256, q256, q256, b2, aqk2, aqk2, 0.1, None, q256, None, g=q256)[0] is True
    assert _chunk_kda_fwd_verifier(q256, q256, q256, q256, b2, 0.1, None, False, state_v_first=True)[0] is False
    # reject H/HV > 128 (MAX_KDA_HEAD_NUM) and non-1D dt_bias
    q_h256 = fake_tensor((1, 64, 256, 64))
    b_h256 = fake_tensor((1, 64, 256))
    assert _chunk_kda_fwd_verifier(q_h256, q_h256, q_h256, q_h256, b_h256, 0.1, None, False)[0] is False
    q_h128 = fake_tensor((1, 64, 128, 64))
    assert _chunk_kda_fwd_verifier(q_h128, q_h128, q_h256, q_h256, b_h256, 0.1, None, False)[0] is False
    assert _chunk_kda_fwd_verifier(
        q64,
        q64,
        v64,
        g64,
        beta,
        0.1,
        None,
        False,
        dt_bias=fake_tensor((256,), dtype=torch.float32),
        use_gate_in_kernel=True,
    )[0] is True
    assert _chunk_kda_fwd_verifier(
        q64,
        q64,
        v64,
        g64,
        beta,
        0.1,
        None,
        False,
        dt_bias=fake_tensor((4, 64), dtype=torch.float32),
        use_gate_in_kernel=True,
    )[0] is False

    # A5 (arch35) is currently out of scope and must reject cleanly so callers fall back to triton_ascend
    monkeypatch.setattr(backends.AscendCBackend, 'get_npu_arch', staticmethod(lambda dev: 'arch35'))
    q128 = fake_tensor((1, 64, 8, 128), dtype=torch.bfloat16)
    g128 = fake_tensor((1, 64, 8, 128), dtype=torch.bfloat16)
    b8 = fake_tensor((1, 64, 8), dtype=torch.bfloat16)
    a_log8 = fake_tensor((8,), dtype=torch.float32)
    aqk8 = fake_tensor((1, 64, 8, 64), dtype=torch.bfloat16)
    assert _chunk_kda_fwd_verifier(
        q128,
        q128,
        q128,
        g128,
        b8,
        0.1,
        None,
        False,
        A_log=a_log8,
        use_gate_in_kernel=True,
        safe_gate=True,
        lower_bound=-5.0,
    )[0] is False
    assert _chunk_kda_bwd_verifier(
        q128,
        q128,
        q128,
        b8,
        aqk8,
        aqk8,
        0.1,
        None,
        q128,
        None,
        g_org=g128,
        A_log=a_log8,
        use_gate_in_kernel=True,
        safe_gate=True,
        lower_bound=-5.0,
    )[0] is False
    assert _fused_recurrent_kda_fwd_verifier(q128, q128, q128, g128, b8, inplace_final_state=False)[0] is False
    cp_backend = AscendCCPBackend()
    k128 = fake_tensor((1, 64, 2, 128), dtype=torch.bfloat16)
    u128 = fake_tensor((1, 64, 4, 128), dtype=torch.bfloat16)
    gk128 = fake_tensor((1, 64, 4, 128), dtype=torch.float32)
    assert cp_backend.chunk_gated_delta_rule_fwd_h_pre_process_verifier(
        k=k128,
        w=u128,
        u=u128,
        gk=gk128,
        cu_seqlens=cu_npu,
        context=cp_ctx,
    )[0] is False
    assert cp_backend.chunk_gated_delta_rule_bwd_dhu_pre_process_verifier(
        q=k128,
        k=k128,
        w=u128,
        do=u128,
        dv=u128,
        gk=gk128,
        cu_seqlens=cu_npu,
        context=cp_ctx,
    )[0] is False

    # A2/A3 recurrent rejects 4D headwise beta, mismatched head counts, and missing inplace state
    monkeypatch.setattr(backends.AscendCBackend, 'get_npu_arch', staticmethod(lambda dev: 'arch22'))
    assert _fused_recurrent_kda_fwd_verifier(q64, q64, v64, g64, beta, inplace_final_state=False)[0] is True
    assert _fused_recurrent_kda_fwd_verifier(q64, q64, v64, g64, beta, inplace_final_state=True)[0] is False
    assert _fused_recurrent_kda_fwd_verifier(
        q64, q64, v64, g64, fake_tensor((1, 64, 4, 64)), inplace_final_state=False
    )[0] is False
    assert _fused_recurrent_kda_fwd_verifier(
        q64, q64, q64, q64, beta, inplace_final_state=False
    )[0] is False

    # CP pre-process requires A2/A3, B=1, K=V=128, BF16 (fwd) / BF16-FP16 (bwd), chunk_size=64, and non-DPLR
    assert cp_backend.chunk_gated_delta_rule_fwd_h_pre_process_verifier(
        k=k128,
        w=u128,
        u=u128,
        gk=gk128,
        cu_seqlens=cu_npu,
        context=cp_ctx,
    )[0] is True
    assert cp_backend.chunk_gated_delta_rule_fwd_h_pre_process_verifier(
        k=q64,
        w=v64,
        u=v64,
        gk=g64,
        cu_seqlens=cu_npu,
        context=cp_ctx,
    )[0] is False
    assert cp_backend.chunk_gated_delta_rule_fwd_h_pre_process_verifier(
        k=k128,
        w=u128,
        u=u128,
        gk=gk128,
        bg=gk128,
        cu_seqlens=cu_npu,
        context=cp_ctx,
    )[0] is False
    assert cp_backend.chunk_gated_delta_rule_bwd_dhu_pre_process_verifier(
        q=k128,
        k=k128,
        w=u128,
        do=u128,
        dv=u128,
        gk=gk128,
        cu_seqlens=cu_npu,
        context=cp_ctx,
    )[0] is True
    assert cp_backend.chunk_gated_delta_rule_bwd_dhu_pre_process_verifier(
        q=fake_tensor((2, 64, 2, 128)),
        k=fake_tensor((2, 64, 2, 128)),
        w=fake_tensor((2, 64, 4, 128)),
        do=fake_tensor((2, 64, 4, 128)),
        dv=fake_tensor((2, 64, 4, 128)),
        gk=fake_tensor((2, 64, 4, 128), dtype=torch.float32),
        cu_seqlens=cu_npu,
        context=cp_ctx,
    )[0] is False
    assert cp_backend.chunk_gated_delta_rule_bwd_dhu_pre_process_verifier(
        q=k128,
        k=k128,
        w=u128,
        do=u128,
        dv=u128,
        gk=gk128,
        cu_seqlens=cu_npu,
        context=cp_ctx,
        use_graph=True,
    )[0] is False


@pytest.mark.skipif(
    backends._DISPATCH_DISABLED or not backends.AscendCBackend.is_available(),
    reason='Requires enabled dispatch on NPU with fla_npu installed',
)
def test_ascendc_live_npu_dispatch_and_fallback(monkeypatch):
    import inspect

    import torch
    import torch.nn.functional as F

    from fla.ops.kda import chunk_kda, naive_recurrent_kda
    from fla.ops.kda.chunk_fwd import chunk_kda_fwd
    from fla.ops.kda.fused_recurrent import fused_recurrent_kda_fwd
    from fla.ops.utils.index import prepare_chunk_indices_static
    from fla.utils import assert_close

    torch.manual_seed(42)
    device = 'npu'
    calls = []
    for entry in (chunk_kda_fwd, fused_recurrent_kda_fwd, prepare_chunk_indices_static):
        backend = backends._function_registries[inspect.unwrap(entry)]._backends['ascendc']
        orig = backend.implementation
        monkeypatch.setattr(
            backend,
            'implementation',
            lambda *args, _fn=orig, _name=entry.__name__, **kw: (calls.append(_name), _fn(*args, **kw))[1],
        )

    monkeypatch.setenv('FLA_KDA_ASCENDC', '1')
    monkeypatch.setenv('FLA_GRAPH_ASCENDC', '1')

    # supported K=V=64 chunk_kda routes to AscendC and matches naive reference
    q = F.normalize(torch.randn(1, 64, 2, 64, dtype=torch.bfloat16, device=device), dim=-1)
    k = F.normalize(torch.randn(1, 64, 2, 64, dtype=torch.bfloat16, device=device), dim=-1)
    v = torch.randn(1, 64, 2, 64, dtype=torch.bfloat16, device=device)
    g = F.logsigmoid(torch.randn(1, 64, 2, 64, dtype=torch.float32, device=device))
    beta = torch.rand(1, 64, 2, dtype=torch.bfloat16, device=device)
    ref_o, _ = naive_recurrent_kda(q=q, k=k, v=v, g=g, beta=beta)
    o, _ = chunk_kda(q=q, k=k, v=v, g=g, beta=beta)
    assert_close('chunk_kda_ascendc', ref_o, o, 0.005)
    assert 'chunk_kda_fwd' in calls

    # unsupported K=V=192 rejects AscendC and falls back cleanly to Triton-Ascend
    calls.clear()
    q192 = F.normalize(torch.randn(1, 64, 2, 192, dtype=torch.bfloat16, device=device), dim=-1)
    g192 = F.logsigmoid(torch.randn(1, 64, 2, 192, dtype=torch.float32, device=device))
    ref_o192, _ = naive_recurrent_kda(q=q192, k=q192, v=q192, g=g192, beta=beta)
    o192, _ = chunk_kda(q=q192, k=q192, v=q192, g=g192, beta=beta)
    assert_close('chunk_kda_fallback', ref_o192, o192, 0.005)
    assert calls == []

    # 3D beta recurrent hits AscendC and matches naive reference; 4D headwise beta falls back cleanly
    calls.clear()
    o_rec, _ = fused_recurrent_kda_fwd(q=q, k=k, v=v, g=g, beta=beta, inplace_final_state=False)
    assert_close('recurrent_kda_ascendc', ref_o, o_rec, 0.005)
    assert calls == ['fused_recurrent_kda_fwd']

    calls.clear()
    beta_4d = torch.rand(1, 64, 2, 64, dtype=torch.bfloat16, device=device)
    o_rec_4d, _ = fused_recurrent_kda_fwd(q=q, k=k, v=v, g=g, beta=beta_4d, inplace_final_state=False)
    assert torch.isfinite(o_rec_4d).all()
    assert calls == []

    # static graph index builder routes to fla_npu on NPU tensors
    calls.clear()
    cu = torch.tensor([0, 32, 64], dtype=torch.int64, device=device)
    idx, off = prepare_chunk_indices_static(cu_seqlens=cu, chunk_size=64, nt_max=2)
    assert calls == ['prepare_chunk_indices_static']
    assert idx.shape == (2, 2) and off.tolist() == [0, 1, 2]


def test_build_ascendc_dry_run(tmp_path):
    from scripts.build_ascendc import REPO_ROOT, SUBMODULE_REL, build_and_install

    (tmp_path / 'fla').mkdir()
    (tmp_path / 'fla' / 'backends.py').write_text(
        (REPO_ROOT / 'fla' / 'backends.py').read_text(encoding='utf-8'),
        encoding='utf-8',
    )
    submodule = tmp_path / SUBMODULE_REL
    submodule.mkdir(parents=True)
    (submodule / 'setup.py').write_text('# stub\n', encoding='utf-8')
    cmds = build_and_install(repo_root=tmp_path, soc='ascend910_93', dry_run=True)
    assert len(cmds) == 1
    assert '--no-build-isolation' in cmds[0] and str(submodule) in cmds[0]
