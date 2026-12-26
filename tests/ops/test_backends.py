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

    cpu_cu = torch.tensor([0, 64, 64], dtype=torch.int64)
    npu_stub = SimpleNamespace(device=SimpleNamespace(type='npu'), ndim=1, dtype=torch.int64, numel=lambda: 3)

    # disabled by default -> fallback to default PyTorch path
    monkeypatch.delenv('FLA_ASCENDC', raising=False)
    monkeypatch.delenv('FLA_GRAPH_ASCENDC', raising=False)
    idx, off = prepare_chunk_indices_static(cpu_cu, 64, 2)
    assert calls == [] and idx.shape == (2, 2) and off.tolist() == [0, 1, 1]

    # enabled + valid NPU tensor -> routed to fla_npu.ops.triton.prepare_chunk_indices_static
    monkeypatch.setenv('FLA_GRAPH_ASCENDC', '1')
    assert prepare_chunk_indices_static(npu_stub, 64, 2) == ('ascendc_indices', 'ascendc_offsets')
    assert calls == [(64, 2)]

    # enabled + CPU tensor -> verifier rejects and falls back cleanly
    idx2, _ = prepare_chunk_indices_static(cpu_cu, 64, 2)
    assert calls == [(64, 2)] and idx2.shape == (2, 2)


def test_ascendc_kda_and_cp_verifiers(monkeypatch):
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

    assert _host_ints(torch.tensor([[0, 0], [0, 1], [1, 0]], dtype=torch.int64)) == (0, 0, 0, 1, 1, 0)

    npu_t = SimpleNamespace(device=SimpleNamespace(type='npu'), ndim=4)
    cpu_t = SimpleNamespace(device=SimpleNamespace(type='cpu'), ndim=4)
    cp_ctx = SimpleNamespace(group=object())

    # KDA forward accepts plain NPU calls and rejects CP, graph, and active intra-card CP
    assert _chunk_kda_fwd_verifier(npu_t, npu_t, npu_t, npu_t, npu_t, 0.1, None, False)[0] is True
    assert _chunk_kda_fwd_verifier(cpu_t, cpu_t, cpu_t, cpu_t, cpu_t, 0.1, None, False)[0] is False
    assert _chunk_kda_fwd_verifier(npu_t, npu_t, npu_t, npu_t, npu_t, 0.1, None, False, cp_context=cp_ctx)[0] is False
    assert _chunk_kda_fwd_verifier(npu_t, npu_t, npu_t, npu_t, npu_t, 0.1, None, False, use_graph=True)[0] is False
    monkeypatch.setenv('FLA_INTRACARD_CP', '1')
    with torch.inference_mode():
        assert _chunk_kda_fwd_verifier(npu_t, npu_t, npu_t, npu_t, npu_t, 0.1, None, False, cu_seqlens=npu_t)[0] is False

    # KDA backward & recurrent verifiers enforce device, graph, and state contracts
    assert _chunk_kda_bwd_verifier(npu_t, npu_t, npu_t, npu_t, npu_t, npu_t, 0.1, None, npu_t, None)[0] is True
    assert _chunk_kda_bwd_verifier(npu_t, npu_t, npu_t, npu_t, npu_t, npu_t, 0.1, None, npu_t, None, use_graph=True)[0] is False
    assert _fused_recurrent_kda_fwd_verifier(npu_t, npu_t, npu_t, npu_t, npu_t, inplace_final_state=False)[0] is True
    assert _fused_recurrent_kda_fwd_verifier(npu_t, npu_t, npu_t, npu_t, npu_t, inplace_final_state=True)[0] is False

    # CP pre-process accepts NPU chunk_size=64 with gk and rejects graph / DPLR
    cp_backend = AscendCCPBackend()
    assert cp_backend.chunk_gated_delta_rule_fwd_h_pre_process_verifier(
        k=npu_t,
        w=npu_t,
        u=npu_t,
        gk=npu_t,
        cu_seqlens=npu_t,
        context=cp_ctx,
    )[0] is True
    assert cp_backend.chunk_gated_delta_rule_fwd_h_pre_process_verifier(
        k=npu_t,
        w=npu_t,
        u=npu_t,
        gk=npu_t,
        bg=npu_t,
        cu_seqlens=npu_t,
        context=cp_ctx,
    )[0] is False
    assert cp_backend.chunk_gated_delta_rule_bwd_dhu_pre_process_verifier(
        q=npu_t,
        k=npu_t,
        w=npu_t,
        do=npu_t,
        dv=npu_t,
        gk=npu_t,
        cu_seqlens=npu_t,
        context=cp_ctx,
        use_graph=True,
    )[0] is False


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
