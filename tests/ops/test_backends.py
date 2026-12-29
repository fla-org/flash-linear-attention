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


def test_ascendc_version_lookup_from_distribution(monkeypatch):
    import sys
    import types

    from fla.utils import ascendc as ascendc_utils

    # pinned fla_npu wheels have no __version__ and distribute as flash-linear-attention-npu-{a2,a3}
    fake_npu = types.ModuleType('fla_npu')
    monkeypatch.setitem(sys.modules, 'fla_npu', fake_npu)
    monkeypatch.setattr(
        importlib.metadata,
        'packages_distributions',
        lambda: {'fla_npu': ['flash-linear-attention-npu-a2']},
    )
    monkeypatch.setattr(
        importlib.metadata,
        'version',
        lambda dist: '26.10.0' if dist == 'flash-linear-attention-npu-a2' else (_ for _ in ()).throw(
            importlib.metadata.PackageNotFoundError(dist)
        ),
    )
    assert ascendc_utils.get_fla_npu_version() == '26.10.0'


def test_build_ascendc_dry_run(tmp_path):
    from scripts.build_ascendc import REPO_ROOT, SUBMODULE_REL, _read_pinned_commit, build_and_install

    # works both on a full git checkout and on a non-git source archive / materialized CI tree
    for root in (REPO_ROOT, tmp_path):
        pinned = _read_pinned_commit(root)
        assert len(pinned) == 40 and all(ch in '0123456789abcdef' for ch in pinned)

    submodule = tmp_path / SUBMODULE_REL
    submodule.mkdir(parents=True)
    (submodule / 'setup.py').write_text('# stub\n', encoding='utf-8')
    cmds = build_and_install(repo_root=tmp_path, soc='ascend910_93', dry_run=True)
    assert len(cmds) == 1
    assert '--no-build-isolation' in cmds[0] and str(submodule) in cmds[0]

    uninit_root = tmp_path / 'uninit'
    uninit_root.mkdir()
    cmds_uninit = build_and_install(repo_root=uninit_root, soc='ascend910_93', init=True, dry_run=True)
    assert len(cmds_uninit) == 1 and '--no-build-isolation' in cmds_uninit[0]
