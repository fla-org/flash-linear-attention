# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import subprocess
import sys
import textwrap
import venv
import zipfile
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.version import parse as parse_version

from scripts.build_packages import build_split_packages
from scripts.smoke_test_split_packages import find_wheel, python_env, read_wheel_metadata, venv_python

ROOT = Path(__file__).resolve().parents[1]

PUBLIC_API_CHECK = """
import fla

exported = bool(fla.__all__)
assert hasattr(fla, "layers") == exported
assert hasattr(fla, "models") == exported
if exported:
    assert "GLAModel" in fla.__all__
    assert "GatedLinearAttention" in fla.__all__
    assert "GLAConfig" not in fla.__all__
    assert not hasattr(fla, "GLAConfig")
"""


class IsolatedVenv:
    def __init__(self, root: Path, *, system_site_packages: bool = False) -> None:
        self.root = root
        venv.EnvBuilder(with_pip=True, system_site_packages=system_site_packages).create(root)
        self.python = venv_python(root)

    def run(self, *args: str, cwd: Path | None = None, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
        run_env = python_env()
        if env:
            run_env.update(env)
        result = subprocess.run(
            [str(self.python), *args],
            cwd=cwd or self.root.parent,
            env=run_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        return result

    def install(self, wheel: Path, *extra_args: str) -> None:
        self.run("-m", "pip", "install", "--no-index", "--no-deps", *extra_args, str(wheel))

    def check(self, *blocks: str, cwd: Path | None = None, env: dict[str, str] | None = None, isolated: bool = False) -> None:
        code = "\n".join(textwrap.dedent(block).strip() for block in blocks)
        flags = ("-S", "-c") if isolated else ("-c",)
        self.run(*flags, code, cwd=cwd, env=env)


@pytest.fixture(scope="module")
def split_wheels(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, str]:
    tmp_path = tmp_path_factory.mktemp("split-wheels")
    dist_dir, version = build_split_packages(tmp_path / "split")
    wheel_dir = tmp_path / "wheelhouse"
    wheel_dir.mkdir()

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-index",
            "--no-deps",
            "--no-build-isolation",
            "--wheel-dir",
            str(wheel_dir),
            str(dist_dir / "fla-core"),
            str(dist_dir / "flash-linear-attention"),
        ],
        cwd=ROOT,
        env=python_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return find_wheel(wheel_dir, "fla_core"), find_wheel(wheel_dir, "flash_linear_attention"), version


def test_split_wheels_match_release_contract(split_wheels: tuple[Path, Path, str]) -> None:
    core_wheel, ext_wheel, version = split_wheels

    with zipfile.ZipFile(core_wheel) as zf:
        core_files = set(zf.namelist())
    with zipfile.ZipFile(ext_wheel) as zf:
        ext_files = set(zf.namelist())

    expected_modules = {path.relative_to(ROOT).as_posix() for path in (ROOT / "fla/modules").rglob("*.py")}
    assert expected_modules <= core_files
    assert {
        "fla/__init__.py",
        "fla/backends.py",
        "fla/ops/__init__.py",
        "fla/modules/__init__.py",
        "fla/utils/__init__.py",
        *(f"fla/utils/{name}.py" for name in ("env", "hardware", "decorators", "testing", "ascend_ub_manager")),
    } <= core_files
    assert {
        "fla/utils.py",
        *(f"fla/utils/{name}.py" for name in ("_compat", "_config", "_decorators", "_device", "_testing")),
    }.isdisjoint(core_files)
    assert not any(name.startswith(("fla/layers/", "fla/models/")) for name in core_files)

    assert {"fla/layers/__init__.py", "fla/models/__init__.py"} <= ext_files
    assert {"fla/__init__.py", "fla/backends.py", "fla/utils.py"}.isdisjoint(ext_files)
    assert not any(name.startswith(("fla/ops/", "fla/modules/", "fla/utils/")) for name in ext_files)

    core_meta = read_wheel_metadata(core_wheel)
    ext_meta = read_wheel_metadata(ext_wheel)
    assert core_meta["Version"] == version
    assert ext_meta["Version"] == version

    core_reqs = [Requirement(value) for value in core_meta.get_all("Requires-Dist") or []]
    core_base = {req.name: str(req.specifier) for req in core_reqs if req.marker is None}
    core_extras: dict[str, dict[str, str]] = {}
    for req in core_reqs:
        if req.marker is not None:
            extra = str(req.marker).removeprefix("extra == ").strip("\"'")
            core_extras.setdefault(extra, {})[req.name] = str(req.specifier)
    assert core_base == {"einops": "", "packaging": ""}
    assert core_extras["cuda"] == {"torch": ">=2.7.0", "triton": ">=3.3"}
    assert core_extras["cpu"] == {"torch": ">=2.7.0", "triton": ">=3.3"}

    ext_reqs = [Requirement(value) for value in ext_meta.get_all("Requires-Dist") or []]
    ext_base = {req.name: str(req.specifier) for req in ext_reqs if req.marker is None}
    assert ext_base == {"fla-core": f"=={version}", "transformers": "<6,>=5.6.2"}


def test_core_then_extension_install_sequence_without_runtime_deps(
    split_wheels: tuple[Path, Path, str],
    tmp_path: Path,
) -> None:
    core_wheel, ext_wheel, version = split_wheels

    smoke = subprocess.run(
        [sys.executable, "scripts/smoke_test_split_packages.py", str(core_wheel.parent)],
        cwd=ROOT,
        env=python_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert smoke.returncode == 0, smoke.stdout + smoke.stderr

    env = IsolatedVenv(tmp_path / "venv")
    env.install(core_wheel)
    env.check(
        f"""
        import importlib.util
        import sys

        import fla

        assert fla.__version__ == {version!r}
        assert fla.__all__ == []
        assert not hasattr(fla, "layers")
        assert not hasattr(fla, "models")
        assert importlib.util.find_spec("fla.ops") is not None
        assert importlib.util.find_spec("fla.modules") is not None
        assert importlib.util.find_spec("fla.utils") is not None
        assert importlib.util.find_spec("fla.layers") is None
        assert importlib.util.find_spec("fla.models") is None
        assert "fla.layers" not in sys.modules
        assert "fla.models" not in sys.modules

        try:
            from fla import GLAModel
        except ImportError:
            pass
        else:
            raise AssertionError("core-only install must not expose model classes")
        """
    )

    env.install(ext_wheel)
    env.check(
        """
        import importlib.metadata as metadata

        core_files = {str(file) for file in metadata.files("fla-core")}
        ext_files = {str(file) for file in metadata.files("flash-linear-attention")}

        assert {"fla/__init__.py", "fla/utils/__init__.py"} <= core_files
        assert {"fla/layers/__init__.py", "fla/models/__init__.py"} <= ext_files
        """,
        PUBLIC_API_CHECK,
    )


def test_core_only_import_with_repo_root_on_path(split_wheels: tuple[Path, Path, str], tmp_path: Path) -> None:
    """fla-core installed alone should still be importable from the repo root.

    When the source tree is on sys.path without the extension package or its runtime dependencies,
    importing fla must skip the optional extension without surfacing an import error from fla.layers.
    """
    core_wheel, _, version = split_wheels
    env = IsolatedVenv(tmp_path / "venv")
    env.install(core_wheel)

    # putting the repo root on PYTHONPATH simulates an editable checkout without torch/triton.
    env.check(
        f"""
        import importlib.util
        import sys

        assert importlib.util.find_spec("fla.layers") is not None
        assert importlib.util.find_spec("fla.models") is not None

        import fla

        assert fla.__version__ == {version!r}
        assert fla.__all__ == []
        assert not hasattr(fla, "layers")
        assert not hasattr(fla, "models")
        assert "fla.layers" not in sys.modules
        assert "fla.models" not in sys.modules

        try:
            from fla import GLAModel
        except ImportError:
            pass
        else:
            raise AssertionError("core-only install must not expose model classes")
        """,
        cwd=ROOT,
        env={"PYTHONPATH": str(ROOT)},
    )


def test_split_namespace_across_sys_path_entries_without_runtime_deps(
    split_wheels: tuple[Path, Path, str],
    tmp_path: Path,
) -> None:
    core_wheel, ext_wheel, _ = split_wheels
    env = IsolatedVenv(tmp_path / "venv")
    core_target = tmp_path / "core-target"
    ext_target = tmp_path / "ext-target"

    env.install(core_wheel, "--target", str(core_target))
    env.install(ext_wheel, "--target", str(ext_target))

    for first, second in ((core_target, ext_target), (ext_target, core_target)):
        env.check(
            f"""
            import sys

            sys.path[:0] = [{str(first)!r}, {str(second)!r}]
            """,
            PUBLIC_API_CHECK,
        )


def test_full_split_import_contract_when_runtime_dependencies_available(
    split_wheels: tuple[Path, Path, str],
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    pytest.importorskip("transformers")
    pytest.importorskip("einops")
    if parse_version(torch.__version__.split("+", maxsplit=1)[0]) < parse_version("2.7.0"):
        pytest.skip("full split import smoke requires torch>=2.7.0")

    core_wheel, ext_wheel, version = split_wheels
    env = IsolatedVenv(tmp_path / "venv", system_site_packages=True)
    env.install(core_wheel)

    site_packages = env.run("-c", "import site; print(site.getsitepackages())").stdout.strip()
    env.check(
        f"""
        import sys

        # use runtime dependencies without activating editable extension installs.
        sys.path[:0] = {site_packages}
        import fla
        from fla.modules import BitLinear, RMSNorm, ShortConvolution
        from fla.modules.convolution import causal_conv1d
        from fla.modules.l2norm import l2norm_fwd

        assert not fla.__all__
        assert all(callable(symbol) for symbol in (RMSNorm, ShortConvolution, causal_conv1d, l2norm_fwd))
        assert isinstance(BitLinear(4, 4).norm, RMSNorm)
        """,
        isolated=True,
    )

    env.install(ext_wheel)
    env.check(
        f"""
        import fla
        import fla.layers
        import fla.models
        from fla import GLAModel, GatedLinearAttention
        from fla.backends import BackendRegistry, BaseBackend, dispatch, register
        from fla.models import GLAConfig, GLAForCausalLM, GLAModel as ModelsGLAModel
        from fla.modules.grpo import fused_grpo_loss
        from fla.modules.l2norm import l2norm_bwd, l2norm_fwd
        from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

        assert fla.__version__ == {version!r}
        assert callable(dispatch("kda"))
        assert callable(register("kda"))
        assert "GLAModel" in fla.__all__
        assert "GatedLinearAttention" in fla.__all__
        assert "GLAConfig" not in fla.__all__
        assert not hasattr(fla, "GLAConfig")
        assert GLAModel is ModelsGLAModel
        assert GatedLinearAttention is fla.layers.GatedLinearAttention
        assert isinstance(AutoConfig.for_model(GLAConfig.model_type), GLAConfig)
        config = GLAConfig(hidden_size=16, hidden_ratio=1, num_hidden_layers=1)
        assert isinstance(AutoModel.from_config(config), ModelsGLAModel)
        assert isinstance(AutoModelForCausalLM.from_config(config), GLAForCausalLM)
        """
    )
