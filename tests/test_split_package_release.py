# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import ast
import shutil
import subprocess
import sys
import textwrap
import venv
import zipfile
from importlib.util import resolve_name
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.version import parse as parse_version

from scripts.build_packages import build_split_packages
from scripts.smoke_test_split_packages import (
    find_wheel,
    install_wheel,
    python_env,
    read_wheel_metadata,
    venv_python,
)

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


@pytest.fixture(scope="module")
def split_wheels(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("split-wheels")
    dist_dir, version = build_split_packages(tmp_path / "split")
    wheel_dir = tmp_path / "wheelhouse"
    wheel_dir.mkdir()

    cmd = [
        sys.executable, "-m", "pip", "wheel",
        "--no-index", "--no-deps", "--no-build-isolation",
        "--wheel-dir", str(wheel_dir),
        str(dist_dir / "fla-core"),
        str(dist_dir / "flash-linear-attention"),
    ]
    result = subprocess.run(cmd, cwd=ROOT, env=python_env(), capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    return find_wheel(wheel_dir, "fla_core"), find_wheel(wheel_dir, "flash_linear_attention"), version


@pytest.fixture
def make_venv(tmp_path):
    def create(*, system_site_packages=False):
        venv_dir = tmp_path / "venv"
        venv.EnvBuilder(with_pip=True, system_site_packages=system_site_packages).create(venv_dir)
        return venv_python(venv_dir)

    return create


@pytest.fixture
def run_venv(tmp_path):
    def run(python, *blocks, cwd=tmp_path, env=None, isolated=False):
        code = "\n".join(textwrap.dedent(block).strip() for block in blocks)
        run_env = python_env()
        if env:
            run_env.update(env)
        flags = ("-S", "-c") if isolated else ("-c",)
        result = subprocess.run([str(python), *flags, code], cwd=cwd, env=run_env, capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout

    return run


def test_split_wheels(split_wheels):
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
    core_extras = {}
    for req in core_reqs:
        if req.marker is not None:
            extra = str(req.marker).removeprefix("extra == ").strip("\"'")
            core_extras.setdefault(extra, {})[req.name] = str(req.specifier)
    assert core_base == {"einops": "", "packaging": ""}
    assert core_extras["cuda"] == {"torch": ">=2.7.0", "triton": ">=3.3"}
    assert core_extras["cpu"] == {"torch": ">=2.7.0", "triton": ">=3.3"}
    assert core_extras["tilelang"] == {"tilelang": ">=0.1.9"}
    assert core_extras["conv1d"] == {"causal-conv1d": ">=1.7.0"}
    assert {"benchmark", "test"}.isdisjoint(core_extras)

    ext_reqs = [Requirement(value) for value in ext_meta.get_all("Requires-Dist") or []]
    ext_base = {req.name: str(req.specifier) for req in ext_reqs if req.marker is None}
    ext_extras = {}
    for req in ext_reqs:
        if req.marker is not None:
            extra = str(req.marker).removeprefix("extra == ").strip("\"'")
            ext_extras.setdefault(extra, []).append((req.name, req.extras, str(req.specifier)))
    assert ext_base == {"fla-core": f"=={version}", "transformers": "<6,>=5.6.2"}
    for extra in ("cuda", "rocm", "xpu", "npu", "cpu", "tilelang", "conv1d"):
        assert ext_extras[extra] == [("fla-core", {extra}, f"=={version}")]


def test_source_wheel(tmp_path):
    """Source wheel builds under a non-UTF-8 locale and only packages fla."""
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    ignore = shutil.ignore_patterns("__pycache__")
    for fname in ("setup.py", "pyproject.toml", "README.md", "LICENSE"):
        shutil.copy2(ROOT / fname, src_dir / fname)
    shutil.copytree(ROOT / "fla", src_dir / "fla", ignore=ignore)
    shutil.copytree(ROOT / "tests", src_dir / "tests", ignore=ignore)

    wheel_dir = tmp_path / "wheelhouse"
    wheel_dir.mkdir()
    build_env = python_env()
    build_env.update({"LC_ALL": "C", "LANG": "C", "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0"})
    cmd = [
        sys.executable, "-m", "pip", "wheel",
        "--no-index", "--no-deps", "--no-build-isolation",
        "--wheel-dir", str(wheel_dir),
        str(src_dir),
    ]
    result = subprocess.run(cmd, cwd=tmp_path, env=build_env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr

    wheel = find_wheel(wheel_dir, "flash_linear_attention")
    with zipfile.ZipFile(wheel) as zf:
        wheel_files = set(zf.namelist())

    top_level_dirs = {name.split("/", 1)[0] for name in wheel_files if not name.split("/", 1)[0].endswith(".dist-info")}
    assert top_level_dirs == {"fla"}
    assert {
        "fla/__init__.py",
        "fla/backends.py",
        "fla/ops/__init__.py",
        "fla/modules/__init__.py",
        "fla/utils/__init__.py",
        "fla/layers/__init__.py",
        "fla/models/__init__.py",
    } <= wheel_files
    assert not any(name.startswith("tests/") for name in wheel_files)


def test_core_wheel_has_no_extension_imports(split_wheels):
    core_wheel, _, _ = split_wheels
    violations = []
    with zipfile.ZipFile(core_wheel) as zf:
        for name in sorted(zf.namelist()):
            if not name.endswith(".py"):
                continue
            package = ".".join(Path(name).with_suffix("").parts[:-1])
            tree = ast.parse(zf.read(name).decode(), filename=name)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    targets = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    module = node.module or ""
                    if node.level:
                        module = resolve_name("." * node.level + module, package)
                    targets = [
                        module,
                        *(f"{module}.{alias.name}" if module else alias.name for alias in node.names if alias.name != "*"),
                    ]
                else:
                    continue
                for target in targets:
                    if target in {"fla.layers", "fla.models"} or target.startswith(("fla.layers.", "fla.models.")):
                        violations.append(f"{name}:{node.lineno}: {target}")
    assert not violations, f"fla-core must not import extension packages: {violations}"


def test_install_sequence(split_wheels, make_venv, run_venv):
    core_wheel, ext_wheel, version = split_wheels

    smoke = subprocess.run(
        [sys.executable, "scripts/smoke_test_split_packages.py", str(core_wheel.parent)],
        cwd=ROOT,
        env=python_env(),
        capture_output=True,
        text=True,
    )
    assert smoke.returncode == 0, smoke.stdout + smoke.stderr

    python = make_venv()
    install_wheel(python, core_wheel, with_deps=False)
    run_venv(
        python,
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
        """,
    )

    install_wheel(python, ext_wheel, with_deps=False)
    run_venv(
        python,
        """
        import importlib.metadata as metadata

        core_files = {str(file) for file in metadata.files("fla-core")}
        ext_files = {str(file) for file in metadata.files("flash-linear-attention")}

        assert {"fla/__init__.py", "fla/utils/__init__.py"} <= core_files
        assert {"fla/layers/__init__.py", "fla/models/__init__.py"} <= ext_files
        """,
        PUBLIC_API_CHECK,
    )


def test_core_import_from_repo_root(split_wheels, make_venv, run_venv):
    """fla-core installed alone should remain importable when the repo root is on PYTHONPATH."""
    core_wheel, _, version = split_wheels
    python = make_venv()
    install_wheel(python, core_wheel, with_deps=False)

    run_venv(
        python,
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


def test_namespace_path_order(split_wheels, make_venv, run_venv, tmp_path):
    core_wheel, ext_wheel, _ = split_wheels
    python = make_venv()
    core_target = tmp_path / "core-target"
    ext_target = tmp_path / "ext-target"

    for target, wheel in ((core_target, core_wheel), (ext_target, ext_wheel)):
        cmd = [str(python), "-m", "pip", "install", "--no-index", "--no-deps", "--target", str(target), str(wheel)]
        result = subprocess.run(cmd, cwd=tmp_path, env=python_env(), capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr

    for first, second in ((core_target, ext_target), (ext_target, core_target)):
        run_venv(
            python,
            f"""
            import sys

            sys.path[:0] = [{str(first)!r}, {str(second)!r}]
            """,
            PUBLIC_API_CHECK,
        )


def test_full_import(split_wheels, make_venv, run_venv):
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    pytest.importorskip("transformers")
    pytest.importorskip("einops")
    if parse_version(torch.__version__.split("+", maxsplit=1)[0]) < parse_version("2.7.0"):
        pytest.skip("full split import smoke requires torch>=2.7.0")

    core_wheel, ext_wheel, version = split_wheels
    python = make_venv(system_site_packages=True)
    install_wheel(python, core_wheel, with_deps=False)

    site_packages = run_venv(python, "import site; print(site.getsitepackages())").strip()
    run_venv(
        python,
        f"""
        import sys
        import warnings

        # use runtime dependencies without activating editable extension installs.
        sys.path[:0] = {site_packages}
        sys.modules["flash_attn"] = None
        import torch
        import fla
        from fla.modules import BitLinear, RMSNorm, ShortConvolution
        from fla.modules.convolution import causal_conv1d
        from fla.modules.l2norm import l2norm_fwd
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ImportWarning)
            from fla.ops.deltaformer import deltaformer_attn, naive_deltaformer_attn, parallel
        from fla.ops.utils import pad_input, unpad_input

        assert not fla.__all__
        assert all(
            callable(symbol)
            for symbol in (
                RMSNorm, ShortConvolution, causal_conv1d, l2norm_fwd,
                deltaformer_attn, naive_deltaformer_attn, pad_input, unpad_input,
            )
        )
        assert parallel.flash_attn_func is None
        assert parallel.flash_attn_varlen_func is None
        assert isinstance(BitLinear(4, 4).norm, RMSNorm)

        q = torch.randn(2, 4, 3, requires_grad=True)
        k = torch.randn(2, 4, 3, requires_grad=True)
        mask = torch.tensor([[1, 1, 0, 0], [0, 1, 1, 1]])
        q_unpad, (k_unpad,), indices_q, _, _ = unpad_input(q, (k,), mask, 4)
        out = pad_input(q_unpad + k_unpad, indices_q, 2, 4)
        out.sum().backward()
        expected = (q.detach() + k.detach()) * mask.unsqueeze(-1)
        assert torch.allclose(out.detach(), expected)
        assert torch.equal(q.grad, mask.unsqueeze(-1).expand_as(q).to(q.dtype))
        assert torch.equal(k.grad, mask.unsqueeze(-1).expand_as(k).to(k.dtype))
        """,
        isolated=True,
    )

    install_wheel(python, ext_wheel, with_deps=False)
    run_venv(
        python,
        f"""
        import fla
        import fla.layers
        import fla.models
        from fla import GLAModel, GatedLinearAttention
        from fla.backends import BackendRegistry, BaseBackend, dispatch, register
        from fla.layers import utils as layer_utils
        from fla.models import GLAConfig, GLAForCausalLM, GLAModel as ModelsGLAModel
        from fla.modules.grpo import fused_grpo_loss
        from fla.modules.l2norm import l2norm_bwd, l2norm_fwd
        from fla.ops.utils import padding as ops_padding
        from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

        assert fla.__version__ == {version!r}
        assert callable(dispatch("kda"))
        assert callable(register("kda"))
        for symbol in ops_padding.__all__:
            assert getattr(layer_utils, symbol) is getattr(ops_padding, symbol)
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
        """,
    )
