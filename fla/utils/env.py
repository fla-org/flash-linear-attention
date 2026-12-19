# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import ctypes
import functools
import importlib.metadata
import inspect
import logging
import os
import shutil
import sys
import threading
from functools import cache, lru_cache
from importlib.util import find_spec
from pathlib import Path

import torch
import triton
from packaging import version as package_version

logger = logging.getLogger(__name__)

FLA_CI_ENV = os.getenv("FLA_CI_ENV") == "1"
FLA_CACHE_RESULTS = os.getenv('FLA_CACHE_RESULTS', '1') == '1'

FLA_DISABLE_TENSOR_CACHE = os.getenv('FLA_DISABLE_TENSOR_CACHE', '0') == '1'
try:
    FLA_TENSOR_CACHE_SIZE = int(os.getenv('FLA_TENSOR_CACHE_SIZE', "4"))
except ValueError:
    FLA_TENSOR_CACHE_SIZE = 4


@lru_cache(maxsize=1)
def check_environments():
    """
    Checks the current operating system, Triton version, and Python version,
    issuing warnings if they don't meet recommendations.
    This function's body only runs once due to lru_cache.
    """
    # Check Operating System
    if sys.platform == 'win32':
        # Check if triton-windows is installed
        try:
            from importlib.metadata import PackageNotFoundError, metadata
            metadata('triton-windows')
            # triton-windows is installed, no warning needed
        except PackageNotFoundError:
            logger.warning(
                "Detected Windows operating system. Consider installing triton-windows "
                "(https://github.com/triton-lang/triton-windows) for better compatibility. "
                "Without it, some features may not work correctly.",
            )

    triton_version = package_version.parse(triton.__version__)
    required_triton_version = package_version.parse("3.3.0")
    recommended_triton_version = package_version.parse("3.9.0")
    blackwell_min_triton_version = package_version.parse("3.7.1")

    if triton_version < required_triton_version:
        logger.warning(
            f"Current Triton version {triton_version} is below the recommended 3.3.0 version. "
            "Errors may occur and these issues will not be fixed. "
            "Please consider upgrading Triton.",
        )
    elif triton_version < recommended_triton_version:
        try:
            target = triton.runtime.driver.active.get_current_target()
            backend = target.backend
            arch = str(target.arch).split(':')[0]
        except Exception:
            backend, arch = '', ''
        major = int(''.join(ch for ch in arch if ch.isdigit()) or 0) // 10
        if backend == 'cuda' and major in (9, 10, 12):
            arch_name = 'Hopper' if major == 9 else 'Blackwell'
            if major in (10, 12) and triton_version < blackwell_min_triton_version:
                logger.warning(
                    f"Detected NVIDIA {arch_name} (sm{arch}) with Triton {triton_version}. "
                    "Blackwell requires Triton >= 3.7.1 (3.9.0 recommended); older versions can hit "
                    "CUDA illegal memory accesses in kernels such as GDN2. Please upgrade Triton.",
                )
            else:
                logger.warning(
                    f"Detected NVIDIA {arch_name} (sm{arch}) with Triton {triton_version}. "
                    "Triton 3.9.0 or newer is recommended for Hopper and Blackwell. Please consider upgrading Triton.",
                )

    # Check Python version
    py_version = package_version.parse(f"{sys.version_info.major}.{sys.version_info.minor}")
    required_py_version = package_version.parse("3.11")

    if py_version < required_py_version:
        logger.warning(
            f"Current Python version {py_version} is below the recommended 3.11 version. "
            "It is recommended to upgrade to Python 3.11 or higher for the best experience.",
        )

    return None


check_environments()


@cache
def check_pytorch_version(version_s: str = '2.4') -> bool:
    return package_version.parse(torch.__version__) >= package_version.parse(version_s)


@cache
def check_transformers_version(version_s: str) -> bool:
    try:
        installed_version = importlib.metadata.version('transformers')
    except importlib.metadata.PackageNotFoundError:
        return False
    return package_version.parse(installed_version) >= package_version.parse(version_s)


@cache
def check_triton_ascend_version(version_s: str) -> bool:
    try:
        installed_version = importlib.metadata.version('triton-ascend')
    except importlib.metadata.PackageNotFoundError:
        return False
    return package_version.parse(installed_version) >= package_version.parse(version_s)


@cache
def supports_transformers_next_sequence_length() -> bool:
    if find_spec_cached('transformers') is None:
        return False
    from transformers.generation import GenerationMixin

    return 'next_sequence_length' in inspect.signature(GenerationMixin.prepare_inputs_for_generation).parameters


TRITON_ABOVE_3_4_0 = package_version.parse(triton.__version__) >= package_version.parse("3.4.0")
TRITON_ABOVE_3_5_0 = package_version.parse(triton.__version__) >= package_version.parse("3.5.0")
TRITON_ABOVE_3_5_1 = package_version.parse(triton.__version__) >= package_version.parse("3.5.1")
TRITON_ABOVE_3_6_0 = package_version.parse(triton.__version__) >= package_version.parse("3.6.0")
TRITON_ABOVE_3_7_1 = package_version.parse(triton.__version__) >= package_version.parse("3.7.1")
TRITON_ABOVE_3_8_0 = package_version.parse(triton.__version__) >= package_version.parse("3.8.0")
TRITON_ASCEND_ABOVE_3_2_2 = check_triton_ascend_version('3.2.2')
TRITON_ASCEND_ABOVE_3_2_2_POST2 = check_triton_ascend_version('3.2.2.post2')

SUPPORTS_AUTOTUNE_CACHE = "cache_results" in inspect.signature(triton.autotune).parameters
autotune_cache_kwargs = {"cache_results": FLA_CACHE_RESULTS} if SUPPORTS_AUTOTUNE_CACHE else {}

CU_LIMIT_STACK_SIZE = 0


@cache
def cuda_driver():
    try:
        return ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
    except OSError:
        return None


def cuda_stack_limit() -> int | None:
    """Return the per-thread stack size of the current CUDA context in bytes, or None without one."""
    driver, size = cuda_driver(), ctypes.c_size_t()
    if driver is None or driver.cuCtxGetLimit(ctypes.byref(size), CU_LIMIT_STACK_SIZE) != 0:
        return None
    return size.value


def restore_cuda_stack(do_bench=None):
    """Make an autotune benchmark function give back the stack the CUDA driver grew for the candidate.

    The driver sizes the stack of every thread the device can hold for the largest frame it has launched and
    keeps it, so one candidate that spills its registers leaves gigabytes reserved long after tuning.

    Args:
        do_bench: The benchmark function to wrap. Defaults to the one of the active Triton driver.

    Returns:
        The wrapped benchmark function, or `do_bench` itself where there is no CUDA driver.
    """
    if cuda_driver() is None:
        return do_bench

    def bench(kernel_call, quantiles):
        limit = cuda_stack_limit()
        try:
            return (do_bench or triton.runtime.driver.active.get_benchmarker())(kernel_call, quantiles=quantiles)
        finally:
            if limit is not None and (cuda_stack_limit() or 0) > limit:
                cuda_driver().cuCtxSetLimit(CU_LIMIT_STACK_SIZE, ctypes.c_size_t(limit))
    return bench


if "do_bench" in inspect.signature(triton.autotune).parameters:
    autotune_cache_kwargs["do_bench"] = restore_cuda_stack()

AUTOTUNE_LOCK = threading.RLock()


def serialize_autotune():
    """Make every call of an autotuned kernel hold one reentrant lock, so two threads never tune a kernel at once.

    An `Autotuner` keeps the arguments of the call it is tuning in `self.nargs` and clears them when it returns.
    A second thread entering the same untuned kernel clears them under the first, which then fails with
    `TypeError: 'NoneType' object is not a mapping` (triton-lang/triton#11494). Autograd runs the backward pass
    of each device in its own thread, so a model split over two devices meets this on the first step.
    """
    run = triton.runtime.autotuner.Autotuner.run
    if getattr(run, "serialized", False):
        return

    @functools.wraps(run)
    def locked(self, *args, **kwargs):
        with AUTOTUNE_LOCK:
            return run(self, *args, **kwargs)

    locked.serialized = True
    triton.runtime.autotuner.Autotuner.run = locked


serialize_autotune()


@functools.cache
def find_spec_cached(name):
    try:
        return find_spec(name)
    except ModuleNotFoundError as error:
        if error.name is not None and (name == error.name or name.startswith(f'{error.name}.')):
            return None
        raise


@functools.cache
def has_usable_nvcc() -> bool:
    """Whether a usable nvcc compiler is available for TileLang's JIT.

    Mirrors the guesses in ``tilelang.env._find_cuda_home`` (env
    CUDA_HOME/CUDA_PATH, nvcc on PATH, the ``nvidia-cuda-nvcc`` wheel,
    /usr/local/cuda), but verifies the nvcc binary actually exists —
    only ``nvidia-cuda-nvcc`` >= 13.0 ships it, the ``-cu12`` variant
    installs just ptxas.
    """
    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if cuda_home is not None and (Path(cuda_home) / "bin" / "nvcc").exists():
        return True
    if shutil.which("nvcc") is not None:
        return True
    try:
        files = importlib.metadata.files("nvidia-cuda-nvcc") or []
    except importlib.metadata.PackageNotFoundError:
        files = []
    if any(f.name in ("nvcc", "nvcc.exe") for f in files):
        return True
    if (Path("/usr/local/cuda") / "bin" / "nvcc").exists():
        return True

    logger.info(
        "[FLA Backend] TileLang is installed but no usable nvcc compiler was found; falling back to Triton. "
        "Install a CUDA toolkit or nvidia-cuda-nvcc, or set FLA_TILELANG=0 to disable TileLang explicitly."
    )
    return False
