# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import os

_worker = os.environ.get("PYTEST_XDIST_WORKER")
_npu_xdist_rank = None
if os.environ.get("FLA_NPU_XDIST") == "1" and _worker and _worker.startswith("gw"):
    _npu_xdist_rank = int(_worker[2:])

import inspect
import subprocess
import sys
import textwrap
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from fla.utils import IS_NPU, device_torch_lib

if IS_NPU and _npu_xdist_rank is not None:
    device_count = device_torch_lib.device_count()
    if device_count > 0:
        # Honor ASCEND_RT_VISIBLE_DEVICES when set; otherwise this selects
        # the first x visible devices for pytest -n x.
        device_id = _npu_xdist_rank % device_count
        device_torch_lib.set_device(device_id)
        print(f"[FLA NPU xdist] {_worker} bound to NPU {device_id}")

try:
    from torch.compiler import is_compiling
except ImportError:
    def is_compiling():
        return False


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

_ORIGINAL_EMPTY = torch.empty
_ORIGINAL_EMPTY_LIKE = torch.empty_like
_ORIGINAL_NEW_EMPTY = torch.Tensor.new_empty


@pytest.fixture
def check_ascend_dot_flags(monkeypatch):
    from fla.ops.common.backends.triton_ascend import chunk_h, chunk_o

    launch = chunk_h.launch_grid_chunked
    observed = set()

    def record(kernel, grid, *, kernel_kwargs, **kwargs):
        observed.add((kernel, kernel_kwargs['MANUAL_DOT'], kernel_kwargs['USE_SAFE_DOT']))
        return launch(kernel, grid, kernel_kwargs=kernel_kwargs, **kwargs)

    monkeypatch.setattr(chunk_h, 'launch_grid_chunked', record)

    def check(expected):
        assert observed == {(chunk_h.chunk_h_fwd_kernel, *expected), (chunk_h.chunk_h_bwd_kernel, *expected)}

    return check


@pytest.fixture
def run_python():
    def run(source, **env):
        result = subprocess.run(
            [sys.executable, '-c', textwrap.dedent(source)],
            cwd=Path(__file__).resolve().parents[1],
            env={**os.environ, **env},
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode == 0, result.stdout + result.stderr

    return run


def _is_called_from_fla():
    """Check if the call is from fla package."""
    frame = inspect.currentframe()
    try:
        # Skip the current frame and go up the call stack
        while frame:
            frame = frame.f_back
            if frame is None:
                break

            if hasattr(frame, 'f_code') and hasattr(frame.f_code, 'co_filename'):
                filename = frame.f_code.co_filename
                # Skip conftest.py frames (where the guarded functions are defined)
                if 'conftest.py' in filename:
                    continue
                # Check if this frame is from a test file
                # Look for 'tests/' or 'test_' in the file path
                if 'tests/' in filename or 'test_' in filename:
                    return False

            module = inspect.getmodule(frame)
            if module and hasattr(module, '__name__'):
                # If call is from fla package, apply guard
                if 'fla' in module.__name__:
                    return True
    finally:
        del frame
    # Default to not guarding if we can't determine
    return False


def _guarded_empty(*args, **kwargs):
    """Create a tensor filled with NaN instead of uninitialized values."""
    dtype = kwargs.get('dtype') or torch.get_default_dtype()

    if not (dtype.is_floating_point or dtype.is_complex):
        return _ORIGINAL_EMPTY(*args, **kwargs)

    # fill_ raises on leaf tensors that require grad; such allocations (e.g. inductor's
    # pattern-matcher example inputs) are never kernel scratch buffers, so leave them unpoisoned
    if is_compiling() or kwargs.get('requires_grad', False) or not _is_called_from_fla():
        return _ORIGINAL_EMPTY(*args, **kwargs)

    result = _ORIGINAL_EMPTY(*args, **kwargs)

    if result.is_floating_point():
        result.fill_(float('nan'))
    elif result.is_complex():
        result.fill_(complex(float('nan'), float('nan')))

    return result


def _guarded_empty_like(input, **kwargs):
    """Create a tensor filled with NaN instead of uninitialized values."""
    if is_compiling() or kwargs.get('requires_grad', False) or not _is_called_from_fla():
        return _ORIGINAL_EMPTY_LIKE(input, **kwargs)

    if kwargs.get('dtype') is None:
        kwargs['dtype'] = input.dtype

    dtype = kwargs['dtype']
    if not (dtype.is_floating_point or dtype.is_complex):
        return _ORIGINAL_EMPTY_LIKE(input, **kwargs)

    result = _ORIGINAL_EMPTY_LIKE(input, **kwargs)

    if result.is_floating_point():
        result.fill_(float('nan'))
    elif result.is_complex():
        result.fill_(complex(float('nan'), float('nan')))

    return result


def _guarded_new_empty(self, *args, **kwargs):
    """Create a tensor filled with NaN instead of uninitialized values."""
    if is_compiling() or kwargs.get('requires_grad', False) or not _is_called_from_fla():
        return _ORIGINAL_NEW_EMPTY(self, *args, **kwargs)

    if kwargs.get('dtype') is None:
        kwargs['dtype'] = self.dtype

    dtype = kwargs['dtype']
    if not (dtype.is_floating_point or dtype.is_complex):
        return _ORIGINAL_NEW_EMPTY(self, *args, **kwargs)

    result = _ORIGINAL_NEW_EMPTY(self, *args, **kwargs)

    if result.is_floating_point():
        result.fill_(float('nan'))
    elif result.is_complex():
        result.fill_(complex(float('nan'), float('nan')))

    return result


@pytest.fixture(scope="function", autouse=True)
def poison_torch_memory(request):
    # guard operator/module tests and the CP tests moved from them
    path = str(request.node.fspath)
    cp_poisoned = any(path.endswith(f'tests/cp/{name}') for name in ('test_intracard.py', 'test_graph.py'))
    if 'tests/ops/' not in path and 'tests/modules/' not in path and not cp_poisoned:
        yield
        return

    with patch('torch.empty', new=_guarded_empty), \
            patch('torch.empty_like', new=_guarded_empty_like), \
            patch('torch.Tensor.new_empty', new=_guarded_new_empty):
        yield
        if hasattr(device_torch_lib, 'synchronize') and device_torch_lib.is_available():
            device_torch_lib.synchronize()
