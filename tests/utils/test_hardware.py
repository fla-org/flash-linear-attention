# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import importlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import triton

import fla.utils
from fla.ops.gdn2 import chunk_intra as gdn2_chunk_intra
from fla.ops.kda import chunk_intra as kda_chunk_intra
from fla.ops.precond_kda import chunk_intra as precond_kda_chunk_intra
from fla.utils import env

_HARDWARE_PATH = Path(__file__).parents[2] / 'fla/utils/hardware.py'
_SOLVE_TRIL_MODULE = importlib.import_module('fla.ops.utils.solve_tril')

# simulates triton failing to detect a backend (device falls back to 'cpu'),
# on a host where torch reports the given accelerators as available.
_TRITON_DETECTION_FAILS = """
import torch
import triton

class _NoBackend:
    def get_current_target(self):
        raise RuntimeError('0 active drivers')

triton.runtime.driver.set_active(_NoBackend())
torch.cuda.is_available = lambda: {cuda}
torch.xpu.is_available = lambda: {xpu}

from fla.utils import custom_device_ctx, device, device_torch_lib
"""


def test_cpu_fallback_does_not_remap_to_cuda_without_cuda(run_python):
    run_python(
        _TRITON_DETECTION_FAILS.format(cuda=False, xpu=False)
        + """
from fla.utils import IS_BF16_SUPPORTED, IS_BF16X3_SUPPORTED

assert device == 'cpu', device
assert device_torch_lib is torch.cpu
assert IS_BF16_SUPPORTED is False
assert IS_BF16X3_SUPPORTED is False
with custom_device_ctx(0):
    pass
""",
    )


@pytest.mark.parametrize(
    'cuda, xpu, expected',
    [(False, True, 'xpu'), (True, True, 'cuda')],
    ids=['xpu-only', 'cuda-and-xpu'],
)
def test_cpu_fallback_picks_available_accelerator(run_python, cuda, xpu, expected):
    run_python(
        _TRITON_DETECTION_FAILS.format(cuda=cuda, xpu=xpu)
        + f"""
assert device == {expected!r}, device
assert device_torch_lib is getattr(torch, {expected!r})
""",
    )


def _load_hardware(
    monkeypatch,
    *,
    backend: str,
    arch: str,
    triton_above_3_6: bool,
    device_name: str,
    capability: tuple[int, int],
    native_bf16: bool,
):
    target = SimpleNamespace(backend=backend, arch=arch)
    driver = SimpleNamespace(active=SimpleNamespace(get_current_target=lambda: target))
    monkeypatch.setattr(triton.runtime, 'driver', driver)
    monkeypatch.setattr(env, 'TRITON_ABOVE_3_6_0', triton_above_3_6)
    monkeypatch.delenv('TRITON_F32_DEFAULT', raising=False)
    monkeypatch.delenv('FLA_USE_TMA', raising=False)

    if backend == 'cuda':
        monkeypatch.setattr(torch.cuda, 'get_device_name', lambda *args, **kwargs: device_name)
        monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda *args, **kwargs: capability)
        monkeypatch.setattr(
            torch.cuda,
            'is_bf16_supported',
            lambda including_emulation=True: True if including_emulation else native_bf16,
        )
    elif backend == 'hip':
        monkeypatch.setattr(torch.cuda, 'is_bf16_supported', lambda including_emulation=True: native_bf16)
    elif backend == 'xpu':
        monkeypatch.setattr(torch.xpu, 'get_device_name', lambda *args, **kwargs: device_name)
        monkeypatch.setattr(
            torch.xpu,
            'is_bf16_supported',
            lambda including_emulation=True: True if including_emulation else native_bf16,
        )
    elif backend == 'npu':
        # mimic older torch_npu builds whose is_bf16_supported() accepts no kwargs
        monkeypatch.setattr(torch, 'npu', SimpleNamespace(is_bf16_supported=lambda: native_bf16), raising=False)

    spec = importlib.util.spec_from_file_location('_test_fla_hardware', _HARDWARE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    'backend, arch, device_name, capability, triton_above_3_6, native_bf16, expected_bf16, expected_bf16x3',
    [
        ('cuda', '80', 'NVIDIA A100', (8, 0), True, True, True, True),
        ('cuda', '80', 'NVIDIA A100', (8, 0), False, True, True, False),
        ('cuda', '75', 'Tesla T4', (7, 5), True, False, False, False),
        ('hip', 'gfx942', 'AMD MI300X', (9, 4), True, True, True, True),
        ('xpu', 'pvc', 'Intel(R) Data Center GPU Max', (0, 0), True, True, True, True),
        ('npu', 'Ascend910B', 'Ascend910B', (0, 0), True, True, True, False),
    ],
    ids=[
        'nvidia-sm80-triton36',
        'nvidia-sm80-triton35',
        'nvidia-sm75-triton36',
        'amd-hip-triton36',
        'intel-xpu-triton36',
        'ascend-npu-triton36',
    ],
)
def test_bf16_and_bf16x3_capability_flags(
    monkeypatch,
    backend,
    arch,
    device_name,
    capability,
    triton_above_3_6,
    native_bf16,
    expected_bf16,
    expected_bf16x3,
):
    hw = _load_hardware(
        monkeypatch,
        backend=backend,
        arch=arch,
        triton_above_3_6=triton_above_3_6,
        device_name=device_name,
        capability=capability,
        native_bf16=native_bf16,
    )
    assert hw.IS_BF16_SUPPORTED is expected_bf16
    assert hw.IS_BF16X3_SUPPORTED is expected_bf16x3


@pytest.mark.parametrize(
    (
        'tf32_supported',
        'bf16x3_supported',
        'expected_safe_gate',
        'expected_tril_bf16x3',
        'expected_tril_tf32x3',
        'expected_kda_diag',
        'expected_kda_dot',
    ),
    [
        (True, True, 'bf16x3', 'bf16x3', 'tf32x3', 'tf32x3', 'bf16x3'),
        (True, False, 'ieee', 'ieee', 'tf32x3', 'ieee', 'tf32'),
        (False, True, 'bf16x3', 'bf16x3', 'ieee', 'ieee', 'ieee'),
        (False, False, 'ieee', 'ieee', 'ieee', 'ieee', 'ieee'),
    ],
    ids=['tf32-and-bf16x3', 'tf32-only', 'bf16x3-only', 'neither'],
)
def test_dot_precision_selection(
    monkeypatch,
    tf32_supported,
    bf16x3_supported,
    expected_safe_gate,
    expected_tril_bf16x3,
    expected_tril_tf32x3,
    expected_kda_diag,
    expected_kda_dot,
):
    try:
        with monkeypatch.context() as mp:
            mp.setattr(fla.utils, 'IS_TF32_SUPPORTED', tf32_supported)
            mp.setattr(fla.utils, 'IS_BF16X3_SUPPORTED', bf16x3_supported)
            mp.setattr(_SOLVE_TRIL_MODULE, 'IS_TF32_SUPPORTED', tf32_supported)
            mp.setattr(_SOLVE_TRIL_MODULE, 'IS_BF16X3_SUPPORTED', bf16x3_supported)
            mp.delenv('FLA_TRIL_PRECISION', raising=False)

            for mod in (kda_chunk_intra, gdn2_chunk_intra, precond_kda_chunk_intra):
                importlib.reload(mod)

            assert kda_chunk_intra.SAFE_GATE_DOT_PRECISION.value == expected_safe_gate
            assert gdn2_chunk_intra.SAFE_GATE_DOT_PRECISION.value == expected_safe_gate
            assert precond_kda_chunk_intra.SAFE_GATE_DOT_PRECISION.value == expected_safe_gate
            assert _SOLVE_TRIL_MODULE.resolve_tril_precision('bf16x3') == expected_tril_bf16x3
            assert _SOLVE_TRIL_MODULE.resolve_tril_precision('tf32x3') == expected_tril_tf32x3
            assert kda_chunk_intra.SOLVE_TRIL_DIAG_PRECISION.value == expected_kda_diag
            assert kda_chunk_intra.SOLVE_TRIL_DOT_PRECISION.value == expected_kda_dot

            mp.setenv('FLA_TRIL_PRECISION', 'bf16x3')
            mp.setattr(_SOLVE_TRIL_MODULE, 'FLA_TRIL_PRECISION', 'bf16x3')
            importlib.reload(kda_chunk_intra)
            assert kda_chunk_intra.SOLVE_TRIL_DOT_PRECISION.value == expected_tril_bf16x3
            assert kda_chunk_intra.SOLVE_TRIL_DIAG_PRECISION.value == expected_tril_bf16x3
    finally:
        for mod in (kda_chunk_intra, gdn2_chunk_intra, precond_kda_chunk_intra):
            importlib.reload(mod)
