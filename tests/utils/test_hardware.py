# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest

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
assert device == 'cpu', device
assert device_torch_lib is torch.cpu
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
