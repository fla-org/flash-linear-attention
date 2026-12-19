# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Installed `mamba_ssm` backend for the Mamba2 kernels."""

from __future__ import annotations

import importlib
import warnings
from functools import cache
from types import ModuleType

from fla.backends import BaseBackend, register
from fla.ops.mamba2.ops import mamba_chunk_scan_combined, mamba_split_conv1d_scan_combined, selective_state_update


@cache
def _import_kernels() -> tuple[ModuleType, ModuleType] | None:
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            ssd_combined = importlib.import_module('mamba_ssm.ops.triton.ssd_combined')
            state_update = importlib.import_module('mamba_ssm.ops.triton.selective_state_update')
        except ImportError:
            return None
    return ssd_combined, state_update


@register(selective_state_update)
@register(mamba_split_conv1d_scan_combined)
@register(mamba_chunk_scan_combined)
class MambaSSMBackend(BaseBackend):
    """Runs the Mamba2 kernels from an installed `mamba_ssm` instead of the vendored copy.

    Enabled by default when `mamba_ssm` imports; `FLA_MAMBA_SSM=0` selects the vendored kernels.
    Arguments are passed through unchanged, so the call contract is that of the installed version.
    """

    backend_type = 'mamba_ssm'
    package_name = 'mamba_ssm'
    env_var = 'FLA_MAMBA_SSM'
    default_enable = True

    @classmethod
    def is_available(cls) -> bool:
        # importing `mamba_ssm` also loads its CUDA extensions, so a broken install falls back instead of raising
        return super().is_available() and _import_kernels() is not None

    def mamba_chunk_scan_combined(self, *args, **kwargs):
        return _import_kernels()[0].mamba_chunk_scan_combined(*args, **kwargs)

    def mamba_split_conv1d_scan_combined(self, *args, **kwargs):
        return _import_kernels()[0].mamba_split_conv1d_scan_combined(*args, **kwargs)

    def selective_state_update(self, *args, **kwargs):
        return _import_kernels()[1].selective_state_update(*args, **kwargs)
