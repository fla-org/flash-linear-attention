# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Ascend C (``fla_npu``) architecture classification and provider probing."""

from __future__ import annotations

import importlib
import importlib.metadata
import logging
from collections.abc import Callable

import torch

logger = logging.getLogger(__name__)

_LOGGED_VERSION = False
_CACHED_VERSION_MODULE: object | None = None
_CACHED_VERSION_VALUE: str | None = None


def get_npu_arch(device: torch.device) -> str | None:
    """Classify an Ascend NPU device into the ``fla_npu`` architecture family."""
    if device.type != 'npu':
        return None
    npu = getattr(torch, 'npu', None)
    if npu is None or not hasattr(npu, 'get_device_name'):
        return None
    index = device.index
    if index is None:
        current_device = getattr(npu, 'current_device', None)
        index = current_device() if current_device is not None else 0
    name = str(npu.get_device_name(index))
    if name.startswith(('Ascend910B', 'Ascend910C', 'Ascend910_93')):
        return 'arch22'
    if 'Ascend950' in name:
        return 'arch35'
    if 'Ascend960' in name:
        return 'arch92'
    return None


def get_fla_npu_version() -> str:
    """Return the loaded or installed ``fla_npu`` distribution version string."""
    global _CACHED_VERSION_MODULE, _CACHED_VERSION_VALUE
    module = None
    try:
        module = importlib.import_module('fla_npu')
        version = getattr(module, '__version__', None)
        if version:
            return str(version)
    except Exception:
        pass
    if module is not None and module is _CACHED_VERSION_MODULE and _CACHED_VERSION_VALUE is not None:
        return _CACHED_VERSION_VALUE
    resolved = 'unknown'
    try:
        for dist_name in importlib.metadata.packages_distributions().get('fla_npu', ()):
            try:
                resolved = importlib.metadata.version(dist_name)
                break
            except importlib.metadata.PackageNotFoundError:
                continue
        else:
            try:
                resolved = importlib.metadata.version('fla_npu')
            except importlib.metadata.PackageNotFoundError:
                resolved = 'unknown'
    except Exception:
        try:
            resolved = importlib.metadata.version('fla_npu')
        except importlib.metadata.PackageNotFoundError:
            resolved = 'unknown'
    if module is not None:
        _CACHED_VERSION_MODULE = module
        _CACHED_VERSION_VALUE = resolved
    return resolved


def _log_loaded_version_once() -> None:
    global _LOGGED_VERSION
    if not _LOGGED_VERSION:
        _LOGGED_VERSION = True
        logger.info('[FLA Backend] Loaded fla_npu version %s', get_fla_npu_version())


def resolve_fla_npu_entrypoint(module_name: str, symbol: str) -> tuple[Callable | None, str | None]:
    """Verify and return a callable entry point from ``fla_npu``, or a rejection reason."""
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:
        return None, f'fla_npu ({get_fla_npu_version()}) failed to import {module_name}: {exc}'
    _log_loaded_version_once()
    entry = getattr(module, symbol, None)
    if entry is None or not callable(entry):
        return None, f'fla_npu ({get_fla_npu_version()}) does not provide {module_name}.{symbol}'
    return entry, None


def has_fla_npu_entrypoint(module_name: str, symbol: str) -> tuple[bool, str | None]:
    """Return whether ``module_name.symbol`` is available in the loaded ``fla_npu`` provider."""
    entry, reason = resolve_fla_npu_entrypoint(module_name, symbol)
    return entry is not None, reason
