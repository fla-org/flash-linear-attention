# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import contextlib
import functools
import logging
import os
import platform
import sys
import warnings
from enum import Enum
from functools import cache

import torch
import triton

from fla.utils.env import TRITON_ABOVE_3_6_0, check_pytorch_version

logger = logging.getLogger(__name__)


def _cpu_device_warning():
    warnings.warn(('Triton is not supported on current platform, roll back to CPU.'), stacklevel=2)


@cache
def get_multiprocessor_count(tensor_idx: int = 0, *, use_aicore: bool = False) -> int:
    try:
        return triton.runtime.driver.active.utils.get_device_properties(tensor_idx)['multiprocessor_count']
    except Exception:
        # Maybe we use a NPU device.
        try:
            if triton.runtime.driver.active.get_current_target().backend == 'npu':
                props = triton.runtime.driver.active.utils.get_device_properties(tensor_idx)
                return props['num_aicore'] if use_aicore else props['num_vectorcore']
        except Exception:
            logger.debug('Failed to get NPU multiprocessor count, falling back to 1.', exc_info=True)
        return 1


@cache
def get_device_capability(device_index: int = 0) -> tuple[int, int]:
    major, minor = torch.cuda.get_device_capability(device_index)
    return int(major), int(minor)


@cache
def get_device_smem_optin(device_index: int = 0) -> int:
    props = torch.cuda.get_device_properties(device_index)
    return int(getattr(props, 'shared_memory_per_block_optin', props.shared_memory_per_block))


@cache
def get_available_device() -> str:
    try:
        return triton.runtime.driver.active.get_current_target().backend
    except Exception:
        _cpu_device_warning()
        return 'cpu'


@cache
def get_device_arch() -> str:
    """Triton target arch, e.g. 'gfx1250' on AMD or '90' on Nvidia. Empty when unavailable."""
    try:
        # AMD may append feature flags, e.g. 'gfx1250:xnack-'.
        return str(triton.runtime.driver.active.get_current_target().arch).split(':')[0]
    except Exception:
        return ''


def map_triton_backend_to_torch_device() -> str:
    backend = get_available_device()        # 'cuda' | 'hip' | 'xpu' | 'cpu' | ...
    return {'cuda': 'cuda', 'hip': 'cuda', 'xpu': 'xpu'}.get(backend, backend)


# For AMD GPUs, the triton backend is 'hip', while for Nvidia GPUs, the triton backend is 'cuda'.
# However, the torch backend is 'cuda' for both Nvidia and AMD GPUs.
# Therefore, we need to check the triton backend to determine the actual GPU vendor.
device = get_available_device() if get_available_device() != 'hip' else 'cuda'
device_torch_lib = getattr(torch, device)
device_platform = get_available_device()
device_name = map_triton_backend_to_torch_device()

IS_AMD = (device_platform == 'hip')

IS_ARM = platform.machine().lower() in ('aarch64', 'arm64')

IS_INTEL = (device_platform == 'xpu')
IS_INTEL_ALCHEMIST = (IS_INTEL and 'Intel(R) Arc(TM) A' in torch.xpu.get_device_name(0))

IS_NPU = (device_platform == 'npu')
IS_ASCEND_950 = (IS_NPU and get_device_arch().lower().startswith(('ascend950', 'ascend910_95')))
IS_ASCEND_950PR = IS_NPU and torch.npu.get_device_name(0).startswith('Ascend950PR')

IS_NVIDIA = (device_platform == 'cuda')
IS_NVIDIA_HOPPER = (
    IS_NVIDIA and (
        'NVIDIA H' in torch.cuda.get_device_name(0)
        or torch.cuda.get_device_capability()[0] == 9
    )
)
IS_NVIDIA_SM100 = (IS_NVIDIA and torch.cuda.get_device_capability()[0] == 10)
# NOTE: exactly 12.0 — 12.1 (GB10) is a different target that FlashQLA rejects at import time.
IS_NVIDIA_SM120 = (IS_NVIDIA and torch.cuda.get_device_capability() == (12, 0))
IS_NVIDIA_BLACKWELL = (IS_NVIDIA and torch.cuda.get_device_capability()[0] in (10, 12))

# ptxas gives a kernel that needs more than 255 registers only 32 of them and spills the rest
# (triton-lang/triton#12846). Asking for 255 lifts that cap, for the kernels that run into it.
maxnreg_kwargs = {'maxnreg': 255} if IS_NVIDIA else {}

# Nvidia Ampere or newer, haven't check AMD and intel yet.
IS_TF32_SUPPORTED = (IS_NVIDIA and torch.cuda.get_device_capability(0)[0] >= 8)
# pre-Ampere CUDA lacks BF16 MMA for Triton's bf16x3 lowering; Triton-Ascend only accepts ieee/hf32
IS_BF16X3_SUPPORTED = TRITON_ABOVE_3_6_0 and (IS_TF32_SUPPORTED or IS_AMD or IS_INTEL)
IS_GATHER_SUPPORTED = hasattr(triton.language, 'gather')
# AMD architectures whose Triton backend lowers `tl.make_tensor_descriptor` onto real
# hardware tensor-descriptor loads/stores. gfx1250 is the first one; gfx942/gfx950 are not.
IS_AMD_TMA_ARCH = (IS_AMD and get_device_arch() in ('gfx1250',))

IS_TMA_SUPPORTED = (
    (
        (IS_NVIDIA and torch.cuda.get_device_capability(0)[0] >= 9)
        or IS_AMD_TMA_ARCH
    )
    and os.environ.get('FLA_USE_TMA', '0') == '1'
    and (
        hasattr(triton.language, '_experimental_make_tensor_descriptor')
        or hasattr(triton.language, 'make_tensor_descriptor')
    )
)

if IS_NVIDIA and not IS_TF32_SUPPORTED:
    # Make old card happy, since triton will use tf32 by default.
    # This is a workaround for old nvidia card.
    os.environ['TRITON_F32_DEFAULT'] = 'ieee'


def _default_alloc_fn(size: int, alignment: int, stream: int | None):
    return torch.empty(size, device=torch.device(device_name, device_torch_lib.current_device()), dtype=torch.int8)


if IS_TMA_SUPPORTED:
    logger.info('TMA is supported, using TMA by default.')
    triton.set_allocator(_default_alloc_fn)
elif IS_NVIDIA_BLACKWELL:
    # Blackwell (SM100 datacenter / SM120 consumer): Triton compiler may emit global_scratch for
    # autotuned kernels even without TMA. Register a default allocator to
    # prevent NullAllocator crashes. See triton-lang/triton#10002.
    logger.info('Blackwell detected: registering default global_scratch allocator.')
    triton.set_allocator(_default_alloc_fn)


def get_all_max_shared_mem():
    try:
        return [
            triton.runtime.driver.active.utils.get_device_properties(i)['max_shared_mem']
            for i in range(device_torch_lib.device_count())
        ]
    except Exception:
        _cpu_device_warning()
        return [-1]


class Backend(Enum):
    ADA = 101376       # RTX 4090
    AMPERE = 166912    # A100
    HOPPER = 232448    # H100
    DEFAULT = 102400   # Default

    @classmethod
    def get_shared_memory(cls, arch: str) -> int:
        try:
            return cls[arch.upper()].value
        except KeyError:
            return cls.DEFAULT.value


@cache
def check_shared_mem(arch: str = "none", tensor_idx: int = 0) -> bool:
    try:
        device_shared_mem_list = get_all_max_shared_mem()
        max_shared_memory = device_shared_mem_list[tensor_idx]
        return max_shared_memory >= Backend.get_shared_memory(arch)
    except Exception:
        return False


if check_pytorch_version('2.4'):
    if device == 'cpu':
        # Triton reported cpu (e.g. detection failed);
        # only take an accelerator torch can actually use,
        # since `torch.cuda.device(i)` raises on builds without CUDA (e.g. XPU or CPU-only wheels).
        device = next((d for d in ('cuda', 'xpu') if getattr(torch, d).is_available()), 'cpu')
        device_torch_lib = getattr(torch, device)
    autocast_custom_fwd = functools.partial(torch.amp.custom_fwd, device_type=device)
    autocast_custom_bwd = functools.partial(torch.amp.custom_bwd, device_type=device)

    def custom_device_ctx(index: int):
        if index is None:
            return contextlib.nullcontext()
        try:
            return device_torch_lib.device(index)
        except (AttributeError, AssertionError, RuntimeError):
            return contextlib.nullcontext()
else:
    assert device == 'cuda', 'Only cuda device is supported for PyTorch version < 2.4.0.'
    autocast_custom_fwd = device_torch_lib.amp.custom_fwd
    autocast_custom_bwd = device_torch_lib.amp.custom_bwd

    def custom_device_ctx(index: int):
        if index is None:
            return contextlib.nullcontext()
        try:
            return torch.cuda.device(index)
        except (AttributeError, AssertionError, RuntimeError):
            return contextlib.nullcontext()


def ascend_compile_kwargs(
    *, blacklist_auto_blockify: bool = False, workspace_multibuffer: int = 1, disable_dynamic_cv: bool = False,
) -> dict:
    """Return Ascend Triton launch options, or an empty dict on other devices.

    Set ``blacklist_auto_blockify=True`` to disable AutoBlockify when the compiler supports it.
    """
    if not IS_NPU:
        return {}
    kwargs = {'multibuffer': False}
    try:
        from triton.backends.ascend.compiler import NPUOptions
        fields = getattr(NPUOptions, '__dataclass_fields__', {})
    except ImportError:
        return kwargs
    # BiShengIR 2.0 pipelines CV workspaces 4 slots deep by default, overflowing the 192KB UB.
    if 'set_workspace_multibuffer' in fields:
        kwargs['set_workspace_multibuffer'] = workspace_multibuffer
    blacklist_field = fields.get('has_auto_blockify_blacklist_op')
    if blacklist_auto_blockify and blacklist_field is not None and blacklist_field.init:
        kwargs['has_auto_blockify_blacklist_op'] = True
    dynamic_cv_field = fields.get('enable_dynamic_cv_pipeline')
    if disable_dynamic_cv and dynamic_cv_field is not None and dynamic_cv_field.init:
        kwargs['enable_dynamic_cv_pipeline'] = False
    return kwargs


def ascend_disable_dynamiccv() -> dict:
    """Disable DynamicCV on Ascend 950 when the compiler supports the option."""
    if not IS_ASCEND_950:
        return {}
    try:
        from triton.backends.ascend.compiler import NPUOptions
    except ImportError:
        return {}
    field = getattr(NPUOptions, '__dataclass_fields__', {}).get('enable_dynamic_cv_pipeline')
    return {'enable_dynamic_cv_pipeline': False} if field is not None and field.init else {}


# expose extra.cann as extra.ascend for torch_npu inductor
try:
    import triton.language as tl
    if not hasattr(tl.extra, 'ascend') and hasattr(tl.extra, 'cann'):
        tl.extra.ascend = sys.modules['triton.language.extra.ascend'] = tl.extra.cann
except (ImportError, AttributeError):
    logger.debug("could not alias triton.language.extra.cann as extra.ascend")
