# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""CP backends. Importing this package registers them with ``@dispatch('cp')``."""

from fla.backends import AscendCBackend
from fla.ops.cp.backends.triton_ascend import TritonAscendCPBackend

__all__ = ['TritonAscendCPBackend']

if AscendCBackend.is_available():
    from fla.ops.cp.backends.ascendc import AscendCCPBackend

    __all__.append('AscendCCPBackend')
