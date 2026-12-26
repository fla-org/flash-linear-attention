# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Mamba2 kernel entry points.

Each entry point defaults to the mamba-ssm kernels vendored under `fla.ops.mamba2.third_party`,
and keeps the upstream signature so that an installed `mamba_ssm` can be registered as a backend.
"""

from fla.backends import dispatch
from fla.ops.mamba2.third_party.mamba_ssm.ops.triton import ssd_combined
from fla.ops.mamba2.third_party.mamba_ssm.ops.triton.selective_state_update import (
    selective_state_update as vendored_selective_state_update,
)

mamba_chunk_scan_combined = dispatch(ssd_combined.mamba_chunk_scan_combined)
mamba_split_conv1d_scan_combined = dispatch(ssd_combined.mamba_split_conv1d_scan_combined)
selective_state_update = dispatch(vendored_selective_state_update)

# the conv fused into `mamba_split_conv1d_scan_combined` comes from the `causal_conv1d` CUDA package
is_split_conv1d_scan_available = (
    ssd_combined.causal_conv1d_fwd_function is not None and ssd_combined.causal_conv1d_bwd_function is not None
)
