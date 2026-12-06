# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
#
# Copyright (c) 2026 Linderman Lab
# Adapted from https://github.com/lindermanlab/switching-linear-attention (MIT).

"""Checkpoint phase markers for SwiLA-specific checkpoint-aware kernels."""

from __future__ import annotations

from contextvars import ContextVar
from typing import Literal

CheckpointPhase = Literal["normal", "prepass", "recompute"]

_SWILA_CHECKPOINT_PHASES: ContextVar[tuple[CheckpointPhase, ...]] = ContextVar(
    "swila_checkpoint_phases",
    default=("normal",),
)


class _CheckpointPhaseContext:
    """PyTorch reuses the recomputation context for each backward on a retained graph."""

    def __init__(self, phase: CheckpointPhase):
        self.phase = phase

    def __enter__(self):
        _SWILA_CHECKPOINT_PHASES.set((*_SWILA_CHECKPOINT_PHASES.get(), self.phase))

    def __exit__(self, exc_type, exc_value, traceback):
        _SWILA_CHECKPOINT_PHASES.set(_SWILA_CHECKPOINT_PHASES.get()[:-1])


def get_swila_checkpoint_phase() -> CheckpointPhase:
    return _SWILA_CHECKPOINT_PHASES.get()[-1]


def swila_checkpoint_context_fn():
    return _CheckpointPhaseContext("prepass"), _CheckpointPhaseContext("recompute")
