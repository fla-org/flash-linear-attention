# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, ClassVar, Generic, Protocol, TypeVar

import torch
from torch import nn

if TYPE_CHECKING:
    from transformers.configuration_utils import PretrainedConfig


class ResidualState(Protocol):
    """Current model-visible tensor and the residual history retained between layers."""

    @property
    def hidden_states(self) -> torch.Tensor:
        """Current tensor exposed by the model, before branch or output normalization."""
        ...


StateT = TypeVar('StateT', bound=ResidualState)
ContextT = TypeVar('ContextT')


class BaseResidual(nn.Module, ABC, Generic[StateT, ContextT]):
    r"""Residual aggregation, branch input preparation, and state updates.

    Let v_0 = h_1 be the embedding and v_i = f_i(h_i) be a branch output.
    The depth mixing weights M_{i->l} determine the input h_l to branch l:

    .. math::
        h_l = \sum_{i=0}^{l-1} M_{i\to l} v_i,
        \qquad h_{l+1} = \sum_{i=0}^{l} M_{i\to l+1} v_i.

    Each implementation defines these weights and the state needed to evaluate the sums.
    State may retain individual outputs, block sums, or a recurrent summary.
    The module owns three operations:

    * `pre(state)` prepares h_l for the branch and returns the context needed to update state.
    * `post(branch_output, context)` incorporates v_l into the state used by the next branch.
    * `forward(state)` prepares the final model output from the state.

    The model executes its branch between `pre` and `post`, using the input returned by `pre`.
    For pre-norm architectures, normalization typically occurs in `pre`.
    Context carries the old state and any update coefficients needed after the branch computation.
    The next residual module reads the updated state using its own mixing weights.

    `initialize(x)` creates the initial state from embeddings.
    The model records intermediate outputs through `state.hidden_states`.
    State and context retain autograd connections and must not be mutated or cached on the module.
    See Section 6.2 of `Attention Residuals <https://arxiv.org/abs/2603.15031>`_.

    Args:
        hidden_size (int):
            Size of the last dimension of the residual stream.
        sublayer_idx (int):
            Non-negative, zero-based branch index, validated independently of `num_sublayers`.
            In GLA, the final readout uses `num_sublayers`.
        num_sublayers (int):
            Non-negative number of model branches, excluding the final readout.
    """

    supports_reentrant_checkpointing = True
    _registry: ClassVar[dict[str, type['BaseResidual']]] = {}

    def __init__(self, hidden_size: int, *, sublayer_idx: int, num_sublayers: int):
        super().__init__()
        if isinstance(num_sublayers, bool) or not isinstance(num_sublayers, int) or num_sublayers < 0:
            raise ValueError('num_sublayers must be a non-negative integer')
        if isinstance(sublayer_idx, bool) or not isinstance(sublayer_idx, int) or sublayer_idx < 0:
            raise ValueError('sublayer_idx must be a non-negative integer')
        self.hidden_size = hidden_size
        self.sublayer_idx = sublayer_idx
        self.num_sublayers = num_sublayers

    @classmethod
    def register(cls, residual_type: str, residual_class: type['BaseResidual']) -> None:
        """Register an implementation for selection through `config.residual_type`."""
        cls._registry[residual_type] = residual_class

    @classmethod
    def from_config(cls, config: 'PretrainedConfig', *, sublayer_idx: int, num_sublayers: int, **kwargs) -> 'BaseResidual':
        """Construct a residual module from model settings.

        On `BaseResidual`, `config.residual_type` selects the registered implementation.
        Registered implementations must define `from_config` to read their own options.
        Additional keyword arguments supply constructor parameters specific to one branch.
        """
        if cls is not BaseResidual:
            raise NotImplementedError(f'{cls.__name__} must implement from_config()')
        residual_class = cls._registry.get(config.residual_type)
        if residual_class is None:
            raise ValueError(f'Unknown residual type: {config.residual_type}')
        return residual_class.from_config(config, sublayer_idx=sublayer_idx, num_sublayers=num_sublayers, **kwargs)

    @abstractmethod
    def initialize(self, x: torch.Tensor) -> StateT:
        raise NotImplementedError

    @abstractmethod
    def pre(self, state: StateT) -> tuple[torch.Tensor, ContextT]:
        raise NotImplementedError

    @abstractmethod
    def post(self, branch_output: torch.Tensor, context: ContextT) -> StateT:
        raise NotImplementedError

    @abstractmethod
    def forward(self, state: StateT) -> torch.Tensor:
        """Prepare the final model output, including any implementation-specific normalization."""
        raise NotImplementedError
