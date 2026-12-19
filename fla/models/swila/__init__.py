# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from fla.models.swila.configuration_swila import SwiLAConfig
from fla.models.swila.modeling_swila import SwiLAForCausalLM, SwiLAModel

AutoConfig.register(SwiLAConfig.model_type, SwiLAConfig, exist_ok=True)
AutoModel.register(SwiLAConfig, SwiLAModel, exist_ok=True)
AutoModelForCausalLM.register(SwiLAConfig, SwiLAForCausalLM, exist_ok=True)

__all__ = ['SwiLAConfig', 'SwiLAForCausalLM', 'SwiLAModel']
