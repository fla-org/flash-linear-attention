# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from fla.models.parattt.configuration_parattt import ParaTTTConfig
from fla.models.parattt.modeling_parattt import ParaTTTForCausalLM, ParaTTTModel

AutoConfig.register(ParaTTTConfig.model_type, ParaTTTConfig, exist_ok=True)
AutoModel.register(ParaTTTConfig, ParaTTTModel, exist_ok=True)
AutoModelForCausalLM.register(ParaTTTConfig, ParaTTTForCausalLM, exist_ok=True)

__all__ = ['ParaTTTConfig', 'ParaTTTForCausalLM', 'ParaTTTModel']
