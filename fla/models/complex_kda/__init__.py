# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from fla.models.complex_kda.configuration_complex_kda import ComplexKDAConfig
from fla.models.complex_kda.modeling_complex_kda import ComplexKDAForCausalLM, ComplexKDAModel

AutoConfig.register(ComplexKDAConfig.model_type, ComplexKDAConfig, exist_ok=True)
AutoModel.register(ComplexKDAConfig, ComplexKDAModel, exist_ok=True)
AutoModelForCausalLM.register(ComplexKDAConfig, ComplexKDAForCausalLM, exist_ok=True)

__all__ = ['ComplexKDAConfig', 'ComplexKDAForCausalLM', 'ComplexKDAModel']
