# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import sys
from importlib import import_module
from importlib.machinery import ModuleSpec
from types import ModuleType

from fla.modules.norm import (
    FusedLayerNormGated,
    FusedLayerNormSwishGate,
    FusedLayerNormSwishGateLinear,
    FusedRMSNormGated,
    FusedRMSNormSwishGate,
    FusedRMSNormSwishGateLinear,
    GroupNorm,
    GroupNormLinear,
    L2Norm,
    LayerNorm,
    LayerNormLinear,
    RMSNorm,
    RMSNormLinear,
)


def _register_module_aliases(aliases: dict[str, tuple[str, ...]]) -> None:
    for old, targets in aliases.items():
        fullname = f'{__name__}.{old}'
        if len(targets) == 1:
            module = import_module(f'{__name__}.{targets[0]}')
        else:
            module = ModuleType(fullname)
            module.__spec__ = ModuleSpec(fullname, loader=None, is_package=True)
            module.__path__ = []
            for target in targets:
                source = import_module(f'{__name__}.{target}')
                for symbol in getattr(source, '__all__', vars(source)):
                    if not symbol.startswith('_'):
                        vars(module).setdefault(symbol, getattr(source, symbol))
            module.__all__ = [name for name in vars(module) if not name.startswith('_')]
        sys.modules[fullname] = module
        # conv.causal_conv1d is a function on the old package.
        if old != 'conv.causal_conv1d':
            parent, _, child = fullname.rpartition('.')
            setattr(sys.modules[parent], child, module)


# Register norm aliases before importing submodules that pull in `fla.ops`
# (such as `causal_conv1d`), so legacy `fla.modules.{l2norm,layernorm,...}` imports
# resolve during package initialization.
_NORM_MODULE_ALIASES = {
    'fused_norm_gate': ('norm.fused_norm_gate',),
    'l2norm': ('norm.l2norm',),
    'layernorm': ('norm.layernorm',),
    'layernorm_gated': ('norm.layernorm_gated',),
}
_register_module_aliases(_NORM_MODULE_ALIASES)

from fla.modules.causal_conv1d import ShortConvolution  # noqa: E402
from fla.modules.dynamic_conv import DynamicShortConvolution  # noqa: E402
from fla.modules.fused_bitlinear import BitLinear, FusedBitLinear  # noqa: E402
from fla.modules.fused_cross_entropy import FusedCrossEntropyLoss  # noqa: E402
from fla.modules.fused_kl_div import FusedKLDivLoss  # noqa: E402
from fla.modules.fused_linear_cross_entropy import FusedLinearCrossEntropyLoss  # noqa: E402
from fla.modules.grouplinear import GroupLinear  # noqa: E402
from fla.modules.long_conv import ImplicitLongConvolution, LongConvolution  # noqa: E402
from fla.modules.mlp import GatedMLP  # noqa: E402
from fla.modules.residuals import AttentionResidual, StandardResidual  # noqa: E402
from fla.modules.rotary import RotaryEmbedding  # noqa: E402
from fla.modules.token_shift import TokenShift  # noqa: E402

_MODULE_ALIASES = {
    'convolution': ('causal_conv1d', 'long_conv', 'causal_conv1d.cp', 'causal_conv1d.backends.cuda'),
    'conv': ('causal_conv1d', 'long_conv'),
    'conv.causal_conv1d': ('causal_conv1d.ops',),
    'conv.short_conv': ('causal_conv1d.ops',),
    'conv.long_conv': ('long_conv',),
    'conv.cp': ('causal_conv1d.cp',),
    'conv.cp.ops': ('causal_conv1d.cp',),
    'conv.cuda': ('causal_conv1d.backends.cuda',),
    'conv.cuda.ops': ('causal_conv1d.backends.cuda.ops',),
    'conv.triton': ('causal_conv1d.ops',),
    'conv.triton.ops': ('causal_conv1d.ops',),
    'conv.triton.kernels': ('causal_conv1d.ops',),
}
_register_module_aliases(_MODULE_ALIASES)

# defer GRPO's compile policy until it is explicitly imported
for _name in ('activations', 'rotary', 'fused_cross_entropy', 'fused_kl_div', 'fused_linear_cross_entropy'):
    _module = import_module(f'{__name__}.{_name}')
    for _symbol, _value in vars(import_module(f'{__name__}.{_name}.ops')).items():
        if not _symbol.startswith('_'):
            vars(_module).setdefault(_symbol, _value)

_SYMBOL_ALIASES = {
    'fused_bitlinear': {
        'layer_norm_fwd_quant': 'norm.layernorm_quant.layer_norm_quant_fwd',
        'layer_norm_bwd': 'norm.layernorm_quant.layer_norm_quant_bwd',
        'LayerNormLinearQuantFn': 'LayerNormLinearQuantFunction',
        'layer_norm_linear_quant_fn': 'layer_norm_linear_quant',
    },
    'fused_cross_entropy': {
        'fused_cross_entropy_forward': 'cross_entropy_fwd',
        'CrossEntropyLossFunction': 'FusedCrossEntropyFunction',
    },
    'fused_kl_div': {'fused_kl_div_forward': 'fused_kl_div_fwd', 'fused_kl_div_backward': 'fused_kl_div_bwd'},
    'fused_linear_cross_entropy': {
        'fused_linear_cross_entropy_forward': 'fused_linear_cross_entropy_fwd',
        'fused_linear_cross_entropy_backward': 'fused_linear_cross_entropy_bwd',
    },
}
for _name, _aliases in _SYMBOL_ALIASES.items():
    _module = sys.modules[f'{__name__}.{_name}']
    for _old, _new in _aliases.items():
        _target, _, _symbol = _new.rpartition('.')
        _source = import_module(f'{__name__}.{_target}') if _target else _module
        setattr(_module, _old, getattr(_source, _symbol))

__all__ = [
    'AttentionResidual',
    'BitLinear',
    'DynamicShortConvolution',
    'FusedBitLinear',
    'FusedCrossEntropyLoss',
    'FusedKLDivLoss',
    'FusedLayerNormGated',
    'FusedLayerNormSwishGate',
    'FusedLayerNormSwishGateLinear',
    'FusedLinearCrossEntropyLoss',
    'FusedRMSNormGated',
    'FusedRMSNormSwishGate',
    'FusedRMSNormSwishGateLinear',
    'GatedMLP',
    'GroupLinear',
    'GroupNorm',
    'GroupNormLinear',
    'ImplicitLongConvolution',
    'L2Norm',
    'LayerNorm',
    'LayerNormLinear',
    'LongConvolution',
    'RMSNorm',
    'RMSNormLinear',
    'RotaryEmbedding',
    'ShortConvolution',
    'StandardResidual',
    'TokenShift',
]
