# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import copy
import json
import re
from functools import partial

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM
from transformers.conversion_mapping import get_checkpoint_conversion_mapping

from fla.models import GLAConfig, KDAConfig
from fla.models.gla.modeling_gla import GLAForCausalLM, GLAModel
from fla.models.kda.modeling_kda import KDAForCausalLM, KDAModel
from fla.models.modeling_utils import FLAPreTrainedModel
from fla.modules.norm.layernorm import rms_norm_ref
from fla.modules.residuals import AttentionResidual, BaseResidual, StandardResidual, attnres
from fla.modules.residuals.attnres import AttentionResidualQuery
from fla.modules.residuals.mhc import ManifoldHyperConnection
from fla.ops.attnres import fused_attnres, naive_attnres
from fla.utils import IS_NVIDIA, assert_close, device, device_platform

from .utils import check_forward, check_generation, create_model_and_config

RESIDUAL_MODELS = (GLAConfig, KDAConfig)


def _small_config(config_class, **kwargs):
    defaults = dict(
        hidden_size=128,
        num_hidden_layers=3,
        num_heads=2,
        intermediate_size=256,
        vocab_size=128,
        use_cache=False,
    )
    if config_class is KDAConfig:
        defaults['head_dim'] = 64
    return config_class(**(defaults | kwargs))


@pytest.mark.parametrize('config_class', RESIDUAL_MODELS, ids=lambda cls: cls.model_type)
@pytest.mark.parametrize(('residual_type', 'overrides'), [
    pytest.param('standard', {'fuse_norm': False}, id='standard'),
    pytest.param('attnres', {}, id='attnres'),
])
def test_residual_from_config_overrides(config_class, residual_type, overrides):
    config = config_class(hidden_size=64, norm_eps=1e-5, fuse_norm=True, residual_type=residual_type)
    residual = BaseResidual.from_config(config, sublayer_idx=3, num_sublayers=2, norm_eps=2e-5, **overrides)
    assert (residual.sublayer_idx, residual.num_sublayers) == (3, 2)
    assert residual.norm.eps == 2e-5
    assert isinstance(residual.norm, nn.RMSNorm)


def test_registered_residual_requires_from_config(monkeypatch):
    class ResidualWithoutFactory(BaseResidual):
        pass

    monkeypatch.setitem(BaseResidual._registry, 'custom', ResidualWithoutFactory)
    config = GLAConfig(residual_type='custom')
    with pytest.raises(NotImplementedError, match=r'ResidualWithoutFactory must implement from_config\(\)'):
        BaseResidual.from_config(config, sublayer_idx=0, num_sublayers=2)


@pytest.mark.parametrize('config_class', RESIDUAL_MODELS, ids=lambda cls: cls.model_type)
@pytest.mark.parametrize(('residual_type', 'attnres_block_size', 'residual_class', 'expected_block_size'), [
    pytest.param('attnres', None, AttentionResidual, 1, id='full-attnres-default'),
    pytest.param('standard', 4, StandardResidual, None, id='explicit-standard'),
])
def test_residual_selection(config_class, residual_type, attnres_block_size, residual_class, expected_block_size, make_model):
    model = make_model(
        config_class,
        num_hidden_layers=2,
        residual_type=residual_type,
        attnres_block_size=attnres_block_size,
    ).model
    residuals = [residual for layer in model.layers for residual in (layer.attn_residual, layer.mlp_residual)]
    residuals.append(model.output_residual)
    for index, residual in enumerate(residuals):
        assert isinstance(residual, residual_class)
        assert getattr(residual, 'block_size', None) == expected_block_size
        assert (residual.sublayer_idx, residual.num_sublayers) == (index, 4)


@pytest.mark.parametrize('config_class', RESIDUAL_MODELS, ids=lambda cls: cls.model_type)
def test_rejects_unknown_residual_type(config_class):
    config = config_class(hidden_size=64, num_hidden_layers=0, vocab_size=64, residual_type='attnress')
    with pytest.raises(ValueError, match='Unknown residual type: attnress'):
        AutoModelForCausalLM.from_config(config)


@pytest.mark.parametrize('config_class', RESIDUAL_MODELS, ids=lambda cls: cls.model_type)
@pytest.mark.parametrize(('attnres_block_size', 'residual_type'), [(None, 'standard'), (4, 'attnres')])
def test_loads_legacy_residual_config(config_class, attnres_block_size, residual_type, tmp_path):
    legacy_config = {'model_type': config_class.model_type, 'attnres_block_size': attnres_block_size}
    (tmp_path / 'config.json').write_text(json.dumps(legacy_config))
    config = AutoConfig.from_pretrained(tmp_path, local_files_only=True)
    assert isinstance(config, config_class)
    assert config.residual_type == residual_type
    assert config.attnres_block_size == attnres_block_size


@pytest.mark.parametrize(('config_class', 'saved_config', 'overrides', 'residual_class', 'block_size'), [
    pytest.param(
        GLAConfig, {'attnres_block_size': 4}, {'attnres_block_size': None},
        StandardResidual, None, id='clear-legacy-block-size',
    ),
    pytest.param(
        KDAConfig, {'attnres_block_size': None}, {'attnres_block_size': 6},
        AttentionResidual, 6, id='enable-attnres-on-legacy-config',
    ),
    pytest.param(
        GLAConfig, {'attnres_block_size': 4}, {'attnres_block_size': 6},
        AttentionResidual, 6, id='change-legacy-block-size',
    ),
    pytest.param(
        KDAConfig, {'residual_type': 'attnres', 'attnres_block_size': 4}, {'attnres_block_size': None},
        AttentionResidual, 1, id='keep-saved-attnres-type',
    ),
    pytest.param(
        GLAConfig, {'residual_type': 'attnres', 'attnres_block_size': 4},
        {'residual_type': 'standard', 'attnres_block_size': 6},
        StandardResidual, None, id='override-saved-residual-type',
    ),
])
def test_loads_residual_config_overrides(config_class, saved_config, overrides, residual_class, block_size, tmp_path):
    saved_config = {'model_type': config_class.model_type, 'hidden_size': 64, **saved_config}
    (tmp_path / 'config.json').write_text(json.dumps(saved_config))
    config, unused_kwargs = AutoConfig.from_pretrained(
        tmp_path, local_files_only=True, return_unused_kwargs=True, model_option=True, **overrides,
    )
    assert unused_kwargs == {'model_option': True}
    assert config.attnres_block_size == block_size
    residual = BaseResidual.from_config(config, sublayer_idx=2, num_sublayers=2)
    assert isinstance(residual, residual_class)
    assert getattr(residual, 'block_size', None) == block_size


@pytest.mark.parametrize(('model_class', 'residual_config', 'fuse_norm', 'save_original_format', 'expected_block_size'), [
    pytest.param(GLAModel, {'residual_type': 'standard', 'attnres_block_size': 4}, True, True, None, id='standard-fused'),
    pytest.param(GLAForCausalLM, {}, False, False, None, id='standard-unfused-lm'),
    pytest.param(GLAForCausalLM, {'residual_type': 'attnres'}, True, True, 1, id='full-attnres-lm'),
    pytest.param(GLAModel, {'attnres_block_size': 4}, False, False, 4, id='block-attnres'),
    pytest.param(GLAModel, {}, False, None, None, id='standard-default'),
    pytest.param(GLAForCausalLM, {'attnres_block_size': 4}, False, None, 4, id='block-attnres-default-lm'),
    pytest.param(KDAModel, {'residual_type': 'standard', 'attnres_block_size': 4}, True, True, None, id='kda-standard'),
    pytest.param(KDAForCausalLM, {'residual_type': 'attnres'}, True, True, 1, id='kda-full-attnres-lm'),
    pytest.param(KDAForCausalLM, {'attnres_block_size': 4}, False, None, 4, id='kda-block-attnres'),
])
def test_residual_legacy_checkpoint(model_class, residual_config, fuse_norm, save_original_format, expected_block_size, tmp_path):
    """Load legacy weights through both PyTorch and Transformers, then preserve the requested save format."""
    torch.manual_seed(42)
    config = model_class.config_class(
        hidden_size=64,
        num_heads=2,
        num_hidden_layers=2,
        intermediate_size=128,
        vocab_size=64,
        fuse_norm=fuse_norm,
        **residual_config,
    )
    model = model_class(config)
    fresh_path = tmp_path / 'fresh'
    model.save_pretrained(fresh_path)
    fresh_state = load_file(fresh_path / 'model.safetensors')
    assert fresh_state.keys() == model.state_dict().keys()
    state = {name: torch.randn_like(value) for name, value in model.state_dict().items()}
    saved = {}
    for name, value in state.items():
        name = re.sub(r'(attn|mlp)_residual\.norm\.', r'\1_norm.', name)
        name = re.sub(r'(attn|mlp)_residual\.query\.', r'\1_res_proj.', name)
        name = re.sub(r'(attn|mlp)_residual\.attnres_norm\.', r'\1_res_norm.', name)
        name = name.replace('output_residual.norm.', 'norm.')
        name = name.replace('output_residual.query.', 'res_proj.')
        name = name.replace('output_residual.attnres_norm.', 'res_norm.')
        saved[name] = value
    model.load_state_dict(saved, strict=True)
    config.save_pretrained(tmp_path)
    save_file(saved, tmp_path / 'model.safetensors', metadata={'format': 'pt'})
    restored, info = model_class.from_pretrained(tmp_path, output_loading_info=True)
    assert restored.config.attnres_block_size == expected_block_size
    assert not info['missing_keys'] and not info['unexpected_keys'] and not info['mismatched_keys']
    for name, value in restored.state_dict().items():
        torch.testing.assert_close(value, state[name], rtol=0, atol=0)
        torch.testing.assert_close(model.state_dict()[name], state[name], rtol=0, atol=0)

    resaved_path = tmp_path / 'resaved'
    if save_original_format is None:
        restored.save_pretrained(resaved_path)
    else:
        restored.save_pretrained(resaved_path, save_original_format=save_original_format)
    resaved_state = load_file(resaved_path / 'model.safetensors')
    assert resaved_state.keys() == (saved.keys() if save_original_format else state.keys())
    resaved_config = json.loads((resaved_path / 'config.json').read_text())
    assert resaved_config.get('attnres_block_size') == expected_block_size
    reloaded, info = model_class.from_pretrained(resaved_path, output_loading_info=True)
    assert not info['missing_keys'] and not info['unexpected_keys'] and not info['mismatched_keys']
    reloaded.load_state_dict(reloaded.state_dict(), strict=True)
    for name, value in reloaded.state_dict().items():
        torch.testing.assert_close(value, state[name], rtol=0, atol=0)


def test_residual_key_mapping_registration():
    """Register subclass mappings automatically and preserve them across inheritance and repeated registration."""
    class CustomConfig(GLAConfig):
        model_type = 'fla-test-residual-key-mapping'

    class CustomModel(FLAPreTrainedModel):
        config_class = CustomConfig
        _residual_key_mapping = {'old.weight': 'new.weight'}

    registered = get_checkpoint_conversion_mapping(CustomConfig.model_type)
    assert registered is not None
    expected = [(item.source_patterns, item.target_patterns) for item in registered]
    assert expected == [(['old.weight'], ['new.weight'])]

    class InheritedModel(CustomModel):
        pass

    class OverrideModel(CustomModel):
        _residual_key_mapping = {'custom.weight': 'converted.weight'}

    actual = get_checkpoint_conversion_mapping(CustomConfig.model_type)
    assert [(item.source_patterns, item.target_patterns) for item in actual] == expected


@pytest.mark.parametrize('config_class', RESIDUAL_MODELS, ids=lambda cls: cls.model_type)
def test_residual_key_mapping_override(config_class, make_model, tmp_path):
    torch.manual_seed(42)
    model = make_model(config_class, num_hidden_layers=1)
    state = model.state_dict()
    state['model.layers.0.attn_norm.weight'] = state.pop('model.layers.0.attn.q_proj.weight')
    model.config.save_pretrained(tmp_path)
    save_file(state, tmp_path / 'model.safetensors', metadata={'format': 'pt'})
    restored, info = AutoModelForCausalLM.from_pretrained(
        tmp_path,
        key_mapping={r'layers\.0\.attn_norm\.weight': 'layers.0.attn.q_proj.weight'},
        output_loading_info=True,
    )
    assert not info['missing_keys'] and not info['unexpected_keys'] and not info['mismatched_keys']
    for name, value in restored.state_dict().items():
        torch.testing.assert_close(value, model.state_dict()[name], rtol=0, atol=0)


@pytest.mark.parametrize('config_class', RESIDUAL_MODELS, ids=lambda cls: cls.model_type)
@pytest.mark.parametrize(('block_size', 'use_reentrant'), [(None, True), (None, False), (4, False)])
def test_decoder_checkpointing_cpu(config_class, block_size, use_reentrant, make_model, monkeypatch):
    """Preserve residual history and gradients through checkpointed layers with PyTorch branch computations."""

    def attention_forward(self, hidden_states, past_key_values=None, **kwargs):
        return self.o_proj(self.v_proj(hidden_states).tanh()), None, past_key_values

    def mlp_forward(self, x, **kwargs):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    torch.manual_seed(42)
    model = make_model(config_class, num_hidden_layers=3, attnres_block_size=block_size, use_cache=False).train()
    layer = model.base_model.layers[0]
    monkeypatch.setattr(type(layer.attn), 'forward', attention_forward)
    monkeypatch.setattr(type(layer.mlp), 'forward', mlp_forward)
    monkeypatch.setattr(attnres, 'fused_attnres', naive_attnres)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith('query.weight'):
                parameter.normal_(std=0.03)
    reference = copy.deepcopy(model)
    model.gradient_checkpointing_enable({'use_reentrant': use_reentrant})
    x = torch.randn(2, 7, 64, requires_grad=True)
    ref_x = x.detach().clone().requires_grad_()
    labels = torch.randint(0, 64, (2, 7))
    actual = model(inputs_embeds=x, labels=labels, output_hidden_states=True)
    layer_states = [ref_x]
    handles = [
        layer.register_forward_hook(lambda module, inputs, outputs: layer_states.append(outputs[0].hidden_states))
        for layer in reference.model.layers
    ]
    expected = reference(inputs_embeds=ref_x, labels=labels, output_hidden_states=True)
    for handle in handles:
        handle.remove()
    torch.testing.assert_close(actual.loss, expected.loss, rtol=0, atol=0)
    torch.testing.assert_close(actual.logits, expected.logits, rtol=0, atol=0)
    for hidden, layer_hidden in zip(actual.hidden_states[:-1], layer_states[:-1], strict=True):
        torch.testing.assert_close(hidden, layer_hidden, rtol=0, atol=0)
    for hidden, ref_hidden in zip(actual.hidden_states, expected.hidden_states, strict=True):
        torch.testing.assert_close(hidden, ref_hidden, rtol=0, atol=0)
    actual.loss.backward()
    expected.loss.backward()
    torch.testing.assert_close(x.grad, ref_x.grad, rtol=0, atol=0)
    for (name, parameter), (_, ref_parameter) in zip(model.named_parameters(), reference.named_parameters(), strict=True):
        if ref_parameter.grad is None:
            assert parameter.grad is None, name
        else:
            torch.testing.assert_close(parameter.grad, ref_parameter.grad, rtol=0, atol=0, msg=name)


@pytest.mark.parametrize('config_class', RESIDUAL_MODELS, ids=lambda cls: cls.model_type)
@pytest.mark.parametrize('checkpointing_args', [
    pytest.param((), id='omitted'),
    pytest.param((None,), id='none'),
    pytest.param(({'use_reentrant': None},), id='use-reentrant-none'),
])
def test_checkpointing_defaults_to_non_reentrant(config_class, checkpointing_args, make_model):
    model = make_model(config_class, num_hidden_layers=1, attnres_block_size=4)
    model.gradient_checkpointing_enable(*checkpointing_args)
    layer = model.model.layers[0]
    assert layer.gradient_checkpointing
    assert layer._gradient_checkpointing_func.keywords['use_reentrant'] is False


@pytest.mark.parametrize('config_class', RESIDUAL_MODELS, ids=lambda cls: cls.model_type)
def test_attnres_rejects_reentrant_checkpointing(config_class, make_model):
    model = make_model(config_class, num_hidden_layers=1, attnres_block_size=4)
    with pytest.raises(ValueError, match='AttentionResidual requires gradient checkpointing with use_reentrant=False'):
        model.gradient_checkpointing_enable({'use_reentrant': True})
    assert not model.is_gradient_checkpointing


@pytest.mark.skipif(device_platform == 'cpu', reason='Residual model tests require an accelerator')
@pytest.mark.parametrize('config_class', RESIDUAL_MODELS, ids=lambda cls: cls.model_type)
@pytest.mark.parametrize(('layers', 'tokens', 'dtype', 'block_size'), [
    pytest.param(2, 65, torch.float16, None, id='standard'),
    pytest.param(3, 129, torch.bfloat16, 4, id='block-attnres'),
])
def test_residual_forward(config_class, layers, tokens, dtype, block_size):
    check_forward(
        layers, 2, tokens, 2, 64, config_class,
        use_l2warp=False, dtype=dtype, attnres_block_size=block_size, varlen=False,
    )


@pytest.mark.skipif(device_platform == 'cpu', reason='GLA generation requires an accelerator')
@pytest.mark.parametrize(('L', 'B', 'T', 'H', 'D', 'dtype', 'block_size', 'nonzero_query'), [
    pytest.param(2, 2, 256, 2, 64, torch.float16, 1, False, id='full-attnres'),
    pytest.param(3, 2, 256, 2, 64, torch.float16, 4, False, id='block-attnres'),
    pytest.param(2, 2, 256, 2, 64, torch.float32, 1, True, id='full-attnres-nonzero-query-fp32'),
    pytest.param(3, 2, 256, 2, 64, torch.float32, 4, True, id='block-attnres-nonzero-query-fp32'),
])
def test_attnres_generation(L, B, T, H, D, dtype, block_size, nonzero_query):
    torch.manual_seed(42)
    model, config = create_model_and_config(GLAConfig, L, H, D, dtype, attnres_block_size=block_size)
    if nonzero_query:
        query_weights = [module.weight for module in model.modules() if isinstance(module, AttentionResidualQuery)]
        assert len(query_weights) == 2 * L + 1
        with torch.no_grad():
            for weight in query_weights:
                weight.normal_(std=0.03)
    check_generation(L, B, T, H, D, GLAConfig, dtype, model=model, config=config)


def _residual_norm_reference(norm, dtype):
    if dtype == torch.float32:
        return partial(rms_norm_ref, weight=norm.weight, bias=None, eps=norm.eps, upcast=True)
    return norm


def _check_residual_gradients(model, x, ref, tri):
    do = torch.randn_like(tri)
    parameters = {'x': x, **dict(model.named_parameters())}
    ref_grads = torch.autograd.grad(ref, tuple(parameters.values()), do, allow_unused=True)
    tri_grads = torch.autograd.grad(tri, tuple(parameters.values()), do, allow_unused=True)
    for name, ref_grad, tri_grad in zip(parameters, ref_grads, tri_grads, strict=True):
        if ref_grad is None:
            assert tri_grad is None, name
        else:
            assert tri_grad is not None and torch.isfinite(tri_grad).all(), name
            assert_close(name, ref_grad, tri_grad, 1e-3)


@pytest.mark.skipif(device_platform == 'cpu', reason='Residual model tests require an accelerator')
@pytest.mark.parametrize(('config_class', 'fuse_norm', 'dtype'), [
    pytest.param(GLAConfig, True, torch.bfloat16, id='fused-bf16'),
    pytest.param(GLAConfig, False, torch.float16, id='unfused-fp16'),
    pytest.param(GLAConfig, True, torch.float32, id='fused-fp32-reference'),
    pytest.param(KDAConfig, True, torch.bfloat16, id='kda-fused-bf16'),
])
def test_standard_residual(config_class, fuse_norm: bool, dtype: torch.dtype):
    """Compare pre-norm decoder layers to a direct reference for addition, normalization and gradients."""
    torch.manual_seed(42)
    model = AutoModel.from_config(_small_config(config_class,
        fuse_norm=fuse_norm,
    )).to(device=device, dtype=dtype)
    x = torch.randn(2, 65, 128, device=device, dtype=dtype, requires_grad=True)
    tri = model(inputs_embeds=x, output_hidden_states=True)

    residual, branch_output, ref_hidden_states = x, None, []
    for layer in model.layers:
        attn_norm = _residual_norm_reference(layer.attn_residual.norm, dtype)
        mlp_norm = _residual_norm_reference(layer.mlp_residual.norm, dtype)
        hidden_states = residual if branch_output is None else residual + branch_output
        ref_hidden_states.append(hidden_states)
        if fuse_norm and branch_output is not None:
            attn_input, residual = attn_norm(branch_output, residual=residual, prenorm=True)
        else:
            residual = hidden_states
            attn_input = attn_norm(hidden_states)
        branch_output = layer.attn(attn_input)[0]
        if fuse_norm:
            mlp_input, residual = mlp_norm(branch_output, residual=residual, prenorm=True)
        else:
            residual = residual + branch_output
            mlp_input = mlp_norm(residual)
        branch_output = layer.mlp(mlp_input)
    output_norm = _residual_norm_reference(model.output_residual.norm, dtype)
    ref_hidden_states.append(output_norm(residual if branch_output is None else residual + branch_output))

    for i, (ref, out) in enumerate(zip(ref_hidden_states, tri.hidden_states, strict=True)):
        assert_close(f'layer_{i}', ref, out, 1e-3)
    _check_residual_gradients(model, x, ref_hidden_states[-1], tri.last_hidden_state)


@pytest.mark.skipif(device_platform == 'cpu', reason='Residual model tests require an accelerator')
@pytest.mark.parametrize(('config_class', 'block_size', 'dtype'), [
    pytest.param(GLAConfig, 1, torch.bfloat16, id='full-bf16'),
    pytest.param(GLAConfig, 4, torch.float16, id='block-fp16'),
    pytest.param(GLAConfig, 1, torch.float32, id='full-fp32-reference'),
    pytest.param(KDAConfig, 4, torch.float16, id='kda-block-fp16'),
])
def test_attention_residual(config_class, block_size: int, dtype: torch.dtype, monkeypatch):
    """Compare model outputs and gradients against block sums formed directly from branch outputs."""
    torch.manual_seed(42)
    if dtype == torch.float32:
        monkeypatch.setattr(torch.backends.cuda.matmul, 'allow_tf32', False)
    reference_attnres = naive_attnres if dtype == torch.float32 else fused_attnres
    model = AutoModel.from_config(_small_config(config_class,
        attnres_block_size=block_size,
    )).to(device=device, dtype=dtype)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith('query.weight'):
                parameter.normal_(std=0.03)
    x = torch.randn(2, 65, 128, device=device, dtype=dtype, requires_grad=True)
    tri = model(inputs_embeds=x, output_hidden_states=True)

    branches = [branch for layer in model.layers for branch in (layer.attn, layer.mlp)]
    residuals = [residual for layer in model.layers for residual in (layer.attn_residual, layer.mlp_residual)]
    outputs, ref_hidden_states = [], [x]
    first_norm = _residual_norm_reference(residuals[0].norm, dtype)
    for i, (branch, residual) in enumerate(zip(branches, residuals, strict=True)):
        sources = [x] + [sum(outputs[start:start + block_size]) for start in range(0, i, block_size)]
        branch_input = first_norm(x) if i == 0 else reference_attnres(
            query=residual.query.weight,
            residuals=sources,
            rms_weight=residual.attnres_norm.weight,
            output_rms_weight=residual.norm.weight,
            rms_eps=residual.norm.eps,
        )
        branch_output = branch(branch_input)
        outputs.append(branch_output[0] if i % 2 == 0 else branch_output)
        if i % 2 == 1 and i + 1 < len(branches):
            ref_hidden_states.append(sum(outputs[(i // block_size) * block_size:]))
    output = model.output_residual
    ref_hidden_states.append(reference_attnres(
        query=output.query.weight,
        residuals=[x] + [sum(outputs[start:start + block_size]) for start in range(0, len(outputs), block_size)],
        rms_weight=output.attnres_norm.weight,
        output_rms_weight=output.norm.weight,
        rms_eps=output.norm.eps,
    ))

    for i, (ref, out) in enumerate(zip(ref_hidden_states, tri.hidden_states, strict=True)):
        assert_close(f'layer_{i}', ref, out, 1e-3)
    _check_residual_gradients(model, x, ref_hidden_states[-1], tri.last_hidden_state)


@pytest.mark.skipif(device_platform == 'cpu', reason='Residual model tests require an accelerator')
@pytest.mark.parametrize('config_class', RESIDUAL_MODELS, ids=lambda cls: cls.model_type)
@pytest.mark.parametrize(('residual_type', 'block_size', 'use_reentrant', 'dtype'), [
    pytest.param(None, None, True, torch.float16, id='standard-reentrant'),
    pytest.param(None, 4, False, torch.bfloat16, id='attnres-non-reentrant'),
    pytest.param(
        'mhc', None, True, torch.bfloat16,
        marks=pytest.mark.skipif(not IS_NVIDIA, reason='mHC requires NVIDIA CUDA'),
        id='mhc-reentrant',
    ),
])
def test_checkpointing(config_class, residual_type, block_size, use_reentrant, dtype, monkeypatch):
    """Preserve model outputs and gradients when recomputing three layers from a residual state."""
    torch.manual_seed(42)
    if residual_type == 'mhc':
        monkeypatch.setitem(BaseResidual._registry, residual_type, ManifoldHyperConnection)
    model = AutoModelForCausalLM.from_config(_small_config(config_class,
        attnres_block_size=block_size,
        residual_type=residual_type,
        fuse_cross_entropy=False,
    )).to(device=device, dtype=dtype).train()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith('query.weight'):
                parameter.normal_(std=0.03)
    reference = copy.deepcopy(model)
    model.gradient_checkpointing_enable({'use_reentrant': use_reentrant})
    labels = torch.randint(model.config.vocab_size, (2, 65), device=device)
    x = torch.randn(2, 65, 128, device=device, dtype=dtype, requires_grad=True)
    ref_x = x.detach().clone().requires_grad_()
    actual = model(inputs_embeds=x, labels=labels, output_hidden_states=True)
    expected = reference(inputs_embeds=ref_x, labels=labels, output_hidden_states=True)
    actual.loss.backward()
    expected.loss.backward()
    assert_close('loss', expected.loss, actual.loss, 1e-3)
    assert_close('logits', expected.logits, actual.logits, 1e-3)
    assert len(actual.hidden_states) == model.config.num_hidden_layers + 1
    for i, (ref, out) in enumerate(zip(expected.hidden_states, actual.hidden_states, strict=True)):
        assert_close(f'layer_{i}', ref, out, 1e-3)
    assert_close('dx', ref_x.grad, x.grad, 1e-3)
    for (name, parameter), (_, target) in zip(model.named_parameters(), reference.named_parameters(), strict=True):
        if target.grad is None:
            assert parameter.grad is None, name
        else:
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
            assert_close(name, target.grad, parameter.grad, 1e-3)
