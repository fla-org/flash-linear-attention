# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import json
import re

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.conversion_mapping import get_checkpoint_conversion_mapping

from fla import models
from fla.models.gla.modeling_gla import GLAForCausalLM, GLAModel
from fla.models.modeling_utils import FLAPreTrainedModel
from fla.modules.residuals import AttentionResidual, BaseResidual, StandardResidual
from fla.utils import find_spec_cached

CONFIG_CLASSES = [getattr(models, name) for name in models.__all__ if name.endswith('Config')]


@pytest.mark.parametrize('config_class', CONFIG_CLASSES, ids=lambda cls: cls.model_type)
@pytest.mark.parametrize('tie_word_embeddings', [False, True])
def test_model_accessors(config_class, tie_word_embeddings, make_model):
    torch.manual_seed(42)
    model = make_model(config_class, tie_word_embeddings=tie_word_embeddings)
    decoder = model.model if hasattr(model, 'model') else model.backbone
    assert model.get_decoder() is decoder
    assert model.get_input_embeddings() is decoder.get_input_embeddings()
    embeddings = nn.Embedding(64, 64)
    model.set_input_embeddings(embeddings)
    assert decoder.embeddings is embeddings
    embeddings = nn.Embedding(64, 64)
    decoder.set_input_embeddings(embeddings)
    assert model.get_input_embeddings() is embeddings
    output_embeddings = nn.Linear(64, 64, bias=False)
    model.set_output_embeddings(new_embeddings=None)
    assert model.get_output_embeddings() is None
    model.set_output_embeddings(new_embeddings=output_embeddings)
    assert model.get_output_embeddings() is output_embeddings
    model.tie_weights()
    assert (model.get_input_embeddings().weight is model.get_output_embeddings().weight) == tie_word_embeddings
    original_weights = model.get_input_embeddings().weight.detach().clone()
    model.resize_token_embeddings(72, mean_resizing=False)
    assert model.get_input_embeddings().weight.shape == (72, 64)
    assert model.get_output_embeddings().weight.shape == (72, 64)
    torch.testing.assert_close(model.get_input_embeddings().weight[:64], original_weights, rtol=0, atol=0)
    assert (model.get_input_embeddings().weight is model.get_output_embeddings().weight) == tie_word_embeddings
    if hasattr(model, 'model'):
        replacement = type(decoder)(model.config)
        model.set_decoder(decoder=replacement)
        assert model.model is replacement
        assert model.get_decoder() is replacement
        assert model.get_input_embeddings() is replacement.embeddings


@pytest.mark.parametrize('config_class', CONFIG_CLASSES, ids=lambda cls: cls.model_type)
def test_checkpoint(config_class, make_model, tmp_path):
    torch.manual_seed(42)
    model = make_model(config_class, tie_word_embeddings=True, downstream_config={'enabled': True})
    assert model.can_generate()
    assert model.get_input_embeddings().weight is model.get_output_embeddings().weight

    model.save_pretrained(tmp_path)
    restored_config = AutoConfig.from_pretrained(tmp_path, local_files_only=True)
    assert isinstance(restored_config, config_class)
    assert restored_config.downstream_config == {'enabled': True}
    restored = AutoModelForCausalLM.from_pretrained(tmp_path, local_files_only=True)
    assert isinstance(restored, type(model))
    assert restored.get_input_embeddings().weight is restored.get_output_embeddings().weight
    assert restored.state_dict().keys() == model.state_dict().keys()
    for name, tensor in restored.state_dict().items():
        torch.testing.assert_close(tensor, model.state_dict()[name], rtol=0, atol=0)


@pytest.mark.parametrize('config_class', [
    models.ABCConfig,
    models.DeltaNetConfig,
    models.GatedDeltaProductConfig,
    models.GLAConfig,
    models.GSAConfig,
    models.GSA2Config,
    models.HGRNConfig,
    models.HGRN2Config,
    models.LightNetConfig,
    models.LinearAttentionConfig,
    models.MesaNetConfig,
    models.MLAConfig,
    models.MoBAConfig,
    models.NSAConfig,
    models.RavenConfig,
    models.RetNetConfig,
], ids=lambda cls: cls.model_type)
@pytest.mark.parametrize('block_size', [None, 2])
def test_initialization(config_class, block_size, make_model):
    if config_class is models.MLAConfig and find_spec_cached('flash_attn') is None:
        pytest.skip('MLA initialization requires flash-attn.')
    torch.manual_seed(42)
    kwargs = {'expand_ratio': 16} if config_class is models.HGRN2Config else {}
    if config_class is models.GLAConfig:
        kwargs['residual_type'] = 'standard' if block_size is None else 'attnres'
    model = make_model(
        config_class,
        num_heads=4,
        head_dim=16,
        num_hidden_layers=2,
        pad_token_id=0,
        fuse_swiglu=False,
        attnres_block_size=block_size,
        **kwargs,
    )
    assert model.get_input_embeddings().weight[0].count_nonzero() == model.config.hidden_size
    assert all(torch.isfinite(parameter).all() for parameter in model.parameters())
    queries = {module.query for module in model.modules() if isinstance(module, AttentionResidual)}
    if config_class is models.GLAConfig:
        residuals = [module for module in model.modules() if isinstance(module, BaseResidual)]
        assert len(residuals) == 2 * model.config.num_hidden_layers + 1
        assert len(queries) == (len(residuals) if block_size is not None else 0)
    for query in queries:
        assert query.weight.count_nonzero() == 0
    for module in model.modules():
        if isinstance(module, (nn.Linear, nn.Conv1d)):
            if getattr(module, '_is_attnres_proj', False):
                assert module.weight.count_nonzero() == 0
            else:
                assert module.weight.count_nonzero() > 0
            if module.bias is not None:
                assert module.bias.count_nonzero() == 0
        elif isinstance(module, nn.RMSNorm):
            torch.testing.assert_close(module.weight, torch.ones_like(module.weight), rtol=0, atol=0)
    layer = model.model.layers[0]
    for module, weight in [(layer.attn, layer.attn.o_proj.weight), (layer.mlp, layer.mlp.down_proj.weight)]:
        for strategy in ['rescale', 'zero']:
            torch.manual_seed(42)
            model._init_weights(module, prenorm_residual_strategy=strategy)
            expected = weight.detach().clone()
            torch.manual_seed(42)
            model._init_weights(module, prenorm_residual_strategy=strategy)
            torch.testing.assert_close(weight, expected, rtol=0, atol=0)
            assert bool(expected.count_nonzero()) == (strategy == 'rescale')
        with pytest.raises(ValueError, match='Invalid prenorm_residual_strategy'):
            model._init_weights(module, prenorm_residual_strategy='invalid')


@pytest.mark.parametrize(('residual_type', 'overrides'), [
    pytest.param('standard', {'fuse_norm': False}, id='standard'),
    pytest.param('attnres', {}, id='attnres'),
])
def test_gla_residual_from_config_overrides(residual_type, overrides):
    config = models.GLAConfig(hidden_size=64, norm_eps=1e-5, fuse_norm=True, residual_type=residual_type)
    residual = BaseResidual.from_config(config, sublayer_idx=3, num_sublayers=2, norm_eps=2e-5, **overrides)
    assert (residual.sublayer_idx, residual.num_sublayers) == (3, 2)
    assert residual.norm.eps == 2e-5
    assert isinstance(residual.norm, nn.RMSNorm)


def test_registered_residual_requires_from_config(monkeypatch):
    class ResidualWithoutFactory(BaseResidual):
        pass

    monkeypatch.setitem(BaseResidual._registry, 'custom', ResidualWithoutFactory)
    config = models.GLAConfig(residual_type='custom')
    with pytest.raises(NotImplementedError, match=r'ResidualWithoutFactory must implement from_config\(\)'):
        BaseResidual.from_config(config, sublayer_idx=0, num_sublayers=2)


@pytest.mark.parametrize(('residual_type', 'attnres_block_size', 'residual_class', 'expected_block_size'), [
    pytest.param('attnres', None, AttentionResidual, 1, id='full-attnres-default'),
    pytest.param('standard', 4, StandardResidual, None, id='explicit-standard'),
])
def test_gla_residual_selection(residual_type, attnres_block_size, residual_class, expected_block_size, make_model):
    model = make_model(
        models.GLAConfig,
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


def test_gla_rejects_unknown_residual_type():
    config = models.GLAConfig(hidden_size=64, num_hidden_layers=0, vocab_size=64, residual_type='attnress')
    with pytest.raises(ValueError, match='Unknown residual type: attnress'):
        AutoModelForCausalLM.from_config(config)


@pytest.mark.parametrize(('attnres_block_size', 'residual_type'), [(None, 'standard'), (4, 'attnres')])
def test_gla_loads_legacy_residual_config(attnres_block_size, residual_type, tmp_path):
    (tmp_path / 'config.json').write_text(json.dumps({'model_type': 'gla', 'attnres_block_size': attnres_block_size}))
    config = AutoConfig.from_pretrained(tmp_path, local_files_only=True)
    assert isinstance(config, models.GLAConfig)
    assert config.residual_type == residual_type
    assert config.attnres_block_size == attnres_block_size


@pytest.mark.parametrize(('model_class', 'block_size', 'fuse_norm', 'save_original_format'), [
    pytest.param(GLAModel, None, True, True, id='standard-fused'),
    pytest.param(GLAForCausalLM, None, False, False, id='standard-unfused-lm'),
    pytest.param(GLAForCausalLM, 1, True, True, id='full-attnres-lm'),
    pytest.param(GLAModel, 4, False, False, id='block-attnres'),
    pytest.param(GLAModel, None, False, None, id='standard-default'),
    pytest.param(GLAForCausalLM, 4, False, None, id='block-attnres-default-lm'),
])
def test_gla_checkpoint(model_class, block_size, fuse_norm, save_original_format, tmp_path):
    """Load legacy weights through both PyTorch and Transformers, then preserve the requested save format."""
    torch.manual_seed(42)
    config = models.GLAConfig(
        hidden_size=64,
        num_heads=2,
        num_hidden_layers=2,
        intermediate_size=128,
        vocab_size=64,
        fuse_norm=fuse_norm,
        attnres_block_size=block_size,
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
    assert restored.config.attnres_block_size == block_size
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
    reloaded, info = model_class.from_pretrained(resaved_path, output_loading_info=True)
    assert not info['missing_keys'] and not info['unexpected_keys'] and not info['mismatched_keys']
    reloaded.load_state_dict(reloaded.state_dict(), strict=True)
    for name, value in reloaded.state_dict().items():
        torch.testing.assert_close(value, state[name], rtol=0, atol=0)


def test_residual_key_mapping_registration():
    """Register subclass mappings automatically and preserve them across inheritance and repeated registration."""
    class CustomConfig(models.GLAConfig):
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


def test_gla_key_mapping(make_model, tmp_path):
    torch.manual_seed(42)
    model = make_model(models.GLAConfig, num_hidden_layers=1)
    state = model.state_dict()
    state['model.layers.0.attn_norm.weight'] = state.pop('model.layers.0.attn.q_proj.weight')
    model.config.save_pretrained(tmp_path)
    save_file(state, tmp_path / 'model.safetensors', metadata={'format': 'pt'})
    restored, info = GLAForCausalLM.from_pretrained(
        tmp_path,
        key_mapping={r'layers\.0\.attn_norm\.weight': 'layers.0.attn.q_proj.weight'},
        output_loading_info=True,
    )
    assert not info['missing_keys'] and not info['unexpected_keys'] and not info['mismatched_keys']
    for name, value in restored.state_dict().items():
        torch.testing.assert_close(value, model.state_dict()[name], rtol=0, atol=0)
