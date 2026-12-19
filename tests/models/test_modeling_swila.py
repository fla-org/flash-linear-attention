# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from copy import deepcopy

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.distributed.tensor import DTensor, distribute_tensor

from fla.layers.swila import SwitchingLinearAttention
from fla.models import SwiLAConfig
from fla.utils import assert_close, device

from .utils import check_forward, check_generate, check_generation, create_model_and_config


@pytest.mark.skipif(device == 'cpu', reason='SwiLA kernels require an accelerator.')
@pytest.mark.parametrize('varlen', [False, True], ids=['dense', 'varlen'])
def test_modeling(varlen: bool):
    check_forward(
        L=2,
        B=2,
        T=1024,
        H=4,
        D=64,
        config_class=SwiLAConfig,
        use_l2warp=False,
        dtype=torch.bfloat16,
        varlen=varlen,
        vocab_size=256,
        mi_loss_weight=0.5,
    )


@pytest.mark.skipif(device == 'cpu', reason='SwiLA kernels require an accelerator.')
@pytest.mark.parametrize(
    ('L', 'B', 'T', 'H', 'D', 'use_short_conv', 'dtype', 'tol'),
    [
        pytest.param(1, 2, 32, 2, 16, False, torch.float32, 1e-5, id='fp32-no-conv'),
        pytest.param(1, 2, 32, 2, 16, True, torch.float32, 1e-5, id='fp32-short-conv'),
        pytest.param(2, 4, 2000, 8, 64, True, torch.float16, 2e-3, id='fp16-long-prefill'),
    ],
)
def test_generation(L: int, B: int, T: int, H: int, D: int, use_short_conv: bool, dtype: torch.dtype, tol: float):
    torch.manual_seed(42)
    model, config = create_model_and_config(
        config_class=SwiLAConfig,
        L=L,
        H=H,
        D=D,
        dtype=dtype,
        use_short_conv=use_short_conv,
        pi_proj_rank=16,
        b_proj_rank=8,
        vocab_size=64,
    )
    check_generation(L, B, T, H, D, SwiLAConfig, dtype, model=model, config=config, tol=tol)


@pytest.mark.skipif(device == 'cpu', reason='SwiLA kernels require an accelerator.')
def test_generate_prefill():
    check_generate(1, 2, 64, 2, 16, SwiLAConfig, torch.float32)


@pytest.mark.parametrize('use_short_conv', [False, True], ids=['no-conv', 'short-conv'])
def test_router_initialization(make_model, use_short_conv: bool):
    torch.manual_seed(42)
    # zero the generic projections to distinguish them from the custom initializers
    model = make_model(
        config_class=SwiLAConfig,
        use_short_conv=use_short_conv,
        pi_proj_rank=15,
        b_proj_rank=8,
        num_hidden_layers=1,
        initializer_range=0.0,
    )
    layer = model.model.layers[0].attn
    query = layer.pi_q_proj.out
    beta = layer.b_proj.up
    assert (query.in_features, beta.in_features) == (15, 8)
    assert torch.count_nonzero(layer.q_proj.weight) == 0
    assert all(torch.count_nonzero(p) == 0 for p in layer.g_proj.parameters())
    assert torch.all(layer.o_norm.weight == 1)
    assert torch.count_nonzero(layer.pi_q_proj.gate.weight) > 0
    assert torch.count_nonzero(layer.pi_q_proj.feat.weight) > 0
    assert query.weight.std().item() == pytest.approx(0.2 / query.in_features**0.5, rel=0.05)
    assert torch.count_nonzero(layer.b_proj.down.weight) == 0
    torch.testing.assert_close(beta.weight.norm(dim=-1), torch.ones(beta.out_features))
    torch.testing.assert_close(layer.pi_q_proj.state_dict(), layer.pi_k_proj.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(layer.pi_q_input_proj.weight, layer.pi_k_input_proj.weight, rtol=0, atol=0)
    assert all(param.requires_grad for param in layer.parameters())
    assert layer.init_state.shape == (1, 2, 16, 4, 16)
    assert torch.count_nonzero(layer.init_state) == 0

    if use_short_conv:
        assert torch.count_nonzero(layer.pi_q_input_proj.weight) == 0
        assert torch.count_nonzero(layer.pi_q_conv1d.weight) == 0
        assert torch.all(layer.pi_q_norm.weight == 1)
        assert torch.all(layer.pi_k_norm.weight == 1)
    else:
        assert torch.count_nonzero(layer.pi_q_input_proj.weight) > 0
        assert not any(isinstance(m, nn.Conv1d) for m in layer.modules())


def test_initialization(init_layout, make_model):
    torch.manual_seed(42)
    model = make_model(SwiLAConfig)
    with torch.device('meta'):
        layer = SwitchingLinearAttention(hidden_size=64, num_heads=2, use_short_conv=False)
    model._init_weights(layer)
    assert all(p.is_meta for p in layer.parameters())
    layer.to_empty(device='cpu')

    targets = [
        (layer, 'init_state'),
        (layer.pi_q_proj.out, 'weight'),
        (layer.pi_k_proj.out, 'weight'),
        (layer.b_proj.up, 'weight'),
    ]
    for module, name in targets:
        value = torch.full_like(getattr(module, name), float('nan'))
        if init_layout is not None:
            value = distribute_tensor(value, *init_layout)
        setattr(module, name, nn.Parameter(value))

    parameters = [getattr(module, name) for module, name in targets]
    model._init_weights(layer)
    values = []
    for (module, name), parameter in zip(targets, parameters, strict=True):
        assert getattr(module, name) is parameter
        if init_layout is not None:
            assert isinstance(parameter, DTensor)
            assert (parameter.device_mesh, parameter.placements) == init_layout
            parameter = parameter.to_local()
        assert torch.isfinite(parameter).all()
        values.append(parameter)
    state, query, key, beta = values
    assert state.count_nonzero() == 0
    assert query.count_nonzero() > 0
    torch.testing.assert_close(query, key, rtol=0, atol=0)
    torch.testing.assert_close(beta.norm(dim=-1), torch.ones(beta.shape[0]))


def test_beta_initialization(make_model):
    torch.manual_seed(42)
    model = make_model(SwiLAConfig, num_hidden_layers=1, hidden_size=256, b_proj_rank=16, initializer_range=0.03)
    beta = model.model.layers[0].attn.b_proj
    weight = beta.up.weight @ beta.down.weight
    assert weight.std().item() == pytest.approx(model.config.initializer_range, rel=0.05)


@pytest.mark.parametrize('use_gate', [False, True], ids=['no-gate', 'gate'])
@torch.no_grad()
def test_checkpoint_reload(make_model, tmp_path, use_gate: bool):
    torch.manual_seed(42)
    model = make_model(SwiLAConfig, num_hidden_layers=1, num_experts=1, use_short_conv=True, use_gate=use_gate)
    attn = model.model.layers[0].attn
    torch.testing.assert_close(attn.pi_q_input_proj.weight, attn.pi_k_input_proj.weight, rtol=0, atol=0)
    torch.testing.assert_close(attn.pi_q_conv1d.weight, attn.pi_k_conv1d.weight, rtol=0, atol=0)
    # simulate trained weights with distinct routers and a nonzero initial memory
    for i, param in enumerate(attn.parameters(), start=1):
        param.add_(i / 64)
        param._is_hf_initialized = True
    expected = deepcopy(attn.state_dict())
    model._init_weights(attn)
    torch.testing.assert_close(attn.state_dict(), expected, rtol=0, atol=0)

    model.save_pretrained(tmp_path)
    loaded = type(model).from_pretrained(tmp_path)
    layer = loaded.model.layers[0].attn
    assert loaded.config.use_gate is layer.use_gate is use_gate
    assert hasattr(layer, 'g_proj') is use_gate
    torch.testing.assert_close(layer.state_dict(), expected, rtol=0, atol=0)
    assert all(param.requires_grad for param in layer.parameters())


@pytest.mark.skipif(device == 'cpu', reason='SwiLA kernels require an accelerator.')
@pytest.mark.parametrize('use_gate', [False, True], ids=['no-gate', 'gate'])
def test_checkpointed_packed_loss(use_gate: bool):
    torch.manual_seed(42)
    model, _ = create_model_and_config(
        config_class=SwiLAConfig,
        L=2,
        H=2,
        D=16,
        dtype=torch.float32,
        pi_proj_rank=16,
        b_proj_rank=8,
        mi_loss_weight=0.5,
        vocab_size=64,
        fuse_cross_entropy=False,
        use_gate=use_gate,
    )
    model.train()
    input_ids = torch.tensor([[1, 7, 3, 1, 9, 2, 8]], device=device)
    cu_seqlens = torch.tensor([0, 3, 7, 7], device=device, dtype=torch.int32)
    labels = input_ids.clone()
    hidden_states = model.model.embeddings(input_ids)
    aux_losses = []
    for block in model.model.layers:
        hidden_states, _, _, aux_loss = block(hidden_states, cu_seqlens=cu_seqlens[:-1])
        assert aux_loss < 0
        aux_losses.append(aux_loss)
    ref_logits = model.lm_head(model.model.norm(hidden_states))
    ref_aux_loss = sum(aux_losses)

    # shift each document independently and average over valid target tokens
    valid_logits = torch.cat([doc[:-1] for doc in ref_logits[0].split([3, 4])])
    targets = torch.cat([doc[1:] for doc in input_ids[0].split([3, 4])])
    ref_ce = F.cross_entropy(valid_logits, targets)
    router = model.model.layers[0].attn.pi_q_input_proj.weight
    ref_ce_grad, = torch.autograd.grad(ref_ce, router, retain_graph=True)
    ref_loss = ref_ce + ref_aux_loss
    ref_grads = torch.autograd.grad(ref_loss, model.parameters())

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    with pytest.warns(UserWarning, match='output_attentions'):
        outputs = model(input_ids, labels=labels, output_attentions=True, cu_seqlens=cu_seqlens)
    assert torch.equal(labels, input_ids)
    assert outputs.attentions is None
    assert_close('logits', ref_logits, outputs.logits, 1e-5)
    assert_close('loss', ref_loss, outputs.loss, 1e-5)
    assert outputs.aux_loss.requires_grad
    assert_close('aux_loss', ref_aux_loss, outputs.aux_loss, 1e-5, err_atol=0)
    outputs.loss.backward()
    for (name, param), ref_grad in zip(model.named_parameters(), ref_grads, strict=True):
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
        assert_close(f'd{name}', ref_grad, param.grad, 5e-5, err_atol=0)

    # a data loader may already have masked the second document's first token
    labels[:, 3] = -100
    with torch.no_grad():
        values = model(input_ids, labels=labels, return_dict=False, cu_seqlens=cu_seqlens)
        torch.testing.assert_close(values, outputs.to_tuple(), rtol=1e-5, atol=0)
        unlabeled = model(input_ids, cu_seqlens=cu_seqlens)
        assert unlabeled.loss is None
        assert_close('aux_loss', ref_aux_loss, unlabeled.aux_loss, 1e-5, err_atol=0)

    for block in model.model.layers:
        block.attn.mi_loss_weight = 0.0
    outputs = model(input_ids, labels=labels, cu_seqlens=cu_seqlens)
    assert outputs.aux_loss is None
    assert_close('CE only', ref_ce, outputs.loss, 1e-5)
    ce_grad, = torch.autograd.grad(outputs.loss, router)
    assert_close('CE-only router gradient', ref_ce_grad, ce_grad, 5e-5, err_atol=0)


@pytest.mark.skipif(device == 'cpu', reason='SwiLA kernels require an accelerator.')
@pytest.mark.parametrize('use_short_conv', [False, True], ids=['no-conv', 'short-conv'])
@torch.no_grad()
def test_read_only_cache(use_short_conv: bool):
    torch.manual_seed(42)
    model, _ = create_model_and_config(SwiLAConfig, 1, 2, 16, torch.float32, vocab_size=64, use_short_conv=use_short_conv)
    model.eval()
    input_ids = torch.randint(0, 64, (2, 8), device=device)
    cache = model(input_ids[:, :4], use_cache=True).past_key_values
    for chunk in (input_ids[:, 4:5], input_ids[:, 5:]):
        seen = cache.get_seq_length()
        saved = deepcopy(cache[0])
        actual = model(chunk, past_key_values=cache, use_cache=False)
        assert actual.aux_loss is None
        assert actual.past_key_values is None
        assert cache.get_seq_length() == seen
        torch.testing.assert_close(cache[0], saved, rtol=0, atol=0)
        expected = model(chunk, past_key_values=cache, use_cache=True)
        assert cache.get_seq_length() == seen + chunk.shape[1]
        assert_close('logits', expected.logits, actual.logits, 1e-5)
