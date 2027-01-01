# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch

from fla.models import ParaTTTConfig, ParaTTTForCausalLM
from fla.utils import assert_close, device

from .utils import check_forward, check_generate, check_generation, create_model_and_config


@torch.no_grad()
def randomize_memory(model):
    """Move the slow weights of every memory away from their init values (zero readout, zero bias, unit gain)."""
    for layer in model.model.layers:
        layer.attn.b1.normal_(std=0.1)
        layer.attn.log_gain.normal_(std=0.2)
        if layer.attn.W2 is not None:
            layer.attn.W2.normal_(std=0.1)
        if layer.attn.swa_window_size is not None and layer.attn.swa_norm:
            for norm in (layer.attn.swa_q_norm, layer.attn.swa_k_norm, layer.attn.swa_v_norm):
                norm.weight.normal_(mean=2.0, std=0.3)


@pytest.mark.parametrize(
    ['L', 'B', 'T', 'H', 'D', 'use_l2warp', 'num_iters', 'readout', 'swa_window_size', 'swa_norm', 'dtype', 'varlen'],
    [
        pytest.param(
            *test,
            id="L{}-B{}-T{}-H{}-D{}-l2{}-N{}-{}-swa{}-norm{}-{}-{}".format(
                *test[:-1], 'varlen' if test[-1] else 'dense',
            ),
        )
        for test in [
            (4, 4, 1024, 4, 64, True, 2, 'centered', None, False, torch.bfloat16, False),
            (4, 4, 1024, 4, 64, True, 2, 'centered', None, False, torch.bfloat16, True),
            (4, 4, 1024, 4, 64, False, 2, 'centered', None, False, torch.bfloat16, False),
            (4, 4, 1024, 4, 64, False, 2, 'centered', None, False, torch.bfloat16, True),
            (4, 4, 1024, 4, 64, False, 0, 'centered', None, False, torch.bfloat16, False),
            (4, 4, 1024, 4, 64, False, 0, 'centered', None, False, torch.bfloat16, True),
            (4, 4, 1024, 4, 64, False, 3, 'uncentered', None, False, torch.bfloat16, False),
            (4, 4, 1024, 4, 64, False, 1, 'zero', None, False, torch.bfloat16, True),
            (4, 4, 1024, 4, 64, False, 2, 'centered', 300, False, torch.bfloat16, False),
            (4, 4, 1024, 4, 64, False, 2, 'centered', 300, True, torch.bfloat16, True),
        ]
    ],
)
def test_modeling(
    L: int,
    B: int,
    T: int,
    H: int,
    D: int,
    use_l2warp: bool,
    num_iters: int,
    readout: str,
    swa_window_size: int,
    swa_norm: bool,
    dtype: torch.dtype,
    varlen: bool,
):
    check_forward(
        L,
        B,
        T,
        H,
        D,
        ParaTTTConfig,
        use_l2warp=use_l2warp,
        dtype=dtype,
        varlen=varlen,
        head_dim=D,
        num_iters=num_iters,
        readout=readout,
        swa_window_size=swa_window_size,
        swa_norm=swa_norm,
    )


@pytest.mark.parametrize(
    ['L', 'B', 'T', 'H', 'D', 'readout', 'swa_window_size', 'swa_norm', 'dtype'],
    [
        pytest.param(*test, id="L{}-B{}-T{}-H{}-D{}-{}-swa{}-norm{}-{}".format(*test))
        for test in [
            (2, 3, 64, 2, 64, 'centered', None, False, torch.float32),
            (2, 3, 48, 2, 32, 'uncentered', None, False, torch.float32),
            (2, 3, 48, 2, 32, 'zero', None, False, torch.float32),
            # windows that end inside the prompt, inside the decoded tokens and beyond the sequence
            (2, 3, 64, 2, 64, 'centered', 8, False, torch.float32),
            (2, 3, 64, 2, 64, 'centered', 24, True, torch.float32),
            (2, 3, 64, 2, 64, 'centered', 100, True, torch.float32),
        ]
    ],
)
def test_generation(
    L: int,
    B: int,
    T: int,
    H: int,
    D: int,
    readout: str,
    swa_window_size: int,
    swa_norm: bool,
    dtype: torch.dtype,
):
    # a full forward pass refines a finite number of times, while cached decoding follows the exact recurrence;
    # they agree at the fixed point, which T undamped iterations reach
    torch.manual_seed(42)
    model, config = create_model_and_config(
        config_class=ParaTTTConfig,
        L=L,
        H=H,
        D=D,
        dtype=dtype,
        head_dim=D,
        num_iters=T,
        damping=1.0,
        readout=readout,
        swa_window_size=swa_window_size,
        swa_norm=swa_norm,
    )
    randomize_memory(model)
    check_generation(L, B, T, H, D, ParaTTTConfig, dtype, model=model, config=config, tol=0.01)


@pytest.mark.parametrize(
    ['L', 'B', 'T', 'H', 'D', 'dtype'],
    [
        pytest.param(*test, id="L{}-B{}-T{}-H{}-D{}-{}".format(*test))
        for test in [
            (2, 2, 100, 2, 64, torch.bfloat16),
        ]
    ],
)
def test_generate(L: int, B: int, T: int, H: int, D: int, dtype: torch.dtype):
    check_generate(L, B, T, H, D, ParaTTTConfig, dtype)


@torch.no_grad()
@pytest.mark.parametrize('swa_window_size', [None, 20], ids=['memory', 'swa20'])
def test_cached_continuation(swa_window_size: int):
    # tokens that continue a cache follow the exact recurrence whether they arrive one at a time or together
    torch.manual_seed(42)
    L, B, T, H, D = 2, 2, 80, 2, 64
    model, config = create_model_and_config(
        config_class=ParaTTTConfig,
        L=L,
        H=H,
        D=D,
        dtype=torch.float32,
        head_dim=D,
        swa_window_size=swa_window_size,
        swa_norm=True,
    )
    randomize_memory(model)
    model.eval()
    input_ids = torch.randint(low=0, high=config.vocab_size, size=(B, T), device=device)

    out = model(input_ids=input_ids[:, :50], use_cache=True)
    stepwise, past_key_values = [], out.past_key_values
    for t in range(50, T):
        out = model(input_ids=input_ids[:, t:t + 1], use_cache=True, past_key_values=past_key_values)
        stepwise.append(out.logits)
        past_key_values = out.past_key_values

    out = model(input_ids=input_ids[:, :50], use_cache=True)
    together = model(input_ids=input_ids[:, 50:], use_cache=True, past_key_values=out.past_key_values).logits
    assert_close('logits', torch.cat(stepwise, 1), together, 1e-4)


@torch.no_grad()
@pytest.mark.parametrize('swa_window_size', [None, 20], ids=['memory', 'swa20'])
def test_generate_padded(swa_window_size: int):
    # prompts of different lengths generate the same tokens in a left-padded batch as on their own
    torch.manual_seed(42)
    L, T, H, D, num_new_tokens = 2, 40, 2, 64, 12
    model, config = create_model_and_config(
        config_class=ParaTTTConfig,
        L=L,
        H=H,
        D=D,
        dtype=torch.float32,
        head_dim=D,
        swa_window_size=swa_window_size,
        swa_norm=True,
    )
    randomize_memory(model)
    model.eval()
    lengths = [T, 7, 29]
    input_ids = torch.randint(low=3, high=config.vocab_size, size=(len(lengths), T), device=device)
    attention_mask = torch.arange(T, device=device) >= T - torch.tensor(lengths, device=device)[:, None]
    generated = model.generate(
        input_ids,
        attention_mask=attention_mask,
        max_new_tokens=num_new_tokens,
        do_sample=False,
        pad_token_id=0,
    )[:, T:]
    for i, length in enumerate(lengths):
        alone = model.generate(
            input_ids[i:i + 1, T - length:],
            max_new_tokens=num_new_tokens,
            do_sample=False,
            pad_token_id=0,
        )[:, length:]
        assert torch.equal(generated[i:i + 1], alone), f"{generated[i].tolist()} != {alone[0].tolist()}"


@torch.no_grad()
@pytest.mark.parametrize('swa_window_size', [None, 20], ids=['memory', 'swa20'])
def test_save_and_load(tmp_path, swa_window_size: int):
    torch.manual_seed(42)
    model, config = create_model_and_config(
        config_class=ParaTTTConfig,
        L=2,
        H=2,
        D=64,
        dtype=torch.float32,
        head_dim=64,
        swa_window_size=swa_window_size,
        swa_norm=True,
    )
    # the readout, the bias and the gain start at constants; move them so that a re-initialization would show
    randomize_memory(model)
    model.eval()
    input_ids = torch.randint(low=0, high=config.vocab_size, size=(2, 100), device=device)
    ref = model(input_ids=input_ids).logits

    model.save_pretrained(tmp_path)
    loaded = ParaTTTForCausalLM.from_pretrained(tmp_path).to(device).eval()
    for (name, p), (_, p_loaded) in zip(model.named_parameters(), loaded.named_parameters()):
        assert torch.equal(p, p_loaded), name
    assert_close('logits', ref, loaded(input_ids=input_ids).logits, 1e-4)


@torch.no_grad()
def test_load_missing_memory_parameter(tmp_path):
    # a memory parameter that a checkpoint lacks is initialized, and those it has are kept
    torch.manual_seed(42)
    model, _ = create_model_and_config(
        config_class=ParaTTTConfig,
        L=1,
        H=2,
        D=64,
        dtype=torch.float32,
        head_dim=64,
        readout='zero',
    )
    randomize_memory(model)
    model.save_pretrained(tmp_path)
    loaded = ParaTTTForCausalLM.from_pretrained(tmp_path, readout='centered').to(device)
    layer, loaded_layer = model.model.layers[0].attn, loaded.model.layers[0].attn
    assert torch.count_nonzero(loaded_layer.W2) == 0
    for name in ('W1', 'b1', 'log_gain', 'A_log', 'dt_bias'):
        assert torch.equal(getattr(layer, name), getattr(loaded_layer, name)), name


def test_config_reaches_layer():
    options = dict(
        num_iters=3,
        damping=0.5,
        readout='uncentered',
        poisson_iters=True,
        poisson_iters_mean=1.5,
        poisson_iters_max=4,
        memory_dim=48,
        hidden_grad_damping=1e-3,
        swa_window_size=16,
        swa_norm=True,
        swa_rope_theta=100.0,
    )
    config = ParaTTTConfig(hidden_size=64, head_dim=32, num_heads=2, num_hidden_layers=1, vocab_size=32, **options)
    layer = ParaTTTForCausalLM(config).model.layers[0].attn
    for name, value in options.items():
        assert getattr(layer, name) == value, name


def test_poisson_iters():
    # training samples the number of iterations within [1, poisson_iters_max]; evaluation uses num_iters
    torch.manual_seed(42)
    model, _ = create_model_and_config(
        config_class=ParaTTTConfig,
        L=1,
        H=2,
        D=64,
        dtype=torch.float32,
        head_dim=64,
        poisson_iters=True,
        poisson_iters_mean=2.0,
        poisson_iters_max=3,
    )
    layer = model.model.layers[0].attn
    layer.train()
    samples = {layer._sample_num_iters() for _ in range(200)}
    assert samples == {1, 2, 3}
    layer.eval()
    assert {layer._sample_num_iters() for _ in range(10)} == {layer.num_iters}


def test_poisson_iters_gradient_checkpointing():
    # a block that runs again for the backward pass uses the count of its forward pass,
    # also when checkpointing does not restore the state of the random generator
    torch.manual_seed(42)
    model, config = create_model_and_config(
        config_class=ParaTTTConfig,
        L=2,
        H=2,
        D=64,
        dtype=torch.float32,
        head_dim=64,
        poisson_iters=True,
        poisson_iters_mean=2.0,
        poisson_iters_max=5,
    )
    randomize_memory(model)
    model.train()
    input_ids = torch.randint(low=0, high=config.vocab_size, size=(2, 64), device=device)

    def loss_and_grads(seed: int):
        # the seed fixes the counts of the forward pass
        torch.manual_seed(seed)
        model.zero_grad()
        loss = model(input_ids=input_ids, labels=input_ids).loss
        loss.backward()
        return loss.detach(), {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}

    refs = [loss_and_grads(seed) for seed in range(4)]
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(use_reentrant=False, preserve_rng_state=False))
    for seed, (ref_loss, ref_grads) in enumerate(refs):
        loss, grads = loss_and_grads(seed)
        assert_close(f'loss (seed {seed})', ref_loss, loss, 1e-5)
        assert grads.keys() == ref_grads.keys()
        for name, grad in grads.items():
            assert_close(f'{name} (seed {seed})', ref_grads[name], grad, 1e-5)


@pytest.mark.parametrize(
    ['overrides', 'num_params'],
    [
        pytest.param(
            dict(hidden_size=1024, num_hidden_layers=24, num_heads=8, head_dim=128, memory_dim=128),
            348_303_936,
            id='340M',
        ),
        pytest.param(
            dict(hidden_size=2048, num_hidden_layers=24, num_heads=16, head_dim=128, memory_dim=128),
            1_314_347_136,
            id='1.3B',
        ),
        pytest.param(
            dict(
                hidden_size=2048,
                num_hidden_layers=24,
                num_heads=16,
                head_dim=128,
                memory_dim=128,
                poisson_iters=True,
                poisson_iters_mean=2.0,
                poisson_iters_max=5,
            ),
            1_314_347_136,
            id='1.3B-poisson',
        ),
        pytest.param(
            dict(
                hidden_size=1024,
                num_hidden_layers=24,
                num_heads=8,
                head_dim=128,
                memory_dim=128,
                swa_window_size=2048,
                swa_norm=False,
            ),
            348_303_936,
            id='340M-swa2048',
        ),
        pytest.param(
            dict(
                hidden_size=1024,
                num_hidden_layers=24,
                num_heads=8,
                head_dim=128,
                memory_dim=128,
                swa_window_size=2048,
                swa_norm=True,
            ),
            348_313_152,
            id='340M-swa2048-norm',
        ),
    ],
)
def test_configs(overrides: dict, num_params: int):
    config = ParaTTTConfig(
        expand_v=1.0,
        num_iters=2,
        damping=0.8,
        readout='centered',
        hidden_grad_damping=2e-4,
        use_short_conv=True,
        conv_size=4,
        hidden_ratio=4,
        hidden_act='swish',
        norm_eps=1e-6,
        initializer_range=0.02,
        tie_word_embeddings=True,
        fuse_norm=True,
        fuse_swiglu=True,
        fuse_cross_entropy=True,
        max_position_embeddings=2048,
        vocab_size=32000,
        bos_token_id=1,
        eos_token_id=2,
        **overrides,
    )
    with torch.device('meta'):
        model = ParaTTTForCausalLM(config)
    assert sum(p.numel() for p in model.parameters()) == num_params
