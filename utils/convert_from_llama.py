# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

# scripts for converting pretrained hf model weights to fla style
# calling the code to make conversions for mistralai/Mistral-7B-v0.1 would achieve the following results:
# |    Tasks     |Version|Filter|n-shot|  Metric  |Value |   |Stderr|
# |--------------|------:|------|-----:|----------|-----:|---|-----:|
# |arc_challenge |      1|none  |     0|acc       |0.5043|±  |0.0146|
# |              |       |none  |     0|acc_norm  |0.5392|±  |0.0146|
# |arc_easy      |      1|none  |     0|acc       |0.8081|±  |0.0081|
# |              |       |none  |     0|acc_norm  |0.7946|±  |0.0083|
# |boolq         |      2|none  |     0|acc       |0.8373|±  |0.0065|
# |copa          |      1|none  |     0|acc       |0.9300|±  |0.0256|
# |hellaswag     |      1|none  |     0|acc       |0.6127|±  |0.0049|
# |              |       |none  |     0|acc_norm  |0.8100|±  |0.0039|
# |lambada_openai|      1|none  |     0|perplexity|3.1810|±  |0.0583|
# |              |       |none  |     0|acc       |0.7563|±  |0.0060|
# |openbookqa    |      1|none  |     0|acc       |0.3260|±  |0.0210|
# |              |       |none  |     0|acc_norm  |0.4380|±  |0.0222|
# |piqa          |      1|none  |     0|acc       |0.8069|±  |0.0092|
# |              |       |none  |     0|acc_norm  |0.8215|±  |0.0089|
# |sciq          |      1|none  |     0|acc       |0.9580|±  |0.0063|
# |              |       |none  |     0|acc_norm  |0.9390|±  |0.0076|
# |winogrande    |      1|none  |     0|acc       |0.7395|±  |0.0123|


import argparse
import warnings

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

import fla  # noqa


def sizeof_fmt(num, suffix='B'):
    for unit in ('', 'Ki', 'Mi', 'Gi', 'Ti', 'Pi', 'Ei', 'Zi'):
        if abs(num) < 1024.0:
            return f'{num:.2f}{unit}{suffix}'
        num /= 1024.0
    return f'{num:.2f}Yi{suffix}'


@torch.no_grad()
def _copy_weights(llama, model, vocab_size: int) -> None:
    required_parameters = {'model.embeddings.weight': 'model.embed_tokens.weight'}
    optional_parameters = {}
    norm_modules = {'model.norm': 'model.norm'}

    for i in range(model.config.num_hidden_layers):
        layer = f'model.layers.{i}'
        for target, source in (
            ('attn_norm', 'input_layernorm'),
            ('attn.norm', 'input_layernorm'),
            ('mlp_norm', 'post_attention_layernorm'),
            ('mlp.norm', 'post_attention_layernorm'),
        ):
            norm_modules[f'{layer}.{target}'] = f'{layer}.{source}'

        for name in ('q_proj', 'k_proj', 'v_proj', 'o_proj'):
            required_parameters[f'{layer}.attn.{name}.weight'] = f'{layer}.self_attn.{name}.weight'
        for name in ('q_proj', 'k_proj', 'v_proj'):
            optional_parameters[f'{layer}.attn.{name}.bias'] = f'{layer}.self_attn.{name}.bias'
        for name in ('gate_proj', 'up_proj', 'down_proj'):
            key = f'{layer}.mlp.{name}.weight'
            required_parameters[key] = key

    if not model.config.tie_word_embeddings:
        required_parameters['lm_head.weight'] = 'lm_head.weight'
    for target, source in norm_modules.items():
        for name in ('weight', 'bias'):
            optional_parameters[f'{target}.{name}'] = f'{source}.{name}'

    parameters = required_parameters | optional_parameters
    renames = model._get_residual_key_renames(parameters)
    source_state = llama.state_dict()
    target_state = model.state_dict()
    for legacy_key, source_key in parameters.items():
        target_key = renames.get(legacy_key, legacy_key)
        if legacy_key in optional_parameters and (source_key not in source_state or target_key not in target_state):
            continue

        source = source_state[source_key]
        target = target_state[target_key]
        if legacy_key in ('model.embeddings.weight', 'lm_head.weight'):
            source = source[:vocab_size]
            target = target[:vocab_size]
        if source.shape != target.shape:
            raise ValueError(f'Cannot copy {source_key} to {target_key}: shape {source.shape} does not match {target.shape}')
        print(f'llama.{source_key} -> model.{target_key}')
        target.copy_(source)
        torch.testing.assert_close(target, source)

    for legacy_name, source_name in norm_modules.items():
        legacy_key = f'{legacy_name}.weight'
        target_name = renames.get(legacy_key, legacy_key).rpartition('.')[0]
        try:
            target_norm = model.get_submodule(target_name)
        except AttributeError:
            if legacy_key in renames or legacy_name == 'model.norm':
                raise
            continue
        target_norm.eps = llama.get_submodule(source_name).variance_epsilon


def convert(
    llama: str,
    config: str,
    output: str,
    precision: str = 'float32',
):
    AutoTokenizer.from_pretrained(llama).save_pretrained(output)
    llama = AutoModelForCausalLM.from_pretrained(llama, torch_dtype=precision)
    print(f"Loading Llama ...\n{llama}")

    config = AutoConfig.from_pretrained(config)
    config.torch_dtype = precision
    model = AutoModelForCausalLM.from_config(config)
    if precision in ['float16', 'fp16']:
        model = model.to(torch.float16)
    elif precision in ['bfloat16', 'bf16']:
        model = model.to(torch.bfloat16)
    num_parameters = model.num_parameters()
    print(f"Initializing the model from the config:\n{config}\n{model}")
    print(f"Number of parameters in total: {num_parameters} ({sizeof_fmt(num_parameters)})")

    print("Copying the weights from Llama to the model ...")
    vocab_size = llama.model.embed_tokens.weight.shape[0]
    if model.model.embeddings.weight.shape[0] != vocab_size:
        warnings.warn(f"Llama and the model have different embedding sizes "
                      f"({vocab_size} vs {model.model.embeddings.weight.shape[0]}), "
                      f"the model embeddings will be extended with randomly initialized values or truncated")
        vocab_size = min(model.model.embeddings.weight.shape[0], vocab_size)
    _copy_weights(llama, model, vocab_size)

    rope_theta = getattr(llama.config, 'rope_theta', None)
    if rope_theta is None:
        rope_theta = llama.config.rope_parameters['rope_theta']
    model.config.rope_theta = rope_theta

    print(f"Saving converted model to {output} ...\n{model}")
    model.save_pretrained(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default='mistralai/Mistral-7B-v0.1')
    parser.add_argument("--config", default='configs/transformer_7B.json')
    parser.add_argument("--output", default='converted/transformer-7B')
    parser.add_argument('--precision', type=str, default='float32')
    args = parser.parse_args()
    convert(args.model, args.config, args.output, precision=args.precision)
