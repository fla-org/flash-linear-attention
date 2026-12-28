# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import json
import os
import subprocess
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM

import fla  # noqa: F401
from fla.models.rwkv7 import RWKV7Config
from utils.convert_from_rwkv7 import convert


def _build_synthetic_rwkv7_checkpoint(path: Path) -> None:
    torch.manual_seed(42)
    cfg = RWKV7Config(
        vocab_size=64,
        hidden_size=64,
        hidden_ratio=2.0,
        intermediate_size=128,
        num_hidden_layers=1,
        value_dim=[64],
        decay_low_rank_dim=16,
        gate_low_rank_dim=16,
        a_low_rank_dim=16,
        v_low_rank_dim=32,
    )
    state_dict = AutoModelForCausalLM.from_config(cfg).to(dtype=torch.float32).state_dict()

    emb_head = {
        'model.embeddings.weight': 'emb.weight',
        'model.norm.weight': 'ln_out.weight',
        'model.norm.bias': 'ln_out.bias',
        'lm_head.weight': 'head.weight',
    }
    block_map = {
        'pre_norm': 'ln0',
        'attn_norm': 'ln1',
        'ffn_norm': 'ln2',
        'attn': 'att',
        'ffn': 'ffn',
    }
    proj_map = {
        'r_proj': 'receptance',
        'k_proj': 'key',
        'v_proj': 'value',
        'g_norm': 'ln_x',
        'o_proj': 'output',
    }
    lora_map = {
        'lora.0.weight': ('1', True),
        'lora.2.weight': ('2', True),
        'lora.2.bias': ('0', False),
    }

    src = {}
    for name, tensor in state_dict.items():
        if name in emb_head:
            src[emb_head[name]] = tensor.detach().clone()
            continue
        parts = name.split('.')
        assert parts[:2] == ['model', 'layers']
        layer = parts[2]
        sec = block_map[parts[3]]
        rest = '.'.join(parts[4:])
        if parts[3] == 'attn' and '_lora.' in rest:
            kind, tail = rest.split('_lora.', 1)
            suffix, transpose = lora_map[tail]
            key = f'blocks.{layer}.{sec}.{kind}{suffix}'
            val = tensor.detach().t().contiguous() if transpose else tensor.detach().clone()
            src[key] = val
        elif parts[3] == 'attn' and parts[4] in proj_map:
            parts[4] = proj_map[parts[4]]
            src[f'blocks.{layer}.{sec}.' + '.'.join(parts[4:])] = tensor.detach().clone()
        elif parts[3] == 'attn' and parts[4].startswith('x_'):
            src[f'blocks.{layer}.{sec}.{rest}'] = tensor.detach().squeeze().clone()
        else:
            src[f'blocks.{layer}.{sec}.{rest}'] = tensor.detach().clone()

    torch.save(src, path)


def _assert_matches_default_f32(default_dir: Path, candidate_dir: Path) -> None:
    with safe_open(str(default_dir / 'model.safetensors'), framework='pt') as ref_f, \
            safe_open(str(candidate_dir / 'model.safetensors'), framework='pt') as cand_f:
        ref_keys = set(ref_f.keys())
        cand_keys = set(cand_f.keys())
        assert cand_keys == ref_keys
        for key in sorted(ref_keys):
            assert cand_f.get_slice(key).get_dtype() == 'F32'
            assert torch.equal(cand_f.get_tensor(key), ref_f.get_tensor(key))

    cfg = json.loads((candidate_dir / 'config.json').read_text(encoding='utf-8'))
    dtype_val = cfg.get('dtype', cfg.get('torch_dtype'))
    assert dtype_val == 'float32', cfg


def test_convert_from_rwkv7_fp32_alias(tmp_path: Path) -> None:
    pth = tmp_path / 'rwkv7.pth'
    out_default = tmp_path / 'out_default'
    out_fp32 = tmp_path / 'out_fp32'
    out_cli = tmp_path / 'out_cli'
    _build_synthetic_rwkv7_checkpoint(pth)

    convert(str(pth), str(out_default))
    convert(str(pth), str(out_fp32), precision='fp32')
    _assert_matches_default_f32(out_default, out_fp32)

    repo_root = Path(__file__).resolve().parents[2]
    env = {**os.environ, 'PYTHONPATH': str(repo_root)}
    subprocess.run(
        [
            sys.executable,
            str(repo_root / 'utils' / 'convert_from_rwkv7.py'),
            '--rwkv7',
            str(pth),
            '--output',
            str(out_cli),
            '--precision',
            'fp32',
        ],
        check=True,
        env=env,
    )
    _assert_matches_default_f32(out_default, out_cli)
