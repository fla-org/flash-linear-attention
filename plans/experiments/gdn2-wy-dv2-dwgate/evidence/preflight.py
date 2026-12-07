from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from unittest.mock import patch

import torch

import fla.ops.gdn2.chunk_bwd_wy as candidate
from fla.ops.gdn2 import chunk_gdn2

ROOT = Path(__file__).resolve().parents[4]
BASE = ROOT.with_name(ROOT.name + '-baseline')
BASE_FILE = BASE / 'fla/ops/gdn2/chunk_bwd_wy.py'

spec = importlib.util.spec_from_file_location('gdn2_wy_baseline', BASE_FILE)
baseline = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = baseline
assert spec.loader is not None
spec.loader.exec_module(baseline)

assert Path(candidate.__file__).resolve() == ROOT / 'fla/ops/gdn2/chunk_bwd_wy.py'


class ForcedKernel:
    def __init__(self, kernel, config):
        self.kernel = kernel.fn.fn
        self.config = config

    def __getitem__(self, grid):
        def launch(**kwargs):
            return self.kernel[grid](
                **kwargs,
                BK=self.config[0],
                BV=self.config[1],
                num_warps=self.config[2],
                num_stages=self.config[3],
                IS_VARLEN=kwargs['cu_seqlens'] is not None,
            )
        return launch


def make_case(name):
    torch.manual_seed(1234)
    dtype = torch.float16 if 'fp16' in name else torch.bfloat16
    if name.startswith('aligned'):
        B, T, H, K, V = 1, 64, 2, 64, 64
        cu = None
    elif name.startswith('tail'):
        B, T, H, K, V = 1, 65, 2, 96, 112
        cu = None
    elif name.startswith('state-v-first'):
        B, T, H, K, V = 1, 128, 2, 256, 256
        cu = None
    elif name.startswith('varlen'):
        B, T, H, K, V = 1, 96, 2, 96, 112
        cu = torch.tensor([0, 15, 65, 96], device='cuda', dtype=torch.long)
    else:
        raise ValueError(name)

    q = torch.randn(B, T, H, K, device='cuda', dtype=dtype)
    k = torch.randn_like(q)
    v = torch.randn(B, T, H, V, device='cuda', dtype=dtype)
    g = torch.randn_like(q).clamp(-5, 0)
    b = torch.rand_like(q)
    w = torch.rand_like(v)
    state_v_first = name.startswith('state-v-first')
    nstates = len(cu) - 1 if cu is not None else B
    h0 = torch.randn(nstates, H, K, V, device='cuda', dtype=torch.float32)
    if state_v_first:
        h0 = h0.transpose(-1, -2).contiguous()
    return {
        'q': q,
        'k': k,
        'v': v,
        'g': g,
        'b': b,
        'w': w,
        'initial_state': h0,
        'output_final_state': True,
        'use_qk_l2norm_in_kernel': True,
        'cu_seqlens': cu,
        'cu_seqlens_cpu': cu.cpu() if cu is not None else None,
        'state_v_first': state_v_first,
    }


def run_case(values, kernel):
    tensors = {}
    for key in ('q', 'k', 'v', 'g', 'b', 'w', 'initial_state'):
        value = values[key]
        tensors[key] = value.detach().clone().requires_grad_(True)
    args = {**values, **tensors}
    output, state = chunk_gdn2(**args)
    loss = output.float().sum() + state.float().sum()
    grads = torch.autograd.grad(loss, tuple(tensors.values()))
    return (output.detach(), state.detach(), *[x.detach() for x in grads])


def compare(name, config):
    values = make_case(name)
    base_kernel = ForcedKernel(baseline.chunk_gdn2_bwd_kernel_wy_dqkg, config)
    candidate_kernel = ForcedKernel(candidate.chunk_gdn2_bwd_kernel_wy_dqkg, config)
    with patch.object(candidate, 'chunk_gdn2_bwd_kernel_wy_dqkg', base_kernel):
        expected = run_case(values, base_kernel)
    with patch.object(candidate, 'chunk_gdn2_bwd_kernel_wy_dqkg', candidate_kernel):
        actual = run_case(values, candidate_kernel)
    errors = [float((x - y).abs().max()) for x, y in zip(expected, actual, strict=True)]
    finite = all(bool(torch.isfinite(x).all()) for x in actual)
    return {'case': name, 'config': config, 'max_abs': errors, 'finite': finite}


if __name__ == '__main__':
    cases = ['aligned-bf16', 'tail-fp16', 'state-v-first-bf16', 'varlen-fp16']
    configs = [(32, 32, 2, 2), (32, 64, 4, 3)]
    results = [compare(case, config) for case in cases for config in configs]
    print(json.dumps(results, indent=2))
    Path(Path(__file__).with_name('preflight.json')).write_text(json.dumps(results, indent=2) + '\n')
    assert all(row['finite'] and max(row['max_abs']) == 0.0 for row in results)
