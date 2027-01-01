# ParaTTT

Implementation of [*ParaTTT: Parallelizing Test-Time Training Layers with Deep Memories*](https://arxiv.org/abs/2610.38255).

ParaTTT is a recurrent token-mixing layer whose state is the weights of a small MLP. Every token decays the fast weights and takes one gradient step, in both layers of the MLP, on the loss `½‖f_W(k_t) − v_t‖²`; the layer output is `f_{W_t}(q_t)`. With a one-layer (linear) memory this is exactly Gated DeltaNet. The gradient step of token `t` depends on the weights left by all earlier tokens, so the recurrence is sequential; ParaTTT evaluates it by a small number of refinement iterations that are each parallel over the whole sequence, and the exact token-by-token recurrence is the fixed point of the iteration.

* [What is here](#what-is-here)
* [Usage](#usage)
* [Options](#options)
* [Sliding-window attention](#sliding-window-attention)
* [Training](#training)
* [Evaluation and decoding](#evaluation-and-decoding)
* [Implementation notes](#implementation-notes)
* [Tests](#tests)
* [Not included](#not-included)
* [Citation](#citation)

## What is here

| File                                               | Content                                                                                                                                                                                 |
| -------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`fla/layers/parattt.py`](../../layers/parattt.py) | `ParaTTT`, the layer: projections, short convolutions, gates, the slow weights of the memory, the optional sliding-window attention branch, caching                                     |
| [`fla/models/parattt/`](../../models/parattt)      | `ParaTTTConfig`, `ParaTTTModel`, `ParaTTTForCausalLM`                                                                                                                                   |
| [`naive.py`](naive.py)                             | Reference implementations in plain PyTorch: the exact recurrence (`naive_recurrent_parattt`, `recurrent_step_parattt`) and the iteration with sequential scans (`naive_picard_parattt`) |
| [`chunk.py`](chunk.py)                             | `chunk_parattt`, the fused chunkwise-parallel iteration (`ChunkParaTTTFunction`) used for training and prefill                                                                          |
| [`kernels.py`](kernels.py)                         | Specialized chunkwise Triton kernels: native shifted delta-rule scans, symmetric `kgrad` forward/backward, fused anchored-target WY recomputation, deferred shared-key WY backward, and split-K head weight gradients |
| [`fused_recurrent.py`](fused_recurrent.py)         | `fused_recurrent_step_parattt`, one token of the exact recurrence in one kernel launch, used for decoding                                                                               |
| [`delta_rule.py`](delta_rule.py)                   | Standalone gated delta rule (`chunk_shared_gated_delta_rule`) with shared key-side factorization and per-sequence gradient damping                                                      |
| [`kgrad.py`](kgrad.py)                             | `chunk_gated_delta_rule_kgrad`, the key gradient of the delta rule's per-token loss (the readout's feature gradient)                                                                    |
| [`epilogue.py`](epilogue.py)                       | The pointwise parts of an iteration as fused kernels: target of the hidden layer's delta rule, features of the MLP and the update of the estimate                                       |

Paper training configs (`configs/parattt_*.json`) live in the companion paper repository: <https://github.com/ntumm120/paraTTT>.

## Usage

The layer has the interface of the other `fla` layers:

```py
import torch
from fla.layers import ParaTTT

layer = ParaTTT(hidden_size=1024, num_heads=8, head_dim=128).cuda()
x = torch.randn(2, 4096, 1024).cuda()
with torch.autocast('cuda', dtype=torch.bfloat16):
    y, *_ = layer(x)
```

A language model is built from a config, as for any other `fla` model:

```py
from fla.models import ParaTTTConfig, ParaTTTForCausalLM

config = ParaTTTConfig(hidden_size=1024, num_hidden_layers=24, num_heads=8, head_dim=128)
model = ParaTTTForCausalLM(config).cuda()
```

`model.generate` works as usual: the prompt is processed by the iteration and every generated token by the exact recurrence.

## Options

| Paper                    | Argument                                                   | Default             | Meaning                                                                                                                                                                                            |
| ------------------------ | ---------------------------------------------------------- | ------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `N`                      | `num_iters`                                                | `2`                 | Number of refinement iterations. `0` freezes the hidden layer: the memory is a gated delta rule on the features of the slow MLP. Can be changed after training to evaluate a model at another `N`. |
| `λ`                      | `damping`                                                  | `0.8`               | Mixing factor of the damped update of the estimate.                                                                                                                                                |
| readout parameterization | `readout`                                                  | `'centered'`        | `'centered'`: learned initial readout, with its output on the features of the slow MLP subtracted. `'uncentered'`: learned initial readout. `'zero'`: zero-initialized readout.                    |
| Poisson `N`              | `poisson_iters`, `poisson_iters_mean`, `poisson_iters_max` | `False`, `2.0`, `5` | In training, draw `N` for every layer and forward pass from a Poisson distribution, redrawn while zero and capped at the maximum. Evaluation uses `num_iters`.                                     |
| hidden width             | `memory_dim`                                               | `head_dim`          | Width of the hidden layer of the memory.                                                                                                                                                           |
|                          | `hidden_grad_damping`                                      | `2e-4`              | Backward only, see [Implementation notes](#implementation-notes).                                                                                                                                  |
| sliding-window attention | `swa_window_size`                                          | `None`              | Window of the attention branch, see [Sliding-window attention](#sliding-window-attention). `None` disables the branch.                                                                             |
| "+ norm"                 | `swa_norm`                                                 | `False`             | RMS normalization of the queries, keys and values of the attention branch.                                                                                                                         |
|                          | `swa_rope_theta`                                           | `10000`             | Base of the rotary position embeddings of the attention branch.                                                                                                                                    |

The hidden layer's fast weights follow the delta rule of the paper's "practical design choices"; the linear-attention hidden update is not included.

## Sliding-window attention

With `swa_window_size`, the layer has a second branch: causal attention over the last `swa_window_size` tokens, the current one included, the same kind of branch as in LaCT. The branch has no projections of its own. It attends with the queries, keys and values of the memory, taken after the short convolutions and before the memory normalizes its keys, with rotary position embeddings, and its output is added to the normalized output of the memory before the output projection:

```
o = o_proj(o_norm(memory(q, k, v)) + attention(rope(q), rope(k), v))
```

`swa_norm` applies an RMS normalization with a learned gain per channel to the copies of the queries, keys and values that the attention reads. The short convolutions start with small weights, which leaves the unnormalized queries and keys small and the attention close to uniform over its window.

| Config                                                                                                              | Window | `swa_norm` |
| ------------------------------------------------------------------------------------------------------------------- | ------ | ---------- |
| [`parattt_340M_swa2048.json`](https://github.com/ntumm120/paraTTT/blob/main/configs/parattt_340M_swa2048.json)           | 2048   | no         |
| [`parattt_340M_swa2048_norm.json`](https://github.com/ntumm120/paraTTT/blob/main/configs/parattt_340M_swa2048_norm.json) | 2048   | yes        |

## Training

The models were trained with [🔥 `flame`](https://github.com/fla-org/flame) on SlimPajama (the 100B-token subset), sequence length 4096, 8 sequences per GPU on 8 GPUs with 2 accumulation steps (0.5M tokens per step), in bf16:

```sh
bash train.sh \
  --job.config_file flame/models/fla.toml \
  --job.dump_folder exp/parattt-340M \
  --model.config configs/parattt_340M.json \
  --model.tokenizer_path fla-hub/transformer-1.3B-100B \
  --optimizer.name AdamW \
  --optimizer.lr 4e-4 \
  --optimizer.eps 1e-8 \
  --optimizer.weight_decay 0.1 \
  --lr_scheduler.warmup_steps 1024 \
  --lr_scheduler.lr_min 0.1 \
  --lr_scheduler.decay_type cosine \
  --training.batch_size 8 \
  --training.seq_len 4096 \
  --training.context_len 4096 \
  --training.gradient_accumulation_steps 2 \
  --training.steps 30000 \
  --training.max_norm 1.0 \
  --training.skip_nan_inf \
  --training.dataset parquet \
  --training.data_dir data/slimpajama-100B \
  --training.dataset_split train \
  --training.seed 42
```

`--training.data_dir` points to a local copy of the dataset in parquet files. The models with sliding-window attention use the same command with their configs. The 1.3B model uses `configs/parattt_1.3B.json` and 190,000 steps; all 1.3B runs use `--optimizer.weight_decay 0.01`. `configs/parattt_1.3B_poisson.json` is the variant trained with a random number of iterations; the variant that ends training at `N = 5` continues the `N = 2` run from step 170,000 with `num_iters` set to `5`.

`A_log`, `dt_bias`, the gain of the memory (`log_gain`) and its slow readout (`W2`) carry the attribute `_no_weight_decay = True`, and these runs excluded them from weight decay. `flame` does not read the attribute, so reproducing the runs needs an optimizer whose parameter groups follow it.

Training back-propagates through all iterations and stores their activations, so memory grows with `num_iters`.

## Evaluation and decoding

Evaluation follows [`evals/`](../../../evals/README.md). To evaluate a checkpoint at a number of iterations other than the one it was trained with, set `num_iters` in its `config.json`.

A full forward pass refines `num_iters` times, while tokens that continue a cache follow the exact recurrence. The two agree only at the fixed point, so the logits of a prompt computed in one forward pass differ from those obtained by decoding the same tokens one by one, by an amount that depends on `num_iters`, the sequence length and the training recipe. Tokens that continue a cached state always follow the exact recurrence, and so does a single token without a cache when no gradients are tracked and it comes without padding or `cu_seqlens`. The recurrence has no backward pass, and padding inside a continuation is not supported (padded prompts are). With `use_cache=False`, a ParaTTT layer continues a cache without updating it.

The attention branch is the same function of the sequence in a forward pass and in cached decoding. Its cache holds the rotated keys and the values of the last `swa_window_size` tokens of every sequence.

## Implementation notes

**Shapes.** `B` batch, `T` tokens, `H` heads, `K` key dimension, `D` hidden width of the memory, `V` value dimension. The slow weights of a layer are `W1` `[H, D, K]`, `b1` `[H, D]`, `log_gain` `[H]` and `W2` `[H, D, V]`. The cached state of a layer is `(S, M_k, M_q)`: the fast readout `[B, H, D, V]` and two copies `[B, H, K, D]` of the fast hidden weights, read by keys and by queries. The copies coincide on the exact recurrence and differ after a prefill with a finite number of iterations.

**One iteration** is four steps per layer: the shifted delta-rule scan of the hidden layer (`delta_rule.py`), the features (`epilogue.py`), the key gradient of the readout (`kgrad.py`) and the backward pass through the hidden layer with the damped update (`epilogue.py`). The factorization of the hidden scan depends on the keys, the decay and the hidden learning rate, not on the estimate, and is computed once per forward pass.

**Delta-rule kernels.** The chunkwise scans, key gradient, and WY passes run on the specialized Triton kernels in `kernels.py` (with the KKT triangular solve shared with `fla.ops.gated_delta_rule`). Shifted reads, in which a token reads the state before its own write, are evaluated natively via strictly-causal intra-chunk masks without rolling tensors. The key gradient `-(S̄ + S₀) u` fuses the slow readout offset `S₀` into the read and exploits its symmetric quadratic form in the backward pass. Across all hidden scans in `ChunkParaTTTFunction`, the chunk-local gate cumsum and key-side WY factorization `(A_h, w_h)` are computed once in the forward pass and differentiated once in the backward pass.

**Gradients.** Training back-propagates through all iterations inside `ChunkParaTTTFunction` with fused pointwise epilogues (`epilogue.py`); the backward of `hidden_update` is second order and recomputes `h = silu(z)` from saved `z`. `hidden_grad_damping` divides the gradient with respect to the values written by the key-side hidden scans by `(1 + λ‖dv‖²/‖do‖²)^(1/2)`, per sequence, head and channel, where `do` is the gradient with respect to the reads of the scan. It bounds the gain of the backward pass through the scan and does not change the forward pass. Set it to `None` for the plain gradient.

**Learning rates.** The hidden learning rate is clamped to at most 1 where it is the write rate of the hidden scan, and the readout learning rate to at least `1e-4` where the feature gradient is divided by it.

**Attention branch.** Sequences without a cache use FLA's windowed attention kernel, `fla.ops.attn.parallel_attn`, whose time and memory are linear in the sequence length. Tokens that continue a cache attend over the cached window with FLA's decoding kernel, `fla.ops.attn.decoding.attn_decoding_one_step`. The cached tokens of a batch are aligned at the last token of every sequence and carry their positions, so sequences of different lengths continue at their own positions.

**Precision.** The decoding kernel computes in fp32 and keeps fp32 states regardless of the input dtype. The chunkwise kernels inherit the precision of FLA's delta-rule kernels.

## Tests

```sh
FLA_CI_ENV=0 pytest tests/ops/test_parattt.py tests/layers/test_parattt_layer.py tests/models/test_modeling_parattt.py
```

The operator tests check that

- the iteration reaches the exact recurrence: `T` undamped iterations reproduce it, for the reference implementation and for the chunkwise kernels, outputs and final states;
- `chunk_parattt` matches the reference implementation of the iteration: outputs, states and all gradients, for dense and variable-length inputs, and outputs and gradients in bf16;
- each kernel matches its reference (delta-rule scans and their gradient damping, key gradient, the pointwise kernels and their backward passes, the decoding step).

The layer tests check the layer against the exact recurrence and a masked softmax attention, through cached decoding and through a full forward pass at the fixed point, and that a left- or right-padded batch which is prefilled and then decoded matches its sequences processed alone and token by token, with the attention branch.

The model tests check forward and backward passes with dense and variable-length inputs, that prefill with a left-padded batch followed by cached decoding matches a full forward pass at the fixed point, `generate` with and without padding, saving and loading, loading a checkpoint that lacks a memory parameter, that the options above reach the layer from the config, and the shipped configs, with and without the attention branch.

The operator tests cover dense and variable-length inputs (`cu_seqlens`), all three readout modes (`'centered'`, `'uncentered'`, `'zero'`), asymmetric and non-power-of-two head dimensions (`K`, `D`, `V`), `hidden_grad_damping`, final-state gradients, `torch.no_grad()` fast paths, mixed precision (`bf16` autocast), and the fused decoding kernel (including the PyTorch fallback).

All 111 tests pass with `FLA_CI_ENV=0` on an AMD Instinct MI325X (PyTorch 2.11.0+rocm7.1, Triton 3.6.0), and the smoke subset passes via:

```sh
pytest -m smoke tests/ops/test_parattt.py
```

## Not included

The baselines of the paper that are not part of `fla` (TTT-MLP, LaCT), the linear-attention variant of the hidden update, and the synthetic state-tracking tasks.

## Citation

```bibtex
@article{loo2026parattt,
  title   = {ParaTTT: Parallelizing Test-Time Training Layers with Deep Memories},
  author  = {Loo, Noel and Tumma, Neehal and Rusch, T. Konstantin and Lechner, Mathias and Amini, Alexander and Rus, Daniela},
  journal = {arXiv preprint arXiv:2610.38255},
  year    = {2026}
}
```
