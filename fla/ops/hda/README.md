# Hydrogenium Delta Attention 2.0

HDA pairs a normalized delta recurrence with a bounded associative memory. A stream
keeps one matrix per value head, 64 packed slots and two history words. Duplicate
keys can overwrite the value stored at a slot. The value in a slot is a sign
vector with one shared RMS magnitude. Retrieval is approximate.

## Operator API

```python
import torch
from fla.ops.hda import chunk_hda, fused_recurrent_hda

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device == "cuda" else torch.float32
q, k, v = [torch.randn(1, 97, h, 64, device=device, dtype=dtype) for h in (1, 1, 2)]
g = -0.008 * torch.rand(v.shape, device=device)
beta = torch.rand(v.shape[:-1], device=device)
xs = q, k, v, g, beta
with torch.no_grad():
    prefix, cache = chunk_hda(*(x[:, :-1] for x in xs), output_final_state=True)
    token, cache = fused_recurrent_hda(
        *(x[:, -1:] for x in xs), initial_state=cache, output_final_state=True
    )
assert token.shape == (1, 1, 2, 64)
```

All three functions, including `naive_recurrent_hda`, return `(output, state)`.
Set `output_final_state=True` to get an `HDAState`. The default second result
is `None`. A call leaves the input state unchanged.

- Supply finite Q/K shaped `[B,T,H,D]`, V and log decay `g` shaped `[B,T,HV,D]`
  and write strength `beta` shaped `[B,T,HV]`. D is 64 or 128. Each Q/K head
  serves HV/H consecutive value heads. Use an integer ratio. Q/K are normalized
  internally. Decay is clamped to [-104, 0] and strength to [0, 1].
- Q/K/V share a dtype (BF16, FP32 or FP64). Gate tensors may also be FP32.
  Output matches V. The final multiplier `scale` defaults to `D ** -0.5`.
- For packed inputs use B = 1 and a strictly increasing int32 or int64
  `cu_seqlens` vector from 0 to T on the input device. N is the number of
  sequences, otherwise N = B. Each sequence must contain at least one token.
  Validation reads offsets on the host. Packed calls require synchronization.
- The matrix has shape `[N,HV,D,D]`, in FP32 for BF16/FP32 inputs. The int32
  `tags` and `meta` have shapes `[N,HV,4+D//32,64]` and `[N,HV,2]`. Overhead
  beyond the matrix per sequence and value head is 1544 bytes at D64 and 2056
  at D128. FP64 uses a double matrix and one extra word per slot. Treat the
  metadata as opaque. Keep accumulation precision fixed across calls.

## Recurrence and dispatch

For normalized q and k, `prepare` computes the filtered log decay ℓ and the
erase/write coefficients c and w. Write A = diag(exp(ℓ)). The update is

```text
P = A S_previous
S = P + k (w v - c Pᵀ k)ᵀ
dense = Sᵀ q
```

An aligned retrieval with positive stored amplitude replaces the dense result
by `(dense + 7 * retrieved) / 8` before scaling. The discrete slot lookup,
replacement and stored payload are detached. Gradients flow through the
continuous gates, the matrix, the five inputs and the initial matrix.

- `naive_recurrent_hda` is a chronological PyTorch reference.
- `chunk_hda` supports first-order backward. On NVIDIA BF16, a Triton slot
  scan runs once. Dense and packed sequences use the same 32-token triangular
  solve. BF16 tensor-core products in the state scans and their adjoints
  accumulate in FP32. Boundary copies for the local VJP use BF16. The
  continuous solve also uses FP16, centered BF16 or TF32 products depending
  on the range and the stage. The recurrent matrices remain FP32.
  Backward keeps the routing decisions, stored payload and squared norms.
  It recomputes the solve and runs the forward and reverse state scans in
  independent thread blocks. It never divides by the write strength.
  Higher-order derivatives through this path are unsupported.
- For dense, initially empty calls without a returned cache, small grids
  can screen candidate signatures in bounded tiles of at most 2048 tokens.
  An integer sign dot excludes distances of 14 and above. Reads and strong
  writes still modify the slots on a miss. Tiles exchange 64 positions and
  LRU timestamps per value head. The pair comparisons are quadratic inside
  a fixed tile and linear in the number of tiles. No T by T matrix is saved.
  A single tile with at most 64 distinct active signatures and no ambiguous
  pairs can resolve each class in parallel. Other cases preserve LRU order.
- The portable chunk path uses 32-token triangular systems and FP64 prefix
  differences to resolve short intervals after a large decay. It processes
  packed segments separately.
- `fused_recurrent_hda` is inference-only. NVIDIA BF16/FP32 uses one Triton
  kernel. The other paths use the reference. For gradient tracking use
  `chunk_hda`. The discrete decisions can change near thresholds when
  arithmetic order or precision changes.

The operator tests cover CPU and NVIDIA CUDA. Context parallelism, packed CUDA
Graph replay, quantized caches and FP16 are outside this interface.

## Layer and generation

The full FLA package exports `fla.layers.HydrogeniumDeltaAttention`. It reuses
the parameter layout of `KimiDeltaAttention` with `expand_v=1` and standard
gating. Match head counts, dimensions, short convolution and bias options
before loading a state dict. Start a fresh `fla.models.cache_utils.Cache` for
HDA. During evaluation with gradients disabled, sequences of up to 64 tokens
use the recurrent path. Gradients always select the chunk path. A two-dimensional
padding mask may be supplied instead of explicit offsets.

```python
from fla import HydrogeniumDeltaAttention
from fla.models.cache_utils import Cache

layer = HydrogeniumDeltaAttention(hidden_size=128, num_heads=2, head_dim=64, layer_idx=0).eval()
with torch.no_grad():
    x = torch.randn(1, 80, 128)
    y, _, cache = layer(x[:, :-1], past_key_values=Cache(), use_cache=True)
    last, _, cache = layer(x[:, -1:], past_key_values=cache, use_cache=True)
```

## Attribution

HDA contributions © 2027 Vladislav Balashov (XRedMzK), available under the
[MIT license](../../../LICENSE) or [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
FLA components retain their original MIT license and copyright notices.
