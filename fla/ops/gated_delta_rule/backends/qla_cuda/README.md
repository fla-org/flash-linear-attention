# Explicit CUDA gated delta-rule forward runner

This package contains CUDA C++ numerical kernels and C++ launch adapters for the explicit B300 BF16 forward interface. The generated sources compile using the public CUDA NVRTC API; public TVM FFI builds the host adapters and embeds the resulting device programs. The runtime does not require the tools used to produce the CUDA sources. No precompiled device programs are shipped.

```python
import torch

from fla.ops.gated_delta_rule.backends.qla_cuda import run

with torch.inference_mode():
    output, final_state = run(q, k, v, g, beta, scale, initial_state, cu_seqlens)
```

Inputs follow the explicit FLA forward contract: contiguous BF16 Q/K/V shaped `[1, T, H, 128]`, FP32 log gates and activated beta shaped `[1, T, Hv]`, FP32 K-first initial states shaped `[N, Hv, 128, 128]`, and int32 packed offsets on the same B300 SM103 device with 148 SMs. Buffers require 16-byte alignment. The nine head pairs and nineteen exact partitions in `workloads.json` beside this file are enforced. Gradient-requiring inputs under grad mode are rejected; this interface is inference-only.

Eagerly warm each configuration before CUDA graph capture. Immutable offset-whitelist constants are cached on the device; actual offset values are still checked on every call and replay. Initialize and invoke on one host thread and stream. Other architectures, backward, arbitrary shapes, concurrent serving and model memory headroom are not qualified.

Numerical qualification uses normalized BF16 Q/K, normal V and FP32 initial states, logsigmoid gates divided by 16 with 25% zero-decay heads, activated beta and `scale=128**-0.5`. BF16 staging, TF32-assisted inversion and conditional small-transition truncation are approximate. The recorded checks require finite outputs/states and relative L2 error no greater than 0.005 against the FP32 recurrent reference; they do not establish arbitrary-input or model-level accuracy.

## Build and validation

Use public PyTorch, CUDA Python bindings, Apache TVM FFI 0.1.16, Ninja and a C++ compiler, with a CUDA toolkit/driver that supports SM103a. Set the standard `CUDA_HOME` variable if toolkit discovery is unavailable. The first call compiles the selected CUDA sources and host adapters. Device compilation is cached per process, and host-build caches remain outside this package. Per-program and adapter SHA-256 digests are checked against `manifest.json` beside this file.

```bash
python -m pytest tests/ops/test_qla_cuda.py -q
FLA_CI_ENV=0 FLA_DISABLE_BACKEND_DISPATCH=0 FLA_FLASH_QLA=1 python benchmarks/benchmark_qla_cuda.py \
  --fla <fla-checkout> --baseline-ref <fla-commit> \
  --flashqla <flashqla-checkout> --flashqla-ref <flashqla-commit> \
  --baseline-deps <baseline-dependencies> --output results.json
```

The benchmark verifies every baseline invocation enters FLA's FlashQLABackend with `auto_cp=True`. Separate workers isolate the candidate's public TVM FFI 0.1.16 from FlashQLA's public TileLang 0.1.12 and TVM FFI 0.1.11. CUDA IPC shares exact inputs on the same physical GPU. All 171 configurations use packed offsets, including single-sequence calls. Both sides are checked against the FP32 recurrent reference; baseline relative errors remain diagnostic.

Timing uses cold L2 with a synchronized 512 MiB flush outside each measured span, CUPTI full GPU activity span and one complete call per CUDA graph. Five eager warmups and three dry-run replays precede each sample. Seven paired rounds alternate measurement order; medians determine speedup. All API GPU work, including offset checks, is included. Source compilation, input/reference generation, process coordination and CPU dispatch are excluded. Results describe steady-state GPU latency, not model throughput.

Install a CUDA PyTorch build and the optional dependencies with
`pip install -e '.[cuda,qla-cuda,test]'`. CUDA toolkit/NVRTC 13.2 or later,
public CUDA bindings and a C++17 host compiler are required. The numerical source
programs and adapters ship with the wheel and are built lazily.

This explicit experimental entry is not registered with FLA's default backend
dispatch. It does not replace training or general-purpose gated delta-rule APIs.
The recurrence and FP32 oracle are FLA's existing gated delta rule:

$$
S_t = e^{g_t} S_{t-1} + \beta_t k_t^T\left(v_t - k_t e^{g_t} S_{t-1}\right),
\qquad o_t = s q_t S_t.
$$

The recurrence is evaluated separately per value head and packed sequence;
each value head maps to its grouped query/key head. Initial state is K-first.
The algebraic chunk/context decomposition preserves this recurrence in exact
arithmetic. BF16/TF32 staging and transition truncation introduce numerical
approximations, so benchmark qualification is not a general accuracy guarantee.
The initial-state, gate and beta conventions match FLA FlashQLA.

See the accompanying pull request description for exact-revision validation and
performance evidence. The existing PTX proposal is
[FLA #1845](https://github.com/fla-org/flash-linear-attention/pull/1845);
this proposal instead provides CUDA numerical sources rebuilt with public tools.
