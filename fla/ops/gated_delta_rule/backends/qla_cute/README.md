# Experimental B300 CuTe DSL forward runner

This explicitly imported inference runner uses public NVIDIA CuTe DSL 4.8.0. It is not registered with FLA dispatch.

```python
from fla.ops.gated_delta_rule.backends.qla_cute import run

output, final_state = run(q, k, v, g, beta, scale, initial_state, cu_seqlens)
```

## Requirements and supported inputs

Install `nvidia-cutlass-dsl[cu13]==4.8.0`. The runner uses the publicly distributed `cutlass.experimental.primitives.nvvm_wrapper` helpers and requires CUDA Python bindings and a B300 SM103 GPU with 148 SMs. Warm every configuration eagerly before CUDA graph capture. Compiled specializations and dummy buffers remain cached for the lifetime of the process; unlimited-shape serving and model memory headroom are not qualified.

Inputs have a positive total token count, batch size one, BF16 Q/K/V and key/value dimension 128, FP32 precomputed log decays and activated beta, and optional FP32 K-first initial states. All tensors must be contiguous, 16-byte aligned and on one CUDA device; these metadata constraints are checked before launching. Packed sequence offsets are one-dimensional int32 tensors describing a consistent partition, including empty segments. An empty segment returns its initial state unchanged, or zero when no initial state is supplied. Omitted offsets select the dense single-sequence path; omitted initial states select zero initialization.

Numerical qualification uses normalized Q/K, `logsigmoid(randn)/16` decay with 25% zero-decay heads, sigmoid beta, standard-normal values and initial states, and scale `128**-0.5`. The implementation uses BF16 intermediates, Tensor Core recurrence and conditional transition truncation near `2**-34`. Truncation is an approximation; the measured relative-L2 bound is not a guarantee for arbitrary input magnitudes. Backward, concurrent serving, other architectures and multi-GPU context parallelism are unsupported.

## Validation and measurements

Run from the FLA checkout on an allocated B300:

```bash
FLA_CI_ENV=0 FLA_DISABLE_BACKEND_DISPATCH=1 python -m pytest tests/ops/test_qla_cute.py -q
FLA_CI_ENV=0 FLA_FLASH_QLA=1 FLA_DISABLE_BACKEND_DISPATCH=0 python -m benchmarks.ops.benchmark_qla_cute \
  --baseline-ref <fla-main-commit> --flashqla-ref <flashqla-commit> --output results.json
```

The FlashQLA baseline uses the FLA `chunk_gated_delta_rule` entry with `FLA_FLASH_QLA=1` and backend dispatch enabled. Every measured baseline invocation verifies that the FLA `FlashQLABackend` adapter ran, so fallback cannot silently affect the score. The benchmark checks that its FLA source matches the pinned baseline, shares exact input tensors between implementations, and checks outputs and final states against the FP32 recurrent reference. Candidate qualification requires finite results and relative L2 <= 0.005; baseline errors are separate diagnostics. The 171 checked-in shapes include dense and packed variable-length calls.

CUPTI records the full GPU activity span of one complete call per CUDA graph. A synchronized 512 MiB buffer clear precedes each measured replay to flush L2 and is outside the measured span. Seven paired rounds alternate baseline/candidate order, with five eager warmups and three dry-run graph replays per sample. Compilation, input/reference preparation and host dispatch are excluded. This measures profiled steady-state GPU latency, not model throughput or startup. Full results and source/environment evidence live under `benchmarks/results/qla_cute/`; benchmark and audit files are excluded from runtime wheels.

Recorded B300 comparison: **1.683x geometric-mean speedup over the FLA FlashQLA backend** across all 171 configurations (45 dense, 126 packed), with 171/171 faster. Outputs and final states passed relative L2 <= 0.005. See `benchmarks/results/qla_cute/RESULTS.md` for the full table.

Gradient-enabled calls with trainable inputs are rejected before importing the optional compiler. Explicit `no_grad` calls remain accepted. Compilation caches are device-specific, and execution enters the input CUDA device context.
