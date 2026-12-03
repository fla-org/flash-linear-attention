# Experimental B300 PTX forward runner

This explicitly imported runner contains SM103a PTX and host launch adapters for the 171 configurations in `benchmarks/ops/qla_ptx_workloads.json`. It is not registered for automatic dispatch. Design discussion: [RFC #1844](https://github.com/fla-org/flash-linear-attention/issues/1844).

```python
from fla.ops.gated_delta_rule.backends.qla_ptx import run

output, final_state = run(q, k, v, g, beta, scale, initial_state, cu_seqlens)
```

## Input contract

The fixed-specialization inference entry requires contiguous BF16 Q/K/V with batch size one and key/value dimension 128, FP32 precomputed log decays and activated beta, non-null FP32 K-first initial states, and int32 packed offsets matching an exported configuration. All tensors must be on the same B300 GPU. Rank, shapes, dtypes, device, contiguity, alignment and nonempty partitions are checked before dispatch. Only the nine head pairs and nineteen exact packed partitions in the recorded workload are accepted. CUDA offset values are checked with a stream-ordered device assertion on every call, including graph replay; malformed device offsets fail the CUDA operation before the PTX kernels. Grad-enabled calls with any differentiable input are rejected; use `torch.no_grad()` or `torch.inference_mode()` for inference. Other shapes, missing initial states/offsets, backward and multi-GPU context parallelism are unsupported.

Numerical qualification uses normalized Q/K, `logsigmoid(randn)/16` decay with 25% zero-decay heads, sigmoid beta, normal values and initial states, and scale `128**-0.5`. BF16 staging, TF32-assisted inversion and conditional small-transition truncation are approximate; reference error bounds on this recipe do not guarantee arbitrary input magnitudes or model-level accuracy. No production backend is replaced.

## Runtime and packaging

Install public `apache-tvm-ffi==0.1.16`, PyTorch, Ninja and a C++ compiler, plus a CUDA toolkit and driver supporting SM103a PTX. TVM FFI compiles the host adapters through public `cpp.load_inline(embed_cubin=...)`; the CUDA driver JIT-compiles the PTX. No numerical CUDA source is built. Eagerly warm every exported configuration before graph capture. Immutable whitelist tables are cached per device and exported partition; input offset values are still checked on every call and graph replay. Initialize and invoke the runner on one host thread and stream; concurrency and model memory headroom are not qualified.

`manifest.json` checksums 103 PTX programs and host adapters across 123 launch bindings. Failed initialization can be retried without advancing a binding counter. Runtime wheels include only the implementation, manifest, PTX and required host adapters. Benchmark, measurement and audit evidence is under `benchmarks/results/qla_ptx/` and is excluded from runtime wheels.

The contribution contains generated PTX without in-repository numerical kernel source. Whether to accept that distribution form remains a maintainer decision; this opt-in proposal does not assume that approval.

### Proposed maintenance and regeneration policy

The contribution owner is [@smoothsmooth](https://github.com/smoothsmooth). RFC #1844 is open with no recorded maintainer conclusion. The following is a proposal, not an agreed regeneration plan or approval to merge.

The current tree has no numerical source or generator, so it supports artifact verification and execution but cannot reproduce numerical PTX generation from repository contents. Before merge, maintainers must either require a public numerical source/generator with pinned toolchain and a reproducible export command, or explicitly approve an immutable generated-artifact exception and its maintenance owner in the RFC. This PR does not claim the exception has been granted.

Every artifact update must retain license notices, update manifest digests and ABI bindings together, pass host/packaging checks and target-hardware output/state comparisons without relaxed tolerances, and repeat the documented same-GPU FlashQLA benchmark. Independent target-hardware reproduction remains a review requirement. Numerical fixes and new architecture exports must remain blocked until reproducible source is available or maintainers explicitly approve their regeneration and audit procedure. If that cannot be provided, the backend should remain unmerged rather than rely on an undocumented generation process.

## Validation and reproduction

```bash
FLA_CI_ENV=0 FLA_DISABLE_BACKEND_DISPATCH=1 python -m pytest tests/ops/test_qla_ptx.py tests/ops/test_backends.py -q
FLA_CI_ENV=0 FLA_DISABLE_BACKEND_DISPATCH=0 FLA_FLASH_QLA=1 python -m benchmarks.ops.benchmark_qla_ptx \
  --baseline-ref <fla-main-commit> --flashqla-ref <flashqla-commit> \
  --flashqla <flashqla-checkout> --baseline-deps <flashqla-dependencies> --output results.json
```

The baseline calls FLA `chunk_gated_delta_rule` and verifies entry into `FlashQLABackend` on every Python invocation, retaining `auto_cp=True`. Its isolated worker uses public TileLang 0.1.12 and TVM FFI 0.1.11; the PTX worker uses public TVM FFI 0.1.16. CUDA IPC shares exact inputs on the same physical GPU. All 171 calls use packed offsets, including 45 single-sequence configurations.

Both implementations are checked against the FP32 recurrent reference. Candidate results must be finite and satisfy relative L2 <= 0.005 for output and final state; baseline errors remain diagnostic. CUPTI records the full GPU activity span of one complete call per CUDA graph, including packed-offset validation. A synchronized 512 MiB L2 flush precedes each measured replay outside its span. Seven paired rounds alternate baseline/candidate order, with five eager warmups and three dry-run graph replays per sample. Compilation, inputs, reference and host dispatch are excluded. Full raw samples and latencies are in `benchmarks/results/qla_ptx/benchmark_results.json` and `RESULTS.md`.

Recorded B300 comparison: **1.649x geometric-mean speedup over FLA FlashQLA** across all 171 configurations, with 171/171 faster and passing output/final-state checks at relative L2 <= 0.005.
