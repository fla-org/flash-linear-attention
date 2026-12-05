# NVIDIA and Triton performance traps

Read the relevant section before changing autotune spaces, compiler workarounds, or hot-loop layouts. Shared kernel and guard rules live in [CONTRIBUTING.md](../../../../CONTRIBUTING.md#triton-kernels).

## Compiler and warp-count guards

Scope Triton and architecture workarounds narrowly to the affected kernel, architecture, and upper compiler version (with a tracking issue anchor), using `fla.utils` flags such as `IS_NVIDIA_HOPPER`, `IS_NVIDIA_BLACKWELL`, and `TRITON_ABOVE_*`.

Avoid blanket `num_warps` caps across unaffected kernels or backward paths: restricting Blackwell kernels to 2 warps can prevent `tcgen05` MMA lowering and cause large regressions. When only a specific large-tile configuration spills or fails register allocation, prune that configuration tuple in `prune_configs_by` instead of removing the warp count globally.

## Capability gating and dot precision

Gate reduced or emulated tensor-core precisions (`bf16x3`, `tf32`) and Ampere+ fused paths on capability flags (`IS_BF16X3_SUPPORTED`, `IS_TF32_SUPPORTED`) rather than generic `IS_NVIDIA` checks, so pre-Ampere GPUs fall back cleanly to supported precisions.

## Autotune keys and caches

Always pass `**autotune_cache_kwargs` to autotune decorators instead of custom `do_bench` hooks.

Before removing an autotune key (such as a length or tile-count bucket) to reduce cold-start tuning cost, benchmark cross-shape warmup sequences — for example, a short input followed by a long input — to confirm that an earlier shape does not lock in a slow configuration for later shapes.

## Register pressure and layout overheads

Inspect compiled register use, spills, and stall reasons when tuning hot loops. Watch for hidden register inflation or synchronization from `tl.split`/`tl.join` shuffles, unnecessary `tl.debug_barrier` calls, or unverified `do_not_specialize` workarounds, and drop any workaround whose gain is not backed by measurement.
