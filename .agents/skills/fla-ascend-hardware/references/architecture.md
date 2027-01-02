# Compute units and device identity

## Identify the target

In [hardware.py](../../../../fla/utils/hardware.py), `IS_ASCEND_950` matches a family. Confirm the full SoC name before applying DT limits.

- Match the tensor's logical device to the physical card. [`get_npu_properties()`](../../../../fla/utils/ascend_ub_manager.py) reads the current NPU's `num_aicore` and `num_vectorcore`. The NPU-specific branch of `get_multiprocessor_count` selects Cube with `use_aicore=True` and Vector by default. Its fallback of one is a scheduling safeguard.
- Use `npu-smi` for installed HBM and `aclrtGetDeviceInfo` for core counts and shared L2 (`L2_CACHE_SIZE`). HBM backs global memory (GM). Distinguish installed, usable and currently free memory.
- Offline, `[SoCInfo]` in the matching `data/platform_config/<SoC>.ini` gives configured values only. Leave unavailable fields unknown.

## Identify the execution unit

- **Cube** consumes L0A/B and accumulates in L0C. Typical per-cycle products are (16×16)·(16×16) for FP16 and (16×32)·(32×16) for INT8. Other types include BF16, FP32, HiF8, FP8 E4M3/E5M2 and UINT8. BiasTable and Fixpipe buffers each have 4 KiB and 64 B alignment.
- **SIMD** has 32 data registers of 256 B, eight 32 B mask registers and eight 4 B address registers per AIV. One data register holds 128 FP16/BF16 or 64 FP32 values. Chained operations can keep intermediates in registers.
- **SIMT** has four warp schedulers and 128 KiB of registers per AIV. Warps contain 32 threads, with up to 2048 resident threads per AIV. A 32–128 KiB data cache shares UB.
- **Scalar** handles address generation, control flow and instruction issue.

See the [3510 specification](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/920/programug/Ascendcopdevg/docs/en/guide/programming_guide/advanced_programming/hardware_implementation/architecture_spec/npu_arch_3510.md) for unit limits and [SIMD/SIMT guidance](../../fla-ascend-performance/references/simd-simt-optimization.md) for implementation choices.
