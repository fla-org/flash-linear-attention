---
name: fla-ascend-hardware
description: Use only for FLA on Ascend 950DT series devices. Estimate UB, L1 and L0 tile footprints and explain Cube, Vector, transfer and synchronization constraints.
---

# Ascend 950DT hardware

**Ascend 950DT series only.** If the target is identified only by `A5`, `Ascend 950` or `IS_ASCEND_950`, confirm that the SoC belongs to the 950DT series before applying this skill.

Query board-level core counts, HBM or L2 capacity only when the answer depends on them.

## Per-core resources on architecture 3510

One group pairs a Cube core (AIC) with two Vector cores (AIVs). Each core has independent scalar control and can run multiple logical tasks over time.

| Storage per core | Capacity    | Address alignment | Role                                   |
| ---------------- | ----------- | ----------------- | -------------------------------------- |
| AIC L1 / CBUF    | 512 KiB     | 32 B              | Input panels                           |
| AIC L0A / L0B    | 64 KiB each | 512 B             | Separate left and right operands       |
| AIC L0C / CC     | 256 KiB     | 64 B              | Matrix accumulator                     |
| AIV UB           | 256 KiB     | 32 B              | Vector inputs, outputs and temporaries |

Budget each memory space independently. A `BT × BT` FP32 tile with `BT` time rows takes `4 * BT * BT` bytes before padding. Charge it to UB only if it is materialized there.

With 8 KiB reserved, SIMD has 248 KiB of UB. A SIMT data cache takes at least another 32 KiB, leaving at most 216 KiB under the same reservation. For an overflow, use the failing pass's `available` value. Divide bits by 8192 for KiB.

## Read on demand

Use the facts above first. Open only the page needed to resolve a remaining question.

- [Architecture](references/architecture.md) for device queries, execution units and register limits.
- [Memory and tiling](references/memory-and-tiling.md) for peak allocation, padding, alignment and bank conflicts.
- [Pipelines and synchronization](references/pipeline-and-sync.md) for transfer rates, safe reuse, multi-buffering and Dynamic CV.
- [FLA kernel map](references/fla-kernel-mapping.md) for stage-specific tile dimensions and existing estimators.

Use [Ascend performance](../fla-ascend-performance/SKILL.md) for profiling and benchmarks, [backend dispatch](../fla-dispatch-backends/SKILL.md) for routing, or [correctness coverage](../fla-correctness-coverage/SKILL.md) for test selection.
