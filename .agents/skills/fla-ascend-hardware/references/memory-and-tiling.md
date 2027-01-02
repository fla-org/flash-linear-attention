# Tile footprints and placement

## Find the term that changes

For FP16 or BF16 inputs `[M,K] · [K,N]` with FP32 accumulation, one tile needs `2*M*K` bytes in L0A, `2*K*N` in L0B and `4*M*N` in L0C before padding. Reducing K leaves the accumulator unchanged. L1 may retain multiple panels.

For KKT, a `BT × BK` key panel contributes to a `BT × BT` FP32 Gram tile across the K loop.

| BT  | One FP32 Gram tile | One BF16 key panel at BK=64 |
| --- | ------------------ | --------------------------- |
| 64  | 16 KiB             | 8 KiB                       |
| 128 | 64 KiB             | 16 KiB                      |
| 256 | 256 KiB            | 32 KiB                      |

These sizes describe individual values. A transpose may alias its input or need a copy. A gate can introduce another square tile. Confirm placement in the lowered code.

## Reconcile an estimate with the compiler

1. In the failing memory space, use physical padded extents and the storage dtype at that stage. Round each allocation to its own alignment. Count independent slots and scratch. Count aliases of the same live bytes once.
2. Take the largest simultaneous total, including in-flight transfers. Fragmentation and fixed offsets can still raise the required span.
3. [`get_ub_manager()`](../../../../fla/utils/ascend_ub_manager.py) can return an override, a platform value or a fallback. Check `ub_capacity_bytes` versus `ub_capacity_bits`. Compare the planner's `Allocated UB size` with the same build's budget. A zero metadata field can coexist with a positive allocation report.

## Layout and bank effects

Recommended layouts are NZ for L1, L0A and L0C, and ZN for L0B. Check physical strides after transpose or collapsing a singleton dimension. For Fixpipe, include the L0C subview offset. At unit FP32 column stride, skipping three columns adds 12 B. An aligned source then loses 64 B alignment even if the GM store mask is valid.

For UB byte offset `a`, group = `(a >> 5) & 7` and bank within the group = `(a >> 8) & 1`. The eight groups each contain two banks of 512 rows × 32 B. A group can serve two reads or a read and a write per cycle, subject to bank conflicts. Two writes to the same group conflict. Gather/scatter also distinguishes four 8 B subbanks per bank. See [3510 bank access rules](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/920/programug/Ascendcopdevg/docs/en/guide/operator_practice/simd_operator_optimization/memory_access/avoid_ub_bank_conflict/avoid_bank_conflict_npu_arch_3510.md).
