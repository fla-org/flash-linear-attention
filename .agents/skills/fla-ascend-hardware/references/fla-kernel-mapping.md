# From FLA stages to live tiles

`BT` counts time rows. `BK` and `BV` are key and value tile widths. For packed lengths `T_i`, count chunks as `sum(ceil(T_i / BT))` to preserve sequence boundaries. For `launch_grid_chunked` and program offsets, see [grid and task loops](../../fla-ascend-performance/references/TRAPS.md#grid-and-task-loops).

## Scores and gates

- [Scaled KKT](../../../../fla/ops/common/backends/triton_ascend/chunk_scaled_dot_kkt.py) can share the raw Gram matrix across grouped value heads. Gate and beta scaling remain head-specific. `_get_fwd_bk` uses `compute_row_tile_block_size`.
- [Gate scans](../../../../fla/ops/common/backends/triton_ascend/gate.py) span `BT` scalar entries or `BT * BS` feature entries. Check which dimension is contiguous.

## Recurrence and output

- [Delta state](../../../../fla/ops/common/backends/triton_ascend/chunk_delta_h.py) models forward and backward separately in `_fwd_h_peak_bytes` and `_dhu_peak_bytes`. When all FP32 state slabs stay live, their term is `4 * ceil(K / BK) * BK * BV` bytes. At `K=128, BV=64`, both `BK=128` and `BK=64` retain 32 KiB of state. With `state_v_first`, account for any transpose copy.
- [Simple GLA recurrence](../../../../fla/ops/simple_gla/backends/triton_ascend/fused_recurrent.py) updates a state tile with an outer product, then reduces it against the query. Time steps depend on prior state.
- [Retention](../../../../fla/ops/retention/chunk.py) passes `g_gamma` into [Simple GLA](../../../../fla/ops/simple_gla/chunk.py). Check `MANUAL_DOT` in [chunk_h](../../../../fla/ops/common/backends/triton_ascend/chunk_h.py) before assuming Cube execution. [chunk_o](../../../../fla/ops/common/backends/triton_ascend/chunk_o.py) computes readout. Full readout backward uses `_dv_full_peak_bytes` and `_dqkwg_full_peak_bytes`. Check the peak pass with the caller's `use_dw`.

## Solves and normalization

- [Triangular solve](../../../../fla/ops/utils/triton_ascend/solve_tril.py) separates small diagonal inverses from larger dot-based merges. Check the chosen 16×16 path for SIMT and its cache reservation.
- [Fused norm and gate](../../../../fla/modules/norm/triton_ascend/fused_norm_gate.py) can keep a recomputed output live during backward. `_bwd_memory_multiplier` accounts for that branch. Keep those coefficients local to this path.
