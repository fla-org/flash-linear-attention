# Transfer paths and dependencies

## Trace one tile

| Pipe    | Data path          | Local rate (B/cycle) | Queue depth AIC / AIV |
| ------- | ------------------ | -------------------- | --------------------- |
| MTE2    | GM → L1 or UB      | —                    | 16 / 16               |
| MTE1    | L1 → L0A or L0B    | 256 per path         | 32 / 0                |
| MTE1    | L1 → UB            | 128                  | Same MTE1 queue       |
| MTE3    | UB → GM or L1      | 128 to L1            | 0 / 16                |
| Fixpipe | L0C → GM, L1 or UB | 128 to L1 or UB      | 32 / 0                |

GM → L0A/B and L1 → GM require intermediate storage. Fixpipe can convert NZ to ND or DN. Cube and Vector queue depths are 16 and 32. These count instructions, independent of tensor slot counts.

An 8 KiB L1 → L0A transfer needs at least 32 cycles. Paths sharing a pipe compete for its bandwidth. For a dense product, arithmetic intensity at GM is `2*M*N*K / bytes_transferred` FLOPs/B, counting rereads and GM spills.

## Check when a slot becomes reusable

MTE2 finishes filling an input slot before Vector reads it. The next fill waits for the last read. Vector finishes an output before MTE3 reads it and waits for that read before overwriting it. Double buffering preserves these dependencies for each slot.

SSBuffer supports AIC/AIV communication. In one-to-two mode the AIC releases both AIVs and waits for both to return. In one-to-one mode each AIV synchronizes independently with the AIC. Check whether a tail branch skips a required participant.

## Distinguish three launch controls

- `multibuffer` controls automatic buffering. Inspect allocations for extra slots.
- `set_workspace_multibuffer` controls Cube/Vector (CV) workspace slots. Count UB copies separately.
- `enable_dynamic_cv_pipeline` requests a CV scheduling transformation. Verify loop and synchronization changes in IR.

Trace [`ascend_compile_kwargs` and `ascend_disable_dynamiccv`](../../../../fla/utils/hardware.py) to the final launch. In [`_launch_core_grid`](../../../../fla/ops/common/backends/triton_ascend/chunk_delta_h.py), explicit `compile_opts` override the Dynamic CV helper's defaults. In [`chunk_bwd_dv_npu`](../../../../fla/ops/common/backends/triton_ascend/chunk_o.py), a branch drops `multibuffer` while retaining supported workspace options. Check option support on the installed backend.
