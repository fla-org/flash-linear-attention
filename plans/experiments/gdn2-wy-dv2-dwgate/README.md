# GDN2 `dv2` / `dw_gate` pre-loop optimization

## Baseline and environment

- Baseline revision: `c8a64340124830fe67f0ca7c4e9371a23cabcbe9`
- Baseline worktree: `/home/rhli15/dev/fla-worktree/gdn2-wy-dv2-dwgate`
- Candidate branch: `perf/gdn2-wy-dv2-dwgate`
- Import path: `/home/rhli15/dev/fla-worktree/gdn2-wy-dv2-dwgate/fla/__init__.py`
- Device: NVIDIA A800-SXM4-80GB, visible device 2
- PyTorch: `2.10.0+cu130`
- CUDA runtime: `13.0`
- Triton: `3.6.0`
- Flags: `CUDA_VISIBLE_DEVICES=2 FLA_CI_ENV=0 FLA_DISABLE_BACKEND_DISPATCH=1`
- Focused gate: `python -m pytest -q tests/ops/test_gdn2.py -k "test_chunk or test_chunk_state_v_first"`
- Fixed preflight configurations: `(BK, BV, num_warps, num_stages) = (32, 32, 2, 2)` and `(32, 64, 4, 3)`

## Scope

Move only `dv2` and `dw_gate` computation before the K loop. Preserve the original value-side and key-side `dA` accumulation path, barrier, branch, masks, wrapper contract, and output dtypes.

## Baseline correctness

The baseline gate passed with `35 passed, 23 deselected, 14 warnings` in 3565.10 s. No failures or skips were reported. The command, environment, and revision are recorded in `evidence/baseline-metadata.json`, with the full log in `evidence/baseline-gate.log`.

## Correctness gate

Candidate focused gate passed with `35 passed, 23 deselected, 14 warnings` in 2269.94 s. The dependent test command timed out at 7200 s before completion, with no failure reported in the log. The split reruns passed `354 passed, 51 skipped, 25 warnings` for CP, layer, model, and DPLR files, and `73 passed, 15 skipped, 17 warnings` for `tests/ops/test_kda.py`. The original focused file had 23 deselected cases, so those are recorded as unrun by the focused command. The combined timeout log and split logs are in `evidence/`.

## Audit

The production CUDA caller is `fla/ops/gdn2/chunk_bwd.py:chunk_gdn2_bwd`, which consumes the wrapper result as `dq, dk, dv, db, dw, dg, dAkk`. The wrapper in `chunk_bwd_wy.py` still allocates `dv2` with `v`'s dtype, `dw` and `dA` as FP32, passes the unchanged `dv` input to the kernel, assigns `dv = dv2`, and returns the same seven-item order. The Ascend registration and verifier use the same public contract and are unchanged.

The pre-loop uses the existing `m_t`/V-tail mask and existing `H * V` addressing. The original K-loop retains `m_hv`, `STATE_V_FIRST` state/dh addressing, `tl.debug_barrier()`, `if i_k == 0`, value-side `dA` update, key-side `dA` update, and all stores. No caller, dispatch, wrapper, output order, dtype conversion, or state-layout code changed.

## Preflight

Direct baseline/candidate comparison passed 8/8 cases across two fixed configurations, with zero maximum absolute difference and finite values for output, final state, `dq`, `dk`, `dv`, `db`, `dw`, `dg`, and `dh0`. Cases were aligned BF16, non-divisible FP16 `T=65,K=96,V=112`, BF16 `state_v_first`, and FP16 varlen. Configurations were `(32,32,2,2)` and `(32,64,4,3)`. Metadata and raw results are in `evidence/preflight-metadata.json` and `evidence/preflight.json`.
