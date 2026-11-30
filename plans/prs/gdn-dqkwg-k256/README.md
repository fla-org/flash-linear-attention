# GDN `chunk_bwd_dqkwg` 跨 K 分块复用 `ds`

状态：killed（预检完成，未改生产代码，未建立 PR 分支）。

## Context

PR #1872 正在等待维护者 review。本实验独立研究 GDN chunk 反向的另一个工作消除点，不依赖 #1872 的 `disable_recompute` 接口。

`chunk_bwd_kernel_dqkwg` 的每个 `(i_k, i_t, i_bh)` program 都在 V 循环中计算：

```text
b_ds = do @ vᵀ
```

`b_ds` 的值与 `i_k` 无关。当前 `K=128, BK=128` 通常只有一个 K 分块，所以没有重复。`K=256` 或 `BK=64` 时，多个 K 分块会重复读取 `do/v` 并重复计算同一个 `b_ds`。候选方案是在每个 `(i_t, i_bh)` 位置计算一次 `ds`，再供各 K 分块使用。

基线是当前 `origin/main@020c0615`。本地 A800 是 SM80，实验结果只代表该设备和当前 Triton/PyTorch 环境。

## Goal

判断跨 K 分块复用 `ds` 是否能降低完整 GDN `fwdbwd` 延迟，同时保持现有 `dq/dk/dg` 数值契约、varlen 路径和显存可接受。

## Scope

预检阶段只写本目录下的脚本和日志，不修改 `fla/` 或 `tests/`。候选通过后，才从最新 `origin/main` 创建独立 worktree 和 PR 分支。

生产候选预计涉及：

- `fla/ops/common/chunk_o.py`
- `tests/ops/test_gdn_kernels.py`
- 必要时补充 `tests/ops/test_gdn.py`

不修改 `gated_delta_rule/chunk.py`、Ascend backend、TileLang backend 或 PR #1872 的分支。

## Design contract

| 维度 | 覆盖 |
| --- | --- |
| dtype | BF16、FP16，FP32 作为资源和正确性边界单独记录 |
| K/V | `K=256,V=256` 主候选，`K=256,V=128`，`K=128,V=256` 控制，现有 `K=128,V=128` 回归 |
| heads | dense `H=HV=16`，GVA `H=8,HV=16` |
| sequence | dense `B=2,T=8192`，packed 四序列 `T=16384`，尾部非整 chunk |
| gate | `g`、无 `g`，`g_gamma` 若公开 wrapper 可达 |
| state layout | 默认 `STATE_V_FIRST=False`，以及现有测试可达的 `state_v_first=True` |
| backward outputs | `dq/dk/dg`，并带 `dw/dv` 的 GDN 路径 |
| backend | NVIDIA Triton baseline only |

`ds` 的提取和后续缩放必须保持当前顺序和 dtype。预检冻结现有 reference、随机种子、容差和 `TRITON_F32_DEFAULT` 等全局设置。候选若不能逐位复现，记录相对误差并停止，不放宽测试容差。

## Hypotheses and cost

- `NK = ceil(K / BK)` 是是否存在重复的第一条件。先记录 autotuner 实际的 `BK/BV`，不能只用输入 K 推断。
- 复用候选会增加 `ds` 的 materialization。它需要一次写入和每个额外 K 分块的一次读取，并可能增加峰值显存和同步。
- 只有当节省的 `do/v` 读取和矩阵乘法大于 materialization 成本时，完整 `fwdbwd` 才会受益。
- `K=128` 是必须保留的控制组。若候选影响该组，必须证明默认路由不变或提供明确回退。

## Precheck

在实验目录写一个 launch-level 脚本，复用 `plans/prs/gdn-bwd-dqkwg-tiling-a800/evidence/paired-shapes.py` 的 CUDA event 配对和 kernel launch capture，不修改生产模块。

脚本记录：

- 输入 shape、dtype、`BT/BK/BV`、`NK`、grid、warps、stages、registers、spills 和 shared memory
- 当前 kernel 中 `ds` 的调用次数和 `do/v` 读取次数
- 一个实验内 materialize/load `ds` 的候选实现，或等价的局部 prototype
- `dq/dk/dg/dw` 与现有 reference 的误差、有限性和 `torch.equal` 结果
- 单 kernel 延迟、完整 GDN `fwdbwd` 延迟和 `torch.cuda.max_memory_allocated`

首轮矩阵：

| case | 用途 |
| --- | --- |
| BF16 dense `K=256,V=256` | 主候选，`NK>1` 时测收益 |
| BF16 dense `K=256,V=128` | 检查 V 较窄时 materialization 是否吞掉收益 |
| BF16 packed `K=256,V=256` | varlen 路径和尾部 chunk |
| BF16 GVA `H=8,HV=16,K=256,V=256` | grouped query heads |
| FP16 dense `K=256,V=256` | dtype 路由 |
| BF16 dense `K=128,V=256` | 无重复的控制组 |

每个 case 使用 8 组交错配对，每个 timed block 12 次调用。先预热 Triton autotune，再记录 median、胜出次数和区间。完整算子使用相同输入、相同进程和 CUDA events。

## Promotion gate

预检通过全部条件后才进入实现：

- 主候选 `K=256,V=256` 的 `NK>1`
- `dq/dk/dg/dw` 有限，reference 误差不超过现有 `0.006` 门槛。若可以保持 `torch.equal`，明确记录
- 完整 dense `fwdbwd` 中位数至少下降 **3%**，且 8 组至少 6 组胜出
- `K=128` 控制组不回归超过 **1%**
- 额外峰值显存和 materialization 成本可解释，不能引入不可接受的 OOM
- 生产 shape 和 packed shape 都没有错误或未定义输出

任一条件失败就将本实验标为 `killed`，保留日志，不写生产代码。

## Implementation gate

预检通过后：

1. 从最新 `origin/main` 创建 `../fla-gdn-dqkwg-k256` worktree 和 `perf/gdn-dqkwg-k256` 分支。
2. 只在 `chunk_o.py` 中实现共享 `ds` 的正确路由，并为无法安全复用的配置保留现有路径。
3. 在 `test_gdn_kernels.py` 增加 K 分块、gate、dtype 和 varlen 覆盖。reference 使用现有 `chunk_bwd_dqkwg_ref`。
4. 运行 kernel correctness、GDN public tests、dependent tests 和同卡 baseline/candidate benchmark。
5. 检查与上游 #1747 对 `chunk_o.py` 的潜在冲突，再决定是否拆分或等待其合并。
6. 使用独立 PR，不把 `plans/` 带入 PR diff。

## Verification

预检命令从仓库根目录运行：

```bash
FLA_CI_ENV=0 .venv/bin/python plans/prs/gdn-dqkwg-k256/evidence/precheck.py
```

晋级后的最小检查：

```bash
FLA_CI_ENV=0 .venv/bin/python -m pytest -q tests/ops/test_gdn_kernels.py -k chunk_bwd_dqkwg
FLA_CI_ENV=0 .venv/bin/python -m pytest -q tests/ops/test_gdn.py
.venv/bin/python scripts/find_dependent_tests.py fla/ops/common/chunk_o.py
.venv/bin/pre-commit run --files fla/ops/common/chunk_o.py tests/ops/test_gdn_kernels.py
```

性能报告必须同时给出单 kernel 和完整 `fwdbwd`，包含 baseline SHA、candidate SHA、GPU、软件版本、shape、dtype、`BK/BV/NK`、中位数和胜出次数。NCU只作为候选通过后的可选归因工具，不作为预检依赖。

## Conclusion

本实验归档为 `killed`，不进入生产实现。

`K=256,BK=128` 的实际 `NK=2`，但 A800 上 `ds` micro-prototype 单次物化约 **0.210 ms**，需要写入约 **64 MiB**。主负载完整 `fwdbwd` baseline 约 **10.64 ms**，3% 晋级门槛约 **0.319 ms**。即使把第二次 `ds` 计算的约 0.210 ms 全部视为可省工作，尚未计入 materialization 写入、各 K 分块读取、同步和额外显存，理论上限也低于晋级门槛。

因此没有实现候选 kernel，也没有建立 `perf/gdn-dqkwg-k256` worktree。`K=128` 控制只有 `NK=1`，不存在该重复。`K=256` 的 packed、GVA、FP16 边界同样为 `NK=2`。现有 baseline correctness 在 BF16 gated/ungated、GVA、FP16 和 `K=128` 控制上均通过 `0.006` RRMS 门槛，输出有限。

完整 candidate `fwdbwd` A/B 没有运行，因为成本上界已经不足以通过 3% gate。
## Overlap and status

- PR #1872 修改 `gated_delta_rule/chunk.py`，本实验不共享实现文件。
- #1873 修改 `chunk_delta_h.py`，不直接冲突，但其 base 更新可能改变共同基线。
- #1747 修改 `chunk_o.py` 的 GDN grouped-head 梯度行为，若仍开放，实施前必须重新检查 diff。
- #1703 修改 GDN ReWY 路径，与本实验算法不同，但可能同样改 `gated_delta_rule/chunk.py`。
- #1826 是 KDA Dual-WY，不作为本实验依赖。

## Checklist

- [x] 在 `main` 上冻结 `origin/main` SHA 和 A800 环境
- [x] 记录实际 `BK/BV/NK` 和 kernel 资源
- [x] 完成 BF16 dense 主候选与 `K=128` 控制
- [x] 完成 packed、GVA、FP16 边界
- [x] 完成 correctness 和显存检查
- [x] 按 promotion gate 决定 killed，未建立 PR worktree
- [x] 未晋级，因此不建立独立实现计划
