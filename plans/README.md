# 计划索引

本目录记录向 `fla-org/flash-linear-attention` 贡献 PR 的实验和跨平台测试计划。

```
plans/
├── README.md   本索引
├── directions/   长期研究方向和候选问题
├── experiments/  可复现的实验、证据和结论
├── prs/          已准备、已提交或已合并的 PR 材料
└── modal/        在 Modal 云端 GPU 上运行 FLA 测试的入口和说明
```

约定：

- `directions/` 记录研究什么，`experiments/` 记录验证了什么，`prs/` 记录提交了什么。一个方向可以有多个实验，一个实验可以没有 PR，也可以产生一个或多个 PR。
- 新实验建在 `experiments/<实验名>/`，以 `README.md` 记录假设、验证方式、实测结果和结论。脚本、日志和其他证据放在同一目录的 `evidence/` 或实验根目录。
- 只有进入 PR 交付阶段才在 `prs/<实验名>/` 保存 `pr.md` 和 PR 专用平台记录。PR 文档应链接对应实验目录。
- 研究链路使用文档链接表达：`directions/` → `experiments/` → `prs/`，被 kill、blocked 或 superseded 的实验留在 `experiments/` 中归档。
- 测试 PR 分支时用 `git worktree`，不在主仓库里切分支。`plans/` 只在 `main` 上，被测代码在 PR 分支上，两个目录并存才能同时用到。实现 worktree 只保存被测源码和测试，计划、证据和 `pr.md` 留在主 worktree 的 `plans/` 下。写法：

  ```bash
  git fetch origin <分支>
  git worktree add ../fla-<实验名> <分支>      # 目录与主仓库同级，共用同一个 .git
  git worktree list                           # 查看
  git worktree remove ../fla-<实验名>          # 测完删除，分支和提交保留
  python scripts/check_pr_readiness.py \
    --worktree ../fla-<实验名> \
    --base origin/main \
    --pr-body plans/prs/<实验名>/pr.md
  ```

  该检查器只读检查，不执行 commit、push、force-push 或创建 PR。它会检查实现 worktree 是否混入 `plans/`，新增 commit subject 是否使用 CI 要求的 `[Tag] subject` 格式，以及 `pr.md` 是否勾选前四项必选 checklist。

  同一分支不能同时在两个 worktree 里检出。不要用 `rm -rf` 删目录，否则要再跑 `git worktree prune`。可编辑安装（`pip install -e .`）指向哪个目录，`import fla` 就用哪个目录的代码，跑测试前用 `python -c "import fla; print(fla.__file__)"` 确认。

## 平台

| 平台 | 硬件 | 用途 | 状态 |
| --- | --- | --- | --- |
| A800 | 8 × A800-SXM4-80GB，SM80 | 本机。正确性、配对计时、CP 多卡 | 可用。计时前用 `experiments/gdn-bwd-dqkwg-tiling-a800/evidence/` 下的脚本确认 GPU 状态 |
| 910B | 8 × 昇腾 910B3，HBM 64 GB | 验证昇腾后端的正确性和收益 | 可用。conda 环境 `fla-npu-210`（triton-ascend 3.6.0，CANN 9.0.0），旧环境 `fla-npu` 的 triton-ascend 3.2.0 跑不了当前昇腾后端。每次测试前用实验目录中的等待脚本取空闲卡并设 `ASCEND_RT_VISIBLE_DEVICES` |
| Modal | 云端 H100、B200 等 | SM90 及以上的测试，见 [modal/](modal/PLAN.md) | 已暂停。账号未绑定支付方式，远端 pytest 尚未执行过 |

## PR 实验

平台列写该实验在各平台的实测情况。"未测"表示有计划但没跑，"—"表示不涉及。

| 实验 | 状态 | A800 | 910B | 结果 |
| --- | --- | --- | --- | --- |
| [GDN chunk 反向复用前向中间量](experiments/gdn-disable-recompute/README.md) | **merged** | 已测 | 已测，[结果](experiments/gdn-disable-recompute/npu-test.md#实测结果) | PR [#1872](https://github.com/fla-org/flash-linear-attention/pull/1872) 已合并，merge commit `366bc472`。实现提交 `67e03451`，`fwdbwd` 配对耗时下降 11.0–13.9%，梯度逐位一致，A800 回归 203 passed。910B 上降 13.4–20.7%，梯度逐位一致，回归 197 passed，另有 CP 两卡 8 passed。生产路径每层多保留 `V=256` 448 MiB、`K=V=128` 256 MiB，A800 和 910B 实测一致。[PR 草稿](prs/gdn-disable-recompute/pr.md) |
| [GDN `chunk_bwd_dqkwg` 的 K=256 `ds` 复用预检](experiments/gdn-dqkwg-k256-ds-reuse/README.md) | **killed** | 已测 | — | A800 预检确认 `NK=2`，但一次 `ds` 物化约 0.210 ms、额外约 64 MiB，理论节省低于 3% 完整 `fwdbwd` 门槛，未实现。 |
| [GDN chunk 训练路径的算法优化研讨](directions/gdn-algorithmic-optimization/README.md) | **in progress** | 只读分析 | — | 归纳了社区算法类性能 PR 的五种做法并列出 GDN 候选，候选 B 已独立为实验。 |
| [MoM 短续写缓存](experiments/mom-short-continuation-cache/README.md) | **pushed** | 已测 | — | 上游 issue #1611 的复现和修复已形成 PR [#1879](https://github.com/fla-org/flash-linear-attention/pull/1879)，实现和回归测试位于独立分支。[PR 草稿](prs/mom-short-continuation-cache/pr.md) |
| [GDN recurrent 的 GVA 头数校验](experiments/gdn-recurrent-gva-heads/README.md) | **merged** | 已测 | — | PR [#1851](https://github.com/fla-org/flash-linear-attention/pull/1851) 已合并，merge commit `399504c6`。A800 recurrent 测试 33 项通过。 |
| [GroupLinear autocast 输出 dtype](experiments/grouplinear-autocast-dtype/README.md) | **merged** | 已测 | — | PR [#1847](https://github.com/fla-org/flash-linear-attention/pull/1847) 已合并。修复提交 `70f145f4`，CPU BF16 覆盖提交 `1b149c92`。 |
| [GDN `chunk_bwd_dqkwg` 的 BK/BV 性能扫描](experiments/gdn-bwd-dqkwg-tiling-a800/README.md) | **killed** | 已测 | — | `V=256` 的完整前后向耗时下降 3.22–4.30%，首次调优增加 1.06 秒（5.0%），触发冷启动停止条件。 |
| [GDN WY 重建的 V 分块](experiments/gdn-wy-vtile-a800/README.md) | **killed** | 已测 | — | 在两种 V 宽度上，现有 `BV=64` 的 WY 时延中位数最低，没有形成优化 PR。 |
| [KDA 八卡 zigzag 序列边界](experiments/kda-cp8-zigzag-boundaries/README.md) | **killed** | 已测 | — | 6 个八卡用例通过，另有 5 个对照通过，未发现 zigzag 特有错误。[复现脚本](experiments/kda-cp8-zigzag-boundaries/) |

方向研究见 [A800 性能方向](directions/a800-performance.md) 和 [GDN 算法优化研讨](directions/gdn-algorithmic-optimization/README.md)。

## Modal

| 文档 | 状态 | 说明 |
| --- | --- | --- |
| [在 Modal 上运行 FLA 测试](modal/PLAN.md) | **in progress** | 已暂停。镜像构建成功，两次 H100 smoke 都因账号未绑定支付方式被拒。 |
| [runner 使用说明](modal/runner/README.md) | | 唯一入口 `modal/runner/modal_test_runner.py`，换测试只改 `--pytest-args`。 |

`modal/modal-examples/` 是 `modal-labs/modal-examples` 的本地克隆（约 100 MB），只作参考，不进 Git。
