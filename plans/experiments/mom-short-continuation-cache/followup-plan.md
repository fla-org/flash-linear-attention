# MoM 短续写缓存复现验证与回归覆盖

状态：verified。Issue [#1611](https://github.com/fla-org/flash-linear-attention/issues/1611) 仍由 `Cross2pro` 推进，但截至本次核对没有对应修复 PR。本计划完成独立多 memory 复现和状态传播验证，不重复实现认领者的修复。

## Context

当前 `MomAttention.forward` 在每个 memory 的 routed sequence 长度小于 `conv_size` 时调用 `pad_for_conv`。缓存非空时，合成的左侧零行会被送入 `ShortConvolution`，推进并驱逐真实卷积历史。`unpad_after_conv` 只能丢弃输出行，无法撤销缓存状态变化。

本地 A800 最小复现已确认：`conv_size=4`、两个 memory、`topk=1`、前缀长度 4、续写长度 5。整段执行和缓存续写的前缀输出完全一致，续写最大绝对误差为 0.018–0.021。交换短路由所属 memory 后，偏差随 memory 移动。

Issue #1611 的报告已经包含更强的 `2+2`、`2+3`、后续单 token decode 和 padding-suppression control，并且 issue 认领者正在准备修复。因此下一步应把本地结果整理成可复用的回归场景，等待其修复后验证，而不是另开重复 PR。

## Approach

保留当前最小固定路由复现作为本地证据。补充一个公开 `MomAttention` 调用路径的回归测试设计，覆盖整段 oracle、缓存分段、短路由 memory 交换和后续单 token decode。测试使用独立 cache，固定权重和输入，避免依赖路由排序的偶然性。

在 issue #1611 的修复 PR 出现后，把该测试运行在修复前后。若修复 PR 已包含等价覆盖，复用其结果并在本计划中记录，不创建重复实现。若修复缺少多 memory 短路由交换或后续 decode 覆盖，只补充缺失的测试。

## Files to modify

当前计划阶段：

- `plans/experiments/mom-short-continuation-cache/README.md`
- `plans/experiments/mom-short-continuation-cache/evidence/repro.py`
- `plans/experiments/mom-short-continuation-cache/evidence/repro.log`

若 issue 修复需要补测试，候选文件是：

- `tests/layers/test_mom.py`

不修改 `fla/layers/mom.py`，除非 issue 认领者的修复 PR 不再维护且用户明确决定接手实现。

## Reuse

- 公共层构造：`tests/layers/test_mom.py`
- 缓存接口：`fla.models.cache_utils.Cache`
- 路由、分组和 padding 逻辑：`fla/layers/mom.py::transform`、`pad_for_conv`、`unpad_after_conv`
- 已有缓存连续性模式：`tests/layers/test_lightnet_cache.py`
- Issue 的强复现和根因控制：[issue #1611](https://github.com/fla-org/flash-linear-attention/issues/1611)

## Steps

- [x] 保存当前 `main` SHA、GPU、PyTorch、Triton 和固定路由输入。
- [x] 保留两个 memory 都有历史的前缀，运行 `4 + 5` 分段续写，对比整段 oracle。
- [x] 交换短路由所属 memory，确认误差随 memory 移动。
- [x] 增加后续单 token decode 对照，确认错误状态是否继续传播。
- [x] 对照 issue #1611 认领者的修复范围，避免重复提交同一修复。
- [ ] 修复 PR 出现后运行回归矩阵，记录修复前后结果。当前没有可运行的修复 PR，保留为后续触发项。
- [x] 当前覆盖已完整，更新本计划为 `verified`，保留本地复现证据并关闭本地实现线。

## Verification

每条路径使用独立 `Cache()`。对整段和分段调用比较：

- 前缀输出
- 续写输出的最大绝对误差和平均绝对误差
- 后续单 token 输出
- q/k/v convolution cache 的形状和数值
- recurrent state 的数值
- 实际 routed sequence lengths 和是否进入 `pad_for_conv`

修复前的本地复现已经记录在 [evidence/repro.py](evidence/repro.py) 和 [evidence/repro.log](evidence/repro.log)。修复后的接受条件是分段输出与整段 oracle 在现有层测试容差内一致，缓存和 recurrent state 不出现由合成 padding 引入的额外状态变化。

## Decision boundary

- Issue #1611 认领者继续推进：提供复现和回归建议，等待其 PR，不创建重复 PR。
- Issue 修复缺少多 memory 覆盖：只补测试，不复制修复逻辑。
- Issue 无人继续维护且维护者明确允许接手：再建立独立 PR worktree，先复用本计划的回归测试。
