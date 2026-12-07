---
title: "<案例标题，例如：某 14B 推理模型 2 天多步调优复盘 / 某模型开启 FP8 KV Cache 无收益复盘>"
domain: inference # inference | data-pipeline | system
granularity: L4
bottleneck: [memory-bw]
model_arch: dense # dense | moe | vlm | diffusion | audio | data-only | any
hardware: "<脱敏后的具体卡型与机器规格，如 8x H100-80G-SXM>"
stack: "<精确框架与版本，如 vLLM 0.x + CUDA 12.x + PyTorch 2.x>"
workload: "<脱敏后的模型架构/规模与负载，如 14B Dense, in=2k, out=512, concurrency=64>"
outcome: success # success | partial | no-gain | failed | reverted
status: verified # verified | hypothesis | deprecated
updated: YYYY-MM-DD
tags: []
sources: []
---

# <案例标题>

## 背景与优化目标
- 脱敏后的模型/管线画像、初始性能痛点、目标 SLA 或吞吐指标。

## 瓶颈诊断证据
- 关键 Profiler / 监控摘要（说明为什么判断初始瓶颈在这里，以及调优过程中瓶颈是否发生了转移）。

## 分步消融与收益记录（单项实验只填 Baseline + Step 1）
> 若某一步同时改了多个优化项且未单独拆测，必须在「归因类型」标明 `联合改动`（不得直接升格为单项 `verified` 通用规律）。

| 步骤 | 优化项（粒度） | 归因类型（`单变量` / `Profiler实证` / `联合改动`） | 关键变更（脱敏参数/思路） | 关键指标 1（如 TTFT） | 关键指标 2（如 TPOT/吞吐） | 副作用（显存/精度/CPU） | 结论 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Step 0 | Baseline | 基线 | 初始配置 | | | | 基线 |
| Step 1 | _优化项 A（L2）_ | `单变量` | | | | | 保留 |
| Step 2 | _优化项 B（L3）_ | `联合改动` | | | | | 保留 |

## 尝试但无收益 / 失败回滚记录（No-Gain & Reverted Attempts）
> **同等重要**：记录本次参考知识库或尝试过、但在此模型/负载下**无提升、负优化或回滚**的项，用来持续校准 `wiki/` 的适用边界。

| 尝试的优化项 | 结果（`no-gain` / `failed` / `reverted`） | 实测指标变化 | 为什么没收益 / 失败根因 | 是否已反哺对应 Wiki |
| :--- | :--- | :--- | :--- | :--- |
| _例如：FP8 KV Cache_ | `no-gain` | _TPOT 18.2ms → 18.0ms（±1%）_ | _短上下文 + 低并发，瓶颈在权重读与 Launch，KV 访存占比 < 8%_ | `[quantization-kv](../wiki/inference/xxx.md)` |

## 提炼的可复用规律与反哺清单
- **正向可复用规律**：哪些改动具有跨项目价值，已合并到哪些 `wiki/` 文档？
- **边界校准与反例**：哪些“无收益/回滚”结论已补写进对应 `wiki/` 的「何时别用与无收益场景」？
- **L0 排查树更新**：是否有新发现的误判坑点已补进 `playbooks/`？
