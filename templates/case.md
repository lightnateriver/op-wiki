---
title: "<案例标题，例如：H100 上开启 FP8 KV Cache 降低长上下文 TPOT>"
domain: inference # inference | data-pipeline | system
granularity: L4
bottleneck: [memory-bw]
hardware: "<具体卡型与机器规格，如 8x H100-80G-SXM>"
stack: "<精确框架与版本，如 vLLM 0.x + CUDA 12.x + PyTorch 2.x>"
workload: "<具体负载，如 Qwen-72B, in=4k, out=512, concurrency=64>"
outcome: success # success | partial | failed | reverted
status: verified # verified | hypothesis | deprecated
updated: YYYY-MM-DD
tags: []
sources: []
---

# <案例标题>

## 背景与问题现象
- 优化前遇到了什么具体问题，目标指标是什么。

## 瓶颈诊断证据
- 贴出关键 Profiler 摘要 / 监控指标（说明为什么断定是这个瓶颈）。

## 变更内容（Diff / 参数）
- 精确记录改了什么配置、参数或代码逻辑（最好只含核心变更）。

## 前后对比（Benchmark）

| 指标 | Before | After | 变化 | 备注 |
| :--- | :--- | :--- | :--- | :--- |
| 关键指标 1（如 TTFT P99） | | | | |
| 关键指标 2（如 TPOT / 吞吐） | | | | |
| 副作用指标（显存 / 精度 / CPU） | | | | |

## 结论与可复用规律
- **为什么有效（或为什么失败/回滚）**：
- **可泛化的边界条件**：什么条件下可以复用，什么条件下不要照搬。
- **回写到通用 Wiki**：是否已同步更新 `wiki/...` 对应文档？附上链接。
