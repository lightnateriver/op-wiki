---
title: "<优化技术名称，例如：Chunked Prefill 与 Continuous Batching>"
domain: inference # inference | data-pipeline | system
granularity: L2 # L1 | L2 | L3
bottleneck: [memory-bw] # compute | memory-bw | cpu-bound | io-bound | comm | memory-cap | launch-bound
hardware: "通用 GPU（如 A100/H100）" # 适用硬件范围
stack: "vLLM >= 0.x / SGLang >= 0.x" # 适用框架与版本范围
status: hypothesis # verified | seed | hypothesis | deprecated
updated: YYYY-MM-DD
tags: []
sources: []
---

# <优化技术名称>

## 一句话结论
> 解决什么瓶颈、核心原理是什么、典型收益范围（必须附前提）。

## 适用前提（When to use）
- **瓶颈类型**：必须是哪类瓶颈主导时才有效。
- **负载特征**：序列长度、Batch Size、并发、数据大小、硬件拓扑等前提。
- **生效前置条件**：依赖哪些硬件特性、驱动或框架版本。

## 何时别用与副作用（When NOT to use）
- **负优化场景**：什么负载/硬件下开了反而更慢或更占资源。
- **常见踩坑**：显存膨胀、精度掉点、尾延迟恶化、多进程争抢、兼容性问题等。

## 关键配置与落地要点
- 核心参数/代码改动点与典型起步值（注明框架版本）。
- 参数之间的联动约束（例如改了 A 往往需要同步调整 B）。

## 验证方式与观测指标（How to verify）
- **必看指标**：优化前后对比哪 2–3 个指标（如 TTFT P99、TPOT、SM Active、H2D wait、CPU util）。
- **Profiler 证据**：在 Nsight / PyTorch Profiler / iostat 中应看到什么具体变化才算真正生效。

## 实证案例与关联条目
- 关联原理：`[原理名](../concepts/xxx.md)`
- 实证案例：`[案例名](../../cases/xxx.md)`
- 来源溯源：`raw/YYYY-MM-DD-xxx.md` 或外部链接
