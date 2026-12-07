---
title: "<优化技术名称，例如：Chunked Prefill 与 Continuous Batching>"
domain: inference # inference | data-pipeline | system
granularity: L2 # L1 | L2 | L3
bottleneck: [memory-bw] # compute | memory-bw | cpu-bound | io-bound | comm | memory-cap | launch-bound
model_arch: [dense, moe] # dense | moe | vlm | diffusion | audio | data-only | any
hardware: "通用 GPU（如 A100/H100）" # 适用硬件范围
stack: "vLLM >= 0.x / SGLang >= 0.x" # 适用框架与版本范围
status: hypothesis # verified | seed | hypothesis | deprecated
updated: YYYY-MM-DD
tags: []
sources: []
---

# <优化技术名称>

## 一句话结论
> 解决什么瓶颈、核心原理是什么、典型收益范围（必须附硬件/负载前提）。

## 适用前提（When to use）
- **主导瓶颈**：必须是哪类瓶颈主导时才有效。
- **模型与负载特征**：模型规模/架构、序列长度、Batch Size、并发、数据大小等前提。
- **生效前置条件**：依赖哪些硬件特性、驱动或框架版本。

## 何时别用与无收益场景（When NOT to use / No-Gain）

### 无明显收益场景（No-Gain）
- **场景 1（模型/负载/硬件）**：为什么在此场景下没有收益（如瓶颈不在该层、占比太小被稀释、或框架新版本已默认覆盖）。关联实证：`[案例名](../../cases/xxx.md)`。

### 负优化与副作用（Regression / Pitfalls）
- **负优化场景**：什么负载/硬件下开了反而更慢、尾延迟恶化或资源暴涨。
- **常见踩坑**：显存膨胀、精度掉点、多进程 CPU 争抢、`/dev/shm` OOM、兼容性问题等。

## 关键配置与落地要点
- 核心参数/代码改动点与典型起步值（注明框架版本）。
- 参数之间的联动约束（例如改了 A 往往需要同步调整 B）。

## 验证方式与观测指标（How to verify）
- **必看指标**：优化前后对比哪 2–3 个指标（如 TTFT P99、TPOT、SM Active、H2D wait、CPU util）。
- **Profiler 证据**：在 Nsight / PyTorch Profiler / iostat 中应看到什么具体变化才算真正生效。

## 实证案例与关联条目
- 关联原理：`[原理名](../concepts/xxx.md)`
- 正向实证：`[成功案例](../../cases/xxx.md)`
- 无收益/反例实证：`[无收益或回滚案例](../../cases/yyy.md)`
- 来源溯源：`raw/YYYY-MM-DD-xxx.md` 或外部链接
