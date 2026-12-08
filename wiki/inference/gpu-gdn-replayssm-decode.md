---
title: "混合 GDN/Attention 推理的 ReplaySSM Decode 与 launch 形状"
domain: inference
granularity: L3
accelerator: gpu
chip: gb300
interconnect: single-card
bottleneck: [compute, memory-bw, launch-bound]
model_arch: [vlm, dense]
hardware: "1× NVIDIA GB300，Grace ARM64，TP1"
stack: "vLLM 0.31.0 Model Runner V1 / CUDA 13.0，带 GDN ReplaySSM 回移"
os_env: "Linux ARM64 容器"
status: verified
updated: 2026-12-08
tags: [gdn, replayssm, decode, prefix-cache, profiling]
sources:
  - cases/2026-12-08-gb300-caption-serving-ablation.md
---

# 混合 GDN/Attention 推理的 ReplaySSM Decode 与 launch 形状

## 一句话结论

固定 vLLM V1 回移版本和共享前缀条件时，原 launch 参数的 ReplaySSM L16 在端到端窗口对照中保留。若要优化小 batch，必须同时复核状态输出和真实生成精度。

## 适用前提（When to use）

- 混合 GDN 与普通 Attention，Profiler 显示 recurrent decode 占比较高；`GDN` 循环状态、回放缓冲、Attention KV 分开计量。
- 当前实现用 FP32 保存 GDN 循环状态检查点，FP16 d/k 增量存入有界环。decode 读取检查点，重放尚未固化的增量并推进状态；到窗口边界 flush 后写回检查点。复用前缀时还要匹配缓存对齐粒度。
- NVTX 应把稳态、多数输出完成后的排空、带 prefill 的混合步分开；各窗口内按实际 batch 形状验证。

## 多硬件适配矩阵（Hardware Matrix）

| 硬件 | 栈 | 状态 | 已验证条件 | 适用边界 |
| :--- | :--- | :--- | :--- | :--- |
| [NVIDIA GB300](../hardware/nvidia-gb300.md) | vLLM V1 ReplaySSM 回移，FP32 checkpoint / FP16 环 | `verified` | 同栈 C700、30%、共享前缀 align 下的 L16/L8/关闭，及小 batch launch 的回滚 | 窗口会改变缓存对齐，吞吐差异包含复用变化。Runner 和整套回移组合记录在案例 |

## 效果与机制证据

- **单变量。** 同一 V1 回移栈各两轮，关闭 / L8 / L16 得到 1,083.72 / 1,233.51 / 1,290.35 张/分钟。L16 相对关闭 +19.07%，L8 相对 L16 −4.41%。三档零抢占，前缀命中 58.31% / 60.96% / 63.61%，L16 比 L8 每图多复用 96 token。同池相对 L16，L8 +0.020、关闭 −0.080。记录为窗口配置效果；纯循环内核增益没有从前缀复用中单拆。
- **Profiler实证。** 旧诊断的高活跃 decode，recurrent 单核占该窗口累计 kernel 时间 26.8%。Replay L16 的独立 trace 中，稳态 GEMM 37.78%，GDN/因果卷积 26.70%（含 Replay 核 21.90%），尾段 GEMM 和量化分别 61.68% / 11.49%。两套 trace 用于识别热点，有不同窗口和执行方式，不能取两份占比相减作收益。

## 何时别用与无收益场景（When NOT to use / No-Gain）

- **No-Gain。** 共享激活量化微基准在部分 M 形状减少两投影耗时，未覆盖迭代状态、真实调度和整批精度。M600 的一 warp 更快也不能代表 M4，另一些低 M 档改变了 FP32 状态的 bit 结果。另一组 tile 与缓存 hint 消融中，M700 默认 434.99 µs，tile 16/64 为 502.43/712.16 µs，load/store hint 为 435.02/436.85 µs。32 步输出与状态检查点均一致，未达整批候选。
- **Regression。** B16 的 batch 特化把 mixed/replay/flush 从 16.67/9.32/19.07 µs 降到 11.71/7.86/16.14 µs；B512/B704 仍是原配置更快。完整启动策略候选 1,294.17 张/分钟（相对四轮原参数 1,146.11，+12.92%），同池 200 图相对冻结 BF16 −0.225、相对原参数 −0.105，回滚。微基准改善不能证明真实状态和语义质量不变。
- **Regression。** FP8 扩到 GDN 输入或输出投影使同图语义精度未过线。保持原投影及 recurrent 状态的精度，评估独立的 MLP 量化与缓存格式。

## 验证方式与观测指标（How to verify）

逐步校对原路径与回放路径的输出、状态和 flush 边界，再做 mixed/replay/flush 的真实 shape 微基准；按同卡前后置对照，固定生成设置做整批自然输出。记录显存、前缀命中和复用 token、抢占、吞吐、输出长度、P95 与同池盲评。测纯 Replay 内核收益时需固定前缀复用与调度分布，或把它们作为额外对照量。

## 实证案例与关联条目

[单卡消融与 Nsight 证据](../../cases/2026-12-08-gb300-caption-serving-ablation.md) · [服务调度与 Graph 档位](serving-admission-prefix-and-cuda-graph.md) · [Blackwell 量化适用边界](gpu-blackwell-precision-and-vlm-quant-tradeoffs.md)
