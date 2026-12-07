---
title: "NVIDIA GB300 硬件约束档案"
domain: hardware
granularity: hardware
accelerator: gpu
chip: gb300
interconnect: [nvl72, nvlink, ib]
status: seed
updated: 2026-12-08
tags: [hardware-profile, nvidia, gpu, gb300, blackwell-ultra, grace]
sources: []
---

# NVIDIA GB300 硬件约束档案

> **状态说明**：`seed` 种子卡。GB300（Blackwell Ultra + Grace ARM64 CPU + NVL72 机柜级互联域）的架构拐点与传统 8 卡 x86 节点有本质区别，请持续用实测数据更新本卡。

## 1. 计算与原生精度特性
- Blackwell Ultra 原生支持 **FP4（NVFP4）与 FP8** 高吞吐计算，低精度算子密度远高于 Hopper。
- 实测量化时需同时关注精度守恒与框架/TRT-LLM/FlashInfer 对 NVFP4 kernel 的版本支持度。

## 2. 显存容量与带宽特征
- 超大容量 HBM3e 与超高带宽极大放宽了单卡/机柜级权重与 KV Cache 容量上限，也推高了 Decode 阶段从 Memory-BW-bound 转为 Compute-bound 的 Batch 拐点。
- **典型 `no-gain` 预警**：原本在 80GB 卡上为了省显存或避开跨机通信而做的折中技巧，在 GB300 上可能不再必要甚至引入额外开销。

## 3. 互联拓扑与多卡扩展墙
- **核心优势：机柜级超大 NVLink Domain（NVL72）**，突破了传统 8 卡机内通信边界。
- 对超大参数 **MoE 模型** 的 Expert Parallelism（EP）和大尺度 **PD 分离** 极其友好；All2All 通信策略和路由负载均衡的调优优先级远高于传统 8 卡集群。

## 4. 执行模型、图捕获与 Host 耦合特征
- **Host 侧是 Grace ARM64 CPU + 高速 NVLink-C2C 互联**：
  - 必须注意 **ARM64 生态兼容性、64KB vs 4KB 页大小、Grace NUMA 拓扑**（参见 `playbooks/host-os-triage.md`）；
  - GPU 算力极强，单步执行极快，**任何微小的 Python 调度、Tokenizer、数据加载或同步点都会被放大成显著的 GPU 空转（Launch-bound / CPU-bound）**。

## 5. Profiling 工具链与核心指标
- 主力工具：`nsys`、`ncu`、`nvidia-smi topo -m`。
- 必看指标：GPU Timeline 空隙（Host 下发是否跟得上）、NVLink All2All 负载均衡度（MoE 热点专家长尾）、FP4/FP8 Tensor Core 实际利用率。

## 6. 关联实证案例
- 精确筛选命令：`python scripts/query_kb.py --chip gb300`
- 查无收益反例：`python scripts/query_kb.py --chip gb300 --outcome no-gain`
