---
title: "NVIDIA RTX 5090 硬件约束档案"
domain: hardware
granularity: hardware
accelerator: gpu
chip: 5090
interconnect: [single-card, pcie]
status: seed
updated: 2026-12-08
tags: [hardware-profile, nvidia, gpu, 5090, blackwell]
sources: []
---

# NVIDIA RTX 5090 硬件约束档案

> **状态说明**：`seed` 种子卡。5090 是高带宽消费级 Blackwell 卡，**与数据中心 SXM/NVLink 卡（H100/GB300）的优化取舍差异极大**，切勿直接照搬数据中心多卡结论。

## 1. 计算与原生精度特性
- Blackwell 架构支持原生低精度计算（FP8 / FP4 等，需核对具体算子库如 FlashInfer / Cutlass / TensorRT-LLM / vLLM 在 sm_120 上的 kernel 适配成熟度）。
- 消费卡上常见问题不是“硬件不支持”，而是**特定框架版本对新 compute capability 的 kernel 回退或未调优**，务必看 Nsight 确认走到的是高效 kernel。

## 2. 显存容量与带宽特征
- **核心矛盾：GDDR7 显存带宽高，但单卡显存容量仅 32GB（极易先撞显存容量墙）**。
- 大模型部署时，权重量化（FP4 / INT4 / FP8）与 KV Cache 压缩的收益往往首先体现在**“能装下更大 Batch / 更长上下文，避免频繁 Preemption 或被迫切多卡 TP”**。

## 3. 互联拓扑与多卡扩展墙
- **最大硬红线：无 NVLink，卡间仅走 PCIe**（且常受限于主板 PCIe 通道拆分、CPU Root Complex 与 PCIe P2P/ACS 配置）。
- **并行选型反例预警**：在 H100/GB300 上很香的 TP=4/TP=8，在多卡 5090 上极易被 AllReduce 通信打垮；**能单卡量化放下优先做 DP，不得不拆卡时优先评估 PP vs 低 TP，并先查 `nvidia-smi topo -m` 和 PCIe ACS 状态**。

## 4. 执行模型、图捕获与 Host 耦合特征
- CUDA Graph 在中小 batch 收益明显，但需严控捕获档位数量以免吃掉宝贵的 32GB 显存。
- 多卡 5090 宿主机往往 CPU 核数/PCIe 拓扑复杂，务必配合 `playbooks/host-os-triage.md` 检查 NUMA 亲和与 PCIe Switch 位置。

## 5. Profiling 工具链与核心指标
- 主力工具：`nsys`、`ncu`、`nvidia-smi topo -m`。
- 必看指标：峰值显存余量、NCCL PCIe 通信占比、是否触发 P2P fallback 走 SHM/Host 内存。

## 6. 关联实证案例
- 精确筛选命令：`python scripts/query_kb.py --chip 5090`
- 查无收益反例：`python scripts/query_kb.py --chip 5090 --outcome no-gain`
