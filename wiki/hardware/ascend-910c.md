---
title: "Ascend 910C 硬件约束档案"
domain: hardware
granularity: hardware
accelerator: npu
chip: 910c
interconnect: [hccs, roce]
status: seed
updated: 2026-12-11
tags: [hardware-profile, ascend, npu, 910c]
sources:
  - cases/2026-12-11-ascend-w8a8-gemm-three-platform-boundaries.md
---

# Ascend 910C 硬件约束档案

> **状态说明**：`seed` 种子卡，请在具体整机/模组形态（单卡、多卡、超节点形态）与对应 CANN / MindIE / vLLM-Ascend 版本实测后持续补齐定量约束。

## 1. 计算与原生精度特性
- 相对 910B 在算力、片内/显存规模与互联能力上代际升级；注意核对当前 CANN 版本对目标低精度算子（INT8 / FP8 / BF16 等）及融合算子的实际支持成熟度，不要把 910B 的老版本手工规避方案直接套用，也不要默认全部低精度算子已达理论峰值。

## 2. 显存容量与带宽特征
- 更高显存容量与带宽会改变 Prefill/Decode 瓶颈拐点和最大并发批大小；从 910B 迁移过来的 `max_num_seqs`、`max_num_batched_tokens` 与 KV 预留比例必须重测，不可沿用旧值。

## 3. 互联拓扑与多卡扩展墙
- 关注机内 HCCS 与超节点/跨机互联拓扑差异（先跑 `npu-smi info -t topo` 确认）；对于 MoE 模型的 EP / TP 组合与通信计算重叠（All2All / AllReduce overlap），需单独实测拐点。

## 4. 执行模型、图捕获与 Host 耦合特征
- 重点跟踪 CANN / `torch_npu` / `vllm-ascend` 的图捕获（ACL Graph）、算子融合与异步下发特性迭代；同时核查配套 Host CPU（ARM64/x86）的 NUMA 绑核与 Tokenizer/调度进程是否成为新瓶颈。

## 5. Profiling 工具链与核心指标
- 主力工具：`msprof`、`torch_npu.profiler`、`npu-smi`。
- 重点关注：算力提升后 Host 调度/Launch 占比是否反而放大（Compute/BW 变快后常暴露 CPU 瓶颈）。

## 6. 关联实证案例
- 精确筛选命令：`python scripts/query_kb.py --chip 910c`
- 查无收益反例：`python scripts/query_kb.py --chip 910c --outcome no-gain`

## 2026-12-11补充：已有局部W8A8实测

本卡整体仍为seed；新增历史案例仅补充9392配置/CANN9.2.1/torch_npu2.10 post7的固定W8A8合同、28个实际输入投影回放点与7个完整模型格，另一最大例未完成。该范围不能认证全部910C规格、其他SDK或其他融合核。默认仍为原V1对照。参见[GEMM三平台案例](../../cases/2026-12-11-ascend-w8a8-gemm-three-platform-boundaries.md)和[测量边界](../system/npu-performance-measurement-and-evidence.md)。
