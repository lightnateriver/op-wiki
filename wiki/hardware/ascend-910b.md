---
title: "Ascend 910B 硬件约束档案"
domain: hardware
granularity: hardware
accelerator: npu
chip: 910b
interconnect: [hccs, roce]
status: seed
updated: 2026-12-08
tags: [hardware-profile, ascend, npu, 910b]
sources:
  - cases/2026-12-08-multimodal-diffusion-multihardware-ablation.md
---

# Ascend 910B 硬件约束档案

> **状态说明**：`seed` 种子卡，后续请按你实际使用的具体子型号（如 910B2 / 910B3 / 910B4）与 CANN 版本补齐实测阈值。

## 1. 计算与原生精度特性
- **核心架构**：AI Core 采用 **Cube（矩阵）+ Vector（向量）分离** 与 **AICPU** 协同模型；算子调度对 Cube/Vector 流水线重叠敏感。
- **精度注意点**：无原生 FP8 Tensor 单元，低比特推理通常围绕 **BF16/FP16、W8A8（INT8）或 W8A16** 展开；切勿直接照搬 NVIDIA H100/GB300 的 FP8 量化结论。

## 2. 显存容量与带宽特征
- 不同子型号存在显存容量差异（常见 32GB / 64GB 档位），做大并发或长上下文部署前必须核对具体 SKU 的 HBM 容量与带宽。
- Decode 阶段同样受 HBM 带宽约束，同时需关注算子下发与小 kernel 碎片开销。

## 3. 互联拓扑与多卡扩展墙
- 机内常见 **HCCS** 全互联/环状拓扑（视整机形态），跨机常见 **RoCE**；通信集合栈为 **HCCL**。
- 实测并行策略时需用 `npu-smi info -t topo` 核对物理互联拓扑，避免跨非直连拓扑盲目拉高 TP。

## 4. 执行模型、图捕获与 Host 耦合特征
- 推理图优化主要涉及 **ACL Graph / GE 图模式 / CANN 算子融合**，注意动态 shape 触发图重编译或回退，以及落回 **AICPU** 导致的整条流水线同步阻塞。
- 常见配套 **鲲鹏 ARM64（多 NUMA 节点）**，务必结合 `playbooks/host-os-triage.md` 核查 **NUMA 亲和绑核、64KB vs 4KB 页大小、多线程争抢**。

## 5. Profiling 工具链与核心指标
- 主力工具：`msprof`、`torch_npu.profiler`、`npu-smi info`。
- 必看指标：Cube Active、Vector Active、AICPU 耗时占比、HCCL 通信占比、Host 下发空隙（Task Wait）。

## 6. 关联实证案例
- 精确筛选命令：`python scripts/query_kb.py --chip 910b`
- 查无收益反例：`python scripts/query_kb.py --chip 910b --outcome no-gain`


## 7. 本轮子型号与证据边界（不新建同芯片卡）
- 复用本卡`chip: 910b`，整体仍为`seed`，不以局部实测宣称整个系列验证完成。8卡910B3/64GiB的三种VAE后端组件和VC＋融合组合，与8卡910B1/64GiB的共享FP16存储配对分别见[总案例](../../cases/2026-12-08-multimodal-diffusion-multihardware-ablation.md)；工作簿的910B2标签无完整运行指纹，不能混算B1/B2/B3速度。
- 已测TorchNPU2.10.0.post4/CANN9.1环境下主线是INT8线性与BF16接口；CUDA FP8 wire、Sage算子及SM120 CTA/L2经验不能直接迁移。后端组合的联合收益仅保留案例；[容量与测量](../inference/diffusion-capacity-and-measurement.md)整理不依赖CUDA的诊断步骤。
- driver占用与PyTorch allocated/reserved、进程RSS/PSS各自核对，worker退出后非零驱动基线不自动是泄露；未确认的Host/拓扑/带宽数值不填。
