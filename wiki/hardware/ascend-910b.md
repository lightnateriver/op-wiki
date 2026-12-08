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
- **精度注意点**：无原生 FP8 Tensor 单元，低比特推理通常围绕 **BF16/FP16、W8A8（INT8）或 W8A16** 展开；实测 `TorchNPU 2.10.0.post4 / CANN 9.1` 扩散主线即为 INT8 线性与 BF16 接口，切勿直接照搬 NVIDIA H100/GB300 的 FP8 量化、CUDA FP8 wire、Sage 算子或 SM120 CTA/L2 经验（后端组合联合收益仅保留在 L4 案例）。

## 2. 显存容量与带宽特征
- 不同子型号存在显存容量差异（常见 32GB / 64GB 档位），做大并发或长上下文部署前必须核对具体 SKU 的 HBM 容量与带宽。
- **子型号证据边界（复用本卡 `chip: 910b`，整体保持 `seed`）**：8×910B3（64 GiB）的三种 VAE 后端组件与 VC+融合组合、8×910B1（64 GiB）的共享 FP16 存储配对分别记录在多模态扩散案例中；外部工作簿的 910B2 标签缺完整运行指纹，**禁止混算 910B1 / 910B2 / 910B3 速度倍率**，未确认的 Host/拓扑/带宽数值留待实测。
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
- **显存与进程观测口径**：driver 占用、PyTorch `allocated/reserved` 与进程 `RSS/PSS` 需各自独立核对，worker 退出后非零驱动基线不自动等于显存泄露；不依赖 CUDA 的通用排空与 OOM 诊断见 [扩散容量与测量](../inference/diffusion-capacity-and-measurement.md)。

## 6. 关联实证案例与技术页
- 多步消融实证：[多模态扩散推理的并行、显存、通信与流式解码多步复盘](../../cases/2026-12-08-multimodal-diffusion-multihardware-ablation.md)
- 关联技术页：[扩散容量与测量](../inference/diffusion-capacity-and-measurement.md) · [扩散 packed 通信与分片输出](../inference/diffusion-packed-communication-and-sharded-output.md)（910B 为 `hypothesis`）
- 精确筛选命令：`python scripts/query_kb.py --chip 910b`
- 查无收益反例：`python scripts/query_kb.py --chip 910b --outcome no-gain`
