---
title: "NVIDIA GB300 硬件约束档案"
domain: hardware
granularity: hardware
accelerator: gpu
chip: gb300
interconnect: [single-card, nvl72, nvlink, ib]
status: seed
updated: 2026-12-09
tags: [hardware-profile, nvidia, gpu, gb300, blackwell-ultra, grace, sm103, fsdp2, fa4, expandable-segments]
sources:
  - cases/2026-12-08-gb300-caption-serving-ablation.md
  - cases/2026-12-09-gb300-fsdp2-moe-dit-training-ablation.md
---

# NVIDIA GB300 硬件约束档案

> **状态说明**：`seed` 种子卡。GB300（Blackwell Ultra + Grace ARM64 CPU + NVL72 机柜级互联域）的架构拐点与传统 8 卡 x86 节点有本质区别，请持续用实测数据更新本卡。

## 1. 计算与原生精度特性
- Blackwell Ultra 原生支持 **FP4（NVFP4）与 FP8** 高吞吐计算，低精度算子密度远高于 Hopper。
- 实测量化时需同时关注精度守恒与框架/TRT-LLM/FlashInfer 对 NVFP4 kernel 的版本支持度。
- **实测软件路径（单变量）**：单卡 TP1、Linux ARM64、vLLM 0.31.0 / CUDA 13.0 下，日志确认 MLP E4M3 用 CUTLASS FP8，校准的 gate/up NVFP4 用过 CuTeDSL 与原生 CUTLASS。相同 NVFP4 权重固定 8 层时原生 CUTLASS 较 CuTeDSL 获益，选择边界见 [Blackwell 精度与 VLM 量化](../inference/gpu-blackwell-precision-and-vlm-quant-tradeoffs.md)。
- **SM103 训练注意力算子边界（单变量）**：在 `SM103 (compute capability 10.3) + BF16 + flash-attn-4 4.0.0b24` 上，非 128 对齐头宽（实测 `16 heads × head_dim=120`）的 FA4 原生前向可运行，但反向预处理触发 CuTe `cute.copy` 谓词形状编译错误而迫使原生基线退回 SDPA；需仅在反向工作区将 `(q, k, v, out, dout)` 零填充至 128 维、显式锁定 `softmax_scale=1/sqrt(120)` 并将梯度裁回 120 维（通过 FP64 对拍 `rel L2 ≤ 0.0125`，详见 [SM103 FA4 头宽对齐修复](../system/gpu-sm103-fa4-head-dim-alignment.md)）。

## 2. 显存容量与带宽特征
- 超大容量 HBM3e 与超高带宽极大放宽了单卡/机柜级权重与 KV Cache 容量上限，也推高了 Decode 阶段从 Memory-BW-bound 转为 Compute-bound 的 Batch 拐点。
- **典型 `no-gain` 预警**：原本在 80GB 卡上为了省显存或避开跨机通信而做的折中技巧，在 GB300 上可能不再必要甚至引入额外开销。
- **单卡服务容量实测（单变量）**：共享前缀命中 63.61% 且零抢占时，显存预算 30%→80%，引擎可分配 KV 从约 2.87M→9.00M token，吞吐未提高。零命中且经常抢占时，在另一组对照中 30%→40% 消除了抢占并提高吞吐。两个容量值为该服务在引擎日志中的 KV 配额，物理 HBM 容量与带宽不在此试验中测量。
- **高水位变长训练碎片重试实测（单变量 / Profiler实证）**：8×SM103（2 节点 × 4 卡）FSDP2 多模态 MoE DiT 训练实测单卡 allocated 高水位可达 `201.4–248.1 GiB`（不推断物理 HBM 总量/带宽）。在真实变长视频推近容量上限时，默认 `CUDACachingAllocator` 固定段池即使未报 fatal OOM 也会因反复分配重试将 MFU 压至 `3.96%`（20B）与 `13.80%`（13B）；单变量开启 `PYTORCH_ALLOC_CONF=expandable_segments:True` 后，20B 恢复至 `33.35%`（相对 `3.96%` `8.42×`）、13B 升至 `36.44%`（相对 `13.80%` `2.64×`），全 8 卡 `num_alloc_retries=0` 且每 rank 观测到 7 个 `is_expandable` 段。此外，30B MoE（`K=8, I=1152`）在 73 帧合成上保留 `aten._grouped_mm.default` 已达 `245.9 GiB`，直迁真实变长或 121 帧长视频会触发反向 OOM 或前 5 步耗时超原生 20 步，须放弃专家激活保存（详见 [FSDP2 选择性重算与可扩展显存段](../system/gpu-fsdp2-sac-and-expandable-segments.md)）。

## 3. 互联拓扑与多卡扩展墙
- **核心优势：机柜级超大 NVLink Domain（NVL72）**，突破了传统 8 卡机内通信边界。
- 对超大参数 **MoE 模型** 的 Expert Parallelism（EP）和大尺度 **PD 分离** 极其友好；All2All 通信策略和路由负载均衡的调优优先级远高于传统 8 卡集群。
- **2×4 单 NVLink 域 FSDP2 通信重叠实测（单变量）**：在 2 节点 × 4 卡同 NVLink 域 FSDP2（`dp_shard=8, EP1, CP1`）训练中，若默认异步 `all-gather` 已与计算高度重叠（如 `moe800` / `moe512`），盲目关闭 `reshard_after_forward` 全块保留权重（`retain-blocks`）会多占 `17.8–26.0 GiB/卡` 且合并 MFU 反降 `−3.84%` / `−17.56%`；不可把 CUDA trace 多流累计 `all-gather` 时间当成暴露通信等待。同 NVLink 域内两个 8 卡任务仍应在各自分配的有序 GPU UUID 内独立配对算速度比。

## 4. 执行模型、图捕获与 Host 耦合特征
- **Host 侧是 Grace ARM64 CPU + 高速 NVLink-C2C 互联**：
  - 必须注意 **ARM64 生态兼容性、64KB vs 4KB 页大小、Grace NUMA 拓扑**（参见 `playbooks/host-os-triage.md`）；
  - GPU 算力极强，单步执行极快，**任何微小的 Python 调度、Tokenizer、数据加载或同步点都会被放大成显著的 GPU 空转（Launch-bound / CPU-bound）**。
- **Graph/Host 启动检查**：权重格式切换后隔离编译缓存，检查产物布局和实际 Graph 模式，再跑正式样本。共享环境按设备核对计算进程与实测区间，同时检查容器内可见性、占用和最后请求完成时间。参见 [Host L0](../../playbooks/host-os-triage.md)。

## 5. Profiling 工具链与核心指标
- 主力工具：`nsys`、`ncu`、`nvidia-smi topo -m`。
- 必看指标：GPU Timeline 空隙（Host 下发是否跟得上）、NVLink All2All 负载均衡度（MoE 热点专家长尾）、FP4/FP8 Tensor Core 实际利用率。

## 6. 关联实证案例与技术页
- 实证案例：[单卡 GB300 图像描述服务消融](../../cases/2026-12-08-gb300-caption-serving-ablation.md) · [8×GB300 FSDP2 多模态 MoE DiT 训练消融](../../cases/2026-12-09-gb300-fsdp2-moe-dit-training-ablation.md)
- 关联技术页：[准入、前缀与 CUDA Graph](../inference/serving-admission-prefix-and-cuda-graph.md) · [混合 GDN/Attention 的 ReplaySSM Decode](../inference/gpu-gdn-replayssm-decode.md) · [Blackwell 精度路径与 VLM 量化权衡](../inference/gpu-blackwell-precision-and-vlm-quant-tradeoffs.md) · [FSDP2 选择性重算与可扩展显存段](../system/gpu-fsdp2-sac-and-expandable-segments.md) · [SM103 FA4 头宽对齐修复](../system/gpu-sm103-fa4-head-dim-alignment.md)
- 精确筛选命令：`python scripts/query_kb.py --chip gb300`
- 查无收益反例：`python scripts/query_kb.py --chip gb300 --outcome no-gain`
