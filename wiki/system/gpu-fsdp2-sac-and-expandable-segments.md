---
title: "FSDP2 选择性激活重算、块级参数保留与 CUDA 可扩展显存段调优边界"
domain: system
granularity: L2
accelerator: gpu
chip: [gb300, 5090]
interconnect: [nvlink, nvl72, single-card]
bottleneck: [memory-cap, compute, comm]
model_arch: [moe, dense, diffusion, audio]
hardware: "8× NVIDIA GB300（SM103，2 节点 × 4 卡单 NVLink 域）；对照 8× RTX 5090（PCIe，32 GB）多进程分配重试场景"
stack: "PyTorch FSDP2 / CUDA CUDACachingAllocator（PYTORCH_ALLOC_CONF=expandable_segments:True）/ BF16 主干 + FP32 Router"
os_env: "Linux 多节点分布式容器（2×4 torchrun）"
status: verified
updated: 2026-12-09
tags: [fsdp2, activation-checkpointing, sac, expandable-segments, cuda-allocator, moe, grouped-mm, memory-fragmentation, gb300, 5090]
sources:
  - cases/2026-12-09-gb300-fsdp2-moe-dit-training-ablation.md
  - cases/2026-12-08-rtx5090-video-vlm-pipeline-ablation.md
---

# FSDP2 选择性激活重算、块级参数保留与 CUDA 可扩展显存段调优边界

## 一句话结论
> 在大显存 GPU（如 8×GB300 / SM103 单 NVLink 域）的 FSDP2 多模态 Dense/MoE 训练中，利用高显存余量做**选择性激活重算（SAC）**可显著提升 MFU（Dense 复用 `matmul` 相对基线 `+20.36%`；MoE `I800` 隔层重算 `+13.26%`；30B 73 帧显式保留 `aten._grouped_mm.default` `+13.78%`），但**变长视频高水位下必须单变量启用 `PYTORCH_ALLOC_CONF=expandable_segments:True`** 才能避免默认分配器碎片重试把 MFU 拖垮至 `< 4%`；而块级参数保留（`reshard_after_forward=False`）与窄专家隔层重算在通信已重叠或专家计算占比较低时反而**无收益甚至负优化**。本文 `verified` 结论严格限定于单变量与 Profiler 实证项，多开关联合收益仅留 L4 案例。

## 适用前提（When to use）
- **主导瓶颈**：训练前反向被**重算开销（`compute`）**或**变长打包触发的显存分配重试风暴（`memory-cap`）**主导，且单卡仍有可观的物理显存余量。
- **模型与负载特征**：PyTorch FSDP2 训练的 Dense 或 MoE DiT/Transformer 骨干（尤其存在变长视频/音视频打包、高 `top_k × expert_dim` 激活增长的场景）。
- **生效前置条件**：已用同卡热态配对与窗口外单步 CUDA trace 确认重算或分配重试占比；确认 MoE 实际执行的算子分派名（自定义 indexed kernel vs `aten._grouped_mm.default`）。

## 多硬件与平台适配矩阵（Hardware Matrix）

| 平台 / 芯片 | 对应实现或关键开关 | 实证状态 | 典型收益与拐点 | 平台特有坑点 / 无收益边界 |
| :--- | :--- | :--- | :--- | :--- |
| NVIDIA GB300 (`gb300`, SM103, 2×4 NVLink 域) | SAC 匹配 `matmul` / `aten._grouped_mm.default` 或隔层重算；变长高水位开 `PYTORCH_ALLOC_CONF=expandable_segments:True` | `verified`（单变量项） | 变长 256p 开 `expandable_segments`：20B MFU `3.96%→33.35%`（`8.42×`）、13B `13.80%→36.44%`（`2.64×`），全卡 `retries=0`；`dense8576` `save-matmul` `+20.36%`；`moe800` 隔层 `+13.26%`；30B 73 帧 `attn+gmm` `+13.78%` | `moe512` 隔层重算双向反转（`−7.70%`）；`moe800`/`moe512` `retain-blocks` 反降 `−3.84%`/`−17.56%`；30B 真实/121 帧留 `gmm` 触发反向 OOM 或前 5 步耗 `202.18 s`（> 原生 20 步 `177.54 s`）；合并 FP32 router 组触发 SAC `aten.view.default` cache miss |
| NVIDIA RTX 5090 (`5090`, 32 GB, PCIe) | 多进程共卡推理控制 `per_process_memory_fraction` | `verified`（条件 A 分配重试对照） | 将过紧配额 `0.195` 调宽至 `0.225–0.235`，`num_alloc_retries` 归零，消除 `5–26 s` 尖刺、ViT 耗时 `−61.8%` | 与 GB300 单进程变长高水位碎片属不同根因（见下方场景分界）；32 GB 容量紧张，不直接外推高显存保留策略 |
| NVIDIA H100 (`h100`, NVLink) | FSDP2 SAC + `expandable_segments:True` | `hypothesis` | 80 GB 显存下高水位拐点更早到达，需独立重测 | 禁止照搬 GB300 `200–248 GiB` 级别激活/权重保留组合 |
| Ascend NPU (`910b / 910c / 950`) | `torch_npu` 显存分配与重算策略 | `hypothesis` | 分配器机制与算子分派名不同 | 禁止照搬 CUDA `CUDACachingAllocator` 与 `aten._grouped_mm` 结论 |

## 核心单变量与 Profiler 实证机制

### 1. `CUDACachingAllocator` 重试风暴的场景分界（条件 A vs 条件 B）
- **条件 A（多进程共卡硬配额过紧 · 5090 实证）**：多进程共享 32 GB 卡时，单进程 `per_process_memory_fraction` 压得过低，即使整卡空闲 `> 20 GiB` 也会触发反复重试（`5–26 s` 尖刺）；解法是放宽进程配额并释放中间张量，详见 [RTX 5090 档案](../hardware/nvidia-5090.md)。
- **条件 B（单进程变长高水位碎片化 · GB300 实证）**：真实变长视频每步每卡文档长度动态变化，当 SAC/参数保留将单卡 allocated 推近容量上限（如 `235–248 GiB`）时，默认固定段池产生碎片并触发反复 `cudaMalloc` 重试与同步回收——**所有更新仍能跑完不报 fatal OOM，但 MFU 断崖暴跌**。
  - **单变量对照（20B 真实变长 256p，配置完全固定）**：未开启时 MFU 仅 **`3.96%`** 且日志频报分配重试；仅在 `torchrun` 前设置 `PYTORCH_ALLOC_CONF=expandable_segments:True`，同卡复测恢复至 **`33.35%`**（相对 `3.96%` 提升 **`+29.39 pp` / `8.42×`**；相对同批原生 SDPA `17.77%` 提升 **`+15.58 pp` / `+87.68%`**），8 张卡 `num_alloc_retries` 全部归 **`0`**，每 rank 观测到 **7 个 `is_expandable` 段**。
  - **单变量对照（13B 同一真实变长 256p）**：启用后 MFU 从 **`13.80%`** 升至 **`36.44%`**（相对 `13.80%` 提升 **`+22.64 pp` / `2.64×`** / **`+164.06%`**）。

### 2. 选择性激活重算（SAC）必须按实际分派算子名与专家宽度定制
- **Dense 骨干复用 `"matmul"`（`单变量`）**：在 `checkpoint_save_ops=("attention",)` 基础上追加 `"matmul"`（覆盖 `aten.mm / addmm / bmm / baddbmm`）。`dense8576`（73 帧 OpenVid）两轮热态配对速度比 **`1.042×` / `1.366×`**，合并 MFU **`26.32% → 31.68%`**（相对 `26.32%` **`+20.36%`**），单卡额外 allocated `+20.4 GiB`，数值误差落在 3 次原生复跑波动内。
- **MoE 区分自定义 kernel 与 `aten._grouped_mm.default`（`单变量` / `Profiler实证`）**：
  - 若 MoE 走自定义 indexed expert kernel，该算子落在 PyTorch `"matmul"` 组之外（trace 显示 23 层 MoE 触发 46 次前向）。对 `moe800`（`E128/K8/I800`）采用偶索引块隔层重算（`alternate-checkpoint`），两轮热态速度比 **`1.220×` / `1.049×`**，合并 MFU **`15.38% → 17.42%`**（相对 `15.38%` **`+13.26%`**），额外 allocated `+22.8 GiB`（注：第 2 轮梯度范数最大差 `0.000165` 微超原生复跑最大差 `0.000128`，标注为性能候选）。
  - 若 MoE 走 PyTorch 原生 grouped GEMM，其在 SAC 拦截层记作 **`aten._grouped_mm.default`**，需显式加入 `ACTIVATION_SAVE_OP_GROUPS`。30B（`L21, D2304, E256/K8/I1152`）在 73 帧合成音视频上保留注意力与 `aten._grouped_mm.default`，3 组复跑中位数 MFU **`30.99% → 35.26%`**（相对 `30.99%` **`+13.78%`**），整步 `2.824 → 2.572 s`（相对 `2.824 s` **`−8.92%`**），allocated 峰值 `143.6 → 245.9 GiB`，Step 2 `Δloss = 0`。

### 3. FSDP2 块级参数保留（`reshard_after_forward=False`）与 Router 分组约束
- **条件分界**：是否保留块级未分片权重取决于**真实暴露的 backward `all-gather` 等待**与**显存余量**——在 8 卡 NVLink 通信已重叠的小/窄 MoE 上直接关闭 `reshard_after_forward` 反呈无收益或负优化（见下节）；仅在放弃高膨胀 `grouped_mm` 激活保存的大参数长/变长场景（如 30B 真实/121 帧）中，将 `attn` 保留、`retain` 与 `expandable_segments` 联合使用才将峰值压回 `201.4–207.5 GiB` 并获得端到端收益（属 L4 联合改动，迁移前须单变量或按配置重测）。
- **FP32 Router 分组红线**：调整 `ShardUnit` 保留 backbone block 时，**嵌套的 FP32 router 组与 root 必须维持原 FSDP 策略**；若将多个 FP32 router gate 合并进同一 FSDP 组并与 SAC 混用，会在反向触发 `aten.view.default invocation index` 缓存未命中。

## 何时别用与无收益场景（When NOT to use / No-Gain）

### 无明显收益场景（No-Gain）
- **窄专家 MoE 隔层激活重算（`gb300` / `moe512`, `I512` · `单变量`）**：与 `moe800` 仅差专家宽度（`I800 → I512`），隔层重算两轮速度比 **`1.010×` / `0.851×`** 方向反转，合并 MFU `20.39% → 18.82%`（相对 `20.39%` **`−7.70%`**），额外占显存 `+20.8 GiB`。窄专家单层重算占比缩小，额外显存驻留抵消算力节省；须沿用原生全层重算。
- **NVLink 异步通信已重叠的 MoE 开启全块 `retain-blocks`（`gb300` / `moe800` · `单变量`）**：两轮速度比 **`1.009×` / `0.914×`**，合并 MFU `15.38% → 14.79%`（相对 `15.38%` **`−3.84%`**），额外占显存 `+26.0 GiB`。多流累计 `all-gather` 时间不等于关键路径暴露等待。
- **MoE 路由窄键 `uint8` 稳定排序替代 `int64` 排序（`gb300` / `E128/K8` · `单变量`）**：在 `rows > 8192` 大包上与原生 `order/counts/offsets` 逐元素等价，但受 Amdahl $1/(1-f)$ 占比受限，未获整步可保留收益。

### 负优化与副作用（Regression / Pitfalls）
- **`moe512` 全块 `retain-blocks` 一致变慢（`单变量`）**：两轮速度比 **`0.882×` / `0.775×`**，合并 MFU `20.39% → 16.81%`（相对 `20.39%` **`−17.56%`**），额外占显存 `+17.8 GiB`。
- **合成定长高水位策略直迁真实变长输入（未开 `expandable_segments`）**：20B MFU 由 `32.27%` 骤降至 **`3.96%`**（相对同批原生 SDPA `17.77%` **`−77.72%`**），13B 仅 **`13.80%`**（相对原生 `27.64%` **`−50.07%`**）。
- **大参数 MoE 在变长/长序列上保留 `aten._grouped_mm.default` 激活**：激活量按 `有效视频行数 × top_k × expert_dim` 急剧扩张，30B（`K=8, I=1152`）在 73 帧已达 `245.9 GiB`，迁至真实 256p / OpenVid 直接反向 **OOM**，迁至 121 帧长视频前 5 步即耗 **`202.18 s`**（超原生完整 20 步 `177.54 s`）。
- **FSDP2 合并多个 FP32 router 组 + SAC**：反向触发 `aten.view.default invocation index` backward cache miss。

## 关键配置与落地要点
1. **合并而非覆盖分配器环境变量**：导入训练代码前读取既有 `PYTORCH_ALLOC_CONF`（或旧 `PYTORCH_CUDA_ALLOC_CONF`），去除旧 `expandable_segments:*` 项后追加 `expandable_segments:True`，并落盘记录全 rank 一致的最终值。
2. **先单后合、显存吃紧先降专家激活**：新模型/新数据上按 `attn` → `gmm` / `half` → `retain` 逐项试探；遇到长序列或变长高水位，优先放弃 `aten._grouped_mm.default` 激活保存、缩小重算覆盖层数，再结合 `expandable_segments` 复测。
3. **只修改独立 backbone block 的 `reshard_after_forward`**：保持嵌套 FP32 router 组与 root 原分片配置不变。

## 验证方式与观测指标（How to verify）
- **分配器实证**：在首次带计时更新后、**模型与优化器仍存活时**执行 `torch.cuda.memory_snapshot()` 统计本地 rank `is_expandable` 段数；窗口收尾校验全部 rank `torch.cuda.memory_stats()["num_alloc_retries"] == 0`、`num_ooms == 0`，并并列记录 `peak_allocated` 与 `peak_reserved`。
- **防抖与前缀早停**：按有序 GPU UUID 同卡热态交换顺序复跑（排除首步编译、新分配冷首轮、CUDA profiler 与路由捕获步）；若同卡同输入候选前 $k$ 步累计最慢 rank F+B 时间已超原生完整窗总时间，可早停并报告 MFU 上界。
- **输入与数值校验**：零初始化预测头须补采 Step 2 loss/权重分片；真实字幕在线编码须锁定 `tokenizer.json` SHA-256 并逐卡校验文档 IDs 与模态 token 数。

## 实证案例与关联条目
- 关联硬件卡：[NVIDIA GB300 硬件约束档案](../hardware/nvidia-gb300.md) · [NVIDIA RTX 5090 硬件约束档案](../hardware/nvidia-5090.md)
- 关联 L0 排查树：[Host CPU/内存/NUMA/OS 排查树](../../playbooks/host-os-triage.md) · [推理延迟与吞吐排查树](../../playbooks/inference-triage.md)
- 关联技术页：[SM103 FA4 非 128 对齐头宽反向修复](gpu-sm103-fa4-head-dim-alignment.md)
- 正向与反例实证：[8×GB300 FSDP2 多模态 MoE DiT 训练消融](../../cases/2026-12-09-gb300-fsdp2-moe-dit-training-ablation.md) · [8×RTX 5090 视频与 VLM 管线消融（条件 A 分配重试）](../../cases/2026-12-08-rtx5090-video-vlm-pipeline-ablation.md)
