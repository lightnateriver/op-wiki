---
title: "8×GB300（SM103）多模态音视频 MoE DiT 训练的 FSDP2 选择性重算、可扩展显存段与 FA4 对齐消融"
domain: system
granularity: L4
accelerator: gpu
chip: gb300
interconnect: [nvlink, nvl72]
bottleneck: [memory-cap, compute, comm]
model_arch: [moe, dense, diffusion, audio]
hardware: "8× NVIDIA Blackwell Ultra（SM103 / GB300，2 节点 × 4 卡，单 NVLink 域；单卡实测 allocated 峰值可达 248.1 GiB）"
stack: "PyTorch FSDP2 / CUDA（SM103）/ flash-attn-4 4.0.0b24 / Triton / BF16 主干 + FP32 Router & AdamW"
os_env: "Linux 多节点分布式训练容器（2×4 torchrun）"
workload: "两套 8 卡 FSDP2（dp_shard=8, EP1, CP1）视频/音视频训练：A 组为 Dense（D=8576）与 MoE（1 Dense + 23 MoE, E128/K8, I800/I512）73 帧 OpenVid；B 组为 13B / 20B（16×120）/ 30B（L21, D2304, E256/K8/I1152）多模态音视频 DiT，覆盖 73 帧合成、真实变长 256p、OpenVid 真实视频与 121 帧（736×1280）合成长视频"
outcome: partial
status: verified
updated: 2026-12-09
tags: [gb300, sm103, fsdp2, sac, activation-checkpointing, expandable-segments, flash-attn-4, moe, dit, training]
sources: []
---

# 8×GB300（SM103）多模态音视频 MoE DiT 训练的 FSDP2 选择性重算、可扩展显存段与 FA4 对齐消融

## 一句话结论

在 8×SM103（GB300，2 节点 × 4 卡单 NVLink 域）FSDP2 多模态视频/音视频训练中，**单变量可复用增益**主要来自三类机制：（1）变长真实视频高显存水位下开启 `PYTORCH_ALLOC_CONF=expandable_segments:True` 消除分配重试风暴（20B MFU `3.96% → 33.35%`，相对未开启 `8.42×`；13B `13.80% → 36.44%`，相对未开启 `2.64×`）；（2）按算子实际分派精细配置选择性激活重算（Dense 复用 `matmul` 使合并 MFU `26.32% → 31.68%`、相对基线 `+20.36%`；MoE `I800` 隔层重算 `15.38% → 17.42%`、相对基线 `+13.26%`；30B 73 帧合成显式保留 `aten._grouped_mm.default` 使中位数 MFU `30.99% → 35.26%`、相对基线 `+13.78%`）；（3）针对 SM103 + BF16 + `flash-attn-4 4.0.0b24` 在 `head_dim=120` 反向的 CuTe 编译错误，采用反向 128 维工作区补齐与显式 `1/sqrt(120)` 缩放修复。13B / 20B / 30B 四场景端到端总表为**联合改动**（前反向 MFU 提升 `+13.78%` 至 `+91.78%`，整步加速 `1.098×` 至 `1.854×`），仅保留在本 L4 案例，不拆分为单项通用规律。

## 背景与计量协议

- **硬件与拓扑**：每组 8 卡由 2 节点 × 4 卡构成，位于同一 NVLink 域内，FSDP2 配置 `dp_shard=8, dp_replicate=1, EP=1, CP=1`，主干 BF16、Router 权重与梯度归约/优化器主权重采用 FP32。物理 HBM 总量与理论峰值带宽不在本轮单独实测，仅记录实测 allocated 显存高水位（最高达 `248.1 GiB/卡`）。
- **两套实测负载**：
  - **A 组（单变量同卡配对，T2V 骨干）**：`dense8576`（纯稠密）、`moe800`（1 Dense + 23 MoE, `E128/K8/I800`）与 `moe512`（仅将 `moe800` 专家宽缩窄为 `I512`），输入 73 帧 OpenVid latent + 在线文本编码；每轮 18 次 AdamW 更新，严格计时第 6–17 步，CUDA trace 单独采于计时窗外的第 18 步。
  - **B 组（多模态音视频 MoE DiT，13B / 20B / 30B）**：13B、20B（主干 `16 heads × head_dim=120`，原生基线因 FA4 反向编译错回退 SDPA）、30B（`L21, D2304, E256/K8/I1152`）；预热 10 步 + 正式计时 20 步，覆盖 4 个场景：① 73 帧合成音视频、② 真实变长 256p 音视频、③ OpenVid 真实视频、④ 121 帧（736×1280）合成长视频。
- **计量口径与防污染约束**：
  - **严格区分计时边界**：前反向 MFU 按计时窗内各步最慢 rank 的 F+B 临界时间之和为分母（有效 FLOPs 严格按真实文档长度与原生 120 维头宽核算，额外重算/填充不计入有效 FLOPs）；整步耗时单列，计自取包至优化器更新完成。
  - **同卡热态配对与防抖**：按有序 GPU UUID 锁定物理分配（同 NVLink 域两个 8 卡任务仍各自内算速度比）；排除首步编译与新分配冷首轮偏差，做热态交换顺序复跑并对照原生重复波动包络。
  - **诊断隔离与精度验收**：CUDA profiler 步与路由捕获步落在计时窗外；零初始化预测头在 Step 1 时无法充分暴露主干梯度，补采 Step 2 八卡平均 loss 绝对差 `Δloss`（取各模态与各对复跑最大值）；真实字幕在线文本编码锁定经校验 `tokenizer.json` 的 SHA-256，消除 HF processor 版本的逐条 token 数漂移，并逐卡核验文档 IDs、模态 token 数与输入特征探针。

## 瓶颈诊断证据

1. **`Profiler实证` · CUDA 独占时间排序与多流通信误判边界**：单卡 CUDA trace 中，多条流上并发执行的 `all-gather` 累计时间不能直接相加当作暴露通信等待；以单设备时间轴独占区间对通信、重算、注意力与专家计算排序后，仍需以真实整步同卡配对裁决，因为根据 Amdahl 定律，若某片段仅占整步比例 $f$，耗时归零的理论提速上限亦仅为 $1/(1-f)$（例如 3 ms 路由排序无法显著缩短 600 ms 整步）。
2. **`Profiler实证` · 选择性重算算子名不匹配**：PyTorch 常规 `checkpoint_save_ops=("matmul",)` 覆盖 `aten.mm / addmm / bmm / baddbmm`，但不覆盖自定义 indexed expert 内核（trace 中 23 层 MoE 触发 46 次专家前向即两次全算）以及 PyTorch 原生分组矩阵乘 **`aten._grouped_mm.default`**；想在 SAC 中保留专家投影必须显式扩展匹配规则或改用隔层重算。
3. **`Profiler实证` · 变长输入下的 `CUDACachingAllocator` 碎片重试风暴**：20B 在 73 帧合成输入上 MFU 达 `32.27%`，原策略直迁真实变长 256p 音视频时全部步均成功完成（无 fatal OOM），但 MFU 暴跌至 `3.96%` 且日志密集输出分配失败重试告警；开启 `PYTORCH_ALLOC_CONF=expandable_segments:True` 后，全 8 卡窗口末尾 `torch.cuda.memory_stats()["num_alloc_retries"]` 全部归 `0`，首次更新后在活张量态采 `memory_snapshot()` 观测到每 rank 均启用 7 个 `is_expandable` 段。
4. **`Profiler实证` · FSDP2 合并 FP32 Router 与 SAC 冲突**：将多个 FP32 router gate 合并进同一 FSDP 组时，SAC 反向触发缓存未命中，日志出现 `aten.view.default invocation index` 异常；保留嵌套 FP32 router 组与 root 的原分片策略可规避。
5. **`Profiler实证` · 失败候选前缀下界早停法**：30B 在 121 帧长视频开启 `attn + grouped_mm` 保留时，前 5 个计时步最慢 rank F+B 累计耗时已达 **`202.18 s`**（均 `40.44 s/step`），超过同卡原生基线完整 **20 步总耗时 `177.54 s`**（均 `8.88 s/step`），即使剩余 15 步耗时为零也无可能追平原生，按前缀下界早停并归档实测证据。

## 分步单变量消融与增益记录（Gain）

> 本表仅列具有明确单变量或算子级实证的保留项；所有百分比均显式标明对比分母。

| 编号 | 优化项（粒度） | 归因类型 | 关键变更（脱敏） | 关键指标变化（显式分母） | 显存 / 数值副作用 | 结论 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| G01 | Dense 选择性重算复用矩阵乘（L2） | `单变量` | `dense8576`（73 帧 OpenVid），在保留 `attention` 基础上增加 `"matmul"`（`aten.mm/addmm/bmm/baddbmm`） | 两轮热态速度比 **`1.042×` / `1.366×`**；合并 MFU **`26.32% → 31.68%`**（`+5.36 pp`，相对 `26.32%` **`+20.36%`**） | 单卡额外 allocated **`+20.4 GiB`**；loss 与梯度范数差落在 3 次原生复跑波动内 | 保留（Dense 通用） |
| G02 | MoE 隔层激活重算（L2） | `单变量` | `moe800`（`E128/K8/I800`，73 帧 OpenVid），因自定义 indexed expert 不在 `aten.mm` 内，仅对偶索引块启用重算 | 两轮热态速度比 **`1.220×` / `1.049×`**；合并 MFU **`15.38% → 17.42%`**（`+2.04 pp`，相对 `15.38%` **`+13.26%`**） | 单卡额外 allocated **`+22.8 GiB`**；第 2 轮梯度范数最大差 `0.000165`（原生复跑最大差 `0.000128`） | 保留为性能候选（受专家宽度边界约束，见 N01） |
| G03 | MoE 选择性重算显式保留 `aten._grouped_mm.default`（L2） | `单变量` / `Profiler实证` | 30B（`L21, D2304, E256/K8/I1152`，73 帧合成音视频），SAC 保留注意力与 `aten._grouped_mm.default` | 3 组同卡复跑中位数 MFU **`30.99% → 35.26%`**（`+4.27 pp`，相对 `30.99%` **`+13.78%`**）；整步 `2.824 → 2.572 s/step`（相对 `2.824 s` **`−8.92%`** / **`1.098×`**） | 峰值 allocated **`143.6 → 245.9 GiB`**（`+102.3 GiB`）；Step 2 `Δloss = 0` | 仅限 73 帧短定长保留（长/变长见 F03） |
| G04 | 启用 `PYTORCH_ALLOC_CONF=expandable_segments:True`（L2） | `单变量` / `Profiler实证` | 真实变长 256p 音视频高水位配置不变，仅启动前为两节点启用 CUDA 可扩展显存段 | **20B**：MFU **`3.96% → 33.35%`**（`+29.39 pp`，相对 `3.96%` **`8.42×`**；相对同批原生 SDPA `17.77%` **`+15.58 pp` / `+87.68%`**）；**13B**：MFU **`13.80% → 36.44%`**（`+22.64 pp`，相对 `13.80%` **`2.64×`** / **`+164.06%`**） | 全 8 卡 `num_alloc_retries = 0`，每 rank `memory_snapshot()` 确认 7 个 `is_expandable` 段；零数值副作用 | 保留（变长高水位必配） |
| G05 | SM103 FA4 `head_dim=120` 反向 128 维补齐修复（L3） | `单变量`（算子级） | 锁定 `SM103 + BF16 + flash-attn-4 4.0.0b24 + head_dim=120`，保留原生前向/LSE，反向工作区零填充至 128、显式设 `softmax_scale=1/sqrt(120)` 并裁回梯度；另备 Triton 批量行拷贝 | 解锁原生编译失败的 FA4 反向；变长 `(11, 129, 385)` `16×120` 与 FP64 对拍 `output/dq/dk/dv` 通过 `rel L2 ≤ 0.0125, max_abs ≤ 0.03`；Triton 补零/裁剪与 `F.pad` 逐位一致 | 增加反向 128 维临时拷贝显存；20B 端到端 Step 2 `Δloss` 为 `6.82×10⁻⁸` 至 `4.56×10⁻⁷`（相对原生 SDPA） | 保留（限定精确栈版本；`fused_copy` 相对 `F.pad` 暂无独立端到端 A/B） |

## 四场景 × 三模型（13B / 20B / 30B）端到端总表（联合改动，仅留 L4）

> **归因声明**：下表 12 格均为各场景下验证通过的端到端组合配置（如 20B 联合了 `pad120` SDPA→FA4 + SAC + `retain` + `expandable_segments`；30B 真实/121 帧联合了 `attn + retain` + `expandable_segments`；13B 联合了隔层/选择性重算 + `retain` + `expandable_segments`），属于 **`联合改动`**，**严禁将下表整格增益拆分归因给单个技术页**。其中：前反向 MFU 按最慢 rank F+B 窗口核算；整步耗时从取包计到优化器更新完成；`Δloss` 为第 2 步 8 卡平均 loss 绝对差最大值（`0` 表示该步记录均值相同）。所有增减幅百分比均以该格基线值为分母。

| 场景 | 模型 | 前反向 MFU（基线 → 优化，显式分母相对变化） | 单卡峰值显存（GiB） | 整步耗时（秒/步，相对基线降幅 / 倍率） | 第 2 步 `Δloss` | 备注（已确认策略组成） |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 73 帧合成音视频 | 13B | `29.39% → 34.69%`（`+5.30 pp`, **`+18.03%`**） | `97.3 → 232.8`（`+135.5`） | `1.904 → 1.656`（**`−13.03%`**, `1.150×`） | `0` | `联合改动` |
| 73 帧合成音视频 | 20B | `24.66% → 32.27%`（`+7.61 pp`, **`+30.86%`**） | `117.6 → 235.5`（`+117.9`） | `2.622 → 2.172`（**`−17.16%`**, `1.207×`） | `6.82×10⁻⁸` | `联合改动`（含 `pad120` FA4 修复，基线为 SDPA） |
| 73 帧合成音视频 | 30B | `30.99% → 35.26%`（`+4.27 pp`, **`+13.78%`**） | `143.6 → 245.9`（`+102.3`） | `2.824 → 2.572`（**`−8.92%`**, `1.098×`） | `0` | `attn + grouped_mm`（3 组复跑中位数） |
| 真实变长 256p 音视频 | 13B | `27.64% → 36.44%`（`+8.80 pp`, **`+31.84%`**） | `98.4 → 242.4`（`+144.0`） | `2.599 → 2.005`（**`−22.85%`**, `1.296×`） | `0` | `联合改动`（隔层重算 + `attn` + `retain` + `expandable_segments`） |
| 真实变长 256p 音视频 | 20B | `17.28% → 33.14%`（`+15.86 pp`, **`+91.78%`**） | `118.8 → 248.1`（`+129.3`） | `5.290 → 2.854`（**`−46.05%`**, `1.854×`） | `4.56×10⁻⁷` | `联合改动`（同配置另组独立同卡复测为 `17.77% → 33.35%`，不混算） |
| 真实变长 256p 音视频 | 30B | `30.91% → 35.32%`（`+4.41 pp`, **`+14.27%`**） | `145.2 → 207.5`（`+62.3`） | `4.120 → 3.469`（**`−15.80%`**, `1.188×`） | `0` | `联合改动`（`attn + retain` + `expandable_segments`，重算专家 GEMM） |
| OpenVid 真实视频 | 13B | `27.75% → 36.59%`（`+8.84 pp`, **`+31.86%`**） | `97.1 → 241.5`（`+144.4`） | `2.698 → 1.973`（**`−26.87%`**, `1.367×`） | `0` | `联合改动` |
| OpenVid 真实视频 | 20B | `17.96% → 33.11%`（`+15.15 pp`, **`+84.35%`**） | `116.7 → 247.7`（`+131.0`） | `5.085 → 2.807`（**`−44.80%`**, `1.812×`） | `2.34×10⁻⁷` | `联合改动`（含 `pad120` FA4 修复，基线为 SDPA） |
| OpenVid 真实视频 | 30B | `29.78% → 35.30%`（`+5.52 pp`, **`+18.54%`**） | `142.0 → 201.4`（`+59.4`） | `4.184 → 3.442`（**`−17.73%`**, `1.216×`） | `0` | `联合改动`（`attn + retain` + `expandable_segments`，重算专家 GEMM） |
| 121 帧合成长视频 | 13B | `39.68% → 49.41%`（`+9.73 pp`, **`+24.52%`**） | `97.7 → 238.5`（`+140.8`） | `5.702 → 4.581`（**`−19.66%`**, `1.245×`） | `0` | `联合改动` |
| 121 帧合成长视频 | 20B | `32.69% → 43.42%`（`+10.73 pp`, **`+32.82%`**） | `118.0 → 246.5`（`+128.5`） | `8.675 → 6.519`（**`−24.85%`**, `1.331×`） | `1.51×10⁻⁷` | `联合改动`（含 `pad120` FA4 修复，基线为 SDPA） |
| 121 帧合成长视频 | 30B | `39.35% → 47.84%`（`+8.49 pp`, **`+21.58%`**） | `144.2 → 206.2`（`+62.0`） | `9.206 → 7.525`（**`−18.26%`**, `1.223×`） | `0` | `联合改动`（`attn + retain` + `expandable_segments`；F+B 20 步原生 `177.54 s`） |

## 尝试但无收益 / 失败回滚记录（No-Gain & Failed/Reverted）

| 编号 | 尝试的优化项（归因） | 结果 | 实测指标变化（显式分母） | 为什么没收益 / 失败根因 | 是否已反哺 Wiki / L0 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| N01 | 窄专家 MoE（`moe512`, `I512`）隔层激活重算 · `单变量` | `no-gain` | 两轮热态速度比 **`1.010×` / `0.851×`**（方向反转）；合并 MFU `20.39% → 18.82%`（相对 `20.39%` **`−7.70%`**）；额外 allocated **`+20.8 GiB`** | 仅将专家中间维由 `I800` 缩窄为 `I512`，单层专家计算占比缩小，跳过半数层重算的算力节省不足以覆盖 `+20.8 GiB` 显存驻留与基线波动；沿用原生全层重算 | [FSDP2 SAC 与可扩展显存段](../wiki/system/gpu-fsdp2-sac-and-expandable-segments.md) |
| N02 | MoE `E128/K8` 窄键 `uint8` 稳定路由排序替代 `int64` 排序 · `单变量` | `no-gain` | `I800`/`I512` 在 `rows > 8192` 大包上全 rank `order/counts/offsets` 逐元素完全一致；未形成可保留的整步提速 | 路由排序在整步中的时间占比极小，受 Amdahl $1/(1-f)$ 上限约束，微算子改进难以在整步同卡配对中突破噪声门槛 | [FSDP2 SAC 与可扩展显存段](../wiki/system/gpu-fsdp2-sac-and-expandable-segments.md) · [推理 L0](../playbooks/inference-triage.md) |
| N03 | `moe800`（`E128/K8/I800`）块级参数保留 `retain-blocks` · `单变量` | `no-gain` | 两轮热态速度比 **`1.009×` / `0.914×`**；合并 MFU `15.38% → 14.79%`（相对 `15.38%` **`−3.84%`**）；额外 allocated **`+26.0 GiB`** | 8 卡同 NVLink 域 FSDP2 默认异步 `all-gather` 已较好重叠，暴露等待有限；额外驻留 `+26.0 GiB` 未分片权重未获整步净收益 | [FSDP2 SAC 与可扩展显存段](../wiki/system/gpu-fsdp2-sac-and-expandable-segments.md) · [GB300 档案](../wiki/hardware/nvidia-gb300.md) |
| F01 | `moe512`（`E128/K8/I512`）块级参数保留 `retain-blocks` · `单变量` | `reverted` | 两轮热态速度比 **`0.882×` / `0.775×`**（两轮一致退化）；合并 MFU `20.39% → 16.81%`（相对 `20.39%` **`−17.56%`**）；额外 allocated **`+17.8 GiB`** | 同 N03，在窄专家、通信非主导瓶颈配置下保留未分片权重引入显著显存与访存副作用，整步明确变慢 | [FSDP2 SAC 与可扩展显存段](../wiki/system/gpu-fsdp2-sac-and-expandable-segments.md) · [GB300 档案](../wiki/hardware/nvidia-gb300.md) |
| F02 | 合成定长高水位策略直迁真实变长视频（未开 `expandable_segments`） · `单变量` | `failed` | 20B 真实 256p MFU 从合成的 `32.27%` 暴跌至 **`3.96%`**（相对同批原生 SDPA `17.77%` **`−77.72%`**）；13B 仅 **`13.80%`**（相对原生 `27.64%` **`−50.07%`**）；日志频现分配重试告警 | 真实视频每步每卡文档长度动态变化，高显存水位下默认 `CUDACachingAllocator` 固定段碎片化触发反复重试停顿，虽未硬 OOM 但 F+B 耗时膨胀一个数量级 | [FSDP2 SAC 与可扩展显存段](../wiki/system/gpu-fsdp2-sac-and-expandable-segments.md) · [Host L0](../playbooks/host-os-triage.md) · [推理 L0](../playbooks/inference-triage.md) |
| F03 | 30B 真实变长/121 帧长视频保留 `aten._grouped_mm.default` 激活 · `单变量` | `reverted` | 真实 256p 与 OpenVid 反向直接 **OOM**；121 帧长视频前 5 计时步即耗 **`202.18 s`**（已超原生完整 20 步 `177.54 s`，单步均耗时 `> 4.55×` 原生） | 专家激活显存随 `有效视频行数 × top_k × expert_dim` 急剧膨胀（30B `K=8, I=1152`），73 帧已达 `245.9 GiB`，遇到变长长包或 121 帧立刻冲破容量或陷入分配重试；改为允许重算专家矩阵乘后峰值降至 `201.4–207.5 GiB` | [FSDP2 SAC 与可扩展显存段](../wiki/system/gpu-fsdp2-sac-and-expandable-segments.md) · [GB300 档案](../wiki/hardware/nvidia-gb300.md) |
| F04 | SM103 + BF16 + `flash-attn-4 4.0.0b24` 原生运行 `head_dim=120` 反向 · `单变量` | `failed` | 前向可跑，反向预处理直接抛 CuTe `cute.copy` predicate shape 编译错误，迫使基线回退 SDPA | 该库版本 SM103 BF16 反向 CuTe 拷贝模板要求头宽满足对齐约束（如 128），120 维触及谓词形状错误；由 G05 修复 | [SM103 FA4 头宽对齐修复](../wiki/system/gpu-sm103-fa4-head-dim-alignment.md) · [GB300 档案](../wiki/hardware/nvidia-gb300.md) |
| F05 | FSDP2 合并多个 FP32 Router Gate 组并与 SAC 混用 · `Profiler实证` | `reverted` | 选择性重算反向触发 cache miss，日志报 `aten.view.default invocation index` 错位 | 合并多个 FP32 router 参数破坏了前向与重算间 `aten.view.default` 的调用索引匹配；`retain_blocks` 须保持嵌套 FP32 router 组与 root 原策略不变 | [FSDP2 SAC 与可扩展显存段](../wiki/system/gpu-fsdp2-sac-and-expandable-segments.md) |

## 提炼的可复用规律与反哺清单

- **硬件档案卡更新（去重复用）**：复用既有 [NVIDIA GB300 硬件约束档案](../wiki/hardware/nvidia-gb300.md)，增量补录 SM103 FA4 `head_dim=120` 反向 CuTe 限制、高显存变长训练碎片重试与 `expandable_segments` 实测、及 2×4 NVLink 域 FSDP2 `retain-blocks` 无收益/负优化边界，不新建重复硬件卡。
- **正向与边界双路沉淀**：
  - 新建 L2 技术页 [FSDP2 选择性激活重算、块级参数保留与 CUDA 可扩展显存段调优边界](../wiki/system/gpu-fsdp2-sac-and-expandable-segments.md)（严格仅将单变量/Profiler 实证项标为 `verified`，并与 RTX 5090 多进程 `per_process_memory_fraction` 重试风暴建立「条件 A vs 条件 B」场景分界）；
  - 新建 L3 技术页 [Blackwell SM103 上 FlashAttention-4 非 128 对齐头宽反向修复与精度护栏](../wiki/system/gpu-sm103-fa4-head-dim-alignment.md)。
- **L0 排查树更新**：向 [Host CPU/内存/OS 排查树](../playbooks/host-os-triage.md) 反哺变长高水位训练未硬 OOM 却因 `CUDACachingAllocator` 重试风暴暴跌的诊断路径与测量隔离误判；向 [推理排查树](../playbooks/inference-triage.md) 补写 `num_alloc_retries` 的条件 B（变长高水位训练 `expandable_segments`）及多流累计通信/Amdahl 微占比误判。
- **脱敏与噪音过滤声明**：本案例已过滤内部模型与框架代号、特定 git SHA 与内部数据集命名、基准测试适配补丁/日志校验与模型配方锁定胶水脚本、及特定存储路径与平台下发包装逻辑，仅保留脱敏后的模型规格、通用机制与可复现性能边界。
