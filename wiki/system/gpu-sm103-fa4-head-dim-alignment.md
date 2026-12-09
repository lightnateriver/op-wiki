---
title: "Blackwell SM103 上 FlashAttention-4 非 128 对齐头宽反向修复与精度护栏"
domain: system
granularity: L3
accelerator: gpu
chip: gb300
interconnect: [single-card, nvlink, nvl72]
bottleneck: [compute, memory-bw]
model_arch: [moe, dense, diffusion, audio]
hardware: "8× NVIDIA GB300（SM103，compute capability 10.3，2 节点 × 4 卡单 NVLink 域）"
stack: "PyTorch FSDP2 / CUDA（SM103）/ flash-attn-4 4.0.0b24 / CuTe / Triton / BF16"
os_env: "Linux 分布式训练容器"
status: verified
updated: 2026-12-09
tags: [gb300, sm103, flash-attn-4, fa4, head-dim, cute, triton, attention, backward, training]
sources:
  - cases/2026-12-09-gb300-fsdp2-moe-dit-training-ablation.md
---

# Blackwell SM103 上 FlashAttention-4 非 128 对齐头宽反向修复与精度护栏

## 一句话结论
> 在 NVIDIA Blackwell Ultra（`SM103 / GB300`）+ `BF16` + `flash-attn-4 4.0.0b24` 组合下，非 128 对齐头宽（实测 `16 heads × head_dim=120`）的 FA4 前向可正常执行，但反向预处理会触发 CuTe `cute.copy` 谓词形状编译错误而迫使训练回退 SDPA；通过**保留原生 120 维前向/LSE 与模型权重，仅在反向工作区将 `(q, k, v, out, dout)` 零填充至 128 维、显式传入 `softmax_scale = 1 / sqrt(120)` 并将 `(dq, dk, dv)` 裁回 120 维**（可选 Triton 批量行拷贝），可在不改变有效 FLOPs 口径的前提下打通 FA4 反向并通过 FP64 对拍验收。

## 适用前提（When to use）
- **主导瓶颈**：长序列多模态/视频 Transformer 训练中注意力回退 SDPA 后成为核心 `compute` / `memory-bw` 瓶颈。
- **精确版本与几何护栏**：仅对实测命中的精确组合启用拦截——`compute_capability == (10, 3)`（SM103）、`dtype == torch.bfloat16`、`flash-attn-4 == 4.0.0b24`、`head_dim == 120` 且 `(q, k, v, out, dout)` 形状一致；其余头宽、精度、架构或库版本必须原样走原生路径或重新验证。
- **生效前置条件**：已保留原始 CuTe 报错现场，并用原生 SDPA 建立可复现的同输入基线与数值参考。

## 多硬件与平台适配矩阵（Hardware Matrix）

| 平台 / 芯片 | 对应实现或关键开关 | 实证状态 | 典型收益与拐点 | 平台特有坑点 / 无收益边界 |
| :--- | :--- | :--- | :--- | :--- |
| NVIDIA GB300 (`gb300`, `SM103`) | `flash-attn-4 4.0.0b24` BF16 反向工作区 120→128 补齐 + 显式 `softmax_scale=1/sqrt(120)` + 梯度裁回（可选 Triton 批量行拷贝） | `verified`（算子级修复与精度对拍） | 解锁原生报错的 `head_dim=120` FA4 训练反向；FP64 对拍 `rel L2 ≤ 0.0125, max_abs ≤ 0.03` 通过；20B 端到端 Step 2 较原生 SDPA `Δloss = 6.82×10⁻⁸` 至 `4.56×10⁻⁷` | 20B 最终表的高 MFU 增益含 SAC/`retain`/`expandable_segments` 联合改动，不可全归功本补丁；`fused_copy` 相对 `F.pad` 暂无独立端到端提速数据 |
| NVIDIA H100 (`h100`, `SM90`) / RTX 5090 (`5090`, `SM120`) | 对应架构的 FlashAttention 2/3/4 原生路径 | `hypothesis` | 未在 SM90/SM120 实测 `flash-attn-4 4.0.0b24` 的 `head_dim=120` 反向 | 拦截器须显式校验 `get_device_capability == (10, 3)`，禁止跨架构静默启用 |
| Ascend NPU (`910b / 910c / 950`) | CANN FusionAttention 算子 | 不适用 | — | CUDA / CuTe / Triton 路径完全不迁移 |

## 核心修复机制与精度护栏（单变量实证）

1. **前向零侵入**：保持模型投影矩阵、120 维原生 FA4 前向输出与 LSE 张量完全不变；有效 FLOPs 严格按真实头宽 `120` 核算，不把反向 8 维零填充算作模型算力。
2. **反向显式锁定 `softmax_scale`（最关键护栏）**：当 `kwargs.get("softmax_scale")` 为空时，**必须在补零前按原始 `q.shape[-1] == 120` 显式设为 `1 / math.sqrt(120)`**；若漏传而让反向内核从补齐后的 128 维张量反推默认 `1 / sqrt(128)`，前向 LSE 与反向缩放因子失配会造成静默梯度错误。
3. **反向工作区对齐与裁剪**：
   - 将 `(q, k, v, out, dout)` 尾维零填充 8 个元素至 `128` 维送入原生 FA4 反向；
   - 反向输出 `(dq, dk, dv)` 裁回前 `120` 维并确保连续布局（`contiguous()`）；
   - 因尾 8 维输入与梯度全为 `0`，对点积注意力分数、Softmax 权重及前 120 维梯度无数学贡献。
4. **可选 Triton 2D Grid 批量行拷贝**：用单个 Triton kernel（2D grid：`[cdiv(total, 2048), num_tensors]`）一次发射打包搬运 5 个 120→128 补零张量或 3 个 128→120 裁剪张量；在 `53 × 16 × 120` BF16 测试中与 `F.pad` 补零/切片**逐位完全相等**（`torch.equal` 为 `True`）。

## 何时别用与无收益场景（When NOT to use / No-Gain）

### 无明显收益场景（No-Gain）
- **模型头宽已对齐原生支持宽度（如 `head_dim=64 / 128`）**：无编译错误，拦截器直接透传原生反向，无需任何拷贝开销。
- **纯推理 / 无反向传播场景**：实测该版本 `flash-attn-4 4.0.0b24` 在 SM103 BF16 上**原生 `head_dim=120` 前向已可直接运行**，仅反向触发 CuTe 谓词报错；推理侧勿额外补齐。
- **升级新版 `flash-attn-4` 已原生支持 SM103 非 128 头宽反向时**：升级后应直接跑 FP64 对拍并移除工作区补齐补丁，避免白付拷贝显存与带宽。
- **单独假设 Triton `fused_copy` 必比 `F.pad` 带来显著整步加速**：当前仅验证了 Triton 批量拷贝与 `F.pad` 的逐位等价与端到端接入，未测得二者之间的独立整步 A/B 差值，不可夸大融合拷贝的整步贡献。

### 负优化与副作用（Regression / Pitfalls）
- **漏传 `softmax_scale = 1 / sqrt(120)`**：引发前反向缩放因子静默不一致，破坏训练收敛。
- **反向瞬时显存放大**：每层反向额外暂存 5 个 128 维输入拷贝与 3 个 128 维梯度输出；在单卡高显存水位（如接近 248 GiB）下须与选择性激活重算及 `expandable_segments` 联合评估峰值预算。
- **伪归因风险**：将 20B 从原生 SDPA 切到 FA4（含本补丁）并叠加 SAC / `retain` / `expandable_segments` 后的四场景大幅 MFU 提升（见案例总表）全部归因于本算子补丁属严重伪归因；跨注意力后端对比时必须显式声明后端变更并附完整数值验收。

## 关键配置与落地要点
- 在模型构建前于独立进程安装一次补丁，并内置硬断言检查 `(10, 3)`、`bfloat16`、库版本与输入几何一致性，防静默错配。
- 实际端到端训练跑完一次更新后，核对拦截器记录的调用次数、`heads` 与 `largest_row_count`，确认反向确实走过修复路径而非回退到其他后端。

## 验证方式与观测指标（How to verify）
- **算子级 FP64 精度门禁**：使用变长不等长文档（实测 `(11, 129, 385)`，`16 heads × 120`，BF16）与显式 FP64 参考注意力逐一比对 `output / dq / dk / dv`，核验 `relative L2 ≤ 0.0125`、`max_abs ≤ 0.03` 且全有限。
- **Triton 拷贝逐位核验**：使用固定随机种子核对 5 张量 `120→128` 补零与 3 张量 `128→120` 裁剪与 `torch.nn.functional.pad` 逐位完全相等（`torch.equal`）。
- **端到端训练验收**：零初始化预测头在 8 卡训练中额外采集 Step 2 平均 loss 绝对差 `Δloss`（20B 四场景实测 `6.82×10⁻⁸` 至 `4.56×10⁻⁷`）及未裁剪梯度范数。

## 实证案例与关联条目
- 关联硬件卡：[NVIDIA GB300 硬件约束档案](../hardware/nvidia-gb300.md)
- 关联技术页：[FSDP2 选择性激活重算与 CUDA 可扩展显存段](gpu-fsdp2-sac-and-expandable-segments.md)
- 关联 L0 排查树：[Host CPU/内存/NUMA/OS 排查树](../../playbooks/host-os-triage.md) · [推理延迟与吞吐排查树](../../playbooks/inference-triage.md)
- 实证案例：[8×GB300 FSDP2 多模态 MoE DiT 训练消融](../../cases/2026-12-09-gb300-fsdp2-moe-dit-training-ablation.md)
