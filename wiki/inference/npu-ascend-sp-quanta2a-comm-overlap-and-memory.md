---
title: "Ascend NPU 序列并行量化 All-to-All 流水、异步队列限流与显存治理"
domain: inference
granularity: L2
accelerator: [npu, cpu]
chip: [910b, arm64]
interconnect: [hccs]
bottleneck: [comm, launch-bound, memory-cap, cpu-bound]
model_arch: [diffusion, audio, vlm]
hardware: "8x Ascend 910B3 (64 GiB HBM/card, HCCS) + ARM64 Linux Host"
stack: "PyTorch 2.10.0 + torch_npu 2.10.0.post4 + CANN 9.1.0 + HCCL"
os_env: "Linux aarch64 (containerized, TASK_QUEUE_ENABLE=2, expandable_segments:True)"
status: verified
updated: 2026-12-08
tags: [910b, hccs, hccl, all-to-all, sequence-parallel, sdma, task-queue, memory-pool, overlap, diffusion]
sources:
  - cases/2026-12-08-ascend-910b3-multimodal-dit-av-inference-ablation.md
  - cases/2026-12-08-ascend-910b3-dit-roofline-and-no-gain-attempts.md
---

# Ascend NPU 序列并行量化 All-to-All 流水、异步队列限流与显存治理

## 一句话结论
> 在 8× Ascend 910B3（HCCS，SP=8）长序列扩散推理中，采用 **先量化后 All-to-All + Scale 尾部打包（砍 2,000 次小通信）+ 3 段 `(2,3,2)` 头切分流水 + SDMA 通信 + 请求级 NPU 缓存 + 纯 CPU 噪声预采样重叠**，可将 8 卡 `Free` 空隙压至 `< 0.1%`、暴露通信缩至 `~0.95 s/20 步`；但在 `TASK_QUEUE_ENABLE=2` 下必须严格遵守 **仅静态缓冲池快路径允许 `lag=0`、动态分配回退路径强制 `lag>=1` 且多 shape 通信池设 LRU 上限**，否则会触发 `+13.6 GiB` 显存暴涨与跨请求 `NPUWorkspaceAllocator` OOM 宕机。

## 适用前提（When to use）
- **主导瓶颈**：多卡序列并行（SP=8）下 `hcom_alltoall` 暴露通信高（`comm`）、高频小算子/同步造成 Host 下发空隙（`launch-bound`），或多分辨率常驻服务面临双池显存碎片与 OOM 风险（`memory-cap`）。
- **模型与负载特征**：长序列多头 Attention（如 56 头分摊到 8 卡每卡 7 头、`S=10K–115K`）、含多子模型（Text VLM + DiT + Video/Audio VAE）的在线常驻推理服务。
- **生效前置条件**：机内 HCCS 高速域互联、单卡 HBM 具备足够余量容纳核心子模型常驻（64 GiB 级）；开启 `TASK_QUEUE_ENABLE=2` 与 `expandable_segments:True`。

## 多硬件与平台适配矩阵（Hardware Matrix）

| 平台 / 芯片 | 对应实现或关键开关 | 实证状态 | 典型收益与拐点 | 平台特有坑点 / 无收益边界 |
| :--- | :--- | :--- | :--- | :--- |
| Ascend 910B3 (`910b`, 8× HCCS `392 GB/s`) | 先 INT8 量化 Q/K + Scale 尾打包 + `(2,3,2)` 3 段头切分流水 + 默认 **SDMA** + 静态池 `lag=0` / 回退 `lag>=1` + LRU 池（`max=2`） + 纯 CPU 线程重叠 | `verified` | Scale 打包单次 A2A `-0.134 ms` & HBM `-1.06 GiB`；`(5,2)→(2,3,2)` 暴露 `K0` `33.7→15.2 ms/step`（E2E `-0.33 s`）；请求缓存压 `Free` `22–30→1.5–2.8 ms/step`（`-0.40 s`）；静态池 `lag=0` `-0.076 s`；CPU 噪声预采样 `-0.152 s`（bit-exact） | **`O` 输出 INT8 压缩仅省 `-0.025 s`**（HCCS 非线速瓶颈）；`HCCL AIV` 争抢 Text AIV（`+0.205 s`）；动态路径用 `lag=0` 致显存 `+6–15.4 GiB` + 耗时翻倍 + 跨请求 OOM `SIGABRT`；单卡次流并发 Audio/Video VAE 致 Audio 慢 `12.4×` |
| Ascend 910C / 950 (`910c / 950`, HCCS / RoCE) | 同类 QuantA2A 流水与队列/双池治理原则 | `hypothesis` | HCCS 带宽与核配比不同，头切分段数与 TDP 切分需实测重标 | 弱互联/跨机 RoCE 下 `O` INT8 压缩可能由 `no-gain` 转为正收益，须实测 |
| NVIDIA GPU (`h100 / gb300` NVLink vs `5090` PCIe) | Ring/Ulysses SP + NCCL + CUDA Stream + Allocator | `hypothesis` | 无 `TASK_QUEUE_ENABLE=2` 与独立 `NPUWorkspaceAllocator` 双池机制；5090 无 NVLink 切忌照搬 SP8 All-to-All | 仅“按静态/动态池分离限流”“多 shape 池设 LRU”“纯 CPU 重叠替代满载次流”为跨平台通用原则 |

## 核心优化机制（单变量与 Profiler 实证）
1. **Scale 尾部打包 + `(2,3,2)` 三段头切分通信流水（单变量实证）**：
   - 将每个 128-token 块的 FP32 scale 按 32B 对齐打包进 INT8 Q/K 张量的 12 个尾部扩展行（仅增 `+0.19%` 传输量），**单请求直接消除 2,000 次独立 `A2A(Q_s/K_s)` 集合通信**（8 卡 SDMA A2A 单次 `0.577 → 0.443 ms`，显存 `-1.06 GiB`）。
   - 将每卡 7 个局部头由 `(5,2)` 拆为 **`(2,3,2)`** 三段异步 `V→Q→K` 与 `O` 流水，把首段等待 `A2A(K0)` 暴露通信从 `33.7 → 15.2 ms/step`（均分端到端 `-0.330 s`）。
2. **异步发射队列分级限流（`lag=0` 仅限静态池，动态路径强制 `lag>=1`）**：
   - 在复用预分配静态缓冲池的 `PIPE` 快路径下，移除 1,000 次 per-block `Event.synchronize()`（`lag=0`）可 bit-exact 省 `-0.076 s` 且零显存膨胀；
   - 在每层动态分配中间张量的回退路径下，**必须强制 `lag >= 1`**，否则 `TASK_QUEUE_ENABLE=2` 会把 50 层动态临时张量同时堆入队列，导致单卡显存暴涨 `+6–15.4 GiB`、单步耗时翻倍，并在多请求时饿死 CANN `NPUWorkspaceAllocator` 引发全机 `SIGABRT`。
3. **常驻化 + 阈值跳释 + 有界 LRU 通信池 + 请求级 NPU 缓存（Profiler 实证）**：
   - 消除 `leaf_level` CPU offload（原占文本编码 `83.6%` / `3,252 ms`）与 0-byte 释放的 `gc.collect + empty_cache`（`1.2–2.2 s → 0.001 s`，当 `reserved < 54 GiB` 时跳过）。
   - 多分辨率常驻服务的静态 A2A 通信池采用 **有界 LRU（默认 `max=2`）**，防止 14+ 个 shape 累计泄漏 `3.83 GiB/卡`（实测 25 连续异形请求稳定控在 `≤ 1.05 GiB`）。
   - 将 RoPE 表、local span、padding 掩码与链式校验结果缓存在 NPU 请求级上下文，消除每步 50-block 校验循环与 7 次隐式 NPU-CPU 同步（8 卡 `Free` 空隙 `22–30 → 1.5–2.8 ms/step`，`-0.40 s/req`）。
4. **纯 CPU 线程预采样重叠（单变量 `-0.152 s`，100% bit-exact）**：
   - 在 Text 编码（`~1.2 s`）窗口内用独立 CPU 线程按严格 RNG 顺序预采样高斯噪声（`Prepare 0.167 → 0.042 s`）；**防踩坑**：仅在目标尺寸非 `None` 且参考图尺寸满足空间压缩倍率整除时触发，避免缩放不匹配白消费 `generator` 状态导致种子漂移，异常路径必须取消并清理 future。

## 何时别用与无收益场景（When NOT to use / No-Gain）

### 无明显收益场景（No-Gain）
- **在机内 8× HCCS（`392 GB/s`）上对 Attention 输出 `O` 做 INT8 All-to-All 压缩**：传输量减半（`-48.44%`），但 20 步 DiT 仅省 **`-0.025 s`** 且损画质（PSNR `-0.73 ~ -2.5 dB`）；暴露耗时源自尾段同步屏障与跨卡核微差而非带宽。关联实证：[910B3 屋顶线与无收益复盘](../../cases/2026-12-08-ascend-910b3-dit-roofline-and-no-gain-attempts.md)。
- **拆分 `to_out` 线性层重叠最后一段 `O2` All-to-All**：端到端仅 `-0.065 s`（噪声内），拆小矩阵的计算开销抵消了通信隐藏。
- **跨机型固定写死节点专属 TDP 非均匀序列切分**：同机标定可再抠 `-0.20 ~ -0.34 s`，但换机后收益不确定且多占 `1.06 GiB` 显存，多机部署建议保持 8 卡均分。

### 负优化与副作用（Regression / Pitfalls）
- **全局 `HCCL_OP_EXPANSION_MODE=AIV` 导致多阶段 AIV 核争抢**：虽在纯 DiT 省 `-0.391 s`，但在并发 VLM 文本编码阶段争抢 AIV 核致反退 **`+0.205 s`**；配合异步流水应坚持默认 **SDMA**。
- **单卡满载阶段用次流并发另一子模型（Audio VAE ∥ Video VAE）**：Rank 0 共享 AI Core 争抢导致 AudioDecode 从 `0.13 → 1.61 s`（`12.4×` 恶化）、Video VAE 从 `2.86 → 3.15 s`，E2E 反慢 `+0.057 s`。
- **将单图 VAE Tile 合批编码直接用于多帧视频参考（`T > 1`）或激进拉高解码批度至 `B=7`**：多帧视频参考合批直接触发 OOM（必须守卫 `pixels.shape[2] == 1`）；解码 `B=7` 显存暴涨 `+5.44 GiB` 且速度反退 `+0.08 s`。
- **非均衡 `(2,4,1)` 头切分**：试图缩小最后一段 `O2` 通信，反而破坏 20 AIC 核尾波均衡，E2E 慢 `+0.195 s` 且 PSNR 跌至 `28.98 dB`。
- **多形状服务未做 `pad >= 256` K/V 切片保护**：量化 Attention 核要求 `S_kv_padded - S_real < 256`，跨分辨率/时长服务有 ~90% 形状会直接报错，必须在调用前将 K/V/ks 切至 `((S_real + 255) // 256) * 256`。

## 验证方式与观测指标（How to verify）
- **必看指标**：8 卡 `Free` 空隙（`ms/step`）、`Communication (Not Overlapped)`、多卡 `max(peak_reserved)` 与 `npu-smi` 物理显存差值、多形状连续 20+ 请求后的静态缓冲池条数与显存占用、端到端耗时及 1-step 多形状边界通过率。
- **Profiler 证据**：在 `torch_npu.profiler` Timeline 上应确认 `A2A(V/Q/K)` 与 `QKV MatMul / Attention` 高度重叠、SDMA 通道无 AIV 争抢、以及无周期性数百毫秒的 Host/Allocator 卡顿。

## 实证案例与关联条目
- 关联硬件卡：[Ascend 910B 硬件约束档案](../hardware/ascend-910b.md)
- 关联算子页：[Ascend 910B 稠密 INT8-PV Attention、K-Group 重缩放与 Ascend C 算子融合](npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md)
- L0 排查树：[推理延迟与吞吐排查决策树](../../playbooks/inference-triage.md)
- 正向实证：[8×Ascend 910B3 多模态音视频扩散模型全链路多步消融复盘](../../cases/2026-12-08-ascend-910b3-multimodal-dit-av-inference-ablation.md)
- 无收益/反例实证：[8×Ascend 910B3 长序列稠密扩散推理屋顶线与无收益/回滚尝试复盘](../../cases/2026-12-08-ascend-910b3-dit-roofline-and-no-gain-attempts.md)
