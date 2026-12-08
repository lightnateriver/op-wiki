---
title: "8×Ascend 910B3 长序列稠密扩散推理屋顶线与无收益/回滚尝试复盘"
domain: inference
granularity: L4
accelerator: [npu]
chip: [910b]
interconnect: hccs
bottleneck: [compute, memory-bw, comm, memory-cap]
model_arch: [diffusion, audio, vlm]
hardware: "8x Ascend 910B3 (64 GiB HBM/card, 20 Cube / 40 AIV, HCCS) + ARM64 Linux Host"
stack: "PyTorch 2.10.0 + torch_npu 2.10.0.post4 + CANN 9.1.0 + triton-ascend 3.2.2"
os_env: "Linux aarch64 (containerized)"
workload: "50-layer multimodal audio-video DiT (56 heads x D=128, S_padded=49,152, SP=8, 20 full dense steps, 0 DiT Cache) + 50L VLM TP8 + Tiled Video/Audio VAE"
outcome: no-gain
status: verified
updated: 2026-12-08
tags: [910b, 910b3, roofline, no-gain, l0c, hccs, int8-a2a, stream-contention, critical-path, diffusion]
sources: []
---

# 8×Ascend 910B3 长序列稠密扩散推理屋顶线与无收益/回滚尝试复盘

## 背景与核心问题
- 在 8× Ascend 910B3（64 GiB HBM / 20 Cube / 40 AIV / HCCS `392 GB/s`）上，将 50 层多模态音视频 DiT（`S_padded=49,152`，SP=8，20 步严格全稠密去噪，PSNR > 30 dB）从 `68.435 s` 压至 `43.177 s`（最快 `42.921 s`）后，针对“继续压缩至 `<30 s`”目标展开了多轮硬件屋顶线测算与单变量无收益/负优化验证。
- 本案例专门沉淀**在 910B3 上被实测证伪或无端到端收益的典型直觉优化**，以及**为何纯稠密 20 步推理存在不可逾越的硬件屋顶线**，防止跨项目重复踩坑。

## 瓶颈诊断证据：8×910B3 稠密 20 步硬件屋顶线分解
基于最终稠密交付态 Level 1 `PipeUtilization` Profiling（Rank 0 稳态单步 `1.891 s`，8 卡 `Free` 空隙已压至 `< 0.1%`）：

| 端到端阶段 / 算子模块 | 20 步实测耗时 | 占比 | 910B3 硬件实测利用率与理论下限 |
| :--- | ---: | ---: | :--- |
| **1. 稠密 Attention（7-bit INT8-PV + K-4096）** | **`24.28 s`** | **56.3%** | 受 **128 KB `L0C`** 约束无法交错 Cube1+Cube2（见反例 1）；即使零 Softmax/Vector/FIXPIPE 的 100% 理想 MAC 理论极限也需 `15.4 s`，顺序调度架构下限约 **`~23.5 s`** |
| **2. DiT W8A8 线性层（6× `QuantBatchMatmulV3`）** | **`10.04 s`** | **23.3%** | `FRACTAL_NZ` 实测 **`495–536 TOPS`**（已达 910B3 `588 TOPS` 峰值 **84–91%**；100% 峰值硬底 `~8.7 s`） |
| **3. 10 个自研融合 Ascend C Vector 核** | **`3.22 s`** | **7.5%** | `f2bc` 71% HBM、`swiglu` 75% HBM、`qk_v2` 跨步访存极限、解包/归约核 70–90% HBM |
| **4. HCCL `alltoallv` 暴露同步（尾段 `O2` + 跨卡步调）** | **`~0.95 s`** | **2.2%** | 非 `392 GB/s` 线速瓶颈，由最后一段同步屏障与 8 卡 TDP 频差主导 |
| **5. 非 DiT 全链路（Text/Ref + Prepare + Audio/Video VAE + MP4）** | **`~4.4–4.6 s`** | **10.5%** | Text 并发 `1.23 s` + Prepare `0.11 s` + Audio `0.11 s` + Video VAE/MP4 `2.80–2.93 s`（`slot_wait=78 µs`） |
| **稠密 20 步合计** | **`43.03–43.18 s`** | **100%** | **仅 稠密 Attn（`23.5 s`）+ 线性层（`10.0 s`）+ 非 DiT（`4.4 s`）已达 `37.9 s`**（未计任何 Vector 与通信），**物理上无法在不引入稀疏 Attention 或减少计算步数的前提下进入 `< 30 s`** |

## 分步验证的典型无收益 / 负优化反例（全部单变量或 PMU 实证）

| 编号 | 尝试的优化项 | 归因类型 | 实测变化（同口径） | 根因定位（为何在 910B3 上没收益/反退） |
| :--- | :--- | :--- | :--- | :--- |
| NG-1 | **Attention 核交错调度 Cube1 (`Q@K^T`) + Cube2 (`P@V`)** | `单变量` + `PMU实证` | `H=2` 单层耗时 **`6.72 → 9.37 ms`（反慢 `+39.4%`）** | 910B3 单 AIC 仅 **128 KB `L0C`**；分出 1 个 64 KB bank 给 Cube2 后破坏了 Cube1 的双 bank `L0C` ping-pong（`unitFlagMode=3`），PMU 实测 `aic_fixpipe_time` 从 **`3.83 → 6.24 ms`**。 |
| NG-2 | **Attention 输出 `O` INT8 All-to-All 通信压缩（`-48.4%` 载荷）** | `单变量` | 20 步 DiT 仅省 **`-0.025 s`**（`43.211 s`），PSNR 反降 **`-0.73 ~ -2.5 dB`** | 910B3 机内 HCCS（`392 GB/s`）不缺线速，通信暴露来自最后一段同步与跨卡计算微差；压缩量化损失远大于几乎为零的时间收益（弱互联/跨机 RDMA 才值得评估）。 |
| NG-3 | **非关键路径微核极致提速（两阶段消尾波 `unpack_vq`）** | `单变量` + `Profiler实证` | 单核提速 **`1.26×`**（`0.423→0.337 ms`，`915 GB/s`），但 8 卡 E2E DiT 反 **`+0.012 s`**（`43.051 s`） | 多卡时间线证实 `unpack_vq` 处于 `K0` All-to-All 等待窗口内（**非关键路径**），单核提速被跨卡通信等待完全吞噬。 |
| NG-4 | **融合 `to_q+to_k` / `to_q+to_k+to_v` `FRACTAL_NZ` W8A8 MatMul** | `单变量` 微基准 | 单卡耗时 **`2.316 → 2.374 ms`**（算力 `425.9 → 415.6 TOPS`，反慢 `+0.058 / +0.084 ms`） | 20 Cube 核上将输出通道合并至 `14,336–21,504` 后，分块与 L2 缓存局部性劣于 3 次独立高利用率 MatMul。 |
| NG-5 | **单卡次流并发 Audio VAE ∥ Video VAE 解码** | `单变量` | AudioDecode **`0.13 → 1.61 s`（恶化 `12.4×`）**，Video VAE `2.86 → 3.15 s`，E2E 反慢 `+0.057 s` | Rank 0 单卡 AI Core 已被 Video VAE 打满，次流提交引发严重硬件核争抢；同口径下把纯 Host 噪声预采样放到 CPU 线程重叠反省 `-0.152 s` 且零争抢。 |
| NG-6 | **拆分 `to_out` 矩阵重叠最后一段 `O2` All-to-All** | `单变量` | E2E `52.203` vs `52.367 s`（DiT `-0.065 s`，在波动噪声内） | 将单个高效率大 MatMul 拆成 `(O0+O1)@W[0:5] + O2@W[5:7]` 引入的额外算子开销与小维度降效抵消了通信重叠收益。 |
| NG-7 | **全局 `HCCL_OP_EXPANSION_MODE=AIV` 通信模式** | `单变量` | DiT 省 `-0.391 s`，但并发 VLM 文本编码反慢 **`+0.205 s`** | AIV 通信与 VLM 算子争抢 40 个 AIV 核；在引入 `V→Q→K` 异步流水后切回默认 **SDMA** 消除争抢并获净收益。 |
| NG-8 | **扩散前 3 步激进量化与 50 层 VLM TP8 W8A8** | `单变量` | Step 0 8b 省 `-0.377 s` 但 PSNR `29.43 dB`；Steps 1–2 K-4096 省 `-0.182 s` 但 PSNR `28.66 dB`；VLM W8A8 省 `-0.146 s` 且**省 `3.48 GiB/卡`** 但 PSNR `27.45 dB` | 扩散首步决定全局构图不可量化，Steps 1–2 对 K-Group 尺度共享敏感；VLM W8A8 适合作为低显存长视频备选，但不满足 `>30 dB` 高保真门控。 |
| NG-9 | **无训练 80% 块稀疏 Attention（FP16 BSA）** | `单变量` | E2E 直降 **`-13.267 s`**（`39.100 s`），但 PSNR 跌至 **`25.36 dB`** / SSIM `0.8514` | 80% 稀疏度对时空全局一致性过激；但与屋顶线结合证明，若业务允许突破稠密约束，**55–65% 稀疏度叠加 INT8-PV** 是进入 `~28–29 s` 的唯一硬件可行算子路线。 |

## 尝试但无收益 / 失败回滚记录（汇总索引）

| 尝试的优化项 | 结果 | 实测指标变化 | 为什么没收益 / 失败根因 | 是否已反哺对应 Wiki |
| :--- | :--- | :--- | :--- | :--- |
| Cube1+Cube2 交错调度 (`L0C` 拆分) | `failed` | `H=2` `+39.4%` (`FIXPIPE 3.83→6.24 ms`) | 触碰 910B3 128 KB `L0C` 2-bank ping-pong 硬件墙 | [ascend-910b.md](../wiki/hardware/ascend-910b.md) & [npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md](../wiki/inference/npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md) |
| `O` INT8 All-to-All / `to_out` 拆分 | `no-gain` | DiT 仅 `-0.025 s` / `-0.065 s`，前者损画质 | 910B3 HCCS `392 GB/s` 非线速瓶颈 | [npu-ascend-sp-quanta2a-comm-overlap-and-memory.md](../wiki/inference/npu-ascend-sp-quanta2a-comm-overlap-and-memory.md) |
| 非关键路径 `unpack_vq` 提速 `1.26×` | `no-gain` | 单核 `915 GB/s`，8 卡 E2E 反 `+0.012 s` | 被 `K0` A2A 等待完全掩盖 | [npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md](../wiki/inference/npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md) |
| 融合 QKV `FRACTAL_NZ` W8A8 MatMul | `failed` | 单卡 `-2.4%` 算力（`+0.058–0.084 ms`） | 超大输出通道在 20 Cube 核分块/L2 退化 | [npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md](../wiki/inference/npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md) |
| 次流并发 Audio/Video VAE 解码 | `reverted` | AudioDecode `12.4×` 变慢，E2E `+0.057 s` | 单卡满载下 AI Core 算力争抢 | [npu-ascend-sp-quanta2a-comm-overlap-and-memory.md](../wiki/inference/npu-ascend-sp-quanta2a-comm-overlap-and-memory.md) |
| 全局 `HCCL AIV` 模式 | `reverted` | Text 编码 `+0.205 s` 反退 | 与并发 VLM 争抢 AIV 核；改回 SDMA | [npu-ascend-sp-quanta2a-comm-overlap-and-memory.md](../wiki/inference/npu-ascend-sp-quanta2a-comm-overlap-and-memory.md) |
| 80% 块稀疏 / 早期步量化 / VLM W8A8 | `reverted` | 提速 `0.15–13.3 s`，但 PSNR `25.4–29.4 dB` | 超出 `>30 dB` 画质门控（可作宽松画质/低显存备选） | [npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md](../wiki/inference/npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md) |

## 提炼的可复用规律与反哺清单
- **硬件档案卡**：已将 128 KB `L0C`、HCCS 非线速同步特性、单卡次流争抢与 SDMA/AIV 边界写入 [Ascend 910B 硬件约束档案](../wiki/hardware/ascend-910b.md)。
- **技术页反哺**：全部 9 类反例已逐项反哺至 [Ascend 910B 稠密 INT8-PV Attention 与 Ascend C 算子融合](../wiki/inference/npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md) 与 [Ascend NPU SP 量化 All-to-All 流水、队列限流与显存治理](../wiki/inference/npu-ascend-sp-quanta2a-comm-overlap-and-memory.md) 的「何时别用与无收益场景」。
- **L0 排查树**：已将“单核提速落入非关键路径被通信掩盖”“单卡次流争抢”写入 [inference-triage.md](../playbooks/inference-triage.md)。
