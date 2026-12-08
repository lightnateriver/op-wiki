---
title: "Ascend 910B 硬件约束档案"
domain: hardware
granularity: hardware
accelerator: npu
chip: 910b
interconnect: [hccs, roce]
status: verified
updated: 2026-12-08
tags: [hardware-profile, ascend, npu, 910b, 910b3, hccs, ascendc, l0c, ub, fractal-nz]
sources:
  - cases/2026-12-08-ascend-910b3-multimodal-dit-av-inference-ablation.md
  - cases/2026-12-08-ascend-910b3-dit-roofline-and-no-gain-attempts.md
---

# Ascend 910B 硬件约束档案

> **状态说明**：`verified`（基于 **8× Ascend 910B3**，64 GiB HBM/卡，20 Cube / 40 AIV，CANN 9.1.0 + PyTorch 2.10.0 + `torch_npu 2.10.0.post4` 的 Level 1 PMU 剖析与多轮单变量消融实证；910B2 / 910B4 等其他 SKU 的具体核数与带宽参数请按实机 `npu-smi` 复核，切勿直接外推）。

## 1. 计算与原生精度特性（910B3 实测）
- **核架构与分离流水**：910B3 单卡配备 **20 个 AI Core Cube（AIC）+ 40 个 Vector（AIV）**，采用 Cube/Vector 分离与 AICPU 协同模型；算子调度高度依赖 Cube/Vector 流水重叠与片上存储带宽。
- **无原生 FP8 Tensor 单元**：低比特推理围绕 **BF16/FP16、W8A8（INT8）** 与自定义 **INT8×INT8 Attention (`Q@K^T` 与 `P@V`)** 展开，切勿照搬 NVIDIA Hopper/Blackwell 的 FP8/MXFP8 结论。
- **128 KB `L0C` 硬容量墙（PMU 实证）**：单 AIC 仅 **128 KB `L0C`**（通常划分为 2×64 KB ping-pong bank 以支持 `unitFlagMode=3` 双缓冲）。在融合 Attention 核中强行交错调度 Cube1（`Q@K^T`）与 Cube2（`P@V`）会拆散双 bank ping-pong，实测 `aic_fixpipe_time` 从 `3.83 → 6.24 ms`，`H=2` 总耗时反慢 **`+39.4%`（`6.72 → 9.37 ms`）**；顺序 Cube1+Cube2 才是 910B3 `L0C` 约束下的最优调度。
- **W8A8 `QuantBatchMatmulV3` 与 `FRACTAL_NZ`（format 29）**：
  - 权重保留普通 ND 排布时，大输出维度线性层（`out >= 7168`）呈明显 MTE2 访存受限（`mte2=0.95, cube=0.81`）；
  - 离线转为 **`FRACTAL_NZ`（format 29）** 后实测吞吐可达 **`495–536 TOPS`**（逼近 910B3 `588 TOPS` INT8 峰值的 **84–91%**）；
  - **大通道融合反例**：在 20 Cube 核上将 3 个大输出线性层强行拼为单次超大输出（`14,336–21,504`）`FRACTAL_NZ` MatMul 反而掉速（`2.374 ms / 415.6 TOPS` vs 分离 `2.316 ms / 425.9 TOPS`），需以单卡微基准实测为准。
- **192 KB UB Bank 冲突与 `PIPE_V` 显式同步红线（PMU + 单卡实证）**：
  - UB 访存对 `mod-1024 / mod-2048` 地址对齐极度敏感：未错位双缓冲曾造成 **`22.9%`** `ResourceConflict` 停顿，改为地址错位 + 零 `TQue` 裸 `TBuf` + 合并 barrier 后冲突可归 `0.0%`，Vector 利用率可达 `92–94%`、MTE2 达 `75–96%`。
  - **静默精度坑**：在 Ascend C Vector 核中，`copy_ubuf_to_ubuf` 与后续 `vmuls` 同属 `PIPE_V` 但存在异步流水，**漏写 `pipe_barrier(PIPE_V)` 不会抛异常也不会出 NaN，却会静默产出 `65536` 级别乱码（`cos = 0.01–0.23`）**；补齐显式 barrier 后即恢复 `cos = 0.9953–0.9997`。
  - 在量化 Attention 中，逐 128-token 块高频刷新 `set_quant_pre` 会引入大量 `PIPE_FIX` 停顿；跨 4096-token（32 块）共享最大 K scale 并在 UB 内重缩放可消除 ~97% 的 `PIPE_FIX` 停顿。

## 2. 显存容量与分配器特征（64 GiB 实测）
- **物理容量与净可用**：单卡 910B3 标称 `64 GiB` HBM（PTA/CANN 实测总容量约 **`60.96 GiB`**）；开启 `PYTORCH_NPU_ALLOC_CONF=expandable_segments:True` 时需特别注意 **PyTorch 缓存池与 CANN `NPUWorkspaceAllocator` 是两套独立池**。
- **`TASK_QUEUE_ENABLE=2` 异步队列堆积 OOM 陷阱（实测确认）**：
  - 在异步发射下，若单层包含动态临时张量分配且不做事件限流（`lag=0`），Python 会一次性把 50 层临时张量全部压入队列，导致单卡 reserved HBM 暴涨 **`+6–15.4 GiB`**（钉死 `56.6–57.3 GiB`）、单步耗时翻倍；
  - 更严重的是，请求结束后若残留 reserved 低于清理阈值（如 `50.1 < 54.0 GiB`）而未归还，下一条大工作区算子（如 2K 图像 `aclnnConvolution` 申请 `3.31 GiB`）会因 CANN 仅剩 `1.07 GiB` 直接触发 **OOM → HCCL `507048` → `SIGABRT (-6)` 整机宕机**。
  - **铁律**：仅允许**预分配静态池**的快路径使用 `lag=0`；一切含动态临时张量的回退路径必须强制 **`lag >= 1`**（1-block-behind `Event.synchronize()`）。
- **请求尾 `gc.collect + empty_cache` 假释放延迟**：在 64 GiB 充裕水位下（如 `reserved < 54 GiB`），每请求调用 `empty_cache` 实测释放 `0 B` allocated 却耗时 **`1.20–2.18 s`** 解除 10 GiB 映射；按水位阈值跳过可压至 `0.001 s`。
- **多 shape 静态缓冲池须设 LRU 上限**：多分辨率常驻服务若无限缓存 shape 级静态通信缓冲，14 个 shape 实测累计泄漏 **`3.83 GiB/卡`**；改为有界 LRU（`max=2`）可稳定控在 `≤ 1.05 GiB`。

## 3. 互联拓扑与多卡扩展墙（8× HCCS 实测）
- **机内 8 卡 HCCS（`392 GB/s` 域，HCCL）**：
  - **并非总是线速瓶颈**：在 `S=49,152` 的 8 卡序列并行（SP8）下，将 Attention 输出 `O` 做 INT8 量化压缩通信量 `-48.44%`，20 步 DiT 仅省 **`-0.025 s`**，证实暴露通信主要来自尾段同步与跨卡计算微差而非线速。
  - **有效降通信手段**：① 在 All-to-All 前对 Q/K 做 block-128 INT8 量化、并将 per-block scale 打包进张量尾部扩展行（`+0.19%` 体积），单请求直接砍掉 **2,000 次**小集合通信；② 采用多段头切分流水（如 `(2,3,2)` 替代 `(5,2)`）缩短首/尾段暴露通信（实测 `A2A(K0)` 暴露从 `33.7 → 15.2 ms/step`）。
- **`HCCL_OP_EXPANSION_MODE=AIV` vs `SDMA` 权衡（实测确认）**：开启 `AIV` 通信在纯 DiT 阶段可省 `-0.391 s`，但在并发文本编码（TP8）阶段会与 VLM 计算争抢 AIV 核导致反慢 **`+0.205 s`**；切回默认 **SDMA** 配合异步流水可获净收益且零算力争抢。
- **同机 8 卡 TDP / 温控频差偏斜（实测确认）**：长时满载下同机 8 卡存在 `±1.5%`（`~34 ms/step`）实际频率差，导致每次集合通信都被最慢卡钉住；通过节点标定的非均匀序列切分可将 8 卡最慢计算从 `2,363 → 2,329 ms/step`，跨机通用部署时改回均分（省 `1.06 GiB`，但需注意改变 MatMul `M` 维会带来微小 BF16 舍入轨迹差异）。

## 4. 执行模型、资源并发与 Host 耦合特征
- **严防 `leaf_level` CPU Offload 吞噬算力**：50 层 VLM 文本编码器开启逐层 CPU offload 时，Profiler 实测 **`83.6%`（`3,252 ms`）** 耗在 H2D 搬运空等，纯计算仅 `384 ms`；常驻 NPU 后编码从 `3.965 → ~1.0 s`。
- **NPU 侧跨步缓存消除 Host 空隙**：将每步重复的 RoPE / Span / 校验逻辑与隐式 NPU-CPU 同步移至请求级 NPU 缓存，可将 8 卡 `Free` 空闲从 `22–30 ms/step` 压至 **`1.5–2.8 ms/step`（`0.09%`）**。
- **单卡双流争抢反例 vs 纯 CPU 异步重叠**：
  - 在 Rank 0 单卡上用次流并发 Audio VAE 与 Video VAE 解码，因共享 AI Core 发生严重争抢，导致 Audio 解码从 **`0.13 → 1.61 s`（恶化 `12.4×`）**、Video VAE 从 `2.86 → 3.15 s`；
  - 反之，将纯 Host CPU 任务（如多参考图并发解码、Gaussian Latent 噪声预采样、4 槽 Pinned 环形异步 MP4 软编）放在后台 CPU 线程与 NPU 重叠，可做到**零 NPU 争抢且 100% 比特精确**。
- **ARM64（`aarch64`）Host 异步 MP4 编码**：配合 4 槽 Pinned Ring（`slot_wait` 从 `0.33 s → 78–89 µs`），将在线生成输出的 `libx264` 从 `fast/CRF 10` 调至 `ultrafast/CRF 18` 可累计省 `~0.41 s` 且文件体积缩小 `64.5%`（`25 → 8.8 MB`）。

## 5. Profiling 工具链与核心指标
- **主力工具**：`torch_npu.profiler`（Level 1 `PipeUtilization`）、`msprof`（硬件 PMU）、`npu-smi info`。
- **必看指标**：
  - 计算与片上核：`aic_mac_ratio`、`aic_fixpipe_time`、`aic_mte2_ratio`、`aiv_vec_ratio`、`ResourceConflict`、`L2 read hit`、`aiv_icache_miss`；
  - 流水与同步：`Free` 空隙、`Communication (Not Overlapped)`、多卡 `max(Compute) - min(Compute)` TDP 偏斜度；
  - 显存双池：`torch.npu.max_memory_reserved()` 与 `npu-smi` 物理 HBM 差值（盯防 PyTorch 池饿死 CANN `NPUWorkspaceAllocator`）。

## 6. 关联实证案例与技术页
- 实证案例：[8×Ascend 910B3 多模态音视频扩散推理多步消融复盘](../../cases/2026-12-08-ascend-910b3-multimodal-dit-av-inference-ablation.md) · [8×Ascend 910B3 稠密屋顶线与无收益/回滚尝试复盘](../../cases/2026-12-08-ascend-910b3-dit-roofline-and-no-gain-attempts.md)
- 关联技术页：[Ascend 910B 稠密 INT8-PV Attention 与 Ascend C 算子融合](../inference/npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md) · [Ascend NPU SP 量化 All-to-All 流水、队列限流与显存治理](../inference/npu-ascend-sp-quanta2a-comm-overlap-and-memory.md) · [视频重编码格式与 x264 帕累托选型](../data-pipeline/video-encode-codec-and-x264-pareto.md)
- 精确筛选命令：`python scripts/query_kb.py --chip 910b` / `python scripts/query_kb.py --chip 910b --outcome no-gain`
