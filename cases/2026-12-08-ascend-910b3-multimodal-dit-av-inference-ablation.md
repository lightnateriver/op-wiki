---
title: "8×Ascend 910B3 多模态音视频扩散模型全链路多步消融复盘"
domain: inference
granularity: L4
accelerator: [npu, cpu]
chip: [910b, arm64]
interconnect: hccs
bottleneck: [compute, memory-bw, comm, launch-bound, memory-cap, cpu-bound]
model_arch: [diffusion, audio, vlm]
hardware: "8x Ascend 910B3 (64 GiB HBM/card, 20 Cube / 40 AIV, HCCS) + ARM64 Linux Host"
stack: "PyTorch 2.10.0 + torch_npu 2.10.0.post4 + CANN 9.1.0 + triton-ascend 3.2.2 + PyAV (libx264)"
os_env: "Linux aarch64 (containerized)"
workload: "50-layer multimodal audio-video DiT (56 heads x D=128) ref-to-video-audio generation: 5x 1344x768 refs -> 1344x768x124f (5s @ 24fps) + synced audio, S_real=48,957 (S_padded=49,152), 20 full dense steps (0 DiT Cache), SP=8, 50L VLM text encoder TP=8, W8A8 linears, tiled video VAE + FP32 audio VAE; plus 33-case multi-shape 1-step boundary regression (512x512-1080p, 5s-15s, video/audio refs, T2VA/I2VA/FL2VA)"
outcome: success
status: verified
updated: 2026-12-08
tags: [910b, 910b3, ascendc, diffusion, dit, int8-pv, quanta2a, fractal-nz, hccs, ablation, roofline]
sources: []
---

# 8×Ascend 910B3 多模态音视频扩散模型全链路多步消融复盘

## 背景与优化目标
- **脱敏负载画像**：单机 8× Ascend 910B3（HCCS 域内互联，单卡 64 GiB HBM / 20 Cube / 40 AIV）+ ARM64 Linux 宿主机上的多模态参考图生音视频（Ref-to-VA）推理服务。完整链路依次包含：5 张 `1344×768` 参考图解码 → 50 层多模态 VLM 文本编码（TP8）与参考图 Video VAE 编码 → Latent/Condition 准备 → 50 层音视频联合 DiT（56 头 × `D=128`，W8A8 线性层 + 块级量化 ExpCast Attention，SP=8，`S_real=48,957` / `S_padded=49,152`）20 步完整去噪 → FP32 Audio VAE 解码 + Tiled Video VAE 并行解码 + MP4 异步封装。
- **严格约束与验收门控**：
  - **0 DiT Cache、无稀疏 Attention**（严格 20 步全稠密去噪，不改 VAE/并行核心参数）；
  - 每次迭代均执行 `1-step` 预热 + `20-step` 确定性评测（`HCCL_DETERMINISTIC=true`、`REPEATS=3` 取中位数），同时卡控 `ffmpeg -xerror`、视频 **PSNR > 30 dB** / SSIM、音频波形/包络/频谱余弦以及人工抽帧听感直检；
  - 最终需通过 **33 个多分辨率/多时长/多参考/多任务（T2VA/I2VA/FL2VA）1-step 边界全回归** 与 **29 组单卡算子核边界压测**。
- **初始基线痛点**：端到端中位数 **`68.435 s`**（DiT 20 步 `54.874 s` / `2.738 s/step`，Peak HBM `37.544 GiB`，单卡空闲 `~26.5 GiB`）。

## 瓶颈诊断证据（三次阶段转移）
1. **阶段 1（基线全链路拆解，`68.435 s`）**：
   - `torch_npu.profiler` Level 1 显示非 DiT 环节（`~13.5 s`，占 `19.8%`）中：文本编码 `3.965 s` 有 **`83.6%`（`3,252 ms`）** 耗在 `leaf_level` CPU offload 的 H2D 搬运（纯计算仅 `384 ms`）；请求尾 `gc.collect + empty_cache` 释放 `0 B` 却耗时 **`1.20–2.18 s`**；Video/Audio Decode + MP4 耗时 `~6.85 s`（含权重重复 H2D、2-slot MP4 环形缓冲 `slot_wait = 0.33 s` 与 `preset=fast`）。
   - DiT 单步（`2,738 ms`）构成：量化 Attention `1,739 ms`（**`61.2%`**，`Cube=0.71, Vec=0.68`）、W8A8 `QuantBatchMatmulV3` `499 ms`（`17.6%`，大输出层 `mte2=0.95` 受 ND 排布访存拖累）、暴露 HCCL All-to-All `176–246 ms`（`1,400` 次 BF16 通信 + `1,000` 次 `comm_stream.synchronize()`）、未融合 SP8 Vector/Layout/RoPE/Norm `~271 ms`、Host 空隙 `Free = 44–124 ms/step`。
2. **阶段 2（消除非 DiT 冗余与融合算子后，`52.367 s` 确定性里程碑）**：
   - 经 10 轮系统/算子优化，非 DiT 压缩至 `~4.4 s`，8 卡 `Free` 空隙降至 **`1.5–2.8 ms/step`（`0.09%`）**，W8A8 线性层达 `84–91%` 峰值，FP16-PV Attention 核经 PMU 消除 `22.9%` UB bank 冲突后达 `L2 hit 99.71% / MAC 74.4%`（`398.3 TFLOPS`）；但 **FP16-PV 稠密 Attention 仍占 DiT 的 `68%`（`32.2–33.6 s`）**，成为绝对主瓶颈。
3. **阶段 3（稠密 INT8-PV + K-Group 后，`43.177 s` 中位 / `42.921 s` 加固复测）**：
   - 最终 Level 1 Profiling（Rank 0 稳态单步 `1.891 s`）表明全链路已贴近 8×910B3 稠密物理屋顶线：稠密 Attention `24.28 s`（`56.3%`，受 910B3 128 KB `L0C` 顺序 Cube1+Cube2 架构下限 `~23.5 s` 约束）+ W8A8 线性层 `10.04 s`（`23.3%`，`495–536 TOPS`）+ 10 个自研 Vector 核 `3.22 s`（`7.5%`，70–90% HBM 带宽）+ HCCL 尾段同步 `~0.95 s`（`2.2%`）+ 非 DiT `4.4–4.6 s`（`10.5%`）。

## 分步消融与收益记录（8×Ascend 910B3，5s 768p 20-step，0 DiT Cache）
> 严格区分归因类型：复合迭代明确标为 `联合改动`，仅 `单变量` 或直接 `Profiler实证` 项升格进 `wiki/` 为 `verified`。

| 步骤 | 优化项（粒度） | 归因类型 | 关键变更（脱敏） | Formal E2E (s) | DiT 20-step (s) | 副作用（Peak HBM / 精度） | 结论 |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- | :--- |
| Step 0 | 初始基线 | 基线 | 原始配置（`leaf_level` offload、BF16 A2A、2-slot MP4 `fast/CRF10`） | **`68.435`** (`n=3`) | `54.874` (`2.738/st`) | `37.54 GiB` / Ref (`13.0 MB`) | 基线 |
| Step 1 (C1A) | 模型常驻 + 阈值跳释 + 并发读图 + 4 槽 MP4 环（L1/L2） | `联合改动`（offload 与 `empty_cache` 有 `Profiler实证`） | VLM/Video VAE/Audio VAE 常驻 NPU；`reserved<54G` 跳过无效释放（`1.5s→0.001s`）；多线程 PNG 解码；4 槽 pinned 环形 MP4（`veryfast`，`slot_wait 0.33s→89µs`） | `59.399` (`-9.04 s`) | `53.17` | `45.74 GiB` (`+8.2G`) / PSNR `29.96–34.78 dB`, SSIM `0.942–0.968` | 保留 |
| Step 2 (C2A) | 选择性 `FRACTAL_NZ` + 量化 `QuantA2A`（L2/L3） | `联合改动` | 200 个 `out>=7168` INT8 线性权重转 `FRACTAL_NZ`；Q/K 先 block-128 INT8 量化 + V 转 FP16 后 A2A；7 头合批；加 `lag=1` 事件限流防队列堆积 | `58.691` (`-0.71 s`) | `52.138` (`-1.03 s`) | `47.84 GiB` / PSNR `28.88–30.61 dB`, `env_cos 0.9992` | 保留 |
| Step 3 (C2B) | Text/Ref 双流并发 + VAE 成对批解码（L2/L3） | `联合改动` | 独立 Stream 重叠 Text 编码与 Ref VAE（`1.67→1.40 s`）；56-tile 成对调度 `B=4+3` + Rank-0 P2P 收集 + FP16 NZ Linear（Decode `4.40→3.33 s`） | `57.359` (`-1.33 s`) | `52.1` | `52.85 GiB` (`+5.0G`) / PSNR `28.60–30.40 dB`, `env_cos 0.9990` | 保留 |
| Step 4 (C3A–3C) | 跨 Block 融合 NormQuant + SP8 QuantA2A 融合核（L3） | `Profiler实证` + `联合改动`（单核 `单变量` bit-exact） | 跨 50 Block 融合 `Residual+Norm+Affine+Quant`（3A `Profiler实证` `-0.51 s`）；自研 3 个 SP8 核：`qknorm_rope_quant`（`2.44×`）、`post_a2a_unpack`（`1.20×`）、`sp8_merge_quant`（`2.07×`） | `56.069` (`-1.29 s`) | `50.895` | `52.58 GiB` (`-0.27G`) / PSNR `30.15–31.95 dB` | 保留 |
| Step 5 (C4A–4C) | 910B3 Attention 核首轮重写 + `finalnorm_o_send` + `ultrafast`（L3） | `联合改动`（4A 核 `单变量` `-0.50 s` bit-exact） | Attention 核开启 `ub_gap` + 双缓冲预取；自研 `finalnorm_o_send`（`-0.128 s`, `-88 MiB`）与 1H `qk_rope`（`-0.364 s`）；MP4 切 `ultrafast`（`-0.35 s`） | `55.038` (`-1.03 s`) | `50.189` | `52.87 GiB` / PSNR `28.66–30.26 dB`, `env_cos 0.9968` | 保留 |
| Step 6 (C5) | 零 `TQue` 融合 `f2bc_fast` + `swiglu_fast`（L3） | `单变量` 核验证 + `REPEATS=3`（`B=7` 已回滚） | 预缓存 FP32 缩放参数 + 裸 `TBuf` 消除冗余 BF16 往返（`f2bc 1.38× / -0.245 s`、`swiglu 1.32× / -0.155 s`） | `54.583` (`med, n=3`) | `49.596` | `53.08 GiB` / PSNR `32.90 dB`, SSIM `0.9596` | 保留 |
| Step 7 (C6A–6D) | VAE 批编码/ViT 融合 + `V→Q→K` 异步流水切回 SDMA + 跨步缓存（L2/L3） | `联合改动` | 图片 Ref tile `B=4` 批编码（隐藏于 Text 后）；VAE ViT 融合（`1.364×`）；4 个 bit-exact 核支撑 `V→Q→K` 异步 A2A 并由 AIV 切回 **SDMA**（Text `-0.205 s`）；RoPE/Span 跨步缓存 | `53.871` (`-0.71 s`) | `49.251` | **`51.16 GiB` (`-1.92G`)** / PSNR `30.03–32.10 dB` | 保留 |
| Step 8 (C7A) | 910B3 Attention 核 PMU 消 UB Bank 冲突（L3） | `单变量` + `Profiler实证` | 针对 PMU `22.9%` `ResourceConflict` 做 disjoint mod-1024 双缓冲、`V→S` 重叠、`src0_blk=0`、barrier `8→4`（bit-exact `max_diff=0`） | `53.789` (`-0.08 s`, 含 Profile) | — | `51.09 GiB` / PSNR `29.82 dB`, SSIM `0.9471` | 保留 |
| Step 9 (C8A) | Scale 尾部打包 `QK-RoPE V2` 砍 2,000 次小 A2A（L3） | `单变量`（`REPEATS=3`） | block-128 scale 打包进 12 个尾部扩展行（`+0.19%`），消除每请求 2,000 次 `A2A(Q_s/K_s)`（单核 `517→462 µs`，8 卡 A2A `-0.134 ms/次`） | `53.687` (`med, n=3`) | `49.101` | **`50.03 GiB` (`-1.06G`)** / PSNR `32.29 dB`, SSIM `0.9537` | 保留 |
| Step 10 (C9–10) | 3-Way `(2,3,2)` 头切分流水 + 5 个 V10 零冲突核 + NPU 请求缓存 + TDP 非均匀切分（L2/L3） | `单变量` 分步 A/B + `REPEATS=3` | `(5,2)→(2,3,2)`（均分 `53.047→52.717 s`）；NPU 请求缓存（`Free 22–30→1.5–2.8 ms/step`, `-0.40 s`）；5 个 V10 核（`qk_v2 377 µs`, `resc_cflt=0`）；4 轮极小极大（min-max）非均匀切分（DiT `-0.34 s`） | `52.511` (`med, n=3`, best `52.339`) | `47.902` (`2.394/st`) | `51.16 GiB` / PSNR `30.89–30.90 dB`, SSIM `0.955` | 保留 |
| Step 11 (CRF18) | 在线异步 MP4 `ultrafast` 下 `CRF 10 → 18`（L3） | `单变量`（`REPEATS=3`） | 仅改 `CRF 10 → 18`：`decode_output` 中位 `2.849 → 2.785 s`（纯编码 `-64 ms`），MP4 体积 `25.0 → 8.8–8.9 MB`（`-64.5%`） | **`52.258`**（确定性锁定基线 **`52.367`**） | `47.921` | `51.05 GiB` / 视觉抽帧清晰无块效应 | **FP16-PV 里程碑** |
| Step 12 (R2 M1) | 稠密 **INT8-PV** 双模式 Attention 核 + 融合 VQ 解包量化转置核（L3） | `单变量`（相对 `52.367 s` 锁定确定性基线） | Cube2 `P×V` 升级 INT8×INT8（Steps 2–19 8-bit 移位 `P∈[-125,125]`）；单核 Ascend C 融合 VQ 解包 + 零均值 INT8 V 量化 + 128×128 转置（`0.48 ms` 替代 `7.5 ms`，去 84 MB 中间张量） | **`45.947`** (**`-6.420 s`**) | `41.48` | `51.07 GiB` (`+0.02G`) / **PSNR `30.75 dB`**, SSIM `0.9488` | **保留** |
| Step 13 (R2-3e) | 融合 **K-Group（K-4096）** 重缩放核 + 7-bit 无符号 `P`（L3） | `单变量` | Ascend C 核跨 `32×128=4096` tokens 共享 `max(k_scale)` 重缩放（`0.059 ms`，消 Cube1 97% `PIPE_FIX`）；Steps 1–3 8b K-128，Steps 4–19 7b K-4096 (`L00..47`) | **`43.396`** (**`-2.551 s`**) | `38.778` | `51.02 GiB` / **PSNR `31.31 dB`**, SSIM `0.9455` | 保留 |
| Step 14 (R2-7b) | CPU 线程 Latent 噪声预采样重叠（L2） | `单变量` | 在 Text 编码（`1.23 s`）期间纯 CPU 线程按严格 RNG 顺序预采样噪声，Prepare `0.167 → 0.042 s` | **`43.244`** (`-0.152 s`) | `38.825` | `51.15 GiB` / **100% bit-exact (`999.0 dB` vs Step 13)** | 保留 |
| Step 15 (R3-2b) | 混合步层调度帕累托调优至 Step 3 全 50 层（L3） | `单变量` | Step 0 保 FP16、Steps 1–2 保 8b K-128、Steps 3–19 全 50 层（`L00..49`）启 7b + K-4096（稳态 **`1.891 s/step`**） | **`43.065`** (`-0.179 s`) | `38.634` (`-0.191 s`) | `51.16 GiB` / **PSNR `30.95 dB` (>30 dB PASS)**, SSIM `0.9435` | 保留 |
| Step 16 (R3-3) | 静态池快路径 `lag=0` + 热循环去冗余派发（L2） | `单变量`（`REPEATS=3` 确定性复测） | 移除静态池快路径 1,000 次每 block 宿主 `Event.synchronize()` + 缓存 10,000 次环境查询 + 消除 2,850 次冗余 `.clone()` | **`43.177`** (`med, n=3`; `43.030/43.177/43.227`; 最优 `42.989`) | **`38.617`** (`-16.26 s` vs 基线) | `51.23 GiB` / **100% bit-exact (`999.0 dB` vs Step 15)**；重复运行 `999.0 dB / SSIM 1.0` | **🏆 最终稠密里程碑** |
| Step 17 (边界加固) | 33 用例全边界 + 算子核 barrier 加固（L2/L3） | `单变量` 复测 | 仅 `PIPE` 用 `lag=0`、动态回退强制 `lag>=1`；`pad>=256` 切片 + `use_int8_pv` 边界保护；7-bit `sb=8/16` 核补 `pipe_barrier(PIPE_V)`；视频 Ref 禁合批；pool 改 LRU `max=2` | **`42.921`** (`n=1` 复核，零退化) | — | `43.61 GiB`（1 步预热 + 20 步单次）；**33/33 边界用例 + 10/10 算子矩阵零旁路全绿** | **🏆 生产交付态** |

## 尝试但无收益 / 失败回滚记录（No-Gain & Reverted Attempts）
> 完整根因与屋顶线证明另见专案：[8×Ascend 910B3 稠密屋顶线与无收益/回滚尝试复盘](2026-12-08-ascend-910b3-dit-roofline-and-no-gain-attempts.md)。

| 尝试的优化项 | 结果 | 实测指标变化 | 为什么没收益 / 失败根因 | 是否已反哺对应 Wiki |
| :--- | :--- | :--- | :--- | :--- |
| 交错调度 Cube1+Cube2（Attention 核 `v7/v8`） | `failed` | `H=2` 反慢 **`+39.4%`**（`6.72→9.37 ms`），`aic_fixpipe_time` 暴涨 `3.83→6.24 ms` | 910B3 仅 **128 KB `L0C`**，分给 Cube2 一半后破坏 Cube1 双 bank `L0C` ping-pong（`unitFlagMode=3`） | [ascend-910b.md](../wiki/hardware/ascend-910b.md) & [npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md](../wiki/inference/npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md) |
| Attention 输出 `O` INT8 All-to-All 通信压缩 | `no-gain` | 通信量 `-48.44%`，但 20 步 DiT 仅省 **`-0.025 s`**，PSNR 掉 `-0.73 ~ -2.5 dB` | 910B3 HCCS（`392 GB/s`）非线速瓶颈，暴露耗时源于尾段同步与跨卡核微差 | [ascend-910b.md](../wiki/hardware/ascend-910b.md) & [npu-ascend-sp-quanta2a-comm-overlap-and-memory.md](../wiki/inference/npu-ascend-sp-quanta2a-comm-overlap-and-memory.md) |
| 拆分 `to_out` 重叠 `O2` All-to-All | `no-gain` | E2E `52.203` vs `52.367 s`（DiT `-0.065 s` 噪声内） | 拆小矩阵的 Cube/MTE2 开销抵消通信隐藏收益 | [npu-ascend-sp-quanta2a-comm-overlap-and-memory.md](../wiki/inference/npu-ascend-sp-quanta2a-comm-overlap-and-memory.md) |
| 融合 `to_q+to_k` / `to_q+to_k+to_v` `FRACTAL_NZ` MatMul | `failed` | 单卡微基准反慢 `+0.058 / +0.084 ms`（`415.6` vs `425.9 TOPS`） | 20 Cube 核上超大输出维度（`14,336–21,504`）切块与 L2 局部性退化 | [ascend-910b.md](../wiki/hardware/ascend-910b.md) & [npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md](../wiki/inference/npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md) |
| 两阶段消尾波 `unpack_vq` 核 & `kgroup` 预取重构 | `no-gain` | 单核提速 **`1.26×`**（`0.423→0.337 ms`, `915 GB/s`），但 8 卡 E2E DiT 反 `+0.012 s` | `unpack_vq` 位于**非关键路径**，完全被 `K0` A2A 等待掩盖 | [npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md](../wiki/inference/npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md) & [inference-triage.md](../playbooks/inference-triage.md) |
| 次流并发 AudioDecode ∥ Video VAE | `reverted` | AudioDecode `0.13→1.61 s`（`12.4×` 恶化），Video VAE `2.86→3.15 s`，E2E 反慢 `+0.057 s` | Rank 0 单卡共享 AI Core 算力严重争抢（反衬纯 CPU 预采样重叠零争抢） | [ascend-910b.md](../wiki/hardware/ascend-910b.md) & [npu-ascend-sp-quanta2a-comm-overlap-and-memory.md](../wiki/inference/npu-ascend-sp-quanta2a-comm-overlap-and-memory.md) |
| 全局开启 `HCCL_OP_EXPANSION_MODE=AIV` | `reverted` | DiT `-0.391 s` 但并发 Text 阶段反慢 **`+0.205 s`** | AIV 通信与 VLM 文本编码争抢 AIV 核；改回 SDMA + 异步流水净优 | [ascend-910b.md](../wiki/hardware/ascend-910b.md) & [npu-ascend-sp-quanta2a-comm-overlap-and-memory.md](../wiki/inference/npu-ascend-sp-quanta2a-comm-overlap-and-memory.md) |
| VAE Tile 批大小 `B=7` / `P2P_FP16` / `ASYNC_PIPE` | `reverted` | `B=7` 解码反慢 `+0.08 s` 且显存暴涨 **`+5.44 GiB`**；后两者稳态反慢 `+50 ms+` | 超出最优 tile 批度触及缓存/显存压力墙 | [npu-ascend-sp-quanta2a-comm-overlap-and-memory.md](../wiki/inference/npu-ascend-sp-quanta2a-comm-overlap-and-memory.md) |
| 全局 `lag=0` 透传至动态分配回退路径 | `reverted`（改为仅 `PIPE` 生效） | 18/33 非 `PIPE` 边界用例显存飙 **`+6–15.4 GiB`**（`57.3 GiB`）、耗时翻倍，并致跨请求 **OOM + `SIGABRT`** | `TASK_QUEUE_ENABLE=2` 堆积 50 层动态临时张量，饿死 CANN `NPUWorkspaceAllocator` | [ascend-910b.md](../wiki/hardware/ascend-910b.md) & [npu-ascend-sp-quanta2a-comm-overlap-and-memory.md](../wiki/inference/npu-ascend-sp-quanta2a-comm-overlap-and-memory.md) |
| 无训练 80% 块稀疏 Attention（FP16 BSA） | `reverted`（精度不达标） | E2E 直降 **`-13.27 s`**（`39.100 s`），但 PSNR 跌至 **`25.36 dB`** / SSIM `0.8514` | 80% 稀疏度过于激进（但验证了 55–65% 稀疏度是突破 `<30 s` 屋顶线的关键杠杆） | [npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md](../wiki/inference/npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md) |
| 激进步层量化（Step 0 8b / Steps 1–2 K-4096 / Step 2 7b / VLM W8A8 / `(2,4,1)` 头切分） | `reverted`（备选） | 各自可省 `0.15–0.38 s`（VLM W8A8 另省 **`-3.48 GiB`**），但 PSNR 均跌破 `30 dB`（`27.45–29.43 dB`）；`(2,4,1)` 速度与精度双劣 | 扩散首步与前 2 步对构图/尺度高度敏感；VLM 量化扰动条件嵌入；`(2,4,1)` 破坏 20 AIC 尾波均衡 | [npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md](../wiki/inference/npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md) |

## 提炼的可复用规律与反哺清单
- **硬件档案卡升级**：已将 [Ascend 910B 硬件约束档案](../wiki/hardware/ascend-910b.md) 升格为 `verified`，补齐 910B3 128 KB `L0C`、UB bank 冲突与 `PIPE_V` 同步红线、`FRACTAL_NZ` 算力实测、双分配器 OOM 陷阱与 HCCS/SDMA/TDP 偏斜规律。
- **正向可复用规律与边界反哺**：
  - 新建 [Ascend 910B 稠密 INT8-PV Attention 与 Ascend C 算子融合](../wiki/inference/npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md)（`verified`）
  - 新建 [Ascend NPU SP 量化 All-to-All 流水、队列限流与显存治理](../wiki/inference/npu-ascend-sp-quanta2a-comm-overlap-and-memory.md)（`verified`）
  - 增量更新 [视频重编码格式与 x264 帕累托选型](../wiki/data-pipeline/video-encode-codec-and-x264-pareto.md)（补充 ARM64 在线生成视频异步封装 `ultrafast / CRF 18` 实测行）
- **无收益与屋顶线专案**：[8×Ascend 910B3 稠密屋顶线与无收益/回滚尝试复盘](2026-12-08-ascend-910b3-dit-roofline-and-no-gain-attempts.md)
- **L0 排查树更新**：已同步补充昇腾 NPU 异步队列双池 OOM、非关键路径微优化失效与单卡次流争抢误判至 [inference-triage.md](../playbooks/inference-triage.md)。
