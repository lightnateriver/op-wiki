---
title: "Ascend 910B 稠密 INT8-PV Attention、K-Group 重缩放与 Ascend C 算子融合"
domain: inference
granularity: L3
accelerator: [npu]
chip: [910b]
interconnect: [single-card, hccs]
bottleneck: [compute, memory-bw]
model_arch: [diffusion, audio, vlm]
hardware: "8x Ascend 910B3 (64 GiB HBM/card, 20 Cube / 40 AIV, 128 KB L0C, 192 KB UB)"
stack: "PyTorch 2.10.0 + torch_npu 2.10.0.post4 + CANN 9.1.0 + Ascend C"
os_env: "Linux aarch64"
status: verified
updated: 2026-12-08
tags: [910b, 910b3, ascendc, attention, int8-pv, k-group, fractal-nz, ub-bank, l0c, diffusion]
sources:
  - cases/2026-12-08-ascend-910b3-multimodal-dit-av-inference-ablation.md
  - cases/2026-12-08-ascend-910b3-dit-roofline-and-no-gain-attempts.md
---

# Ascend 910B 稠密 INT8-PV Attention、K-Group 重缩放与 Ascend C 算子融合

## 一句话结论
> 在无原生 FP8 单元的 Ascend 910B3（20 Cube / 40 AIV）长序列稠密扩散模型（`S≈49K`）上，将量化 Attention 的 Cube2 `P×V` 从 FP16 升级为 **双模式 INT8×INT8（8-bit 移位 + 7-bit 无符号 `P`）** 并搭配 **融合 K-Group（K-4096）尺度共享重缩放核** 与 **按去噪步分层保护（Step 0 FP16 → 早期 8b K-128 → 中后期 7b K-4096）**，可单变量压减端到端耗时 **`-9.15 s`（DiT `-19.4%`）** 且稳住 **`PSNR 30.95 dB / SSIM 0.9435`**；但切忌在 128 KB `L0C` 上强行交错 Cube1+Cube2（反慢 `+39.4%`）或盲目融合超大通道 QKV MatMul。

## 适用前提（When to use）
- **主导瓶颈**：长序列（`S >= 16K`）稠密 Attention 占端到端计算 `> 50%`（`compute` 主导），且外部线性层/Vector 融合已基本打满硬件带宽。
- **模型与负载特征**：无原生 FP8 硬件的扩散模型（DiT，多步迭代去噪允许按 step 分层配精）或长序列多模态 Transformer。
- **生效前置条件**：
  - `S_padded` 满足 `4096 <= S_padded <= 131072`、`S_padded % (sb * 128) == 0` 且有效尾填充 `S_padded - S_real < 256`（避免尾切片截断打包在 `V` 尾部的量化元数据）；
  - V 的零均值 INT8 量化、128×128 转置与元数据打包须在**单次融合 Ascend C 核**内完成（实测 `0.48 ms` 替代 `7.5 ms` PyTorch 打包并省去 `84 MB` FP16 中间落地）；
  - 启动前必须校验自定义覆盖算子版本已实际加载，禁止在旧版 FP16-PV 核上注入魔数标签。

## 多硬件与平台适配矩阵（Hardware Matrix）

| 平台 / 芯片 | 对应实现或关键开关 | 实证状态 | 典型收益与拐点 | 平台特有坑点 / 无收益边界 |
| :--- | :--- | :--- | :--- | :--- |
| Ascend 910B3 (`910b`, 20 Cube / 40 AIV, 128 KB `L0C`) | 双模式 INT8-PV（8b `P∈[-125,125]` + 7b `P∈[0,125]`）+ K-4096 重缩放核 + `FRACTAL_NZ` 大输出线性层 + UB bank 错位零 `TQue` 融合 Vector 核 | `verified` | `S=49K` 20 步 DiT：INT8-PV 8b **`-6.42 s`** + 7b/K-4096 再 **`-2.73 s`**（`H=2` Attn `10.1→6.72 ms`）；`FRACTAL_NZ` 线性层达 `495–536 TOPS`（84–91% 峰值） | **128 KB `L0C` 禁止交错 Cube1+Cube2**（`FIXPIPE 3.83→6.24 ms`，反慢 `+39.4%`）；融合大 QKV NZ MatMul 反慢；7-bit `copy_ubuf_to_ubuf→vmuls` 漏 `pipe_barrier(PIPE_V)` 致 `sb=8/16` 静默输出 `65536` 乱码 |
| Ascend 910C / 950 (`910c / 950`) | 同类 INT8/低比特 Attention + Ascend C 融合核思路 | `hypothesis` | 核数、片上 `L0C`/UB 容量及新精度支持不同于 910B3，Cube1/Cube2 交错与 K-Group 拐点须实机重测 | 禁止直接照搬 910B3 的 `L0C` 调度结论或 `sb=32` 参数 |
| NVIDIA GPU (`5090 / h100 / gb300`) | 原生 FP8/FP4 Tensor Core（FlashAttention-3/4、SageAttention/FP8 PV、MXFP8 `scaled_mm`） | `hypothesis` | Hopper/Blackwell 具备原生 FP8/FP4 路径，无需手写 INT8 移位/7-bit 无符号 `P` 核 | 切勿将昇腾 `FRACTAL_NZ` / INT8-PV 核策略照搬至具备原生 FP8 的 GPU |

## 核心优化机制（单变量与 PMU 实证）
1. **双模式稠密 INT8-PV + 单核融合解包/量化/转置（单变量 `-6.420 s`）**：
   - 将 Cube2 `P×V` 升级为 INT8×INT8：8-bit 模式将归一化概率移位至 `[-125, 125]`（配 `v_bias` 补偿），7-bit 模式直接用无符号 `[0, 125]` 彻底省去 `vadds(-125)` 与 `v_bias` 读写，并将 32 KB `p_s8` MTE3 写回隐藏在规约 Levels 2–5 之后。
   - 对 `V` 先减按子段统计的 per-channel 均值再量化转置，并把 `v_scale/v_mean` 元数据紧贴打包在 `V` 张量后半段，零额外张量传递。
2. **融合 K-Group（K-4096）尺度共享重缩放（单变量再 `-2.551 s` → `-2.730 s`）**：
   - 块级量化 Attention 每 128 tokens 切换一次 K scale 会频繁触发 Cube1 `set_quant_pre` 造成大量 `PIPE_FIX` 停顿。
   - 在解包核内直接跨 32 块（`4096` tokens）求 `max(k_scale)` 并在 UB 内 `vconv_s82f16 → vmuls → vconv_f162s8r` 原地重缩放（单核仅 `0.059 ms`，bit-exact），消除 ~97% 的 `PIPE_FIX` 停顿。
3. **扩散模型按步/按层精度梯度保护（单变量消融实证）**：
   - 实测扩散去噪步敏感度呈强烈递减：**Step 0 必须保持 FP16**（锚定全局构图）→ **Steps 1–2 用 8-bit + K-128** → **Steps 3–19 全 50 层切 7-bit + K-4096**，稳态 `1.891 s/step` 且守住 `PSNR = 30.95 dB / SSIM = 0.9435`（保底档 `Steps 4–19, L00..47` 可达 `31.31 dB`，仅慢 `+0.18 s`）。
4. **Ascend C Vector 核与 `FRACTAL_NZ` 编码准则（PMU 实证）**：
   - **消除 UB Bank 冲突**：双缓冲地址按 `mod-1024 / mod-2048` 错位，替换高开销 `TQue` 为裸 `TBuf`，合并 `pipe_barrier`（实测 Attention `ResourceConflict 22.9% → 0%`，`f2bc/swiglu` Vector 利用率达 `92.5–94.2%`，单核提速 `1.32–1.38×`）。
   - **选择性 `FRACTAL_NZ`（format 29）**：仅对大输出维度（`out >= 7168`）W8A8 权重转 NZ，实测 `QuantBatchMatmulV3` 达 `495–536 TOPS`（84–91% 峰值）。

## 何时别用与无收益场景（When NOT to use / No-Gain）

### 无明显收益场景（No-Gain）
- **对处于非关键路径的微核做极致优化**：例如两阶段消尾波 `unpack_vq` 核单卡微基准提速 **`1.26×`**（`0.423→0.337 ms`，`915 GB/s`），但 8 卡端到端 DiT 反增 `+0.012 s`，因其执行窗口完全被异步 `K0` All-to-All 等待掩盖；同样 `kgroup` 预取重构净变化仅 `-0.001 ms`。关联实证：[910B3 屋顶线与无收益复盘](../../cases/2026-12-08-ascend-910b3-dit-roofline-and-no-gain-attempts.md)。
- **在非 4096 对齐或超长（`>128K`）序列上强开 INT8-PV**：`pad >= 256` 触发切片会截断尾部元数据，`S_padded > 131,072` 超出 UB 1024-block 尺度表上限（`4096 B`），必须自动优雅回退 FP16。

### 负优化与副作用（Regression / Pitfalls）
- **在 910B3 上交错调度 Cube1 + Cube2**：破坏 128 KB `L0C` 的 2-bank ping-pong（`unitFlagMode=3`），实测 `aic_fixpipe_time` 从 `3.83 → 6.24 ms`，`H=2` Attention 反慢 **`+39.4%`**（`6.72 → 9.37 ms`）。
- **在 20 Cube 核上融合超大输出 QKV `FRACTAL_NZ` W8A8 MatMul**：合并 `14,336–21,504` 输出通道后分块与 L2 局部性退化，单卡反慢 `+0.058 / +0.084 ms`（`415.6` vs `425.9 TOPS`）。
- **Ascend C Vector 核中 `copy_ubuf_to_ubuf → vmuls` 漏 `pipe_barrier(PIPE_V)`**：7-bit 通用分支（`sb=8/16`）在缺 barrier 时**零报错、零 NaN** 却静默产出 `maxDiff = 65536, cos = 0.01–0.23` 错图；凡 `copy_ubuf_to_ubuf` 后紧接同址矢量读写必须显式插 `pipe_barrier(PIPE_V)`，且单卡测试必须全覆盖 `sb ∈ {8, 16, 32} × {7b, 8b}` 与非 4096 倍数长度。
- **扩散早期步激进量化与 80% 无训练块稀疏**：Step 0 切 8b（`PSNR 29.43 dB`）、Steps 1–2 启 K-4096（`28.66 dB`）、50L VLM TP8 W8A8（省 `3.48 GiB/卡` 但 `27.45 dB`）及 80% 块稀疏（提速 `-13.27 s` 但 `25.36 dB`）均跌破 `>30 dB` 高保真门控，仅适合明确放宽画质阈值或极端显存受限的备选档。

## 验证方式与观测指标（How to verify）
- **必看指标**：单核微基准相对 FP16 参考的 `max_diff`、`cos`、`nan/inf`（覆盖 `4K–128K`、`sb=8/16/32`、`pad=0/255/256`）；端到端 `REPEATS=3` 确定性中位耗时、DiT 步均耗时、Peak HBM、视频 PSNR/SSIM 与音频余弦。
- **Profiler 证据**：`msprof` / `torch_npu.profiler` Level 1 检查 `aic_mac_ratio`（目标 `>74%`）、`aic_fixpipe_time`（确认未因 `L0C` 拆分暴涨）、`ResourceConflict`（目标 `0.0`）、`L2 read hit`（`>99%`）以及跨卡关键路径归属。

## 实证案例与关联条目
- 关联硬件卡：[Ascend 910B 硬件约束档案](../hardware/ascend-910b.md)
- 关联调度与显存页：[Ascend NPU SP 量化 All-to-All 流水、队列限流与显存治理](npu-ascend-sp-quanta2a-comm-overlap-and-memory.md)
- 正向实证：[8×Ascend 910B3 多模态音视频扩散模型全链路多步消融复盘](../../cases/2026-12-08-ascend-910b3-multimodal-dit-av-inference-ablation.md)
- 无收益/反例实证：[8×Ascend 910B3 长序列稠密扩散推理屋顶线与无收益/回滚尝试复盘](../../cases/2026-12-08-ascend-910b3-dit-roofline-and-no-gain-attempts.md)
