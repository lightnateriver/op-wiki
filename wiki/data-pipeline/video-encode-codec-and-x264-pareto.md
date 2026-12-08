---
title: "视频重编码格式选型（H.264/H.265）、软硬编边界与 x264 Preset/CRF 帕累托"
domain: data-pipeline
granularity: L3
accelerator: [cpu, gpu]
chip: [5090, x86, 910b, arm64]
interconnect: [single-card, pcie]
bottleneck: [cpu-bound, io-bound, compute]
model_arch: [data-only]
hardware: "1x/8x NVIDIA RTX 5090 (3 NVENC engines/GPU, default host cap 8 sessions across 8 GPUs) + Linux x86_64 CPU"
stack: "FFmpeg (libx264 / libx265 / h264_nvenc / hevc_nvenc) + VMAF / PSNR / SSIM"
os_env: "Linux x86_64"
status: verified
updated: 2026-12-08
tags: [video-encode, h264, h265, nvenc, libx264, libx265, crf, preset, vmaf, psnr, 5090]
sources:
  - cases/2026-12-08-rtx5090-video-codec-h264-h265-soft-vs-nvenc-ablation.md
  - cases/2026-12-08-rtx5090-video-vlm-pipeline-ablation.md
  - cases/2026-12-08-ascend-910b3-multimodal-dit-av-inference-ablation.md
---

# 视频重编码格式选型（H.264/H.265）、软硬编边界与 x264 Preset/CRF 帕累托

## 一句话结论
> 在训练数据预处理/归档重编码（0 B 帧、~2 s 闭合 GOP、高保真交付、下游高频解码）场景中，**默认坚持 H.264 + CPU 软编 `libx264`**：`veryfast / CRF 20` 可省 **`-23.7%`** 存储且速度持平，`superfast / CRF 22` 可提速 **`1.66×`** 且体积反降 **`-4.8%`**；而 GPU NVENC 仅适合 **4K 60fps 重载（快 `2.5–2.7×`）** 或 **宿主机 CPU 已接近饱和（80–89%）且已解锁多路 NVENC 会话** 的在线/同机流水线卸载。

## 场景分界：何时走 CPU 软编 H.264 vs 何时走 GPU NVENC

| 决策维度 | 选 **CPU 软编 H.264（`libx264`）** | 选 **GPU NVENC 硬编** |
| :--- | :--- | :--- |
| **典型场景** | 离线重编码与存储归档、CPU 有余量、下游训练/质检高频反复解码 | ① **4K 60fps** 重载编码；② 同机多阶段管线 **Host CPU 已吃满（80–89%）** 需卸载重编码算力 |
| **存储与体积** | 更省体积（同目标码率比 NVENC 小 **`15.1%`**：`315.4 vs 371.6 MB`） | 实时硬件电路搜索较粗放、VBR 易冲高，体积偏大 **`+15.1%`** |
| **消费卡并发约束（RTX 5090）** | 无驱动会话上限，随 CPU 核数线性扩展 | 单卡物理虽有 3 个 NVENC，但**默认驱动下 8 卡整机仅能同时开 8 路 NVENC**；若需拉满 24 路物理引擎乃至 6 路/卡高并发，须采用特定方式解锁会话限制（并配合 [8 槽 Pinned Ring](video-decode-nvdec-hybrid-and-nonref-skip.md) 防非阻塞流 UV 撕裂） |
| **编码格式建议** | 优先 **H.264**（避免 H.265 拖慢下游解码 `~20%`） | 仅当业务明确指定 HEVC 输出或 4K 高帧率卸载时选用 `hevc_nvenc` / `h264_nvenc` |

## 适用前提（When to use）
- **主导瓶颈**：数据预处理链路重编码阶段耗时高（`CPU-bound`）、对象存储体积成本敏感（`IO-bound`）或下游训练/质检频繁重读视频切片。
- **负载特征**：8-bit 4:2:0 SDR、0 B 帧、约 2 s 闭合 GOP 的跨分辨率切片（360p–4K 60fps）。
- **生效前置条件**：评测时必须基于冻结参考 YUV、锁定色彩标记并关闭自动色彩空间转换，同时考核体积、速度与 VMAF/PSNR（含 P5/最低整段）。

## 多硬件与平台适配矩阵（Hardware Matrix）

| 平台 / 芯片 | 对应实现或关键开关 | 实证状态 | 典型收益与拐点 | 平台特有坑点 / 无收益边界 |
| :--- | :--- | :--- | :--- | :--- |
| x86 CPU + NVIDIA RTX 5090 (`x86 / 5090`) | CPU：`libx264 veryfast/CRF20`（均衡）或 `superfast/CRF22`（极速）；GPU：4K 60fps 或高 CPU 负载时走 NVENC（解锁会话 + 8-slot Pinned Ring） | `verified` | `veryfast/CRF20` 省存储 `-23.7%`；`superfast/CRF22` 快 `1.66×` 且 `-4.8%` 体积；NVENC 仅在 4K 60fps 快 `2.5–2.7×` | 默认驱动 8×5090 整机限 8 路 NVENC（受限环境 2 路下 `≤1080p` 速度反慢于 CPU）；NVENC 体积大 `+15.1%`；x264 `fast/medium` 更慢且更大 |
| 数据中心 NVIDIA GPU (`h100 / l40s / gb300`) | 无消费卡整机 8 路 NVENC 驱动限制（注意部分纯计算卡无 NVENC，需查具体 SKU） | `hypothesis` | 具备物理 NVENC 的数据中心卡可按并发实测拐点 | 体积膨胀规律（实时硬件编 vs 软编）大概率仍成立，需实测 |
| Ascend NPU / ARM64 (`910b / arm64`) | **在线生成推理尾段异步封装**：4 槽 Pinned Ring + PyAV `libx264` `ultrafast / CRF 18`（`threads=0`）；离线重编码仍待独立标定 | `verified`（在线生成 768p 5s 封装） | `2→4` 槽 pinned ring 消 `slot_wait`（`0.33 s → 78–89 µs`）；`fast→ultrafast` 省 `-0.35 s`；`CRF 10→18` 再省 `-64 ms`（`2.849→2.785 s`）且体积 **`25.0 → 8.8 MB`（`-64.5%`）** | 仅验证在线生成尾段封装（追求极致低延迟，非离线最高压缩比）；离线大批量归档的 ARM64 `veryfast/superfast` 帕累托曲线与 DVPP 硬编仍待实测（`hypothesis`） |

## 核心优化机制（单变量实证）
1. **x264 `Preset × CRF` 帕累托三档选型（较 `veryfast / CRF 18` 基线：`163.4 MB / 28.7 FPS`）**：
   - **默认均衡首选 — `veryfast / CRF 20`**：体积 **`-23.7%`**（`124.7 MB`）、速度持平（`29.2 FPS`）、中位 VMAF `95.41 (P5 93.45)` / PSNR `46.05 dB`。
   - **速度优先甜点 — `superfast / CRF 22`**：编码提速 **`1.66×`**（`47.6 FPS`），且体积仍小 **`-4.8%`**（`155.5 MB`），中位 VMAF `95.92 (P5 94.30)` / PSNR `46.82 dB`。
   - **极致省存储档 — `veryfast / CRF 22`**：体积 **`-41.7%`**（`95.3 MB`）、提速 `13%`（`32.5 FPS`），但有 `4/20` 条 VMAF P5 `<90`（最低 `83.11`），需配合低分抽检。
2. **按分辨率混合路由（CPU 软编 + 4K 60fps 按需 NVENC）**：
   - 将绝大多数 `≤1080p` 切片留在 CPU `libx264`，仅把 **4K 60fps** 重载路由到 NVENC（实测 `28.2–33.2` vs `11.6–15.2 FPS`，提速 `2.5–2.7×`），兼顾小体积与长尾吞吐。

## 何时别用与无收益场景（When NOT to use / No-Gain）

### 无明显收益场景（No-Gain）
- **高保真 0 B 帧训练切片盲切 H.265**：软编仅省 `2.3%` 存储（`155.88 vs 159.51 MB`），硬编反而大 `+2.6%`（`188.19 vs 183.42 MB`），却让下游视觉过滤/训练高频解码慢 **`~20%`**，得不偿失。关联实证：[H.264/H.265 软硬编与 x264 消融复盘](../../cases/2026-12-08-rtx5090-video-codec-h264-h265-soft-vs-nvenc-ablation.md)。
- **CPU 充裕且常规 `≤1080p` 负载下全面迁移 RTX 5090 NVENC**：在默认消费卡驱动会话受限（整机 8 路 / 单卡测试环境 2 路配额）下，单任务中位速度反低于 CPU `libx264`（`15.9–17.8` vs `42.0 FPS`）且体积大 **`+15.1%`**。

### 负优化与副作用（Regression / Pitfalls）
- **x264 固定 CRF 18 下选 `fast` 或 `medium` 追求高压缩率**：速度大跌 **`1.9×–2.4×`**（`12.8 / 10.1` vs `24.3 FPS`），体积反增 **`+4.4%–5.0%`**（固定 CRF 下更慢 preset 改变了心理视觉/前瞻量化基准）。
- **x264 仅将 `veryfast` 切为 `superfast` 却不提高 CRF**：`superfast` 关闭了 MB-tree 与码率控制前瞻（单条实测重开 MB-tree + 10 帧前瞻即由 `3.36 → 1.64 MB`），导致总体积暴涨 **`+69.5%`**（`163.4 → 276.9 MB`）；必须同步切到 `CRF 22`。
- **高并发 NVENC 未解锁驱动会话或未配多槽 Pinned Ring**：8×5090 默认驱动整机超 8 路即阻塞/失败；高并发非阻塞流提交缺少 8-slot pinned ring 会引发静默 UV 撕裂（详见 [视频解码与非阻塞 NVENC DMA](video-decode-nvdec-hybrid-and-nonref-skip.md)）。

## 验证方式与观测指标（How to verify）
- **必看指标**：同源冻结 YUV 下的总文件体积（MB）、编码速度（FPS，分别看 `≤1080p` 中位与 `4K 60fps`）、中位与 P5 VMAF、整段最低 PSNR、以及下游解码吞吐影响。

## 实证案例与关联条目
- 关联硬件卡：[NVIDIA RTX 5090 硬件约束档案](../hardware/nvidia-5090.md)
- 关联解码与 DMA 页：[混合视频解码（NVDEC/CPU）、异步 CUVID 与非阻塞 NVENC DMA](video-decode-nvdec-hybrid-and-nonref-skip.md)
- L0 排查树：[数据管线饥饿排查决策树](../../playbooks/data-pipeline-triage.md)
- 实证案例：[H.264/H.265 软硬编与 x264 Preset/CRF 帕累托消融复盘](../../cases/2026-12-08-rtx5090-video-codec-h264-h265-soft-vs-nvenc-ablation.md) · [8×RTX 5090 视频转码与 2B VLM 管线多步消融复盘](../../cases/2026-12-08-rtx5090-video-vlm-pipeline-ablation.md) · [8×Ascend 910B3 多模态音视频扩散推理多步消融复盘](../../cases/2026-12-08-ascend-910b3-multimodal-dit-av-inference-ablation.md)
