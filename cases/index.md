# 实证案例总表（L4 Cases）

> 本页汇总强绑定具体 **芯片/互联 + 脱敏模型/负载 + 框架与 OS 版本** 的真实优化案例，包括：
> - 专项多步消融调优（`success` / `partial`）
> - **参考知识库尝试但无提升（`no-gain`）**、失败或回滚复盘（`failed` / `reverted`）

| 日期 | 案例 | 领域 | 芯片（`chip`） | 架构（`model_arch`） | 瓶颈类型 | 框架/栈 | 结果（`outcome`） | 核心结论 | 状态 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 2026-12-08 | [单节点 x86 离线视频质检与切片的多步消融复盘](2026-12-08-cpu-video-qc-pipeline-ablation.md) | `data-pipeline` | `x86`, `xeon-8378c` | `data-only` | `cpu-bound` / `io-bound` / `memory-cap` / `os-sched` | `Ray Core / PyAV / FFmpeg / Lance` | `partial` | VP9 相邻窗口 CPU −17.4%，同机批次排序编码封装 −7.47%。含冷缓存、AV1、特征替换、全局老化、内存准入混杂与启动中断边界 | `verified` |
| 2026-12-08 | [RTX 5090 质检后音视频离线管线的常驻、CPU 路径与一致性消融](2026-12-08-rtx5090-av-pipeline-ablation.md) | `data-pipeline` | `5090`, `x86`, `intel-f6m173` | `audio`, `vlm`, `dense` | `cpu-bound` / `io-bound` / `memory-cap` / `launch-bound` | `vLLM 0.32.0 / PyTorch 2.13.0 / FFmpeg / Ray Cluster / PRoot` | `partial` | 640 条音频纯处理约减半，保留 7,041 条同版验收、画面与组件消融、缓存/并发回退及跨节点复测边界 | `verified` |
| 2026-12-08 | [8×RTX 5090 视频转码与 2B 级 VLM 向量化管线多步消融复盘](2026-12-08-rtx5090-video-vlm-pipeline-ablation.md) | `data-pipeline` | `5090`, `x86` | `vlm`, `data-only` | `cpu-bound` / `compute` / `os-sched` / `memory-cap` | `Ray Data 2.54 / PyTorch 2.10+cu128` | `success` | 纯 BF16 稳态提速 `+23.7%–24.5%`（`1,269–1,317 src-h/day/GPU`），53k 切片全量余弦 `0.9993`；含 10 项 `no-gain/reverted` 根因 | `verified` |
| 2026-12-08 | [8×RTX 5090 均衡多阶段管线中 VLM 8-bit/FP16 量化无显著端到端收益复盘](2026-12-08-rtx5090-vlm-quant-balanced-pipeline-no-gain.md) | `inference` | `5090`, `x86` | `vlm` | `compute` | `PyTorch 2.10+cu128 / Triton 3.6 / Ray Data 2.54` | `no-gain` | 孤立 MXFP8 GEMM `2.64×` / FP16-acc16 `1.36×`，但四引擎均衡管线端到端仅快 `+1.88%` / `+0.18%`，纯 BF16 精度误差小 `4.5×` 综合最优 | `verified` |
| 2026-12-08 | [8×RTX 5090 六模型纯 FP16/BF16 TensorRT 视频视觉质检管线三轮多步消融复盘](2026-12-08-rtx5090-multi-model-video-qc-trt-pipeline.md) | `data-pipeline` | `5090`, `x86` | `vlm`, `dense`, `data-only` | `compute` / `memory-cap` / `cpu-bound` / `io-bound` / `launch-bound` / `os-sched` | `PyTorch 2.10+cu128 / TRT 11.5 / Triton 3.6 / CUVID / Ray Data 2.44 / Lance 13.0` | `success` | 零 FP8 下纯处理提速 `2.80×`（`24.7→69.2 vh/GPU-h`）、稳态 SM `51.5%→91.5%` / 功耗 `94.5%`（`543/575W`）、FP32 仲裁 `11:11` 无偏；含 7 项 `no-gain/reverted` 根因 | `verified` |
| 2026-12-08 | [RTX 5090 视频编解码选型与 x264 Preset/CRF 消融复盘](2026-12-08-rtx5090-video-codec-h264-h265-soft-vs-nvenc-ablation.md) | `data-pipeline` | `5090`, `x86`, `iris-xe` | `data-only` | `cpu-bound` / `io-bound` / `compute` | FFmpeg / libx264 / NVENC / NVDEC / QSV / VMAF | `partial` | 89 个源的 NVDEC 与同机 CPU 解码像素一致。veryfast CRF 20 体积小 23.7%；保存慢 preset、码控、PTS 与色彩回滚边界，联合对照单列 | `verified` |
