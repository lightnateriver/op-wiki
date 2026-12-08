---
title: "Linux x86_64 通用 Host CPU 约束档案"
domain: hardware
granularity: hardware
accelerator: cpu
chip: x86
interconnect: [single-card, pcie, numa]
hardware: "Linux x86_64 Host；实测集群常见 252–264 逻辑 CPU，具体物理 SKU 未确认"
stack: "FFmpeg 7.0.2 static / libx264 / libx265 / Ray Data / PyTorch"
os_env: "Linux x86_64；CPU 型号、具体内核、页大小、NUMA 拓扑与 cgroup 限额需按机核对"
status: seed
updated: 2026-12-08
tags: [hardware-profile, cpu, x86, video-encode, data-pipeline]
sources:
  - cases/2026-12-08-rtx5090-video-codec-h264-h265-soft-vs-nvenc-ablation.md
  - cases/2026-12-08-rtx5090-video-vlm-pipeline-ablation.md
  - cases/2026-12-08-rtx5090-multi-model-video-qc-trt-pipeline.md
---

# Linux x86_64 通用 Host CPU 约束档案

## 1. 计算与原生精度特性

- 已测 libx264 单编码线程和 libx265 四编码线程的 8-bit 4:2:0 软件路径。具体 CPU ISA 派发、物理核数和频率待测。

## 2. 内存容量与带宽特征

- 冻结参考 YUV 的读盘和 MP4 写出占编码进程的墙钟时间。内存容量、带宽及 NUMA 访存影响缺少本案例实测。

## 3. 互联拓扑与多卡扩展墙

- 本例为单卡配对，未跨 NUMA 或多节点测扩展。逻辑 CPU 的可见数量由系统暴露，绑核、配额和物理拓扑需分别确认。

## 4. 执行模型与 Host 耦合特征

- 在同一个 x264 配置内逐一改 CRF 或 preset。CPU 软编吞吐会受到任务并发与读写竞争影响，至少核对编码墙钟和用户态加内核态 CPU 秒数。
- 同一 Linux Host 比软硬编应冻结输入，平衡运行顺序并把评分负载移出计时窗口。

## 5. Profiling 工具链与核心指标

- 用 FFmpeg 日志核对已启用编码参数，用 GNU time 记录进程 CPU 时间，与累计编码 FPS、MP4 文件大小和质量分布一起报告。ISA、核迁移或内存带宽瓶颈需另外采样。

## 6. 关联实证案例

- [视频编解码与 x264 消融](../../cases/2026-12-08-rtx5090-video-codec-h264-h265-soft-vs-nvenc-ablation.md) · [编码技术页](../data-pipeline/video-encode-codec-and-x264-pareto.md)
- 查询命令：`python scripts/query_kb.py --chip x86`
