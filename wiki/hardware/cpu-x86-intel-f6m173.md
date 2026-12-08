---
title: "Intel x86_64 Family 6 Model 173 可见平台档案"
domain: hardware
granularity: hardware
accelerator: cpu
chip: [x86, intel-f6m173]
interconnect: [numa, pcie]
model_arch: [audio, vlm, dense]
hardware: "Linux 来宾可见 Intel x86_64 CPUID Family 6 Model 173，264 个逻辑 CPU，配套单机 8× RTX 5090"
stack: "Linux / cgroup v1 / lscpu，对照工作负载使用 PyTorch 2.13.0 / vLLM 0.32.0 / FFmpeg"
os_env: "Linux x86_64，受测托管 worker 根 cgroup 240 CPU、1 TiB，裸机根控制器的对应硬上限未读到"
status: seed
updated: 2026-12-08
tags: [hardware-profile, cpu-quota, numa]
sources:
  - cases/2026-12-08-rtx5090-av-pipeline-ablation.md
---

# Intel x86_64 Family 6 Model 173 可见平台档案

## 1. 识别范围与计算约束

两侧归档的 CPUID 同为 GenuineIntel、family 6、model 173（十六进制 06_AD）、stepping 1，系统显示通用处理器名称。以下为操作系统可见拓扑。物理 SKU、实际频率、ISA 快路径吞吐和媒体编解码指令表现待核实。

## 2. CPU、内存容量与配额

| 观测项 | 裸机 | 托管 worker |
|---|---:|---:|
| 可见逻辑 CPU / 进程 affinity | 264 / 264 | 264 / 264 |
| 来宾拓扑 | 2 socket × 66 core × 2 线程，6 NUMA 域 | 2 socket × 66 core × 2 线程，6 NUMA 域 |
| 内核报告内存总量 | 约 1.44 TiB | 约 1.44 TiB |
| 根 cgroup v1 CPU 配额 | 记录为无限制的控制器值 | 240 CPU 等额 |
| 根 cgroup v1 内存上限 | 记录为无限制的控制器值 | 1 TiB |

上述上限来自测试进程可见的控制器。实际运行还需检查进程所属 cgroup 的祖先约束、CPU 限流增量、NUMA 分配和同节点争用。内存带宽、跨 NUMA 访存代价、页尺寸及本地盘性能缺少标定。

## 3. 互联拓扑与 GPU 扩展

单机八卡实验采用 PCIe 数据并行。GPU 到 NUMA 域的完整映射、PCIe 代际 / 宽度和跨机链路性能待现场探测。匹配的逻辑 CPU 数只说明可见配置，运行配额和实际喂料速度仍需实测。

## 4. 执行模型与 Host 耦合

FFmpeg/OpenCV 解码器可在每条轨迹内部继续创建线程。进程并发与线程数应同时观测。PRoot 对系统调用的跟踪、模型角色跨 CPU/GPU 的搬运及容器的 cgroup 配额是不同开销。相关实验分别对照执行路径和读帧线程数，证据限于归档工作负载。

## 5. Profiling 与核心指标

- 取 CPUID、`lscpu`、affinity、进程所在 cgroup 的 CPU/内存限制和限流计数。
- 用 `nvidia-smi topo -m` 与 NUMA 计数核对亲和性，带宽、页尺寸和物理拓扑按实测填写。
- 拆分实际 CPU 时间、最长分区墙钟、对象存储暂存、模型服务耗时和重试等待。

## 6. 关联实证案例

- [八卡音视频后处理消融](../../cases/2026-12-08-rtx5090-av-pipeline-ablation.md)
- [Linux 本地运行时与原生 CPU 准备](../system/os-local-runtime-and-native-preprocessing.md)
- 检索命令 `python scripts/query_kb.py --chip intel-f6m173`
