---
title: "数据管线饥饿排查决策树"
domain: data-pipeline
granularity: L0
accelerator: [gpu, npu, cpu]
chip: any
interconnect: [numa, pcie, any]
bottleneck: [io-bound, cpu-bound, memory-cap, launch-bound, numa-remote, os-sched]
status: seed
updated: 2026-12-08
tags: [playbook, triage, data-pipeline, dataloader]
sources: []
---

# 数据管线饥饿排查决策树

> **状态说明**：本文件为初始 `seed` 排查骨架，后续结合你的实际数据形态（文本 Tokenize、多模态图文/视频解码、Parquet/WebDataset、PyTorch DataLoader / Ray Data / DALI）持续迭代，并链接具体 L1–L4 文档。
> **核心铁律**：用 **“替换假数据（Synthetic / Cached Batch）”** 5 分钟内做完二分——先证明慢在数据管线而不是 GPU 计算，再沿 **存储 IO → 反序列化/解码 → CPU 变换 → 进程间传输（SHM/IPC） → H2D 拷贝** 逐段定位。

## 0. 开查前必收基线信息
> 统一采集口径参见 [`probes/env-topology.sh`](../probes/env-topology.sh) 与 [`probes/dataloader_probe.py`](../probes/dataloader_probe.py)。

- **数据形态与存储**：样本平均大小、文件数（是否百万小文件）、格式（Parquet / WebDataset tar / Arrow / 散落 jpg+json）、存储介质（本地 NVMe / 分布式文件系统 / 对象存储）。
- **管线栈**：框架与版本（PyTorch DataLoader / Ray Data / Mosaic Streaming / DALI 等）、`num_workers`、`prefetch_factor`、`pin_memory`、`persistent_workers`、是否多卡 DDP/FSDP。
- **硬件资源**：每卡可分到的 CPU 物理核数、宿主机内存与 `/dev/shm` 大小、网卡/磁盘理论带宽上限。
- **基线指标**：单步 `data_time` vs `compute_time`、样本吞吐（samples/s 或 MB/s）、GPU 利用率波形。

## 1. 症状分流表（Symptom → 第一检查项 → 瓶颈定性）

| 观测症状 | 第一检查项 | 若成立，瓶颈大概率是 | 优先查看粒度与方向 |
| :--- | :--- | :--- | :--- |
| **GPU 利用率呈锯齿状（周期性掉到 0%）** | 统计每个 step 的 `data_time` 和 `step_time`；跑一轮纯内存假数据对比 | 若假数据下 GPU 立刻拉满 → **确认数据管线饥饿** | 进入 Step 2 定位具体阻塞段 |
| **每个 Epoch 开头或固定间隔卡顿几秒到几十秒** | 检查 `persistent_workers`、是否每轮重建 worker / 扫描目录 / 读取大元数据索引 | **Worker 重建 / 文件列表元数据风暴 / 大随机 Shuffle 缓冲** | **L1/L2**：开 `persistent_workers`、预生成索引 manifest、改分片级顺序读 + 局部 Shuffle Buffer |
| **CPU 利用率不高，但 `iowait` 高或读吞吐远低于盘/网带宽** | `iostat -xz 1`、网络监控、查看单文件大小与 IOPS | **小文件随机读 / 元数据 IOPS 受限（IO-bound）** | **L1**：合并打包为顺序大文件（WebDataset / Parquet / MDS 分片）、调大顺序预读与并发读流 |
| **CPU 核打满（接近 100%），IO 很闲** | `htop` / `py-spy` 采样子进程热点函数 | **CPU 解码 / 反序列化 / 数据增强瓶颈（CPU-bound）** | **L1/L3**：高耗时固定预处理离线化、换更快的解码器或 GPU 解码（DALI/nvJPEG）、用 Arrow/mmap 减少 Python 反序列化拷贝 |
| **加 `num_workers` 反而变慢或报 `Bus error` / OOM** | 检查 `/dev/shm` 使用率、宿主机内存、各 Worker 内存与 OpenMP/OpenCV 线程数 | **多进程线程爆炸（CPU 争抢）** 或 **共享内存 `/dev/shm` / Copy-on-Write 内存膨胀** | **L2/L3**：限制 worker 内 `OMP_NUM_THREADS=1` / `cv2.setNumThreads(0)`、扩容 `/dev/shm`、避免在 Dataset 里存大 Python dict/list（改 Arrow/numpy mmap） |
| **数据已就绪，但 Profiler 显示大段 `cudaMemcpy` 或 `pin_memory` 阻塞** | 看 PyTorch Profiler 中 `aten::to` / `pin_memory` 是否阻塞计算流 | **同步 H2D 拷贝或同步锁页内存分配未 Overlap** | **L2/L3**：复用双缓冲 Pinned Ring + `to(device, non_blocking=True)` + 独立 Copy Stream（详见 [Blackwell 精度与无损优化](../wiki/inference/gpu-blackwell-precision-and-vlm-quant-tradeoffs.md)） |
| **Ray Data 多卡管线周期性全机冻结 30–40 s，或报 `backpressured:tasks(ResourceBudget)`** | 查 Driver 日志是否卡在 Dashboard `/api/v0/tasks`，核对常驻 Actor `num_cpus` 总和与宿主机核数 | **IssueDetector 同步阻塞事件循环** 或 **Ray 逻辑核被常驻 Actor 占满饿死内部算子** | **L2**：清空 `issue_detectors_config.detectors`、给高并发 CPU Actor 设小数 `num_cpus`、小块 + LRU 派发（详见 [Ray Data 调度与背压治理](../wiki/data-pipeline/ray-data-scheduling-and-backpressure.md)） |
| **视频管线增加 GPU 硬解并发后，单路解码/编码启动时长反暴涨 50%+** | 用进程级 `K=1..N` 探针测单卡 NVDEC 扩展曲线，对照 `nvidia-smi dmon` 的 `DEC/ENC` 与各阶段等待 | **突破单卡物理 NVDEC 引擎并发拐点**（如 RTX 5090 `K=8`）引发驱动/上下文争用 | **L3**：锁定 `nvdec_credits`、解码完提前归还槽位、对 `≤1080p` 溢出流走机会式 CPU 软解（详见 [混合视频解码与非参考帧跳过](../wiki/data-pipeline/video-decode-nvdec-hybrid-and-nonref-skip.md)） |
| **混合分辨率视频管线 CPU 高、GPU 喂料空等，且日志频现解码器重建或子进程开销** | 统计 `ffprobe` 子进程 fork 次数、解码器 `reconfigure` 淘汰次数与 CUVID 每帧同步耗时 | **非标音轨反复 fork 外部探针**、**解码器软件上下文池过小颠簸**或**硬解逐帧 sync 拖垮 CPU** | **L3**：改纯 PyAV 进程内头探针（消 `ffprobe` fork）、扩容 `CUvideodecoder` LRU 池（如 `24→40`）、改同流异步多槽 unmap 环（详见 [混合视频解码与非参考帧跳过](../wiki/data-pipeline/video-decode-nvdec-hybrid-and-nonref-skip.md)） |
| **CPU 视频作业占槽低，或批尾很长** | 对照实际 CPU 秒、已就绪数量、估算及实时内存、最后批次启动时间 | 无就绪可能卡在原生 PTS 或依赖。就绪多、实际内存有余且账面见底，查内存准入。最后一批已发出则查排空 | **L2**：先分类空槽，再做一阶段的同机对照。 [CPU 视频调度](../wiki/data-pipeline/cpu-video-qc-slot-scheduling.md) |

## 2. 二分排查步骤

### Step 1：假数据对照实验（必做）
构造一个常驻 GPU/内存的固定假 Batch 跑 50 step：
- 吞吐几乎不变 → 瓶颈在训练/推理计算或通信，**立刻停止折腾 DataLoader**。
- 吞吐暴涨 → 明确是数据管线问题，记下理论上限吞吐作为本次优化目标。

### Step 2：裸吞吐测速（不经过模型）
单独循环遍历 DataLoader（只计时取 batch，不做模型 forward），逐层剥离：
1. **只读原始文件不解码** → 测出存储/网络读带宽上限；
2. **加上解码与 Transform** → 定位是否卡在图像/视频/JSON/Tokenizer；
3. **加上 `batch` 拼装与 H2D** → 定位是否卡在 `collate_fn`、IPC 序列化或未异步拷贝。

### Step 3：盯紧多卡放大效应
单卡测试正常、8 卡训练变慢时，90% 是因为：
- `总 worker 数 = 卡数 × num_workers` 超出物理 CPU 核数或引发 OpenMP 线程乘数爆炸；
- 8 卡同时从同一对象存储/目录抢元数据 IOPS；
- 8 卡各自复制一份全量元数据索引导致宿主机内存被吃光；
- 跨 NUMA 节点搬运数据或容器 cgroup 静默 CPU 限流（详见 [host-os-triage.md](host-os-triage.md)）。

## 3. 常见误判清单
- **把排队、节点部署和业务计时混在一起**。预留容量、端点状态、实际 Worker 与首个业务阶段分别核验。旧日志若只记完成事件，时间线右端的空白可能是尚在运行的长任务。
- **按完成条数判断视频吞吐，或按满槽率估整批时间**。固定候选集和时间窗，复核完成的原片小时、出片密度与最后完成源。先拆估算导致的阻塞、真实内存压力和就绪耗尽，再判断预取或算子加速。 [局部与整批复盘](../cases/2026-12-08-cpu-video-qc-pipeline-ablation.md)
- **无脑调大 `num_workers` 和 `prefetch_factor`**：会指数级放大内存和 `/dev/shm` 占用，还可能把 CPU 切换开销打爆。
- **忽略 Python 对象跨 fork 的写时复制（CoW）**：Python 引用计数每次读取都会修改对象头，触发页面复制导致每个 worker 独享一份内存；大索引应存成 `numpy` / `pyarrow` / `mmap` 只读缓冲区。
- **只看平均 `data_time` 不看 P99**：分布式训练受木桶效应支配，只要 1 张卡偶发慢 IO（straggler），所有卡都会在 AllReduce 处空等。
- **凭单卡孤立测速就把全链路视频预处理全切到 GPU NVDEC**：单卡空闲时 NVDEC 虽比 CPU 软解快数倍，但若同卡还有其他阶段高并发占满 NVDEC 槽位，会触发 >90% 准入超时回退并拖垮全链路（详见 [混合视频解码与非参考帧跳过](../wiki/data-pipeline/video-decode-nvdec-hybrid-and-nonref-skip.md)）。
- **用 `sws_bicubic` 融合缩放替代高精度缩放不做暗场抽检**：部分码流（如暗场 BT.709）会产生色阶偏移导致下游视觉模型出现严重余弦离群，换缩放后端务必抽检全量 `p01/min` 精度。
- **上游解码喂料仍饥饿时盲目先优化下游 GPU 算子**：在 15,763 条 8×5090 实测中，先做 GPU 侧局部加速而未打通异步 CUVID 与 40 槽解码池时，端到端收益为 `0%`（甚至 SM 跌至 `80.5%`）；必须先看 `input_wait` 确认喂料不饿再压榨算子。
- **异步多槽 Pinned DMA 环不配 `cudaEvent` 围栏或槽数小于并发子批数**：高并发下不会报错但会静默覆写前一批读出缓冲（实测 `0.6%` 样本分数串片），务必确保 `ring_slots >= max_inflight × sub_slots` 并加逐槽事件围栏。
- **训练视频重编码迷信 `x264 fast/medium` 或盲切 H.265 / NVENC**：固定 CRF 18 下 `fast`/`medium` 比 `veryfast` 慢 `1.9–2.4×` 且文件反大 `4–5%`；高保真 0 B 帧口径下 H.265 仅省 `2.3%` 存储却拖慢下游解码 `~20%`；且 8×5090 默认驱动整机限 8 路 NVENC、体积大 `+15.1%`（详见 [视频重编码格式与 x264 帕累托选型](../wiki/data-pipeline/video-encode-codec-and-x264-pareto.md) 与 [编码消融复盘](../cases/2026-12-08-rtx5090-video-codec-h264-h265-soft-vs-nvenc-ablation.md)）。
