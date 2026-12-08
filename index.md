# op-wiki 总路由索引

> **Agent 检索协议**：先按目标硬件读取对应 `wiki/hardware/` 档案卡，并用本页或 `python scripts/query_kb.py --chip ... --arch ... --outcome ...` 定位 **1–3 篇**最相关文档再读取；跨硬件/跨 OS 迁移未验证结论必须降级为 `hypothesis`。

---

## L0 诊断入口（Symptom → Bottleneck，先定性再优化）

| 文档 | 适用症状 | 状态 |
| :--- | :--- | :--- |
| [推理延迟与吞吐排查决策树](playbooks/inference-triage.md) | GPU/NPU 推理 TTFT 高、TPOT 慢、吞吐低、多卡通信差或 OOM | `seed` |
| [数据管线饥饿排查决策树](playbooks/data-pipeline-triage.md) | 训练/推理卡等数据、DataLoader 慢、CPU 满或磁盘/网络 IO 高 | `seed` |
| [Host CPU、内存、NUMA 与 OS 排查决策树](playbooks/host-os-triage.md) | 跨 NUMA 掉速、ARM64 64KB 页/内存碎片、THP/C-state 尾抖、cgroup 静默限流 | `seed` |

---

## 硬件约束档案（`wiki/hardware/` · 调优与跨卡迁移必读）

> 遇到不在下表中的新硬件（加速卡或 CPU 平台），按 `.agents/rules/placement-and-taxonomy.md` 第 3 节与 `templates/hardware.md` 新建档案卡并登记到本表。

| 硬件档案卡 | 类别 | `chip` 标签 | 互联重点 | 状态 |
| :--- | :--- | :--- | :--- | :--- |
| [Ascend 910B 硬件约束档案](wiki/hardware/ascend-910b.md) | NPU | `910b` | HCCS / RoCE（910B3 64G、20 Cube/40 AIV、128 KB `L0C`、双分配器池与 SDMA/TDP 实测） | `verified` |
| [Ascend 910C 硬件约束档案](wiki/hardware/ascend-910c.md) | NPU | `910c` | HCCS / RoCE | `seed` |
| [Ascend 950 硬件约束档案](wiki/hardware/ascend-950.md) | NPU | `950` | HCCS / RoCE | `seed` |
| [NVIDIA RTX 5090 硬件约束档案](wiki/hardware/nvidia-5090.md) | GPU | `5090` | 单卡 / PCIe（无 NVLink，32GB，实测 `sm_120` 精度/NVDEC 拐点） | `verified` |
| [NVIDIA H100 硬件约束档案](wiki/hardware/nvidia-h100.md) | GPU | `h100` | NVLink 4.0 / PCIe / IB | `seed` |
| [NVIDIA GB300 硬件约束档案](wiki/hardware/nvidia-gb300.md) | GPU | `gb300` | NVL72 / Grace C2C / IB | `seed` |

---

## L1 系统与架构级（粗粒度：链路拆分、并行拓扑、数据布局）

### 推理优化（Inference · L1）
- _（待沉淀：PD 分离、TP/PP/EP 并行策略与多硬件通信墙、前缀缓存架构等）_

### 数据管线优化（Data Pipeline · L1）
- _（待沉淀：WebDataset/Parquet 分片布局、离线预处理 vs 在线增强边界、流式加载架构等）_

---

## L2 框架与执行调度级（中粒度：批处理、图捕获、并发预取）

### 推理优化（Inference · L2）
- [Ascend NPU 序列并行量化 All-to-All 流水、异步队列限流与显存治理](wiki/inference/npu-ascend-sp-quanta2a-comm-overlap-and-memory.md) — `verified` · `chip: 910b, arm64` · 先 INT8 量化 Q/K + Scale 尾打包（砍 2,000 次小 A2A）+ `(2,3,2)` 三段流水 + SDMA + 静态池 `lag=0`/回退 `lag>=1` 限流 + LRU 缓冲池 + 纯 CPU 噪声预采样重叠（含 `O` INT8 A2A、次流争抢与动态路径 `lag=0` 级联 OOM 反例）。

### 数据管线优化（Data Pipeline · L2）
- [Ray Data 多阶段流式管线调度、背压与周期冻结治理](wiki/data-pipeline/ray-data-scheduling-and-backpressure.md) — `verified` · `chip: 5090, x86` · 根除 40 s `IssueDetector` 冻结、小数 `num_cpus` 解锁 `ResourceBudget`、物理标定代价分片（8 卡极差 `1.58 s`）、Smith's Rule 门控前置与单分片直通（含 `tasks_in_flight=1` 及块间 `empty_cache()` 回滚反例）。

---

## L3 算子、量化与底层实现级（细粒度：Kernel、精度、零拷贝）

### 推理优化（Inference · L3）
- [Blackwell SM120 精度路径选择、VLM 量化离群保护与无损 BF16 优化](wiki/inference/gpu-blackwell-precision-and-vlm-quant-tradeoffs.md) — `verified` · `chip: 5090` · `sm_120` BF16/FP16-acc16/FP8/MXFP8 算力实测、VLM 激活离群保护、无损 BF16 融合与均衡管线量化无收益边界。
- [多模型共驻 TensorRT 显存治理、精度护栏与选择性 CUDA Graph](wiki/inference/gpu-tensorrt-multi-model-vram-and-cuda-graph.md) — `verified` · `chip: 5090` · `USER_MANAGED` 共享工作区削峰（`-3.71 GiB/GPU`）、短/长窗分桶零回退、ViT 浅层 BF16 黑帧护栏、`aux_stream` 双流并发与选择性 CUDA Graph（含 `opt_level=5` + `MAX_B=16` 触发 Myelin `CUDA error 901` 回滚反例）。
- [Ascend 910B 稠密 INT8-PV Attention、K-Group 重缩放与 Ascend C 算子融合](wiki/inference/npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md) — `verified` · `chip: 910b` · 双模式 INT8-PV（8b/7b `P`）+ K-4096 尺度共享重缩放 + 扩散步层精度调度（DiT `-19.4%`、PSNR `30.95 dB`）、`FRACTAL_NZ` 线性层（84–91% 峰值）与 UB bank 错位/`PIPE_V` barrier 红线（含 128 KB `L0C` 交错 Cube1+Cube2 反慢 `+39.4%` 与融合 QKV NZ 反退反例）。

### 数据管线优化（Data Pipeline · L3）
- [混合视频解码（NVDEC/CPU）、异步 CUVID、H.265 跳帧与非阻塞 NVENC DMA](wiki/data-pipeline/video-decode-nvdec-hybrid-and-nonref-skip.md) — `verified` · `chip: 5090, x86` · 5090 NVDEC `K=8` 拐点、CUVID 异步 4 槽 unmap 环（CPU `-45.9%`）与 `40` 槽 LRU 上下文池、纯 PyAV 头探针（消 `2,505` 次 `ffprobe` fork）、`TRAIL_N` 比特精确跳帧与多槽 Pinned Ring + `cudaEvent` 围栏。
- [视频重编码格式选型（H.264/H.265）、软硬编边界与 x264 Preset/CRF 帕累托](wiki/data-pipeline/video-encode-codec-and-x264-pareto.md) — `verified` · `chip: 5090, x86, 910b, arm64` · CPU 软编 H.264 vs GPU NVENC 场景分界（含 8×5090 默认整机 8 路 NVENC 会话上限与 4K 60fps 反转点）、x264 `veryfast/CRF20` 与 `superfast/CRF22` 离线甜点、ARM64 在线生成 `ultrafast/CRF18` + 4 槽环形封装实测及 `fast/medium`/H.265 反例。

---

## Host CPU、内存、OS 内核与底层原理（`wiki/system/` & `wiki/concepts/`）

### Host CPU / 内存 / OS 内核 / 工具（`wiki/system/`）
- _（待沉淀：`cpu-*` NUMA 绑核与线程争抢、`mem-*` jemalloc/THP/64KB 页、`os-*` cgroup/IO/RDMA、`gpu-*`/`npu-*` Profiling 指南）_

### 底层硬原理（`wiki/concepts/`）
- _（待沉淀：Roofline 与算术强度、Prefill Compute-bound vs Decode Memory-BW-bound、排队论与尾延迟等）_

---

## L4 实证案例与压测卡片（Cases）

- [实证案例总表（`cases/index.md`）](cases/index.md) — 按芯片、模型架构、瓶颈与 `outcome`（含 `no-gain`）检索真实 Benchmark、消融与踩坑复盘。

---

## 统一探测工具与自动化脚本（Probes & Scripts）

- [统一基线与 Profiling 探测包（`probes/README.md`）](probes/README.md) — GPU + NPU + Host CPU/NUMA/OS 全栈指纹、短窗口 Nsight/msprof 清单、DataLoader 二分脚本。
- 全栈精确筛选：`python scripts/query_kb.py --help`
- 结构与溯源校验：`python scripts/check_kb.py`
