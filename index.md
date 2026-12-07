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
| [Ascend 910B 硬件约束档案](wiki/hardware/ascend-910b.md) | NPU | `910b` | HCCS / RoCE | `seed` |
| [Ascend 910C 硬件约束档案](wiki/hardware/ascend-910c.md) | NPU | `910c` | HCCS / RoCE | `seed` |
| [Ascend 950 硬件约束档案](wiki/hardware/ascend-950.md) | NPU | `950` | HCCS / RoCE | `seed` |
| [NVIDIA RTX 5090 硬件约束档案](wiki/hardware/nvidia-5090.md) | GPU | `5090` | 单卡 / PCIe（无 NVLink，32GB） | `seed` |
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
- _（待沉淀：Chunked Prefill / Continuous Batching、KV Cache 管理、CUDA Graph vs ACL Graph、Speculative Decoding 等）_

### 数据管线优化（Data Pipeline · L2）
- _（待沉淀：PyTorch DataLoader 并发与 `/dev/shm`、Ray Data / DALI 流水线、异步 Prefetch 与 H2D Overlap 等）_

---

## L3 算子、量化与底层实现级（细粒度：Kernel、精度、零拷贝）

### 推理优化（Inference · L3）
- _（待沉淀：FP4/FP8/INT8 权重与 KV 量化多硬件矩阵、FlashAttention/FlashInfer、算子融合、NCCL/HCCL 通信重叠等）_

### 数据管线优化（Data Pipeline · L3）
- _（待沉淀：Arrow/mmap 零拷贝反序列化、图像/视频解码卸载、内存对齐与 Pin Memory 细节等）_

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
