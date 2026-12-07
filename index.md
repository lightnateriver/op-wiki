# op-wiki 总路由索引

> **Agent 检索协议**：先按症状与粒度在本页定位（或运行 `python scripts/query_kb.py --domain ... --arch ... --outcome ...` 精确过滤），再只读取 **1–3 篇**最相关文档；回答前必须核对 `model_arch`、`hardware`、`stack`、`bottleneck` 前提及「何时别用与无收益场景」。

---

## L0 诊断入口（Symptom → Bottleneck，先定性再优化）

| 文档 | 适用症状 | 状态 |
| :--- | :--- | :--- |
| [推理延迟与吞吐排查决策树](playbooks/inference-triage.md) | TTFT 高、TPOT 慢、吞吐上不去、GPU 利用率低或 OOM | `seed` |
| [数据管线饥饿排查决策树](playbooks/data-pipeline-triage.md) | 训练/推理 GPU 等数据、DataLoader 慢、CPU 打满或磁盘/网络 IO 高 | `seed` |

---

## L1 系统与架构级（粗粒度：链路拆分、并行拓扑、数据布局）

### 推理优化（Inference · L1）
<!-- 新增示例：- [PD 分离与调度架构](wiki/inference/pd-disaggregation.md) — 长输入高并发下 Prefill/Decode 干扰；`status: verified` -->
- _（待沉淀：可按 `kb-ingest` 逐步补齐 PD 分离、TP/PP/EP 并行策略、路由与前缀缓存架构等）_

### 数据管线优化（Data Pipeline · L1）
<!-- 新增示例：- [WebDataset 与 Parquet 存储布局](wiki/data-pipeline/storage-layout.md) — 海量小文件随机读、对象存储吞吐受限；`status: verified` -->
- _（待沉淀：可按 `kb-ingest` 逐步补齐数据分片布局、离线预处理 vs 在线增强边界、流式加载架构等）_

---

## L2 框架与执行调度级（中粒度：批处理、并发参数、执行图）

### 推理优化（Inference · L2）
- _（待沉淀：Continuous Batching / Chunked Prefill、KV Cache 管理、CUDA Graph、Speculative Decoding 等）_

### 数据管线优化（Data Pipeline · L2）
- _（待沉淀：PyTorch DataLoader 并发与共享内存、Ray Data / DALI 流水线、异步 Prefetch 与 H2D Overlap 等）_

---

## L3 算子、量化与底层实现级（细粒度：Kernel、精度、内存与零拷贝）

### 推理优化（Inference · L3）
- _（待沉淀：FP8/INT4 权重与 KV 量化、FlashAttention/FlashInfer、算子融合、AllReduce/All2All 通信优化等）_

### 数据管线优化（Data Pipeline · L3）
- _（待沉淀：Arrow/mmap 零拷贝反序列化、图像/视频解码卸载、内存对齐与 Pin Memory 细节等）_

---

## 底层原理与通用系统（Concepts & System）

### 底层硬原理（`wiki/concepts/`）
- _（待沉淀：Roofline 与算术强度、Prefill Compute-bound vs Decode Memory-BW-bound、Amdahl 定律与排队论等）_

### 通用系统与工具（`wiki/system/`）
- _（待沉淀：Nsight Systems / PyTorch Profiler 读图指南、NUMA 与 PCIe/NVLink 拓扑、Linux Page Cache 与 IO 观测等）_

---

## L4 实证案例与压测卡片（Cases）

- [实证案例总表（`cases/index.md`）](cases/index.md) — 按模型架构、硬件、框架版本、瓶颈与 `outcome`（含 `no-gain`）检索真实 Benchmark 与踩坑复盘。

---

## 统一探测工具与自动化脚本（Probes & Scripts）

- [统一基线与 Profiling 探测包（`probes/README.md`）](probes/README.md) — 环境拓扑指纹、短窗口 Nsight 清单、DataLoader 裸吞吐二分脚本。
- 条件精确筛选：`python scripts/query_kb.py --help`
- 结构与溯源校验：`python scripts/check_kb.py`
