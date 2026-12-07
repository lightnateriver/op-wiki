---
title: "推理延迟与吞吐排查决策树"
domain: inference
granularity: L0
accelerator: [gpu, npu]
chip: any
interconnect: any
bottleneck: [compute, memory-bw, launch-bound, comm, memory-cap, cpu-bound, numa-remote, os-sched]
status: seed
updated: 2026-12-08
tags: [playbook, triage, inference, llm-serving]
sources: []
---

# 推理延迟与吞吐排查决策树

> **状态说明**：本文件为初始 `seed` 排查骨架，后续随着你在具体框架（vLLM / SGLang / TensorRT-LLM 等）和硬件上的实测沉淀，持续补全阈值、命令和关联的 L1–L4 文档链接。
> **核心铁律**：不要靠直觉直接调参；先收集基线指标，再把问题二分到 **排队 / Prefill / Decode / 通信 / CPU调度 / 显存容量** 中的具体一类，再选最低风险的优化粒度。

## 0. 开查前必收基线信息
> 统一采集口径参见 [`probes/env-topology.sh`](../probes/env-topology.sh) 与 [`probes/inference-profile-checklist.md`](../probes/inference-profile-checklist.md)。

- **硬件与拓扑**：卡型、卡数、NVLink/PCIe 互联、显存容量与 HBM 带宽。
- **软件栈**：推理引擎与精确版本、CUDA/PyTorch/NCCL 版本、完整启动命令与量化配置。
- **负载画像**：输入/输出 Token 长度分布（P50/P95/P99）、并发数/QPS、Prefix 命中率、是否开启流式输出或 Speculative Decoding。
- **基线指标**：TTFT（P50/P99）、TPOT / ITL（P50/P99）、端到端吞吐（tokens/s）、KV Cache 使用率、Queue 排队时长。

## 1. 症状分流表（Symptom → 第一检查项 → 瓶颈定性）

| 观测症状 | 第一检查项 | 若成立，瓶颈大概率是 | 优先查看粒度与方向 |
| :--- | :--- | :--- | :--- |
| **TTFT 高，且队列等待时间占比高** | 看引擎 metrics 的 `time_in_queue` vs `prefill_time` | 请求排队 / 调度阻塞（或 KV Cache 满导致抢占/换出） | **L1/L2**：检查并发上限、KV 显存余量、Chunked Prefill、Prefix Caching、PD 分离 |
| **TTFT 高，队列不长，长 Prompt 下明显** | 看 Prefill 阶段 SM 利用率与算子占比 | **Prefill Compute-bound**（或长序列 Attention 算子慢） | **L2/L3**：Prefix Caching、Chunked Prefill、FlashAttention/FlashInfer 版本、TP 并行度或 PD 分离 |
| **TPOT（ITL）高，单请求就慢** | 看 Decode 阶段 HBM 带宽利用率 vs 加速卡空隙（bubble） | 高带宽占用 → **Decode Memory-BW-bound**；大量空隙 → **CPU Launch-bound / AICPU 同步** | Memory-BW → **L3** 权重量化/KV 量化、提高有效 Batch；Launch-bound → **L2** CUDA Graph / ACL Graph、减少 Python/AICPU 调度开销 |
| **TPOT 正常，但 P99 剧烈抖动（尖刺）** | 对照时间轴看尖刺是否与大 Prefill、GC、KV Preemption 或 Host 限流/THP 重合 | **Prefill 抢占 Decode**、**KV 驱逐重算** 或 **Host OS 抖动（`os-sched`）** | **L2/L1**：Chunked Prefill、控制 `max_num_batched_tokens`、PD 分离；Host 抖动转查 [host-os-triage.md](host-os-triage.md) |
| **多卡扩展效率差（TP=4/8 提速弱）** | 看 Nsight / msprof 中 NCCL / HCCL AllReduce 与 All2All 占比，并查拓扑 | **通信受限（Comm-bound）**（如 5090 纯 PCIe、跨节点或跨非直连拓扑） | **L1/L3**：核对 `wiki/hardware/` 对应芯片互联卡（优先 NVLink/NVL72/HCCS 域内 TP，纯 PCIe 优先 DP/量化单卡）、通信计算重叠 |
| **吞吐上不去，KV Cache 远未打满** | 检查 `max_num_seqs`、请求到达并发、Tokenizer/API Server CPU | **上游供给/框架调度/CPU 预处理瓶颈** | **L2**：压测发压端、异步 Tokenizer/Detokenizer、多 Worker API 进程 |
| **显存 OOM 或频繁 Preemption** | 看权重显存 + 激活峰值 + KV Cache 分配比例 + CUDA Graph 显存 | **显存容量受限（Memory-cap）** | **L2/L3**：降 `gpu_memory_utilization` 排查碎片、开启 KV 量化/权重量化、限制 `max_model_len` / CUDA Graph 捕获档位 |

## 2. 二分排查步骤

### Step 1：把端到端延迟拆开
把一次请求拆成：`上游预处理/网络 + 引擎排队（Queue） + Prefill + Decode + Detokenize/回包`。先确认大头究竟在哪一段，禁止还没拆分就直接改模型量化或并行度。

### Step 2：抓短窗口 Trace（避免全量抓包拖垮）
GPU 用 Nsight Systems（`nsys`），昇腾 NPU 用 `msprof` / `torch_npu.profiler`，抓稳态下 **10–30 个 Decode step + 至少 1 次 Prefill**：
- **Timeline 有大片空白（gaps）**：先查 CPU 调度、Tokenizer、Python 锁、CUDA Graph / ACL Graph 未命中、昇腾 AICPU 回退或同步点（`cudaStreamSynchronize` / `.item()`）；若伴随 CPU/NUMA/容器限流，转查 [host-os-triage.md](host-os-triage.md)。
- **Timeline 很满但算力利用率低、内存带宽高**：典型 Memory-BW-bound，优先减访存量（按芯片原生精度能力选量化、融合 kernel、提升 batch 复用权重）。
- **Timeline 很满且 Tensor Core / AI Core Cube 利用率高**：典型 Compute-bound，优先减计算量（Prefix Cache、低精度计算、切分并行）。

### Step 3：单变量验证并留档
每次只改一个配置或策略，复测同一负载并记录 **TTFT / TPOT / 吞吐 / 显存 / 精度** 五项；有效或踩坑后，按 `kb-ingest` 沉淀成 `cases/` 卡片并回写 `wiki/inference/`。

## 3. 常见误判清单
- **只看 `nvidia-smi` 的 GPU-Util**：该指标反映“一段时间内有 kernel 在跑的比例”，哪怕只有 1 个极小 kernel 或通信等待也能显示 90%+，必须看 Nsight 的 SM Active / Tensor Active / DRAM Throughput。
- **单并发测 TPOT 下结论**：低并发下最容易被 CPU launch 或权重读带宽主导，与高并发稳态瓶颈完全不同。
- **忽略 Prefix Cache 命中导致的测试失真**：压测重复 Prompt 若未区分冷/热缓存，会把 Prefill 延迟测得虚低。
