---
title: "Ascend 910C 硬件约束档案"
domain: hardware
granularity: hardware
accelerator: npu
chip: 910c
interconnect: [hccs, roce]
status: verified
updated: 2026-12-11
tags: [hardware-profile, ascend, npu, 910c, atlas-a3]
sources:
  - cases/2026-12-11-qwen4-35b-a3b-ascend-910c-hybrid-opt.md
---

# Ascend 910C 硬件约束档案

> **状态说明**：已补充 2×Ascend 910C（Atlas A3 双 Die，HCCS，`DP1xTP2+EP`）vLLM-Ascend 实测约束并升格为 `verified`；其余整机/超节点形态及更大规模 EP/TP 拓扑仍需按对应 CANN / 框架版本持续实测补齐。

## 1. 计算与原生精度特性
- 相对 910B 在算力、片内/显存规模与互联能力上代际升级；注意核对当前 CANN 版本对目标低精度算子（INT8 / FP8 / BF16 等）及融合算子的实际支持成熟度，不要把 910B 的老版本手工规避方案直接套用，也不要默认全部低精度算子已达理论峰值。

## 2. 显存容量与带宽特征
- 更高显存容量与带宽会改变 Prefill/Decode 瓶颈拐点和最大并发批大小；从 910B 迁移过来的 `max_num_seqs`、`max_num_batched_tokens` 与 KV 预留比例必须重测，不可沿用旧值。

## 3. 互联拓扑与多卡扩展墙
- 关注机内 HCCS 与超节点/跨机互联拓扑差异（先跑 `npu-smi info -t topo` 确认）；对于 MoE 模型的 EP / TP 组合与通信计算重叠（All2All / AllReduce overlap），需单独实测拐点。
- **Atlas A3 `HCCL_OP_EXPANSION_MODE` 合法枚举**：仅支持 `AI_CPU | AIV`；传入 `SDMA` 会在启动期直接报错失败。2 卡 `DP1xTP2+EP` 实测切换 `AI_CPU` 相对 `overlap` 基线单变量提升短文本 `+1.52%` / 长文本 `+2.30%`。
- **MoE 融合通信 `enable_fused_mc2`（EP=2 实测）**：
  - `enable_fused_mc2=3`（与 `=2`）显著优于 `=1`/关闭：单变量相对同卡 `S1_ref_s3` 长文本吞吐 `+17.02%`（`=2` 为 `+15.98%`）；相对同卡 `L0_stock` 短 `+4.53%` / 长 `+11.03%`；在 MTP1 锚点下 `=3` 较 `=2` 再胜 `+4.39%`。
  - **互斥与 Prefill 边界**：`enable_fused_mc2` 在 `ascend_config.py` 中会自动禁用 `multistream_overlap_shared_expert`（不可叠加）；开启 prefill-side MC2 硬性要求 `HCCL_BUFFSIZE>=1280`（否则初始化失败），且在 EP=2 下设 `1536` 实测反降（短 `-1.08%` / 长 `-0.82%`）。

## 4. 执行模型、图捕获与 Host 耦合特征
- 重点跟踪 CANN / `torch_npu` / `vllm-ascend` 的图捕获（ACL Graph）、算子融合与异步下发特性迭代；同时核查配套 Host CPU（ARM64/x86）的 NUMA 绑核与 Tokenizer/调度进程是否成为新瓶颈。
- **SuperKernel（`enable_static_kernel=true`）与捕获桶裁剪**：按 `cudagraph_capture_sizes` 逐桶编译静态融合核，默认 7+ 桶（或叠加 MTP 13 桶）编译耗时 `>750–1200 s` 极易触发启动超时；裁剪捕获桶（如 `[1..32]` 5 decode + 5 prefill 桶，冷启动约 `15 min`）后，单变量实测无 MTP 提速短 `+3.42%` / 长 `+7.08%`，叠加 MTP1 相对 `L4` 再提短 `+3.03%` / 长 `+5.66%`（TPOT 降 `-5.5%` / `-16.0%`）。
- **`gdn_attn_builder.py` 异步 H2D 锁页缓冲竞态（混合 Chunked Prefill + MTP）**：`AscendGDNAttentionMetadataBuilder._copy_sequence_indices_to_device` 与 `AscendGDNHostMetadataBuilder._build_fused_metadata` 若使用单缓冲 pinned-CPU 张量，Step `T+1` 会在 Step `T` 的 `aclrtMemcpyAsync` 读完前覆写索引，导致长文本下 100% 触发 NPU `507035`（`GatherV3Base` 越界）崩溃；改为多槽（实测 16-slot）pinned-CPU + device 环形缓冲可零主机同步彻底消除该竞态且无短文本损耗。
- **Host 线程配比**：在确认容器 `nr_throttled=0` 后，2 卡部署将 `OMP_NUM_THREADS` 由 `8` 降至 `4` 可单变量提升长文本吞吐 `+3.88%` 并降低短文本 ITL P99 `-25.3%`（详见 [Host CPU/内存/OS 排查决策树](../../playbooks/host-os-triage.md)）。

## 5. Profiling 工具链与核心指标
- 主力工具：`msprof`、`torch_npu.profiler`、`npu-smi`。
- 重点关注：算力提升后 Host 调度/Launch 占比是否反而放大（Compute/BW 变快后常暴露 CPU 瓶颈）。2×910C 混合架构实测（`TorchNPUProfilerWrapper` Level1 + PipeUtilization）显示 Stock 基线 Device WAIT 高达 `66.7%`（HCCL `18.0%`）；引入重叠与 MTP1 后 WAIT 降至 `41.33%`（HCCL 非重叠墙钟 `3.20%`），剩余空闲 `43.5%` 为 `0.1–1 ms` 步内/图外 eager 下发空隙（`aclrtLaunchKernelWithHostArgs`）。

## 6. 关联实证案例
- [2×Ascend 910C 混合 GDN/MoE 35B-A3B 推理多轮消融、Profiling 与竞态修复复盘](../../cases/2026-12-11-qwen4-35b-a3b-ascend-910c-hybrid-opt.md)
- 精确筛选命令：`python scripts/query_kb.py --chip 910c`
- 查无收益反例：`python scripts/query_kb.py --chip 910c --outcome no-gain`
