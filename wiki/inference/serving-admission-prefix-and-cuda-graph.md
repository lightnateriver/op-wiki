---
title: "多模态 HTTP 服务的请求准入、前缀容量与 CUDA Graph 档位"
domain: inference
granularity: L2
accelerator: [gpu, npu]
chip: [gb300, 910b]
interconnect: [single-card, hccs, roce]
bottleneck: [cpu-bound, launch-bound, memory-cap]
model_arch: [vlm, dense, moe]
hardware: "1× NVIDIA GB300（TP1） / 8× Ascend 910B1（1P1D TP4，详见硬件矩阵）"
stack: "vLLM 0.31.0 (CUDA 13.0) / vLLM-Ascend 0.34.0rc1 (CANN 9.3.0)"
os_env: "Linux ARM64 容器"
status: verified
updated: 2026-12-11
tags: [serving, admission, prefix-cache, kv-cache, cuda-graph, aclgraph, mtp]
sources:
  - cases/2026-12-08-gb300-caption-serving-ablation.md
  - cases/2026-12-11-ascend-910b1-1p1d-decode-baseline-ablation.md
---

# 多模态 HTTP 服务的请求准入、前缀容量与 CUDA Graph 档位

## 一句话结论

请求送入不足时先测固定在途补队；容量调参看前缀命中和抢占；Graph 档位跟实际调度 shape 与执行模式走。三项分别记录吞吐和尾延迟。

## 适用前提（When to use）

- 单卡 TP1，多 API 可共用同一 GPU Worker，批量吞吐优先，输入为已准备好的图像请求，输出长度有长尾。
- 实际并行 decode batch、请求生命周期与客户端并发可观察。两条缓存工况都能复跑；比较前缀复用时固定 Worker 输入，隔离前缀用专门的缓存盐，图像处理缓存另控。
- 记录同卡前置/后置对照，固定模型与后端。以下数值属于给出的栈和负载。

## 多硬件适配矩阵（Hardware Matrix）

| 硬件 | 路径 | 状态 | 已验证条件 | 约束 |
| :--- | :--- | :--- | :--- | :--- |
| [NVIDIA GB300](../hardware/nvidia-gb300.md) | vLLM HTTP、FlashInfer、CUDA Graph | `verified` | 固定补队、共享/零命中分界、频繁 capture bucket 的单变量对照 | 9B 级混合 GDN/Attention，TP1。高并发结果绑定缓存率、实际形状和队列边界 |
| [Ascend 910B](../hardware/ascend-910b.md) | vLLM-Ascend 1P1D、`FULL_DECODE_ONLY` ACLGraph、D 端关 APC | `verified`（限 910B1 TP4 解码单变量项） | `cudagraph_capture_sizes` 覆盖 `B×(1+k)` 消除 MTP3 `>C8` Eager 悬崖（`16K×C16`: `139.94→59.04 ms`）；单变量切 `FULL_DECODE_ONLY` 再降 `-82.1%`（`16K×C32`: `105.50→18.84 ms`）；D 端 `--no-enable-prefix-caching` 确保 `peak_kv_perc` 95–99.7% 真实容量压测 | 35B-A3B 混合 GDN/稀疏 Attention MoE，TP4/EP。`TASK_QUEUE_ENABLE=2` 与图捕获冲突；详见 [Ascend 910B 1P1D 解码全图与 HCCS](npu-ascend-vllm-pd-decode-graph-and-hccs.md) |

## 操作与场景分界

1. **先看请求供给（单变量、Profiler实证）。** 双 API、C400 保持，固定 worker 领下一请求相对连接池排队由 687.44→1,012.57 张/分钟（以 687.44 为分母 +47.30%）。时权 decode 并发由 145/146 到 304/337，请求级完整 decode P95 由 12.77/12.48 s 到 30.60/33.07 s。只加第二个 API 的另一对照由 704.82→746.42 张/分钟（以 704.82 为分母 +5.90%）；在途供给同比还需保留对照。API P95 与整批完成速度都要报告。
2. **零命中/有抢占。** C700 的零命中对照，将显存比例 30%→40%，抢占从每轮 155/161 到零，696.25→927.56 张/分钟（以 696.25 为分母 +33.22%）。适用于已观察到抢占的容量压力。
3. **共享命中/零抢占。** Replay L16 阶段均为 63.61% 命中，其 30–80% 扫描中，预算增大虽带来更多 KV token，80% 反向复测仅 1,106.53 张/分钟，同次 30% 为 1,242.89。另一共享条件下每 API renderer 1→2 从 1,110.54→1,162.55（以 1,110.54 为分母 +4.68%），请求体就绪至入队 P95 5.74→3.68 s，API P95 48.84→47.52 s；零命中下 renderer 增量方向反转。
4. **Graph 使用真实步的档位频次。** 按 FULL/PIECEWISE/NONE 记录实际 token 与 pad 后 token，分稳态、尾段及混合 prefill/decode。原生 CUTLASS + 固定 C700 曾常见 700→704，尾段出现 1/2/5；固定其余设置，增加 8 个高频档位后 1,149.11→1,211.97 张/分钟（以四轮 83 档均值为分母 +5.47%，以 1,189.35 前置为分母 +1.90%）。捕获 0.68→0.72 GiB，API P95 47.91→48.35 s，同池冻结 BF16 盲评分差 −0.070。具体档位见案例，形状分布改变时重采 trace。

## 何时别用与无收益场景（When NOT to use / No-Gain）

- **No-Gain。** `stream_interval=4` 处理了单 API 最后一批输出的队列积压，整批相对同期默认档在两组对照方向相反。接口可观测的延迟改善与整批吞吐分开判定。零命中 40% 加 renderer 也发生吞吐方向反转。
- **No-Gain。** 8K/32K 调度预算、轻微并发上探和跨分片补队依赖当前请求组合；32K 上行增益在反向试验消失，跨 3,600 图滚动补队两次方向相反且同池质量未过线。输入图 token 排序无法稳定预测长输出。
- **Regression。** 旧 FP8 KV 档扩至 C800/C1000 后出现抢占，C1000 实际 decode 并发最高只到 805/806。旧 Replay/MLP FP8 的 C740 在无抢占时也未稳定胜过 C700。前一栈的并发曲线不能代替新栈复测。
- **No-Gain / Regression。** 图捕获上限扩至 4,096 在该栈只改变 PIECEWISE，FULL 仍为 1,024。捕获显存 0.68→1.12 GiB，吞吐 1,090.93 / 1,273.82，两轮均值低于前置默认均值，未进入盲评。先从执行模式确认所选变更能命中目标步。

## 验证方式与观测指标（How to verify）

以 API 收到请求、请求入队、Worker 首次调度、首/末 token、API 输出队列入队/出队和最后 HTTP body 为时间点。Worker 首次调度至首 token 是该实验的 prefill 口径；首至末 token 为完整 decode；API 墙钟包括 Worker，报告额外的 Worker 外时间。服务端、HTTP 客户端和批次外准备分别打点，P95 不跨阶段相加。随后用稳态 trace 验证真实 decode batch、KV 抢占、Graph dispatch 和尾段分布，再用同序自然输出汇报张/分钟、输出 token/s、长度截断、P95 和同池精度。

## 实证案例与关联条目

[单卡消融与分段测量](../../cases/2026-12-08-gb300-caption-serving-ablation.md) · [8×Ascend 910B1 1P1D 解码基线消融](../../cases/2026-12-11-ascend-910b1-1p1d-decode-baseline-ablation.md) · [Ascend 910B 1P1D 解码全图与 HCCS](npu-ascend-vllm-pd-decode-graph-and-hccs.md) · [ReplaySSM Decode](gpu-gdn-replayssm-decode.md) · [语音解码常驻与编译缓存边界](resident-decoding-and-batch-stability.md) · [推理 L0](../../playbooks/inference-triage.md) · [数据管线 L0](../../playbooks/data-pipeline-triage.md) · [Host L0](../../playbooks/host-os-triage.md)
