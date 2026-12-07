# 实证案例总表（L4 Cases）

> 本页汇总强绑定具体 **芯片/互联 + 脱敏模型/负载 + 框架与 OS 版本** 的真实优化案例，包括：
> - 专项多步消融调优（`success` / `partial`）
> - **参考知识库尝试但无提升（`no-gain`）**、失败或回滚复盘（`failed` / `reverted`）

| 日期 | 案例 | 领域 | 芯片（`chip`） | 架构（`model_arch`） | 瓶颈类型 | 框架/栈 | 结果（`outcome`） | 核心结论 | 状态 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 2026-12-08 | [8×RTX 5090 视频转码与 2B 级 VLM 向量化管线多步消融复盘](2026-12-08-rtx5090-video-vlm-pipeline-ablation.md) | `data-pipeline` | `5090`, `x86` | `vlm`, `data-only` | `cpu-bound` / `compute` / `os-sched` / `memory-cap` | `Ray Data 2.54 / PyTorch 2.10+cu128` | `success` | 纯 BF16 稳态提速 `+23.7%–24.5%`（`1,269–1,317 src-h/day/GPU`），53k 切片全量余弦 `0.9993`；含 10 项 `no-gain/reverted` 根因 | `verified` |
| 2026-12-08 | [8×RTX 5090 均衡多阶段管线中 VLM 8-bit/FP16 量化无显著端到端收益复盘](2026-12-08-rtx5090-vlm-quant-balanced-pipeline-no-gain.md) | `inference` | `5090`, `x86` | `vlm` | `compute` | `PyTorch 2.10+cu128 / Triton 3.6 / Ray Data 2.54` | `no-gain` | 孤立 MXFP8 GEMM `2.64×` / FP16-acc16 `1.36×`，但四引擎均衡管线端到端仅快 `+1.88%` / `+0.18%`，纯 BF16 精度误差小 `4.5×` 综合最优 | `verified` |
