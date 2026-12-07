# 实证案例总表（L4 Cases）

> 本页汇总强绑定具体 **脱敏模型/负载 + 硬件 + 框架版本** 的真实优化案例，包括：
> - 专项多步消融调优（`success` / `partial`）
> - **参考知识库尝试但无提升（`no-gain`）**、失败或回滚复盘（`failed` / `reverted`）

| 日期 | 案例 | 领域 | 模型架构（`model_arch`） | 瓶颈类型 | 硬件 | 框架/栈 | 结果（`outcome`） | 核心结论 | 状态 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| _示例_ | _待新增（使用 `templates/case.md`）_ | `inference` / `data-pipeline` | `dense` / `moe` / `vlm` | `memory-bw` / `io-bound` | `8x H100` | `vLLM 0.x` | `success` / `no-gain` | _简述收益或无收益根因_ | `verified` |
