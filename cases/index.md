# 实证案例总表（L4 Cases）

> 本页汇总强绑定具体 **芯片/互联 + 脱敏模型/负载 + 框架与 OS 版本** 的真实优化案例，包括：
> - 专项多步消融调优（`success` / `partial`）
> - **参考知识库尝试但无提升（`no-gain`）**、失败或回滚复盘（`failed` / `reverted`）

| 日期 | 案例 | 领域 | 芯片（`chip`） | 架构（`model_arch`） | 瓶颈类型 | 框架/栈 | 结果（`outcome`） | 核心结论 | 状态 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| _示例_ | _待新增（使用 `templates/case.md`）_ | `inference` | `910c` / `5090` / `gb300` | `dense` / `moe` | `memory-bw` / `comm` | `vLLM / CANN` | `success` / `no-gain` | _简述收益或无收益根因_ | `verified` |
