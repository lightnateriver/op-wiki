---
name: kb-query
description: >-
  Use this skill when answering inference optimization, data pipeline optimization,
  or performance profiling questions using op-wiki so the agent follows index-first
  routing and verifies hardware, stack, and bottleneck preconditions.
---

# kb-query — 路由优先的查库与诊断工作流

用最少上下文精准检索 `op-wiki`，避免盲搜或误套过期/不匹配环境的优化手段。

## 标准 4 步流程

### Step 1：读取总路由表 `index.md`
- 永远从根目录 `index.md` 开始；不要一次性遍历读取所有文档。
- 如果用户的问题是具体性能症状（如 TTFT 高、TPOT 慢、GPU 利用率低、DataLoader 卡顿），优先打开 `index.md` 中对应的 **L0 Playbook**。

### Step 2：按粒度精准加载 1–3 篇文档
- 根据瓶颈定性和用户能改动的层级（改架构 L1 / 改框架参数 L2 / 改算子与量化 L3），只读取最相关的 1–3 篇 `wiki/` 文档。
- 若需要核对具体硬件/版本的真实收益与踩坑，再查 `cases/index.md`，按 `hardware`、`stack`、`bottleneck` 筛选并打开匹配的 1–2 篇案例卡片。

### Step 3：强制核对前提与边界
给出优化方案前，逐项对照用户当前环境与文档记录：
1. **硬件与框架版本是否匹配**（不匹配时显式说明风险）；
2. **瓶颈类型是否一致**（禁止把 Compute-bound 方案套给 IO-bound 问题）；
3. **核对「何时别用与副作用」章节**，提前提示显存、精度、CPU 争抢等副作用；
4. **标注信息可信度**：引用 `seed`、`hypothesis` 或 `deprecated` 文档时必须显式提醒用户。

### Step 4：缺口反馈（形成闭环）
如果本次排查发现 `op-wiki` 缺少某个关键主题、或者用户在实践后拿到了新 Benchmark / 新踩坑结论，回答末尾顺手提示一句：「本次结论验证完后，我可以按 `kb-ingest` 帮你沉淀进 `op-wiki`。」
