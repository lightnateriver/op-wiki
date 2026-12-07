---
description: op-wiki 核心约束入口：定义本知识库的作用、读写铁律、目录分工与标准作业 Skill。
---

# op-wiki Agent 总契约（AGENTS.md）

## 1. 仓库定位与作用
`op-wiki` 是一个面向 **模型推理优化**、**数据管线优化** 与 **底层系统性能调优** 的编译型个人知识库（LLM Wiki）。

它不是原始资料堆放仓，而是**人机共读、持续归并、带前置条件的工程知识库**：
- **核心价值**：把碎片化的论文、博客、压测日志、Profiler 证据与踩坑经验，编译为**按优化粒度（L0–L4）分层、写清适用边界与反例**的结构化文档。
- **双重消费方**：既供人用 Obsidian/Git 查阅复盘，也供 AI Coding Agent 在实际性能调优时按路由精准加载。

## 2. Agent 操作铁律（不可违反）

1. **查库必先读路由**：任何查询、诊断或入库前的去重判断，都必须先读根目录 `index.md`（案例类再读 `cases/index.md`），按需只打开 **1–3 篇**最相关文档，禁止盲目全库通读。
2. **优化建议必须核对前提**：引用本库结论回答工程问题时，必须核对文档里的 `hardware`、`stack`、`bottleneck` 与「何时别用」章节；若前提不符、文档为 `seed`/`hypothesis`/`deprecated` 或库内未覆盖，必须明确告知用户。
3. **优先归并，拒绝碎片化**：新增素材前，先检查 `wiki/` 是否已有同主题文档。能更新、补充或修正旧文档的，**优先合并**，不要每看一篇文章就新建一个零散文件。
4. **`raw/` 只增不改**：原始论文、日志、剪藏存入 `raw/` 后保留溯源，不得随意删除；编译吸收后在原文件顶部标记 `compiled: true` 即可。
5. **写完必同步索引与日志**：新增、重命名、归并或废弃任何受管文档后，**必须**同步更新 `index.md`（或 `cases/index.md`）以及 `log.md`，禁止留下孤立文档或死链。
6. **变更前必跑结构校验**：完成写入或巡检后，必须运行 `python scripts/check_kb.py` 并确认 `0 errors`，最后向用户展示改动摘要或 `git diff` 以便审核。

## 3. 详细约束与工作流目录（`.agents/`）

进入具体操作前，按需遵循 `.agents/` 下的细则与 Skill：

- **放哪里 / 怎么分层命名** → `.agents/rules/placement-and-taxonomy.md`
- **怎么写 / Frontmatter 与质量红线** → `.agents/rules/writing-standards.md`
- **新增素材与编译入库** → 启用 Skill `kb-ingest`（`.agents/skills/kb-ingest/SKILL.md`）
- **定期巡检与去腐化** → 启用 Skill `kb-lint`（`.agents/skills/kb-lint/SKILL.md`）
- **按症状与粒度查库诊断** → 启用 Skill `kb-query`（`.agents/skills/kb-query/SKILL.md`）

## 4. 目录速查

| 路径 | 职责 | 粒度 |
| :--- | :--- | :--- |
| `raw/` | 原始论文 md、博客剪藏、压测与 Profiler 摘要（只增不改） | 原始素材 |
| `playbooks/` | 按症状二分定性瓶颈的排查决策树 | **L0** 诊断入口 |
| `wiki/concepts/` | 跨框架、跨版本不易过时的底层原理 | 原理层 |
| `wiki/inference/` | 推理优化技术（系统架构 / 调度参数 / 算子量化） | **L1 / L2 / L3** |
| `wiki/data-pipeline/` | 数据管线优化（存储布局 / DataLoader并发 / 解码零拷贝） | **L1 / L2 / L3** |
| `wiki/system/` | 通用硬件拓扑、Profiling 工具、网络与 Linux IO | 支撑层 |
| `cases/` | 绑定具体硬件 + 版本 + 真实 Benchmark 数值的案例与踩坑 | **L4** 实证案例 |
| `templates/` | 4 类标准文档模板（新建时必须对照模板） | 模板 |
