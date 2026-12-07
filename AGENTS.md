---
description: op-wiki 核心约束入口：定义本知识库的作用、读写与脱敏铁律、目录分工、多机协作规范与标准作业 Skill。
---

# op-wiki Agent 总契约（AGENTS.md）

## 1. 仓库定位与作用
`op-wiki` 是一个面向 **模型推理优化**、**数据管线优化** 与 **底层系统性能调优** 的编译型个人知识库（LLM Wiki）。

它不是原始资料堆放仓，而是**人机共读、持续迭代演进、带精确适用边界的工程知识库**：
- **核心价值**：把论文、博客、单次实验、以及 **1–2 天专项模型调优积累的正向收益、无收益反例与回滚踩坑**，编译为按优化粒度（L0–L4）分层、写清适用前提与无收益边界的结构化知识。
- **进化闭环**：每次实战先查库 → 实测验证 → **有效项沉淀增强「适用前提」，无收益/负优化项反哺收紧「何时别用与无收益场景」**，让知识库越用越准。

## 2. Agent 操作铁律（不可违反）

1. **查库必先读路由或跑筛选**：先读 `index.md`（或跑 `python scripts/query_kb.py` 按领域/架构/瓶颈/结果精确过滤），按需只打开 **1–3 篇**最相关文档，严禁全库通读防 Context Rot。
2. **优化建议必须核对前提与无收益边界**：引用本库结论前，必须核对 `model_arch`、`hardware`、`stack`、`bottleneck` 与「何时别用与无收益场景」；若前提不符、命中无收益边界或文档为 `seed`/`hypothesis`/`deprecated`，必须显式提醒用户。
3. **无收益与负优化同等入库，严防伪归因**：使用知识库建议但在某模型/负载下**无提升（`no-gain`）或负优化（`failed`/`reverted`）**时，必须反哺对应 `wiki/` 的「何时别用与无收益场景」与 `cases/`；未做单变量拆测的联合改动禁止标为 `wiki/` 里的 `verified` 通用规律（`check_kb.py` 会强制校验 `verified` 文档的溯源证据）。
4. **优先归并，过滤噪音**：新增前先查重，能更新/补充旧文档的**优先合并**；专项调优收割时必须剔除纯业务 bugfix 与一次性胶水代码，禁止把流水账塞进 `wiki/`。
5. **脱敏红线**：严禁向本仓库任何目录写入 API Key/Token、内网 IP/域名、SSH 配置、私有绝对路径、内部项目代号、未公开数据样本或私有业务源码；模型与负载一律泛化描述。
6. **多机防冲突与审阅门禁**：写本库前若已配置远程且工作区干净，先执行 `git pull --rebase`；批量收割多优化项前优先输出拆解提案表；**默认只落盘供用户审核 `git diff`，未经用户明确指令不擅自 `git push`**。
7. **`raw/` 只增不改 & 写完必同步校验**：`raw/` 留痕不删；任何受管文档增删改后**必须**同步更新 `index.md`（或 `cases/index.md`）与 `log.md`，并运行 `python scripts/check_kb.py` 确认 `0 errors`。

## 3. 详细约束与工作流目录（`.agents/`）

进入具体操作前，按需遵循 `.agents/` 下的细则与 Skill：

- **放哪里 / 专项拆解与命名** → `.agents/rules/placement-and-taxonomy.md`
- **怎么写 / Frontmatter / 无收益反例 / 脱敏** → `.agents/rules/writing-standards.md`
- **专项优化 1–2 天后的成果收割与无收益反哺** → 启用 Skill `kb-harvest`（`.agents/skills/kb-harvest/SKILL.md`）
- **单篇素材/论文/笔记摄取编译** → 启用 Skill `kb-ingest`（`.agents/skills/kb-ingest/SKILL.md`）
- **定期巡检与去腐化** → 启用 Skill `kb-lint`（`.agents/skills/kb-lint/SKILL.md`）
- **按症状与粒度查库诊断** → 启用 Skill `kb-query`（`.agents/skills/kb-query/SKILL.md`）

## 4. 目录速查

| 路径 | 职责 | 粒度 |
| :--- | :--- | :--- |
| `raw/` | 原始论文 md、博客剪藏、脱敏压测与 Profiler 摘要（只增不改） | 原始素材 |
| `playbooks/` | 按症状二分定性瓶颈的排查决策树与常见误判清单 | **L0** 诊断入口 |
| `wiki/concepts/` | 跨框架、跨版本不易过时的底层硬原理 | 原理层 |
| `wiki/inference/` | 推理优化技术（系统架构 / 调度参数 / 算子量化） | **L1 / L2 / L3** |
| `wiki/data-pipeline/` | 数据管线优化（存储布局 / DataLoader并发 / 解码零拷贝） | **L1 / L2 / L3** |
| `wiki/system/` | 通用硬件拓扑、Profiling 工具、网络与 Linux IO | 支撑层 |
| `cases/` | 单项实证、多步消融调优、无收益/回滚复盘卡片 | **L4** 实证案例 |
| `probes/` | 统一口径的环境指纹、Nsight 抓包与 DataLoader 探测脚本 | 可执行工具 |
| `scripts/` | 零依赖结构校验（`check_kb.py`）与条件筛选（`query_kb.py`） | 自动化脚本 |
| `templates/` | 4 类标准文档模板（新建时必须对照模板） | 模板 |
