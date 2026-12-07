# op-wiki — 推理优化与数据管线优化知识库

这是一个基于 **LLM Wiki（编译型知识库）** 范式搭建的个人工程优化知识库，专注于 **模型推理优化**、**数据管线优化** 与 **底层系统性能调优**。

与传统 RAG（只存原始资料、查询时临时切块拼凑）不同，本仓库的核心工作方式是：
**原始素材入 `raw/` → 由 AI Agent 编译归并到 `wiki/` / `playbooks/` / `cases/` → 持续维护路由表 `index.md` 与版本状态 → 定期巡检淘汰过时结论。**

## 仓库作用

1. **沉淀有前置条件的工程经验**：每条优化都显式绑定瓶颈类型、硬件、框架版本、观测指标与副作用，避免跨环境盲套导致负优化。
2. **形成可复用的排查决策树（L0 Playbooks）**：遇到 GPU 利用率低、TTFT/TPOT 抖动、DataLoader 饿死 GPU 时，按固定症状树二分定位，而不是凭感觉试参。
3. **作为 AI Coding Agent 的外挂专家脑**：
   - **在本仓库内**：Agent 自动读取 `AGENTS.md` 与 `.agents/` 约束，负责新知识入库编译、去重、消解冲突和巡检。
   - **在任意其他业务仓库内**：通过全局 Skill `op-wiki`（`~/.agents/skills/op-wiki/SKILL.md`）按需读取 `index.md` 和对应粒度文档，辅助做性能诊断与代码优化。

## 目录总览（按 L0–L4 粒度分层）

```text
op-wiki/
├── AGENTS.md                 # Agent 总契约（自动发现，定义核心红线与入口）
├── .agents/                  # Agent 约束与工作流目录
│   ├── rules/                # 落位分类规范 & 写作质量规范
│   └── skills/               # kb-ingest / kb-lint / kb-query 标准作业流
├── index.md                  # 总路由表（Agent 检索第一站）
├── log.md                    # 知识库变更日志
├── raw/                      # 原始素材投喂区（只增不改）
├── playbooks/                # L0 诊断决策树（症状 -> 瓶颈定性）
├── wiki/                     # L1–L3 核心优化知识（人机共读，持续归并）
│   ├── concepts/             # 跨框架不变的底层硬原理
│   ├── inference/            # 推理优化（系统架构 / 框架调度 / 算子量化）
│   ├── data-pipeline/        # 数据管线优化（存储布局 / 并发预取 / 解码零拷贝）
│   └── system/               # Profiling、硬件拓扑、网络通信、Linux IO 基础
├── cases/                    # L4 实证 Benchmark 与踩坑复盘卡片
├── templates/                # 四类标准文档模板
└── scripts/
    └── check_kb.py           # 零依赖结构校验脚本（校验 Frontmatter、孤立文件、死链）
```

## 日常怎么用

### 1. 新增知识（最常用）
直接把论文 Markdown、博客链接、PR 摘要、Profiler 截图结论或一次调优对话丢给 Agent，说：
> 「按 `kb-ingest` 规范把这份资料整理进 `op-wiki`」

Agent 会自动归档原始资料到 `raw/`、判断是**合并到旧文档**还是**新建条目**、补齐 YAML Frontmatter 与“何时别用”边界、同步更新 `index.md` 和 `log.md`，最后运行 `python scripts/check_kb.py` 校验，你只需 review `git diff` 后提交。

### 2. 在其他业务项目里调优时调用
因为已安装全局 Skill `op-wiki`，你在其他代码仓库里排查推理延迟、吞吐或数据加载瓶颈时，直接提问或提示「结合 `op-wiki` 排查」即可。Agent 会先读 `index.md`，只按需加载最相关的 1–3 篇文档，不会撑爆上下文。

### 3. 定期巡检防腐化（建议每 2–4 周一次）
在本仓库对 Agent 说：
> 「执行 `kb-lint` 巡检」

Agent 会先跑 `python scripts/check_kb.py` 查结构问题，再做语义巡检（检查矛盾结论、随新框架版本过时的优化并标 `deprecated`）。

### 4. 本地可视化与后续扩容
- **可视化阅读与双链图谱**：直接用 **Obsidian** 打开本仓库根目录即可（`.obsidian/` 已加入 `.gitignore`）。
- **超过 150 篇后的平滑扩容**：
  1. 将 `wiki/inference/`、`wiki/data-pipeline/` 各自拆出二级 `index.md`；
  2. 挂载本地混合检索工具 **QMD**（`qmd collection add . --name op-wiki` + `qmd mcp`）提供 BM25 + 向量 + Rerank 兜底检索，底层 Markdown 结构零改动。
