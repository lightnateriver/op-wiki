# op-wiki — 推理优化与数据管线优化知识库

这是一个基于 **LLM Wiki（编译型知识库）** 范式搭建的个人工程优化知识库，专注于 **模型推理优化**、**数据管线优化** 与 **底层系统性能调优**。

核心进化闭环：**实战查库 → 验证调优 → 有效优化沉淀「适用前提」+ 无收益/负优化反哺「何时别用与无收益场景」→ 定期巡检淘汰过时结论。**

## 仓库作用

1. **沉淀带边界的工程经验**：每条优化显式绑定瓶颈类型、硬件、框架版本、观测指标、无收益场景与副作用，避免跨模型/跨硬件盲套。
2. **形成可复用的排查决策树（L0 Playbooks）**：遇到 GPU 利用率低、TTFT/TPOT 抖动、DataLoader 饿死 GPU 时按症状树二分定位，并不断吸收误判教训。
3. **支持跨项目、跨机器交给任意 Agent 自动收割演进**：规则、模板、作业流 Skill 与校验脚本全部自包含在仓库内，任何 Agent 读取 `AGENTS.md` 即可按规矩查库与合入成果。

## 目录总览（按 L0–L4 粒度分层）

```text
op-wiki/
├── AGENTS.md                 # Agent 总契约（自动发现，定义核心红线与入口）
├── CLAUDE.md                 # Claude Code 转发入口
├── .agents/                  # Agent 约束与工作流目录
│   ├── rules/                # 落位分类与拆解规则 & 写作与脱敏规范
│   └── skills/               # kb-harvest / kb-ingest / kb-lint / kb-query
├── index.md                  # 总路由表（Agent 检索第一站）
├── log.md                    # 知识库变更日志
├── raw/                      # 原始素材投喂区（只增不改）
├── playbooks/                # L0 诊断决策树（症状 -> 瓶颈定性 + 常见误判）
├── wiki/                     # L1–L3 核心优化知识（人机共读，持续归并）
│   ├── concepts/             # 跨框架不变的底层硬原理
│   ├── inference/            # 推理优化（系统架构 / 框架调度 / 算子量化）
│   ├── data-pipeline/        # 数据管线优化（存储布局 / 并发预取 / 解码零拷贝）
│   └── system/               # Profiling、硬件拓扑、网络通信、Linux IO 基础
├── cases/                    # L4 单项实证、多步消融与无收益/回滚复盘卡片
├── templates/                # 四类标准文档模板
└── scripts/
    └── check_kb.py           # 零依赖结构校验脚本（Frontmatter、边界章节、孤立文件、死链）
```

---

## 日常 4 种用法

### 1. 专项优化 1–2 天后，让 Agent 自动收割合入（最核心用法 · `kb-harvest`）
你在任何机器/业务仓库优化完一个模型或数据管线后，直接把本仓库路径或 URL 交给那个 Agent，复制下面这句口令即可：

> 请读取我的知识库仓库 `<op-wiki 路径或 https://github.com/lightnateriver/op-wiki>` 中的 `AGENTS.md`、`.agents/rules/` 和 `.agents/skills/kb-harvest/SKILL.md`。  
> 结合我们这两天的优化过程（含 `git log`/实验记录，以及**试过但没有收益或回滚的项**），完成脱敏与去噪：  
> 1）先给我一份入库拆解提案表（1 篇多步消融案例 + 需合并/反哺无收益边界的通用 Wiki 项 + 丢弃的业务噪音）；  
> 2）我确认后再落盘写入、同步更新索引与 `log.md`，并运行 `python scripts/check_kb.py` 确认 0 errors，不要自动 push。

### 2. 单篇论文 / 博客 / 零散踩坑入库（`kb-ingest`）
> 「按 `kb-ingest` 规范把这份资料整理进 `op-wiki`。」

### 3. 单独记录“按知识库试了某项优化，但在这个模型上没收益”
> 「刚才按 `op-wiki` 试了 XX 优化，在当前模型上没有性能提升（附上实测指标与原因），请按 `AGENTS.md` 规则补写到对应 `wiki/` 的无收益场景，并记录一份 `outcome: no-gain` 案例。」

### 4. 定期巡检防腐化（`kb-lint`）
> 「执行 `kb-lint` 巡检。」（脚本校验结构 + LLM 审查冲突与过期技巧）

---

## 本地可视化与后续扩容
- **可视化阅读与双链图谱**：直接用 **Obsidian** 打开本仓库根目录即可。
- **超过 120 篇后的平滑扩容**：
  1. 将 `wiki/inference/`、`wiki/data-pipeline/` 各自拆出二级 `index.md`；
  2. 挂载本地混合检索工具 **QMD**（`qmd collection add . --name op-wiki` + `qmd mcp`）提供 BM25 + 向量 + Rerank 兜底检索，底层 Markdown 结构零改动。
