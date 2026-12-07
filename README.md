# op-wiki — 推理优化与数据管线优化知识库

这是一个基于 **LLM Wiki（编译型知识库）** 与 **CoALA 记忆分层（Semantic + Episodic + Procedural）** 搭建的个人工程优化知识库，专注于 **模型推理优化**、**数据管线优化** 与 **底层系统性能调优**。

核心进化闭环：**统一口径测基线（`probes/`）→ 查库定位（`index.md` / `query_kb.py`）→ 验证调优 → 正向收益沉淀「适用前提」+ 无收益/负优化反哺「何时别用与无收益场景」→ CI 与定期巡检防腐化。**

## 目录总览（按 L0–L4 粒度分层）

```text
op-wiki/
├── AGENTS.md                 # Agent 总契约（自动发现，定义核心红线与入口）
├── CLAUDE.md                 # Claude Code 转发入口
├── .github/workflows/lint.yml# GitHub Actions CI（push/PR 自动跑 check_kb.py）
├── .agents/                  # Agent 约束与工作流目录
│   ├── rules/                # 落位分类与拆解规则 & 写作、防伪归因与脱敏规范
│   └── skills/               # kb-harvest / kb-ingest / kb-lint / kb-query
├── index.md                  # 总路由表（Agent 检索第一站）
├── log.md                    # 知识库变更日志
├── raw/                      # 原始素材与交接草稿投喂区（只增不改）
├── playbooks/                # L0 诊断决策树（症状 -> 瓶颈定性 + 常见误判）
├── wiki/                     # L1–L3 核心优化知识（人机共读，持续归并）
│   ├── concepts/             # 跨框架不变的底层硬原理
│   ├── inference/            # 推理优化（系统架构 / 框架调度 / 算子量化）
│   ├── data-pipeline/        # 数据管线优化（存储布局 / 并发预取 / 解码零拷贝）
│   └── system/               # Profiling、硬件拓扑、网络通信、Linux IO 基础
├── cases/                    # L4 单项实证、多步消融与无收益/回滚复盘卡片
├── probes/                   # 统一口径的可执行基线与 Profiling 探测工具
├── templates/                # 四类标准文档模板
└── scripts/
    ├── check_kb.py           # 零依赖结构与 verified 溯源门禁校验
    └── query_kb.py           # 零依赖多条件精确筛选 CLI（防 Context Rot）
```

---

## 万能收割 Prompt（发给「已完成优化任务的旧 Session」）

### 推荐版：两阶段交接（适合跑了 1–2 天、上下文很长的旧 Session，彻底防 Context Rot）

**第一步 — 发给刚干完活的旧 Session（只做脱敏事实盘点，输出交接草稿）：**

```text
我们的这轮优化任务告一段落。趁当前代码改动、终端日志和实验记忆还在，请帮我整理一份结构化、已脱敏的「优化复盘交接草稿」，供后续合入我的性能知识库 op-wiki（https://github.com/lightnateriver/op-wiki）。

严格要求：
1. **先盘全、不遗漏**：结合本轮对话历史、git log/git diff 和实测日志，把所有尝试过的优化项全部列出来，分成 4 桶：
   - 有效保留项（Gain）
   - 试过但无明显收益项（No-Gain，必须保留！说明在这个模型/负载/硬件下为什么没收益）
   - 负优化或回滚项（Failed / Reverted，写清副作用或失败根因）
   - 纯业务 bugfix / 胶水代码噪音（标记丢弃，不进入通用知识）
2. **严守归因诚实（防伪归因）**：逐项标明是「单变量对照」「Profiler直接证据」还是「多变量联合改动（未单独拆测）」；没有实测数字的项不要编造，标明缺失。
3. **写清完整前提**：给出模型架构（dense/moe/vlm/diffusion/data-only）、参数量级、输入输出长度或样本大小、并发/Batch、硬件卡型与拓扑、精确框架版本，以及 Before/After 的成组指标（延迟 + 吞吐 + 显存/CPU + 精度/稳定性）。
4. **严格脱敏**：移除所有内网 IP/域名、主机名、密钥 Token、私有绝对路径、内部项目代号和私有业务源码，只保留泛化画像与关键参数/算法思路。
5. **输出方式**：直接输出完整的 Markdown 交接草稿（如果当前环境能访问 op-wiki 本地路径，请直接保存为 `op-wiki/raw/YYYY-MM-DD-<domain>-handoff-<slug>.md`；不要在这个长会话里直接改 wiki/ 和 index.md）。
```

**第二步 — 开一个全新干净的 Session，发下面 2 行完成精准入库：**

```text
请读取 op-wiki（本地路径或 https://github.com/lightnateriver/op-wiki）里的 AGENTS.md、.agents/rules/ 和 .agents/skills/kb-harvest/SKILL.md，结合这份交接草稿（raw/YYYY-MM-DD-xxx.md 或下方粘贴内容）执行收割：
1）先输出入库拆解提案表（1 篇多步消融 Case + 需合并或反哺无收益边界的 Wiki 项 + 丢弃的噪音）；
2）等我确认后再落盘写入、同步更新索引与 log.md，并跑 `python scripts/check_kb.py` 确认 0 errors，不要自动 push。
```

---

### 快捷版：一步到位（适合半天内的短任务、当前 Session 上下文还很清爽时）

```text
请读取我的私有性能知识库 op-wiki（本地路径或 https://github.com/lightnateriver/op-wiki）中的 AGENTS.md、.agents/rules/ 和 .agents/skills/kb-harvest/SKILL.md。
基于我们这次优化的全部过程（含 git log/diff、压测数据，以及试过但没有收益或回滚的项），按仓库约束完成脱敏、去噪与收割：
1）严格区分「单变量实证」与「联合改动」，不把未拆测的联合改动标成 wiki 里的 verified 规律；
2）先输出「入库拆解提案表」（1 篇多步消融 Case + 合并/反哺无收益边界的 Wiki 项 + 丢弃的业务噪音），等我确认后再改文件；
3）落盘后同步更新 index.md、cases/index.md、log.md，并运行 `python scripts/check_kb.py` 确保 0 errors，展示 `git diff --stat`，不要自动 push。
```

---

## 日常常用命令速查

```bash
# 按模型架构、瓶颈、硬件或无收益反例精确查库（只返紧凑指针表，不撑爆上下文）
python scripts/query_kb.py --domain inference --arch moe --outcome no-gain
python scripts/query_kb.py --domain data-pipeline --bottleneck io-bound
python scripts/query_kb.py --hardware H100 -q "cuda graph"

# 每次入库或巡检后跑确定性结构校验
python scripts/check_kb.py
```

## 本地可视化与后续扩容
- **可视化阅读与双链图谱**：直接用 **Obsidian** 打开本仓库根目录即可。
- **超过 120 篇后的平滑扩容**：拆二级 `index.md` + 挂载本地 **QMD**（`qmd collection add . --name op-wiki` + `qmd mcp`），底层 Markdown 结构零改动。
