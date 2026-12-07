---
name: kb-harvest
description: >-
  Use this skill after spending hours or days optimizing a specific model, inference
  service, or data pipeline (across commits, diffs, benchmarks, or a long session) to
  harvest, sanitize, split, and merge all optimization learnings—including both gains
  and no-gain / failed / reverted attempts—back into op-wiki.
---

# kb-harvest — 专项优化成果收割与边界反哺工作流

用于把 **1–2 天针对某个具体模型/数据管线的连续调优过程**，脱敏、去噪、按粒度拆解，并将**正向收益与无收益/负优化边界**双路反哺进 `op-wiki`。

## 两种执行模式（防长会话 Context Rot）

- **模式 A（强烈推荐 · 两阶段交接）**：当原始优化会话已经跑了 1–2 天、上下文很长时，不要在膨胀的旧会话里直接改知识库——
  - **Stage 1（在刚结束的旧优化会话里）**：只负责盘点 `git log`/实测指标/无收益项、完成脱敏、区分单变量 vs 联合改动，吐出一份结构化交接草稿（保存到 `op-wiki/raw/YYYY-MM-DD-<domain>-handoff-<slug>.md` 或直接输出 Markdown）；
  - **Stage 2（开一个干净的新会话）**：只读这份交接草稿 + `op-wiki` 约束，精准执行下面的 6 步合并与校验。
- **模式 B（短任务一步到位）**：当优化任务很短、当前会话上下文仍干净时，可直接在同一会话内执行下面 6 步。

## 执行前必读约束
动手修改任何文件前，必须先读：
- `AGENTS.md`
- `.agents/rules/placement-and-taxonomy.md`
- `.agents/rules/writing-standards.md`

---

## 标准 6 步收割流程

### Step 1：同步最新 `op-wiki` 并查库查重
1. 在 `op-wiki` 目录下，若已配置远程且工作区干净，先执行 `git pull --rebase`。
2. 读取 `index.md` 与 `cases/index.md`；需要按模型架构/瓶颈查已有条目与反例时，直接跑：
   ```bash
   python scripts/query_kb.py --domain <domain> --arch <model_arch>
   ```

### Step 2：全量盘点本次尝试（正向 + 无收益 + 回滚一个不漏，区分归因强度）
从交接草稿、业务仓库 `git log`/`git diff`、压测记录或会话历史中，把所有改动分为 4 桶，并**严格标明归因类型（`单变量` / `Profiler实证` / `联合改动`）**：
1. **有效保留项（Gain）**：有同口径实测提升且保留的项；
2. **无收益项（No-Gain）**：**参考知识库或常规经验试过，但在此模型/负载/硬件下无明显提速**的项（必须保留用来校准适用边界）；
3. **负优化 / 回滚项（Failed / Reverted）**：导致变慢、OOM、精度掉点、尾延迟恶化或回滚的项；
4. **噪音项（Drop）**：纯业务 bugfix、临时调试代码、无基线对照的猜测改动 → **明确丢弃，不入库**。

> **防伪归因红线**：未做单变量拆测的 `联合改动` 只能留在 `cases/` 中说明，**禁止**冒充单变量归因升格为 `wiki/` 里的 `status: verified` 通用规律。

### Step 3：脱敏与泛化（安全红线）
写入前清除所有敏感与内部信息：
- 严禁写入 API Key/Token、内网 IP/域名、主机名、SSH 配置、私有绝对路径、内部项目代号、未公开数据样本或私有业务源码；
- 统一泛化为技术画像（含 `model_arch`、参数量级、序列长度、并发、硬件与框架版本）。

### Step 4：输出「入库拆解提案表」（防污染门禁）
**在批量改写 `op-wiki` 之前**，先输出紧凑拆解提案表请用户确认（若用户已明确要求直接落盘审 diff，可直接进 Step 5 并在末尾附同款汇总表）：

| 来源优化项 | 类型（Gain / No-Gain / Reverted / Drop） | 归因（单变量 / Profiler / 联合改动） | 拟落位文件 | 操作（新建 / 合并 / 反哺边界 / 丢弃） | 一句话核心结论或根因 |
| :--- | :--- | :--- | :--- | :--- | :--- |

提案原则：
- **1 篇端到端多步消融总案例**（`cases/YYYY-MM-DD-<slug>.md`）：按 `templates/case.md` 完整记录 `Baseline → 各步收益 → 无收益/回滚尝试表`，标清 `model_arch` 与 `outcome`；
- **0~N 条通用技术增量**（`wiki/`）：仅把**有明确单变量或 Profiler 证据**且跨项目可复用的规律合并进已有 `wiki/` 文档（没有才新建）；`verified` 条目必须带 `sources` 或指向 `cases/` 的链接；
- **强制边界反哺**：每条 `No-Gain` 或 `Reverted` 项，只要 `wiki/` 存在对应技术页，**必须**同步写入其「何时别用与无收益场景」并写清**根因 + 案例链接**；若源于瓶颈误判，同步补入 L0 `playbooks/`「常见误判清单」。

### Step 5：按规则落盘并同步索引与日志
1. 写入或更新 `cases/`、`wiki/`、`playbooks/`，并在交接草稿（若存在 `raw/` 中）顶部标 `<!-- compiled: true | targets: ... -->`。
2. 同步更新 `cases/index.md`、`index.md` 与 `log.md`（顶部追加 `[harvest]` 记录）。

### Step 6：运行校验并交付审核（默认不擅自 push）
1. 在 `op-wiki` 根目录运行结构校验并确保 `0 errors`：
   ```bash
   python scripts/check_kb.py
   ```
2. 展示 `git status -s` 与 `git diff --stat`（以及新增/更新的无收益边界摘要）供用户审阅。
3. **默认不自动 `git push`**，待用户确认后再提交推送。
