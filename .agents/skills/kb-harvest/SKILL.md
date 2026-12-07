---
name: kb-harvest
description: >-
  Use this skill after spending hours or days optimizing a specific model, inference
  service, or data pipeline (across commits, diffs, benchmarks, or a long session) to
  harvest, sanitize, split, and merge all optimization learnings—including both gains
  and no-gain / failed / reverted attempts—back into op-wiki.
---

# kb-harvest — 专项优化成果收割与边界反哺工作流

用于把 **1–2 天针对某个具体模型/数据管线的连续调优过程**（可能分布在业务仓库的 `git log` / `git diff`、实验日志、Profiler 笔记或当前对话历史中），自动**脱敏、去噪、按粒度拆解、正向与无收益双路反哺**到 `op-wiki`。

## 执行前必读约束
动手修改任何文件前，必须先读：
- `AGENTS.md`
- `.agents/rules/placement-and-taxonomy.md`
- `.agents/rules/writing-standards.md`

---

## 标准 6 步收割流程

### Step 1：同步最新 `op-wiki` 并读取路由
1. 在 `op-wiki` 目录下，若已配置远程且工作区干净，先执行 `git pull --rebase`，防止多机并发改 `index.md` / `log.md` 冲突。
2. 读取 `index.md` 和 `cases/index.md`，掌握已有主题与案例，避免重复新建。

### Step 2：全量盘点本次优化尝试（正向 + 无收益 + 回滚一个不漏）
从当前优化仓库的 `git log` / `git diff`、压测记录、配置文件或对话上下文中，梳理本次专项优化涉及的所有改动，并逐项归类为 4 桶：
1. **有效保留项（Gain）**：有实测指标提升且最终保留的优化；
2. **无收益项（No-Gain）**：**参考了知识库或常规经验试过，但在这个模型/负载/硬件下没有明显提速**的项（极其宝贵，必须保留用来校准边界）；
3. **负优化 / 回滚项（Failed / Reverted）**：导致变慢、OOM、精度掉点、尾延迟恶化或最终回滚的项；
4. **噪音项（Drop）**：纯业务代码 bugfix、临时调试打印、无控制变量且无法归因的猜测改动 → **明确丢弃，不入库**。

### Step 3：脱敏与泛化（安全红线）
写入前严格清除所有敏感与内部信息：
- 删除内网 IP/域名、主机名、SSH 配置、Token/Key、私有绝对路径、内部项目代号与未公开样本数据；
- 将模型与负载泛化为可跨项目复用的技术画像（如 `14B Dense 模型, in=2k, out=512, concurrency=64, 4x H100`）；
- 仅保留脱敏后的关键配置参数或通用算法思路，不拷贝私有业务源码。

### Step 4：输出「入库拆解提案表」（防污染门禁）
**在批量改写 `op-wiki` 之前**，先向用户呈现一份紧凑的拆解提案表（若用户已明确指令“直接落盘等我审 diff”，则可直接进入 Step 5，但仍需在末尾汇报同款汇总表）：

| 来源优化项 | 类型（Gain / No-Gain / Reverted / Drop） | 拟落位文件 | 操作（新建 / 合并 / 反哺边界 / 丢弃） | 一句话核心结论或根因 |
| :--- | :--- | :--- | :--- | :--- |

提案原则：
- **1 篇端到端多步消融总案例**（`cases/YYYY-MM-DD-<slug>.md`）：按 `templates/case.md` 完整记录 `Baseline → 各步收益 → 无收益/回滚尝试表`；
- **0~N 条通用技术增量**（`wiki/inference/` 或 `wiki/data-pipeline/` 等）：仅把跨项目可复用的规律**合并进已有文档**（没有才新建）；
- **强制边界反哺**：每一条 `No-Gain` 或 `Reverted` 项，只要 `wiki/` 里已有对应技术页，**必须**同步补写进该技术页的「何时别用与无收益场景（When NOT to use / No-Gain）」并写明**为什么没收益的根因** + 案例链接；若系瓶颈误判，同步补进 L0 `playbooks/` 的「常见误判清单」。

### Step 5：按规则落盘并同步索引与日志
1. 写入或更新 `cases/`、`wiki/`、`playbooks/` 对应文件，确保 Frontmatter 完整、无收益项写全「场景画像 + 尝试内容 + 实测变化 + 根因」。
2. 同步更新：
   - `cases/index.md`（新增本次案例行，标注 `outcome` 与 `status`）；
   - `index.md`（若新建了 `wiki/` 文档或更新了状态，同步登记）；
   - `log.md` 顶部追加一行 `[harvest]` 记录。

### Step 6：运行校验并交付审核（默认不擅自 push）
1. 在 `op-wiki` 根目录运行结构校验并确认 `0 errors`：
   ```bash
   python scripts/check_kb.py
   ```
2. 输出 `git status -s` 与 `git diff --stat`（以及新建/修改的边界结论摘要）交由用户审核。
3. **默认不自动 `git push`**：只有当用户明确要求提交推送时，才执行 `git commit` 与 `git push`。
