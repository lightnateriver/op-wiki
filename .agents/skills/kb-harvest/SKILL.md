---
name: kb-harvest
description: >-
  Use this skill after spending hours or days optimizing a specific model, inference
  service, data pipeline, or host/OS stack to harvest, sanitize, split, onboard new
  hardware profiles if needed, and merge all learnings—including gains and no-gain /
  reverted attempts—into op-wiki (and optionally push when explicitly instructed).
---

# kb-harvest — 专项优化成果收割、新硬件接入与边界反哺工作流

用于把针对某个模型、数据管线或 Host/OS 环境的连续调优成果，自动**脱敏、去噪、按粒度拆解、新硬件建卡、正向与无收益双路反哺**到 `op-wiki`。

## 两种执行模式
- **模式 A（推荐 · 两阶段交接）**：若当前优化会话跑了 1–2 天、上下文极长，先在旧会话吐出脱敏交接草稿到 `raw/YYYY-MM-DD-<domain>-handoff-<slug>.md`，再由干净新会话执行合并。
- **模式 B（单会话直接总结并入库/推送）**：当用户在已完成的优化会话中明确要求“现在总结整理进 `op-wiki` 并 push 到 GitHub”时，严格按下面 6 步执行，务必通过 `check_kb.py` 与脱敏自检后再 push。

## 执行前必读约束
动手改文件前，必须先读：
- `AGENTS.md`
- `.agents/rules/placement-and-taxonomy.md`
- `.agents/rules/writing-standards.md`

---

## 标准 6 步收割流程

### Step 1：拉取最新 `op-wiki` 并核对硬件与已有条目
1. 如果本地还没有 `op-wiki`，先克隆私仓；如果已有且工作区干净，先执行 `git pull --rebase`。
2. 读取 `index.md` 和 `cases/index.md`，并按当前芯片/领域跑一次筛选防重复：
   ```bash
   python scripts/query_kb.py --chip <chip>
   ```
3. **新硬件检查**：检查本次涉及的加速卡或 Host CPU 平台是否已有 `wiki/hardware/<vendor>-<chip>.md`（或 `cpu-<arch>-<chip>.md`）。若**不在现有列表内**，按 `.agents/rules/placement-and-taxonomy.md` 第 3 节准备新建硬件档案卡（只填实测/确认的约束，绝不编造规格）。

### Step 2：全量盘点本次尝试（4 桶分类 + 归因标注）
梳理本次优化的 `git log`/`git diff`、配置变更、实测日志与对话记录，分成 4 桶并**逐项标明归因类型（`单变量` / `Profiler实证` / `联合改动`）**：
1. **有效保留项（Gain）**：有同口径实测收益且保留的项；
2. **无收益项（No-Gain）**：**参考知识库或常规经验试过，但在此硬件/模型/负载下无明显提速**的项（必须保留用来收紧适用边界）；
3. **负优化 / 回滚项（Failed / Reverted）**：变慢、OOM、精度掉点、尾延迟恶化或回滚的项；
4. **噪音项（Drop）**：纯业务 bugfix、临时调试代码、无基线猜测改动 → **丢弃不入库**。

> **防伪归因红线**：未做单变量拆测的 `联合改动` 只留在 `cases/` 中说明，**禁止**升格为 `wiki/` 里的 `status: verified` 通用规律。

### Step 3：脱敏自检（安全红线）
写入前彻底清除：API Key/Token、内网 IP/域名、主机名、SSH 配置、私有绝对路径、内部项目代号、未公开样本数据与私有业务源码；统一泛化为 `model_arch` + 参数量级 + 负载画像 + 标准化 `chip`/`interconnect`/`os_env`。

### Step 4：拆解规划与按规则落盘
- 若用户未要求“直接落盘并推送”，**先输出紧凑的「入库拆解提案表」**等用户确认再改文件；
- 若用户已明确要求直接整理并 push，则按以下结构直接落盘，并在最终汇报中附上完整变更拆解表：
  1. **新硬件档案卡（如涉及新硬件）**：按 `templates/hardware.md` 新建 `wiki/hardware/<vendor>-<chip>.md`，登记到 `index.md`；
  2. **1 篇端到端多步消融总案例**：按 `templates/case.md` 写入 `cases/YYYY-MM-DD-<slug>.md`（含分步消融表与无收益/回滚尝试表），登记到 `cases/index.md`；
  3. **0~N 条通用技术增量与边界反哺**：
     - 跨项目可复用且有单变量/Profiler 证据的规律，**优先合并**进对应 `wiki/` 文档与「多硬件适配矩阵」（没有才新建）；
     - 每一条 `No-Gain` 或 `Reverted` 项，必须同步反哺到对应 `wiki/` 的「何时别用与无收益场景」及多硬件矩阵，写清**硬件/模型画像 + 实测变化 + 根因 + 案例链接**；
     - 若发现瓶颈或 Host/OS 误判，同步补进对应 L0 `playbooks/`；
  4. **变更日志**：在 `log.md` 顶部追加一行 `[harvest]` 记录。

### Step 5：运行结构与溯源校验（强制通过）
在 `op-wiki` 根目录运行：
```bash
python scripts/check_kb.py
```
必须确保 **`0 errors`**（如有报错立刻修完重跑）。并做一次 `git diff` 脱敏复查，确保没有泄露任何内网信息或密钥。

### Step 6：交付审阅或按指令 Push
- **默认情况（用户未要求 push）**：输出变更拆解表与 `git diff --stat`，等待用户确认。
- **用户明确要求 push 到 GitHub 时**：
  1. 再次确认 `check_kb.py` 为 `0 errors` 且已完成脱敏复查；
  2. 执行 `git add -A` 与清晰 commit message（如 `harvest(<chip>): <short-summary>`）；
  3. 推送前若远端有新提交先 `git pull --rebase`；按用户指令推到 `main` 或独立分支 `harvest/YYYY-MM-DD-<slug>`（若 push 遇鉴权/网络阻塞，保留本地 commit 并明确回报用户）；
  4. 汇报 commit hash、分支名、新建/合并的文件清单、无收益边界反哺摘要与被过滤掉的噪音项。
