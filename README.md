# op-wiki — 异构多硬件推理、数据管线与系统性能优化知识库

这是一个基于 **LLM Wiki（编译型知识库）** 与 **CoALA 记忆分层（Semantic + Episodic + Procedural）** 搭建的个人工程优化知识库，全栈覆盖：
- **异构加速卡**：Ascend NPU（`910b` / `910c` / `950`）、NVIDIA GPU（`5090` / `h100` / `gb300`）及未来按规范自动接入的任意新硬件；
- **Host 与操作系统层**：x86_64 / ARM64（鲲鹏 / Grace）CPU、NUMA、内存分配器与页大小、Linux 内核/IO/网络与容器 cgroup；
- **业务优化域**：模型推理优化、数据管线优化、系统与底层性能调优。

核心进化闭环：**全栈统一采基线（`probes/`）→ 硬件卡 + 条件筛选查库（`query_kb.py`）→ 验证调优 → 正向收益沉淀「适用前提」+ 无收益/负优化反哺「何时别用与无收益场景」+ 新硬件自动建卡 → CI 门禁防腐化。**

## 目录总览

```text
op-wiki/
├── AGENTS.md                 # Agent 总契约（读写红线、跨硬件降级、新硬件接入与 Push 规则）
├── CLAUDE.md                 # Claude Code 转发入口
├── .github/workflows/lint.yml# GitHub Actions CI（push/PR 自动跑 check_kb.py）
├── .agents/
│   ├── rules/                # 落位分类与新硬件接入规则 & 写作、防伪归因与脱敏规范
│   └── skills/               # kb-harvest / kb-ingest / kb-lint / kb-query
├── index.md                  # 总路由表（L0 入口 + 硬件档案表 + L1-L3 路由）
├── log.md                    # 知识库变更日志
├── raw/                      # 原始素材与交接草稿投喂区（只增不改）
├── playbooks/                # L0 诊断决策树（推理 / 数据管线 / Host CPU-内存-OS）
├── wiki/
│   ├── hardware/             # 各芯片与 CPU 约束档案卡（支持任意新硬件零改脚本接入）
│   ├── concepts/             # 跨硬件、跨框架底层硬原理
│   ├── inference/            # 推理优化（通用主题+多硬件矩阵，单平台用 npu-*/gpu-* 前缀）
│   ├── data-pipeline/        # 数据管线优化
│   └── system/               # Host CPU / 内存 / OS 内核 / Profiling（cpu-*/mem-*/os-*）
├── cases/                    # L4 单项实证、多步消融与无收益/回滚复盘卡片
├── probes/                   # GPU + NPU + Host CPU/NUMA/OS 全栈统一探测包
├── templates/                # 5 类标准模板（含 templates/hardware.md）
└── scripts/
    ├── check_kb.py           # 零依赖结构、标签格式与 verified 溯源门禁校验
    └── query_kb.py           # 零依赖全栈条件筛选 CLI（按芯片/架构/瓶颈/结果过滤）
```

---

## 万能收割 Prompt（直接发给「已完成优化的会话」，总结整理并 Push 到 GitHub）

### 一步总结并 Push 版（直接发给已经优化好的会话）

```text
我们这轮优化任务已经完成了。现在请你把本轮的全部优化经验总结整理并合并到我的私有知识库仓库 `https://github.com/lightnateriver/op-wiki`（如果本机已有本地克隆优先复用并先 `git pull --rebase`，没有则临时克隆到本地），完成校验后 push 到 GitHub。

请严格按以下要求执行：
1. **先读仓库约束**：动手改任何文件前，先完整阅读 `op-wiki` 里的 `AGENTS.md`、`.agents/rules/placement-and-taxonomy.md`、`.agents/rules/writing-standards.md` 和 `.agents/skills/kb-harvest/SKILL.md`，并先读 `index.md` 与 `cases/index.md` 查重。
2. **全量盘点、绝不漏掉无收益/回滚项**：结合本轮对话历史、业务仓库 `git log`/`git diff` 和实测数据，分成 4 桶整理：
   - 有效保留项（Gain）
   - 试过但无明显收益项（No-Gain，必须保留！写清当前硬件/模型/负载下为什么没收益的根因）
   - 负优化或回滚项（Failed / Reverted，写清副作用或失败根因）
   - 纯业务 bugfix / 临时胶水噪音（直接丢弃，不入库）
3. **归因诚实（防精装伪归因）**：逐项标明「单变量」「Profiler实证」还是「联合改动」；未单独拆测的联合改动只留在 `cases/` 中说明，**禁止**升格为 `wiki/` 里的 `status: verified` 通用规律；没有实测数字的项如实标明缺失，绝不编造。
4. **硬件与新硬件处理**：
   - 写全 `accelerator`、`chip`、`interconnect`、`model_arch`、`hardware`、`stack`（涉及 CPU/内存/OS 时补齐 `os_env`）；
   - 如果本次涉及的硬件/CPU 平台**不在现有 `wiki/hardware/` 列表中**，先按 `templates/hardware.md` 新建 `wiki/hardware/<vendor>-<chip>.md`（只填实测或确认的约束，绝不编造算力/带宽数字）并登记到 `index.md`；
   - 把本次正向与无收益结论同步更新进对应 `wiki/` 技术页的「多硬件适配矩阵」与「何时别用与无收益场景」。
5. **严格脱敏（最高红线）**：绝对不要写入任何 API Key/Token、内网 IP/域名、主机名、SSH 配置、私有绝对路径、内部项目代号、未公开数据样本或私有业务源码；模型与负载统一泛化描述。
6. **校验通过后再 Commit & Push**：
   - 同步更新 `index.md`、`cases/index.md`、`log.md`；
   - 运行 `python scripts/check_kb.py`（必须 `0 errors`，报错先修完重跑），并自查 `git diff` 确认无敏感信息泄露；
   - `git pull --rebase` 后 commit 并 push 到 GitHub（默认推到 `main`；若你判断本次改动较大或处于超长会话，改为 push 到 `harvest/YYYY-MM-DD-<slug>` 分支并告诉我分支名）；
   - 最后给我一份精简汇报：Commit Hash/分支、新增/更新文件清单、新硬件卡（如有）、无收益边界反哺摘要以及被过滤掉的业务噪音。
```

> **提示**：如果你希望每次改动先走 PR 人工扫一眼再合进 `main`，把第 6 条括号里的推送策略固定成「始终推送到 `harvest/YYYY-MM-DD-<slug>` 分支，不直推 `main`」即可。

---

## 日常常用命令速查

```bash
# 全栈多条件精确筛选（只输出紧凑指针表，防 Context Rot）
python scripts/query_kb.py --chip 910b --outcome no-gain
python scripts/query_kb.py --accel npu --bottleneck comm
python scripts/query_kb.py --chip 5090 --interconnect pcie
python scripts/query_kb.py --chip arm64 --domain system
python scripts/query_kb.py --chip gb300 --arch moe --json

# 每次入库或巡检后运行确定性结构与溯源校验
python scripts/check_kb.py
```
