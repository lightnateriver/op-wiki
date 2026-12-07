# 知识库变更日志（Changelog）

> 每次执行 `kb-harvest`、`kb-ingest`、`kb-lint` 或手动重大重构后，在顶部按倒序追加一行记录。

- **2026-12-08** `[v1.0]` 完成异构多硬件（Ascend 910B/910C/950 + NVIDIA 5090/H100/GB300）与 Host CPU/内存/OS 全栈架构封版：新增 `wiki/hardware/` 6 张芯片种子卡与 `templates/hardware.md`、新增 `playbooks/host-os-triage.md`、固化新硬件自动建卡接入规则与跨硬件/跨 OS 自动降级红线、升级 `probes/` 双栈全栈指纹及 `scripts/check_kb.py` / `scripts/query_kb.py`（支持 `--accel/--chip/--interconnect/--os-env`）。
- **2026-12-08** `[upgrade]` 完成 4 项轻量加固：新增 `model_arch` 字段与零依赖筛选 CLI `scripts/query_kb.py`；在 `scripts/check_kb.py` 增加 `verified` 溯源防幻觉门禁；在 `kb-harvest` 与 `README.md` 固化两阶段交接（防长会话 Context Rot）万能 Prompt；新增 `probes/` 统一基线探测包与 `.github/workflows/lint.yml` CI。
- **2026-12-08** `[upgrade]` 补齐专项多步优化收割与无收益反哺闭环：新增 `.agents/skills/kb-harvest/SKILL.md`、支持 `outcome: no-gain` 与多步消融/无收益模板、补充脱敏与多机 `git pull --rebase` 红线，并升级 `scripts/check_kb.py`。
- **2026-12-08** `[init]` 初始化 `op-wiki` 知识库骨架：建立 L0–L4 分层目录、约束规则（`AGENTS.md` + `.agents/rules/` + `.agents/skills/`）、4 套文档模板、2 份种子诊断 Playbook 与结构校验脚本 `scripts/check_kb.py`。
