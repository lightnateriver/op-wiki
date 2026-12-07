# 知识库变更日志（Changelog）

> 每次执行 `kb-harvest`、`kb-ingest`、`kb-lint` 或手动重大重构后，在顶部按倒序追加一行记录。

- **2026-12-08** `[upgrade]` 补齐专项多步优化收割与无收益反哺闭环：新增 `.agents/skills/kb-harvest/SKILL.md`、支持 `outcome: no-gain` 与多步消融/无收益模板、补充脱敏与多机 `git pull --rebase` 红线，并升级 `scripts/check_kb.py`。
- **2026-12-08** `[init]` 初始化 `op-wiki` 知识库骨架：建立 L0–L4 分层目录、约束规则（`AGENTS.md` + `.agents/rules/` + `.agents/skills/`）、4 套文档模板、2 份种子诊断 Playbook 与结构校验脚本 `scripts/check_kb.py`。
