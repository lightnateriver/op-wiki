# 知识库变更日志（Changelog）

> 每次执行 `kb-harvest`、`kb-ingest`、`kb-lint` 或手动重大重构后，在顶部按倒序追加一行记录。

- **2026-12-08** `[harvest]` 沉淀 8×RTX 5090 多阶段视频转码+质检+2B VLM 管线全链路优化经验：将 `wiki/hardware/nvidia-5090.md` 升格为 `verified`（补齐 `sm_120` 精度算力表、NVDEC `K=8` 拐点、NVENC 非阻塞流 DMA 与多进程显存重试特性）；新增 3 篇 `verified` 技术页（`ray-data-scheduling-and-backpressure.md`、`video-decode-nvdec-hybrid-and-nonref-skip.md`、`gpu-blackwell-precision-and-vlm-quant-tradeoffs.md`）与 2 篇 L4 案例（多步消融复盘 + 均衡管线 VLM 量化 `no-gain` 专案）；同步反哺 10 项无收益/回滚边界至技术页与 L0 排查树。
- **2026-12-08** `[v1.0]` 完成异构多硬件（Ascend 910B/910C/950 + NVIDIA 5090/H100/GB300）与 Host CPU/内存/OS 全栈架构封版：新增 `wiki/hardware/` 6 张芯片种子卡与 `templates/hardware.md`、新增 `playbooks/host-os-triage.md`、固化新硬件自动建卡接入规则与跨硬件/跨 OS 自动降级红线、升级 `probes/` 双栈全栈指纹及 `scripts/check_kb.py` / `scripts/query_kb.py`（支持 `--accel/--chip/--interconnect/--os-env`）。
- **2026-12-08** `[upgrade]` 完成 4 项轻量加固：新增 `model_arch` 字段与零依赖筛选 CLI `scripts/query_kb.py`；在 `scripts/check_kb.py` 增加 `verified` 溯源防幻觉门禁；在 `kb-harvest` 与 `README.md` 固化两阶段交接（防长会话 Context Rot）万能 Prompt；新增 `probes/` 统一基线探测包与 `.github/workflows/lint.yml` CI。
- **2026-12-08** `[upgrade]` 补齐专项多步优化收割与无收益反哺闭环：新增 `.agents/skills/kb-harvest/SKILL.md`、支持 `outcome: no-gain` 与多步消融/无收益模板、补充脱敏与多机 `git pull --rebase` 红线，并升级 `scripts/check_kb.py`。
- **2026-12-08** `[init]` 初始化 `op-wiki` 知识库骨架：建立 L0–L4 分层目录、约束规则（`AGENTS.md` + `.agents/rules/` + `.agents/skills/`）、4 套文档模板、2 份种子诊断 Playbook 与结构校验脚本 `scripts/check_kb.py`。
