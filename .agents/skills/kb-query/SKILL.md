---
name: kb-query
description: >-
  Use this skill when answering inference optimization, data pipeline optimization,
  or performance profiling questions using op-wiki so the agent follows index-first
  and structured filtering without causing Context Rot.
---

# kb-query — 路由优先 + 条件筛选的查库与诊断工作流

用最少上下文精准检索 `op-wiki`，避免 Context Rot 和误套过期/无收益的优化手段。

## 标准 4 步流程

### Step 1：路由定位（二选一或结合使用）
- **宏观导航**：读取根目录 `index.md`；若在排查具体性能症状，优先打开对应的 L0 Playbook（`playbooks/inference-triage.md` 或 `playbooks/data-pipeline-triage.md`）并对照 `probes/` 统一基线采集口径。
- **条件精确筛选（推荐在案例/文档变多后使用）**：直接运行零依赖筛选脚本，只取紧凑指针表，不塞全文进上下文：
  ```bash
  python scripts/query_kb.py --domain inference --bottleneck memory-bw --arch moe
  python scripts/query_kb.py --arch vlm --outcome no-gain
  python scripts/query_kb.py -q "cuda graph"
  ```

### Step 2：精准加载 1–3 篇文档
- 根据定位出的粒度（L1 架构 / L2 调度 / L3 算子量化）只读取最相关的 **1–3 篇** `wiki/` 文档；
- 如需对照同架构/同硬件的真实收益或避坑记录，再打开匹配的 1–2 篇 `cases/` 卡片（尤其重点看 `outcome: no-gain / failed / reverted`）。

### Step 3：强制核对前提与无收益边界
给出方案前，逐项核对当前任务与文档记录：
1. **模型架构（`model_arch`）、硬件与框架版本是否匹配**；
2. **主导瓶颈类型是否一致**（禁止把 Compute-bound 方案套给 IO-bound / Launch-bound 问题）；
3. **核对「何时别用与无收益场景」章节**，提前拦截已知无收益项与副作用；
4. **标注可信度**：引用 `seed`、`hypothesis` 或 `deprecated` 文档时必须显式提醒用户。

### Step 4：缺口与结果闭环
如果发现库内缺漏，或用户实测后得到新收益 / `no-gain` 反例，回答末尾提醒可按 `kb-harvest`（或 `kb-ingest`）沉淀反哺回 `op-wiki`。
