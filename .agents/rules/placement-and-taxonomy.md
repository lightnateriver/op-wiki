---
description: op-wiki 分类与落位约束：规定 L0-L4 粒度体系、新内容放哪里、专项多步收割拆解规则、无收益反哺落位以及文件命名规范。
---

# 分类与落位约束（Placement & Taxonomy）

本规范定义：**任何新知识、新素材、专项调优成果或无收益反例进入 `op-wiki` 时，应该放在哪里、怎么拆解过滤、如何命名。**

---

## 1. 五层优化粒度体系（L0–L4）

| 粒度 | 名称 | 关注对象 | 落位目录 | 典型例子 |
| :--- | :--- | :--- | :--- | :--- |
| **L0** | 诊断入口层 | 从异常症状出发，通过指标/Profiler 二分定性瓶颈 | `playbooks/` | 推理延迟排查树、数据管线 GPU 饥饿排查树 |
| **L1** | 系统与架构级（粗粒度） | 改变链路拓扑、并行切分、数据存储组织或离线/在线边界 | `wiki/inference/` 或 `wiki/data-pipeline/` | PD 分离、TP/PP/EP 并行策略、WebDataset/Parquet 分片布局 |
| **L2** | 框架与执行调度级（中粒度） | 不改底层算子，通过调度策略、并发参数、执行图、预取流水线提速 | `wiki/inference/` 或 `wiki/data-pipeline/` | Chunked Prefill、Continuous Batching、CUDA Graph、PyTorch DataLoader 调优、Ray Data |
| **L3** | 算子、量化与底层实现级（细粒度） | Kernel 融合、数值精度、显存访问模式、零拷贝反序列化、通信原语 | `wiki/inference/` 或 `wiki/data-pipeline/` | FP8/INT4 KV 与权重量化、FlashAttention/FlashInfer、Arrow/mmap 零拷贝、DALI 解码 |
| **L4** | 实证案例层 | 绑定具体模型架构/规模 + 卡型 + 框架版本 + 真实负载的 Benchmark、消融链路或踩坑/无收益复盘 | `cases/` | 某模型 2 天端到端多步消融调优、某模型开启 FP8 无收益复盘、多卡 `/dev/shm` OOM 复盘 |
| **Concept** | 底层硬原理 | 跨框架不变的物理/数学/硬件规律 | `wiki/concepts/` | Roofline 与算术强度、Prefill vs Decode 带宽墙、排队论与尾延迟 |
| **System** | 通用系统与观测 | Profiling 工具方法、硬件拓扑、NCCL、NUMA、Linux IO | `wiki/system/` | Nsight Systems 读图法、PCIe vs NVLink 拓扑、Linux Page Cache |

---

## 2. 新内容放哪里？（单条素材落位决策表）

1. **原始参考资料**（论文 md、博客剪藏、压测文本摘要）：
   - 落位 `raw/YYYY-MM-DD-<domain>-<slug>.md`（只增不改）。
   - **禁止**把几十 MB 的二进制 trace（`.nsys-rep`、`trace.json`）、大 PDF 或图片原图提交进 Git；PDF 先转 Markdown，Trace 只提炼关键指标表与时间线结论入库。
2. **一次具体模型/管线的实测案例、专项多步调优、无收益/踩坑复盘**：
   - 落位 `cases/YYYY-MM-DD-<slug>.md`，并在 `cases/index.md` 表格登记。
   - 若提炼出了可复用的规律或边界条件，**同步回写**对应的 `wiki/` 与 `playbooks/`。
3. **跨项目可复用的具体优化技术（L1 / L2 / L3）**：
   - 推理相关 → `wiki/inference/<topic>.md`
   - 数据管线相关 → `wiki/data-pipeline/<topic>.md`
   - 同步在 `index.md` 对应粒度和子域下登记一行路由。
4. **跨框架不变的底层硬原理或通用观测工具**：
   - 底层原理 → `wiki/concepts/<topic>.md`（`granularity: concept`）
   - 工具/硬件/OS → `wiki/system/<topic>.md`（`granularity: L1|L2|L3`）
5. **“看到某症状先查什么”或“某类常见误判”**：
   - **优先追加合并**到已有的 `playbooks/inference-triage.md` 或 `playbooks/data-pipeline-triage.md`。

---

## 3. 专项优化（1–2 天多优化项）的拆解与过滤规则

当一次模型或管线优化持续多轮、积累了多个优化项时（配合 `kb-harvest` 使用），**严禁把全部改动糊成一篇大流水账，也严禁把业务杂项写进通用 Wiki**，必须按三流拆解：

1. **主线端到端沉淀 → 1 篇多步消融案例（`cases/`）**
   - 用 `templates/case.md` 的多步消融结构，记录 `Baseline → Step 1 → Step 2 → ... → Final` 的累计收益，以及中途**尝试但无收益 / 失败回滚**的完整清单。
2. **可复用规律提炼 → 0~N 条通用技术增量（归并进 `wiki/` 与 `playbooks/`）**
   - 把本次中被验证有效、且具备跨项目复用价值的 L1–L3 技巧，按粒度拆出并**优先合并**到已有 `wiki/` 文档（没有才新建）。
3. **噪声与业务专有项 → 明确过滤丢弃（不入库）**
   - 纯业务逻辑修复、一次性工程胶水脚本、未做控制变量且无法归因的猜测改动、依赖公司内部专有系统的临时 hack，**一律不写进 `wiki/`**。

---

## 4. 「用了知识库但无收益 / 负优化」的反哺落位规则

当某次实战参考了 `op-wiki` 的某条优化项，但在特定模型结构、输入分布或硬件下**没有性能提升（`no-gain`）甚至变慢/回滚（`failed` / `reverted`）**时，必须反哺以下位置：

1. **必写处 A — 对应 `wiki/` 技术页的「何时别用与无收益场景」章节**：
   - 追加一条结构化的**无收益边界条件**（模型/负载/硬件画像 + 为什么没带来收益的根因 + 指向实证案例的相对链接），让后续 Agent 遇到同类模型时不再盲试。
2. **必写处 B — `cases/` 实证记录**：
   - 若是单独验证某一项，建独立案例卡片并标记 `outcome: no-gain`（或 `failed` / `reverted`）；
   - 若是 1–2 天多步专项调优中的某一步，直接记入该专项案例的「尝试但无收益 / 失败回滚记录」表，避免碎片化。
3. **选写处 C — `playbooks/` 的「常见误判清单」**：
   - 若无收益的根因是最初误判了瓶颈类型（如误把 Launch-bound 当成 Memory-BW-bound），顺手往对应 L0 Playbook 补一条防误判提醒。

---

## 5. 合并到旧文档 vs 新建文档的判断标准

- **必须合并（更新旧文档）**：
  - 新素材是对已有技术的新版本补充、新硬件实测收益、**新无收益/负优化边界**或踩坑反例；
  - 新素材推翻了旧文档里的某条结论（在旧文档内写明版本/条件分界，或标记旧条款过时）。
- **应当新建文档**：
  - 是一个独立的优化技术单元，拥有自己独特的适用前提、无收益边界与验证指标；
  - 或原有文档已超过 ~250 行、混杂了多个粒度主题（拆分并互链，同步更新 `index.md`）。

---

## 6. 文件命名与规模扩容规范

- **统一使用英文小写 + 短横线（`kebab-case`）**：例如 `chunked-prefill.md`、`2026-12-08-vlm-decode-campaign.md`。
- **禁止**在文件名中使用空格、中文、大写字母或特殊符号。
- **日期前缀约定**：
  - `raw/`：`YYYY-MM-DD-<domain>-<slug>.md`
  - `cases/`：`YYYY-MM-DD-<slug>.md`
  - `wiki/` 与 `playbooks/`：**不加日期前缀**（常青主题页，日期记在 Frontmatter `updated` 中）。
- **规模扩容**：文档总量接近 **120 篇** 时，为 `wiki/inference/`、`wiki/data-pipeline/` 拆出二级 `index.md`（`scripts/check_kb.py` 原生支持多级索引校验）。
