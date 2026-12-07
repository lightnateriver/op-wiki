---
description: op-wiki 分类与落位约束：规定 L0-L4 粒度体系、新内容放哪里、合并与新建判断标准以及文件命名规范。
---

# 分类与落位约束（Placement & Taxonomy）

本规范定义：**任何新知识、新素材、新实验记录进入 `op-wiki` 时应该放在哪里、按什么粒度拆分、如何命名。**

---

## 1. 五层优化粒度体系（L0–L4）

| 粒度 | 名称 | 关注对象 | 落位目录 | 典型例子 |
| :--- | :--- | :--- | :--- | :--- |
| **L0** | 诊断入口层 | 从异常症状出发，通过指标/Profiler 二分定性瓶颈 | `playbooks/` | 推理延迟排查树、数据管线 GPU 饥饿排查树 |
| **L1** | 系统与架构级（粗粒度） | 改变链路拓扑、并行切分、数据存储组织或离线/在线边界 | `wiki/inference/` 或 `wiki/data-pipeline/` | PD 分离、TP/PP/EP 并行策略、WebDataset/Parquet 分片布局 |
| **L2** | 框架与执行调度级（中粒度） | 不改底层算子，通过调度策略、并发参数、执行图、预取流水线提速 | `wiki/inference/` 或 `wiki/data-pipeline/` | Chunked Prefill、Continuous Batching、CUDA Graph、PyTorch DataLoader 调优、Ray Data |
| **L3** | 算子、量化与底层实现级（细粒度） | Kernel 融合、数值精度、显存访问模式、零拷贝反序列化、通信原语 | `wiki/inference/` 或 `wiki/data-pipeline/` | FP8/INT4 KV 与权重量化、FlashAttention/FlashInfer、Arrow/mmap 零拷贝、DALI 解码 |
| **L4** | 实证案例层 | 绑定具体卡型 + 框架版本 + 真实负载的 Benchmark 或踩坑复盘 | `cases/` | 8x H100 上 vLLM 某版本开启 FP8 KV Cache 压测结果、多卡 DataLoader `/dev/shm` OOM 复盘 |
| **Concept** | 底层硬原理 | 跨框架不变的物理/数学/硬件规律 | `wiki/concepts/` | Roofline 与算术强度、Prefill vs Decode 带宽墙、排队论与尾延迟 |
| **System** | 通用系统与观测 | Profiling 工具方法、硬件拓扑、NCCL、NUMA、Linux IO | `wiki/system/` | Nsight Systems 读图法、PCIe vs NVLink 拓扑、Linux Page Cache |

---

## 2. 新内容放哪里？（落位决策表）

收到一份新素材时，按下面顺序判断落位（**一条完整实验往往会同时落位多处**）：

1. **原始资料本身**（论文 md、博客剪藏、原始压测日志、Profiler 文本摘要）：
   - 先落位 `raw/YYYY-MM-DD-<domain>-<slug>.md`（只增不改）。
   - 注意：**禁止**把几十 MB 的二进制 trace 文件（`.nsys-rep`、`trace.json`）、大 PDF 或图片原图塞进 Git；PDF 先转 Markdown，Trace 只提炼关键指标表与时间线结论入库。
2. **是一次具体机器 + 具体版本的实测结果或线上踩坑？**
   - 落位 `cases/YYYY-MM-DD-<slug>.md`，并在 `cases/index.md` 表格登记一行。
   - 若从中提炼出了可复用的通用规律或副作用边界，**同时回写**到对应的 `wiki/` 文档与 `playbooks/`。
3. **是一种具体可落地的优化手段（怎么开、何时用、何时别用）？**
   - 推理相关 → `wiki/inference/<topic>.md`（在 Frontmatter 标 `granularity: L1|L2|L3`）。
   - 数据管线相关 → `wiki/data-pipeline/<topic>.md`（在 Frontmatter 标 `granularity: L1|L2|L3`）。
   - 同时在根目录 `index.md` 对应粒度和子域下登记一行路由。
4. **是跨框架不变的底层规律或通用排查工具方法？**
   - 底层原理 → `wiki/concepts/<topic>.md`（`granularity: concept`）。
   - 工具/硬件/OS → `wiki/system/<topic>.md`（`granularity: L1|L2|L3`）。
5. **是“看到某现象先查什么”的排查分支？**
   - **优先追加合并**到已有的 `playbooks/inference-triage.md` 或 `playbooks/data-pipeline-triage.md`；只有开辟全新大领域（如训练分布式通信排查）时才新建 playbook。

---

## 3. 合并到旧文档 vs 新建文档的判断标准

为了避免 `llm-wiki` 退化成碎片博客堆，严格遵守：

- **必须合并（更新旧文档）**：
  - 新素材是对已有技术的新版本补充、新硬件实测边界、新踩坑案例或反例；
  - 新素材推翻了旧文档里的某条结论（在旧文档内修正并注明版本演变，或标记旧条款过时）。
- **应当新建文档**：
  - 是一个独立的优化技术单元，拥有自己独特的适用前提、副作用与验证指标；
  - 或原有文档已经超过 ~250 行、混杂了两个不同粒度的主题（此时拆分并在两篇间互加相对路径链接，同时更新 `index.md`）。

---

## 4. 文件与目录命名规范

- **统一使用英文小写 + 短横线（`kebab-case`）**：例如 `chunked-prefill.md`、`dataloader-shm-oom.md`。
- **禁止**在文件名中使用空格、中文、大写字母或特殊符号（确保跨平台、Git、CLI、grep 与脚本处理零编码问题；中文标题写在 Frontmatter `title` 与一级标题 `#` 中）。
- **前缀约定**：
  - `raw/`：`YYYY-MM-DD-<domain>-<slug>.md`
  - `cases/`：`YYYY-MM-DD-<slug>.md`
  - `wiki/` 与 `playbooks/`：**不加日期前缀**（它们是持续演进的常青主题页，日期只记在 Frontmatter 的 `updated` 中）。

---

## 5. 规模扩容约定（平滑演进）

- **< 120 篇文档**：所有 `playbooks/` 与 `wiki/` 统一在根 `index.md` 按 L0–L3 路由，`cases/` 走二级索引 `cases/index.md`。
- **≥ 120 篇文档**：将 `wiki/inference/index.md` 和 `wiki/data-pipeline/index.md` 拆为二级索引，根 `index.md` 仅保留 L0 入口与各子域二级索引路由（`scripts/check_kb.py` 已原生支持多级 `index.md` 递归校验）。
