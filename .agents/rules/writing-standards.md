---
description: op-wiki 写作与质量约束：规定 YAML Frontmatter Schema、各类文档必写章节、证据指标标准、过时与冲突治理规则。
---

# 写作与质量约束（Writing Standards）

本规范确保 `op-wiki` 的每一篇文档都对**人类复盘**和**AI Agent 精准推理**同样友好，避免写出“听起来都对、一上生产就踩坑”的泛泛之谈。

---

## 1. 强制 YAML Frontmatter Schema

`playbooks/`、`wiki/`、`cases/` 下的每一篇受管文档（除 `index.md`、`README.md`）顶部**必须**包含合法 YAML Frontmatter，字段与枚举值如下（受 `scripts/check_kb.py` 强制校验）：

| 字段 | 是否必填 | 合法值 / 格式 | 说明 |
| :--- | :--- | :--- | :--- |
| `title` | 必填 | 字符串 | 清晰中文或中英标题 |
| `domain` | 必填 | `concepts` \| `inference` \| `data-pipeline` \| `system` | 所属知识域 |
| `granularity` | 必填 | `L0` \| `L1` \| `L2` \| `L3` \| `L4` \| `concept` | 所属优化粒度 |
| `bottleneck` | 建议必填 | 数组，元素取自：`compute`, `memory-bw`, `cpu-bound`, `io-bound`, `comm`, `memory-cap`, `launch-bound` | 针对的主导瓶颈类型 |
| `hardware` | L1–L4 必填 | 字符串（如 `"H100-80G-SXM"` 或 `"通用 NVIDIA GPU"`） | 结论适用的硬件范围 |
| `stack` | L1–L4 必填 | 字符串（如 `"vLLM >= 0.x / PyTorch 2.x"`） | 适用的框架与版本范围 |
| `status` | 必填 | `verified` \| `seed` \| `hypothesis` \| `deprecated` | 可信度与生命周期状态 |
| `updated` | 必填 | `YYYY-MM-DD` | 最近一次实质更新日期 |
| `outcome` | **仅 `cases/` 必填** | `success` \| `partial` \| `failed` \| `reverted` | 实证案例最终结果（失败/回滚案例同等宝贵！） |
| `workload` | `cases/` 建议必填 | 字符串 | 具体模型、序列长度、并发或数据规模 |
| `tags` | 可选 | 字符串数组 | 辅助标签（如 `[kv-cache, fp8]`） |
| `sources` | 可选 | 数组 | 对应 `raw/` 路径、论文或 PR 链接 |

### `status` 状态语义铁律
- `verified`：已在真实环境跑出实测数据或经权威代码/论文交叉验证。
- `hypothesis`：来自文章/论文/推理假设，尚未在自己环境实测验证（**不要把未实测的网文结论标成 `verified`**）。
- `seed`：初始骨架文档，待补全具体实证与细节。
- `deprecated`：已被新框架默认吸收、或在新硬件/新版本下不再推荐（保留文件供历史溯源，但在 `index.md` 标明已废弃）。

---

## 2. 模板与必写章节

新建文档时**必须**从 `templates/` 中选对应模板：
- 原理类 → `templates/concept.md`
- L1–L3 优化技术类 → `templates/technique.md`
- L0 诊断决策树 → `templates/playbook.md`
- L4 实证与踩坑案例 → `templates/case.md`

### L1–L3 优化技术文档的 4 个核心必写块
1. **一句话结论**：解决什么瓶颈 + 核心机制 + 带前提的典型收益。
2. **适用前提（When to use）**：瓶颈类型、负载特征、硬件与版本要求。
3. **何时别用与副作用（When NOT to use）**：**强制要求（校验脚本会检查）**。必须写清什么场景会负优化、显存/CPU/精度代价与常见坑点。
4. **验证方式与观测指标（How to verify）**：改完看哪 2–3 个指标、在 Profiler 里看到什么现象才算真正生效。

---

## 3. 性能优化内容写作红线

1. **禁止无前提的夸大收益**：
   - 坏写法：「开启 FP8 可以提速 2 倍。」
   - 好写法：「在 H100 Decode 显存带宽受限阶段（中等 batch、长上下文），FP8 权重/KV 量化可显著降低访存量并提升吞吐；但在小 batch CPU launch-bound 或低算力老卡（无原生 FP8 Tensor Core）上收益有限甚至变慢。」
2. **量化指标必须成组记录**：
   - 推理优化记录收益时，至少同时关注 **延迟（TTFT / TPOT）+ 吞吐 + 显存 + 精度影响**，防止只报喜不报忧。
   - 数据管线优化记录收益时，至少同时关注 **`data_time` / 样本吞吐 + CPU 利用率 + 宿主机内存/`/dev/shm` + 多卡扩展性**。
3. **重“机制与边界”，轻“百科式背景”**：
   - 不要长篇复述教科书定义或大段照搬官方文档；Agent 已经懂基础概念，这里只沉淀**决策判断依据、隐性坑点、真实配置组合与实测数据**。
4. **控制单篇篇幅**：
   - 单篇 `wiki/` 文档建议保持在 **60–220 行**，高信息密度、结构清晰，让 Agent 读一篇只消耗极少上下文。

---

## 4. 链接与索引同步规范

- **使用标准相对路径 Markdown 链接**（例如 `[推理排查树](../playbooks/inference-triage.md)`），保证 GitHub、Obsidian、IDE 与校验脚本全平台可点击、可校验。
- 在 `index.md` 新增条目时，必须写成**“路由式一行描述”**，格式为：
  `- [中文标题](相对路径.md) — <适用症状/瓶颈与核心边界一句话>；\`status: xxx\``
- 在 `cases/index.md` 新增案例时，必须补全表格所有列（日期、案例链接、领域、瓶颈、硬件、框架栈、核心结果、状态）。

---

## 5. 冲突消解与过时治理规则

- **发现新结论与旧文档冲突时**：禁止把两条矛盾结论并排堆放不管！必须明确拆出**条件差异**（例如“vLLM < 0.x 需手动开 A；>= 0.x 已默认开启且改由 B 控制”），或在旧结论旁标明适用旧版本并降级。
- **发现优化技巧过时时**：把文档 `status` 改为 `deprecated`，顶部加一行 `> **已废弃（YYYY-MM-DD）**：原因与替代方案链接`，并在 `index.md` 移至末尾或标注 `deprecated`，不要静默删文件（防止以后再次踩同一个坑）。
