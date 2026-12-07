---
description: op-wiki 写作与质量约束：规定 YAML Frontmatter Schema、各类文档必写章节、无收益反例写作标准、脱敏红线与冲突治理规则。
---

# 写作与质量约束（Writing Standards）

本规范确保 `op-wiki` 的每一篇文档都对**人类复盘**和**AI Agent 精准推理**同样友好，避免写出“听起来都对、一上生产就踩坑或白试半天”的泛泛之谈。

---

## 1. 强制 YAML Frontmatter Schema

`playbooks/`、`wiki/`、`cases/` 下的每一篇受管文档（除 `index.md`、`README.md`）顶部**必须**包含合法 YAML Frontmatter（受 `scripts/check_kb.py` 强制校验）：

| 字段 | 是否必填 | 合法值 / 格式 | 说明 |
| :--- | :--- | :--- | :--- |
| `title` | 必填 | 字符串 | 清晰中文或中英标题 |
| `domain` | 必填 | `concepts` \| `inference` \| `data-pipeline` \| `system` | 所属知识域 |
| `granularity` | 必填 | `L0` \| `L1` \| `L2` \| `L3` \| `L4` \| `concept` | 所属优化粒度 |
| `bottleneck` | 建议必填 | 数组，元素取自：`compute`, `memory-bw`, `cpu-bound`, `io-bound`, `comm`, `memory-cap`, `launch-bound` | 针对的主导瓶颈类型 |
| `model_arch` | 建议必填 | 单值或数组，元素取自：`dense`, `moe`, `vlm`, `diffusion`, `audio`, `data-only`, `any` | 适用的模型架构/数据形态（用于跨模型精确筛选与无收益边界定位） |
| `hardware` | L1–L4 必填 | 字符串（如 `"8x H100-80G-SXM"` 或 `"通用 NVIDIA GPU"`） | 结论适用的硬件范围 |
| `stack` | L1–L4 必填 | 字符串（如 `"vLLM >= 0.x / PyTorch 2.x"`） | 适用的框架与版本范围 |
| `status` | 必填 | `verified` \| `seed` \| `hypothesis` \| `deprecated` | 可信度与生命周期状态 |
| `updated` | 必填 | `YYYY-MM-DD` | 最近一次实质更新日期 |
| `outcome` | **仅 `cases/` 必填** | `success` \| `partial` \| `no-gain` \| `failed` \| `reverted` | 案例最终结果（`no-gain` / `failed` / `reverted` 同等宝贵） |
| `workload` | `cases/` 建议必填 | 字符串 | 脱敏后的模型架构/参数量、序列长度、并发或数据规模 |
| `tags` | 可选 | 字符串数组 | 辅助标签（如 `[kv-cache, fp8, ablation]`） |
| `sources` | 可选 | 数组 | 对应 `raw/` 路径、论文或 PR 链接 |

### `status` 与 `outcome` 语义铁律
- **`status`（知识可信度）**：
  - `verified`：已在真实环境跑出实测数据或经权威源码/论文交叉验证。
  - `hypothesis`：来自论文/网文/理论推导，尚未在自己环境实测验证（**禁止将未自测内容标为 `verified`**）。
  - `seed`：初始骨架文档，待补全实证细节。
  - `deprecated`：已被新框架默认内置、或在新版本下不再推荐（保留文件供溯源，在 `index.md` 标注 `deprecated`）。
- **`outcome`（仅 `cases/`，实验结论类型）**：
  - `success`：达到预期收益并保留。
  - `partial`：有收益但被次级瓶颈或权衡项限制（多步消融整体有效但部分项无收益时，整体可标 `success` 或 `partial`，各步明细写在消融表与无收益表中）。
  - `no-gain`：按知识库尝试后**无明显性能提升**（持平或在波动误差内）——用于精确收紧适用边界。
  - `failed`：报错、OOM、精度显著掉点或性能明显倒退。
  - `reverted`：曾生效或合入，因尾延迟、稳定性或维护成本最终回滚。

---

## 2. 模板与必写章节

新建文档时**必须**参照 `templates/` 对应模板：
- 原理类 → `templates/concept.md`
- L1–L3 优化技术类 → `templates/technique.md`
- L0 诊断决策树 → `templates/playbook.md`
- L4 单项案例 / 多步消融调优 / 无收益复盘 → `templates/case.md`

### L1–L3 优化技术文档的 4 个核心必写块
1. **一句话结论**：解决什么瓶颈 + 核心机制 + 带前提的典型收益。
2. **适用前提（When to use）**：主导瓶颈、模型/负载特征、硬件与框架版本要求。
3. **何时别用与无收益场景（When NOT to use / No-Gain）**：**强制要求（`scripts/check_kb.py` 校验）**。必须区分：
   - **无明显收益场景（No-Gain）**：什么模型结构/规模/并发/硬件下试过但几乎没提速，以及根因；
   - **负优化与副作用（Regression / Pitfalls）**：什么场景会变慢、OOM、精度掉点或抖动。
4. **验证方式与观测指标（How to verify）**：改完看哪 2–3 个指标、在 Profiler 中看到什么变化才算真正生效。

---

## 3. 无收益 / 负优化反例的写作标准

记录「按知识库试了某项优化，但在某模型上没提升」时，**禁止只写一句“在 X 模型上没用”**，必须写全 4 个要素，Agent 下次才能准确判断是否避坑：
1. **具体场景画像**：模型架构/参数量级（如 `7B Dense`、`MoE 8x7B`、`VLM 视觉编码器`）、输入输出长度、Batch/并发、硬件与框架版本；
2. **尝试了什么**：具体开启的参数或代码策略；
3. **实测指标对比**：明确写出变化幅度（如 `TTFT 118ms → 116ms，在 ±2% 噪声内`）；
4. **为什么没带来收益（根因）**：例如「小模型短序列下占比最大的是 Python 调度/Launch 开销，而不是 KV Cache 访存」「视觉编码器 Compute-bound 占比 75%，优化文本 Decode 收益被稀释」「新版本框架已默认开启同类融合算子」。

---

## 4. 脱敏与安全红线（跨仓库收割必守）

从业务代码仓库、远程机器日志或调优对话中整理知识时，**严禁**将以下信息写入 `op-wiki`（包括 `raw/`、`cases/`、`wiki/`）：
- API Key、Token、密码、SSH 配置、内网 IP/域名、集群主机名；
- 公司内部项目代号、私有模型仓库路径、未公开业务数据样本或客户信息；
- 大段受版权/保密约束的私有业务源码（只保留脱敏后的最小算法思路、配置参数或通用伪代码）。

**统一脱敏写法**：用通用架构与规模描述替代内部代号，例如写成 `内部 14B MoE 推理模型（in=2k, out=256）`、`多模态图文预处理管线（单样本 ~300KB）`。

---

## 5. 防「精装伪归因」与性能优化通用红线

1. **禁止多变量冒充单变量归因（防精装幻觉）**：
   - 只有经过**单变量控制对比**或具备**直接 Profiler 证据**的结论，才能在 `wiki/` 标为 `status: verified`；
   - `scripts/check_kb.py` 强制门禁：凡是 `status: verified` 的 L1–L3 `wiki/` 文档，必须在 `sources` 非空或正文链接到对应 `cases/` / `raw/` 溯源文档；
   - 若某次调优同时改了多个变量且未拆开测，只记入 `cases/` 并明确标为 **「联合改动，未单独拆因」**，禁止将其升格为单项 `verified` 通用规律。
2. **禁止无前提夸大收益**：所有收益数字必须附带硬件、框架版本、模型架构与负载前提。
3. **指标必须成组且同口径记录**（参见 `probes/` 统一采集清单）：
   - 推理优化同时关注 **延迟（TTFT / TPOT）+ 吞吐 + 显存 + 精度影响**；
   - 数据管线优化同时关注 **`data_time`（P50/P99）/吞吐 + CPU 利用率 + 内存/`/dev/shm` + 多卡扩展性**。
4. **重决策边界，轻教科书背景**：少抄概念定义，多写判断依据、参数联动、实测数据和反例。
5. **控制单篇篇幅**：单篇 `wiki/` 建议 **60–220 行**，保持高信息密度，防止读取时造成 Context Rot。

---

## 6. 链接、索引与冲突治理

- **统一用相对路径 Markdown 链接**（如 `[推理排查树](../playbooks/inference-triage.md)`）。
- `index.md` 新增条目格式：
  `- [中文标题](相对路径.md) — <适用症状/瓶颈与核心边界一句话>；\`status: xxx\``
- **冲突消解**：禁止让两条矛盾结论默默共存；必须拆清版本/硬件/负载分界。
- **过时治理**：旧技巧失效时改 `status: deprecated`，顶部加 `> **已废弃（YYYY-MM-DD）**：原因与替代方案链接`，并在 `index.md` 标明 `deprecated`，保留文件防重踩坑。
