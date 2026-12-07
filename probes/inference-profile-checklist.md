# 推理优化统一基线与短窗口 Profiling 清单

## 1. 必采 5 项基线指标（Before / After 必须同口径）

每次做推理优化对照（尤其用于写入 `cases/` 或判定 `no-gain`）时，至少记录以下 5 项，并注明 **预热轮次、并发数、输入/输出长度分布、Prefix Cache 冷/热状态**：

1. **TTFT（P50 / P99）**：首 Token 延迟（ms）。
2. **TPOT / ITL（P50 / P99）**：单 Token 生成间隔（ms/token）。
3. **有效吞吐**：Output tokens/s 与 Total tokens/s（明确标注并发数或 QPS）。
4. **显存与 KV 水位**：峰值显存（GB）、KV Cache 使用率峰值、是否出现 Preemption / Swap。
5. **正确性 / 精度回归检查**：尤其是量化、Kernel 替换、Speculative Decoding、近似 Attention 改动后，必须记录精度或确定性 sanity check 结果。

## 2. 统一短窗口 Nsight Systems 抓包模板

> 切忌从服务启动一直录到结束（会生成数 GB 文件且拖慢服务导致失真）。先让服务稳态预热，再使用 `--capture-range=cudaProfilerApi` 或 `--delay` + `--duration` 仅抓 **5–15 秒稳态窗口**（覆盖至少 1 次 Prefill + 10–30 个 Decode step）。

```bash
# 示例：延迟 20s 等预热完成后，仅抓 10s 稳态窗口
nsys profile \
  --trace=cuda,nvtx,osrt \
  --delay=20 \
  --duration=10 \
  --cuda-memory-usage=true \
  --sample=none \
  -o steady_window \
  <your-benchmark-or-server-cmd>
```

抓完后提炼下面 4 条文本事实入库（**不要把 `.nsys-rep` 二进制提交到 `op-wiki`**）：
- Prefill vs Decode 的时间占比与 Top-5 Kernel 名称及耗时占比；
- Decode step 之间是否存在明显 GPU 空隙（CPU Launch-bound / Python 调度阻塞）；
- NCCL 通信算子（AllReduce / All2All）占单步时间比例；
- 是否存在意外的同步点（`cudaStreamSynchronize` / `cudaMemcpyDtoH`）。

## 3. 判定 `no-gain` 的最小实验纪律
- 至少先跑预热请求，再测稳定窗口（避免首次编译 / Triton autotune / CUDA Graph capture 污染基线）；
- 同一配置至少复测 2 轮，确认波动幅度（如 `±2%` 内波动且无显存/尾延迟改善，即可标记 `no-gain` 并记录根因）；
- 多项改动若未单独拆测，明确标为 **「联合改动，未单独消融」**，不得升格为单项 `verified` 通用规律。
