#!/usr/bin/env bash
# Unified read-only environment fingerprint for op-wiki cases (sanitized; omits hostnames/IPs).
set -euo pipefail

echo "=== GPU & Driver ==="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | sort | uniq -c
  echo "--- GPU Topology ---"
  nvidia-smi topo -m 2>/dev/null || true
else
  echo "nvidia-smi not found"
fi

echo ""
echo "=== CPU / Memory / /dev/shm ==="
if command -v lscpu >/dev/null 2>&1; then
  lscpu | grep -E "Model name|Socket\(s\)|Core\(s\) per socket|Thread\(s\) per core|NUMA node\(s\)" || true
fi
free -h 2>/dev/null || true
df -h /dev/shm 2>/dev/null || true

echo ""
echo "=== Python / ML Stack ==="
python3 - <<'PY' 2>/dev/null || echo "python3 not available"
import sys
print("python:", sys.version.split()[0])
for pkg in ("torch", "vllm", "sglang", "tensorrt_llm", "flash_attn", "flashinfer", "ray", "pyarrow", "webdataset"):
    try:
        mod = __import__(pkg)
        ver = getattr(mod, "__version__", "installed")
        extra = ""
        if pkg == "torch":
            extra = f" (cuda={mod.version.cuda}, cudnn={mod.backends.cudnn.version()})"
        print(f"{pkg}: {ver}{extra}")
    except Exception:
        pass
PY
