#!/bin/bash
# 把本分支(glm5.2-a800-p38476)对 vLLM 0.23.0 的补丁应用到一个【已安装的 vllm 0.23.0 包】。
# 补丁 = 3 新文件 + 5 改动文件, 都已在本仓库 vllm/ 源码树里(= 已打补丁的 0.23.0 源码),
# 本脚本只是把它们拷到目标包目录。等价于 `git diff v0.23.0 -- vllm/` 的应用。
#
# 用法: bash apply_to_installed_vllm.sh <已安装 vllm 包目录, 如 .../site-packages/vllm>
set -euo pipefail
TARGET="${1:?用法: apply_to_installed_vllm.sh <已安装 vllm 包目录>}"
SRC="$(cd "$(dirname "$0")/../vllm" && pwd)"   # 本仓库已打补丁的 vllm/ 源码树
[ -f "$TARGET/__init__.py" ] || { echo "ERROR: $TARGET 不是 vllm 包目录"; exit 1; }
[ -f "$SRC/v1/attention/ops/mqa_logits_triton.py" ] || { echo "ERROR: 源补丁缺失, 请在本仓库内运行"; exit 1; }

FILES=(
  v1/attention/ops/mqa_logits_triton.py
  v1/attention/ops/triton_mla_sparse_kernel.py
  v1/attention/backends/mla/triton_mla_sparse.py
  v1/attention/backends/registry.py
  platforms/cuda.py
  model_executor/layers/sparse_attn_indexer.py
  v1/attention/backends/mla/indexer.py
  model_executor/models/deepseek_v2.py
)
for f in "${FILES[@]}"; do cp "$SRC/$f" "$TARGET/$f"; echo "  patched $f"; done
echo "[done] 已应用 8 个补丁文件 (#38476 SM80 sparse-MLA + 方案B indexer-只在-full-层)"
echo "提示: A800 上启动别传 --kv-cache-dtype fp8 (TRITON_MLA_SPARSE 只支持 bf16 KV)。"
