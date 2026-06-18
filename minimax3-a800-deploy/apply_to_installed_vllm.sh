#!/bin/bash
# Apply this branch's (minimax3-a800) MiniMax-M3 patch to an *installed* vLLM
# 0.23.0 package. The patch = the full vllm/models/minimax_m3 package + a M3
# config/processor/warmup + a handful of edited shared-infra files; all already
# live in this repo's vllm/ source tree, so this just copies them onto the
# target package (equivalent to applying `git diff v0.23.0 -- vllm/`).
#
# No new C++/CUDA ops are added (the M3 fused qknorm/rope/kv-insert is replaced
# by a pure-torch SM80 fallback, and the block-sparse attend + indexer are pure
# Triton), so the target's existing _C.so is reused unchanged.
#
# Usage: bash apply_to_installed_vllm.sh <installed vllm pkg dir, e.g. .../site-packages/vllm>
set -euo pipefail
TARGET="${1:?usage: apply_to_installed_vllm.sh <installed vllm pkg dir>}"
SRC="$(cd "$(dirname "$0")/../vllm" && pwd)"   # this repo's patched vllm/ tree
[ -f "$TARGET/__init__.py" ] || { echo "ERROR: $TARGET is not a vllm package dir"; exit 1; }
[ -d "$SRC/models/minimax_m3" ] || { echo "ERROR: patch source missing, run inside this repo"; exit 1; }

# New files / packages (MiniMax-M3 specific).
NEW=(
  models/minimax_m3
  transformers_utils/configs/minimax_m3.py
  transformers_utils/processors/minimax_m3.py
  model_executor/warmup/minimax_m3_msa_warmup.py
)
# Edited shared-infra files (SwiGLU-OAI uninterleave activation, the indexer
# fused-qkv linear, model + config registries).
EDITED=(
  model_executor/layers/activation.py
  model_executor/layers/fused_moe/activation.py
  model_executor/layers/fused_moe/experts/triton_moe.py
  model_executor/layers/linear.py
  model_executor/models/registry.py
  transformers_utils/config.py
  transformers_utils/configs/__init__.py
)
for f in "${NEW[@]}" "${EDITED[@]}"; do
  mkdir -p "$TARGET/$(dirname "$f")"
  cp -r "$SRC/$f" "$TARGET/$f"
  echo "  patched $f"
done
echo "[done] applied MiniMax-M3 A800 patch (Triton block-sparse + SM80 unfused"
echo "       qknorm/rope/kv-insert + SwiGLU-OAI uninterleave MoE)."
echo "Note: on A800 start with --block-size 128 --enforce-eager and bf16 KV"
echo "      (do NOT pass --kv-cache-dtype fp8)."
