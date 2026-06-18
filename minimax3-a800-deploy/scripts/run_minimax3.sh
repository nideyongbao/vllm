#!/bin/bash
# Deploy MiniMax-M3 (tiny text core / real model) on A800-SXM via the patched
# vLLM 0.23.0 image. All paths relative / overridable; no machine-absolute paths.
#
# tiny (default, this repo's minimax3-tiny):
#   python scripts/build_minimax3_tiny.py    # regenerate weights first
#   bash scripts/run_minimax3.sh
# real model (text core):
#   MODEL_PATH=/path/to/MiniMax-M3 TP=8 GPU_DEVICE=0,1,2,3,4,5,6,7 \
#     EXTRA='--enable-expert-parallel' bash scripts/run_minimax3.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"

IMAGE="${IMAGE:-vllm-minimax3-a800:0.23.0-haos}"
MODEL_PATH="${MODEL_PATH:-$(cd "$HERE/../minimax3-tiny" && pwd)}"
SERVED_NAME="${SERVED_NAME:-minimax3}"
PORT="${PORT:-12351}"
GPU_DEVICE="${GPU_DEVICE:-0}"
TP="${TP:-1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.35}"
EXTRA="${EXTRA:-}"
CONTAINER="${CONTAINER:-minimax3_vllm}"
LOG_DIR="${LOG_DIR:-$PWD/logs}"; mkdir -p "$LOG_DIR"
TS="$(date +%Y%m%d-%H%M%S)"; LOG="$LOG_DIR/${CONTAINER}_${TS}.log"

sudo docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
echo "[run] $CONTAINER  image=$IMAGE  model=$MODEL_PATH  GPU=$GPU_DEVICE  TP=$TP  port=$PORT"
# M3 sparse backend requires --block-size 128 (page size == sparse block size).
# KV must be bf16 (the Triton block-sparse / SM80 fallback path does not support
# fp8 KV) -- do NOT pass --kv-cache-dtype fp8. --enforce-eager: the indexer +
# block-sparse split-K kernels read per-request metadata (eager-break on capture).
sudo docker run -d --name "$CONTAINER" \
    --gpus "\"device=${GPU_DEVICE}\"" --network host --ipc host --shm-size 16g \
    --security-opt label=disable --restart no \
    -v "$MODEL_PATH":/model:ro \
    "$IMAGE" /model \
    --served-model-name "$SERVED_NAME" --host 0.0.0.0 --port "$PORT" \
    --tensor-parallel-size "$TP" --max-model-len "$MAX_MODEL_LEN" \
    --block-size 128 --enforce-eager \
    --max-num-seqs 16 --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --trust-remote-code $EXTRA >/dev/null

nohup sudo docker logs -f "$CONTAINER" >"$LOG" 2>&1 &
echo "[log] $LOG"
echo "[ok] wait for 'Application startup complete', then:"
echo "     curl -s --noproxy '*' http://127.0.0.1:$PORT/v1/models"
