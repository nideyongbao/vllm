#!/bin/bash
# 部署 GLM-5.2 (tiny / 真模型) on A800-SXM via patched vLLM 0.23.0 镜像。
# 全部路径相对/可覆盖, 不含任何机器绝对路径。
#
# 用法(默认跑本仓库自带的 glm5.2-tiny):
#   bash run_glm52.sh
# 真模型:
#   MODEL_PATH=/path/to/GLM-5.2-FP8 SERVED_NAME=glm5.2 TP=8 GPU_DEVICE=0,1,2,3,4,5,6,7 \
#   EXTRA='--enable-expert-parallel --tool-call-parser glm47 --reasoning-parser glm45 \
#          --speculative-config {"method":"mtp","num_speculative_tokens":1}' bash run_glm52.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"

IMAGE="${IMAGE:-vllm-glm52-a800:0.23.0-p38476-haos}"
MODEL_PATH="${MODEL_PATH:-$(cd "$HERE/../glm5.2-tiny" && pwd)}"   # 默认本仓库 tiny
SERVED_NAME="${SERVED_NAME:-glm5.2}"
PORT="${PORT:-12350}"
GPU_DEVICE="${GPU_DEVICE:-0}"
TP="${TP:-1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.30}"
EXTRA="${EXTRA:-}"
CONTAINER="${CONTAINER:-glm52_vllm}"
LOG_DIR="${LOG_DIR:-$PWD/logs}"; mkdir -p "$LOG_DIR"
TS="$(date +%Y%m%d-%H%M%S)"; LOG="$LOG_DIR/${CONTAINER}_${TS}.log"

sudo docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
echo "[run] $CONTAINER  image=$IMAGE  model=$MODEL_PATH  GPU=$GPU_DEVICE  TP=$TP  port=$PORT"
# A800 上 KV 必须 bf16 (TRITON_MLA_SPARSE 不支持 fp8 KV), 不要传 --kv-cache-dtype fp8
sudo docker run -d --name "$CONTAINER" \
    --gpus "\"device=${GPU_DEVICE}\"" --network host --ipc host --shm-size 16g \
    --security-opt label=disable --restart no \
    -v "$MODEL_PATH":/model:ro \
    "$IMAGE" /model \
    --served-model-name "$SERVED_NAME" --host 0.0.0.0 --port "$PORT" \
    --tensor-parallel-size "$TP" --max-model-len "$MAX_MODEL_LEN" \
    --max-num-seqs 64 --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --enforce-eager --trust-remote-code $EXTRA >/dev/null

nohup sudo docker logs -f "$CONTAINER" >"$LOG" 2>&1 &
echo "[log] $LOG"
echo "[ok] 等 'Application startup complete' 后: curl -s --noproxy '*' http://127.0.0.1:$PORT/v1/models"
