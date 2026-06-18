#!/bin/bash
# vLLM bench serve (ShareGPT, openai-chat) 压测 GLM-5.2 部署。路径全部可覆盖, 无机器绝对路径。
#
# 用法:
#   MODEL_PATH=/path/to/glm5.2-tiny \
#   DATASET_PATH=/path/to/ShareGPT_V3_unfiltered_cleaned_split.json \
#   VLLM_PORT=12350 SERVED_NAME=glm5.2 NUM_PROMPTS=128 MAX_CONCURRENCY=32 bash bench.sh
set -euo pipefail
: "${VLLM_HOST:=127.0.0.1}"
: "${VLLM_PORT:=12350}"
: "${SERVED_NAME:=glm5.2}"
: "${MODEL_PATH:?需指定 MODEL_PATH (tokenizer 所在目录, 如 ../glm5.2-tiny)}"
: "${DATASET_PATH:?需指定 DATASET_PATH (ShareGPT_V3_unfiltered_cleaned_split.json)}"
: "${NUM_PROMPTS:=128}"
: "${MAX_CONCURRENCY:=32}"
: "${REQUEST_RATE:=inf}"
: "${SEED:=42}"
: "${VLLM_BIN:=vllm}"   # vllm CLI(作 HTTP 客户端); 默认从 PATH 找

LOG_DIR="${LOG_DIR:-$PWD/logs}"; mkdir -p "$LOG_DIR"
TS="$(date +%Y%m%d-%H%M%S)"
LABEL="bench_${SERVED_NAME//./_}_p${NUM_PROMPTS}_c${MAX_CONCURRENCY}_${TS}"

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export no_proxy="*" NO_PROXY="*"

BASE_URL="http://${VLLM_HOST}:${VLLM_PORT}"
curl -fsS --noproxy '*' "${BASE_URL}/v1/models" >/dev/null 2>&1 || { echo "ERROR: endpoint 不可达 ${BASE_URL}"; exit 1; }
[ -f "${DATASET_PATH}" ] || { echo "ERROR: ShareGPT 数据集不存在: ${DATASET_PATH}"; exit 1; }

echo "=== bench: ${SERVED_NAME} @ ${BASE_URL} | p=${NUM_PROMPTS} c=${MAX_CONCURRENCY} ==="
"${VLLM_BIN}" bench serve \
    --backend openai-chat --base-url "${BASE_URL}" --endpoint /v1/chat/completions \
    --model "${SERVED_NAME}" --tokenizer "${MODEL_PATH}" --trust-remote-code \
    --dataset-name sharegpt --dataset-path "${DATASET_PATH}" \
    --num-prompts "${NUM_PROMPTS}" --max-concurrency "${MAX_CONCURRENCY}" \
    --request-rate "${REQUEST_RATE}" --seed "${SEED}" \
    --save-result --result-dir "${LOG_DIR}" --result-filename "${LABEL}.json" \
    2>&1 | tee "${LOG_DIR}/${LABEL}.log"
echo "Done. JSON: ${LOG_DIR}/${LABEL}.json"
