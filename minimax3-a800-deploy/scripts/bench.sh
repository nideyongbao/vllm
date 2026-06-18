#!/bin/bash
# vLLM bench serve load test against a running MiniMax-M3 deployment. Defaults to
# the self-contained `random` dataset (no external file); set DATASET_PATH +
# DATASET_NAME=sharegpt to use ShareGPT. All paths overridable, no absolutes.
#
#   MODEL_PATH=/path/to/minimax3-tiny VLLM_PORT=12351 \
#     NUM_PROMPTS=128 MAX_CONCURRENCY=32 bash scripts/bench.sh
set -euo pipefail
: "${VLLM_HOST:=127.0.0.1}"
: "${VLLM_PORT:=12351}"
: "${SERVED_NAME:=minimax3}"
: "${MODEL_PATH:?need MODEL_PATH (tokenizer dir, e.g. ../minimax3-tiny)}"
: "${DATASET_NAME:=random}"
: "${RANDOM_INPUT_LEN:=256}"
: "${RANDOM_OUTPUT_LEN:=64}"
: "${NUM_PROMPTS:=128}"
: "${MAX_CONCURRENCY:=32}"
: "${SEED:=42}"
: "${VLLM_BIN:=vllm}"

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export no_proxy="*" NO_PROXY="*"
BASE_URL="http://${VLLM_HOST}:${VLLM_PORT}"
curl -fsS --noproxy '*' "${BASE_URL}/v1/models" >/dev/null 2>&1 || { echo "ERROR: endpoint unreachable ${BASE_URL}"; exit 1; }

DS_ARGS=(--dataset-name "${DATASET_NAME}")
if [ "${DATASET_NAME}" = "random" ]; then
    DS_ARGS+=(--random-input-len "${RANDOM_INPUT_LEN}" --random-output-len "${RANDOM_OUTPUT_LEN}")
else
    : "${DATASET_PATH:?need DATASET_PATH for DATASET_NAME=${DATASET_NAME}}"
    DS_ARGS+=(--dataset-path "${DATASET_PATH}")
fi

echo "=== bench: ${SERVED_NAME} @ ${BASE_URL} | ds=${DATASET_NAME} p=${NUM_PROMPTS} c=${MAX_CONCURRENCY} ==="
"${VLLM_BIN}" bench serve \
    --backend openai --base-url "${BASE_URL}" --endpoint /v1/completions \
    --model "${SERVED_NAME}" --tokenizer "${MODEL_PATH}" --trust-remote-code \
    "${DS_ARGS[@]}" \
    --num-prompts "${NUM_PROMPTS}" --max-concurrency "${MAX_CONCURRENCY}" --seed "${SEED}"
