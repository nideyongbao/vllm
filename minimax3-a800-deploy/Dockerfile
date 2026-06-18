# MiniMax-M3 on A800-SXM (SM80) — patched vLLM 0.23.0.
#
# Base provides the cu12 runtime (libcudart.so.12) + torch 2.11 + a built vLLM
# 0.23.0 (with _C.so) that runs natively on the host's 12.7 driver. We overlay
# the MiniMax-M3 patch as a "patched built package" assembled by
# prepare_image_context.sh (the M3 patch adds no compiled ops, so the base
# _C.so is reused unchanged).
#
#   PYBIN=/path/to/venv/bin/python bash prepare_image_context.sh
#   sudo docker build -t vllm-minimax3-a800:0.23.0-haos .
FROM haosdent/vllm-nightly:fix-38006-6

# Overlay the patched, already-built vLLM 0.23.0 package (incl. _C.so).
COPY vllm-patched-pkg /root/vllm/vllm

# `docker run <img> /model --args...` -> `vllm serve /model --args...`
ENTRYPOINT ["vllm", "serve"]
