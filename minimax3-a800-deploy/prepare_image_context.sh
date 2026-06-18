#!/bin/bash
# Prepare the docker build context: copy an *installed, built* vLLM 0.23.0
# package (with _C.so) into ./vllm-patched-pkg, then overlay this branch's
# MiniMax-M3 patch -> a "patched built package" for the Dockerfile to COPY.
# Needs a python with `pip install vllm==0.23.0` (cu128); point at it with PYBIN.
# No machine-absolute paths are hard-coded.
#   PYBIN=/path/to/venv/bin/python bash prepare_image_context.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PYBIN="${PYBIN:-python}"
SRCPKG="$("$PYBIN" -c 'import vllm, os; print(os.path.dirname(vllm.__file__))')"
echo "source vllm built pkg: $SRCPKG (version $("$PYBIN" -c 'import vllm; print(vllm.__version__)'), expect 0.23.0)"
rm -rf "$HERE/vllm-patched-pkg"
cp -r "$SRCPKG" "$HERE/vllm-patched-pkg"
bash "$HERE/apply_to_installed_vllm.sh" "$HERE/vllm-patched-pkg"
echo "[done] ./vllm-patched-pkg ready -> sudo docker build -t vllm-minimax3-a800:0.23.0-haos ."
echo "(vllm-patched-pkg/ is .gitignored, not committed)"
