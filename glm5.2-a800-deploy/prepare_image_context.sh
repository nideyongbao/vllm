#!/bin/bash
# 准备 docker build 上下文: 把【已安装的 vllm 0.23.0 built 包(含 _C.so)】拷到 ./vllm-patched-pkg,
# 再覆盖本仓库的 8 个补丁文件 -> 得到"已打补丁的 built 包"供 Dockerfile COPY。
# 需要一个已 `pip install vllm==0.23.0` (cu128) 的 python, 用 PYBIN 指定; 无机器绝对路径默认。
#   PYBIN=/path/to/venv/bin/python bash prepare_image_context.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PYBIN="${PYBIN:-python}"
SRCPKG="$("$PYBIN" -c 'import vllm, os; print(os.path.dirname(vllm.__file__))')"
echo "源 vllm built 包: $SRCPKG (版本 $("$PYBIN" -c 'import vllm; print(vllm.__version__)'), 应为 0.23.0)"
rm -rf "$HERE/vllm-patched-pkg"
cp -r "$SRCPKG" "$HERE/vllm-patched-pkg"
bash "$HERE/apply_to_installed_vllm.sh" "$HERE/vllm-patched-pkg"
echo "[done] ./vllm-patched-pkg 就绪 -> sudo docker build -t vllm-glm52-a800:0.23.0-p38476-haos ."
echo "(vllm-patched-pkg/ 已 .gitignore, 不入库)"
