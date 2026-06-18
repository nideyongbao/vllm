# Patched vLLM 0.23.0 (#38476 SM80 sparse-MLA Triton port + 方案B) for GLM-5.2 on A800/SM80
#
# 基底用 haosdent/vllm-nightly:fix-38006-6 —— 它带 torch 2.11.0 + libcudart.so.12(cu12 运行库),
# 与 vllm 0.23.0(cu128 编译的 _C.so) ABI/运行库兼容, 本机 12.7 驱动可原生运行。
# (用 cu130 的官方镜像做基底会 `libcudart.so.12 not found` 导致 vllm._C 加载失败。)
#
# 构建上下文需先准备好【已打补丁的 vllm 0.23.0 built 包】到 ./vllm-patched-pkg/:
#   bash prepare_image_context.sh
# 然后: sudo docker build -t vllm-glm52-a800:0.23.0-p38476-haos .
FROM haosdent/vllm-nightly:fix-38006-6
RUN rm -rf /root/vllm/vllm
COPY vllm-patched-pkg /root/vllm/vllm
