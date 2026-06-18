# GLM-5.2 on A800-SXM (SM80) — patched vLLM 0.23.0

把 **vLLM PR #38476**（A800/SM80 的稀疏 MLA Triton 兜底后端，未合入发布分支）移植到
**vLLM 0.23.0**（已有 GLM-5.2 IndexShare 支持），再补一处 **方案B**（DSA indexer 只在 "full"
层构建），让 GLM-5.2（`GlmMoeDsaForCausalLM`：MLA + DSA + IndexShare + MoE + MTP）能在
A800 上部署。

本分支基于 `v0.23.0` tag。引擎/内核补丁已打进 `vllm/` 源码树 —— **`git diff v0.23.0 -- vllm/`
即补丁本身**。本目录是镜像构建 + tiny 模型 + 复现脚本（全部相对路径，无机器绝对路径）。

## 为什么需要补丁

| 能力 | 在哪 |
| --- | --- |
| GLM-5.2 IndexShare（`indexer_types` / `index_skip_topk_offset`） | ✅ vLLM 0.23.0 已有 |
| A800/SM80 稀疏 MLA 后端 `TRITON_MLA_SPARSE` | ❌ 只在 haosdent #38476（老 vLLM 0.1.dev1）；stock 0.23.0 稀疏 MLA 全是 Hopper/Blackwell |
| 读官方 full-only indexer 布局（BF16 未量化） | ❌ 0.23.0 每层都建 indexer → BF16 报 `indexer.k_norm not initialized` |

两块能力不在同一 build → 本分支把 #38476 移植到 0.23.0 + 补方案B。

## 补丁内容（`vllm/` 源码树，= `git diff v0.23.0 -- vllm/`）

**新增 3 文件**（从 #38476 抽取，复用 0.23.0 已有的 `XPUMLASparseImpl`，ABI 匹配）：
- `vllm/v1/attention/ops/mqa_logits_triton.py` — indexer FP8 logits 的 Triton 兜底（FP8→bf16 解码 + tl.dot）
- `vllm/v1/attention/ops/triton_mla_sparse_kernel.py` — split-KV 稀疏 MLA 解码内核
- `vllm/v1/attention/backends/mla/triton_mla_sparse.py` — `TritonMLASparseBackend`

**改动 5 文件**：
- `vllm/v1/attention/backends/registry.py` — 注册 `TRITON_MLA_SPARSE` 枚举
- `vllm/platforms/cuda.py` — SM80/90 分支在 `FLASHMLA_SPARSE` 后加 `TRITON_MLA_SPARSE`（SM80 回退）
- `vllm/model_executor/layers/sparse_attn_indexer.py` — DeepGEMM 调用按 `is_deep_gemm_supported()` 门控，SM80 走 `fp8_mqa_logits_triton`
- `vllm/v1/attention/backends/mla/indexer.py` — `has_deep_gemm()` → `is_deep_gemm_supported()`（否则推理期 DeepGEMM C++ 报 "Unsupported architecture"）
- `vllm/model_executor/models/deepseek_v2.py` — **方案B**：先算 `_skip_topk`，真 Indexer 只在 "full" 层建；"shared" 层用无参数 `_SharedIndexerStub`（无 k_norm → 官方 full-only 布局 BF16/FP8 都可读）

## 复现

### 1) 得到「已打补丁的 vLLM 0.23.0 运行时」

**A. 已装 vllm 0.23.0（cu128）就地打补丁**：
```bash
bash apply_to_installed_vllm.sh <site-packages>/vllm   # 拷 8 个补丁文件
```

**B. Docker 镜像（A800 推荐）**：
```bash
PYBIN=/path/to/venv/bin/python bash prepare_image_context.sh   # 组装 ./vllm-patched-pkg(已忽略不入库)
sudo docker build -t vllm-glm52-a800:0.23.0-p38476-haos .
```
基底 `haosdent/vllm-nightly:fix-38006-6` 提供 cu12 运行库（libcudart.so.12）+ torch 2.11.0，本机
12.7 驱动原生跑。（用 cu130 的官方镜像做基底会 `libcudart.so.12 not found`。）

### 2) 生成 tiny 测试模型权重（仓库只提交 config+tokenizer，weights 现场重建）
```bash
python scripts/build_glm52_tiny.py     # transformers glm_moe_dsa from_config, seed=42, 确定性
```
→ 在 `glm5.2-tiny/` 生成 `model.safetensors`（full-only 布局：indexer 只在层 0,1,2,6）。
> `model.safetensors` 是随机权重(176MB)、可确定性重建，故 `.gitignore` 不入库（避开 GitHub 100MB 限制）。

### 3) 部署 + 验证
```bash
bash scripts/run_glm52.sh                                    # 默认跑 ../glm5.2-tiny
curl -s --noproxy '*' http://127.0.0.1:12350/v1/models
MODEL_PATH=$PWD/glm5.2-tiny DATASET_PATH=/path/to/ShareGPT_V3_unfiltered_cleaned_split.json \
  VLLM_PORT=12350 NUM_PROMPTS=128 MAX_CONCURRENCY=32 bash scripts/bench.sh
```
预期：`Resolved architecture: GlmMoeDsaForCausalLM` → `Using TRITON_MLA_SPARSE` → 加载无
"not initialized" → smoke/bench 0 失败。

> A800 上 **KV 必须 bf16** —— `TRITON_MLA_SPARSE` 不支持 fp8 KV，**不要**传 `--kv-cache-dtype fp8`。

## 上真模型 GLM-5.2-FP8/BF16
- 权重：官方 **FP8**(block-fp8) 直接可读；**BF16** 经方案B 也可读（无需 flag）。
- KV bf16；TP=8 + `--enable-expert-parallel`；`--speculative-config '{"method":"mtp","num_speculative_tokens":1}'`；
  `--tool-call-parser glm47 --reasoning-parser glm45`；`--max-model-len` 按显存收敛。
- 示例：`MODEL_PATH=/path/to/GLM-5.2-FP8 TP=8 GPU_DEVICE=0,1,2,3,4,5,6,7 EXTRA='--enable-expert-parallel ...' bash scripts/run_glm52.sh`

## 目录
```
glm5.2-a800-deploy/
├── README.md
├── Dockerfile                  # FROM haosdent + COPY 已打补丁的 built 包
├── prepare_image_context.sh    # 组装 ./vllm-patched-pkg (PYBIN 指定已装 vllm)
├── apply_to_installed_vllm.sh  # 把 8 个补丁文件应用到已装 vllm 0.23.0
├── scripts/
│   ├── build_glm52_tiny.py     # 确定性重建 glm5.2-tiny 权重 (seed=42, full-only)
│   ├── run_glm52.sh            # 起镜像服务
│   └── bench.sh                # vllm bench serve 压测
└── glm5.2-tiny/                # config + tokenizer (model.safetensors 由脚本重建, 不入库)
```
