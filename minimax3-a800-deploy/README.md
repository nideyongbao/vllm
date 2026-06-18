# MiniMax-M3 on A800-SXM (SM80) — patched vLLM 0.23.0

Backport the **official vLLM MiniMax-M3 implementation** (from vLLM `main`, not in
any release branch) onto **vLLM 0.23.0**, and replace the two NVIDIA-only fused
kernels it depends on with portable SM80 fallbacks, so MiniMax-M3
(`MiniMaxM3SparseForCausalLM`: GQA + lightning-indexer **block-sparse attention** +
sigmoid-routed **MoE** + MTP) runs on A800.

This branch is based on the `v0.23.0` tag. The engine/model patch is applied
straight into the `vllm/` source tree — **`git diff v0.23.0 -- vllm/` is the patch
itself**. This directory holds the image build + a tiny model + repro scripts (all
relative paths, no machine-absolute paths).

## Why a patch is needed

| Capability | Where |
| --- | --- |
| MiniMax-M3 model (`vllm/models/minimax_m3/`, registry, config, processor) | ❌ only on vLLM `main`; **absent** from 0.23.0 |
| A800/SM80 **block-sparse attend + lightning indexer** | ✅ already **pure Triton** upstream (`common/ops/sparse_attn.py`, `index_topk.py`) — runs on Ampere, picked automatically off `current_platform` (MSA/`fmha_sm100` is Blackwell-only) |
| `fused_minimax_m3_qknorm_rope_kv_insert` (per-head Gemma QK-norm + partial RoPE + paged KV/index scatter, **one CUDA op**) | ❌ compiled custom op, not in the prebuilt image |
| `fused_allreduce_gemma_rms_norm`, flashinfer `gemma_rmsnorm` | ❌ not in the 0.23.0 base / image |
| MoE `swigluoai_uninterleave` activation (packed-w13 SwiGLU-OAI) | ❌ only `swigluoai` (interleaved) in 0.23.0 |

The model lives upstream but not in 0.23.0; the sparse compute is already
Triton-portable; only the **glue fused kernels** + the **packed SwiGLU-OAI** needed
backporting/fallbacks. This is the SM80 analogue of the GLM-5.2 line (PR #38476):
replace Hopper/compiled fused kernels with portable unfused ops.

## What the patch contains (`git diff v0.23.0 -- vllm/`)

**New** — the official M3 package, ported verbatim (vision/MTP kept but the VL
wrapper is import-optional on 0.23.0):
- `vllm/models/minimax_m3/**` — `common/{indexer,sparse_attention}.py`,
  `common/ops/{sparse_attn,index_topk}.py` (Triton), `nvidia/{model,mtp,sparse_attention_msa}.py`,
  plus **`common/sm80_compat.py`** (the new SM80 fallbacks).
- `vllm/transformers_utils/configs/minimax_m3.py`, `.../processors/minimax_m3.py`,
  `vllm/model_executor/warmup/minimax_m3_msa_warmup.py`.

**Edited** — shared infra reconciled to 0.23.0:
- `model_executor/layers/activation.py` — `SiluAndMulWithClamp` gains `alpha`/`beta`
  (SwiGLU-OAI), with a native fallback when the 5-arg `_C` op is absent.
- `model_executor/layers/fused_moe/activation.py` — add `SWIGLUOAI_UNINTERLEAVE`
  (packed-w13) with a native torch branch (no `_C` ABI dependency).
- `model_executor/layers/fused_moe/experts/triton_moe.py` — accept
  `SWIGLUOAI_UNINTERLEAVE` in the Triton experts.
- `model_executor/layers/linear.py` — add `MinimaxM3QKVParallelLinearWithIndexer`
  (fused `[q|k|v|index_q|index_k]`).
- `model_executor/models/registry.py` — register `MiniMaxM3SparseForCausalLM`,
  `...ForConditionalGeneration`, `MiniMaxM3MTP`.
- `transformers_utils/config.py` + `configs/__init__.py` — register the M3 configs
  (`minimax_m3_text` / `minimax_m3_vl` / `minimax_m3_mtp`).

**The two A800 fallbacks** (`common/sm80_compat.py`, wired into `nvidia/model.py`):
1. `fused_minimax_m3_qknorm_rope_kv_insert` → unfused per-head Gemma QK-norm +
   partial NeoX RoPE (via vLLM's own `RotaryEmbedding`) + a torch scatter into the
   paged main K/V cache and the indexer side cache. bf16 KV only.
2. `fused_allreduce_gemma_rms_norm` → TP all-reduce (no-op at TP=1) + Gemma
   add-RMSNorm; flashinfer `gemma_rmsnorm` → a pure-torch equivalent.

## Reproduce

### 1) Patched vLLM 0.23.0 runtime
**A. In-place on an installed vllm 0.23.0 (cu128):**
```bash
bash apply_to_installed_vllm.sh <site-packages>/vllm
```
**B. Docker image (A800):**
```bash
PYBIN=/path/to/venv/bin/python bash prepare_image_context.sh   # assemble ./vllm-patched-pkg (gitignored)
sudo docker build -t vllm-minimax3-a800:0.23.0-haos .
```
Base `haosdent/vllm-nightly:fix-38006-6` provides cu12 runtime (libcudart.so.12) +
torch 2.11 + a built vLLM 0.23.0 (`_C.so`). The M3 patch adds **no** compiled ops,
so the base `_C.so` is reused unchanged.

### 2) Regenerate the tiny test weights (repo commits config+tokenizer only)
```bash
python scripts/build_minimax3_tiny.py     # deterministic (seed=42)
```
→ writes `minimax3-tiny/model.safetensors` (~226 MB, full-only layout: dense layers
0–2, sparse MoE layers 3–5 with the indexer). `.gitignore`d (regenerable, avoids the
GitHub 100 MB limit).

### 3) Deploy + validate
```bash
bash scripts/run_minimax3.sh                                   # tiny on GPU 0
curl -s --noproxy '*' http://127.0.0.1:12351/v1/models
MODEL_PATH=$PWD/minimax3-tiny VLLM_PORT=12351 NUM_PROMPTS=128 MAX_CONCURRENCY=32 \
  bash scripts/bench.sh
```
Expected: `Resolved architecture: MiniMaxM3SparseForCausalLM` →
`MiniMax M3 sparse attention selected Triton` → `Using TRITON Unquantized MoE backend`
→ clean load (no "not initialized") → bench `Failed requests: 0`.

> A800 needs **`--block-size 128`** (page size == sparse block size), **`--enforce-eager`**,
> and **bf16 KV** — do **not** pass `--kv-cache-dtype fp8`.

## On the real MiniMax-M3
- Deploy the **text core** (`MiniMaxM3SparseForCausalLM`); the VL/vision wrapper is
  out of scope on 0.23.0 (its multimodal deps are import-optional → falls back to
  text core). FP8 (block-fp8) and BF16 checkpoints both load.
- `TP=8 --enable-expert-parallel`; KV bf16; `--block-size 128 --enforce-eager`;
  `--max-model-len` per VRAM. MTP (`num_mtp_modules`) is config-gated and skipped by
  the main loader.

## Layout
```
minimax3-a800-deploy/
├── README.md
├── Dockerfile                  # FROM haosdent + COPY patched built pkg
├── prepare_image_context.sh    # assemble ./vllm-patched-pkg (PYBIN -> installed vllm)
├── apply_to_installed_vllm.sh  # apply the M3 patch to an installed vllm 0.23.0
├── scripts/
│   ├── build_minimax3_tiny.py  # deterministic tiny weights (seed=42)
│   ├── run_minimax3.sh         # start the image
│   └── bench.sh                # vllm bench serve load test
└── minimax3-tiny/              # config + tokenizer (model.safetensors regenerated, not committed)
```
