#!/usr/bin/env python3
"""确定性重建 glm5.2-tiny 的随机权重(model.safetensors), 复现时运行即可。

- transformers `glm_moe_dsa` from_config 随机初始化(torch seed=42, 完全确定性)
- 输出到本脚本同级的 ../glm5.2-tiny/(已含 config.json + tokenizer), 不依赖任何绝对路径
- 直接造出 full-only indexer 布局(= 真 GLM-5.2 + 方案B): indexer 权重只在 "full" 层,
  "shared" 层(indexer_types=="shared")的 indexer 权重剥掉

config 要点(避免坑): GlmMoeDsaConfig 的 attribute_map 把 head_dim 别名成 qk_rope_head_dim,
所以**别传 head_dim/qk_head_dim**(qk_head_dim 由 qk_nope+qk_rope 自动算), 否则 head_size
会变成 512+192=704 != TRITON_MLA_SPARSE 内核要的 576(=512+64)。
"""
import os
import re

import torch
from transformers import AutoModelForCausalLM
from transformers.models.glm_moe_dsa.configuration_glm_moe_dsa import GlmMoeDsaConfig
from safetensors.torch import load_file, save_file

OUT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "glm5.2-tiny"))

NL = 7  # 3 dense + 4 sparse (含 sparse full + shared)
cfg = dict(
    architectures=["GlmMoeDsaForCausalLM"], model_type="glm_moe_dsa",
    hidden_size=256, intermediate_size=512, moe_intermediate_size=64,
    num_hidden_layers=NL, num_attention_heads=4, num_key_value_heads=4,
    n_routed_experts=8, num_experts_per_tok=4, n_shared_experts=1,
    q_lora_rank=64, index_n_heads=4, max_position_embeddings=8192,
    # 保留 MLA / indexer 每头维度 (别传 head_dim / qk_head_dim!)
    kv_lora_rank=512, qk_nope_head_dim=192, qk_rope_head_dim=64,
    v_head_dim=256, index_head_dim=128, index_topk=2048,
    # IndexShare 结构
    first_k_dense_replace=3,
    mlp_layer_types=(["dense"] * 3 + ["sparse"] * (NL - 3)),
    indexer_types=(["full"] * 3 + ["shared", "shared", "shared", "full"])[:NL],
    index_topk_freq=4, index_skip_topk_offset=3, index_topk_pattern=None,
    index_share_for_mtp_iteration=True,
    indexer_rope_interleave=True, rope_interleave=True, num_nextn_predict_layers=1,
    scoring_func="sigmoid", topk_method="noaux_tc", routed_scaling_factor=2.5,
    norm_topk_prob=True, n_group=1, topk_group=1, hidden_act="silu",
    rms_norm_eps=1e-5, attention_bias=False, attention_dropout=0.0,
    rope_parameters={"rope_theta": 8000000, "rope_type": "default"},
    vocab_size=154880, bos_token_id=0,
    eos_token_id=[154820, 154827, 154829], pad_token_id=154820,
    tie_word_embeddings=False, dtype="bfloat16",
)
config = GlmMoeDsaConfig(**cfg)
print(f"[config] layers={config.num_hidden_layers} hidden={config.hidden_size} "
      f"head_size(kv_lora+rope)={config.kv_lora_rank + config.qk_rope_head_dim} "
      f"indexer_types={config.indexer_types}")

torch.manual_seed(42)
model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)
os.makedirs(OUT, exist_ok=True)
model.save_pretrained(OUT, safe_serialization=True)  # 写 config.json + model.safetensors
print(f"[saved] {OUT}  params={sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

# 剥成 full-only: 删掉 indexer_types=="shared" 层的 self_attn.indexer.* 权重
shared = {i for i, t in enumerate(config.indexer_types) if t == "shared"}
st = os.path.join(OUT, "model.safetensors")
sd = load_file(st)
kept = {k: v for k, v in sd.items()
        if not ((m := re.search(r"layers\.(\d+)\.self_attn\.indexer\.", k))
                and int(m.group(1)) in shared)}
save_file(kept, st, metadata={"format": "pt"})
idx_layers = sorted({int(m.group(1)) for k in kept
                     if (m := re.search(r"layers\.(\d+)\.self_attn\.indexer\.", k))})
print(f"[full-only] removed {len(sd) - len(kept)} shared-layer indexer tensors; "
      f"indexer now only on layers {idx_layers}")
