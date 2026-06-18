#!/usr/bin/env python3
"""Deterministically (re)build the tiny MiniMax-M3 *text core* checkpoint.

MiniMax-M3 ships no HuggingFace ``modeling_*`` class (only a config + processor);
vLLM provides the model. So we can't go through ``transformers.from_config``.
Instead this emits, by hand, exactly the checkpoint weight names + shapes that
vLLM's ``MiniMaxM3SparseForCausalLM.load_weights`` consumes: q/k/v/index_q/
index_k_proj, per-head Gemma qk/index norms, dense MLP gate/up/down, MoE gate +
e_score_correction_bias + experts w1/w2/w3 + shared experts, layernorms, and
embed/norm/lm_head. Random bf16 weights, fixed seed -> bit-reproducible.

Layout mirrors the real model: leading dense layers (no indexer), then sparse
MoE layers (with the lightning-indexer index_* projections). head_dim == 128 and
sparse_index_dim == 128 (required by the M3 sparse Triton backend); KV / sparse
block size == 128.

Only config.json + tokenizer are committed to git; this regenerates the weights
(model.safetensors, ~226 MB, .gitignored) into the same ``minimax3-tiny/`` dir.
Usage:  python scripts/build_minimax3_tiny.py            # -> ../minimax3-tiny
"""

import argparse
import json
import os
import shutil

import torch
from safetensors.torch import save_file

SEED = 42

# --- tiny dimensions (text core) ---
VOCAB = 200064          # match the committed tokenizer so token ids are in range
HIDDEN = 256
N_HEADS = 8             # q heads
N_KV = 2                # kv heads (== sparse_num_index_heads)
HEAD_DIM = 128          # REQUIRED == sparse_index_dim by the M3 sparse backend
N_LAYERS = 6            # layers 0,1,2 dense; 3,4,5 sparse MoE
N_DENSE = 3
MOE_INTERMEDIATE = 256
DENSE_INTERMEDIATE = 512
N_EXPERTS = 8
N_EXPERTS_PER_TOK = 2
N_SHARED = 1
SHARED_INTERMEDIATE = MOE_INTERMEDIATE * N_SHARED
IDX_DIM = 128           # sparse_index_dim (== HEAD_DIM)
N_IDX_HEADS = N_KV      # sparse_num_index_heads (== num_key_value_heads)
TOPK_BLOCKS = 4
BLOCK_SIZE = 128
MAX_POS = 4096
ROPE_THETA = 5000000.0
ROTARY_DIM = 64
PARTIAL_ROTARY = 0.5
RMS_EPS = 1e-6
DTYPE = torch.bfloat16

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.normpath(os.path.join(HERE, "..", "minimax3-tiny"))

TOKENIZER_FILES = [
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "vocab.json", "merges.txt", "added_tokens.json", "chat_template.jinja",
    "generation_config.json",
]


def _r(*shape, scale=0.02, gen=None):
    return (torch.randn(*shape, generator=gen) * scale).to(DTYPE)


def build_state_dict():
    gen = torch.Generator().manual_seed(SEED)
    sd: dict[str, torch.Tensor] = {}
    h = HEAD_DIM
    sd["model.embed_tokens.weight"] = _r(VOCAB, HIDDEN, gen=gen)
    sd["model.norm.weight"] = _r(HIDDEN, gen=gen)
    sd["lm_head.weight"] = _r(VOCAB, HIDDEN, gen=gen)
    for L in range(N_LAYERS):
        p = f"model.layers.{L}"
        is_moe = L >= N_DENSE
        sd[f"{p}.self_attn.q_proj.weight"] = _r(N_HEADS * h, HIDDEN, gen=gen)
        sd[f"{p}.self_attn.k_proj.weight"] = _r(N_KV * h, HIDDEN, gen=gen)
        sd[f"{p}.self_attn.v_proj.weight"] = _r(N_KV * h, HIDDEN, gen=gen)
        sd[f"{p}.self_attn.q_norm.weight"] = _r(h, gen=gen)
        sd[f"{p}.self_attn.k_norm.weight"] = _r(h, gen=gen)
        sd[f"{p}.self_attn.o_proj.weight"] = _r(HIDDEN, N_HEADS * h, gen=gen)
        if is_moe:
            sd[f"{p}.self_attn.index_q_proj.weight"] = _r(N_IDX_HEADS * IDX_DIM, HIDDEN, gen=gen)
            sd[f"{p}.self_attn.index_k_proj.weight"] = _r(IDX_DIM, HIDDEN, gen=gen)
            sd[f"{p}.self_attn.index_q_norm.weight"] = _r(IDX_DIM, gen=gen)
            sd[f"{p}.self_attn.index_k_norm.weight"] = _r(IDX_DIM, gen=gen)
        sd[f"{p}.input_layernorm.weight"] = _r(HIDDEN, gen=gen)
        sd[f"{p}.post_attention_layernorm.weight"] = _r(HIDDEN, gen=gen)
        if not is_moe:
            sd[f"{p}.mlp.gate_proj.weight"] = _r(DENSE_INTERMEDIATE, HIDDEN, gen=gen)
            sd[f"{p}.mlp.up_proj.weight"] = _r(DENSE_INTERMEDIATE, HIDDEN, gen=gen)
            sd[f"{p}.mlp.down_proj.weight"] = _r(HIDDEN, DENSE_INTERMEDIATE, gen=gen)
        else:
            m = f"{p}.block_sparse_moe"
            sd[f"{m}.gate.weight"] = _r(N_EXPERTS, HIDDEN, gen=gen)
            sd[f"{m}.e_score_correction_bias"] = _r(N_EXPERTS, gen=gen).float()
            for e in range(N_EXPERTS):
                sd[f"{m}.experts.{e}.w1.weight"] = _r(MOE_INTERMEDIATE, HIDDEN, gen=gen)  # gate
                sd[f"{m}.experts.{e}.w2.weight"] = _r(HIDDEN, MOE_INTERMEDIATE, gen=gen)  # down
                sd[f"{m}.experts.{e}.w3.weight"] = _r(MOE_INTERMEDIATE, HIDDEN, gen=gen)  # up
            sd[f"{m}.shared_experts.gate_proj.weight"] = _r(SHARED_INTERMEDIATE, HIDDEN, gen=gen)
            sd[f"{m}.shared_experts.up_proj.weight"] = _r(SHARED_INTERMEDIATE, HIDDEN, gen=gen)
            sd[f"{m}.shared_experts.down_proj.weight"] = _r(HIDDEN, SHARED_INTERMEDIATE, gen=gen)
    return sd


def build_config():
    freq = [0] * N_DENSE + [1] * (N_LAYERS - N_DENSE)
    return {
        "architectures": ["MiniMaxM3SparseForCausalLM"],
        "model_type": "minimax_m3_text",
        "torch_dtype": "bfloat16",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": MOE_INTERMEDIATE,
        "dense_intermediate_size": DENSE_INTERMEDIATE,
        "shared_intermediate_size": SHARED_INTERMEDIATE,
        "num_hidden_layers": N_LAYERS,
        "num_attention_heads": N_HEADS,
        "num_key_value_heads": N_KV,
        "head_dim": HEAD_DIM,
        "max_position_embeddings": MAX_POS,
        "rms_norm_eps": RMS_EPS,
        "use_gemma_norm": True,
        "attention_output_gate": False,
        "rope_theta": ROPE_THETA,
        "rotary_dim": ROTARY_DIM,
        "partial_rotary_factor": PARTIAL_ROTARY,
        "hidden_act": "swigluoai",
        "swiglu_alpha": 1.702,
        "swiglu_beta": 1.0,
        "swiglu_limit": 7.0,
        "use_qk_norm": True,
        "qk_norm_type": "per_head",
        "num_local_experts": N_EXPERTS,
        "num_experts_per_tok": N_EXPERTS_PER_TOK,
        "n_shared_experts": N_SHARED,
        "scoring_func": "sigmoid",
        "use_routing_bias": True,
        "routed_scaling_factor": 2.0,
        "num_mtp_modules": 0,
        "moe_layer_freq": freq,
        "tie_word_embeddings": False,
        "sparse_attention_config": {
            "use_sparse_attention": True,
            "sparse_index_dim": IDX_DIM,
            "sparse_num_index_heads": N_IDX_HEADS,
            "sparse_topk_blocks": TOPK_BLOCKS,
            "sparse_block_size": BLOCK_SIZE,
            "sparse_disable_index_value": freq,
            "sparse_score_type": "max",
            "sparse_init_block": 0,
            "sparse_local_block": 1,
            "sparse_attention_freq": freq,
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--ref", default=None,
                    help="optional real-model dir to copy tokenizer from if missing")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    sd = build_state_dict()
    save_file(sd, os.path.join(args.out, "model.safetensors"), metadata={"format": "pt"})
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(build_config(), f, indent=2)

    # The tokenizer is committed alongside this dir; only fetch from --ref if a
    # file is missing (e.g. a fresh checkout that did not include them).
    if args.ref:
        for fn in TOKENIZER_FILES:
            dst = os.path.join(args.out, fn)
            src = os.path.join(args.ref, fn)
            if not os.path.exists(dst) and os.path.exists(src):
                shutil.copy(src, dst)

    n = sum(v.numel() for v in sd.values())
    sz = os.path.getsize(os.path.join(args.out, "model.safetensors"))
    print(f"[done] {args.out}")
    print(f"  tensors={len(sd)}  params={n/1e6:.1f}M  size={sz/1e6:.0f}MB  "
          f"layers={N_LAYERS}(dense 0..{N_DENSE-1}, sparse MoE {N_DENSE}..{N_LAYERS-1})")


if __name__ == "__main__":
    main()
