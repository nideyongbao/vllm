# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM80 (A800/A100) portable fallbacks for MiniMax-M3.

The upstream NVIDIA M3 path depends on two pieces that are NOT present in a
plain vLLM 0.23.0 build / prebuilt image:

  * ``flashinfer.norm.gemma_rmsnorm`` / ``gemma_fused_add_rmsnorm`` -- the Gemma
    RMSNorm kernels behind ``MiniMAXGemmaRMSNorm``.
  * the compiled custom ops ``torch.ops._C.fused_minimax_m3_qknorm_rope_kv_insert``
    (per-head Gemma QK-norm + partial NeoX RoPE + paged KV/index-cache scatter,
    fused) and ``fused_allreduce_gemma_rms_norm`` (TP all-reduce fused with the
    Gemma add-RMSNorm). Neither is built into the A800 backport image.

This module reimplements all of them in pure torch, reusing vLLM's own
``RotaryEmbedding`` for the (partial, NeoX-style) RoPE so the rotation is bit
-for-bit the engine's. These are the SM80 analogue of the PR #38476 Triton
fallbacks used for GLM-5.2: replace a Hopper/compiled fused kernel with portable
unfused ops. The block-sparse attend + lightning indexer themselves are already
pure Triton upstream (``common/ops/sparse_attn.py`` + ``index_topk.py``), so they
run on Ampere unchanged -- only these glue kernels needed a fallback.

bf16 KV only (matching the A800 GLM-5.2 line): the index/main caches are stored
in their native dtype; fp8 KV is rejected.
"""

import torch


def gemma_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Gemma-style RMSNorm over the last dim: ``normed * (1 + weight)`` (fp32)."""
    orig_dtype = x.dtype
    xf = x.float()
    var = xf.pow(2).mean(-1, keepdim=True)
    xf = xf * torch.rsqrt(var + eps)
    out = xf * (1.0 + weight.float())
    return out.to(orig_dtype)


def gemma_add_rmsnorm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused add + Gemma RMSNorm. Returns ``(normed, new_residual)`` where
    ``new_residual = x + residual`` (matches flashinfer gemma_fused_add_rmsnorm)."""
    new_residual = x + residual
    return gemma_rmsnorm(new_residual, weight, eps), new_residual


def fused_allreduce_gemma_rms_norm(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    norm,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fallback for ``fused_allreduce_gemma_rms_norm``: the preceding projection
    runs with ``reduce_results=False``, so complete its TP all-reduce here, then
    apply the Gemma add-RMSNorm. For TP=1 the all-reduce is a no-op."""
    from vllm.distributed import (
        get_tensor_model_parallel_world_size,
        tensor_model_parallel_all_reduce,
    )

    if get_tensor_model_parallel_world_size() > 1:
        hidden_states = tensor_model_parallel_all_reduce(hidden_states)
    return norm(hidden_states, residual)


def _per_head_gemma_norm(
    x: torch.Tensor, weight: torch.Tensor, num_heads: int, head_dim: int, eps: float
) -> torch.Tensor:
    """Per-head Gemma RMSNorm: reshape ``[T, num_heads*head_dim]`` -> per-head,
    normalize over ``head_dim``, return the flattened ``[T, num_heads*head_dim]``."""
    t = x.shape[0]
    xh = x.view(t, num_heads, head_dim)
    xh = gemma_rmsnorm(xh, weight, eps)
    return xh.view(t, num_heads * head_dim)


def qknorm_rope_dense(
    qkv: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    rotary_emb,
    positions: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dense-layer fallback: per-head Gemma QK-norm + partial NeoX RoPE on q/k.

    Returns contiguous ``(q, k, v)`` ready for the standard ``Attention`` layer
    (which performs its own KV-cache write). Mirrors the 10-arg form of
    ``fused_minimax_m3_qknorm_rope_kv_insert`` (no cache scatter)."""
    q_size = num_heads * head_dim
    kv_size = num_kv_heads * head_dim
    q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)
    q = _per_head_gemma_norm(q, q_norm_weight, num_heads, head_dim, eps)
    k = _per_head_gemma_norm(k, k_norm_weight, num_kv_heads, head_dim, eps)
    q, k = rotary_emb(positions, q.contiguous(), k.contiguous())
    return q, k, v.contiguous()


def _scatter_into_paged(
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_size: int,
    values: torch.Tensor,
    kv_index: int | None,
) -> None:
    """Scatter per-token ``values`` into a paged cache by flat slot id.

    ``kv_index`` selects the K (0) or V (1) plane for the main cache shaped
    ``[num_blocks, 2, block_size, ...]``; pass ``None`` for the index side cache
    shaped ``[num_blocks, block_size, head_dim]``."""
    slot = slot_mapping.to(torch.long)
    blk = slot // block_size
    off = slot % block_size
    if kv_index is None:
        cache[blk, off] = values.to(cache.dtype)
    else:
        cache[blk, kv_index, off] = values.to(cache.dtype)


def qknorm_rope_kv_insert_sparse(
    qkv: torch.Tensor,
    *,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    index_q_norm_weight: torch.Tensor,
    index_k_norm_weight: torch.Tensor,
    rotary_emb,
    positions: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    num_index_heads: int,
    head_dim: int,
    index_head_dim: int,
    eps: float,
    main_slot_mapping: torch.Tensor,
    index_slot_mapping: torch.Tensor,
    kv_cache: torch.Tensor,
    index_cache: torch.Tensor,
    q_out: torch.Tensor,
    index_q_out: torch.Tensor,
) -> None:
    """Sparse-layer fallback for the 21-arg fused op.

    Splits ``qkv = [q | k | v | index_q | index_k]``; applies per-head Gemma
    QK-norm + partial NeoX RoPE to all four projected branches; writes the
    normed/roped q and index_q into ``q_out`` / ``index_q_out``; scatters k/v
    into the main paged cache and index_k into the indexer side cache.
    """
    if kv_cache.dtype not in (torch.bfloat16, torch.float16):
        raise NotImplementedError(
            "MiniMax-M3 A800 fallback supports bf16/fp16 KV only "
            f"(got {kv_cache.dtype}); do not pass --kv-cache-dtype fp8."
        )
    q_size = num_heads * head_dim
    kv_size = num_kv_heads * head_dim
    iq_size = num_index_heads * index_head_dim
    ik_size = index_head_dim
    q, k, v, iq, ik = qkv.split([q_size, kv_size, kv_size, iq_size, ik_size], dim=-1)

    # Per-head Gemma QK-norm on every branch (index_k is a single shared head).
    q = _per_head_gemma_norm(q, q_norm_weight, num_heads, head_dim, eps)
    k = _per_head_gemma_norm(k, k_norm_weight, num_kv_heads, head_dim, eps)
    iq = _per_head_gemma_norm(iq, index_q_norm_weight, num_index_heads, index_head_dim, eps)
    ik = _per_head_gemma_norm(ik, index_k_norm_weight, 1, index_head_dim, eps)

    # Partial NeoX RoPE: main (q,k) and index (index_q,index_k) share the rope.
    q, k = rotary_emb(positions, q.contiguous(), k.contiguous())
    iq, ik = rotary_emb(positions, iq.contiguous(), ik.contiguous())

    q_out.copy_(q)
    index_q_out.copy_(iq)

    # Main paged cache: [num_blocks, 2, block_size, num_kv_heads, head_dim].
    main_block_size = kv_cache.size(2)
    k3 = k.view(-1, num_kv_heads, head_dim)
    v3 = v.view(-1, num_kv_heads, head_dim)
    _scatter_into_paged(kv_cache, main_slot_mapping, main_block_size, k3, 0)
    _scatter_into_paged(kv_cache, main_slot_mapping, main_block_size, v3, 1)

    # Index side cache: [num_blocks, block_size, index_head_dim] (single head).
    index_block_size = index_cache.size(1)
    _scatter_into_paged(index_cache, index_slot_mapping, index_block_size, ik, None)
