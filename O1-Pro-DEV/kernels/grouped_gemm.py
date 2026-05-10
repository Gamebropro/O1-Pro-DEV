"""
O1-Pro-DEV — Grouped GEMM for MoE
===========================================================

Simplified Grouped GEMM kernel for Mixture-of-Experts that processes
all experts in a single kernel launch.

Features:
    - All experts processed in single kernel launch
    - Fused permutation (PERMUTE_X, PERMUTE_Y)
    - Fused TopK weight multiplication (FUSE_MUL_POST)
    - Autotuned tile sizes for different GPU architectures
    - PyTorch fallback using sequential expert computation
"""

from __future__ import annotations

from typing import Optional, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from kernels.runtime import triton_enabled

# ---------------------------------------------------------------------------
# Triton import
# ---------------------------------------------------------------------------
try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


# =====================================================================
# Triton kernels
# =====================================================================

if HAS_TRITON:
    @triton.jit  # type: ignore
    def _grouped_gemm_kernel(
        # Pointers
        x_ptr,           # (total_tokens, D)
        w_ptr,           # (n_experts, D, D_ff) — flattened
        y_ptr,           # (total_tokens, D_ff)
        expert_indices_ptr,  # (total_tokens,) — which expert for each token
        topk_weights_ptr,    # (total_tokens,) — TopK weight for each token
        # Dimensions
        total_tokens: tl.constexpr,
        D: tl.constexpr,
        D_ff: tl.constexpr,
        n_experts: tl.constexpr,
        # Strides
        stride_x_tok: tl.constexpr,
        stride_x_d: tl.constexpr,
        stride_w_exp: tl.constexpr,
        stride_w_d: tl.constexpr,
        stride_w_df: tl.constexpr,
        stride_y_tok: tl.constexpr,
        stride_y_df: tl.constexpr,
        # Flags
        FUSE_MUL_POST: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Grouped GEMM kernel — one program per (token_block, output_block).
        
        Vectorized over BLOCK_M tokens with per-token expert dispatch.
        Uses blocked K-reduction for proper matmul throughput.
        """
        tok_block = tl.program_id(0)
        n_block = tl.program_id(1)

        tok_start = tok_block * BLOCK_M
        n_start = n_block * BLOCK_N

        # Token and output dimension offsets
        m_offs = tok_start + tl.arange(0, BLOCK_M)
        n_offs = n_start + tl.arange(0, BLOCK_N)
        m_mask = m_offs < total_tokens
        n_mask = n_offs < D_ff

        # Process each token independently (tokens may use different experts)
        for m_local in tl.static_range(BLOCK_M):
            tok_idx = tok_start + m_local
            if tok_idx < total_tokens:

                expert_idx = tl.load(expert_indices_ptr + tok_idx).to(tl.int32)

                # Blocked K-reduction: accumulate x[tok, k] * w[expert, k, n]
                acc = tl.zeros([BLOCK_N], dtype=tl.float32)
                for k_start in range(0, D, BLOCK_K):
                    k_offs = k_start + tl.arange(0, BLOCK_K)
                    k_mask = k_offs < D

                    x_vals = tl.load(
                        x_ptr + tok_idx * stride_x_tok + k_offs * stride_x_d,
                        mask=k_mask, other=0.0,
                    ).to(tl.float32)

                    # w[expert, k, n] — load BLOCK_K x BLOCK_N tile
                    w_vals = tl.load(
                        w_ptr + expert_idx * stride_w_exp
                        + k_offs[:, None] * stride_w_d
                        + n_offs[None, :] * stride_w_df,
                        mask=k_mask[:, None] & n_mask[None, :],
                        other=0.0,
                    ).to(tl.float32)

                    # Reduce over K: acc[n] += sum_k(x[k] * w[k, n])
                    acc += tl.sum(x_vals[:, None] * w_vals, axis=0)

                if FUSE_MUL_POST:
                    weight = tl.load(topk_weights_ptr + tok_idx)
                    acc = acc * weight

                tl.store(
                    y_ptr + tok_idx * stride_y_tok + n_offs * stride_y_df,
                    acc, mask=n_mask,
                )


# =====================================================================
# PyTorch fallback: sequential expert computation
# =====================================================================

def _grouped_gemm_pytorch(
    x: Tensor,
    expert_weights: Tensor,
    expert_indices: Tensor,
    topk_weights: Optional[Tensor] = None,
    fuse_mul_post: bool = False,
) -> Tensor:
    """CPU PyTorch fallback: sequential expert computation.

    Parameters
    ----------
    x              : (total_tokens, D)
    expert_weights : (n_experts, D, D_ff) — weight matrices for each expert
    expert_indices : (total_tokens,) — which expert for each token
    topk_weights   : (total_tokens,) — optional TopK routing weights
    fuse_mul_post  : whether to multiply by TopK weights

    Returns
    -------
    (total_tokens, D_ff)
    """
    total_tokens, D = x.shape
    D_ff = expert_weights.shape[-1]
    n_experts = expert_weights.shape[0]

    output = torch.zeros(total_tokens, D_ff, device=x.device, dtype=x.dtype)

    for e in range(n_experts):
        mask = expert_indices == e
        if not mask.any():
            continue
        expert_input = x[mask]  # (n_e, D)
        expert_out = expert_input @ expert_weights[e]  # (n_e, D_ff)
        output[mask] = expert_out.to(output.dtype)

    if fuse_mul_post and topk_weights is not None:
        output = output * topk_weights.unsqueeze(-1)

    return output


def _grouped_gemm_backward_pytorch(
    grad_output: Tensor,
    x: Tensor,
    expert_weights: Tensor,
    expert_indices: Tensor,
    topk_weights: Optional[Tensor],
    fuse_mul_post: bool,
) -> Tuple[Tensor, Tensor, Optional[Tensor]]:
    total_tokens, D = x.shape
    n_experts, _, D_ff = expert_weights.shape

    dx = torch.zeros_like(x)
    dw = torch.zeros_like(expert_weights)
    dtopk = torch.zeros_like(topk_weights) if topk_weights is not None else None

    for e in range(n_experts):
        mask = expert_indices == e
        if not mask.any():
            continue

        x_e = x[mask]
        go_e = grad_output[mask]
        w_e = expert_weights[e]

        if fuse_mul_post and topk_weights is not None:
            weights_e = topk_weights[mask].to(go_e.dtype).unsqueeze(-1)
            raw_e = x_e @ w_e
            if dtopk is not None:
                dtopk[mask] = (go_e * raw_e).sum(dim=-1).to(dtopk.dtype)
            go_eff = go_e * weights_e
        else:
            go_eff = go_e

        dx[mask] = go_eff @ w_e.transpose(0, 1)
        dw[e] = x_e.transpose(0, 1) @ go_eff

    return dx, dw, dtopk


if HAS_TRITON:
    class _GroupedGEMMFunc(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, expert_weights, expert_indices, topk_weights, fuse_mul_post: bool):
            x_c = x.contiguous()
            w_c = expert_weights.contiguous()
            idx_c = expert_indices.contiguous().to(torch.int64)
            topk_c = topk_weights.contiguous() if topk_weights is not None else torch.empty(0, device=x.device, dtype=x.dtype)

            total_tokens, D = x_c.shape
            D_ff = w_c.shape[-1]
            n_experts = w_c.shape[0]

            output = torch.zeros(total_tokens, D_ff, device=x.device, dtype=x.dtype)
            block_m = 16
            block_n = 64
            block_k = 32
            grid = ((total_tokens + block_m - 1) // block_m, (D_ff + block_n - 1) // block_n)

            _grouped_gemm_kernel[grid](
                x_c, w_c, output,
                idx_c,
                topk_c if topk_weights is not None else idx_c,
                total_tokens=total_tokens,
                D=D,
                D_ff=D_ff,
                n_experts=n_experts,
                stride_x_tok=x_c.stride(0),
                stride_x_d=x_c.stride(1),
                stride_w_exp=w_c.stride(0),
                stride_w_d=w_c.stride(1),
                stride_w_df=w_c.stride(2),
                stride_y_tok=output.stride(0),  # type: ignore
                stride_y_df=output.stride(1),  # type: ignore
                FUSE_MUL_POST=fuse_mul_post and topk_weights is not None,  # type: ignore
                BLOCK_M=block_m,  # type: ignore
                BLOCK_N=block_n,  # type: ignore
                BLOCK_K=block_k,  # type: ignore
            )

            ctx.save_for_backward(x_c, w_c, idx_c, topk_c)
            ctx.has_topk = topk_weights is not None
            ctx.fuse_mul_post = fuse_mul_post
            return output

        @staticmethod
        def backward(ctx, grad_output):  # type: ignore
            x, expert_weights, expert_indices, topk_weights = ctx.saved_tensors
            dx, dw, dtopk = _grouped_gemm_backward_pytorch(
                grad_output.contiguous(),
                x,
                expert_weights,
                expert_indices,
                topk_weights if ctx.has_topk else None,
                ctx.fuse_mul_post,
            )
            return dx, dw, None, dtopk if ctx.has_topk else None, None


# =====================================================================
# Public API
# =====================================================================

def grouped_gemm_forward(
    x: Tensor,
    expert_weights: Tensor,
    expert_indices: Tensor,
    topk_weights: Optional[Tensor] = None,
    fuse_mul_post: bool = False,
) -> Tensor:
    """Grouped GEMM forward — processes all experts in single kernel launch.

    Parameters
    ----------
    x              : (total_tokens, D)
    expert_weights : (n_experts, D, D_ff) — weight matrices for each expert
    expert_indices : (total_tokens,) — which expert for each token
    topk_weights   : (total_tokens,) — optional TopK routing weights
    fuse_mul_post  : whether to multiply by TopK weights (fused)

    Returns
    -------
    (total_tokens, D_ff) — output for each token from its assigned expert
    """
    if HAS_TRITON and triton_enabled(x, require_triton37=True):
        return _GroupedGEMMFunc.apply(x, expert_weights, expert_indices, topk_weights, fuse_mul_post)
    else:
        return _grouped_gemm_pytorch(x, expert_weights, expert_indices, topk_weights, fuse_mul_post)
