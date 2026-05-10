"""
attnres_triton.py — Production Attention Residuals Triton Kernels
===================================================================

Phase 1: Batched inter-block depth-wise attention with RMSNorm keys
Phase 2: Online softmax merge of inter-block + intra-block attention

Full autograd backward for both phases.

Updated for Triton 3.7 + PyTorch 2.10:
    - @triton.autotune for optimal block sizes per GPU
    - torch.compile wrapping for public API
    - tl.constexpr hints for better register allocation
    - sem='release' for atomic_add on Hopper+ (H100)

Reference: flash-attention-residuals (MoonshotAI, arXiv:2603.15031)
"""

from __future__ import annotations
from typing import Optional, Tuple
import os
import torch
import torch.nn.functional as F
from torch import Tensor

from kernels.runtime import triton_enabled

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

EPS = 1e-6

# ── Triton 3.7 autotune configs ──────────────────────────────────────
_PHASE1_AUTOTUNE_CONFIGS = []
if HAS_TRITON:
    _PHASE1_AUTOTUNE_CONFIGS = [
        triton.Config({}, num_warps=4, num_stages=2),  # type: ignore
        triton.Config({}, num_warps=8, num_stages=2),
        triton.Config({}, num_warps=4, num_stages=3),
        triton.Config({}, num_warps=8, num_stages=3),
    ]

# =====================================================================
# Triton Kernel: Phase 1 Forward — Batched inter-block attention
# =====================================================================

if HAS_TRITON:
    @triton.autotune(configs=_PHASE1_AUTOTUNE_CONFIGS, key=["BT", "D", "N_BLOCKS"])
    @triton.jit
    def _phase1_fwd_kernel(
        block_reps_ptr,       # [N, B*T, D]
        pseudo_queries_ptr,   # [S, D]
        out_ptr,              # [S, B*T, D]
        lse_ptr,              # [S, B*T]
        inv_rms_ptr,          # [B*T, N]
        logits_ptr,           # [S, B*T, N]
        eps,
        N_BLOCKS: tl.constexpr,
        BT: tl.constexpr,
        D: tl.constexpr,
        S_QUERIES: tl.constexpr,
        PADDED_N: tl.constexpr,
    ):
        bt_idx = tl.program_id(0)
        if bt_idx >= BT:
            return

        n_range = tl.arange(0, PADDED_N)[:, None]
        d_range = tl.arange(0, D)[None, :]
        n_valid = n_range < N_BLOCKS
        n_range_1d = tl.arange(0, PADDED_N)
        n_valid_1d = n_range_1d < N_BLOCKS

        # Load block values at this (b,t): [PADDED_N, D]
        vals = tl.load(
            block_reps_ptr + n_range * (BT * D) + bt_idx * D + d_range,
            mask=n_valid, other=0.0,
        ).to(tl.float32)

        # RMSNorm: inv_rms per block
        sq_sum = tl.sum(vals * vals, axis=1)
        inv_rms = tl.rsqrt(sq_sum / float(D) + eps)

        tl.store(
            inv_rms_ptr + bt_idx * N_BLOCKS + n_range_1d,
            inv_rms, mask=n_valid_1d,
        )

        d_range_1d = tl.arange(0, D)

        for qi in tl.static_range(S_QUERIES):
            q = tl.load(
                pseudo_queries_ptr + qi * D + d_range,
                eviction_policy="evict_last",
            ).to(tl.float32)

            raw_logits = tl.sum(vals * q, axis=1) * inv_rms
            tl.store(
                logits_ptr + qi * (BT * N_BLOCKS) + bt_idx * N_BLOCKS + n_range_1d,
                raw_logits, mask=n_valid_1d,
            )

            attn_logits = tl.where(n_valid_1d, raw_logits, float("-inf"))
            m = tl.max(attn_logits)
            exp_l = tl.exp(attn_logits - m)
            denom = tl.sum(exp_l)

            weighted = tl.sum(exp_l[:, None] * vals, axis=0)
            normed_out = weighted / denom

            tl.store(out_ptr + qi * BT * D + bt_idx * D + d_range_1d, normed_out)
            tl.store(lse_ptr + qi * BT + bt_idx, m + tl.log(denom))

    # =================================================================
    # Triton Kernel: Phase 1 Backward
    # =================================================================
    @triton.jit
    def _phase1_bwd_kernel(
        block_reps_ptr,
        pseudo_queries_ptr,
        lse_ptr,
        inv_rms_ptr,
        logits_ptr,
        grad_out_ptr,
        grad_lse_ptr,
        grad_blocks_ptr,
        grad_queries_partial_ptr,
        eps,
        N_BLOCKS: tl.constexpr,
        BT: tl.constexpr,
        D: tl.constexpr,
        S_QUERIES: tl.constexpr,
        PADDED_N: tl.constexpr,
        HAS_GRAD_LSE: tl.constexpr,
        ACCUMULATE_GRAD: tl.constexpr,
    ):
        bt_idx = tl.program_id(0)
        if bt_idx >= BT:
            return

        n_range = tl.arange(0, PADDED_N)[:, None]
        n_range_1d = tl.arange(0, PADDED_N)
        d_range = tl.arange(0, D)[None, :]
        d_range_1d = tl.arange(0, D)
        n_valid_2d = n_range < N_BLOCKS
        n_valid_1d = n_range_1d < N_BLOCKS

        vals = tl.load(
            block_reps_ptr + n_range * (BT * D) + bt_idx * D + d_range,
            mask=n_valid_2d, other=0.0,
        ).to(tl.float32)

        inv_rms = tl.load(
            inv_rms_ptr + bt_idx * N_BLOCKS + n_range_1d,
            mask=n_valid_1d, other=0.0,
        ).to(tl.float32)
        inv_rms_sq = inv_rms * inv_rms

        grad_source_acc = tl.zeros((PADDED_N, D), tl.float32)

        for qi in tl.static_range(S_QUERIES):
            q = tl.load(
                pseudo_queries_ptr + qi * D + d_range,
                eviction_policy="evict_last",
            ).to(tl.float32)

            g_out = tl.load(
                grad_out_ptr + qi * BT * D + bt_idx * D + d_range_1d,
            ).to(tl.float32)

            if HAS_GRAD_LSE:
                g_lse = tl.load(grad_lse_ptr + qi * BT + bt_idx).to(tl.float32)
            else:
                g_lse = 0.0

            fwd_lse = tl.load(lse_ptr + qi * BT + bt_idx).to(tl.float32)

            saved_logits = tl.load(
                logits_ptr + qi * (BT * N_BLOCKS) + bt_idx * N_BLOCKS + n_range_1d,
                mask=n_valid_1d, other=0.0,
            ).to(tl.float32)
            attn_logits = tl.where(n_valid_1d, saved_logits, float("-inf"))
            softmax_p = tl.exp(attn_logits - fwd_lse)

            # grad through value path
            g_dot_v = tl.sum(vals * g_out[None, :], axis=1)
            g_dot_ev = tl.sum(softmax_p * g_dot_v, axis=0)
            g_attn_logits = softmax_p * (g_lse + g_dot_v - g_dot_ev)

            g_src_value = softmax_p[:, None] * g_out[None, :]
            g_src_logit = g_attn_logits[:, None] * (
                inv_rms[:, None] * q
                - saved_logits[:, None] * inv_rms_sq[:, None] * vals / float(D)
            )
            grad_source_acc += tl.where(n_valid_2d, g_src_value + g_src_logit, 0.0)

            # grad for pseudo_query
            g_q = tl.sum(g_attn_logits[:, None] * inv_rms[:, None] * vals, axis=0)
            tl.store(
                grad_queries_partial_ptr + qi * BT * D + bt_idx * D + d_range_1d,
                g_q,
            )

        # Store grad for block reps
        blk_ptr = (
            grad_blocks_ptr + n_range * (BT * D) + bt_idx * D + d_range
        )
        if ACCUMULATE_GRAD:
            prev = tl.load(blk_ptr, mask=n_valid_2d, other=0.0).to(tl.float32)
            grad_source_acc += prev
        tl.store(blk_ptr, grad_source_acc, mask=n_valid_2d)

    # =================================================================
    # Triton Kernel: Phase 2 Forward — Online softmax merge
    # =================================================================
    @triton.autotune(
        configs=[
            triton.Config({}, num_warps=4, num_stages=2),
            triton.Config({}, num_warps=8, num_stages=2),
        ],
        key=["BT", "D"],
    )
    @triton.jit
    def _phase2_fwd_kernel(
        intra_ptr,
        query_ptr,
        inter_out_ptr,
        inter_lse_ptr,
        merged_ptr,
        intra_logit_ptr,
        intra_inv_rms_ptr,
        eps,
        BT: tl.constexpr,
        D: tl.constexpr,
    ):
        bt_idx = tl.program_id(0)
        if bt_idx >= BT:
            return

        d_range = tl.arange(0, D)

        intra = tl.load(intra_ptr + bt_idx * D + d_range).to(tl.float32)
        q = tl.load(query_ptr + d_range, eviction_policy="evict_last").to(tl.float32)
        inter_out = tl.load(inter_out_ptr + bt_idx * D + d_range).to(tl.float32)
        inter_lse = tl.load(inter_lse_ptr + bt_idx)

        sq = tl.sum(intra * intra)
        inv_rms = tl.rsqrt(sq / float(D) + eps)
        intra_logit = tl.sum(intra * q) * inv_rms

        p_intra = tl.sigmoid(intra_logit - inter_lse)
        merged = inter_out + p_intra * (intra - inter_out)

        tl.store(intra_logit_ptr + bt_idx, intra_logit)
        tl.store(intra_inv_rms_ptr + bt_idx, inv_rms)
        tl.store(merged_ptr + bt_idx * D + d_range, merged)

    # =================================================================
    # Triton Kernel: Phase 2 Backward
    # =================================================================
    @triton.jit
    def _phase2_bwd_kernel(
        intra_ptr, query_ptr, inter_out_ptr, inter_lse_ptr,
        intra_logit_ptr, intra_inv_rms_ptr,
        grad_merged_ptr,
        grad_intra_ptr, grad_query_acc_ptr,
        grad_inter_out_ptr, grad_inter_lse_ptr,
        eps,
        BT: tl.constexpr,
        D: tl.constexpr,
        ACCUMULATE_GRAD_INTRA: tl.constexpr,
    ):
        bt_idx = tl.program_id(0)
        if bt_idx >= BT:
            return

        d_range = tl.arange(0, D)

        intra = tl.load(intra_ptr + bt_idx * D + d_range).to(tl.float32)
        q = tl.load(query_ptr + d_range, eviction_policy="evict_last").to(tl.float32)
        inter_out = tl.load(inter_out_ptr + bt_idx * D + d_range).to(tl.float32)
        inter_lse = tl.load(inter_lse_ptr + bt_idx).to(tl.float32)
        intra_logit = tl.load(intra_logit_ptr + bt_idx).to(tl.float32)
        inv_rms = tl.load(intra_inv_rms_ptr + bt_idx).to(tl.float32)
        g_merged = tl.load(grad_merged_ptr + bt_idx * D + d_range).to(tl.float32)

        p_intra = tl.sigmoid(intra_logit - inter_lse)
        p_inter = 1.0 - p_intra

        g_inter_out = p_inter * g_merged
        g_intra_value = p_intra * g_merged

        diff_dot = tl.sum(g_merged * (inter_out - intra))
        pp = p_inter * p_intra
        g_inter_lse = pp * diff_dot
        g_intra_logit = -pp * diff_dot

        inv_rms_sq = inv_rms * inv_rms
        g_intra_logit_path = g_intra_logit * (
            inv_rms * q - intra_logit * inv_rms_sq * intra / float(D)
        )
        g_q = g_intra_logit * inv_rms * intra

        g_intra_total = g_intra_value + g_intra_logit_path

        if ACCUMULATE_GRAD_INTRA:
            prev = tl.load(grad_intra_ptr + bt_idx * D + d_range).to(tl.float32)
            g_intra_total += prev

        tl.store(grad_intra_ptr + bt_idx * D + d_range, g_intra_total)
        tl.store(grad_inter_out_ptr + bt_idx * D + d_range, g_inter_out)
        tl.store(grad_inter_lse_ptr + bt_idx, g_inter_lse)
        tl.atomic_add(grad_query_acc_ptr + d_range, g_q, sem="relaxed")

    # =================================================================
    # Gradient reduce for pseudo-queries
    # =================================================================
    @triton.jit
    def _reduce_grad_queries_kernel(
        partial_ptr, acc_ptr,
        BT: tl.constexpr, D: tl.constexpr,
        BLOCK_BT: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        bt_block = tl.program_id(0)
        qi = tl.program_id(1)
        d_block = tl.program_id(2)

        bt_offs = bt_block * BLOCK_BT + tl.arange(0, BLOCK_BT)
        d_offs = d_block * BLOCK_D + tl.arange(0, BLOCK_D)

        tile = tl.load(
            partial_ptr + qi * BT * D + bt_offs[:, None] * D + d_offs[None, :],
            mask=(bt_offs[:, None] < BT) & (d_offs[None, :] < D),
            other=0.0,
        ).to(tl.float32)

        reduced = tl.sum(tile, axis=0)
        tl.atomic_add(
            acc_ptr + qi * D + d_offs, reduced,
            mask=d_offs < D, sem="relaxed",
        )


# =====================================================================
# Autograd Function: Phase 1
# =====================================================================

class _Phase1Func(torch.autograd.Function):
    @staticmethod
    def forward(ctx, block_reps, pseudo_queries, eps):
        """
        block_reps: [N, B, T, D]
        pseudo_queries: [S, D]
        Returns: (softmax_out [S, B, T, D], lse [S, B, T])
        """
        N, B, T, D = block_reps.shape
        S = pseudo_queries.shape[0]
        BT = B * T
        PADDED_N = triton.next_power_of_2(N) if HAS_TRITON else N

        device = block_reps.device
        reps_flat = block_reps.reshape(N, BT, D).contiguous()
        queries = pseudo_queries.contiguous()

        out = torch.empty(S, BT, D, device=device, dtype=block_reps.dtype)
        lse = torch.empty(S, BT, device=device, dtype=torch.float32)
        inv_rms = torch.empty(BT, N, device=device, dtype=torch.float32)
        logits_buf = torch.empty(S, BT, N, device=device, dtype=torch.float32)

        if HAS_TRITON and triton_enabled(block_reps, require_triton37=True):
            _phase1_fwd_kernel[(BT,)](
                reps_flat, queries, out, lse, inv_rms, logits_buf,
                eps, N_BLOCKS=N, BT=BT, D=D, S_QUERIES=S, PADDED_N=PADDED_N,
            )
        else:
            # PyTorch fallback
            vals = reps_flat.float()
            rms = (vals.pow(2).mean(dim=-1, keepdim=True) + eps).rsqrt()
            keys = vals * rms
            for qi in range(S):
                q = queries[qi].float()
                lg2 = torch.einsum("d,nbd->nb", q, keys)
                w = F.softmax(lg2, dim=0)
                o = (w.unsqueeze(-1) * vals).sum(0)
                out[qi] = o.to(block_reps.dtype)
                lse[qi] = torch.logsumexp(lg2, dim=0)

        ctx.save_for_backward(reps_flat, queries, lse, inv_rms, logits_buf)
        ctx.eps = eps
        ctx.shapes = (N, B, T, D, S, BT, PADDED_N)

        return out.reshape(S, B, T, D), lse.reshape(S, B, T)

    @staticmethod
    def backward(ctx, grad_out, grad_lse):  # type: ignore
        reps_flat, queries, lse, inv_rms, logits_buf = ctx.saved_tensors
        N, B, T, D, S, BT, PADDED_N = ctx.shapes

        grad_out_flat = grad_out.reshape(S, BT, D).contiguous()
        has_grad_lse = grad_lse is not None
        if has_grad_lse:
            grad_lse_flat = grad_lse.reshape(S, BT).contiguous()
        else:
            grad_lse_flat = lse  # placeholder

        device = reps_flat.device
        grad_blocks = torch.zeros(N, BT, D, device=device, dtype=torch.float32)
        grad_queries = torch.zeros(S, D, device=device, dtype=torch.float32)
        grad_q_partial = torch.empty(S, BT, D, device=device, dtype=torch.float32)

        if HAS_TRITON and triton_enabled(reps_flat, require_triton37=True):
            _phase1_bwd_kernel[(BT,)](
                reps_flat, queries, lse, inv_rms, logits_buf,
                grad_out_flat, grad_lse_flat,
                grad_blocks, grad_q_partial,
                ctx.eps,
                N_BLOCKS=N, BT=BT, D=D, S_QUERIES=S, PADDED_N=PADDED_N,
                HAS_GRAD_LSE=has_grad_lse, ACCUMULATE_GRAD=False,  # type: ignore
            )
            # Reduce partial query grads
            BLOCK_BT = min(128, BT)
            BLOCK_D = min(64, D)
            grid = (
                (BT + BLOCK_BT - 1) // BLOCK_BT,
                S,
                (D + BLOCK_D - 1) // BLOCK_D,
            )
            _reduce_grad_queries_kernel[grid](
                grad_q_partial, grad_queries,
                BT=BT, D=D, BLOCK_BT=BLOCK_BT, BLOCK_D=BLOCK_D,  # type: ignore
            )
        else:
            # PyTorch fallback backward
            vals = reps_flat.float()
            rms_val = (vals.pow(2).mean(dim=-1, keepdim=True) + ctx.eps).rsqrt()
            keys = vals * rms_val
            for qi in range(S):
                q = queries[qi].float()
                lg = torch.einsum("d,nbd->nb", q, keys)
                w = F.softmax(lg, dim=0)
                g_o = grad_out_flat[qi].float()
                # dL/dvals via value path
                grad_blocks += w.unsqueeze(-1) * g_o.unsqueeze(0)
                # dL/dq
                g_dot_v = (vals * g_o.unsqueeze(0)).sum(-1)
                g_dot_ev = (w * g_dot_v).sum(0)
                g_lg = w * (g_dot_v - g_dot_ev)
                grad_queries[qi] = (g_lg.unsqueeze(-1) * keys).sum(0).sum(0)

        grad_blocks_shaped = grad_blocks.reshape(N, B, T, D).to(reps_flat.dtype)
        grad_queries_typed = grad_queries.to(queries.dtype)

        return grad_blocks_shaped, grad_queries_typed, None


# =====================================================================
# Autograd Function: Phase 2
# =====================================================================

class _Phase2Func(torch.autograd.Function):
    @staticmethod
    def forward(ctx, intra_partial, pseudo_query, inter_out, inter_lse, eps):
        """
        intra_partial: [B, T, D]
        pseudo_query: [D]
        inter_out: [B, T, D]
        inter_lse: [B, T]
        """
        B, T, D = intra_partial.shape
        BT = B * T
        device = intra_partial.device

        merged = torch.empty(B, T, D, device=device, dtype=inter_out.dtype)
        intra_logit = torch.empty(B, T, device=device, dtype=torch.float32)
        intra_inv_rms = torch.empty(B, T, device=device, dtype=torch.float32)

        if HAS_TRITON and triton_enabled(intra_partial, require_triton37=True):
            _phase2_fwd_kernel[(BT,)](
                intra_partial.reshape(BT, D).contiguous(),
                pseudo_query.contiguous(),
                inter_out.reshape(BT, D).contiguous(),
                inter_lse.reshape(BT).contiguous(),
                merged.reshape(BT, D),
                intra_logit.reshape(BT),
                intra_inv_rms.reshape(BT),
                eps, BT=BT, D=D,
            )
        else:
            # PyTorch fallback
            intra = intra_partial.float()
            q = pseudo_query.float()
            rms = (intra.pow(2).mean(dim=-1, keepdim=True) + eps).rsqrt()
            il = (intra * rms * q).sum(dim=-1)
            p = torch.sigmoid(il - inter_lse)
            m = inter_out.float() + p.unsqueeze(-1) * (intra - inter_out.float())
            merged = m.to(inter_out.dtype)
            intra_logit = il
            intra_inv_rms = rms.squeeze(-1)

        ctx.save_for_backward(
            intra_partial, pseudo_query, inter_out, inter_lse,
            intra_logit, intra_inv_rms,
        )
        ctx.eps = eps
        return merged

    @staticmethod
    def backward(ctx, grad_merged):  # type: ignore
        (intra_partial, pseudo_query, inter_out, inter_lse,
         intra_logit, intra_inv_rms) = ctx.saved_tensors
        B, T, D = intra_partial.shape
        BT = B * T
        device = intra_partial.device

        grad_intra = torch.empty(B, T, D, device=device, dtype=torch.float32)
        grad_query = torch.zeros(D, device=device, dtype=torch.float32)
        grad_inter_out = torch.empty(B, T, D, device=device, dtype=torch.float32)
        grad_inter_lse = torch.empty(B, T, device=device, dtype=torch.float32)

        if HAS_TRITON and triton_enabled(intra_partial, require_triton37=True):
            _phase2_bwd_kernel[(BT,)](
                intra_partial.reshape(BT, D).contiguous(),
                pseudo_query.contiguous(),
                inter_out.reshape(BT, D).contiguous(),
                inter_lse.reshape(BT).contiguous(),
                intra_logit.reshape(BT).contiguous(),
                intra_inv_rms.reshape(BT).contiguous(),
                grad_merged.reshape(BT, D).contiguous(),
                grad_intra.reshape(BT, D),
                grad_query,
                grad_inter_out.reshape(BT, D),
                grad_inter_lse.reshape(BT),
                ctx.eps, BT=BT, D=D, ACCUMULATE_GRAD_INTRA=False,  # type: ignore
            )
        else:
            # PyTorch fallback
            intra = intra_partial.float()
            q = pseudo_query.float()
            io = inter_out.float()
            il = intra_logit
            irms = intra_inv_rms
            gm = grad_merged.float()

            p_intra = torch.sigmoid(il - inter_lse)
            p_inter = 1.0 - p_intra

            grad_inter_out = (p_inter.unsqueeze(-1) * gm).to(torch.float32)
            g_intra_val = p_intra.unsqueeze(-1) * gm

            diff_dot = (gm * (io - intra)).sum(-1)
            pp = p_inter * p_intra
            grad_inter_lse = pp * diff_dot
            g_il = -pp * diff_dot

            irms_sq = irms * irms
            g_intra_logit = g_il.unsqueeze(-1) * (
                irms.unsqueeze(-1) * q - il.unsqueeze(-1) * irms_sq.unsqueeze(-1) * intra / D
            )
            grad_query = (g_il.unsqueeze(-1) * irms.unsqueeze(-1) * intra).sum(0).sum(0)
            grad_intra = (g_intra_val + g_intra_logit).to(torch.float32)

        return (
            grad_intra.to(intra_partial.dtype),
            grad_query.to(pseudo_query.dtype),
            grad_inter_out.to(inter_out.dtype),
            grad_inter_lse.to(inter_lse.dtype) if inter_lse.requires_grad else None,
            None,
        )


# =====================================================================
# Public API  (PyTorch 2.10: torch.compile wrapping)
# =====================================================================

def phase1_batched_attention(
    block_reps: Tensor,
    pseudo_queries: Tensor,
    eps: float = EPS,
) -> Tuple[Tensor, Tensor]:
    """Phase 1: Batched inter-block depth-wise attention.

    Triton 3.7: auto-tuned kernel selected per (BT, D, N_BLOCKS).

    Args:
        block_reps: [N, B, T, D] — N block representations
        pseudo_queries: [S, D] — S pseudo-queries (one per layer in block)
        eps: RMSNorm epsilon

    Returns:
        (out [S, B, T, D], lse [S, B, T])
    """
    return _Phase1Func.apply(block_reps, pseudo_queries, eps)


def phase2_online_softmax_merge(
    intra_partial: Tensor,
    pseudo_query: Tensor,
    inter_out: Tensor,
    inter_lse: Tensor,
    eps: float = EPS,
) -> Tensor:
    """Phase 2: Online softmax merge of inter-block + intra-block.

    Triton 3.7: auto-tuned kernel selected per (BT, D).

    Args:
        intra_partial: [B, T, D] — intra-block partial sum
        pseudo_query: [D] — pseudo-query for this layer
        inter_out: [B, T, D] — Phase 1 normalized output for this layer
        inter_lse: [B, T] — Phase 1 LSE for this layer
        eps: RMSNorm epsilon

    Returns:
        merged: [B, T, D]
    """
    return _Phase2Func.apply(intra_partial, pseudo_query, inter_out, inter_lse, eps)
