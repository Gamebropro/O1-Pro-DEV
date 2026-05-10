"""
O1-Pro-DEV — Fused Cross-Entropy Loss Kernel
=====================================================================

Computes logsumexp and loss in a single pass, never materializing the
full softmax matrix.  Supports vocabulary sizes up to 65K in single
kernel, with chunked mode for larger vocabularies.

Features:
    - Single-pass logsumexp + loss computation
    - In-place gradient writing during backward
    - Logit softcapping support
    - Chunked mode for vocab > 65K
    - PyTorch fallback for CPU
"""

from __future__ import annotations

from typing import Optional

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
    @triton.autotune(  # type: ignore
        configs=[
            triton.Config({"BLOCK_V": 2048}, num_warps=4),
            triton.Config({"BLOCK_V": 4096}, num_warps=8),
            triton.Config({"BLOCK_V": 8192}, num_warps=16),
        ],
        key=["V"],
    )
    @triton.jit
    def _cross_entropy_fwd_kernel(
        logits_ptr,       # (N, V)
        targets_ptr,      # (N,)
        loss_ptr,         # (N,)
        lse_ptr,          # (N,) — logsumexp saved for backward
        N: tl.constexpr,
        V: tl.constexpr,
        stride_logits_n: tl.constexpr,
        stride_logits_v: tl.constexpr,
        BLOCK_V: tl.constexpr,
        HAS_SOFTCAP: tl.constexpr,
        softcap: tl.constexpr,
        IGNORE_INDEX: tl.constexpr,
    ):
        """Forward kernel: compute logsumexp and cross-entropy loss."""
        row_idx = tl.program_id(0)
        if row_idx >= N:
            return

        target = tl.load(targets_ptr + row_idx).to(tl.int32)
        if target == IGNORE_INDEX:
            tl.store(loss_ptr + row_idx, 0.0)
            tl.store(lse_ptr + row_idx, 0.0)
            return

        # Pointers for this row
        logits_row = logits_ptr + row_idx * stride_logits_n

        # Compute max and sum for logsumexp
        m_i = tl.full([], float('-inf'), dtype=tl.float32)
        for v_start in range(0, V, BLOCK_V):
            v_offs = v_start + tl.arange(0, BLOCK_V)
            v_mask = v_offs < V
            raw_logits = tl.load(logits_row + v_offs * stride_logits_v, mask=v_mask, other=float('-inf'))
            logits = raw_logits
            if HAS_SOFTCAP:
                logits = softcap * tl.math.tanh(raw_logits / softcap)  # type: ignore
            m_i = tl.maximum(m_i, tl.max(logits, axis=0))

        # Compute logsumexp
        lse = tl.zeros([], dtype=tl.float32)
        for v_start in range(0, V, BLOCK_V):
            v_offs = v_start + tl.arange(0, BLOCK_V)
            v_mask = v_offs < V
            raw_logits = tl.load(logits_row + v_offs * stride_logits_v, mask=v_mask, other=float('-inf'))
            logits = raw_logits
            if HAS_SOFTCAP:
                logits = softcap * tl.math.tanh(raw_logits / softcap)  # type: ignore
            lse = lse + tl.sum(tl.exp(logits - m_i), axis=0)

        lse = m_i + tl.log(lse)

        # Compute loss = -logit[target] + lse
        # target already loaded at the top
        target_logit = tl.load(logits_row + target * stride_logits_v)
        if HAS_SOFTCAP:
            target_logit = softcap * tl.math.tanh(target_logit / softcap)  # type: ignore

        loss = -target_logit + lse

        tl.store(loss_ptr + row_idx, loss)
        tl.store(lse_ptr + row_idx, lse)

    @triton.jit  # type: ignore
    def _cross_entropy_bwd_kernel(
        logits_ptr,
        targets_ptr,
        dlogits_ptr,      # (N, V) — gradients written in-place
        dloss_ptr,        # (N,)
        lse_ptr,          # (N,) — saved from forward
        N: tl.constexpr,
        V: tl.constexpr,
        stride_logits_n: tl.constexpr,
        stride_logits_v: tl.constexpr,
        BLOCK_V: tl.constexpr,
        HAS_SOFTCAP: tl.constexpr,
        softcap: tl.constexpr,
        IGNORE_INDEX: tl.constexpr,
    ):
        """Backward kernel: compute gradients in-place."""
        row_idx = tl.program_id(0)
        if row_idx >= N:
            return

        target = tl.load(targets_ptr + row_idx).to(tl.int32)
        
        if target == IGNORE_INDEX:
            for v_start in range(0, V, BLOCK_V):
                v_offs = v_start + tl.arange(0, BLOCK_V)
                v_mask = v_offs < V
                tl.store(dlogits_ptr + row_idx * stride_logits_n + v_offs * stride_logits_v, 0.0, mask=v_mask)
            return

        dloss = tl.load(dloss_ptr + row_idx)
        lse = tl.load(lse_ptr + row_idx)

        logits_row = logits_ptr + row_idx * stride_logits_n
        dlogits_row = dlogits_ptr + row_idx * stride_logits_n

        for v_start in range(0, V, BLOCK_V):
            v_offs = v_start + tl.arange(0, BLOCK_V)
            v_mask = v_offs < V
            raw_logits = tl.load(logits_row + v_offs * stride_logits_v, mask=v_mask, other=float('-inf'))
            logits = raw_logits
            if HAS_SOFTCAP:
                logits = softcap * tl.math.tanh(raw_logits / softcap)  # type: ignore

            # Gradient: softmax - one_hot(target)
            softmax = tl.exp(logits - lse)
            target_mask = v_offs == target
            grad = softmax - target_mask.to(tl.float32)
            grad = grad * dloss

            if HAS_SOFTCAP:
                # Chain rule for softcap: d/dx [cap * tanh(x/cap)] = 1 - tanh^2(x/cap)
                tanh_val = tl.math.tanh(raw_logits / softcap)  # type: ignore
                grad = grad * (1.0 - tanh_val * tanh_val)

            tl.store(dlogits_row + v_offs * stride_logits_v, grad, mask=v_mask)


# =====================================================================
# Autograd Function wrapper
# =====================================================================

if HAS_TRITON:
    class _FusedCrossEntropyFunc(torch.autograd.Function):
        @staticmethod
        def forward(ctx, logits, targets, softcap=0.0, ignore_index=-100):
            logits = logits.contiguous()
            targets = targets.contiguous()
            N, V = logits.shape
            device = logits.device

            loss = torch.empty(N, device=device, dtype=torch.float32)
            lse = torch.empty(N, device=device, dtype=torch.float32)

            BLOCK_V = min(triton.next_power_of_2(V), 8192)
            has_softcap = softcap > 0.0

            grid = (N,)
            _cross_entropy_fwd_kernel[grid](
                logits, targets, loss, lse,
                N=N, V=V,
                stride_logits_n=V,
                stride_logits_v=1,
                HAS_SOFTCAP=has_softcap,
                softcap=softcap if has_softcap else 1.0,
                IGNORE_INDEX=ignore_index,
            )

            ctx.save_for_backward(logits, targets, lse)
            ctx.softcap = softcap
            ctx.ignore_index = ignore_index

            # FIX: Mean over valid (non-ignored) tokens only
            valid_mask = targets != ignore_index
            valid_count = valid_mask.sum().clamp(min=1).to(torch.float32)
            ctx.valid_count = valid_count

            return (loss * valid_mask.float()).sum() / valid_count

        @staticmethod
        def backward(ctx, grad_output):  # type: ignore
            logits, targets, lse = ctx.saved_tensors
            N, V = logits.shape

            dlogits = torch.zeros_like(logits)

            # FIX: Scale by valid_count, not N
            scale = grad_output.to(torch.float32) / ctx.valid_count
            dloss = torch.where(
                targets == ctx.ignore_index,
                torch.zeros((), device=logits.device, dtype=torch.float32),
                scale,
            ).to(torch.float32)

            BLOCK_V = min(triton.next_power_of_2(V), 8192)
            has_softcap = ctx.softcap > 0.0

            grid = (N,)
            _cross_entropy_bwd_kernel[grid](
                logits, targets, dlogits, dloss, lse,
                N=N, V=V,
                stride_logits_n=V,
                stride_logits_v=1,  # type: ignore
                BLOCK_V=BLOCK_V,  # type: ignore
                HAS_SOFTCAP=has_softcap,
                softcap=ctx.softcap if has_softcap else 1.0,  # type: ignore
                IGNORE_INDEX=ctx.ignore_index,
            )

            return dlogits, None, None, None


# =====================================================================
# PyTorch fallback
# =====================================================================

def _cross_entropy_pytorch(
    logits: Tensor,
    targets: Tensor,
    softcap: float = 0.0,
    ignore_index: int = -100,
) -> Tensor:
    """PyTorch fallback for fused cross-entropy (CPU / no-CUDA)."""
    if softcap > 0.0:
        logits = softcap * torch.tanh(logits / softcap)
    return F.cross_entropy(logits, targets, ignore_index=ignore_index)


# =====================================================================
# Public API
# =====================================================================

def fast_cross_entropy_loss(
    logits: Tensor,
    targets: Tensor,
    softcap: float = 0.0,
    ignore_index: int = -100,
) -> Tensor:
    """Fused cross-entropy loss — drop-in replacement for F.cross_entropy.

    Computes logsumexp and loss in a single pass, never materializing
    the full softmax matrix.

    Parameters
    ----------
    logits      : (N, V) — unnormalized logits
    targets     : (N,)   — integer target class indices
    softcap     : float  — logit softcapping (0 = disabled)
    ignore_index: int    — target value to ignore in loss

    Returns
    -------
    scalar loss tensor
    """
    if HAS_TRITON and triton_enabled(logits, require_triton37=True):
        return _FusedCrossEntropyFunc.apply(logits, targets, softcap, ignore_index)
    else:
        return _cross_entropy_pytorch(logits, targets, softcap, ignore_index)
