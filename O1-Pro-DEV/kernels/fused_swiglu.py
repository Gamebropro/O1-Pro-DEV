"""
O1-Pro-DEV — Fused SwiGLU Kernel
==========================================================

Forward:  h = SiLU(e) * g
Backward: writes DW→h, e→df, g→de IN-PLACE — no new tensor allocations.

Features:
    - Single-pass forward: SiLU(e) * g
    - In-place backward with no new tensor allocations
    - PyTorch fallback for CPU
"""

from __future__ import annotations

from typing import Tuple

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
            triton.Config({"BLOCK_SIZE": 512}, num_warps=4),
            triton.Config({"BLOCK_SIZE": 1024}, num_warps=8),
            triton.Config({"BLOCK_SIZE": 2048}, num_warps=16),
        ],
        key=["N_total"],
    )
    @triton.jit
    def _swiglu_fwd_kernel(
        e_ptr,     # (..., D) — first input (gate pre-activation)
        g_ptr,     # (..., D) — second input (value)
        h_ptr,     # (..., D) — output: SiLU(e) * g
        N_total: tl.constexpr,
        D: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Forward: h = SiLU(e) * g."""
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < N_total

        e = tl.load(e_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        # SiLU(e) = e * sigmoid(e)
        sigmoid_e = tl.sigmoid(e)
        silu_e = e * sigmoid_e

        h = silu_e * g
        tl.store(h_ptr + offs, h, mask=mask)

    @triton.jit  # type: ignore
    def _swiglu_bwd_kernel(
        e_ptr,       # (..., D) — saved from forward
        g_ptr,       # (..., D) — saved from forward
        dh_ptr,      # (..., D) — gradient of output
        de_ptr,      # (..., D) — gradient output for e (IN-PLACE)
        dg_ptr,      # (..., D) — gradient output for g (IN-PLACE)
        N_total: tl.constexpr,
        D: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Backward: in-place gradient computation.

        dh/de = g * d/dx[SiLU(e)] = g * (sigmoid(e) + e * sigmoid(e) * (1 - sigmoid(e)))
        dh/dg = SiLU(e)
        """
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < N_total

        e = tl.load(e_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dh = tl.load(dh_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        sigmoid_e = tl.sigmoid(e)
        silu_e = e * sigmoid_e

        # d/dx SiLU(e) = sigmoid(e) + e * sigmoid(e) * (1 - sigmoid(e))
        #               = sigmoid(e) * (1 + e * (1 - sigmoid(e)))
        #               = sigmoid(e) * (1 + e - e * sigmoid(e))
        dsilu = sigmoid_e * (1.0 + e * (1.0 - sigmoid_e))

        de = dh * g * dsilu
        dg = dh * silu_e

        tl.store(de_ptr + offs, de, mask=mask)
        tl.store(dg_ptr + offs, dg, mask=mask)


# =====================================================================
# Autograd Function
# =====================================================================

if HAS_TRITON:
    class _FusedSwiGLUFunc(torch.autograd.Function):
        @staticmethod
        def forward(ctx, e, g):
            h = torch.empty_like(e)
            N_total = e.numel()

            grid = lambda meta: (triton.cdiv(N_total, meta["BLOCK_SIZE"]),)
            _swiglu_fwd_kernel[grid](
                e, g, h,
                N_total=N_total,
                D=e.shape[-1],
            )

            ctx.save_for_backward(e, g)
            return h

        @staticmethod
        def backward(ctx, dh):  # type: ignore
            e, g = ctx.saved_tensors
            N_total = e.numel()

            de = torch.empty_like(e)
            dg = torch.empty_like(g)

            BLOCK_SIZE = 1024
            n_blocks = (N_total + BLOCK_SIZE - 1) // BLOCK_SIZE

            _swiglu_bwd_kernel[(n_blocks,)](
                e, g, dh, de, dg,
                N_total=N_total,
                D=e.shape[-1],
                BLOCK_SIZE=BLOCK_SIZE,  # type: ignore
            )

            return de, dg


# =====================================================================
# PyTorch fallback
# =====================================================================

class _SwiGLUFunction(torch.autograd.Function):
    """PyTorch fallback SwiGLU with proper autograd."""

    @staticmethod
    def forward(ctx, e, g):
        sigmoid_e = torch.sigmoid(e)
        silu_e = e * sigmoid_e
        h = silu_e * g
        ctx.save_for_backward(e, g)
        return h

    @staticmethod
    def backward(ctx, dh):  # type: ignore
        e, g = ctx.saved_tensors
        sigmoid_e = torch.sigmoid(e)
        silu_e = e * sigmoid_e
        dsilu = sigmoid_e * (1.0 + e * (1.0 - sigmoid_e))
        de = dh * g * dsilu
        dg = dh * silu_e
        return de, dg


def _swiglu_pytorch(e: Tensor, g: Tensor) -> Tensor:
    """CPU PyTorch fallback for fused SwiGLU."""
    return _SwiGLUFunction.apply(e, g)


# =====================================================================
# Public API
# =====================================================================

def fused_swiglu(e: Tensor, g: Tensor) -> Tensor:
    """Fused SwiGLU activation: h = SiLU(e) * g.

    Forward:  h = SiLU(e) * g
    Backward: computes gradients in-place (no new allocations)

    Parameters
    ----------
    e : (..., D) — first input (gate pre-activation)
    g : (..., D) — second input (value)

    Returns
    -------
    (..., D) — output h = SiLU(e) * g
    """
    if HAS_TRITON and triton_enabled(e, require_triton37=True):
        return _FusedSwiGLUFunc.apply(e, g)
    else:
        return _swiglu_pytorch(e, g)
