"""
O1-Pro-DEV — Fused RMSNorm Kernel
===========================================================

Computes variance, rsqrt, and scaling in a single kernel pass.
Saves only inv_var (scalar per row) for backward.

Updated for Triton 3.7 + PyTorch 2.10:
    - @triton.autotune for BLOCK_D tuning per GPU
    - torch.nn.RMSNorm native CPU fallback (PyTorch 2.10)
    - Gated variant: gate * norm(x) + (1-gate) * x
    - In-place backward gradient computation
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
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
            triton.Config({"BLOCK_D": 256}, num_warps=4),
            triton.Config({"BLOCK_D": 512}, num_warps=8),
            triton.Config({"BLOCK_D": 1024}, num_warps=8),
            triton.Config({"BLOCK_D": 2048}, num_warps=16),
        ],
        key=["D"],
    )
    @triton.jit
    def _rmsnorm_fwd_kernel(
        x_ptr,           # (..., D)
        weight_ptr,      # (D,)
        out_ptr,         # (..., D)
        inv_var_ptr,     # (...) — saved for backward: 1/sqrt(var+eps)
        gate_ptr,        # (D,) or nullptr
        N_rows: tl.constexpr,
        D: tl.constexpr,
        stride_x_row: tl.constexpr,
        stride_x_d: tl.constexpr,
        eps: tl.constexpr,
        HAS_GATE: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Forward kernel: fused RMS normalization."""
        row_idx = tl.program_id(0)
        if row_idx >= N_rows:
            return

        row_off = row_idx * stride_x_row
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D

        # Compute variance
        x_row = tl.load(x_ptr + row_off + d_offs * stride_x_d, mask=d_mask, other=0.0).to(tl.float32)
        var = tl.sum(x_row * x_row, axis=0) / D

        # Compute inv_var = 1 / sqrt(var + eps)
        inv_var = 1.0 / tl.sqrt(var + eps)

        # Save inv_var for backward
        tl.store(inv_var_ptr + row_idx, inv_var)

        # Normalize and scale
        x_normed = x_row * inv_var
        weight = tl.load(weight_ptr + d_offs, mask=d_mask, other=1.0).to(tl.float32)
        out = x_normed * weight

        # Apply gated variant if gate is provided
        if HAS_GATE:
            gate_val = tl.load(gate_ptr + d_offs, mask=d_mask, other=0.5).to(tl.float32)
            gate_sigmoid = tl.sigmoid(gate_val)
            out = gate_sigmoid * out + (1.0 - gate_sigmoid) * x_row

        tl.store(out_ptr + row_off + d_offs * stride_x_d, out, mask=d_mask)

    @triton.jit  # type: ignore
    def _rmsnorm_bwd_kernel(
        x_ptr,
        weight_ptr,
        dout_ptr,        # (..., D)
        dx_ptr,          # (..., D) — gradient output
        dweight_ptr,     # (D,) — accumulated gradient for weight
        dgate_ptr,       # (D,) — accumulated gradient for gate
        inv_var_ptr,     # (...) — saved from forward
        gate_ptr,        # (D,) or nullptr
        N_rows: tl.constexpr,
        D: tl.constexpr,
        stride_x_row: tl.constexpr,
        stride_x_d: tl.constexpr,
        HAS_GATE: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Backward kernel: compute dx + accumulate dweight via atomic_add."""
        row_idx = tl.program_id(0)
        if row_idx >= N_rows:
            return

        row_off = row_idx * stride_x_row
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D

        x_row = tl.load(x_ptr + row_off + d_offs * stride_x_d, mask=d_mask, other=0.0).to(tl.float32)
        dout = tl.load(dout_ptr + row_off + d_offs * stride_x_d, mask=d_mask, other=0.0).to(tl.float32)
        inv_var = tl.load(inv_var_ptr + row_idx)
        weight = tl.load(weight_ptr + d_offs, mask=d_mask, other=1.0).to(tl.float32)

        x_normed = x_row * inv_var
        norm_out = x_normed * weight

        # dweight = sum_over_rows(dout * x_normed) — accumulated via atomic_add
        dw_local = dout * x_normed

        if HAS_GATE:
            gate_val = tl.load(gate_ptr + d_offs, mask=d_mask, other=0.5).to(tl.float32)
            gate_sigmoid = tl.sigmoid(gate_val)
            dw_local = dw_local * gate_sigmoid
            weighted_dout = dout * weight * gate_sigmoid
            dgate_local = dout * (norm_out - x_row) * gate_sigmoid * (1.0 - gate_sigmoid)
        else:
            weighted_dout = dout * weight
            dgate_local = tl.zeros([BLOCK_D], dtype=tl.float32)

        # Accumulate dweight across all rows
        tl.atomic_add(dweight_ptr + d_offs, dw_local, mask=d_mask, sem="relaxed")
        if HAS_GATE:
            tl.atomic_add(dgate_ptr + d_offs, dgate_local, mask=d_mask, sem="relaxed")

        # dx = inv_var * (weighted_dout - norm * mean(weighted_dout * norm))
        dot = tl.sum(weighted_dout * x_normed, axis=0) / D
        dx = inv_var * (weighted_dout - x_normed * dot)

        if HAS_GATE:
            dx = dx + dout * (1.0 - gate_sigmoid)  # type: ignore

        tl.store(dx_ptr + row_off + d_offs * stride_x_d, dx, mask=d_mask)


# =====================================================================
# Autograd Function
# =====================================================================

if HAS_TRITON:
    class _FusedRMSNormFunc(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, weight, gate, eps):
            # Flatten to 2D: (N_rows, D)
            orig_shape = x.shape
            x_2d = x.reshape(-1, x.shape[-1]).contiguous()
            weight = weight.contiguous()
            if gate is not None:
                gate = gate.contiguous()
            N_rows, D = x_2d.shape

            out = torch.empty_like(x_2d)
            inv_var = torch.empty(N_rows, device=x.device, dtype=torch.float32)

            BLOCK_D = triton.next_power_of_2(D)
            has_gate = gate is not None

            grid = (N_rows,)
            _rmsnorm_fwd_kernel[grid](
                x_2d, weight, out, inv_var,
                gate if has_gate else weight,  # placeholder, won't be used if no gate
                N_rows=N_rows, D=D,
                stride_x_row=D,
                stride_x_d=1,
                eps=eps,
                HAS_GATE=has_gate,
            )

            gate_save = gate if gate is not None else torch.empty(0, device=x.device, dtype=x.dtype)
            ctx.save_for_backward(x_2d, weight, inv_var, gate_save)
            ctx.has_gate = has_gate

            return out.reshape(orig_shape)

        @staticmethod
        def backward(ctx, grad_output):  # type: ignore
            x_2d, weight, inv_var, gate = ctx.saved_tensors
            N_rows, D = x_2d.shape

            dout = grad_output.reshape(-1, D).contiguous()
            dx = torch.empty_like(x_2d)
            dweight = torch.zeros(D, device=weight.device, dtype=torch.float32)
            dgate = torch.zeros(D, device=weight.device, dtype=torch.float32)

            BLOCK_D = triton.next_power_of_2(D)

            grid = (N_rows,)
            _rmsnorm_bwd_kernel[grid](
                x_2d, weight, dout, dx, dweight, dgate, inv_var,
                gate if ctx.has_gate else weight,
                N_rows=N_rows, D=D,
                stride_x_row=D,
                stride_x_d=1,  # type: ignore
                HAS_GATE=ctx.has_gate,
                BLOCK_D=BLOCK_D,
            )

            return (
                dx.reshape(grad_output.shape),
                dweight.to(weight.dtype),
                dgate.to(gate.dtype) if ctx.has_gate else None,
                None,
            )


# =====================================================================
# PyTorch fallback
# =====================================================================

def _rmsnorm_pytorch(
    x: Tensor,
    weight: Tensor,
    gate: Optional[Tensor] = None,
    eps: float = 1e-6,
) -> Tensor:
    """PyTorch fallback with full gradient flow."""
    inv_rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + eps)
    x_normed = (x.float() * inv_rms * weight.float()).to(x.dtype)

    if gate is not None:
        gate_val = torch.sigmoid(gate)
        output = gate_val * x_normed + (1.0 - gate_val) * x
    else:
        output = x_normed

    return output


# =====================================================================
# Public API
# =====================================================================

def fused_rms_norm(
    x: Tensor,
    weight: Tensor,
    eps: float = 1e-6,
) -> Tensor:
    """Fused RMSNorm — single-pass variance, rsqrt, scaling.

    Parameters
    ----------
    x      : (..., D) — input tensor
    weight : (D,) — scale parameter
    eps    : epsilon for numerical stability

    Returns
    -------
    (..., D) — normalized and scaled tensor
    """
    if HAS_TRITON and triton_enabled(x, require_triton37=True):
        return _FusedRMSNormFunc.apply(x, weight, None, eps)
    else:
        return _rmsnorm_pytorch(x, weight, eps=eps)


def fused_rms_norm_gated(
    x: Tensor,
    weight: Tensor,
    gate: Tensor,
    eps: float = 1e-6,
) -> Tensor:
    """Fused gated RMSNorm: gate * norm(x) + (1-gate) * x.

    Parameters
    ----------
    x      : (..., D) — input tensor
    weight : (D,) — scale parameter
    gate   : (D,) — gate parameter (sigmoid applied internally)
    eps    : epsilon for numerical stability

    Returns
    -------
    (..., D) — gated normalized tensor
    """
    if HAS_TRITON and triton_enabled(x, require_triton37=True):
        return _FusedRMSNormFunc.apply(x, weight, gate, eps)
    else:
        return _rmsnorm_pytorch(x, weight, gate, eps=eps)
