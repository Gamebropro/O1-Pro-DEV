"""
O1-Pro-DEV - Fused RoPE Kernel
======================================================

Applies rotary position embeddings to Q and K tensors with a Triton
inference/training path and a differentiable PyTorch fallback.
"""

from __future__ import annotations

from typing import Tuple

import torch
from torch import Tensor

from kernels.runtime import triton_enabled

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


if HAS_TRITON:
    @triton.jit  # type: ignore
    def _rope_apply_kernel(
        x_ptr,
        cos_ptr,
        sin_ptr,
        out_ptr,
        total_rows: tl.constexpr,
        S: tl.constexpr,
        H: tl.constexpr,
        D: tl.constexpr,
        stride_x_b: tl.constexpr,
        stride_x_s: tl.constexpr,
        stride_x_h: tl.constexpr,
        stride_x_d: tl.constexpr,
        offset: tl.constexpr,
        SIN_SIGN: tl.constexpr,
        BLOCK_D2: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= total_rows:
            return

        half = D // 2
        d = tl.arange(0, BLOCK_D2)
        mask = d < half

        hid = row % H
        tmp = row // H
        sid = tmp % S
        bid = tmp // S

        base = bid * stride_x_b + sid * stride_x_s + hid * stride_x_h
        pos = sid + offset

        cos = tl.load(cos_ptr + pos * half + d, mask=mask, other=1.0).to(tl.float32)
        sin = tl.load(sin_ptr + pos * half + d, mask=mask, other=0.0).to(tl.float32) * SIN_SIGN

        x0 = tl.load(x_ptr + base + d * stride_x_d, mask=mask, other=0.0).to(tl.float32)
        x1 = tl.load(x_ptr + base + (half + d) * stride_x_d, mask=mask, other=0.0).to(tl.float32)

        y0 = x0 * cos - x1 * sin
        y1 = x0 * sin + x1 * cos

        tl.store(out_ptr + base + d * stride_x_d, y0, mask=mask)
        tl.store(out_ptr + base + (half + d) * stride_x_d, y1, mask=mask)


def _rope_pytorch(
    q: Tensor,
    k: Tensor,
    cos: Tensor,
    sin: Tensor,
    offset: int = 0,
) -> Tuple[Tensor, Tensor]:
    S = q.shape[1]
    half_dim = q.shape[-1] // 2

    positions = torch.arange(offset, offset + S, device=q.device, dtype=torch.long)
    cos_vals = cos[positions].unsqueeze(0).unsqueeze(2)
    sin_vals = sin[positions].unsqueeze(0).unsqueeze(2)

    q0 = q[..., :half_dim].float()
    q1 = q[..., half_dim:].float()
    k0 = k[..., :half_dim].float()
    k1 = k[..., half_dim:].float()

    q_rot = torch.cat([q0 * cos_vals - q1 * sin_vals, q0 * sin_vals + q1 * cos_vals], dim=-1)
    k_rot = torch.cat([k0 * cos_vals - k1 * sin_vals, k0 * sin_vals + k1 * cos_vals], dim=-1)
    return q_rot.to(q.dtype), k_rot.to(k.dtype)


if HAS_TRITON:
    class _FusedRoPEFunc(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q: Tensor, k: Tensor, cos: Tensor, sin: Tensor, offset: int):
            q_c = q.contiguous()
            k_c = k.contiguous()
            cos_c = cos.contiguous()
            sin_c = sin.contiguous()
            B, S, H, D = q_c.shape
            half = D // 2
            block_d2 = triton.next_power_of_2(half)
            total_rows = B * S * H

            out_q = torch.empty_like(q_c)
            out_k = torch.empty_like(k_c)
            grid = (total_rows,)

            _rope_apply_kernel[grid](
                q_c, cos_c, sin_c, out_q,
                total_rows=total_rows,  # type: ignore
                S=S,  # type: ignore
                H=H,  # type: ignore
                D=D,  # type: ignore
                stride_x_b=q_c.stride(0),  # type: ignore
                stride_x_s=q_c.stride(1),  # type: ignore
                stride_x_h=q_c.stride(2),  # type: ignore
                stride_x_d=q_c.stride(3),  # type: ignore
                offset=offset,  # type: ignore
                SIN_SIGN=1.0,  # type: ignore
                BLOCK_D2=block_d2,
            )
            _rope_apply_kernel[grid](
                k_c, cos_c, sin_c, out_k,
                total_rows=total_rows,  # type: ignore
                S=S,  # type: ignore
                H=H,  # type: ignore
                D=D,  # type: ignore
                stride_x_b=k_c.stride(0),  # type: ignore
                stride_x_s=k_c.stride(1),  # type: ignore
                stride_x_h=k_c.stride(2),  # type: ignore
                stride_x_d=k_c.stride(3),  # type: ignore
                offset=offset,  # type: ignore
                SIN_SIGN=1.0,  # type: ignore
                BLOCK_D2=block_d2,
            )

            ctx.save_for_backward(cos_c, sin_c)
            ctx.meta = (offset, B, S, H, D, block_d2)
            return out_q, out_k

        @staticmethod
        def backward(ctx, dq: Tensor, dk: Tensor):  # type: ignore
            cos, sin = ctx.saved_tensors
            offset, B, S, H, D, block_d2 = ctx.meta
            dq_c = dq.contiguous()
            dk_c = dk.contiguous()
            gq = torch.empty_like(dq_c)
            gk = torch.empty_like(dk_c)
            total_rows = B * S * H
            grid = (total_rows,)

            _rope_apply_kernel[grid](
                dq_c, cos, sin, gq,
                total_rows=total_rows,
                S=S,
                H=H,
                D=D,
                stride_x_b=dq_c.stride(0),  # type: ignore
                stride_x_s=dq_c.stride(1),  # type: ignore
                stride_x_h=dq_c.stride(2),  # type: ignore
                stride_x_d=dq_c.stride(3),  # type: ignore
                offset=offset,
                SIN_SIGN=-1.0,  # type: ignore
                BLOCK_D2=block_d2,
            )
            _rope_apply_kernel[grid](
                dk_c, cos, sin, gk,
                total_rows=total_rows,
                S=S,
                H=H,
                D=D,
                stride_x_b=dk_c.stride(0),  # type: ignore
                stride_x_s=dk_c.stride(1),  # type: ignore
                stride_x_h=dk_c.stride(2),  # type: ignore
                stride_x_d=dk_c.stride(3),  # type: ignore
                offset=offset,
                SIN_SIGN=-1.0,  # type: ignore
                BLOCK_D2=block_d2,
            )
            return gq, gk, None, None, None


def fused_rope(
    q: Tensor,
    k: Tensor,
    cos: Tensor,
    sin: Tensor,
    offset: int = 0,
) -> Tuple[Tensor, Tensor]:
    if q.shape != k.shape:
        raise ValueError(f"q and k must have identical shapes, got {tuple(q.shape)} and {tuple(k.shape)}")
    if q.dim() != 4:
        return _rope_pytorch(q, k, cos, sin, offset)
    if q.shape[-1] % 2 != 0:
        raise ValueError(f"RoPE head dimension must be even, got {q.shape[-1]}")
    if HAS_TRITON and triton_enabled(q, k, require_triton37=True):
        return _FusedRoPEFunc.apply(q, k, cos, sin, offset)
    return _rope_pytorch(q, k, cos, sin, offset)
