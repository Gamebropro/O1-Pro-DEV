"""
O1-Pro-DEV — Triton Kernel Package
============================================================

Fused Triton kernel optimizations for O1-Pro.
All kernels have PyTorch fallback paths for CPU-only execution.

Updated for PyTorch 2.10 + Triton 3.7:
    - torch.compile integration with max-autotune mode
    - Triton 3.7 autotune support
    - torch.backends.cuda.matmul.allow_tf32 for A100+
    - torch.nn.attention.sdpa_kernel context manager

Modules:
    parallel_ssm_scan   — 3-phase parallel associative SSM scan
    fused_cross_entropy — Single-pass logsumexp + cross-entropy loss
    fused_rmsnorm       — Fused RMSNorm with gated variant
    fused_rope          — Fused rotary position embeddings
    fused_swiglu        — Fused SwiGLU activation
    grouped_gemm        — Grouped GEMM for MoE expert dispatch
    attnres_triton      — Phase 1+2 Attention Residuals with autograd
"""

from __future__ import annotations
import os
import torch

from kernels.runtime import (
    HAS_TRITON,
    configure_cuda_backends,
    get_runtime_info,
)

_runtime_info = get_runtime_info()
HAS_TRITON_37 = _runtime_info.triton_is_37

# ── PyTorch 2.10 optimal CUDA settings ──────────────────────────────
configure_cuda_backends()

# ── torch.compile options (PyTorch 2.10) ────────────────────────────
TORCH_COMPILE_OPTIONS = {
    "epilogue_fusion": True,
    "max_autotune": True,
    "shape_padding": True,
    "triton.cudagraphs": False,
    "trace.enabled": os.environ.get("O1_PRO_COMPILE_DEBUG", "0") == "1",
}

# ── Kernel imports ───────────────────────────────────────────────────
from kernels.parallel_ssm_scan import parallel_ssm_scan
from kernels.fused_cross_entropy import fast_cross_entropy_loss
from kernels.fused_rmsnorm import fused_rms_norm, fused_rms_norm_gated
from kernels.fused_rope import fused_rope
from kernels.fused_swiglu import fused_swiglu
from kernels.grouped_gemm import grouped_gemm_forward
from kernels.attnres_triton import phase1_batched_attention, phase2_online_softmax_merge

__all__ = [
    "HAS_TRITON",
    "HAS_TRITON_37",
    "get_runtime_info",
    "TORCH_COMPILE_OPTIONS",
    "parallel_ssm_scan",
    "fast_cross_entropy_loss",
    "fused_rms_norm",
    "fused_rms_norm_gated",
    "fused_rope",
    "fused_swiglu",
    "grouped_gemm_forward",
    "phase1_batched_attention",
    "phase2_online_softmax_merge",
]
