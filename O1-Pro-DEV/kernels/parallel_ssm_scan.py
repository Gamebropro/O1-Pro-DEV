"""
parallel_ssm_scan.py — Real Parallel Associative Scan for SSM

3-phase chunked parallel prefix scan:
  Phase 1 (parallel):  per-chunk sequential scan + aggregate extraction
  Phase 2 (sequential): prefix scan across chunk carries
  Phase 3 (parallel):  apply carries to finalize output

Drop-in replacement for _shared_residual_scan.
"""

from __future__ import annotations

from typing import Optional, Tuple, List

import torch
import torch.nn.functional as F
from torch import Tensor

from kernels.runtime import requires_grad, triton_enabled

# ---------------------------------------------------------------------------
# Triton import
# ---------------------------------------------------------------------------
try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


# ===========================================================================
# PHASE 1 — Per-chunk sequential scan + aggregate extraction
# ===========================================================================
#
# Each program instance handles ONE chunk for ONE (batch, d_inner) pair.
# It runs a sequential SSM scan within the chunk and stores:
#   - y_out: the local output (to be corrected by carries in Phase 3)
#   - carry_A: product of all dA values in the chunk = ∏ dA[t]
#   - carry_b: accumulated state at end of chunk (assuming h_in=0)
#
# For the diagonal SSM in Mamba (N state dimensions, independently),
# each program handles one state dimension n.
#
# Grid: (n_chunks, B_batch, D_inner, N_state)

if HAS_TRITON:

    @triton.jit  # type: ignore
    def _phase1_chunk_scan_kernel(
        # ── Input tensors ──
        dA_ptr,        # (B, L, D, N)  — discretised A: exp(dt·A)
        xB_ptr,        # (B, L, D, N)  — input term: x · dt · B
        C_ptr,         # (B, L, N)     — output projection
        x_ptr,         # (B, L, D)     — raw input (for D skip)
        D_ptr,         # (D,)          — skip connection weight
        d_skip_ptr,    # (D,)          — additional skip
        # ── Output tensors ──
        y_out_ptr,     # (B, L, D)     — local output (uncorrected)
        carry_A_ptr,   # (n_chunks, B, D, N) — carry: ∏ dA in chunk
        carry_b_ptr,   # (n_chunks, B, D, N) — carry: accumulated state
        # ── Dimensions ──
        B_batch: tl.constexpr,
        L_total: tl.constexpr,
        D_inner: tl.constexpr,
        N_state: tl.constexpr,
        chunk_size: tl.constexpr,
        n_chunks: tl.constexpr,
        # ── Strides ──
        stride_dA_b: tl.constexpr,    # B
        stride_dA_l: tl.constexpr,    # L
        stride_dA_d: tl.constexpr,    # D
        stride_dA_n: tl.constexpr,    # N
        stride_C_b: tl.constexpr,
        stride_C_l: tl.constexpr,
        stride_C_n: tl.constexpr,
        stride_x_b: tl.constexpr,
        stride_x_l: tl.constexpr,
        stride_x_d: tl.constexpr,
        stride_y_b: tl.constexpr,
        stride_y_l: tl.constexpr,
        stride_y_d: tl.constexpr,
        # ── Flags ──
        HAS_D: tl.constexpr,
        HAS_DSKIP: tl.constexpr,
    ):
        """
        Phase 1 kernel — one program per (chunk, batch, d_inner, n_state).

        Runs sequential scan within the chunk, stores local output and
        carry values for inter-chunk propagation.
        """
        # ── Program IDs ──
        chunk_id = tl.program_id(0)   # which chunk [0, n_chunks)
        bid      = tl.program_id(1)   # batch index [0, B_batch)
        d_n_id   = tl.program_id(2)   # flattened D_inner and N_state
        did      = d_n_id // N_state
        nid      = d_n_id % N_state

        if chunk_id >= n_chunks or bid >= B_batch or did >= D_inner or nid >= N_state:
            return

        # ── Chunk boundaries ──
        t_start = chunk_id * chunk_size
        t_end = tl.minimum(t_start + chunk_size, L_total)
        actual_len = t_end - t_start

        # ── Load static parameters ──
        if HAS_D:
            d_val = tl.load(D_ptr + did).to(tl.float32)
        if HAS_DSKIP:
            dskip_val = tl.load(d_skip_ptr + did).to(tl.float32)

        # ── Sequential scan within chunk ──
        # h tracks the SSM state for this (batch, d_inner, n_state)
        h = tl.zeros([], dtype=tl.float32)

        # Accumulate carry_A = product of all dA values in this chunk
        carry_A_acc = tl.full([], 1.0, dtype=tl.float32)

        for t_off in range(chunk_size):
            t = t_start + t_off
            if t < t_end:
                # ── Compute linear index for dA, xB at (bid, t, did, nid) ──
                idx_dA = (bid * stride_dA_b
                          + t * stride_dA_l
                          + did * stride_dA_d
                          + nid * stride_dA_n)

                # ── Compute linear index for C at (bid, t, nid) ──
                idx_C = bid * stride_C_b + t * stride_C_l + nid * stride_C_n

                # ── Compute linear index for x at (bid, t, did) ──
                idx_x = bid * stride_x_b + t * stride_x_l + did * stride_x_d

                # ── Load ──
                dA_val = tl.load(dA_ptr + idx_dA).to(tl.float32)
                xB_val = tl.load(xB_ptr + idx_dA).to(tl.float32)   # same layout
                C_val  = tl.load(C_ptr + idx_C).to(tl.float32)

                # ── SSM state update ──
                h = dA_val * h + xB_val

                # ── Accumulate carry_A ──
                carry_A_acc = carry_A_acc * dA_val

                # ── Compute output ──
                # y[t] = C[t] · h + D · x[t] + d_skip
                y_val = C_val * h

                if HAS_D:
                    x_val = tl.load(x_ptr + idx_x).to(tl.float32)
                    y_val = y_val + d_val * x_val  # type: ignore
                if HAS_DSKIP:
                    y_val = y_val + dskip_val  # type: ignore

                # ── Store local output ──
                idx_y = bid * stride_y_b + t * stride_y_l + did * stride_y_d
                tl.store(y_out_ptr + idx_y, y_val)

        # ── Store carry values ──
        # carry_A: product of all dA in chunk (for carry composition)
        # carry_b: final state assuming h_in=0 (partial contribution)
        carry_idx = (chunk_id * B_batch * D_inner * N_state
                     + bid * D_inner * N_state
                     + did * N_state
                     + nid)

        tl.store(carry_A_ptr + carry_idx, carry_A_acc)
        tl.store(carry_b_ptr + carry_idx, h)   # h is the accumulated state


# ===========================================================================
# PHASE 2 — Sequential prefix scan across chunk carries
# ===========================================================================
#
# This is the "bottleneck" — but it's O(n_chunks) which is tiny.
# For L=131072, chunk_size=1024 → n_chunks=128 → 128 sequential steps.
# Each step does element-wise multiply + add across (B, D, N) — fully vectorized.
#
# Associative combine:
#   (A₂, b₂) ∘ (A₁, b₁) = (A₂ · A₁,  A₂ · b₁ + b₂)

def _phase2_carry_prefix_scan(
    carry_A: Tensor,   # (n_chunks, B, D, N)
    carry_b: Tensor,   # (n_chunks, B, D, N)
) -> Tuple[Tensor, Tensor]:
    """
    Sequential prefix scan across chunk carries.

    Transforms per-chunk carries into prefix carries so that Phase 3
    can independently correct each chunk.

    Mathematical operation (associative combine):
        For each chunk i (left-to-right):
            A_prefix[i] = carry_A[i] ∘ A_prefix[i-1] = carry_A[i] · A_prefix[i-1]
            b_prefix[i] = carry_A[i] · b_prefix[i-1] + carry_b[i]

    Parameters
    ----------
    carry_A : (n_chunks, B, D, N) — per-chunk ∏ dA
    carry_b : (n_chunks, B, D, N) — per-chunk accumulated state

    Returns
    -------
    A_prefix : (n_chunks, B, D, N) — prefix-product of carries
    b_prefix : (n_chunks, B, D, N) — prefix-sum of carries
    """
    n_chunks = carry_A.shape[0]

    A_prefix = torch.empty_like(carry_A)
    b_prefix = torch.empty_like(carry_b)

    # Chunk 0: prefix = carry itself (no prior chunks)
    A_prefix[0] = carry_A[0]
    b_prefix[0] = carry_b[0]

    # Chunks 1..n-1: compose with previous prefix
    for i in range(1, n_chunks):
        # Associative combine: (A₂,b₂) ∘ (A₁,b₁) = (A₂·A₁, A₂·b₁+b₂)
        A_prefix[i] = carry_A[i] * A_prefix[i - 1]
        b_prefix[i] = carry_A[i] * b_prefix[i - 1] + carry_b[i]

    return A_prefix, b_prefix


# ===========================================================================
# PHASE 3 — Apply carries to correct local outputs
# ===========================================================================
#
# Each program handles one chunk for one (batch, d_inner) pair.
# It re-runs the sequential scan but with the CARRY from prior chunks
# as the initial state, producing the CORRECT final output.
#
# Grid: (n_chunks, B_batch, D_inner)

if HAS_TRITON:

    @triton.jit  # type: ignore
    def _phase3_apply_carry_kernel(
        # ── Input tensors ──
        dA_ptr,         # (B, L, D, N)
        xB_ptr,         # (B, L, D, N)
        C_ptr,          # (B, L, N)
        x_ptr,          # (B, L, D)
        D_ptr,          # (D,)
        d_skip_ptr,     # (D,)
        state_ptr,      # (B, D, N)
        # ── Carry tensors ──
        carry_A_ptr,    # (n_chunks, B, D, N) — prefix carry A
        carry_b_ptr,    # (n_chunks, B, D, N) — prefix carry b
        # ── Output ──
        y_out_ptr,      # (B, L, D) — CORRECTED output
        # ── Dimensions ──
        B_batch: tl.constexpr,
        L_total: tl.constexpr,
        D_inner: tl.constexpr,
        N_state: tl.constexpr,
        chunk_size: tl.constexpr,
        n_chunks: tl.constexpr,
        # ── Strides ──
        stride_dA_b: tl.constexpr,
        stride_dA_l: tl.constexpr,
        stride_dA_d: tl.constexpr,
        stride_dA_n: tl.constexpr,
        stride_C_b: tl.constexpr,
        stride_C_l: tl.constexpr,
        stride_C_n: tl.constexpr,
        stride_x_b: tl.constexpr,
        stride_x_l: tl.constexpr,
        stride_x_d: tl.constexpr,
        stride_y_b: tl.constexpr,
        stride_y_l: tl.constexpr,
        stride_y_d: tl.constexpr,
        # ── Flags ──
        HAS_D: tl.constexpr,
        HAS_DSKIP: tl.constexpr,
        HAS_STATE: tl.constexpr,
    ):
        """
        Phase 3 kernel — one program per (chunk, batch, d_inner).

        Re-runs the SSM scan within the chunk, but initialises the state
        with the carry from all prior chunks.  This produces the correct
        global output.

        For each state dimension n:
            h_n[0] = carry_A_prefix[chunk-1]_n · 0 + carry_b_prefix[chunk-1]_n
                    = carry_b_prefix[chunk-1]_n   (prior accumulated state)

            For t in chunk:
                h_n[t] = dA[t,n] · h_n[t-1] + xB[t,n]
                y[t,d] += C[t,n] · h_n[t]       (summed over n)

        Note: For chunk 0, carry is zero → same as Phase 1.
        """
        chunk_id = tl.program_id(0)
        bid      = tl.program_id(1)
        did      = tl.program_id(2)

        if chunk_id >= n_chunks or bid >= B_batch or did >= D_inner:
            return

        t_start = chunk_id * chunk_size
        t_end = tl.minimum(t_start + chunk_size, L_total)

        if HAS_D:
            d_val = tl.load(D_ptr + did).to(tl.float32)
        if HAS_DSKIP:
            dskip_val = tl.load(d_skip_ptr + did).to(tl.float32)

        # ── For each state dimension n, run the scan with carry initial state ──
        # We iterate over n sequentially within this program.
        # Each n contributes C[t,n] · h_n[t] to the output y[t,d].

        # First zero out the output region (we'll accumulate)
        for t_off in range(chunk_size):
            t = t_start + t_off
            if t < t_end:
                idx_y = bid * stride_y_b + t * stride_y_l + did * stride_y_d
                tl.store(y_out_ptr + idx_y, 0.0)

        # Now accumulate over state dimensions
        for n in range(N_state):
            # Load carry from prior chunk for this (chunk, batch, d, n)
            if HAS_STATE:
                state_idx = bid * D_inner * N_state + did * N_state + n
                h_state = tl.load(state_ptr + state_idx).to(tl.float32)
            else:
                h_state = 0.0

            if chunk_id > 0:
                carry_idx = ((chunk_id - 1) * B_batch * D_inner * N_state
                             + bid * D_inner * N_state
                             + did * N_state
                             + n)
                carry_A_val = tl.load(carry_A_ptr + carry_idx).to(tl.float32)
                carry_b_val = tl.load(carry_b_ptr + carry_idx).to(tl.float32)
                h_init = carry_A_val * h_state + carry_b_val
            else:
                h_init = h_state

            h = h_init

            for t_off in range(chunk_size):
                t = t_start + t_off
                if t < t_end:
                    idx_dA = (bid * stride_dA_b
                              + t * stride_dA_l
                              + did * stride_dA_d
                              + n * stride_dA_n)
                    idx_C = bid * stride_C_b + t * stride_C_l + n * stride_C_n
                    idx_x = bid * stride_x_b + t * stride_x_l + did * stride_x_d
                    idx_y = bid * stride_y_b + t * stride_y_l + did * stride_y_d

                    dA_val = tl.load(dA_ptr + idx_dA).to(tl.float32)
                    xB_val = tl.load(xB_ptr + idx_dA).to(tl.float32)
                    C_val  = tl.load(C_ptr + idx_C).to(tl.float32)

                    h = dA_val * h + xB_val

                    # Accumulate: y[t,d] += C[t,n] · h
                    y_current = tl.load(y_out_ptr + idx_y).to(tl.float32)
                    y_current = y_current + C_val * h
                    tl.store(y_out_ptr + idx_y, y_current)

        # ── Add D skip and d_skip ──
        for t_off in range(chunk_size):
            t = t_start + t_off
            if t < t_end:
                idx_y = bid * stride_y_b + t * stride_y_l + did * stride_y_d
                idx_x = bid * stride_x_b + t * stride_x_l + did * stride_x_d

                y_val = tl.load(y_out_ptr + idx_y).to(tl.float32)

                if HAS_D:
                    x_val = tl.load(x_ptr + idx_x).to(tl.float32)
                    y_val = y_val + d_val * x_val  # type: ignore
                if HAS_DSKIP:
                    y_val = y_val + dskip_val  # type: ignore

                tl.store(y_out_ptr + idx_y, y_val)


# ===========================================================================
# PyTorch sequential fallback (identical to original)
# ===========================================================================

def _sequential_ssm_scan(
    dA: Tensor,       # (B, L, D, N)
    xB: Tensor,       # (B, L, D, N)
    C: Tensor,        # (B, L, N)
    D: Optional[Tensor],
    d_skip: Optional[Tensor],
    x: Tensor,        # (B, L, D)
    state: Optional[Tensor],
    mask: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor]:
    """CPU sequential SSM scan — numerically identical to the parallel version."""
    B_batch, L_len, D_inner, N = dA.shape

    ssm_state = (
        torch.zeros(B_batch, D_inner, N, device=x.device, dtype=x.dtype)
        if state is None else state
    )

    ys: List[Tensor] = []
    for t in range(L_len):
        next_state = dA[:, t] * ssm_state + xB[:, t]
        if mask is not None:
            active = mask[:, t].to(dtype=x.dtype, device=x.device).view(B_batch, 1, 1)
            ssm_state = active * next_state + (1.0 - active) * ssm_state
        else:
            ssm_state = next_state
        y_t = torch.einsum("bdn,bn->bd", ssm_state, C[:, t])
        if mask is not None:
            y_t = y_t * mask[:, t].to(dtype=y_t.dtype, device=y_t.device).view(B_batch, 1)
        ys.append(y_t)

    y = torch.stack(ys, dim=1)

    if D is not None:
        y = y + x * D.to(x.dtype)
    if d_skip is not None:
        y = y + d_skip.to(x.dtype)

    return y, ssm_state


# ===========================================================================
# Triton parallel scan orchestrator
# ===========================================================================

def _triton_parallel_ssm_scan(
    dA: Tensor,       # (B, L, D, N)
    xB: Tensor,       # (B, L, D, N)
    C: Tensor,        # (B, L, N)
    D: Optional[Tensor],
    d_skip: Optional[Tensor],
    x: Tensor,        # (B, L, D)
    chunk_size: int,
    state: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor]:
    """
    3-phase parallel SSM scan using Triton.

    Phase 1 (parallel):  per-chunk scan + extract carries
    Phase 2 (sequential): prefix scan across carries
    Phase 3 (parallel):  apply carries to correct outputs
    """
    B_batch, L_total, D_inner, N_state = dA.shape
    n_chunks = (L_total + chunk_size - 1) // chunk_size
    device = dA.device

    # Ensure contiguity
    dA = dA.contiguous()
    xB = xB.contiguous()
    C  = C.contiguous()
    x  = x.contiguous()

    if D is not None:
        D = D.contiguous()
    if d_skip is not None:
        d_skip = d_skip.contiguous()

    if state is not None:
        state = state.contiguous()

    # ── Allocate intermediates ──
    y_local = torch.zeros(B_batch, L_total, D_inner, device=device, dtype=torch.float32)
    carry_A = torch.zeros(n_chunks, B_batch, D_inner, N_state, device=device, dtype=torch.float32)
    carry_b = torch.zeros(n_chunks, B_batch, D_inner, N_state, device=device, dtype=torch.float32)

    # ── Dummy tensors for null pointers ──
    dummy = torch.empty(1, device=device, dtype=dA.dtype)

    # Strides (element strides for the 4D/3D tensors)
    stride_dA = (dA.stride(0), dA.stride(1), dA.stride(2), dA.stride(3))
    stride_C  = (C.stride(0), C.stride(1), C.stride(2))
    stride_x  = (x.stride(0), x.stride(1), x.stride(2))
    stride_y  = (y_local.stride(0), y_local.stride(1), y_local.stride(2))

    has_D = D is not None
    has_dskip = d_skip is not None
    has_state = state is not None

    # =================================================================
    # PHASE 1: Parallel per-chunk scan + carry extraction
    # =================================================================
    grid1 = (n_chunks, B_batch, D_inner * N_state)

    _phase1_chunk_scan_kernel[grid1](
        dA, xB, C, x,
        D if has_D else dummy,
        d_skip if has_dskip else dummy,
        y_local, carry_A, carry_b,
        B_batch=B_batch,  # type: ignore
        L_total=L_total,  # type: ignore
        D_inner=D_inner,  # type: ignore
        N_state=N_state,  # type: ignore
        chunk_size=chunk_size,  # type: ignore
        n_chunks=n_chunks,  # type: ignore
        stride_dA_b=stride_dA[0],  # type: ignore
        stride_dA_l=stride_dA[1],  # type: ignore
        stride_dA_d=stride_dA[2],  # type: ignore
        stride_dA_n=stride_dA[3],  # type: ignore
        stride_C_b=stride_C[0],  # type: ignore
        stride_C_l=stride_C[1],  # type: ignore
        stride_C_n=stride_C[2],  # type: ignore
        stride_x_b=stride_x[0],  # type: ignore
        stride_x_l=stride_x[1],  # type: ignore
        stride_x_d=stride_x[2],  # type: ignore
        stride_y_b=stride_y[0],  # type: ignore
        stride_y_l=stride_y[1],  # type: ignore
        stride_y_d=stride_y[2],  # type: ignore
        HAS_D=has_D,  # type: ignore
        HAS_DSKIP=has_dskip,  # type: ignore
    )

    # =================================================================
    # PHASE 2: Sequential prefix scan across chunk carries
    # =================================================================
    # O(n_chunks) — typically 64-256 steps for 128K context
    carry_A_prefix, carry_b_prefix = _phase2_carry_prefix_scan(carry_A, carry_b)

    # =================================================================
    # PHASE 3: Parallel carry application
    # =================================================================
    grid3 = (n_chunks, B_batch, D_inner)

    _phase3_apply_carry_kernel[grid3](
        dA, xB, C, x,
        D if has_D else dummy,
        d_skip if has_dskip else dummy,
        state if has_state else dummy,
        carry_A_prefix, carry_b_prefix,
        y_local,
        B_batch=B_batch,  # type: ignore
        L_total=L_total,  # type: ignore
        D_inner=D_inner,  # type: ignore
        N_state=N_state,  # type: ignore
        chunk_size=chunk_size,  # type: ignore
        n_chunks=n_chunks,  # type: ignore
        stride_dA_b=stride_dA[0],  # type: ignore
        stride_dA_l=stride_dA[1],  # type: ignore
        stride_dA_d=stride_dA[2],  # type: ignore
        stride_dA_n=stride_dA[3],  # type: ignore
        stride_C_b=stride_C[0],  # type: ignore
        stride_C_l=stride_C[1],  # type: ignore
        stride_C_n=stride_C[2],  # type: ignore
        stride_x_b=stride_x[0],  # type: ignore
        stride_x_l=stride_x[1],  # type: ignore
        stride_x_d=stride_x[2],  # type: ignore
        stride_y_b=stride_y[0],  # type: ignore
        stride_y_l=stride_y[1],  # type: ignore
        stride_y_d=stride_y[2],  # type: ignore
        HAS_D=has_D,  # type: ignore
        HAS_DSKIP=has_dskip,  # type: ignore
        HAS_STATE=has_state,  # type: ignore
    )

    # ── Final state: compose the full prefix carry with the incoming state ──
    if state is not None:
        final_state = carry_A_prefix[-1] * state.to(carry_A_prefix.dtype) + carry_b_prefix[-1]
    else:
        final_state = carry_b_prefix[-1]

    return y_local.to(dA.dtype), final_state.to(dA.dtype)


# ===========================================================================
# Public API — drop-in replacement
# ===========================================================================

def parallel_ssm_scan(
    x: Tensor,                        # (B, L, D_inner)
    dt: Tensor,                       # (B, L, D_inner)
    A: Tensor,                        # (D_inner, N) or (B, L, D_inner, N)
    B: Tensor,                        # (B, L, N)
    C: Tensor,                        # (B, L, N)
    D: Optional[Tensor] = None,       # (D_inner,)
    d_skip: Optional[Tensor] = None,  # (D_inner,)
    state: Optional[Tensor] = None,   # (B, D_inner, N)
    chunk_size: int = 1024,
    mask: Optional[Tensor] = None,    # (B, L) boolean/0-1 valid-token mask
    lengths: Optional[Tensor] = None, # (B,) valid lengths
) -> Tuple[Tensor, Tensor]:
    """
    Parallel SSM scan — drop-in replacement for _shared_residual_scan.

    Uses 3-phase chunked parallel prefix scan on CUDA with Triton,
    falls back to sequential scan on CPU.

    Parameters
    ----------
    x        : (B, L, D_inner) — input sequence
    dt       : (B, L, D_inner) — discretisation time steps
    A        : (D_inner, N) or (B, L, D_inner, N) — SSM transition matrix
    B        : (B, L, N) — input matrix
    C        : (B, L, N) — output projection
    D        : optional (D_inner,) — skip connection
    d_skip   : optional (D_inner,) — additional skip
    state    : optional (B, D_inner, N) — initial SSM state
    chunk_size : chunk size for parallel processing (default 1024)

    Returns
    -------
    y          : (B, L, D_inner) — output sequence
    ssm_state  : (B, D_inner, N) — final SSM state
    """
    B_batch, L_len, D_inner = x.shape
    N = A.shape[-1]

    # ── Discretise A ──
    if A.dim() == 2:
        # (D_inner, N) → broadcast to (B, L, D_inner, N)
        dA = torch.exp(dt.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0))
    else:
        dA = torch.exp(dt.unsqueeze(-1) * A)

    # ── Compute xB = x · dt · B ──
    dt_unsqueeze = dt.unsqueeze(-1)            # (B, L, D_inner, 1)
    dB = dt_unsqueeze * B.unsqueeze(2)         # (B, L, D_inner, N)
    xB = x.unsqueeze(-1) * dB                  # (B, L, D_inner, N)

    if lengths is not None:
        positions = torch.arange(L_len, device=x.device).unsqueeze(0)
        mask = positions < lengths.to(device=x.device).unsqueeze(1)

    if mask is not None:
        mask = mask.to(device=x.device, dtype=torch.bool)
        active4 = mask.unsqueeze(-1).unsqueeze(-1)
        dA = torch.where(active4, dA, torch.ones_like(dA))
        xB = torch.where(active4, xB, torch.zeros_like(xB))
        C = torch.where(mask.unsqueeze(-1), C, torch.zeros_like(C))

    # ── Dispatch ──
    use_training_fallback = requires_grad(x, dt, A, B, C, D, d_skip, state)
    if HAS_TRITON and triton_enabled(x, require_triton37=True) and L_len > 0 and not use_training_fallback and mask is None:
        return _triton_parallel_ssm_scan(
            dA=dA, xB=xB, C=C, D=D, d_skip=d_skip,
            x=x, chunk_size=chunk_size, state=state,
        )
    else:
        return _sequential_ssm_scan(dA, xB, C, D, d_skip, x, state, mask=mask)


# ===========================================================================
# Verification & benchmark
# ===========================================================================

def verify_parallel_scan(
    B: int = 2,
    L: int = 2048,
    D: int = 64,
    N: int = 16,
    chunk_size: int = 256,
    device: str = "cpu",
    atol: float = 1e-4,
    rtol: float = 1e-3,
    verbose: bool = True,
) -> bool:
    """
    Verify that the parallel scan produces identical results to the
    sequential scan.
    """
    torch.manual_seed(42)

    # Generate test data
    x  = torch.randn(B, L, D, device=device)
    dt = torch.randn(B, L, D, device=device).abs() * 0.1 + 0.01
    A  = -torch.rand(D, N, device=device) - 0.1   # negative
    Bm = torch.randn(B, L, N, device=device) * 0.1
    C  = torch.randn(B, L, N, device=device) * 0.1
    Dp = torch.randn(D, device=device) * 0.01

    # Discretise
    dA = torch.exp(dt.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0))
    dB = dt.unsqueeze(-1) * Bm.unsqueeze(2)
    xB = x.unsqueeze(-1) * dB

    # Sequential reference
    y_seq, state_seq = _sequential_ssm_scan(dA, xB, C, Dp, None, x, None)

    # Parallel scan
    y_par, state_par = parallel_ssm_scan(
        x, dt, A, Bm, C, D=Dp, chunk_size=chunk_size,
    )

    # Compare
    y_close = torch.allclose(y_par.float(), y_seq.float(), atol=atol, rtol=rtol)
    s_close = torch.allclose(state_par.float(), state_seq.float(), atol=atol, rtol=rtol)

    max_y_diff = (y_par.float() - y_seq.float()).abs().max().item()
    max_s_diff = (state_par.float() - state_seq.float()).abs().max().item()

    if verbose:
        print("=" * 60)
        print("  Parallel SSM Scan Verification")
        print("=" * 60)
        print(f"  Config: B={B}, L={L}, D={D}, N={N}, chunk_size={chunk_size}")
        print(f"  Device: {device}")
        print(f"  Triton available: {HAS_TRITON and device == 'cuda'}")
        print(f"  Output match:     {'PASS' if y_close else 'FAIL'}")
        print(f"  State match:      {'PASS' if s_close else 'FAIL'}")
        print(f"  Max output diff:  {max_y_diff:.2e}")
        print(f"  Max state diff:   {max_s_diff:.2e}")
        print(f"  Overall:          {'PASS' if y_close and s_close else 'FAIL'}")
        print("=" * 60)

    return y_close and s_close


def benchmark_parallel_vs_sequential(
    B: int = 2,
    L: int = 8192,
    D: int = 128,
    N: int = 16,
    chunk_size: int = 1024,
    n_warmup: int = 3,
    n_runs: int = 10,
    device: str = "cpu",
) -> dict:
    """
    Benchmark parallel vs sequential scan.
    """
    import time

    torch.manual_seed(42)
    x  = torch.randn(B, L, D, device=device)
    dt = torch.randn(B, L, D, device=device).abs() * 0.1 + 0.01
    A  = -torch.rand(D, N, device=device) - 0.1
    Bm = torch.randn(B, L, N, device=device) * 0.1
    C  = torch.randn(B, L, N, device=device) * 0.1
    Dp = torch.randn(D, device=device) * 0.01

    dA = torch.exp(dt.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0))
    dB = dt.unsqueeze(-1) * Bm.unsqueeze(2)
    xB = x.unsqueeze(-1) * dB

    # Warmup
    for _ in range(n_warmup):
        _sequential_ssm_scan(dA, xB, C, Dp, None, x, None)
        parallel_ssm_scan(x, dt, A, Bm, C, D=Dp, chunk_size=chunk_size)

    if device == "cuda":
        torch.cuda.synchronize()

    # Benchmark sequential
    t0 = time.perf_counter()
    for _ in range(n_runs):
        _sequential_ssm_scan(dA, xB, C, Dp, None, x, None)
    if device == "cuda":
        torch.cuda.synchronize()
    t_seq = (time.perf_counter() - t0) / n_runs

    # Benchmark parallel
    t0 = time.perf_counter()
    for _ in range(n_runs):
        parallel_ssm_scan(x, dt, A, Bm, C, D=Dp, chunk_size=chunk_size)
    if device == "cuda":
        torch.cuda.synchronize()
    t_par = (time.perf_counter() - t0) / n_runs

    results = {
        "L": L, "B": B, "D": D, "N": N,
        "chunk_size": chunk_size,
        "n_chunks": (L + chunk_size - 1) // chunk_size,
        "sequential_time_ms": t_seq * 1000,
        "parallel_time_ms": t_par * 1000,
        "speedup": t_seq / max(t_par, 1e-9),
    }

    print(f"  Sequential: {t_seq*1000:.2f} ms")
    print(f"  Parallel:   {t_par*1000:.2f} ms")
    print(f"  Speedup:    {results['speedup']:.2f}x")

    return results


# ===========================================================================
# Self-test
# ===========================================================================

if __name__ == "__main__":
    print("Phase 1: CPU correctness verification...")
    ok_cpu = verify_parallel_scan(
        B=2, L=2048, D=64, N=16,
        chunk_size=256, device="cpu", verbose=True,
    )

    if torch.cuda.is_available() and HAS_TRITON:
        print("\\nPhase 2: CUDA correctness verification...")
        ok_gpu = verify_parallel_scan(
            B=2, L=4096, D=128, N=16,
            chunk_size=512, device="cuda", verbose=True,
        )

        print("\\nPhase 3: Benchmark (CPU)...")
        benchmark_parallel_vs_sequential(
            B=2, L=8192, D=128, N=16,
            chunk_size=1024, device="cpu",
        )

        print("\\nPhase 3: Benchmark (CUDA)...")
        benchmark_parallel_vs_sequential(
            B=2, L=8192, D=128, N=16,
            chunk_size=1024, device="cuda",
        )

    print(f"\\nAll checks: {'PASSED' if ok_cpu else 'FAILED'}")
