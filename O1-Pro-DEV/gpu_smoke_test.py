#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from kernels import get_runtime_info
from kernels.fused_cross_entropy import fast_cross_entropy_loss
from kernels.fused_rmsnorm import fused_rms_norm_gated
from kernels.fused_rope import fused_rope
from kernels.fused_swiglu import fused_swiglu
from kernels.grouped_gemm import grouped_gemm_forward
from kernels.parallel_ssm_scan import parallel_ssm_scan
from model.attnres_kimi_triton import verify_block_attnres
from model.mamba3_rp import Mamba3RP, Mamba3RPConfig


def _assert_close(name: str, actual: torch.Tensor, expected: torch.Tensor, atol: float = 2e-3, rtol: float = 2e-3) -> None:
    if not torch.allclose(actual.float(), expected.float(), atol=atol, rtol=rtol):
        diff = (actual.float() - expected.float()).abs().max().item()
        raise AssertionError(f"{name} mismatch: max_diff={diff:.6e}")


def test_cross_entropy(device: torch.device) -> None:
    logits = torch.randn(17, 257, device=device, dtype=torch.float32, requires_grad=True)
    labels = torch.randint(0, 257, (17,), device=device)
    labels[0] = 0
    loss = fast_cross_entropy_loss(logits, labels, softcap=30.0, ignore_index=0)
    ref = F.cross_entropy(30.0 * torch.tanh(logits / 30.0), labels, ignore_index=0)
    _assert_close("fused_cross_entropy", loss, ref, atol=1e-5, rtol=1e-5)
    loss.backward()
    if logits.grad is None or not torch.isfinite(logits.grad).all():
        raise AssertionError("fused_cross_entropy gradient is invalid")


def test_rmsnorm(device: torch.device) -> None:
    x = torch.randn(4, 9, 64, device=device, dtype=torch.float32, requires_grad=True)
    weight = torch.randn(64, device=device, dtype=torch.float32, requires_grad=True)
    gate = torch.randn(64, device=device, dtype=torch.float32, requires_grad=True)
    y = fused_rms_norm_gated(x, weight, gate, 1e-5)
    inv = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + 1e-5)
    ref = torch.sigmoid(gate) * (x.float() * inv * weight) + (1.0 - torch.sigmoid(gate)) * x
    _assert_close("fused_rms_norm_gated", y, ref)
    y.sum().backward()
    if gate.grad is None or weight.grad is None or x.grad is None:
        raise AssertionError("fused_rms_norm_gated missing gradient")


def test_swiglu(device: torch.device) -> None:
    e = torch.randn(8, 64, device=device, dtype=torch.float32, requires_grad=True)
    g = torch.randn(8, 64, device=device, dtype=torch.float32, requires_grad=True)
    y = fused_swiglu(e, g)
    ref = F.silu(e) * g
    _assert_close("fused_swiglu", y, ref)
    y.sum().backward()
    if e.grad is None or g.grad is None:
        raise AssertionError("fused_swiglu missing gradient")


def test_rope(device: torch.device) -> None:
    q = torch.randn(2, 7, 3, 32, device=device, dtype=torch.float32, requires_grad=True)
    k = torch.randn(2, 7, 3, 32, device=device, dtype=torch.float32, requires_grad=True)
    inv_freq = 1.0 / (10000 ** (torch.arange(0, 32, 2, device=device, dtype=torch.float32) / 32))
    pos = torch.arange(64, device=device, dtype=torch.float32)
    angles = torch.outer(pos, inv_freq)
    cos = torch.cos(angles)
    sin = torch.sin(angles)
    q_rot, k_rot = fused_rope(q, k, cos, sin, offset=3)
    q_ref, k_ref = fused_rope(q.detach(), k.detach(), cos, sin, offset=3)
    _assert_close("fused_rope_q", q_rot, q_ref)
    _assert_close("fused_rope_k", k_rot, k_ref)
    (q_rot.sum() + k_rot.sum()).backward()
    if q.grad is None or k.grad is None:
        raise AssertionError("fused_rope missing gradient")


def test_grouped_gemm(device: torch.device) -> None:
    x = torch.randn(11, 16, device=device, dtype=torch.float32, requires_grad=True)
    w = torch.randn(4, 16, 24, device=device, dtype=torch.float32, requires_grad=True)
    idx = torch.randint(0, 4, (11,), device=device)
    topk = torch.rand(11, device=device, dtype=torch.float32, requires_grad=True)
    y = grouped_gemm_forward(x, w, idx, topk, fuse_mul_post=True)
    ref = torch.stack([(x[i] @ w[idx[i]]) * topk[i] for i in range(x.shape[0])], dim=0)
    _assert_close("grouped_gemm", y, ref)
    y.sum().backward()
    if x.grad is None or w.grad is None or topk.grad is None:
        raise AssertionError("grouped_gemm missing gradient")


def test_ssm_scan(device: torch.device) -> None:
    x = torch.randn(2, 13, 8, device=device, dtype=torch.float32, requires_grad=True)
    dt = torch.rand(2, 13, 8, device=device, dtype=torch.float32, requires_grad=True) * 0.05 + 0.01
    A = -torch.rand(8, 4, device=device, dtype=torch.float32, requires_grad=True)
    B = torch.randn(2, 13, 4, device=device, dtype=torch.float32, requires_grad=True) * 0.1
    C = torch.randn(2, 13, 4, device=device, dtype=torch.float32, requires_grad=True) * 0.1
    D = torch.randn(8, device=device, dtype=torch.float32, requires_grad=True) * 0.01
    lengths = torch.tensor([13, 7], device=device)
    y, state = parallel_ssm_scan(x, dt, A, B, C, D=D, lengths=lengths, chunk_size=4)
    if y.shape != x.shape or state.shape != (2, 8, 4):
        raise AssertionError("parallel_ssm_scan returned wrong shapes")
    (y.float().sum() + state.float().sum()).backward()


def test_model(device: torch.device) -> None:
    config = Mamba3RPConfig(
        d_model=32,
        n_layer=2,
        d_state=4,
        d_conv=3,
        expand=1,
        n_mimo_paths=2,
        n_experts=4,
        n_active_experts=2,
        use_attnres=True,
        block_size=1,
        use_gradient_checkpointing=False,
        vocab_size=128,
        dropout=0.0,
        ledger_dropout=0.0,
        privacy_sigma=0.0,
    )
    model = Mamba3RP(config).to(device)
    model.train()
    ids = torch.randint(1, config.vocab_size, (2, 8), device=device)
    out = model(ids, labels=ids)
    if "loss" not in out or not torch.isfinite(out["loss"]):
        raise AssertionError("model loss is invalid")
    out["loss"].backward()
    missing = [name for name, param in model.named_parameters() if param.requires_grad and param.grad is None]
    allowed = [
        name for name in missing
        if "moe_router" in name or "moe_layer.experts" in name
    ]
    if len(allowed) != len(missing):
        raise AssertionError(f"model missing gradients: {missing[:12]}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--strict-triton37", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("TRITON_HOME", str(ROOT / ".triton_home"))
    os.environ.setdefault("TRITON_CACHE_DIR", str(ROOT / ".triton_cache"))
    os.environ.setdefault("TEMP", str(ROOT / ".tmp"))
    os.environ.setdefault("TMP", str(ROOT / ".tmp"))
    Path(os.environ["TRITON_HOME"]).mkdir(parents=True, exist_ok=True)
    Path(os.environ["TRITON_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)
    Path(os.environ["TEMP"]).mkdir(parents=True, exist_ok=True)

    info = get_runtime_info()
    print(f"torch={torch.__version__}")
    print(f"cuda_available={torch.cuda.is_available()}")
    print(f"device={info.device_name}")
    print(f"capability={info.capability}")
    print(f"triton={info.triton_version}")
    print(f"triton_is_37={info.triton_is_37}")

    if args.strict_triton37 and not info.triton_is_37:
        raise RuntimeError("Triton 3.7 is required but not active.")

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    test_cross_entropy(device)
    test_rmsnorm(device)
    test_swiglu(device)
    test_rope(device)
    test_grouped_gemm(device)
    test_ssm_scan(device)
    if not verify_block_attnres(n_layers=4, d_model=32, block_size=2, B=2, T=8, device=str(device), verbose=False):
        raise AssertionError("BlockAttentionResiduals verification failed")
    test_model(device)
    print("ALL_SMOKE_TESTS_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
