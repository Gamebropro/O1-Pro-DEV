from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

import torch
from torch import Tensor

try:
    import triton

    HAS_TRITON = True
except ImportError:
    triton = None
    HAS_TRITON = False


@dataclass(frozen=True)
class KernelRuntimeInfo:
    has_cuda: bool
    has_triton: bool
    triton_version: str
    triton_is_37: bool
    device_name: str
    capability: tuple[int, int]
    preferred_dtype: torch.dtype
    cache_dir: str
    triton_home: str


def _parse_version(version: str) -> tuple[int, int]:
    parts = []
    for item in version.split(".")[:2]:
        digits = "".join(ch for ch in item if ch.isdigit())
        parts.append(int(digits or 0))
    while len(parts) < 2:
        parts.append(0)
    return parts[0], parts[1]


@lru_cache(maxsize=1)
def get_runtime_info() -> KernelRuntimeInfo:
    has_cuda = torch.cuda.is_available()
    version = getattr(triton, "__version__", "0.0") if HAS_TRITON else "0.0"
    major_minor = _parse_version(version)

    if has_cuda:
        capability = torch.cuda.get_device_capability()
        device_name = torch.cuda.get_device_name()
        preferred_dtype = torch.bfloat16 if capability[0] >= 8 else torch.float16
    else:
        capability = (0, 0)
        device_name = "cpu"
        preferred_dtype = torch.float32

    return KernelRuntimeInfo(
        has_cuda=has_cuda,
        has_triton=HAS_TRITON,
        triton_version=version,
        triton_is_37=major_minor >= (3, 7),
        device_name=device_name,
        capability=capability,
        preferred_dtype=preferred_dtype,
        cache_dir=os.environ.get("TRITON_CACHE_DIR", ""),
        triton_home=os.environ.get("TRITON_HOME", ""),
    )


def requires_grad(*tensors: Optional[Tensor]) -> bool:
    return any(t is not None and isinstance(t, Tensor) and t.requires_grad for t in tensors)


def triton_enabled(*tensors: Optional[Tensor], require_triton37: bool = False) -> bool:
    if os.environ.get("O1_PRO_DISABLE_TRITON", "0") == "1":
        return False
    if not HAS_TRITON:
        return False
    if require_triton37 and not get_runtime_info().triton_is_37:
        return False
    return any(t is not None and isinstance(t, Tensor) and t.is_cuda for t in tensors)


def allow_training_triton(kernel_name: str, default: bool = True) -> bool:
    key = f"O1_PRO_TRITON_TRAINING_{kernel_name.upper()}"
    value = os.environ.get(key, os.environ.get("O1_PRO_TRITON_TRAINING", "1" if default else "0"))
    return value == "1"


def contiguous_last_dim(x: Tensor) -> Tensor:
    return x if x.is_contiguous() else x.contiguous()


def configure_cuda_backends() -> None:
    if not torch.cuda.is_available():
        return
    capability = torch.cuda.get_device_capability()
    torch.backends.cuda.matmul.allow_tf32 = capability[0] >= 8
    torch.backends.cudnn.allow_tf32 = capability[0] >= 8
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)

