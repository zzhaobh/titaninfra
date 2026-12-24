"""Registry mapping operator names to reference and custom implementations.

Every KernelSpec contains a PyTorch reference used by default and an optional
Triton, Helion, or torch.compile implementation. get_kernel selects the custom
implementation only when explicitly enabled. Unavailable requests fail before
training. This module has no TorchTitan dependency.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class KernelSpec:
    """Dual implementations and parity metadata for one operator.

    pytorch_ref is the always-available oracle and default path. custom_impl is
    optional; None means only the reference exists. rtol/atol define parity
    tolerances, and min_cuda_capability specifies the required hardware.
    """

    name: str
    pytorch_ref: Callable
    custom_impl: Callable | None = None
    rtol: float = 1e-2
    atol: float = 1e-2
    min_cuda_capability: tuple[int, int] = (9, 0)


_REGISTRY: dict[str, KernelSpec] = {}


def register_kernel(spec: KernelSpec) -> None:
    """Register a kernel once, rejecting duplicate names and silent overrides."""
    if spec.name in _REGISTRY:
        raise ValueError(f"kernel '{spec.name}' 已注册，不允许重复注册（防静默覆盖）")
    _REGISTRY[spec.name] = spec


def is_registered(name: str) -> bool:
    return name in _REGISTRY


def list_kernels() -> list[str]:
    return sorted(_REGISTRY.keys())


def get_spec(name: str) -> KernelSpec:
    if name not in _REGISTRY:
        raise KeyError(f"kernel '{name}' 未注册。已注册：{list_kernels()}")
    return _REGISTRY[name]


def _has_cuda_capability(major: int, minor: int, device: torch.device | None = None) -> bool:
    """Check the worker's assigned device, including before torch.cuda.set_device."""
    import torch

    if (device is not None and device.type != "cuda") or torch.version.hip is not None or not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability(device) >= (major, minor)


def get_kernel(name: str, enabled: list[str] | None, *, device: torch.device | None = None) -> Callable:
    """Resolve the native reference unless the caller explicitly requires a custom kernel."""
    spec = get_spec(name)
    if not enabled or name not in enabled:
        return spec.pytorch_ref
    if not callable(spec.custom_impl) or spec.custom_impl is spec.pytorch_ref:
        raise ValueError(
            f"model.kernel_impls requested {name!r}, but its custom implementation is unavailable. "
            "Install its dependencies or remove the name to keep the native implementation."
        )
    major, minor = spec.min_cuda_capability
    if not _has_cuda_capability(major, minor, device):
        raise ValueError(
            f"model.kernel_impls requested {name!r}, which requires CUDA capability >= {major}.{minor}. "
            "Remove the name to keep the native implementation."
        )
    return spec.custom_impl
