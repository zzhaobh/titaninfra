"""Allocation and tensor helpers that never initialize a process group."""

import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any


def materialize_full(value: Any) -> Any:
    """Gather FSDP or EP shards on their owning mesh. Leave plain tensors untouched."""
    full_tensor = getattr(value, "full_tensor", None)
    return full_tensor() if callable(full_tensor) else value


def worker_world_size() -> int | None:
    """Prefer the live process group, as TorchTitan does. An unallocated driver has no world size."""
    if sys.modules.get("torch.distributed") is not None:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return dist.get_world_size()
    value = os.environ.get("WORLD_SIZE")
    if value is None:
        return None
    try:
        size = int(value)
    except ValueError:
        raise ValueError(f"WORLD_SIZE={value!r} must be a positive integer trainer allocation") from None
    if size < 1:
        raise ValueError(f"WORLD_SIZE={value!r} must be a positive integer trainer allocation")
    return size


def require_activation_offload_device(field: str, *, stage: str) -> None:
    """Reject unsupported offload devices before the worker opens output."""
    import torch

    accelerator = torch.accelerator.current_accelerator()
    if (
        stage == "rl"
        or accelerator is None
        or accelerator.type != "cuda"
        or torch.version.hip is not None
        or not torch.cuda.is_available()
    ):
        raise ValueError(f"{field} requires ordinary CUDA Grain training on a CUDA device. Omit {field} otherwise.")
    if "LOCAL_RANK" in os.environ:
        from torchtitan.tools.utils import get_local_device

        # Respect single-device masks even for nonzero local ranks.
        device = get_local_device()
        if device.type != "cuda":
            raise ValueError(f"{field} requires a CUDA worker, got {device}. Omit {field} on this worker.")


@contextmanager
def symmetric_memory_device() -> Iterator[None]:
    """Check symmetric memory on the worker device before the engine binds it."""
    import torch

    if not torch.cuda.is_available():
        # Let TorchTitan reject unsupported configurations as usual.
        yield
        return
    from torchtitan.tools.utils import get_local_device

    # The launcher may mask even a nonzero rank to GPU 0.
    with torch.cuda.device(get_local_device()):
        yield
