"""Read the existing trainer allocation without initializing distributed state."""

import os
import sys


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
