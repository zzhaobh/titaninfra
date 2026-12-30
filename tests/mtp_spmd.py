"""Single-process CPU mesh for explicit MTP preprocessing and training tests."""

from collections.abc import Iterator

import pytest
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torchtitan.distributed.spmd_types import set_current_spmd_mesh


@pytest.fixture
def mtp_mesh() -> Iterator[DeviceMesh]:
    """Match TorchTitan's dense forward/backward axes, including singleton axes."""
    if dist.is_initialized():
        raise RuntimeError("MTP CPU tests require an isolated default process group")
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cpu", (1, 1, 1), mesh_dim_names=("dp", "cp", "tp"))
        with set_current_spmd_mesh(mesh):
            yield mesh
    finally:
        dist.destroy_process_group()
