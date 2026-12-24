"""Discover an awarded allocation at launch. Offline planning takes an explicit cluster."""

import os

from titaninfra.config import ClusterConfig


def torchrun_cluster() -> ClusterConfig:
    """Bind homogeneous workers on this launch or elastic rejoin."""
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_WORLD_SIZE", world))
    if world < 1 or local < 1 or world % local:
        raise ValueError("Expected homogeneous pods with LOCAL_WORLD_SIZE dividing WORLD_SIZE")
    return ClusterConfig(nodes=world // local, gpus_per_node=local)


def controller_gpu_count() -> int:
    """Respect the single-host launcher's GPU grant within the controller's visible mask."""
    if "LOCAL_RANK" in os.environ or os.environ.get("WORLD_SIZE", "1") != "1":
        raise ValueError("Launch GRPO once per job with launch_multinode.sh --controller")
    grant = os.environ.get("NPROC_PER_NODE", "gpu")
    all_visible = grant in {"gpu", "auto"}
    if not all_visible and not (grant.isascii() and grant.isdecimal() and not grant.startswith("0")):
        raise ValueError("Controller NPROC_PER_NODE must be a positive GPU count, gpu or auto")

    import torch

    visible = torch.cuda.device_count()
    if all_visible:
        return visible
    count = int(grant)
    if count > visible:
        raise ValueError(f"Controller NPROC_PER_NODE={count} exceeds the {visible} visible GPUs")
    return count
