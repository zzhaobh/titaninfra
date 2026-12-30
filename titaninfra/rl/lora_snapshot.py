"""Collective, bounded LoRA reference for a quiescent one-dimensional DTensor model.

This is an offline correctness check. Only rank zero receives a CPU snapshot.
It does not implement the multi-rank live weight-transfer protocol.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from itertools import pairwise
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, Replicate, Shard

from titaninfra.rl.lora_publication import MergedLoRAPublication, _audited_request, _from_native
from titaninfra.rl.weights.channel_plan import channel_agreement
from titaninfra.rl.weights.inkling_hf import compact_digest, tensor_digest

if TYPE_CHECKING:
    from titaninfra.config import LoRAConfig


def _layout(name: str, value: torch.Tensor, world: int) -> tuple[torch.Tensor, str, int | None]:
    """Validate physical shards before the first model collective."""
    shape = list(value.shape)
    axis = None
    if type(value) is DTensor:
        mesh = value.device_mesh
        if (
            mesh.ndim != 1
            or mesh.mesh.tolist() != list(range(world))
            or mesh.get_group() is not dist.group.WORLD
            or mesh.device_type != value.device.type
            or (str(dist.get_backend()), mesh.device_type) not in (("gloo", "cpu"), ("nccl", "cuda"))
        ):
            raise ValueError(f"{name}: expected a 1-D ordered WORLD mesh")
        (placement,) = value.placements
        if type(placement) is Shard:
            axis = placement.dim
            if not 0 <= axis < len(shape) or shape[axis] % world:
                raise ValueError(f"{name}: expected evenly sized shards")
            shape[axis] //= world
        elif type(placement) is not Replicate:
            raise ValueError(f"{name}: unsupported DTensor placement {placement}")
        local = value.detach().to_local()
        kind = str(placement)
    elif type(value) in (torch.Tensor, torch.nn.Parameter):
        local = value.detach()
        kind = "plain"
    else:
        raise ValueError(f"{name}: unsupported native tensor type")
    if (
        type(local) is not torch.Tensor
        or local.layout != torch.strided
        or local.device.type not in ("cpu", "cuda")
        or local.device != value.device
        or local.dtype not in (torch.float32, torch.bfloat16)
        or local.dtype != value.dtype
        or list(local.shape) != shape
        or not local.numel()
        or not local.is_contiguous()
        or not local.isfinite().all().item()
    ):
        raise ValueError(f"{name}: invalid, nonfinite or unsupported local LoRA storage")
    return local, kind, axis


def _plan(model, audit: dict, budget: int) -> tuple[dict, set[str], dict, list]:
    if type(budget) is not int or budget <= 0:
        raise ValueError("An explicit positive max_native_bytes budget is required")
    params = dict(model.named_parameters(remove_duplicate=False))
    persistent = {
        f"{path}.{key}" if path else key: value
        for path, module in model.named_modules(remove_duplicate=False)
        for key, value in module.named_buffers(recurse=False, remove_duplicate=False)
        if key not in module._non_persistent_buffers_set
    }
    live = params | persistent
    if sum(t.numel() * t.element_size() for t in live.values()) > budget:
        raise ValueError("LoRA native snapshot exceeds max_native_bytes")
    state = model.state_dict(keep_vars=True)
    if state.keys() != live.keys() or any(t is not live[name] for name, t in state.items()):
        raise ValueError("LoRA snapshot requires a direct persistent state dict")
    owners = {}
    spans = []
    leaves = {}
    layout = []
    sharded = False
    for name, value in state.items():
        owner = owners.setdefault(id(value), name)
        if owner != name:
            if (owner in params) != (name in params):
                raise ValueError("Overlapping parameter and buffer roles")
            leaves[owner].append(name)
            layout.append((name, owner))
            continue
        leaves[name] = [name]
        local, kind, axis = _layout(name, value, dist.get_world_size())
        sharded |= axis is not None
        spans.append((str(local.device), local.data_ptr(), local.data_ptr() + local.nbytes))
        # A full_tensor() of Replicate returns the caller's own value. Bind
        # actual replica contents, not only placement, before accepting it.
        replica = tensor_digest(local) if axis is None else None
        layout.append(
            (name, tuple(value.shape), tuple(value.stride()), str(value.dtype), value.device.type, kind, replica)
        )
    if any(a[0] == b[0] and a[2] > b[1] for a, b in pairwise(sorted(spans))):
        raise ValueError("Distinct LoRA leaves overlap physical storage")
    if not sharded:
        raise ValueError("No sharded DTensor in the requested LoRA snapshot")
    if not set(audit["trainable_paths"]) <= params.keys():
        raise ValueError("LoRA trainable inventory differs from the live model")
    return state, set(persistent), leaves, layout


def _base_inventory(base, state, audit) -> None:
    factors = {
        f"{path + '.' if path else ''}{factor}.weight"
        for path in audit["resolved_paths"]
        for factor in ("lora_a", "lora_b")
    }
    if base is None or base.keys() != state.keys() - factors:
        raise ValueError("Missing or extra native LoRA base entries on rank zero")
    storage = {}
    for name, value in base.items():
        if (
            type(value) is not torch.Tensor
            or value.device.type != "cpu"
            or value.layout != torch.strided
            or value.shape != state[name].shape
            or value.dtype != state[name].dtype
        ):
            raise ValueError(f"{name}: rank zero needs the original full CPU base")
        if storage.setdefault(value.data_ptr(), id(state[name])) != id(state[name]):
            raise ValueError(f"{name}: shared base storage disagrees with trainer aliases")


@torch.no_grad()
def sharded_lora_publication(
    model: torch.nn.Module,
    lora: LoRAConfig,
    *,
    optimizers: Any,
    base: Mapping[str, torch.Tensor] | None,
    base_sha256: str,
    version: int,
    adapter: Any,
    expected_hf_keys: Iterable[str],
    transfer_dtype: torch.dtype,
    max_native_bytes: int,
) -> MergedLoRAPublication | None:
    """Call on every WORLD rank at the same committed barrier.

    Rank zero supplies the independently pinned CPU base (possibly mmap-backed)
    and a component-invertible HF adapter. Pass base=None elsewhere. The
    explicit budget bounds logical native state bytes including aliases and
    factors, not the caller's base or the largest component's temporary work.
    Replicated tensors, aliases and placement must agree on every trainer.
    """
    if not dist.is_initialized() or dist.get_world_size() < 2:
        raise RuntimeError("Distributed LoRA snapshot requires multiple WORLD ranks")
    owner = dist.get_rank() == 0
    with channel_agreement("LoRA snapshot preflight"):
        audit, expected = _audited_request(model, lora, optimizers, version, expected_hf_keys, transfer_dtype)
        state, buffers, leaves, layout = _plan(model, audit, max_native_bytes)
        if owner:
            _base_inventory(base, state, audit)
        elif base is not None:
            raise ValueError("Only rank zero may provide the full LoRA base")
        plan = compact_digest(
            [
                layout,
                sorted(buffers),
                audit,
                lora.model_dump(mode="json"),
                base_sha256,
                version,
                expected,
                str(transfer_dtype),
                max_native_bytes,
            ]
        )
    plans = [None] * dist.get_world_size()
    dist.all_gather_object(plans, plan)
    if len(set(plans)) != 1:
        raise ValueError("LoRA snapshot ranks disagree on layout, replica contents or publication identity")

    mutable = buffers | set(audit["trainable_paths"])
    # Gathering aliases next to their owner must not reorder the HF stream.
    native = dict.fromkeys(state) if owner else {}
    for name, aliases in leaves.items():
        # No rank enters the next tensor collective until all trainers have
        # finished this leaf, including the owner's frozen-value comparison.
        with channel_agreement(f"LoRA snapshot {name}"):
            value = state[name]
            full = value.full_tensor() if type(value) is DTensor else value
            if owner:
                if name in mutable:
                    data = full.detach().cpu()
                else:
                    # Retain the caller's pinned base reference only after an
                    # exact comparison. Never build a second gathered base.
                    data = base[name]
                    if (
                        full.dtype != data.dtype
                        or full.shape != data.shape
                        or tensor_digest(full) != tensor_digest(data)
                    ):
                        raise ValueError(f"{name}: changed frozen LoRA base")
                for key in aliases:
                    native[key] = data
                del data
            del full

    result = None
    with channel_agreement("LoRA reference merge"):
        if owner:
            result = _from_native(
                native,
                lora,
                audit=audit,
                buffers=buffers,
                base=base,
                base_sha256=base_sha256,
                version=version,
                adapter=adapter,
                expected=expected,
                transfer_dtype=transfer_dtype,
                componentwise=True,
            )
    return result
