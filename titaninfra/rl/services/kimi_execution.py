"""Check Kimi optimizer ownership once after the training engine is bound."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from titaninfra.optimizers.kimi_vl_dist_muon_container import KimiVLDistMuonContainer


def optimizer_receipt(optimizers: KimiVLDistMuonContainer) -> dict:
    """Record metadata for the verified compute views without copying any weights."""
    import torch
    from torchtitan.components.optim import AdamW

    from titaninfra.optimizers._dist_muon_matrix import canonical_parameters
    from titaninfra.optimizers.dist_muon_core import DistMuon
    from titaninfra.optimizers.kimi_vl_dist_muon import kimi_vl_parameter_inventory

    inventory = kimi_vl_parameter_inventory()
    (model,) = optimizers.model_parts
    bound = canonical_parameters(model, label="Kimi")
    if bound.keys() != inventory.keys() or any(
        param.requires_grad == (inventory[name].role == "vision") for name, param in bound.items()
    ):
        raise ValueError("Kimi optimizer requires the complete language model and frozen vision encoder")
    owners = {}
    groups = []
    for optimizer_index, leaf in enumerate(optimizers):
        muon = isinstance(leaf, DistMuon)
        settings = {}
        if muon:
            if (
                leaf.dist_muon_layout != "kimi_vl" or leaf.ns_backend != "titaninfra"
                or leaf.compile_ns is not False or leaf.ns_dtype != torch.bfloat16
            ):
                raise ValueError("Kimi optimizer requires the kimi_vl layout and eager TitanInfra BF16 Newton-Schulz")
            settings = {
                "dist_muon_layout": leaf.dist_muon_layout,
                "ns_backend": leaf.ns_backend,
                "compile_ns": leaf.compile_ns,
                "ns_dtype": "bf16",
            }
        elif not isinstance(leaf, AdamW):
            raise ValueError("Unexpected Kimi optimizer type")
        for group_index, group in enumerate(leaf.param_groups):
            names = group["param_names"]
            shapes = Counter()
            for name, param in zip(names, group["params"], strict=True):
                if name in owners or bound.get(name) is not param or not param.requires_grad:
                    raise ValueError(f"Incorrect Kimi optimizer ownership for {name}")
                entry = inventory[name]
                if (entry.role in ("dense", "expert")) != muon:
                    raise ValueError(f"Incorrect Kimi optimizer role for {name}")
                owners[name] = entry.role
                if muon:
                    shape = leaf._compute_shapes[name]
                    expected = (entry.local_shape,) if entry.expert else (entry.shape, (0, *entry.shape[1:]))
                    if shape not in expected:
                        raise ValueError(f"Incomplete Kimi compute matrices for {name}")
                    if shape[0]:
                        shapes[str(shape)] += 1
            groups.append({
                # Preserve the historical benchmark wire tag independently of the live class.
                "type": "KimiVLDistMuon" if muon else "AdamW",
                "optimizer_type": "DistMuon" if muon else "AdamW",
                "optimizer_index": optimizer_index,
                "group_index": group_index,
                **settings,
                "initial_lr": float(group.get("initial_lr", group["lr"])),
                "lr": float(group["lr"]),
                "weight_decay": float(group["weight_decay"]),
                "betas": group.get("betas"),
                "eps": group.get("eps"),
                "momentum": group.get("momentum"),
                "nesterov": group.get("nesterov"),
                "ns_steps": group.get("ns_steps"),
                "names": list(names),
                "local_compute_shapes": dict(shapes),
            })
    if owners.keys() != {name for name, entry in inventory.items() if entry.role != "vision"}:
        raise ValueError("Kimi optimizer does not cover the exact trainable inventory")
    return {
        "execution_source": "bound_engine",
        "roles": dict(Counter(owners.values())),
        "frozen_vision": len(bound) - len(owners),
        "groups": groups,
    }
