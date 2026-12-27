"""Check Kimi optimizer ownership once after the training engine is bound."""

from __future__ import annotations

from collections import Counter


def optimizer_receipt(optimizers) -> dict:
    """Record metadata for the verified compute views without copying any weights."""
    from titaninfra.optimizers.kimi_vl_dist_muon import KimiVLDistMuon, kimi_vl_parameter_inventory

    inventory = kimi_vl_parameter_inventory()
    owners = {}
    groups = []
    for leaf in optimizers:
        muon = isinstance(leaf, KimiVLDistMuon)
        for group in leaf.param_groups:
            names = group["param_names"]
            shapes = Counter()
            for name, param in zip(names, group["params"], strict=True):
                entry = inventory[name]
                if name in owners or not param.requires_grad or (entry.role in ("dense", "expert")) != muon:
                    raise ValueError(f"Incorrect Kimi optimizer ownership for {name}")
                owners[name] = entry.role
                if muon:
                    shape = leaf._compute_shapes[name]
                    if shape[0]:
                        shapes[str(shape)] += 1
            groups.append({
                "type": type(leaf).__name__,
                "initial_lr": float(group.get("initial_lr", group["lr"])),
                "weight_decay": float(group["weight_decay"]),
                "betas": group.get("betas"),
                "ns_steps": group.get("ns_steps"),
                "names": list(names),
                "local_compute_shapes": dict(shapes),
            })
    if owners.keys() != {name for name, entry in inventory.items() if entry.role != "vision"}:
        raise ValueError("Kimi optimizer does not cover the exact trainable inventory")
    return {"roles": dict(Counter(owners.values())), "groups": groups}
