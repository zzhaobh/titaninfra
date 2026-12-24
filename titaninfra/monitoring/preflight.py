"""Small, fixed-schema evidence for an admitted launch. Never export the plan or worker records."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from titaninfra.planning.verification import GROUP_AXES

if TYPE_CHECKING:
    from titaninfra.config import ModelConfig, RLConfig, TrainConfig
    from titaninfra.monitoring.lifecycle import RunIdentity
    from titaninfra.planning.plan import Candidate


def plan_record(candidate: Candidate, model: ModelConfig, train: TrainConfig, *, rl: RLConfig | None = None) -> dict:
    """Keep automatic sentinels alongside the selected candidate. No recipe, checks or tensor inventories."""
    allocation, mesh, inputs = candidate.allocation, candidate.mesh, candidate.inputs
    if not candidate.valid or allocation is None or mesh is None or inputs is None:
        raise ValueError("Expected an admitted preflight candidate")
    requested = {key: getattr(model, key) for key in ("dp_replicate", "dp_shard", "tp", "cp", "pp", "ep")}
    requested.update(global_batch_size=train.global_batch_size, local_batch_size=train.local_batch_size)
    if rl is not None:
        requested.update(
            placement=rl.resources.placement,
            trainer_gpus=rl.resources.trainer_gpus,
            generator_gpus=rl.resources.generator_gpus,
        )
    resolved = {
        "nodes": candidate.nodes,
        "trainer_gpus": len(allocation.trainer_device_ids),
        "generator_gpus": len(allocation.generator_device_ids),
        "allocated_gpus": allocation.allocated_gpu_count,
        "placement": allocation.placement,
        "mesh": {key: getattr(mesh, key) for key in GROUP_AXES if key != "loss"},
        "input_kind": inputs.kind,
        "pending_checks": len(candidate.pending),
    }
    for key in ("token_target", "rollout_slots", "rows_per_step", "gradient_accumulation_steps"):
        if (value := getattr(inputs, key)) is not None:
            resolved[key] = value
    return {"requested": requested, "resolved": resolved, "observed": None}


def observed_mesh(groups: dict, *, verified_ranks: int) -> dict:
    """Only export widths. Ordinary observations cover one rank, RL requires all trainer ranks."""
    return {
        "verified_trainer_ranks": verified_ranks,
        "group_sizes": {key: len(groups[key]) for key in GROUP_AXES},
    }


def _worker_records(identity: RunIdentity, role: str):
    """Read only this single-host attempt's initialized actors, after all startup calls returned."""
    label = "trainer" if role == "trainer" else "generator-*"
    for path in identity.paths.workers.glob(f"*/{label}/*/run.json"):
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise ValueError(f"Unreadable {role} startup evidence") from None
        if (
            not isinstance(row, dict)
            or row.get("role") != role
            or row.get("status") != "ready"
            or row.get("run_id") != identity.run_id
            or row.get("task") != identity.task
            or type(row.get("attempt")) is not int
            or row["attempt"] != identity.attempt
            or row.get("config_digest") != identity.config_digest
            or type(row.get("rank")) is not int
        ):
            raise ValueError(f"Invalid {role} startup evidence for this attempt")
        yield row


def verify_rl_workers(candidate: Candidate, identity: RunIdentity, topology: dict, devices: dict[int, str]) -> dict:
    """Join Monarch's ordered role assignments with per-actor evidence before any update.

    The generator factory checks both the worker and server mask against its
    assigned device and requires one visible CUDA device. A successful server
    start records ownership independently for each replica. Trainer workers
    additionally report their actual ordered engine groups and current device.
    Host masks remain local, even when CUDA identifies devices by UUID.
    """
    allocation, mesh = candidate.allocation, candidate.mesh
    if mesh is None or allocation is None or not isinstance(topology, dict):
        raise ValueError("Missing RL allocation or runtime topology")
    trainers = [devices[i] for i in allocation.trainer_device_ids]
    generators = [devices[i] for i in allocation.generator_device_ids]
    if (
        topology.get("trainer_device_ids") != trainers
        or topology.get("generator_device_ids") != generators
        or len(set(trainers + generators)) != allocation.allocated_gpu_count
    ):
        raise ValueError("Monarch device order disagrees with the admitted role mapping")

    ranks: set[int] = set()
    layouts = []
    for row in _worker_records(identity, "trainer"):
        rank, placement = row["rank"], row.get("trainer_placement")
        if (
            rank in ranks
            or not 0 <= rank < len(trainers)
            or not isinstance(placement, dict)
            or type(placement.get("rank")) is not int
            or placement["rank"] != rank
            or placement.get("trainer_device_ids") != trainers
            or placement.get("device_id") != trainers[rank]
            or not isinstance(placement.get("groups"), dict)
        ):
            raise ValueError("Invalid or duplicate trainer placement receipt")
        groups = placement["groups"]
        for axis in GROUP_AXES:
            members = groups.get(axis)
            if (
                not isinstance(members, list)
                or any(type(member) is not int for member in members)
                or tuple(members) != mesh.group(axis, rank)
            ):
                raise ValueError(f"Observed {axis} group disagrees with the plan on trainer rank {rank}")
        if candidate.shapes is not None and candidate.shapes.layouts:
            layout = row.get("observed_layouts")
            shard = mesh.group("dp_shard", rank).index(rank)
            if (
                not isinstance(layout, dict)
                or layout.get("rank") != rank
                or layout.get("dp_shard_rank") != shard
                or layout.get("status") not in ("pass", "pending")
                or layout.get("local_parameters") != candidate.shapes.local_parameters[shard]
            ):
                raise ValueError(f"Missing or inconsistent parameter layout observation on trainer rank {rank}")
            layouts.append(layout["status"])
        ranks.add(rank)
    if not ranks or len(ranks) != len(trainers):
        raise ValueError("Missing trainer placement receipts")

    replicas: set[int] = set()
    for row in _worker_records(identity, "generator"):
        index, server = row.get("replica_index"), row.get("server")
        if (
            row["rank"] != 0
            or type(index) is not int
            or index in replicas
            or not 0 <= index < len(generators)
            or not isinstance(server, dict)
            or server.get("owned") is not True
            or type(server.get("pid")) is not int
            or server["pid"] <= 0
        ):
            raise ValueError("Invalid or duplicate generator startup receipt")
        replicas.add(index)
    if len(replicas) != len(generators):
        raise ValueError("Missing generator startup receipts")
    observed = observed_mesh(groups, verified_ranks=len(ranks))
    observed["started_generator_replicas"] = len(replicas)
    if layouts:
        observed["parameter_layout"] = "pending" if "pending" in layouts else "pass"
    return observed
