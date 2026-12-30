"""Validate a preflight report before torchrun and rebind it on each launch."""

from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeGuard

from titaninfra.config import ClusterConfig, ModelConfig, RLConfig, TrainConfig
from titaninfra.config._execution import resolve_execution

from .elastic_agent import worker_membership
from .inputs import RolloutCapacity, resolve_grain_training
from .mesh import Mesh
from .plan import VERSION, Candidate, build_plan, canonical, digest
from .recovery import RecoveryPlan, plan_recovery

if TYPE_CHECKING:
    from titaninfra.checkpointing.grain import GrainPhases, Selection
    from titaninfra.config import StreamConfig
    from titaninfra.data.grain_loader import GrainLoader
    from titaninfra.data.grain_prefetch import GrainStepPipeline


def _counts(value: str) -> range:
    if not re.fullmatch(r"[1-9][0-9]*(?::[1-9][0-9]*)?", value):
        raise ValueError("nodes must be a positive integer or a closed MIN:MAX interval")
    low, _, high = value.partition(":")
    if high and int(high) < int(low):
        raise ValueError("nodes must satisfy MIN <= MAX")
    return range(int(low), int(high or low) + 1)


def _load(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    expected = payload.pop("sha256", None) if isinstance(payload, dict) else None
    if not expected or expected != digest(payload):
        raise ValueError("Plan checksum mismatch. Regenerate the report from the requested recipe.")
    if type(payload.get("version")) is not int or payload["version"] != VERSION:
        raise ValueError("Unsupported preflight plan version. Regenerate with the installed package.")
    payload["sha256"] = expected
    return payload


def _check_allocation(candidate: dict[str, Any], gpus: int, controller: bool) -> None:
    axes = candidate["mesh"]
    if not isinstance(axes, dict) or any(type(value) is not int or value < 1 for value in axes.values()):
        raise ValueError("Invalid mesh degrees in plan")
    mesh = Mesh(**axes)
    if mesh.dp != mesh.dp_shard * mesh.dp_replicate or mesh.edp_shard * mesh.ep != mesh.dp_shard * mesh.tp * mesh.cp:
        raise ValueError("Inconsistent DP or EP groups in plan")
    allocation = candidate["allocation"]
    trainers = allocation["trainer_device_ids"]
    generators = allocation["generator_device_ids"]
    environments = allocation.get("environment_device_ids", [])
    if not all(isinstance(ids, list) for ids in (trainers, generators, environments)):
        raise ValueError("Planned device IDs must be lists")
    if any(type(i) is not int or i < 0 or i >= gpus for i in trainers + generators + environments):
        raise ValueError("Planned device lies outside the allocation")
    if (
        len(set(trainers)) != len(trainers)
        or len(set(generators)) != len(generators)
        or len(trainers) != mesh.world_size
    ):
        raise ValueError("Invalid trainer or generator device assignment")
    if allocation.keys() & {"environment_device_ids", "num_envs_per_worker", "environment_slots"}:
        slots = allocation.get("num_envs_per_worker")
        if (
            not controller
            or allocation["placement"] != "disjoint"
            or not environments
            or len(set(environments)) != len(environments)
            or set(environments).intersection(trainers + generators)
            or type(slots) is not int
            or slots <= 0
            or type(allocation.get("environment_slots")) is not int
            or allocation["environment_slots"] != len(environments) * slots
        ):
            raise ValueError("Invalid dedicated environment device assignment or slot capacity")
    if controller:
        if candidate["nodes"] != 1 or not generators or candidate["inputs"]["kind"] != "rl":
            raise ValueError("RL needs one host and at least one generator")
        capacity = candidate["inputs"].get("rollout_capacity")
        if (
            not isinstance(capacity, dict)
            or capacity.keys() != {field.name for field in fields(RolloutCapacity)}
            or type(capacity["serving_replicas"]) is not int
            or capacity["serving_replicas"] != len(generators)
        ):
            raise ValueError("Invalid RL rollout capacity for the generator assignment. Regenerate the preflight plan.")
        if allocation["placement"] == "colocated":
            if trainers != generators[: len(trainers)]:
                raise ValueError("Shared trainer devices must be the generator prefix")
        elif allocation["placement"] != "disjoint" or set(trainers).intersection(generators):
            raise ValueError("Expected disjoint role assignments")
    elif mesh.world_size != gpus or generators or allocation["placement"] != "training":
        raise ValueError("Ordinary training must own the whole proposed allocation")


def admit(path: Path, *, nodes: str, gpus_per_node: int, controller: bool = False) -> dict[str, Any]:
    """Check every possible rendezvous size, including the interior of a range."""
    payload = _load(path)
    if not re.fullmatch("[a-f0-9]{64}", payload.get("recipe_sha256", "")):
        raise ValueError("Missing recipe fingerprint in plan")
    requested = _counts(nodes)
    cluster = ClusterConfig.model_validate(payload["cluster"])
    if type(gpus_per_node) is not int or cluster.gpus_per_node != gpus_per_node:
        raise ValueError(f"cluster.gpus_per_node={cluster.gpus_per_node} does not match NPROC_PER_NODE={gpus_per_node}")
    if payload["workload"] != ("rl" if controller else "training"):
        raise ValueError("Plan workload and launcher mode disagree. Use --controller only for RL.")
    if controller and requested != range(1, 2):
        raise ValueError("RL controller requires one node")
    approved: list[int] = []
    rejected: list[int] = []
    requested_rows: set[int] = set()
    input_contract = None
    for candidate in payload["candidates"]:
        size = candidate["nodes"]
        checks = [row["status"] for row in candidate["checks"]]
        if type(size) is not int or size < 1 or not checks or not set(checks) <= {"pass", "fail", "pending"}:
            raise ValueError("Invalid candidate in preflight report")
        if "fail" in checks:
            rejected.append(size)
        elif "pass" in checks and all(candidate.get(key) for key in ("mesh", "allocation", "inputs", "execution")):
            _check_allocation(candidate, size * gpus_per_node, controller)
            inputs = candidate["inputs"]
            recovery = candidate["recovery"]
            if recovery is not None and {"matrix_layout", "draft_target_sha256", "graph_mode"}.intersection(recovery):
                saved = RecoveryPlan.from_report(recovery)
                if "graph_mode" in recovery and (
                    inputs["kind"] != "grain" or saved.graph_mode is None
                    or not isinstance(candidate["execution"], dict)
                    or saved.graph_mode != candidate["execution"].get("mode")
                ):
                    raise ValueError("Expected a matching saved Grain graph_mode in preflight report.")
                if "matrix_layout" in recovery and (inputs["kind"] != "grain" or saved.matrix_layout is None):
                    raise ValueError("Expected a saved Grain matrix_layout in preflight report.")
                if "draft_target_sha256" in recovery and (
                    inputs["kind"] != "grain"
                    or saved.draft_target_sha256 is None
                    or saved.saved_dp != candidate["mesh"]["dp"]
                ):
                    raise ValueError("Expected the original draft_only target and Grain mesh in preflight report.")
            if size in requested and inputs["kind"] == "in_memory":
                rows = inputs.get("rows_per_step")
                if type(rows) is not int or rows < 1:
                    raise ValueError("full_preload launch requires a positive rows_per_step")
                requested_rows.add(rows)
            # A resized candidate changes the physical grid, never the
            # logical input target or the selected recovery identity.
            contract = (
                inputs["kind"],
                inputs["target_source"],
                inputs["token_target"],
                inputs["budget_policy"],
                {key: value for key, value in recovery.items() if key != "row_indices"}
                if recovery is not None
                else None,
            )
            if input_contract is not None and input_contract != contract:
                raise ValueError("Approved candidates disagree on the input budget or Grain checkpoint.")
            input_contract = contract
            approved.append(size)
        else:
            raise ValueError("Incomplete plan cannot authorize training")
    if (
        not approved
        or len(set(approved + rejected)) != len(approved + rejected)
        or approved != payload["valid_node_counts"]
        or rejected != payload["invalid_node_counts"]
    ):
        raise ValueError("Plan has an empty or inconsistent set of valid node counts")
    allowed = set(approved)
    for n in requested:
        if n not in allowed:
            raise ValueError(f"cluster.nodes={n} is not approved. Select a subset of {approved}.")
    if len(requested_rows) > 1:
        raise ValueError(
            "Resizing would change full_preload rows_per_step. Set a global_batch_size valid at every requested size."
        )
    return payload


def bind_launch(
    *,
    model: ModelConfig | None = None,
    train: TrainConfig | None = None,
    rl: RLConfig | None = None,
    world_size: int | None = None,
    streams: list[StreamConfig] | None = None,
    graphs_supported: bool | None = None,
) -> Candidate | None:
    """Return the local candidate for a controller or an offline caller."""
    binding = bind_report(
        model=model, train=train, rl=rl, world_size=world_size, streams=streams, graphs_supported=graphs_supported,
    )
    return binding[0] if binding is not None else None


def bind_report(
    *,
    model: ModelConfig | None = None,
    train: TrainConfig | None = None,
    rl: RLConfig | None = None,
    world_size: int | None = None,
    streams: list[StreamConfig] | None = None,
    graphs_supported: bool | None = None,
) -> tuple[Candidate, str] | None:
    """Keep the verified report digest alongside the candidate without reopening the file."""
    source = os.environ.get("TITANINFRA_PLAN")
    if source is None:
        if rl is None:
            worker_membership(None)
        return None
    local_key = "LOCAL_WORLD_SIZE" if rl is None else "NPROC_PER_NODE"
    local = os.environ.get(local_key, "")
    if not re.fullmatch("[1-9][0-9]*", local):
        raise ValueError(f"An admitted job requires a positive {local_key} from the launcher")
    gpus = int(local)
    nodes = 1
    if rl is None:
        if type(world_size) is not int or world_size <= 0 or world_size % gpus:
            raise ValueError(f"WORLD_SIZE={world_size} must be a positive multiple of LOCAL_WORLD_SIZE={gpus}")
        nodes = world_size // gpus
    payload = admit(Path(source), nodes=str(nodes), gpus_per_node=gpus, controller=rl is not None)
    if rl is None:
        worker_membership(payload["sha256"])
    cluster = ClusterConfig.model_validate(payload["cluster"])
    expected = next(c for c in payload["candidates"] if c["nodes"] == nodes)
    recovery = RecoveryPlan.from_report(expected["recovery"]) if expected["recovery"] is not None else None
    # Re-evaluate the original sweep to derive a planned target from its
    # preferred feasible size, even if torchrun selected a different size.
    # Recovery metadata is per candidate because placement is per DP grid.
    sweep = expected["inputs"]["target_source"] == "planned"
    report = build_plan(
        model=model,
        train=train,
        rl=rl,
        cluster=cluster if sweep else cluster.model_copy(update={"nodes": nodes}),
        node_counts=[row["nodes"] for row in payload["candidates"]] if sweep else None,
        saved_target=None,
        checkpoint=None,
        next_step=None,
        analyze_shapes=expected["costs"] is not None,
        admitted_recovery=recovery,
        streams=streams,
        graphs_supported=graphs_supported,
    )
    if report.recipe_sha256 != payload["recipe_sha256"]:
        raise ValueError("The plan is stale. Regenerate it with the exact model, training settings and RL placement.")
    candidate = report.require_valid(nodes)
    # Preserve the type of every admission fact. Python equality alone
    # accepts integer zero in place of a false backlog flag.
    approved = candidate
    pending = isinstance(expected["execution"], dict) and expected["execution"].get("pending") is True
    if (
        train is not None and train.uses_grain and train.accelerator_graph == "auto"
        and candidate.execution is not None and not candidate.execution.pending
        and (recovery is None or recovery.graph_mode is None)
        and (graphs_supported is not None or pending)
    ):
        # The original CPU plan can precede both stream and device binding.
        # Validate its exact decision, including the reason, before returning
        # the fully checked worker decision. Never trust a mode in the file.
        static = resolve_execution(
            resolve_grain_training(train, streams) if streams else train, model,
            streams=None if pending else streams,
        )
        approved = replace(candidate, execution=static)
    actual = approved._report()
    for key in ("allocation", "mesh", "execution", "inputs", "shapes", "costs"):
        if canonical(actual[key]) != canonical(expected[key]):
            raise ValueError(f"Worker {key} disagrees with the approved candidate. Regenerate the plan.")
    return candidate, payload["sha256"]


def _is_rejoin(saved: RecoveryPlan, selection: Selection) -> bool:
    """Only a prior generation of this admitted training slot can advance the pinned step."""
    info = getattr(selection, "info", None) or {}
    writer = getattr(selection, "writer", None)
    return bool(
        writer is not None
        and selection.folder
        and selection.source is None
        and selection.receipt
        and writer.follows(info.get("writer"))
        and saved.step is not None
        and info.get("step", 0) > saved.step
        and saved.receipt is not None
        and saved.receipt in info.get("ancestors", ())
        and info.get("boundaries", {}).get(saved.receipt) == saved.step
    )


def bind_grain_target(candidate: Candidate, model: ModelConfig, train: TrainConfig, selection: Selection) -> int | None:
    """Compare the admitted logical budget with the actual selected DCP before loading tensors."""
    if candidate.inputs is None or candidate.mesh is None:
        raise ValueError("Grain admission requires a resolved mesh and input plan.")
    target = candidate.inputs.token_target
    saved = candidate.recovery
    if selection.data is None:
        restore = train.resume_from or (
            train.initial_load_path and not train.initial_load_in_hf and not train.initial_load_model_only
        )
        if (
            saved is not None
            or candidate.inputs.target_source == "saved"
            or (restore and not getattr(selection, "model_only", False))
        ):
            raise ValueError("The plan expects a Grain checkpoint, but launch selected no saved Grain state.")
        return target
    info = getattr(selection, "info", None) or {}
    actual = plan_recovery(
        model,
        train,
        dp=candidate.mesh.dp,
        checkpoint={"data": selection.data, "info": info, "receipt": getattr(selection, "receipt", None)},
    )
    if actual.saved_target is None or actual.step is None or actual.cursor is None or actual.plan_key is None:
        raise ValueError(
            "Selected Grain checkpoint has incomplete budget or cursor metadata. Restore a full checkpoint."
        )
    if target is not None and actual.saved_target != target and candidate.inputs.target_source != "auto":
        raise ValueError(f"Grain checkpoint target={actual.saved_target} conflicts with planned token_target={target}.")
    if saved is not None:
        if saved.graph_mode is not None and actual.graph_mode != saved.graph_mode:
            raise ValueError("Grain graph_mode differs from the admitted checkpoint.")
        if actual.draft_target_sha256 != saved.draft_target_sha256:
            raise ValueError("Grain draft_target_sha256 differs from the admitted frozen target.")
        # Even a verified descendant must retain the admitted optimizer boundaries.
        # An automatic selection has no pinned header until plan_recovery validates it.
        if saved.matrix_layout is not None and actual.matrix_layout != saved.matrix_layout:
            raise ValueError(
                f"Grain checkpoint matrix_layout={actual.matrix_layout!r} differs from the "
                f"admitted matrix_layout={saved.matrix_layout!r}."
            )
        if saved.plan_key is not None and actual.plan_key != saved.plan_key:
            raise ValueError("Grain planner identity differs from the admitted checkpoint.")
        if saved.run_hash is not None and actual.run_hash != saved.run_hash:
            raise ValueError("Grain run differs from the admitted checkpoint.")
        if saved.step is not None and actual.step != saved.step:
            if not _is_rejoin(saved, selection):
                raise ValueError(
                    "Grain checkpoint step differs from the admitted step. Replan from the selected checkpoint."
                )
        else:
            for field in ("receipt", "cursor", "saved_dp", "data_hash", "next_hash"):
                value = getattr(saved, field)
                if value is not None and value != getattr(actual, field):
                    raise ValueError(f"Grain checkpoint {field} differs at the admitted step.")
    return actual.saved_target


def _owns_step(
    loader: GrainLoader | GrainStepPipeline | GrainPhases | None,
) -> TypeGuard[GrainLoader | GrainStepPipeline]:
    """The phase container tracks the global index. Only its active loader owns a step."""
    return loader is not None and hasattr(loader, "pending") and hasattr(loader, "info")


def verify_grain_step(
    candidate: Candidate | None,
    selection: Selection | None,
    dataloader: GrainLoader | GrainStepPipeline | GrainPhases | None,
) -> None:
    """Inspect the step already prepared by Grain peek() after binding the selected checkpoint.

    The checkpoint's realized tensor hash is checked by peek()'s caller.
    Only the original admitted step owns this optional row placement.
    """
    if candidate is None:
        return
    saved = candidate.recovery
    if saved is None or (saved.next_step_digest is None and saved.row_indices is None):
        return
    if (
        selection is None or selection.info is None or dataloader is None
        or dataloader.index != selection.info["step"]
    ):
        raise ValueError("Grain loader index differs from the selected checkpoint step.")
    if saved.step is not None and dataloader.index != saved.step:
        if _is_rejoin(saved, selection):
            return
        raise ValueError("Grain loader index differs from the admitted step.")
    loader = dataloader.next_loader(dataloader.index) if hasattr(dataloader, "next_loader") else dataloader
    if (
        not _owns_step(loader)
        or (plan := loader.pending) is None
        or (update := loader.info) is None
        or plan.step != loader.index
        or update.step != plan.step
        or plan.digest != update.plan_digest
        or plan.digest != saved.next_step_digest
    ):
        raise ValueError(
            "Grain next_step digest differs from the prepared update. Replan from the selected checkpoint."
        )
    if saved.row_indices is None:
        return
    if candidate.inputs is None or candidate.mesh is None:
        raise ValueError("Grain placement verification requires a resolved mesh and input plan.")
    from .inputs import place_grain_rows

    if (
        loader.dp_size != candidate.mesh.dp
        or loader.m * loader.size != candidate.inputs.tokens_per_microbatch_per_dp_rank
    ):
        raise ValueError("Grain DP degree or local token capacity differs from the admitted candidate.")
    if getattr(loader, "record_batch_size", None) is not None:
        # The same records can have identical rank totals and different
        # document order. Check the placement that produced the actual draw.
        grid = loader.record_placement
        if grid is None:
            raise ValueError("Grain record placement is missing from the prepared update.")
    else:
        grid = place_grain_rows(
            plan, dp=loader.dp_size, local_batch_size=loader.m,
            pipeline_microbatches=getattr(loader, "pipeline_width", 1),
            packed_trace=getattr(loader, "packed_trace", None),
        )
    if grid != saved.row_indices or len(grid[0]) != update.gas:
        raise ValueError("Grain next_step placement differs from the admitted DP grid.")
    for field, observed in (("input_tokens", update.rank_inputs), ("loss_tokens", update.rank_losses)):
        counts = tuple(
            sum(getattr(plan.rows[i], field) for wave in rank for i in wave if i is not None) for rank in grid
        )
        if counts != observed:
            raise ValueError(f"Grain {field} per rank disagree with the admitted DP grid.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--nodes", required=True)
    parser.add_argument("--gpus-per-node", type=int, required=True)
    parser.add_argument("--controller", action="store_true")
    args = parser.parse_args()
    try:
        payload = admit(args.plan, nodes=args.nodes, gpus_per_node=args.gpus_per_node, controller=args.controller)
        print(payload["sha256"])
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        parser.error(f"Cannot admit this allocation. {exc}")


if __name__ == "__main__":
    main()
