"""On-demand inspection of one preflight candidate and one worker's existing receipts.

No monitoring hooks, engine imports or asset reads. A Grain target counts
logical input tokens, even if the actual packed update rounds to a whole row.
Group rates are optimizer rates before any matrix-dependent Muon scaling.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from titaninfra.config import ModelConfig, TrainConfig

    from .plan import Candidate

type InputMode = Literal["streaming", "full_preload", "rollout"]
type BatchUnit = Literal["input_tokens", "rows", "rollout_slots"]
type GroupRole = Literal["standard", "value_head", "freeze", "vision_backbone", "vision_connector"]
type Leaf = Literal["AdamW", "Muon", "DistMuon", "Inkling2DistMuon", "_ForeachInkling2DistMuon"]


@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerGroupReceipt:
    """One leaf group identified by optimizer and group index on the observed rank.

    Record ownership explicitly. Standard groups use their matched layer
    rule or None for the base rate. Use value_head with rule=None for the
    dedicated PPO critic group, and freeze with the original freeze_params
    regex for a zero-rate in-memory group. Vision SFT groups use the
    declared backbone or connector role with rule=None. The pre-step audit derives
    lr/initial_lr from the group itself. Supply scheduler_lr only from a
    separate scheduler reading.
    """

    optimizer_type: Leaf
    optimizer_index: int
    group_index: int
    rule: str | None = None
    initial_lr: float | None = None
    lr: float | None = None
    actual_step_lr: float | None = None
    scheduler_lr: float | None = None
    role: GroupRole = "standard"


@dataclass(frozen=True, slots=True, kw_only=True)
class RuntimeReceipt:
    """Observed trainer rank. Omit unavailable fields instead of copying plan values.

    Use the bound loader's token_target, rows_per_step or rollout_slots.
    For a restored plan, optimizer groups refer to the first update after
    the committed step. update_step counts optimizer updates starting at one.
    """

    rank: int
    world_size: int | None = None
    recipe_sha256: str | None = None
    checkpoint_receipt: str | None = None
    dp: int | None = None
    dp_replicate: int | None = None
    dp_shard: int | None = None
    ep: int | None = None
    data_loading: InputMode | None = None
    num_workers: int | None = None
    token_target: int | None = None
    rows_per_step: int | None = None
    rollout_slots: int | None = None
    update_step: int | None = None
    optimizer_groups: tuple[OptimizerGroupReceipt, ...] = ()


@dataclass(frozen=True, slots=True)
class Resolution[T]:
    requested: T | None
    resolved: T | None
    source: str
    observed: T | None

    @property
    def status(self) -> Literal["pending", "verified"]:
        if self.resolved is None or self.observed is None:
            return "pending"
        return "verified"


@dataclass(frozen=True, slots=True)
class GroupRate:
    """A configured rate rule, bound to a concrete group only when observed."""

    optimizer_type: Leaf
    rule: str | None
    multiplier: float
    initial_lr: Resolution[float]
    step_lr: Resolution[float]
    receipt: OptimizerGroupReceipt | None
    role: GroupRole = "standard"


@dataclass(frozen=True, slots=True)
class PlanResolution:
    nodes: int
    rank: int | None
    update_step: int | None
    global_batch_size: Resolution[int]
    batch_unit: BatchUnit
    data_loading: Resolution[InputMode]
    num_workers: Resolution[int]
    dp: Resolution[int]
    dp_replicate: Resolution[int]
    dp_shard: Resolution[int]
    ep: Resolution[int]
    learning_rates: tuple[GroupRate, ...]


def _compare[T](name: str, requested: T | None, resolved: T | None, source: str, observed: T | None) -> Resolution[T]:
    if observed is not None and resolved is not None:
        if isinstance(resolved, float):
            matches = type(observed) in (float, int) and math.isclose(observed, resolved, rel_tol=1e-6)
        else:
            matches = type(observed) is type(resolved) and observed == resolved
        if not matches:
            raise ValueError(f"{name} observed={observed!r} differs from {resolved!r} derived from {source}.")
    return Resolution(requested, resolved, source, observed)


def _rates(
    train: TrainConfig, groups: tuple[OptimizerGroupReceipt, ...], *, value_head_multiplier: float | None
) -> tuple[GroupRate, ...]:
    """Expose rate rules without guessing parameter ownership from optimizer order."""
    optimizer = train.optimizer
    bases: list[tuple[Leaf, float, str]] = [("AdamW", optimizer.lr, "train.optimizer.lr")]
    if optimizer.name == "MuonAdamW":
        bases.append(("Muon", optimizer.muon_lr, "train.optimizer.muon_lr"))
    elif optimizer.name == "DistMuon":
        leaf: Leaf = "DistMuon" if optimizer.dist_muon_compile_ns is None else "Inkling2DistMuon"
        bases.append((leaf, optimizer.muon_lr, "train.optimizer.muon_lr"))

    seen = set()
    owners: dict[int, Leaf] = {}
    matched: dict[tuple[Leaf, GroupRole, str | None], list[OptimizerGroupReceipt]] = {}
    for group in groups:
        if not isinstance(group, OptimizerGroupReceipt):
            raise TypeError("optimizer_groups requires OptimizerGroupReceipt entries")
        key = group.optimizer_index, group.group_index
        if any(type(i) is not int or i < 0 for i in key) or key in seen:
            raise ValueError(f"Invalid or duplicate optimizer group {key}.")
        seen.add(key)
        if owners.setdefault(group.optimizer_index, group.optimizer_type) != group.optimizer_type:
            raise ValueError(f"Conflicting optimizer_type for optimizer_index={group.optimizer_index}.")
        for value in (group.initial_lr, group.lr, group.actual_step_lr, group.scheduler_lr):
            if value is not None and (type(value) not in (float, int) or not math.isfinite(value) or value < 0):
                raise ValueError(f"Invalid learning rate for optimizer group {key}.")
        if group.lr is not None and group.actual_step_lr is not None and group.lr != group.actual_step_lr:
            raise ValueError(f"Optimizer group {key} actual_step_lr differs from its pre-step lr.")
        kind: Leaf = "Inkling2DistMuon" if group.optimizer_type == "_ForeachInkling2DistMuon" else group.optimizer_type
        matched.setdefault((kind, group.role, group.rule), []).append(group)

    rates = []
    for leaf, base, source in bases:
        # K3's matrix optimizer owns a single LR. Layer overrides go to AdamW.
        overrides = {} if leaf == "DistMuon" else optimizer.layer_lr_overrides or {}
        rules: dict[tuple[GroupRole, str | None], tuple[float, str]] = {("standard", None): (1.0, source)}
        for pattern, scale in overrides.items():
            rules["standard", pattern] = scale, f"{source} * train.optimizer.layer_lr_overrides[{pattern!r}]"
        # Only plain AdamW and K3's AdamW side accept specific optimizer entries.
        if leaf == "AdamW" and (
            optimizer.name == "AdamW" or (optimizer.name == "DistMuon" and optimizer.dist_muon_compile_ns is None)
        ):
            if value_head_multiplier is not None:
                rules["value_head", None] = value_head_multiplier, f"{source} * rl.algorithm.critic.lr_multiplier"
            if optimizer.name == "AdamW" and train.uses_grain and train.vision_training is not None:
                for role, name in (("vision_backbone", "backbone"), ("vision_connector", "connector")):
                    scale = train.vision_training.lr_multiplier_for(name, frozen_by_default=False)
                    if scale is not None:
                        rules[role, None] = scale, f"{source} * train.vision_training.{name}.lr_multiplier"
            # Grain and RL disable gradients before constructing optimizers.
            if not train.receives_rollouts and train.data_loading == "full_preload":
                for pattern in train.freeze_params or ():
                    rules["freeze", pattern] = 0.0, f"train.freeze_params (pattern={pattern!r})"
        for (role, rule), (multiplier, origin) in rules.items():
            rows = matched.pop((leaf, role, rule), None)
            for group in rows or (None,):
                initial = group.initial_lr if group else None
                actual = group.actual_step_lr if group else None
                expected = group.scheduler_lr if group else None
                name = f"{leaf}[{group.optimizer_index},{group.group_index}]" if group else leaf
                if group is not None and role == "freeze":
                    for field, value in (("lr", group.lr), ("actual_step_lr", actual), ("scheduler_lr", expected)):
                        _compare(f"{name}.{field}", None, 0.0, origin, value)
                if group is not None and group.lr is not None and expected is not None:
                    _compare(f"{name}.lr", None, float(expected), "scheduler before update", group.lr)
                rates.append(
                    GroupRate(
                        leaf,
                        rule,
                        multiplier,
                        _compare(f"{name}.initial_lr", base, base * multiplier, origin, initial),
                        _compare(
                            f"{name}.actual_step_lr",
                            None,
                            float(expected) if expected is not None else None,
                            "scheduler before update",
                            actual,
                        ),
                        group,
                        role=role,
                    )
                )
    if matched:
        raise ValueError(f"Unconfigured optimizer type, role or layer rule: {next(iter(matched))!r}.")
    return tuple(rates)


def explain_candidate(
    candidate: Candidate,
    model: ModelConfig,
    train: TrainConfig,
    fingerprint: str,
    observed: RuntimeReceipt | None,
    *,
    value_head_multiplier: float | None = None,
) -> PlanResolution:
    """Use the already selected grid and budget. Never re-plan on a worker's current allocation."""
    mesh, inputs = candidate.mesh, candidate.inputs
    if mesh is None or inputs is None:
        raise ValueError("A complete preflight candidate is required.")
    if observed is not None and not isinstance(observed, RuntimeReceipt):
        raise TypeError("observed requires a RuntimeReceipt")
    actual = observed or RuntimeReceipt(rank=0)
    if type(actual.rank) is not int or not 0 <= actual.rank < mesh.world_size:
        raise ValueError(f"Observed rank={actual.rank!r} is outside trainer world_size={mesh.world_size}.")
    if actual.recipe_sha256 is not None and actual.recipe_sha256 != fingerprint:
        raise ValueError("Observed recipe_sha256 differs from the selected preflight recipe.")
    _compare("world_size", None, mesh.world_size, "trainer allocation", actual.world_size)
    recovery = candidate.recovery
    if recovery and recovery.receipt and actual.checkpoint_receipt not in (None, recovery.receipt):
        raise ValueError("Observed checkpoint_receipt differs from the selected Grain checkpoint.")
    if actual.optimizer_groups and actual.update_step is None:
        raise ValueError("Optimizer groups require a one-based update_step.")
    if actual.update_step is not None:
        if type(actual.update_step) is not int or actual.update_step < 1:
            raise ValueError("update_step must be a positive integer.")
        if recovery and recovery.step is not None and actual.update_step != recovery.step + 1:
            raise ValueError("update_step must be the next update after the admitted checkpoint.")

    mode: InputMode
    unit: BatchUnit
    if inputs.kind == "grain":
        mode, unit, target, measured = "streaming", "input_tokens", inputs.token_target, actual.token_target
        if inputs.target_source == "saved":
            reason = "saved Grain token target"
        elif inputs.target_source == "planned":
            reason = "shared elastic Grain token target"
        elif inputs.target_source == "auto":
            reason = "trainer DP * train.local_batch_size * train.seq_len"
        elif inputs.target_source == "explicit":
            reason = "train.global_batch_size * train.seq_len"
        else:
            reason = "pending saved Grain token target"
    elif inputs.kind == "in_memory":
        mode, unit, target, measured = "full_preload", "rows", inputs.rows_per_step, actual.rows_per_step
        reason = (
            "trainer DP * train.local_batch_size * model.num_pp_microbatches"
            if train.global_batch_size == -1
            else "train.global_batch_size"
        )
    else:
        mode, unit, target, measured = "rollout", "rollout_slots", inputs.rollout_slots, actual.rollout_slots
        reason = "rl.algorithm.num_prompts_per_step * rl.algorithm.group_size"
    counts = (actual.token_target, actual.rows_per_step, actual.rollout_slots)
    if sum(x is not None for x in counts) != int(measured is not None):
        raise ValueError(f"Expected a batch receipt measured in {unit}.")
    if measured is not None and (type(measured) is not int or measured < 1):
        raise ValueError(f"Expected positive {unit} in batch receipt.")
    explicit_mode = not train.receives_rollouts and "data_loading" in train.model_fields_set
    explicit_workers = "num_workers" in train.model_fields_set
    mode_source = (
        "rl.train.receives_rollouts"
        if train.receives_rollouts
        else "train.data_loading"
        if explicit_mode
        else "streaming default"
    )
    worker_source = "train.num_workers" if explicit_workers else f"{mode} default per trainer rank"
    shard_source = "model.dp_shard" if model.dp_shard != -1 else "trainer world / (replicas * CP * TP * PP)"
    return PlanResolution(
        nodes=candidate.nodes,
        rank=observed.rank if observed else None,
        update_step=actual.update_step,
        global_batch_size=_compare("global_batch_size", train.global_batch_size, target, reason, measured),
        batch_unit=unit,
        data_loading=_compare(
            "data_loading", train.data_loading if explicit_mode else None, mode, mode_source, actual.data_loading
        ),
        num_workers=_compare(
            "num_workers",
            train.num_workers if explicit_workers else None,
            train.num_workers,
            worker_source,
            actual.num_workers,
        ),
        dp=_compare("dp", None, mesh.dp, "dp_replicate * dp_shard", actual.dp),
        dp_replicate=_compare(
            "dp_replicate", model.dp_replicate, mesh.dp_replicate, "model.dp_replicate", actual.dp_replicate
        ),
        dp_shard=_compare("dp_shard", model.dp_shard, mesh.dp_shard, shard_source, actual.dp_shard),
        ep=_compare("ep", model.ep, mesh.ep, "model.ep", actual.ep),
        learning_rates=_rates(train, actual.optimizer_groups, value_head_multiplier=value_head_multiplier),
    )
