"""Deterministic CPU admission using the training adapters' own constraints."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, Literal

from titaninfra.config import (
    AsyncConfig,
    ClusterConfig,
    CompileCacheConfig,
    ModelConfig,
    PPOConfig,
    RLConfig,
    TrainConfig,
)
from titaninfra.config._dist_muon import resolve_dist_muon_ctas, validate_mini_muon_shard, validate_muon_layout
from titaninfra.config._execution import Execution, resolve_execution
from titaninfra.config._grain import validate_grain_decoder
from titaninfra.config._kernels import validate_kernel_selection
from titaninfra.config._moe_balance import validate_bias_schedule
from titaninfra.config._regions import validate_region_training

from .inputs import InputPlan, RLInputPlan, plan_inputs
from .mesh import Allocation, Mesh, allocate, resolve_mesh

if TYPE_CHECKING:
    from titaninfra.config._rl_numerics import ResolvedNumerics

    from .costs import CostReport
    from .recovery import RecoveryPlan
    from .resolution import PlanResolution, RuntimeReceipt
    from .shapes import ShapeReport

# Version 2 fingerprints the nested optimizer and scheduler recipe.
VERSION = 2


def canonical(data: object) -> str:
    return json.dumps(data, allow_nan=False, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def digest(data: object) -> str:
    return hashlib.sha256(canonical(data).encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class Check:
    status: Literal["pass", "fail", "pending"]
    fields: tuple[str, ...]
    reason: str


@dataclass(frozen=True, slots=True)
class Candidate:
    nodes: int
    allocation: Allocation | None
    mesh: Mesh | None
    execution: Execution | None
    inputs: InputPlan | None
    checks: tuple[Check, ...]
    shapes: ShapeReport | None = None
    costs: CostReport | None = None
    recovery: RecoveryPlan | None = None

    @property
    def valid(self) -> bool:
        return all(check.status != "fail" for check in self.checks)

    @property
    def pending(self) -> tuple[Check, ...]:
        return tuple(check for check in self.checks if check.status == "pending")

    def _report(self) -> dict:
        """Use the same version-2 projection for both export and launch binding."""
        result = asdict(self)
        if self.allocation is not None:
            allocation = result["allocation"]
            if self.allocation.environment_device_ids:
                allocation["environment_slots"] = self.allocation.environment_slots
            else:
                # Preserve the original bytes of ordinary and two-role plans.
                del allocation["environment_device_ids"], allocation["num_envs_per_worker"]
        return result


@dataclass(frozen=True, slots=True)
class PreflightPlan:
    version: int
    workload: Literal["training", "rl"]
    recipe_sha256: str
    cluster: ClusterConfig
    candidates: tuple[Candidate, ...]
    # Derived from the fingerprinted recipe. Keep it out of the portable admission record.
    rl_numerics: ResolvedNumerics | None = None

    @property
    def valid_node_counts(self) -> tuple[int, ...]:
        return tuple(c.nodes for c in self.candidates if c.valid)

    @property
    def invalid_node_counts(self) -> tuple[int, ...]:
        return tuple(c.nodes for c in self.candidates if not c.valid)

    def require_valid(self, nodes: int | None = None) -> Candidate:
        """Select one authorized, statically feasible candidate before provisioning."""
        selected = self.cluster.nodes if nodes is None else nodes
        if type(selected) is not int:
            raise ValueError(f"nodes must be an integer, got {selected!r}")
        for candidate in self.candidates:
            if candidate.nodes == selected:
                for check in candidate.checks:
                    if check.status == "fail":
                        raise ValueError(f"cluster.nodes={selected} rejected. {check.reason}")
                return candidate
        raise ValueError(f"cluster.nodes={selected} was not evaluated. Valid node counts are {self.valid_node_counts}")

    def explain(
        self,
        *,
        model: ModelConfig | None = None,
        train: TrainConfig | None = None,
        rl: RLConfig | None = None,
        nodes: int | None = None,
        observed: RuntimeReceipt | None = None,
        compile_cache: CompileCacheConfig | None = None,
    ) -> PlanResolution:
        """Trace the original recipe and optional observations against one admitted candidate.

        Pass the same model/train pair or RL config used for preflight. This
        inspection reads no workers or files and does not extend the wire plan.
        Pass the intended launch policy explicitly. Omission uses the static
        default even when the process environment contains a cache override.
        """
        from .resolution import explain_candidate

        candidate = self.require_valid(nodes)
        model, train, rl, fingerprint = _validated_recipe(model, train, rl)
        if fingerprint != self.recipe_sha256 or (rl is not None) != (self.workload == "rl"):
            raise ValueError("Recipe differs from preflight. Supply the original configuration or rebuild the plan.")
        critic = rl.algorithm.critic if rl is not None and isinstance(rl.algorithm, PPOConfig) else None
        multiplier = critic.lr_multiplier if critic is not None else None
        return explain_candidate(
            candidate, model, train, fingerprint, observed, rl=rl, value_head_multiplier=multiplier,
            compile_cache=compile_cache, rl_numerics=self.rl_numerics,
        )

    def summary(self) -> str:
        lines = []
        for c in self.candidates:
            state = "pass" if c.valid else "fail"
            axes = f" DP={c.mesh.dp} shard={c.mesh.dp_shard} EP={c.mesh.ep}" if c.mesh else ""
            lines.append(f"nodes={c.nodes} {state}{axes} pending={len(c.pending)}")
            if c.allocation and c.allocation.environment_device_ids:
                lines.append(
                    f"  environment_workers={len(c.allocation.environment_device_ids)} "
                    f"num_envs_per_worker={c.allocation.num_envs_per_worker} "
                    f"environment_slots={c.allocation.environment_slots}"
                )
            if isinstance(c.inputs, RLInputPlan):
                lines.extend(
                    f"  {check.reason}" for check in c.checks if check.fields == ("schedule", "stream_training")
                )
                cap = c.inputs.rollout_capacity
                backlog = {None: "independent", False: "none", True: "possible"}[cap.credit_backlog_possible]
                if c.inputs.max_candidate_groups != c.inputs.prompt_groups:
                    lines.append(
                        f"  target_groups={c.inputs.prompt_groups} "
                        f"max_candidate_groups={c.inputs.max_candidate_groups} "
                        f"max_candidate_requests={c.inputs.max_candidate_requests}"
                    )
                lines.append(
                    f"  rollout replicas={cap.serving_replicas} workers={cap.rollout_workers} "
                    f"ready_groups={cap.ready_groups}/{c.inputs.prompt_groups} group_size={c.inputs.group_size} "
                    f"request_limit={cap.request_limit} global_credits={cap.global_credits} "
                    f"credits_per_replica={cap.credits_per_replica} credit_backlog={backlog}"
                )
                lines.append(
                    f"  max_num_seqs={cap.max_num_seqs} max_num_batched_tokens={cap.max_num_batched_tokens or 'auto'} "
                    f"max_model_len={cap.max_model_len} max_prompt_tokens={cap.max_prompt_tokens} "
                    f"max_response_tokens={cap.max_response_tokens}"
                )
            lines.extend(f"  {check.reason}" for check in c.checks if check.status == "fail")
        return "\n".join(lines)

    def to_json(self) -> str:
        # Hash only a stable, sanitized report. Never serialize the recipe's
        # network locations, filesystem paths or dataset kwargs into it.
        payload = {
            "version": self.version,
            "workload": self.workload,
            "recipe_sha256": self.recipe_sha256,
            "cluster": self.cluster.model_dump(mode="json"),
            "candidates": [candidate._report() for candidate in self.candidates],
            "valid_node_counts": self.valid_node_counts,
            "invalid_node_counts": self.invalid_node_counts,
        }
        return canonical({**payload, "sha256": digest(payload)})


def _candidate(
    cluster: ClusterConfig,
    model: ModelConfig,
    train: TrainConfig,
    rl: RLConfig | None,
    saved_target: int | None,
    checkpoint: Mapping[str, object] | None,
    next_step: Mapping[str, object] | None,
    analyze_shapes: bool,
    admitted_recovery: RecoveryPlan | None = None,
) -> Candidate:
    checks: list[Check] = []
    allocation = mesh = execution = inputs = shapes = costs = recovery = None
    fields = ("cluster.nodes", "cluster.gpus_per_node", "resources.device_ids")
    try:
        allocation = allocate(cluster, rl)
        trainers = len(allocation.trainer_device_ids)
        checks.append(Check("pass", fields, f"{trainers} trainers on {allocation.allocated_gpu_count} unique GPUs."))
        if rl is not None and rl.placement is not None:
            from titaninfra.config import resolve_placement

            placement = resolve_placement(rl.placement, cluster)
            resolved = placement.resolved
            actual_roles = (
                resolved.trainer,
                resolved.generator,
                resolved.environment_only,
            )
            legacy_roles = tuple(
                (tuple((0, index) for index in devices))
                for devices in (
                    allocation.trainer_device_ids,
                    allocation.generator_device_ids,
                    allocation.environment_device_ids,
                )
            )
            if actual_roles != legacy_roles:
                raise ValueError(
                    "placement preflight resolution differs from the legacy resources allocation; "
                    "runtime launch still consumes resources"
                )
            checks.append(
                Check(
                    "pass",
                    ("placement", "resources"),
                    f"trainer={resolved.trainer} generator={resolved.generator} "
                    f"environment={resolved.environment_only} idle={resolved.idle} "
                    f"unique_gpus={resolved.unique_gpu_count}; matches legacy runtime allocation.",
                )
            )
        if allocation.environment_device_ids:
            checks.append(
                Check(
                    "pending",
                    ("resources.environment_gpus", "environment.num_envs_per_worker"),
                    "Verify each vector environment worker's device, slot capacity and simulator memory at startup.",
                )
            )
        fields = ("model.dp_replicate", "model.dp_shard", "model.tp", "model.cp", "model.pp", "model.ep")
        mesh = resolve_mesh(model, rl, trainers)
        checks.append(Check("pass", fields, f"{mesh.dp_replicate} replicas with {mesh.dp_shard} shards per replica."))
        if rl is None:
            from titaninfra.config.schedule import validate_model_schedule

            fields = ("train.logging", "model.pp")
            validate_model_schedule(model, train)
        fields = ("train.optimizer.name", "model.param_dtype", "train.optimizer.dist_muon_compile_ns")
        train.validate_optimizer_precision(model.param_dtype)
        validate_muon_layout(train, model, rl_dp_shard=mesh.dp_shard if rl is not None else None)
        resolve_dist_muon_ctas(train, model)
        train.validate_qk_clip(model)
        if train.optimizer.name == "DistMuon" and train.uses_grain and rl is None:
            validate_mini_muon_shard(model, train, mesh.dp_shard)
        checks.append(Check("pass", fields, "Optimizer layout satisfies the configured mesh checks."))
        if rl is None and train.uses_grain:
            fields = (
                "model.name",
                "model.attn_backend",
                "model.dp_shard",
                "model.dp_replicate",
                "model.cp",
                "model.ep",
                "model.ep_backend",
                "train.optimizer.name",
                "train.grain_end_policy",
                "train.data_loading",
                "train.freeze_params",
                "train.optimizer.layer_lr_overrides",
                "train.vision_training",
                "train.grain_trim_alignment",
            )
            validate_grain_decoder(model, train, dp_shard=mesh.dp_shard)
        fields = ("model.name", "model.kernel_impls", "train.data_loading", "train.accelerator_graph")
        if model.kernels.overrides:
            fields += ("model.kernels.overrides",)
        if rl is None:
            validate_bias_schedule(model, train)
            validate_kernel_selection(model, train)
            validate_region_training(model, train)
        execution = resolve_execution(train, model, rl=rl)
        checks.append(Check("pass", fields, execution.reason))
        if model.kernels.overrides:
            checks.append(Check(
                "pending", ("model.kernels.overrides",),
                "Verify the transformed components before partitioning and CUDA bindings on each owning trainer rank.",
            ))
        fields = ("train.global_batch_size", "train.local_batch_size", "train.seq_len", "model.num_pp_microbatches")
        if checkpoint is not None or admitted_recovery is not None or saved_target is not None:
            from .recovery import RecoveryPlan, plan_recovery

            fields = ("checkpoint.data", "checkpoint.info", "train.global_batch_size", "next_step")
            if checkpoint is not None:
                recovery = plan_recovery(model, train, dp=mesh.dp, checkpoint=checkpoint, next_step=next_step)
            elif admitted_recovery is not None:
                recovery = admitted_recovery
            if recovery is not None:
                checks.extend(Check("pending", fields, reason) for reason in recovery.pending)
                saved_target = recovery.saved_target
        if rl is not None:
            fields += (
                "resources.generator_gpus",
                "resources.max_concurrent_rollouts",
                "generator.max_num_seqs",
                "generator.max_num_batched_tokens",
            )
        inputs = plan_inputs(
            model,
            train,
            dp=mesh.dp,
            rl=rl,
            saved_target=saved_target,
            serving_replicas=len(allocation.generator_device_ids) if rl is not None else None,
        )
        if rl is not None:
            grouped = isinstance(rl.schedule, AsyncConfig) and rl.schedule.group_mode
            stream = rl.stream_training
            if grouped or stream is not None:
                target = rl.algorithm.num_prompts_per_step
                admission = "eligible" if grouped else "fixed_draw"
                description = (
                    f"schedule={type(rl.schedule).__name__} admission={admission} target_groups={target} "
                    f"dispatch={stream.dispatch if stream else 'whole'} "
                    f"min_ready_groups={stream.groups_per_batch if stream else target}"
                )
                if stream is not None and stream.ready_window is not None:
                    description += f" ready_window={stream.ready_window}"
                if isinstance(rl.schedule, AsyncConfig):
                    span = rl.schedule.windowed_fifo_batches
                    description += (
                        f" capacity={rl.schedule.effective_window * target} "
                        f"selection_span={span * target if span else 'all'} max_policy_age={rl.schedule.max_policy_age}"
                    )
                    if rl.schedule.checkpoint_prefetch_groups:
                        description += f" checkpoint_prefetch_groups={rl.schedule.checkpoint_prefetch_groups}"
                    if rl.schedule.max_lookahead_groups is not None:
                        description += f" launch_limit={rl.schedule.group_launch_limit(target)}"
                checks.append(Check("pass", ("schedule", "stream_training"), description))
        if saved_target is not None and recovery is None:
            # A saved budget still requires an actual checkpoint when
            # train.global_batch_size is explicit and matches that budget.
            recovery = RecoveryPlan(saved_target=saved_target)
        if recovery is not None and saved_target is None and inputs.target_source == "auto":
            # Partial DCP metadata is a restore request. Never pin the
            # candidate's fresh DP budget in place of an unknown saved one.
            inputs = replace(inputs, token_target=None, target_source=None)
        if inputs.kind == "grain" and inputs.token_target is None:
            checks.append(
                Check("pending", fields, "Supply the Grain checkpoint target before binding the input budget.")
            )
        else:
            checks.append(Check("pass", fields, f"Resolved {inputs.kind} input budget with DP={mesh.dp}."))
        checks.extend(Check("pending", fields, reason) for reason in inputs.pending)
        fields = ("model.name", "model.tp", "model.ep", "model.ep_backend", "model.pp")
        from .shapes import inspect_shapes

        shapes = inspect_shapes(model, dp_shard=mesh.dp_shard, layouts=analyze_shapes)
        checks.extend(Check("pending", fields, reason) for reason in shapes.pending)
        if shapes.num_layers is not None:
            checks.append(Check("pass", fields, f"Checked decoder geometry for {shapes.num_layers} layers."))
        if analyze_shapes:
            from .costs import estimate_costs

            fields = ("cluster.gpu_memory_gb", "model.dtype", "train.optimizer.name")
            costs = estimate_costs(
                model, train, cluster=cluster, mesh=mesh, allocation=allocation, shapes=shapes, rl=rl
            )
            checks.extend(Check("fail", fields, reason) for reason in costs.capacity_violations)
            checks.extend(Check("pending", fields, reason) for reason in costs.pending)
        else:
            checks.append(Check("pending", fields, "Set analyze_shapes=True to inspect parameter layouts and costs."))
        checks.append(
            Check(
                "pending",
                ("cluster.gpu_memory_gb", "model.ep_backend"),
                "Verify device capability, installed kernels, communication and peak memory on workers.",
            )
        )
    except ValueError as exc:
        checks.append(Check("fail", fields, str(exc)))
    return Candidate(cluster.nodes, allocation, mesh, execution, inputs, tuple(checks), shapes, costs, recovery)


def _validated_recipe(
    model: ModelConfig | None, train: TrainConfig | None, rl: RLConfig | None
) -> tuple[ModelConfig, TrainConfig, RLConfig | None, str]:
    if rl is not None:
        if model is not None or train is not None or not isinstance(rl, RLConfig):
            raise ValueError("Supply only rl=RLConfig(...) for RL. Omit model and train.")
        rl = RLConfig.model_validate(rl.model_copy(deep=True))
        model, train = rl.model, rl.train
        recipe = rl.model_dump(mode="json")
    else:
        if not isinstance(model, ModelConfig) or not isinstance(train, TrainConfig):
            raise ValueError("Supply model=ModelConfig(...) and train=TrainConfig(...) together, or supply rl.")
        if train.receives_rollouts:
            raise ValueError("Rollout batches require the full rl=RLConfig(...) for preflight.")
        model = ModelConfig.model_validate(model.model_copy(deep=True))
        train = TrainConfig.model_validate(train.model_copy(deep=True))
        recipe = {"model": model.model_dump(mode="json"), "train": train.model_dump(mode="json")}
    # Layer rules are first-match-wins. Canonical sorting must preserve that order.
    if train.optimizer.layer_lr_overrides is not None:
        recipe["train"]["optimizer"]["layer_lr_overrides"] = list(train.optimizer.layer_lr_overrides.items())
    return model, train, rl, digest(recipe)


def build_plan(
    *,
    cluster: ClusterConfig,
    model: ModelConfig | None,
    train: TrainConfig | None,
    rl: RLConfig | None,
    node_counts: Iterable[int] | None,
    saved_target: int | None,
    checkpoint: Mapping[str, object] | None,
    next_step: Mapping[str, object] | None,
    analyze_shapes: bool,
    admitted_recovery: RecoveryPlan | None = None,
) -> PreflightPlan:
    if not isinstance(cluster, ClusterConfig):
        raise TypeError("cluster must be a ClusterConfig")
    if type(analyze_shapes) is not bool:
        raise ValueError("analyze_shapes must be a boolean")
    model, train, rl, fingerprint = _validated_recipe(model, train, rl)
    counts = (cluster.nodes,) if node_counts is None else tuple(node_counts)
    if not counts or any(type(n) is not int or n < 1 for n in counts):
        raise ValueError("node_counts must contain at least one positive integer and no other values")
    if checkpoint is not None and (rl is not None or not train.uses_grain or saved_target is not None):
        raise ValueError("Supply checkpoint only for Grain and omit saved_target. The checkpoint owns its budget.")
    if next_step is not None and checkpoint is None:
        raise ValueError("next_step needs checkpoint metadata from the same Grain planner.")
    if admitted_recovery is not None and (
        rl is not None or not train.uses_grain or saved_target is not None or checkpoint is not None or len(counts) != 1
    ):
        raise ValueError("Bind one admitted Grain recovery to its selected candidate without additional metadata.")
    candidates = tuple(
        _candidate(
            cluster.model_copy(update={"nodes": n}),
            model,
            train,
            rl,
            saved_target,
            checkpoint,
            next_step,
            analyze_shapes,
            admitted_recovery,
        )
        for n in sorted(set(counts))
    )
    # An elastic run owns one logical token budget. Prefer the requested
    # size, then the smallest feasible candidate if the request cannot run.
    automatic = [c for c in candidates if c.valid and c.inputs and c.inputs.target_source == "auto"]
    if len(candidates) > 1 and automatic:
        base = next((c for c in automatic if c.nodes == cluster.nodes), automatic[0])
        target = base.inputs.token_target
        candidates = tuple(
            replace(c, inputs=replace(c.inputs, token_target=target, target_source="planned"))
            if c.inputs and c.inputs.target_source == "auto"
            else c
            for c in candidates
        )
    numerics = None
    if rl is not None:
        from titaninfra.config._rl_numerics import resolve_numerics

        numerics = resolve_numerics(rl)
    return PreflightPlan(VERSION, "rl" if rl else "training", fingerprint, cluster, candidates, numerics)
