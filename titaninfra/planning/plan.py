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
from titaninfra.config._dist_muon import resolve_dist_muon, validate_muon_layout
from titaninfra.config._execution import Execution, resolve_execution, validate_grain_graph_streams
from titaninfra.config._grain import validate_grain_decoder, validate_grain_record_batch
from titaninfra.config._kernels import moonvit_sdpa_targets, validate_kernel_selection
from titaninfra.config._moe_balance import validate_bias_schedule
from titaninfra.config._regions import validate_region_training

from .inputs import InputPlan, RLInputPlan, _restores_grain_cursor, plan_inputs, validate_grain_visibility
from .mesh import Allocation, Mesh, allocate, resolve_mesh

if TYPE_CHECKING:
    from titaninfra.config import AdamWConfig, DistMuonConfig, StreamConfig
    from titaninfra.config._rl_numerics import ResolvedNumerics

    from .costs import CostReport
    from .ownership import ParameterOwnership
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
    # Rebuilt from the fingerprinted recipe on admission. A verified legacy
    # checkpoint may require its original optimizer instead at bind time.
    draft_optimizer: AdamWConfig | DistMuonConfig | None = None
    ownership: ParameterOwnership | None = None

    @property
    def valid(self) -> bool:
        return all(check.status != "fail" for check in self.checks)

    @property
    def pending(self) -> tuple[Check, ...]:
        return tuple(check for check in self.checks if check.status == "pending")

    def _report(self) -> dict:
        """Use the same version-2 projection for both export and launch binding."""
        result = asdict(self)
        del result["draft_optimizer"], result["ownership"]
        if isinstance(self.inputs, RLInputPlan):
            # Version 2 binds schedule and draw semantics through recipe_sha256.
            del result["inputs"]["update_target"], result["inputs"]["draw_limit"]
        if self.shapes is not None and self.shapes.lora is None:
            del result["shapes"]["lora"]
        if self.execution is not None and not self.execution.pending:
            del result["execution"]["pending"]
        if self.recovery is not None:
            # Historical v2 plans omit fields for inactive checkpoint contracts.
            for key in ("matrix_layout", "draft_target_sha256", "graph_mode"):
                if result["recovery"][key] is None:
                    del result["recovery"][key]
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
        streams: list[StreamConfig] | None = None,
        rl: RLConfig | None = None,
        nodes: int | None = None,
        observed: RuntimeReceipt | None = None,
        compile_cache: CompileCacheConfig | None = None,
    ) -> PlanResolution:
        """Trace the original recipe and optional observations against one admitted candidate.

        Pass the same model, train and optional streams or RL config as in preflight. This
        inspection reads no workers or files and does not extend the wire plan.
        Pass the intended launch policy explicitly. Omission uses the static
        default even when the process environment contains a cache override.
        """
        from .resolution import explain_candidate

        candidate = self.require_valid(nodes)
        model, train, rl, fingerprint = _validated_recipe(model, train, rl, streams=streams)
        if fingerprint != self.recipe_sha256 or (rl is not None) != (self.workload == "rl"):
            raise ValueError("Recipe differs from preflight. Supply the original configuration or rebuild the plan.")
        critic = rl.algorithm.critic if rl is not None and isinstance(rl.algorithm, PPOConfig) else None
        multiplier = critic.lr_multiplier if critic is not None else None
        return explain_candidate(
            candidate, model, train, fingerprint, observed, rl=rl, value_head_multiplier=multiplier,
            streams=streams, compile_cache=compile_cache, rl_numerics=self.rl_numerics,
        )

    def summary(self) -> str:
        lines = []
        for c in self.candidates:
            state = "pass" if c.valid else "fail"
            axes = f" DP={c.mesh.dp} shard={c.mesh.dp_shard} EP={c.mesh.ep}" if c.mesh else ""
            lines.append(f"nodes={c.nodes} {state}{axes} pending={len(c.pending)}")
            if c.inputs is not None and c.inputs.kind == "grain" and c.execution is not None:
                mode = "pending" if c.execution.pending else c.execution.mode
                lines.append(f"  accelerator_graph={mode} ({c.execution.reason})")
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


def _saved_graph_schedule(recovery: RecoveryPlan | None) -> Mapping[str, object] | None:
    """Only project the mode from an already checked FULL schedule, including legacy eager."""
    if recovery is None or recovery.graph_mode is None:
        return None
    return {} if recovery.graph_mode == "off" else {"accelerator_graph": {"mode": recovery.graph_mode}}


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
    draft_optimizer: AdamWConfig | DistMuonConfig | None = None,
    *,
    streams: list[StreamConfig] | None = None,
    graphs_supported: bool | None = None,
) -> Candidate:
    bound_streams = streams
    # Historical cursors own their scheduling and input identities. Do not
    # apply fresh-run assumptions to them or add stream data to v2 reports.
    if streams is not None and (
        checkpoint is not None or admitted_recovery is not None or saved_target is not None
        or train.requires_loss_token_cursor or _restores_grain_cursor(train)
    ):
        streams = None
    checks: list[Check] = []
    allocation = mesh = execution = inputs = shapes = costs = recovery = ownership = None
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
            if model.lora is not None:
                from titaninfra.config.lora import validate_lora_checkpoint

                fields = (
                    "model.lora", "train.last_save_model_only", "train.last_save_in_hf", "train.exclude_from_loading"
                )
                validate_lora_checkpoint(train)
        fields = ("train.optimizer.name", "model.param_dtype", "train.optimizer.dist_muon_compile_ns")
        train.validate_optimizer_precision(model.param_dtype)
        # A worker has only the approved projection. Initial checkpoint planning
        # validates the full optimizer header in plan_recovery below.
        saved_layout = admitted_recovery.matrix_layout if admitted_recovery is not None else None
        if train.optimizer.name == "DistMuon" or saved_layout is not None:
            fields += ("train.optimizer.dist_muon_ns_backend", "train.optimizer.max_nccl_ctas_for_comms")
            resolve_dist_muon(train, model, dp_shard=mesh.dp_shard, saved_matrix_layout=saved_layout)
        else:
            validate_muon_layout(train, model, rl_dp_shard=mesh.dp_shard if rl is not None else None)
        train.validate_qk_clip(model)
        checks.append(Check("pass", fields, "Optimizer layout satisfies the configured mesh checks."))
        profile = None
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
            profile = validate_grain_decoder(model, train, dp_shard=mesh.dp_shard, streams=streams)
            if streams is not None:
                from titaninfra.config.data import validate_scheduling_combination

                # RecordV1 names and actual coverage are bound by the worker.
                fields = ("streams", "train.val_streams", "train.mix_unit", "train.steps", "train.grain_budget_policy")
                validate_scheduling_combination(streams, train, check_stream_ids=False)
                fields = ("streams", "train.global_batch_size", "train.local_batch_size", "model.pp")
                validate_grain_record_batch(model, train, streams, dp=mesh.dp)
                if model.pp > 1:
                    from titaninfra.config._pipeline import validate_grain_pipeline_streams

                    validate_grain_pipeline_streams(streams, weighted=False)
                if train.speculative is not None:
                    from titaninfra.config.mtp import validate_mtp

                    fields = ("streams", "train.speculative")
                    validate_mtp(model, train, train.speculative, streams=streams)
                fields = ("model.attn_mask_type", "streams", "train.val_streams")
                validate_grain_visibility(model, streams, causal_text=profile in ("kimi_vl", "dp8"))
            if train.val_streams:
                fields = ("model.attn_mask_type", "train.val_streams")
                validate_grain_visibility(model, train.val_streams)
        fields = ("train.global_batch_size", "train.local_batch_size", "train.seq_len", "model.num_pp_microbatches")
        must_resume = train.requires_loss_token_cursor
        if must_resume and not train.uses_grain:
            checks.append(Check(
                "pending", ("checkpoint.dataloader", "train.mix_unit"),
                "Verify the historical full_preload v4 loss_tokens cursor at launch.",
            ))
        if checkpoint is not None or admitted_recovery is not None or saved_target is not None or (
            must_resume and train.uses_grain
        ):
            from .recovery import RecoveryPlan, plan_recovery

            fields = ("checkpoint.data", "checkpoint.info", "train.global_batch_size", "next_step")
            if checkpoint is not None:
                recovery = plan_recovery(
                    model, train, dp=mesh.dp, checkpoint=checkpoint, next_step=next_step, streams=bound_streams,
                )
            elif admitted_recovery is not None:
                recovery = admitted_recovery
            elif must_resume:
                # A saved budget alone cannot attest the historical draw unit.
                recovery = RecoveryPlan(
                    saved_target=saved_target,
                    pending=("Supply the matching Grain loss_tokens cursor before training.",),
                )
            if recovery is not None:
                if (recovery.draft_target_sha256 is not None) != getattr(train.speculative, "draft_only", False):
                    raise ValueError("Grain recovery must preserve the approved draft_only target identity.")
                checks.extend(Check("pending", fields, reason) for reason in recovery.pending)
                saved_target = recovery.saved_target
        input_fields = fields
        fields = ("model.name", "model.kernel_impls", "train.data_loading", "train.accelerator_graph")
        if model.kernels.overrides:
            fields += ("model.kernels.overrides",)
        if rl is None:
            validate_bias_schedule(model, train)
            validate_kernel_selection(model, train)
            validate_region_training(model, train)
        # A restored capture must still accept the actual streams. Without
        # a saved schedule, keep a partial restore pending until selection.
        saved_schedule = _saved_graph_schedule(recovery)
        if saved_schedule is not None:
            streams = bound_streams
        execution = resolve_execution(
            train, model, rl=rl, streams=streams, graphs_supported=graphs_supported, saved_schedule=saved_schedule,
        )
        if profile is not None and streams is not None:
            if not execution.disable_accelerator_graphs:
                fields += ("streams",)
            validate_grain_graph_streams(train, streams, profile=profile, execution=execution)
        checks.append(Check("pending" if execution.pending else "pass", fields, execution.reason))
        if model.kernels.overrides:
            if moonvit_sdpa_targets(model):
                checks.append(Check(
                    "pending", ("train.freeze_params", "model.kernels.overrides"),
                    "Verify message SFT input and the frozen vision encoder on the actual model.",
                ))
            checks.append(Check(
                "pending", ("model.kernels.overrides",),
                "Verify the transformed components before partitioning and CUDA bindings on each owning trainer rank.",
            ))
        fields = input_fields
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
            execution=execution,
            # Recovery already checked the saved token target under its
            # original packing semantics. Only fresh bindings infer whole rows.
            streams=streams if rl is None and recovery is None else None,
            serving_replicas=len(allocation.generator_device_ids) if rl is not None else None,
        )
        if rl is not None:
            if not isinstance(inputs, RLInputPlan) or inputs.prompt_groups is None:
                raise ValueError("RL execution requires a rollout input plan with prompt groups.")
            grouped = inputs.update_target == "eligible_groups"
            stream = rl.stream_training
            if grouped or stream is not None:
                target = inputs.prompt_groups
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

        mtp = (rl if rl is not None else train).speculative
        if mtp is not None and not mtp.detached:
            fields += ("rl.mtp" if rl is not None else "train.mtp",)
        if model.lora is not None:
            fields += ("model.lora",)
        shapes = inspect_shapes(model, dp_shard=mesh.dp_shard, layouts=analyze_shapes, train=train, rl=rl)
        checks.extend(Check("pending", fields, reason) for reason in shapes.pending)
        if shapes.lora is not None:
            info = shapes.lora
            checks.append(
                Check(
                    "pass",
                    ("model.lora",),
                    f"Resolved {len(info['resolved_paths'])} LoRA projections, "
                    f"{info['trainable_parameters']} of {info['total_parameters']} unique parameters trainable "
                    f"({info['trainable_fraction']:.3%}).",
                )
            )
        if shapes.num_layers is not None:
            message = f"Checked decoder geometry for {shapes.num_layers} layers."
            if mtp is not None and not mtp.detached:
                message += f" Training adds {shapes.effective_layers - shapes.num_layers} prediction block(s)."
            checks.append(Check("pass", fields, message))
        if analyze_shapes:
            from .costs import estimate_costs
            from .shapes import parameter_ownership

            fields = ("train.freeze_params", "train.vision_training", "model.freeze_router", "model.lora")
            ownership = parameter_ownership(model, train, shapes, rl=rl)
            fields = ("cluster.gpu_memory_gb", "model.dtype", "train.optimizer.name")
            costs = estimate_costs(
                model, train, cluster=cluster, mesh=mesh, allocation=allocation, shapes=shapes, rl=rl,
                ownership=ownership,
                saved_matrix_layout=recovery.matrix_layout if recovery is not None else None,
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
    return Candidate(
        cluster.nodes, allocation, mesh, execution, inputs, tuple(checks), shapes, costs, recovery, draft_optimizer,
        ownership,
    )


def _validated_recipe(
    model: ModelConfig | None, train: TrainConfig | None, rl: RLConfig | None,
    *, streams: list[StreamConfig] | None = None,
) -> tuple[ModelConfig, TrainConfig, RLConfig | None, str]:
    if isinstance(train, TrainConfig) and train.grain_end_policy == "cycle":
        raise ValueError("train.grain_end_policy='cycle' has been removed. Start a fresh infinite run.")
    if streams is not None:
        from .inputs import resolve_grain_training

        if not isinstance(train, TrainConfig) or rl is not None or not streams:
            raise ValueError("streams requires ordinary training with at least one stream")
        train = resolve_grain_training(train, streams)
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
        if train.requires_loss_token_cursor:
            # Bind the original unit in the fingerprint only. A fresh recipe
            # omitting mix_unit must not match this recovery-only plan.
            recipe["train"]["mix_unit"] = "loss_tokens"
    # Version 2 fingerprints the effective requests under their original field names.
    settings = recipe if rl is not None else recipe["train"]
    if "speculative" in settings:
        settings["mtp"] = settings.pop("speculative")
    if rl is not None and "speculative" in recipe["generator"]:
        recipe["generator"].pop("speculative")
        recipe["generator"].update(rl.generator.legacy_speculative_fields())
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
    streams: list[StreamConfig] | None = None,
    graphs_supported: bool | None = None,
) -> PreflightPlan:
    if not isinstance(cluster, ClusterConfig):
        raise TypeError("cluster must be a ClusterConfig")
    if type(analyze_shapes) is not bool:
        raise ValueError("analyze_shapes must be a boolean")
    model, train, rl, fingerprint = _validated_recipe(model, train, rl, streams=streams)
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
    mtp = (rl if rl is not None else train).speculative
    draft_optimizer = None
    if mtp is not None and mtp.detached:
        from titaninfra.config.mtp import resolve_mtp_optimizer

        draft_optimizer = resolve_mtp_optimizer(mtp, train.optimizer)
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
            draft_optimizer,
            streams=streams,
            graphs_supported=graphs_supported,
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
