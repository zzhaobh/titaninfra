"""On-demand inspection of one preflight candidate and one worker's existing receipts.

No monitoring hooks, engine imports or asset reads. A Grain target counts
logical input tokens, even if the actual packed update rounds to a whole row.
Group rates are optimizer rates before any matrix-dependent Muon scaling.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from .kernel_overrides import (
    GeneratorKernelResolution,
    KernelOverrideResolution,
    resolve_generator_kernel_overrides,
    resolve_kernel_overrides,
)

if TYPE_CHECKING:
    from titaninfra.config import CompileCacheConfig, ModelConfig, RLConfig, TrainConfig
    from titaninfra.config._execution import Execution
    from titaninfra.config._rl_numerics import ResolvedNumerics

    from .plan import Candidate

type InputMode = Literal["streaming", "full_preload", "rollout"]
type BatchUnit = Literal["input_tokens", "rows", "rollout_slots"]
type GroupRole = Literal["standard", "value_head", "freeze", "vision_backbone", "vision_connector"]
type Leaf = Literal["AdamW", "Muon", "DistMuon", "KimiVLDistMuon", "Inkling2DistMuon", "_ForeachInkling2DistMuon"]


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
class CompileCostReceipt:
    """Paired timings and planned call count for one region on this worker.

    Set comparable only after checking the shape, stack, layout, numerical
    policy and cache starting conditions. Include preparation and drain.
    """

    region: str
    expected_calls: int | None = None
    measured_savings_per_call_s: float | None = None
    exposed_setup_s: float | None = None
    comparable: bool = False


@dataclass(frozen=True, slots=True, kw_only=True)
class RuntimeReceipt:
    """Observed trainer rank. Omit unavailable fields instead of copying plan values.

    Use the bound loader's token_target, rows_per_step or rollout_slots.
    For a restored plan, optimizer groups refer to the first update after
    the committed step. update_step counts optimizer updates starting at one.
    Copy kernel_overrides from the worker's run_output.state when available.
    For RL include the matching recipe_sha256 alongside the trainer receipt.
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
    effective_loss_tokens: int | None = None
    update_step: int | None = None
    optimizer_groups: tuple[OptimizerGroupReceipt, ...] = ()
    local_compile_regions: tuple[str, ...] | None = None
    kernel_overrides: Mapping[str, object] | None = None
    compile_cost: CompileCostReceipt | None = None
    # Match each observation to the run outside this offline inspector. A trainer
    # rank and a generator replica have independent identities and allocations.
    trainer_performance: Mapping[str, object] | None = None
    generator_replica: int | None = None
    generator_numerics: Mapping[str, object] | None = None
    # Supply the expected version and replica alongside the generator_kernel_request event.
    generator_policy_version: int | None = None
    generator_kernel_overrides: Mapping[str, object] | None = None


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


@dataclass(frozen=True, slots=True, kw_only=True)
class RLBatchResolution:
    """Nominal slots, physical capacity and optimizer boundary for a rollout workload.

    In eligible_groups mode the controller can consume additional prompts until
    the target is met. Only a runtime receipt can supply the masked token count.
    """

    prompt_groups: int
    group_size: int
    rollout_slots: int
    max_candidate_groups: int | None
    local_batch_size: int
    tokens_per_microbatch_per_dp_rank: int
    update_target: Literal["fixed_draw", "bounded_refill", "eligible_groups"]
    optimizer_steps: int
    effective_loss_tokens: int | None


def compile_break_even(
    *,
    expected_calls: int | None = None,
    measured_savings_per_call_s: float | None = None,
    exposed_setup_s: float | None = None,
    comparable: bool = False,
) -> bool | None:
    """Would the expected calls pay for optional compilation on one matched region?

    Compare the same shapes, stack, layout and numerical policy. Count only
    exposed setup time including staging and drain. A slower kernel has negative
    savings. The caller supplies comparability explicitly, never from a cache hit.
    """
    if type(comparable) is not bool:
        raise ValueError("comparable must be a boolean")
    if expected_calls is not None and (type(expected_calls) is not int or expected_calls < 0):
        raise ValueError("expected_calls must be a nonnegative integer")
    for name, value in (
        ("measured_savings_per_call_s", measured_savings_per_call_s),
        ("exposed_setup_s", exposed_setup_s),
    ):
        if value is not None and type(value) is not int and (type(value) is not float or not math.isfinite(value)):
            raise ValueError(f"{name} must be finite")
    if exposed_setup_s is not None and exposed_setup_s < 0:
        raise ValueError("exposed_setup_s must be nonnegative")
    if not comparable or expected_calls is None or measured_savings_per_call_s is None or exposed_setup_s is None:
        return None

    from fractions import Fraction

    # Preserve decimal ties such as three 0.1 s savings against a 0.3 s setup.
    return expected_calls * Fraction(str(measured_savings_per_call_s)) > Fraction(str(exposed_setup_s))


@dataclass(frozen=True, slots=True)
class CompileCacheResolution:
    """Static candidates for cross-run reuse. Binding, execution and hits need worker evidence.

    Cold runs can still reuse work within the run. Neither cold nor off
    imports a previous run. Use compile_break_even with paired measurements
    for a region. Preflight alone cannot infer invocation counts or savings.
    """

    mode: Literal["auto", "cold", "warm", "off"]
    eligible_regions: tuple[str, ...]
    pending_facts: tuple[str, ...]
    break_even: bool | None = None
    measurement: CompileCostReceipt | None = None


@dataclass(frozen=True, slots=True)
class CompilationResolution:
    """Inspect the admitted text layout and separate trainer and generator controls.

    A model's default callbacks are known only after the worker builds its
    transformed spec. A bound callback need not run for every layer or loss.
    """

    model_compile: bool
    local_compile_regions: Resolution[tuple[str, ...]]
    requested_attention_backend: str
    flex_attention_autotune: bool | None
    trainer_graph: Execution
    generator_enforce_eager: bool | None
    token_capacity: int
    trim_alignment: int | None
    loss_chunks: int
    max_num_documents: int | None
    compile_cache: CompileCacheResolution
    kernel_overrides: tuple[KernelOverrideResolution, ...] = ()
    generator_kernel_overrides: tuple[GeneratorKernelResolution, ...] = ()

    @property
    def aligned_widths(self) -> range:
        """Candidate packed widths per DP rank before any CP/TP sharding."""
        stride = self.trim_alignment or self.token_capacity
        return range(stride, self.token_capacity + 1, stride)


@dataclass(frozen=True, slots=True)
class RLNumericsResolution:
    """Launch settings and observed backend configuration, without inferring layer arithmetic."""

    settings: ResolvedNumerics
    trainer_compute_dtype: Resolution[str]
    trainer_master_dtype: Resolution[str]
    trainer_reduce_dtype: Resolution[str]
    generator_replica: int | None
    generator_dtype: Resolution[str]
    generator_logprobs_mode: Resolution[str]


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
    compilation: CompilationResolution
    rl_batch: RLBatchResolution | None = None
    rl_numerics: RLNumericsResolution | None = None


def _compare[T](name: str, requested: T | None, resolved: T | None, source: str, observed: T | None) -> Resolution[T]:
    if observed is not None and resolved is not None:
        if isinstance(resolved, float):
            matches = type(observed) in (float, int) and math.isclose(observed, resolved, rel_tol=1e-6)
        else:
            matches = type(observed) is type(resolved) and observed == resolved
        if not matches:
            raise ValueError(f"{name} observed={observed!r} differs from {resolved!r} derived from {source}.")
    return Resolution(requested, resolved, source, observed)


def _compilation(
    model: ModelConfig,
    train: TrainConfig,
    rl: RLConfig | None,
    execution: Execution,
    capacity: int,
    receipt: RuntimeReceipt,
    compile_cache: CompileCacheConfig | None,
) -> CompilationResolution:
    from titaninfra.config import CompileCacheConfig
    from titaninfra.config._regions import planned_compile_regions

    observed = receipt.local_compile_regions
    if observed is not None and (
        not isinstance(observed, tuple)
        or any(not isinstance(name, str) or not name.strip() for name in observed)
        or len(set(observed)) != len(observed)
        or not {"flex_attention_autotune", "dist_muon_compile_ns"}.isdisjoint(observed)
    ):
        raise ValueError(
            "local_compile_regions requires distinct model region names, excluding tuning and optimizer controls."
        )
    requested = model.local_compile_regions
    expected = planned_compile_regions(model)
    source = "model.local_compile_regions"
    if requested is None:
        source = (
            "model defaults from the transformed worker spec" if expected is None
            else "model adapter with model.compile=False"
        )
    if compile_cache is not None and not isinstance(compile_cache, CompileCacheConfig):
        raise TypeError("compile_cache requires a CompileCacheConfig")
    mode = (compile_cache if compile_cache is not None else CompileCacheConfig()).mode
    tune = (
        rl.flex_attention_autotune
        if rl is not None and model.attn_backend == "flex" and not rl.deterministic_training
        else None
    )
    local_regions = _compare("local_compile_regions", requested, expected, source, observed)
    # A transformed factory can supply the names missing at preflight.
    # Its callback list alone does not prove that any region ran.
    regions = list(expected if expected is not None else observed or ())
    if tune:
        regions.append("flex_attention_autotune")
    if train.optimizer.name == "DistMuon" and train.optimizer.dist_muon_compile_ns:
        regions.append("dist_muon_compile_ns")
    cost = receipt.compile_cost
    worthwhile = None
    if cost is not None:
        if not isinstance(cost, CompileCostReceipt):
            raise TypeError("compile_cost requires a CompileCostReceipt")
        if not isinstance(cost.region, str) or cost.region not in regions:
            raise ValueError("compile_cost.region must match a planned or observed compilation region")
        worthwhile = compile_break_even(
            expected_calls=cost.expected_calls,
            measured_savings_per_call_s=cost.measured_savings_per_call_s,
            exposed_setup_s=cost.exposed_setup_s,
            comparable=cost.comparable,
        )
    pending: tuple[str, ...] = (
        "worker_compatibility", "accepted_artifacts", "hits", "misses", "recompiles", "native_builds",
    )
    if expected is None:
        pending = ("local_compile_regions", *pending)
    overrides = resolve_kernel_overrides(model, rank=receipt.rank, receipt=receipt.kernel_overrides)
    if rl is not None and receipt.kernel_overrides is not None:
        if receipt.recipe_sha256 is None:
            raise ValueError("RL kernel_overrides requires the matching preflight recipe_sha256")
        # Monarch gives all trainer ranks the same ordered single-host CUDA mask.
        expected_device = f"cuda:{receipt.rank}"
        (binding,) = overrides
        if not binding.observed or binding.observed[0].device != expected_device:
            raise ValueError(f"Expected RL trainer kernel bindings on {expected_device}")
    return CompilationResolution(
        compile_cache=CompileCacheResolution(
            mode=mode,
            eligible_regions=tuple(regions) if mode in ("auto", "warm") else (),
            pending_facts=pending,
            break_even=worthwhile,
            measurement=cost,
        ),
        kernel_overrides=overrides,
        generator_kernel_overrides=resolve_generator_kernel_overrides(rl, receipt),
        model_compile=model.compile,
        local_compile_regions=local_regions,
        requested_attention_backend=model.attn_backend,
        flex_attention_autotune=tune,
        trainer_graph=execution,
        generator_enforce_eager=rl.generator.enforce_eager if rl is not None else None,
        token_capacity=capacity,
        trim_alignment=rl.packed_trim_alignment if rl is not None else train.grain_trim_alignment,
        loss_chunks=rl.algorithm.num_loss_chunks if rl is not None else train.loss_num_chunks,
        max_num_documents=rl.max_num_documents if rl is not None else None,
    )


def _rates(
    train: TrainConfig, groups: tuple[OptimizerGroupReceipt, ...], *, value_head_multiplier: float | None,
    model: ModelConfig | None = None,
) -> tuple[GroupRate, ...]:
    """Expose rate rules without guessing parameter ownership from optimizer order."""
    optimizer = train.optimizer
    bases: list[tuple[Leaf, float, str]] = [("AdamW", optimizer.lr, "train.optimizer.lr")]
    if optimizer.name == "MuonAdamW":
        bases.append(("Muon", optimizer.muon_lr, "train.optimizer.muon_lr"))
    elif optimizer.name == "DistMuon":
        leaf: Leaf = "DistMuon"
        if optimizer.dist_muon_compile_ns is not None:
            leaf = "KimiVLDistMuon" if getattr(model, "name", None) == "kimi_k2_7/Kimi-VL-A3B" else "Inkling2DistMuon"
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


def _rl_numerics(
    rl: RLConfig | None, settings: ResolvedNumerics | None, actual: RuntimeReceipt,
) -> RLNumericsResolution | None:
    trainer, replica, generator = actual.trainer_performance, actual.generator_replica, actual.generator_numerics
    supplied = trainer is not None or replica is not None or generator is not None
    if rl is None:
        if supplied or settings is not None:
            raise ValueError("RL numerical evidence requires an RL plan")
        return None
    if settings is None or (supplied and actual.recipe_sha256 is None):
        raise ValueError("RL numerical evidence requires the matching preflight recipe_sha256")
    observed = {}
    if trainer is not None:
        from titaninfra.monitoring.experiment import validate_trainer_performance

        observed = validate_trainer_performance(rl, trainer)["resolved"]
    dtype = mode = None
    if generator is not None or (replica is not None and actual.generator_kernel_overrides is None):
        if (
            type(replica) is not int or not 0 <= replica < rl.resources.generator_gpus
            or not isinstance(generator, Mapping)
            or set(generator) != {"dtype", "logprobs_mode"}
            or type(generator["dtype"]) is not str or generator["dtype"] not in ("bfloat16", "float16", "float32")
            or type(generator["logprobs_mode"]) is not str
        ):
            raise ValueError("Expected one RL generator replica and its numerical settings")
        dtype, mode = generator["dtype"], generator["logprobs_mode"]
    model = rl.model
    return RLNumericsResolution(
        settings=settings,
        trainer_compute_dtype=_compare(
            "compute_dtype", model.dtype, settings.compute_dtype, "model.dtype", observed.get("compute_dtype")
        ),
        trainer_master_dtype=_compare(
            "master_dtype", model.param_dtype, settings.master_dtype, "model.param_dtype", observed.get("master_dtype")
        ),
        trainer_reduce_dtype=_compare(
            "reduce_dtype", model.reduce_dtype, settings.reduction_dtype,
            "model.reduce_dtype", observed.get("reduce_dtype"),
        ),
        generator_replica=replica,
        generator_dtype=_compare("generator_dtype", None, settings.generator_dtype, "vLLM launch", dtype),
        generator_logprobs_mode=_compare(
            "logprobs_mode", rl.rollout.logprobs_mode, settings.logprobs_mode, "rollout.logprobs_mode", mode
        ),
    )


def explain_candidate(
    candidate: Candidate,
    model: ModelConfig,
    train: TrainConfig,
    fingerprint: str,
    observed: RuntimeReceipt | None,
    *,
    rl: RLConfig | None = None,
    value_head_multiplier: float | None = None,
    compile_cache: CompileCacheConfig | None = None,
    rl_numerics: ResolvedNumerics | None = None,
) -> PlanResolution:
    """Use the already selected grid and budget. Never re-plan on a worker's current allocation."""
    mesh, inputs = candidate.mesh, candidate.inputs
    if mesh is None or inputs is None or candidate.execution is None:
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
    rl_batch = None
    requested: int | None = train.global_batch_size
    tokens = actual.effective_loss_tokens
    if tokens is not None and (inputs.kind != "rl" or type(tokens) is not int or tokens < 0):
        raise ValueError("effective_loss_tokens requires a nonnegative integer from an RL batch.")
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
        from titaninfra.config import AsyncConfig

        from .inputs import RLInputPlan

        if rl is None or not isinstance(inputs, RLInputPlan) or inputs.rollout_slots is None:
            raise ValueError("RL inspection requires the admitted rollout plan and recipe.")
        mode, unit, target, measured = "rollout", "rollout_slots", inputs.rollout_slots, actual.rollout_slots
        reason = "rl.algorithm.num_prompts_per_step * rl.algorithm.group_size"
        if "global_batch_size" not in train.model_fields_set:
            requested = None
        group_mode = isinstance(rl.schedule, AsyncConfig) and rl.schedule.group_mode
        prompts = rl.algorithm.num_prompts_per_step
        rl_batch = RLBatchResolution(
            prompt_groups=prompts,
            group_size=rl.algorithm.group_size,
            rollout_slots=inputs.rollout_slots,
            max_candidate_groups=None if group_mode else inputs.max_candidate_groups,
            local_batch_size=train.local_batch_size,
            tokens_per_microbatch_per_dp_rank=inputs.tokens_per_microbatch_per_dp_rank,
            update_target=(
                "eligible_groups" if group_mode else "bounded_refill" if inputs.max_candidate_groups > prompts
                else "fixed_draw"
            ),
            optimizer_steps=train.steps,
            effective_loss_tokens=tokens,
        )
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
        global_batch_size=_compare("global_batch_size", requested, target, reason, measured),
        rl_batch=rl_batch,
        rl_numerics=_rl_numerics(rl, rl_numerics, actual),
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
        compilation=_compilation(
            model, train, rl, candidate.execution,
            inputs.tokens_per_microbatch_per_dp_rank, actual, compile_cache,
        ),
        learning_rates=_rates(train, actual.optimizer_groups, value_head_multiplier=value_head_multiplier, model=model),
    )
