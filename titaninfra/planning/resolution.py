"""On-demand inspection of one preflight candidate and one worker's existing receipts.

No monitoring hooks, engine imports or asset reads. A Grain target counts
logical input tokens. Packed updates may round to whole rows or groups.
Group rates are optimizer rates before any matrix-dependent Muon scaling.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from .kernel_overrides import (
    GeneratorKernelResolution,
    KernelOverrideResolution,
    resolve_generator_kernel_overrides,
    resolve_kernel_overrides,
)

if TYPE_CHECKING:
    from titaninfra.config import CompileCacheConfig, ModelConfig, RLConfig, StreamConfig, TrainConfig
    from titaninfra.config._decoder import DistMuonLayout
    from titaninfra.config._dist_muon import ResolvedDistMuon
    from titaninfra.config._execution import Execution, GraphMode
    from titaninfra.config._rl_numerics import ResolvedNumerics
    from titaninfra.config.optimizer import DistMuonBackend

    from .inputs import RLUpdateTarget, RolloutCapacity
    from .plan import Candidate

type InputMode = Literal["streaming", "full_preload", "rollout"]
type BatchUnit = Literal["input_tokens", "rows", "rollout_slots"]
type GroupRole = Literal["standard", "prediction", "value_head", "freeze", "vision_backbone", "vision_connector"]
type Leaf = Literal["AdamW", "Muon", "DistMuon", "KimiVLDistMuon", "Inkling2DistMuon", "_ForeachInkling2DistMuon"]

_LEGACY_DIST_MUON_LAYOUTS = {
    "KimiVLDistMuon": "kimi_vl",
    "Inkling2DistMuon": "loop",
    "_ForeachInkling2DistMuon": "loop",
}
_VISION_GROUPS: tuple[tuple[GroupRole, Literal["backbone", "connector"]], ...] = (
    ("vision_backbone", "backbone"),
    ("vision_connector", "connector"),
)


@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerGroupReceipt:
    """One leaf group identified by optimizer and group index on the observed rank.

    Record ownership explicitly. Standard groups use their matched layer
    rule or None for the base rate. Use prediction with the same rule
    convention for private built-in heads with an explicit MTP rate.
    Use value_head with rule=None for the dedicated PPO critic group,
    and freeze with the original freeze_params
    regex for a zero-rate in-memory group. Vision SFT groups use the
    declared backbone or connector role with rule=None. The pre-step audit derives
    lr/initial_lr from the group itself. Supply scheduler_lr only from a
    separate scheduler reading. DistMuon uses one stable optimizer_type.
    Record kernel settings only when observed on the bound optimizer.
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
    dist_muon_layout: DistMuonLayout | None = None
    ns_backend: DistMuonBackend | None = None
    compile_ns: bool | None = None
    ns_dtype: Literal["bf16", "fp32"] | None = None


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
    # Historical manifests stored a configured cap here. Only the bound
    # physical.worker_pools vector attests to actual Grain process counts.
    num_workers: int | None = None
    grain_pools: Sequence[Mapping[str, Mapping[str, object]]] | None = None
    # One rank's loader.worker_stats["cache"], kept outside the wire plan.
    grain_cache: Mapping[str, Mapping[str, object]] | None = None
    token_target: int | None = None
    rows_per_step: int | None = None
    rollout_slots: int | None = None
    effective_loss_tokens: int | None = None
    update_step: int | None = None
    optimizer_groups: tuple[OptimizerGroupReceipt, ...] = ()
    # Unique global parameter counts after alias, optimizer and clipping checks.
    trainable_parameters: int | None = None
    frozen_parameters: int | None = None
    # Detached decoder metrics are independent of the scheduled backbone groups.
    # Read mtp/optimizer/{adamw/lr,muon/base_lr} or the AdamW-only mtp/optimizer/lr.
    # Only a separate check of optimizer ownership can attest independent state.
    draft_lr: float | None = None
    draft_muon_lr: float | None = None
    draft_independent_state: bool | None = None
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
class GrainPoolResolution:
    """The producer's bound pool, including inline and inactive tasks."""

    name: str
    workers: int
    cpus: tuple[int, ...]
    reason: str


@dataclass(frozen=True, slots=True, kw_only=True)
class GrainCacheResolution:
    """Current binding and cumulative worker counters on one rank.

    Only row_hits counts delivery from the resident row pool. Offline reads
    can populate that pool before the first row reaches the loader.
    """

    stream_id: str
    materialization: str | None
    materialization_reason: str | None
    prepared_rows: int | None
    prepared_bytes: int | None
    row_hits: int | None
    row_deliveries: int | None
    row_evictions: int | None
    hits: int | None
    misses: int | None
    offline_records: int | None
    offline_rows: int | None
    offline_media_checks: int | None

    @property
    def delivery(self) -> Literal["pending", "preload", "streaming", "mixed"]:
        if not self.row_deliveries or self.row_hits is None:
            return "pending"
        if self.row_hits == 0:
            return "streaming"
        return "preload" if self.row_hits == self.row_deliveries else "mixed"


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
class DraftOptimizerResolution:
    """Private rates before matrix scaling. Rates alone cannot identify restored optimizer state."""

    optimizer_type: Resolution[str]
    lr: Resolution[float]
    muon_lr: Resolution[float] | None
    independent_state: Resolution[bool]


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
    update_target: RLUpdateTarget
    optimizer_steps: int | None
    effective_loss_tokens: int | None
    draw_limit: int | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class RLExecutionResolution:
    """Static settings for packed updates. See compilation for widths, caps and graph decisions.

    Recipe sources describe the supplied config, including values set by a recipe factory.
    The denominator spans ranks and accumulation. Only constant reduction has a known
    numeric budget before sampling. Observed action counts belong to rl_batch.
    """

    rollout_capacity: RolloutCapacity
    nonempty_update_groups: int | None
    attn_mask_type: str
    balance_packed_rows: bool
    max_num_documents_source: Literal["default", "recipe"]
    trim_alignment_source: Literal["default", "recipe"]
    requested_graph: GraphMode
    loss_reduction: Literal["token_mean", "sequence_mean", "constant"]
    denominator: Literal["global_eligible_action_tokens", "global_nonempty_sequences"] | int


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
    requested_graph: GraphMode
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
class SpeculativeResolution:
    """Training assets and proposal source are independent of live worker support."""

    training: Literal["mtp", "dspark"] | None
    owner: Literal["target", "draft"] | None
    raw_model_path: str | None
    warm_start_manifest_sha256: str | None
    generation: Literal["dspark"] | None
    source: Literal["static", "online"] | None
    worker_support: Resolution[bool] | None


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
    dist_muon: ResolvedDistMuon | None = None
    rl_batch: RLBatchResolution | None = None
    rl_numerics: RLNumericsResolution | None = None
    rl_execution: RLExecutionResolution | None = None
    draft_optimizer: DraftOptimizerResolution | None = None
    speculative: SpeculativeResolution | None = None
    trainable_parameters: Resolution[int] | None = None
    frozen_parameters: Resolution[int] | None = None
    grain_cache: tuple[GrainCacheResolution, ...] = ()
    grain_pools: tuple[GrainPoolResolution, ...] = ()


def _grain_pools(actual: RuntimeReceipt, world_size: int) -> tuple[GrainPoolResolution, ...]:
    """Read one complete rank snapshot. The loader owns allocation and CPU placement."""
    snapshots = actual.grain_pools
    if snapshots is None:
        return ()
    if not isinstance(snapshots, (list, tuple)) or len(snapshots) != world_size:
        raise ValueError("grain_pools requires physical.worker_pools for every trainer rank in rank order.")
    pools = snapshots[actual.rank]
    if not isinstance(pools, Mapping) or set(pools) != {"tokenize", "multimodal"}:
        raise ValueError("grain_pools requires this rank's tokenize and multimodal pool receipts.")
    result = []
    for name in ("tokenize", "multimodal"):
        stats = pools[name]
        if not isinstance(stats, Mapping):
            raise ValueError(f"grain_pools[{name!r}] requires a worker pool receipt.")
        count = stats.get("workers")
        cpus, reason = stats.get("cpus"), stats.get("reason")
        if (
            type(count) is not int or count < 0
            or not isinstance(cpus, (list, tuple)) or any(type(cpu) is not int or cpu < 0 for cpu in cpus)
            or count > len(cpus) or len(set(cpus)) != len(cpus)
            or not isinstance(reason, str) or not reason.strip()
        ):
            raise ValueError(f"grain_pools[{name!r}] has invalid workers, cpus or reason.")
        result.append(GrainPoolResolution(name, count, tuple(cpus), reason))
    return tuple(result)


def _grain_cache(
    streams: list[StreamConfig] | None, cache: Mapping[str, Mapping[str, object]] | None,
) -> tuple[GrainCacheResolution, ...]:
    """Explain only explicit or observed IDs. A bundle can supply an ID at binding."""
    if cache is None:
        cache = {}
    if not isinstance(cache, Mapping):
        raise ValueError("grain_cache requires a mapping of stream IDs to worker statistics.")
    ids = dict.fromkeys(s.stream_id for s in streams or () if s.stream_id)
    for sid, values in cache.items():
        if not isinstance(sid, str) or not sid.strip() or not isinstance(values, Mapping):
            raise ValueError("grain_cache requires nonempty stream IDs and per-stream worker statistics.")
        ids[sid] = None
    if streams is not None and len(ids) > len(streams):
        raise ValueError("grain_cache contains a stream ID outside the supplied training streams.")
    return tuple(_grain_stream(sid, cache.get(sid, {})) for sid in ids)


def _grain_stream(sid: str, stats: Mapping[str, object]) -> GrainCacheResolution:
    def count(key: str) -> int | None:
        value = stats.get(key)
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError(f"grain_cache[{sid!r}].{key} must be a nonnegative integer.")
        return value

    mode = stats.get("materialization")
    reason = stats.get("materialization_reason")
    if mode is not None and (not isinstance(mode, str) or mode not in ("preload", "streaming")):
        raise ValueError(f"grain_cache[{sid!r}] has an invalid materialization.")
    if reason is not None and (not isinstance(reason, str) or not reason.strip()):
        raise ValueError(f"grain_cache[{sid!r}] has an invalid materialization_reason.")
    rows, size = count("prepared_rows"), count("prepared_bytes")
    resident = [value > 0 for value in (rows, size) if value is not None]
    if mode is not None:
        resident.append(mode == "preload")
    if any(resident) and not all(resident):
        raise ValueError(f"grain_cache[{sid!r}] has inconsistent materialization and prepared_rows/bytes.")
    hits, deliveries = count("row_hits"), count("row_deliveries")
    if hits is not None and deliveries is not None and hits > deliveries:
        raise ValueError(f"grain_cache[{sid!r}].row_hits exceeds row_deliveries.")
    return GrainCacheResolution(
        stream_id=sid, materialization=mode, materialization_reason=reason,
        prepared_rows=rows, prepared_bytes=size, row_hits=hits, row_deliveries=deliveries,
        row_evictions=count("row_evictions"), hits=count("hits"), misses=count("misses"),
        offline_records=count("offline_records"), offline_rows=count("offline_rows"),
        offline_media_checks=count("offline_media_checks"),
    )


def _training_path(train: TrainConfig, rl: RLConfig | None) -> str:
    recipe = rl if rl is not None else train
    prefix = "rl" if rl is not None else "train"
    return f"{prefix}.mtp" if "mtp" in recipe.model_fields_set else f"{prefix}.speculative"


def _speculative(train: TrainConfig, rl: RLConfig | None) -> SpeculativeResolution | None:
    request = (rl if rl is not None else train).speculative
    # Both spellings have already passed the same RL generator qualification.
    serving = rl.generator.inkling2_dspark if rl is not None else None
    if request is None and serving is None:
        return None
    return SpeculativeResolution(
        training=None if request is None else "dspark" if request.detached else "mtp",
        owner=None if request is None else "draft" if request.detached else "target",
        raw_model_path=request.raw_model_path if request else None,
        warm_start_manifest_sha256=request.warm_start_manifest_sha256 if request else None,
        generation="dspark" if serving else None,
        source=None if serving is None else "static" if serving == "factory" else "online",
        worker_support=Resolution(True, None, "Requires a live DSpark worker receipt", None) if serving else None,
    )


def _compare[T](name: str, requested: T | None, resolved: T | None, source: str, observed: T | None) -> Resolution[T]:
    if observed is not None and resolved is not None:
        if isinstance(resolved, float):
            matches = (type(observed) is float or type(observed) is int) and math.isclose(
                observed, resolved, rel_tol=1e-6
            )
        else:
            matches = type(observed) is type(resolved) and observed == resolved
        if not matches:
            raise ValueError(f"{name} observed={observed!r} differs from {resolved!r} derived from {source}.")
    return Resolution(requested, resolved, source, observed)


def _draft_optimizer(
    candidate: Candidate, train: TrainConfig, rl: RLConfig | None, actual: RuntimeReceipt
) -> DraftOptimizerResolution | None:
    mtp = (rl if rl is not None else train).speculative
    policy = candidate.draft_optimizer
    measured = any(
        value is not None for value in (actual.draft_lr, actual.draft_muon_lr, actual.draft_independent_state)
    )
    if mtp is None or not mtp.detached:
        if policy is not None or measured:
            raise ValueError("Private optimizer evidence requires a detached MTP draft.")
        return None
    if policy is None:
        raise ValueError("The selected candidate is missing its detached draft optimizer.")
    if measured and actual.update_step is None:
        raise ValueError("Draft optimizer evidence requires a one-based update_step.")
    if measured and rl is not None and actual.recipe_sha256 is None:
        raise ValueError("RL draft optimizer evidence requires the matching preflight recipe_sha256.")

    path = _training_path(train, rl)
    requested = mtp.lr if "lr" in mtp.model_fields_set else None
    source = f"{path}.lr" if requested is not None else "DSparkConfig.lr default"
    matrix = None
    if policy.name == "DistMuon":
        matrix = _compare("draft_muon_lr", requested, policy.muon_lr, source, actual.draft_muon_lr)
    elif actual.draft_muon_lr is not None:
        raise ValueError("draft_muon_lr requires a matrix optimizer for the detached draft.")
    # A schema-1 checkpoint can retain AdamW even under a new DistMuon recipe.
    # Only bind_draft_optimizer sees that identity. Never infer it from backbone groups.
    origin = (
        f"train.optimizer.name={train.optimizer.name} for fresh training. "
        "On resume, bind_draft_optimizer must check the saved checkpoint identity."
    )
    return DraftOptimizerResolution(
        optimizer_type=Resolution(None, policy.name, origin, None),
        lr=_compare("draft_lr", requested, policy.lr, source, actual.draft_lr),
        muon_lr=matrix,
        independent_state=_compare(
            "draft_independent_state", None, True, f"{path}.raw_model_path", actual.draft_independent_state
        ),
    )


def _compilation(
    model: ModelConfig,
    train: TrainConfig,
    rl: RLConfig | None,
    execution: Execution,
    capacity: int,
    receipt: RuntimeReceipt,
    compile_cache: CompileCacheConfig | None,
    dist_muon: ResolvedDistMuon | None,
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
    if dist_muon is not None and dist_muon.compile_ns:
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
        requested_graph=train.accelerator_graph,
        trainer_graph=execution,
        generator_enforce_eager=rl.generator.enforce_eager if rl is not None else None,
        token_capacity=capacity,
        trim_alignment=rl.packed_trim_alignment if rl is not None else train.grain_trim_alignment,
        loss_chunks=rl.algorithm.num_loss_chunks if rl is not None else train.loss_num_chunks,
        max_num_documents=rl.max_num_documents if rl is not None else None,
    )


def _rates(
    train: TrainConfig,
    groups: tuple[OptimizerGroupReceipt, ...],
    *,
    value_head_multiplier: float | None,
    dist_muon: ResolvedDistMuon | None,
    rl: RLConfig | None = None,
) -> tuple[GroupRate, ...]:
    """Expose rate rules without guessing parameter ownership from optimizer order."""
    from titaninfra.config.mtp import prediction_lr

    optimizer = train.optimizer
    bases: list[tuple[Leaf, GroupRole, float, str]] = [("AdamW", "standard", optimizer.lr, "train.optimizer.lr")]
    if optimizer.name == "MuonAdamW":
        bases.append(("Muon", "standard", optimizer.muon_lr, "train.optimizer.muon_lr"))
    elif optimizer.name == "DistMuon":
        if dist_muon is None:
            raise ValueError("DistMuon rate inspection requires a resolved layout.")
        optimizer = optimizer._for_layout(dist_muon.layout)
        bases.append(("DistMuon", "standard", optimizer.muon_lr, "train.optimizer.muon_lr"))
    elif (rate := prediction_lr((rl if rl is not None else train).speculative)) is not None:
        bases.append(("AdamW", "prediction", rate, f"{_training_path(train, rl)}.lr"))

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
        kind = group.optimizer_type
        if legacy := _LEGACY_DIST_MUON_LAYOUTS.get(kind):
            if dist_muon is None or dist_muon.layout != legacy:
                raise ValueError(f"Optimizer group {key} optimizer_type={kind!r} requires layout={legacy!r}.")
            kind = "DistMuon"
        if kind == "DistMuon" and dist_muon is not None and optimizer.name == "DistMuon":
            for field, expected in (
                ("dist_muon_layout", dist_muon.layout),
                ("ns_backend", dist_muon.ns_backend),
                ("compile_ns", dist_muon.compile_ns),
                ("ns_dtype", optimizer.muon_ns_dtype),
            ):
                _compare(f"DistMuon{key}.{field}", None, expected, "DistMuon recipe", getattr(group, field))
        elif any(x is not None for x in (group.dist_muon_layout, group.ns_backend, group.compile_ns, group.ns_dtype)):
            raise ValueError(f"Optimizer group {key} has DistMuon settings on a different optimizer type.")
        matched.setdefault((kind, group.role, group.rule), []).append(group)

    rates = []
    single_matrix_rate = dist_muon is not None and dist_muon.layout == "mla_kda"
    for leaf, owner, base, source in bases:
        # K3's matrix optimizer owns a single LR. Layer overrides go to AdamW.
        overrides = {} if leaf == "DistMuon" and single_matrix_rate else optimizer.layer_lr_overrides or {}
        rules: dict[tuple[GroupRole, str | None], tuple[float, str]] = {(owner, None): (1.0, source)}
        for pattern, scale in overrides.items():
            rules[owner, pattern] = scale, f"{source} * train.optimizer.layer_lr_overrides[{pattern!r}]"
        # Only plain AdamW and K3's AdamW side accept specific optimizer entries.
        if owner == "standard" and leaf == "AdamW" and (optimizer.name == "AdamW" or single_matrix_rate):
            if value_head_multiplier is not None:
                rules["value_head", None] = value_head_multiplier, f"{source} * rl.algorithm.critic.lr_multiplier"
            if optimizer.name == "AdamW" and train.uses_grain and train.vision_training is not None:
                for role, name in _VISION_GROUPS:
                    scale = train.vision_training.lr_multiplier_for(name, frozen_by_default=False)
                    if scale is not None:
                        rules[role, None] = scale, f"{source} * train.vision_training.{name}.lr_multiplier"
            # Grain and RL disable gradients before constructing optimizers.
            if not train.receives_rollouts and train.data_loading == "full_preload" and any(
                group.role == "freeze" for group in groups
            ):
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
    streams: list[StreamConfig] | None = None,
    value_head_multiplier: float | None = None,
    compile_cache: CompileCacheConfig | None = None,
    rl_numerics: ResolvedNumerics | None = None,
) -> PlanResolution:
    """Use the already selected grid and budget. Never re-plan on a worker's current allocation."""
    from titaninfra.config._dist_muon import resolve_dist_muon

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
    draft_only = rl is None and getattr(train.speculative, "draft_only", False)
    if draft_only and actual.optimizer_groups:
        raise ValueError("draft_only has no target optimizer_groups. Report private draft rates separately.")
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
    rl_execution = None
    requested: int | None = train.global_batch_size
    tokens = actual.effective_loss_tokens
    if actual.grain_cache is not None and inputs.kind != "grain":
        raise ValueError("grain_cache requires a Grain loader.")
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
            if model.num_pp_microbatches > 1:
                reason += " * model.num_pp_microbatches"
        elif inputs.target_source == "explicit":
            reason = "train.global_batch_size * train.seq_len"
        else:
            reason = "pending saved Grain token target"
        if inputs.budget_policy == "cumulative":
            from titaninfra.config.data import supports_cumulative_rows

            from .inputs import complete_group_layout

            if train.grain_phased:
                reason += ", calibration and main phases keep whole-row rounding"
            elif recovery is not None or inputs.target_source == "saved":
                reason += ", rounding follows the saved Grain cursor"
            elif train.grain_end_policy == "strict":
                if (
                    streams and all(s.pack_strategy == "full_sample" for s in streams)
                    and mesh.dp * train.local_batch_size * model.num_pp_microbatches > 1
                ):
                    reason += ", complete groups pending measured packed rows and finite horizon"
            elif streams and target is not None and supports_cumulative_rows(streams, "infinite"):
                layout = (mesh.dp, train.local_batch_size, model.num_pp_microbatches)
                groups = complete_group_layout(
                    layout, seq_len=train.seq_len, target=target, mode=train.grain_end_policy,
                    budget_policy=inputs.budget_policy, record_batch_size=None,
                )
                if groups:
                    reason += f", nearest complete group of {math.prod(groups)} rows with cumulative carry"
                elif math.prod(layout) > 1:
                    reason += ", whole rows because a full group can exceed the nominal budget"
    elif inputs.kind == "in_memory":
        mode, unit, target, measured = "full_preload", "rows", inputs.rows_per_step, actual.rows_per_step
        reason = (
            "trainer DP * train.local_batch_size * model.num_pp_microbatches"
            if train.global_batch_size == -1
            else "train.global_batch_size"
        )
    else:
        from titaninfra.config import DrGRPOConfig

        from .inputs import RLInputPlan

        if (
            rl is None
            or not isinstance(inputs, RLInputPlan)
            or inputs.rollout_slots is None
            or inputs.prompt_groups is None
            or inputs.group_size is None
        ):
            raise ValueError("RL inspection requires the admitted rollout plan and recipe.")
        mode, unit, target, measured = "rollout", "rollout_slots", inputs.rollout_slots, actual.rollout_slots
        reason = "rl.algorithm.num_prompts_per_step * rl.algorithm.group_size"
        if "global_batch_size" in train.model_fields_set:
            reason = f"train.global_batch_size checked against {reason}"
        else:
            requested = None
        algorithm = rl.algorithm
        if isinstance(algorithm, DrGRPOConfig):
            denominator = inputs.rollout_slots * algorithm.token_normalizer
        elif algorithm.loss_reduction == "sequence_mean":
            denominator = "global_nonempty_sequences"
        else:
            denominator = "global_eligible_action_tokens"
        rl_execution = RLExecutionResolution(
            rollout_capacity=inputs.rollout_capacity,
            nonempty_update_groups=inputs.nonempty_update_groups,
            attn_mask_type=model.attn_mask_type,
            balance_packed_rows=rl.balance_packed_rows,
            max_num_documents_source="recipe" if "max_num_documents" in rl.model_fields_set else "default",
            trim_alignment_source="recipe" if "packed_trim_alignment" in rl.model_fields_set else "default",
            requested_graph=train.accelerator_graph,
            loss_reduction=algorithm.loss_reduction,
            denominator=denominator,
        )
        rl_batch = RLBatchResolution(
            prompt_groups=inputs.prompt_groups,
            group_size=inputs.group_size,
            rollout_slots=inputs.rollout_slots,
            max_candidate_groups=None if inputs.update_target == "eligible_groups" else inputs.max_candidate_groups,
            local_batch_size=train.local_batch_size,
            tokens_per_microbatch_per_dp_rank=inputs.tokens_per_microbatch_per_dp_rank,
            update_target=inputs.update_target,
            optimizer_steps=train.steps if inputs.draw_limit is None else None,
            draw_limit=inputs.draw_limit,
            effective_loss_tokens=tokens,
        )
    counts = (actual.token_target, actual.rows_per_step, actual.rollout_slots)
    if sum(x is not None for x in counts) != int(measured is not None):
        raise ValueError(f"Expected a batch receipt measured in {unit}.")
    if measured is not None and (type(measured) is not int or measured < 1):
        raise ValueError(f"Expected positive {unit} in batch receipt.")
    explicit_mode = not train.receives_rollouts and "data_loading" in train.model_fields_set
    mode_source = (
        "rl.train.receives_rollouts"
        if train.receives_rollouts
        else "train.data_loading"
        if explicit_mode
        else "streaming default"
    )
    if inputs.kind == "grain" and streams and train.grain_end_policy == "strict":
        from titaninfra.config._grain import uses_grain_record_batches

        if uses_grain_record_batches(train, streams):
            from .inputs import resolve_grain_isolation

            if train.local_batch_size == 1:
                mode_source += ", one independent record per local microbatch"
            else:
                _, isolation = resolve_grain_isolation(model, train)
                mode_source += f", {isolation}"
    if actual.num_workers is not None:
        from titaninfra.config.train import _check_saved_worker_options

        _check_saved_worker_options({"num_workers": actual.num_workers})
    if inputs.kind == "grain":
        pools = _grain_pools(actual, mesh.world_size)
        bound = max((pool.workers for pool in pools), default=None)
        workers = Resolution(None, bound, "largest bound Grain pool on this rank", bound)
    else:
        if actual.grain_pools is not None:
            raise ValueError("grain_pools requires a Grain loader.")
        pools = ()
        if actual.num_workers:
            raise ValueError(f"{mode} has no offline pool and requires a historical num_workers of zero.")
        workers = Resolution(None, 0, f"{mode} has no offline pool", None)
    shard_source = "model.dp_shard" if model.dp_shard != -1 else "trainer world / (replicas * CP * TP * PP)"
    dist_muon = None
    if not draft_only and train.optimizer.name == "DistMuon":
        dist_muon = resolve_dist_muon(
            train, model, dp_shard=mesh.dp_shard,
            saved_matrix_layout=recovery.matrix_layout if recovery is not None else None,
        )
    owners = candidate.ownership
    rules = ["model.lora"] if model.lora is not None else []
    if train.freeze_params:
        rules.append(f"train.freeze_params={train.freeze_params!r}")
    if train.vision_training is not None:
        rules.append("train.vision_training")
    if model.freeze_router:
        rules.append("model.freeze_router")
    if draft_only:
        rules.append("train.speculative.draft_only")
    source = ", ".join(rules) or "model parameters"
    active = frozen = None
    if owners is not None:
        if draft_only and (not owners.draft_only or owners.trainable):
            raise ValueError("draft_only needs a fully frozen target")
        active, frozen = owners.trainable_parameters, owners.frozen_parameters
    elif draft_only:
        active = 0
        frozen = candidate.shapes.global_parameters if candidate.shapes is not None else None
    elif candidate.shapes is not None and candidate.shapes.lora is not None:
        info = candidate.shapes.lora
        active, total = info["trainable_parameters"], info["total_parameters"]
        if type(active) is not int or type(total) is not int:
            raise ValueError("LoRA ownership requires integer trainable and total parameter counts.")
        frozen = total - active
    if actual.trainable_parameters is not None or actual.frozen_parameters is not None:
        if any(type(x) is not int or x < 0 for x in (actual.trainable_parameters, actual.frozen_parameters)):
            raise ValueError("Ownership evidence requires both nonnegative global parameter counts.")
    return PlanResolution(
        nodes=candidate.nodes,
        rank=observed.rank if observed else None,
        update_step=actual.update_step,
        global_batch_size=_compare("global_batch_size", requested, target, reason, measured),
        rl_batch=rl_batch,
        rl_execution=rl_execution,
        rl_numerics=_rl_numerics(rl, rl_numerics, actual),
        batch_unit=unit,
        grain_cache=_grain_cache(streams, actual.grain_cache) if inputs.kind == "grain" else (),
        data_loading=_compare(
            "data_loading", train.data_loading if explicit_mode else None, mode, mode_source, actual.data_loading
        ),
        num_workers=workers,
        grain_pools=pools,
        dp=_compare("dp", None, mesh.dp, "dp_replicate * dp_shard", actual.dp),
        dp_replicate=_compare(
            "dp_replicate", model.dp_replicate, mesh.dp_replicate, "model.dp_replicate", actual.dp_replicate
        ),
        dp_shard=_compare("dp_shard", model.dp_shard, mesh.dp_shard, shard_source, actual.dp_shard),
        ep=_compare("ep", model.ep, mesh.ep, "model.ep", actual.ep),
        compilation=_compilation(
            model,
            train,
            rl,
            candidate.execution,
            inputs.tokens_per_microbatch_per_dp_rank,
            actual,
            compile_cache,
            dist_muon,
        ),
        dist_muon=dist_muon,
        draft_optimizer=_draft_optimizer(candidate, train, rl, actual),
        speculative=_speculative(train, rl),
        trainable_parameters=_compare("trainable_parameters", None, active, source, actual.trainable_parameters),
        frozen_parameters=_compare("frozen_parameters", None, frozen, source, actual.frozen_parameters),
        learning_rates=() if draft_only else _rates(
            train,
            actual.optimizer_groups,
            value_head_multiplier=value_head_multiplier,
            dist_muon=dist_muon,
            rl=rl,
        ),
    )
