"""Plan input budgets from a proposed trainer mesh without opening a dataset or checkpoint."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import prod
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from titaninfra.config import ModelConfig, RLConfig, StreamConfig, TrainConfig
    from titaninfra.config._execution import Execution
    from titaninfra.data.elastic_plan import StepPlan

type RLUpdateTarget = Literal["fixed_draw", "bounded_refill", "eligible_groups"]


@dataclass(frozen=True, slots=True)
class InputPlan:
    """Input capacity for one step. Unknown or inapplicable counts stay unset.

    Dense rows count physical sequences across DP. RL slots count requested
    rollouts before filtering. An RL update can be skipped, so any proven
    accumulation count applies only to nonempty updates.
    Grain token budgets count nonpadding inputs. For ordered record
    batches the target instead reserves capacity for whole examples.
    """

    kind: Literal["in_memory", "rl", "grain"]
    tokens_per_microbatch_per_dp_rank: int
    pending: tuple[str, ...]
    rows_per_accumulation_group: int | None = None
    rows_per_step: int | None = None
    gradient_accumulation_steps: int | None = None
    microbatches_per_step: int | None = None
    prompt_groups: int | None = None
    group_size: int | None = None
    rollout_slots: int | None = None
    nonempty_update_groups: int | None = None
    token_target: int | None = None
    budget_policy: Literal["exact", "cumulative"] | None = None
    target_source: Literal["saved", "explicit", "auto", "planned"] | None = None

    @staticmethod
    def prepared_row_bytes(
        stream: StreamConfig,
        *,
        source_records: int | None,
        seq_len: int,
        steps: int | None,
        target: int | None,
        mode: str,
        shuffle: bool,
        streams: list[StreamConfig],
        budget_policy: str = "exact",
    ) -> int | None:
        """Bound an optional pool of unshuffled rows without opening the source.

        For text this is only a cap. The worker must observe a repeated
        pass before preparation and charge actual storage against both the
        cap and its live allowance. A long document may span many rows.
        """
        from titaninfra.config import PackStrategy
        from titaninfra.config.data import grain_full_row_layout, supports_prepack

        if (
            type(source_records) is not int or source_records <= 0
            or type(target) is not int or target <= 0 or type(seq_len) is not int or seq_len <= 0
            or shuffle is not False or stream not in streams
            or stream.remote is not None
        ):
            return None
        if stream.data_type == "text":
            if (
                len(streams) != 1 or type(steps) is not int or steps <= 0
                or stream.resolution_policy is not None or stream.validate_template_alignment
                or stream.proportion == 0 or stream.choose is not None or stream.repeat is not None
                or not (
                    grain_full_row_layout(streams, mode, budget_policy)
                    or (
                        mode == "infinite" and stream.pack_strategy == PackStrategy.SENTENCE_BOUNDARY
                        and stream.proportion is None
                    )
                )
            ):
                return None
            # Limit dense storage by scheduled work, not one row per
            # document. Short sentence cuts can exhaust this cap earlier.
            tokens = steps * target
            return 4096 * (source_records + tokens // seq_len + 1) + 64 * tokens
        if not supports_prepack(stream):
            return None
        if mode == "strict":
            repeat = stream.repeat
            if (
                steps is not None or repeat is None or repeat < 2 or not repeat.is_integer()
                or any(s.repeat is None for s in streams)
            ):
                return None
        elif mode == "infinite":
            if type(steps) is not int or steps <= 0 or any(s.choose or s.repeat for s in streams):
                return None
            # The projected share only bounds the reuse estimate. Actual
            # repeated reads determine whether the worker prepares rows.
            demand = steps * target
            if len(streams) > 1 or stream.proportion is not None:
                weights = [s.proportion for s in streams if s.proportion is not None]
                if not stream.proportion or len(weights) != len(streams):
                    return None
                demand *= stream.proportion / sum(weights)
            if demand <= source_records * seq_len:
                return None
        else:
            return None
        # At most one padded row per record. Allow 29 B/token for three
        # int64 tensors, a bool mask and float32 weights, plus packed payload
        # and per-record metadata. An oversized actual charge stays streaming.
        return source_records * (4096 + 64 * seq_len)


@dataclass(frozen=True, slots=True)
class RolloutCapacity:
    """Bounds for one training draw. A ready group can still wait on tools or a sticky session."""

    serving_replicas: int
    rollout_workers: int
    ready_groups: int
    request_limit: int
    global_credits: int | None
    credits_per_replica: int | None
    max_num_seqs: int
    max_num_batched_tokens: int | None
    max_model_len: int
    max_prompt_tokens: int
    max_response_tokens: int
    credit_backlog_possible: bool | None


@dataclass(frozen=True, slots=True, kw_only=True)
class RLInputPlan(InputPlan):
    """Keep rollout-specific fields out of the ordinary training admission record."""

    rollout_capacity: RolloutCapacity
    max_candidate_groups: int
    max_candidate_requests: int
    # Derived from the fingerprinted schedule and dataset contract. Keep
    # these out of the version-2 admission record (Candidate._report).
    update_target: RLUpdateTarget
    draw_limit: int | None


def microbatch_token_capacity(train: TrainConfig) -> int:
    """Physical tokens per trainer DP rank before packing, trimming or sharding."""
    return train.local_batch_size * train.seq_len


def _rollout_capacity(rl: RLConfig, replicas: int) -> RolloutCapacity:
    from titaninfra.config.gpu import replica_request_limit, resolve_generator_slots
    from titaninfra.config.vllm import DEFAULT_SERVER_MAX_MODEL_LEN

    resources, algorithm = rl.resources, rl.algorithm
    ready = min(algorithm.num_prompts_per_step, resources.max_concurrent_rollout_groups)
    credits = resources.max_concurrent_rollouts if resources.global_rollout_pool else None
    slots = resolve_generator_slots(resources, rl.generator, replicas=replicas)
    return RolloutCapacity(
        serving_replicas=replicas,
        rollout_workers=resources.rollout_workers,
        ready_groups=ready,
        request_limit=resources.max_concurrent_rollouts,
        global_credits=credits,
        credits_per_replica=replica_request_limit(credits, replicas) if credits is not None else None,
        max_num_seqs=slots,
        max_num_batched_tokens=rl.generator.max_num_batched_tokens,
        max_model_len=rl.generator.max_model_len or DEFAULT_SERVER_MAX_MODEL_LEN,
        max_prompt_tokens=rl.rollout.max_prompt_tokens,
        max_response_tokens=rl.rollout.max_response_tokens,
        credit_backlog_possible=ready * algorithm.group_size > credits if credits is not None else None,
    )


def bind_target(
    seq_len: int,
    global_batch_size: int,
    *,
    dp: int,
    local_batch_size: int,
    pipeline_microbatches: int = 1,
    saved: int | None = None,
) -> int:
    if (
        any(
            type(x) is not int or x < 1
            for x in (seq_len, dp, local_batch_size, pipeline_microbatches, saved if saved is not None else 1)
        )
        or type(global_batch_size) is not int
    ):
        raise ValueError("invalid dimensions")
    if global_batch_size == -1 and saved is not None:
        return saved
    rows = dp * local_batch_size * pipeline_microbatches if global_batch_size == -1 else global_batch_size
    target = seq_len * rows
    if target <= 0 or saved is not None and target != saved:
        raise ValueError("target override conflicts with saved budget")
    return target


def saved_group_layout(planner: Mapping[str, object]) -> tuple[int, ...]:
    """Absence on a saved cursor fixes the historical whole-row rounding rule."""
    if "group_layout" not in planner:
        return ()
    layout = planner["group_layout"]
    if (
        not isinstance(layout, (list, tuple)) or len(layout) != 3
        or any(type(n) is not int or n < 1 for n in layout) or prod(layout) == 1
    ):
        raise ValueError("Invalid Grain group_layout. Restore the saved DP, local rows and pipeline microbatches.")
    return tuple(layout)


def complete_group_layout(
    group_layout: tuple[int, ...], *, seq_len: int, target: int, mode: str, budget_policy: str,
    record_batch_size: int | None, saved: tuple[int, ...] | None = None,
    finite_rows: int | None = None, steps: int | None = None,
) -> tuple[int, ...]:
    """Keep the saved logical prefix on resize. Placement uses the live mesh.

    Infinite streams must fit one full group per budget indefinitely.
    A measured finite quota needs a group per nonterminal update and a
    nonempty tail. Its exact token total determines the cumulative target.
    """
    layout = group_layout if saved is None else saved
    if not layout:
        return ()
    if len(layout) != 3 or any(type(n) is not int or n < 1 for n in layout):
        raise ValueError("Invalid Grain group_layout dimensions")
    rows = prod(layout)
    if budget_policy == "cumulative" and record_batch_size is None and rows > 1:
        if mode == "infinite" and finite_rows is None and rows * seq_len <= target:
            return layout
        if (
            mode == "strict" and type(steps) is int and steps > 1
            and type(finite_rows) is int and finite_rows > (steps - 1) * rows
        ):
            return layout
    if saved:
        raise ValueError("Saved Grain group_layout conflicts with the packed cumulative token budget")
    return ()


def finite_prefix_limit(total_rows: int, steps: int, step: int, group_rows: int) -> int:
    """Maximum cumulative rows after one-based step, reserving the last real row."""
    if step == steps:
        return total_rows
    return ((total_rows - 1) // group_rows - (steps - step - 1)) * group_rows


def finite_group_progress(
    *, rows: int, tokens: int, step: int, total_rows: int, total: int, steps: int, longest: int, group_rows: int,
) -> bool:
    """Verify the saved prefix and remaining capacity without rescanning rows."""
    if (
        any(type(x) is not int for x in (rows, tokens, step, total_rows, total, steps, longest, group_rows))
        or not 0 <= step <= steps or steps < 2 or group_rows < 2 or longest < 1
        or total_rows <= (steps - 1) * group_rows or not total_rows + longest - 1 <= total <= total_rows * longest
    ):
        return False
    if step == 0:
        return rows == tokens == 0
    if step == steps:
        return rows == total_rows and tokens == total
    remaining = total_rows - rows
    if (
        rows % group_rows or not step * group_rows <= rows <= finite_prefix_limit(total_rows, steps, step, group_rows)
        or not rows <= tokens <= rows * longest or not remaining <= total - tokens <= remaining * longest
    ):
        return False
    # Unconstrained rounding stays within half a group. A mandatory group
    # can carry excess forward, and reserving all later groups can force
    # a deficit. In both cases at most one group's excess accrues per step.
    capacity = group_rows * longest * steps
    excess = max(0, capacity - total)
    lower = -max(capacity, 2 * (steps - step) * excess)
    upper = max(capacity - 1, 2 * excess) + 2 * (step - 1) * excess
    return lower <= 2 * (tokens * steps - step * total) <= upper


def finite_group_prefix_matches(
    lengths: Sequence[int], group_rows: int, *, prior_rows: int, prior_tokens: int, step: int,
    total_rows: int, total: int, steps: int,
) -> bool:
    """Check adjacent choices only where another group was feasible."""
    if not lengths or not 1 <= step <= steps or group_rows < 2 or prior_rows % group_rows:
        return False
    rows = prior_rows + len(lengths)
    tokens = prior_tokens + sum(lengths)
    if rows > finite_prefix_limit(total_rows, steps, step, group_rows):
        return False
    if step > 1 and prior_rows < finite_prefix_limit(total_rows, steps, step - 1, group_rows):
        deficit = (step - 1) * total - prior_tokens * steps
        if 2 * deficit > sum(lengths[:group_rows]) * steps:
            return False
    if step == steps:
        return rows == total_rows and tokens == total
    return len(lengths) % group_rows == 0 and (
        len(lengths) == group_rows or 2 * (tokens * steps - step * total) < sum(lengths[-group_rows:]) * steps
    )


def cumulative_budget_matches(
    *, tokens: int, step: int, target: int, seq_len: int, group_layout: tuple[int, ...],
) -> bool:
    """A tie selects the shorter prefix, so only the negative endpoint is inclusive."""
    capacity = seq_len * prod(group_layout)
    return -capacity <= 2 * (tokens - step * target) < capacity


def group_prefix_matches(
    lengths: Sequence[int], group_rows: int, *, prior_deficit: int, overshoot: int,
) -> bool:
    """Check the adjacent alternatives visible in a committed or proposed prefix.

    Adding this step's first group to the previous draw must not improve it.
    Dropping this step's last group must strictly worsen a nonempty draw.
    The following unselected group will be visible at the next transition.
    """
    return (
        bool(lengths) and len(lengths) % group_rows == 0
        and 2 * prior_deficit <= sum(lengths[:group_rows])
        and (len(lengths) == group_rows or 2 * overshoot < sum(lengths[-group_rows:]))
    )


def validate_grain_visibility(
    model: ModelConfig, streams: Sequence[StreamConfig], *, causal_text: bool = False,
) -> None:
    """Check explicit cross-document layout requests, including the two historical text aliases."""
    if model.attn_mask_type != "causal":
        return
    if causal_text:
        # The two legacy profiles share input restrictions only. Kimi
        # keeps position resets, while DP8 assigns positions per sealed row.
        if streams and model.attn_backend == "flex" and all(
            s.local and s.remote is None and s.data_type == "text" and s.resolution_policy is None
            and s.pack_strategy == "hard_truncate"
            for s in streams
        ):
            return
        from titaninfra.config._grain_inputs import grain_inputs

        profile = "Kimi-VL" if grain_inputs(model).vision == "kimi_vl" else "DP8"
        raise ValueError(f"{profile} causal requires unweighted local hard_truncate text")
    if any(stream.pack_strategy != "no_pack" for stream in streams):
        raise ValueError("causal requires explicit no_pack")


def _independent_record_reason(model: ModelConfig, train: TrainConfig) -> str | None:
    from titaninfra.config._decoder import dense_gqa_decoder
    from titaninfra.config._grain_inputs import grain_inputs
    from titaninfra.config._kernels import validate_kernel_selection
    from titaninfra.config.mtp import document_anchor_overflow

    validate_kernel_selection(model, train)
    if model.attn_mask_type != "block_causal":
        return "independent records required by causal visibility"
    if (model.cp, model.tp, model.pp) != (1, 1, 1):
        return "independent records until document boundaries are verified across CP, TP and PP"
    if train.torchtitan_overrides or model.kernel_impls or train.use_torchtitan_npu:
        return "independent records for unverified operator overrides"
    mtp = train.speculative
    if mtp is not None:
        if not mtp.detached or mtp.anchors_per_document is None:
            return "independent records preserve native targets or legacy draft anchors"
        if reason := document_anchor_overflow(mtp, train.local_batch_size):
            return reason
    if grain_inputs(model).vision != "loop" and not dense_gqa_decoder(model):
        return "independent records until all sequence operations isolate documents"
    return None


def saved_record_pairs(info: Mapping[str, object], model: ModelConfig, train: TrainConfig) -> bool:
    """Only an explicit physical layout in a restart header selects long–short pairs."""
    if "record_layout" not in info:
        return False
    if info["record_layout"] != "pairs-v1" or train.local_batch_size != 2:
        raise ValueError("Unsupported checkpoint.info.record_layout or local batch size. Restore the saved layout.")
    if reason := _independent_record_reason(model, train):
        raise ValueError(f"checkpoint.info.record_layout conflicts with the recipe. {reason}")
    return True


def resolve_grain_isolation(
    model: ModelConfig, train: TrainConfig, *, spec=None,
) -> tuple[Literal["flex", "varlen"] | None, str]:
    """Prove record isolation on the transformed worker spec before changing row boundaries."""
    from titaninfra.config._grain_inputs import grain_inputs

    if reason := _independent_record_reason(model, train):
        return None, reason
    if spec is None:
        return None, f"pending worker verification of {model.attn_backend} document boundaries"
    if grain_inputs(model).vision == "loop":
        from titaninfra.models.inkling2_loop.flavors import verify_region_layers

        # The native Loop block propagates the same local positions to the
        # relative mask, dynamic taps and both short convolutions on every pass.
        verify_region_layers(spec, flavor=model.flavor, attn_backend=model.attn_backend)
        return "flex", "Loop Flex masks and short convolutions follow document positions"

    from torchtitan.models.common.attention import GQAttention
    from torchtitan.models.common.decoder import Decoder, TransformerBlock
    from torchtitan.models.common.feed_forward import DenseFeedForward

    from titaninfra.config._regions import dense_inner_attention

    if not isinstance(spec, Decoder.Config) or not spec.layers or getattr(spec, "mtp_layers", None):
        return None, "independent records require a verified decoder and prediction layout"
    expected = dense_inner_attention(model)
    for index, layer in enumerate(spec.layers):
        if (
            not isinstance(layer, TransformerBlock.Config)
            or type(layer.attention) is not GQAttention.Config
            or type(layer.feed_forward) is not DenseFeedForward.Config
        ):
            return None, f"independent records for unverified sequence operations at layers.{index}"
        if type(layer.attention.inner_attention) is not expected:
            raise ValueError(f"Grain attn_backend={model.attn_backend!r} conflicts with layers.{index}")
    return model.attn_backend, f"all dense layers use {model.attn_backend} document boundaries"


def validate_record_update(
    plan: StepPlan, *, record_batch_size: int, record_trajectories: int = 1, repeating: bool = False,
) -> None:
    """Check the ordered examples independently of their DP placement."""
    if (
        type(record_batch_size) is not int or len(plan.rows) != record_batch_size
        or type(record_trajectories) is not int or record_trajectories not in (0, 1)
        or any(
            row.trajectories != record_trajectories or not row.loss_tokens
            or (not record_trajectories and (row.loss_tokens != row.input_tokens or row.visual_patches))
            or row.stream_id != plan.rows[0].stream_id or (repeating and row.visual_patches)
            for row in plan.rows
        )
    ):
        raise ValueError("no_pack requires supervised records with one complete message or text sample per row")


def validate_record_geometry(count: int, *, dp: int, local_batch_size: int, repeating: bool = False) -> None:
    if type(repeating) is not bool:
        raise ValueError("Record placement requires a boolean repeating value.")
    if any(type(value) is not int or value <= 0 for value in (count, dp, local_batch_size)):
        raise ValueError("Record placement requires positive integer dimensions.")
    wave = dp * local_batch_size
    if count % wave:
        profile = "Repeating" if repeating else "finite"
        raise ValueError(
            f"{profile} no_pack requires global_batch_size divisible by DP × local_batch_size "
            f"(got {count}, wave size {wave})."
        )


def place_record_rows(
    count: int, *, dp: int, local_batch_size: int, repeating: bool = False
) -> tuple[tuple[tuple[int, ...], ...], ...]:
    """Slice each consecutive global microbatch by rank, preserving source order across waves."""
    validate_record_geometry(count, dp=dp, local_batch_size=local_batch_size, repeating=repeating)
    wave = dp * local_batch_size
    return tuple(
        tuple(tuple(range(start, start + local_batch_size)) for start in range(rank * local_batch_size, count, wave))
        for rank in range(dp)
    )


def place_grain_rows(
    plan: StepPlan, *, dp: int, local_batch_size: int, pipeline_microbatches: int = 1,
    record_batch_size: int | None = None, record_trajectories: int = 1, repeating: bool = False,
    packed_trace: str | None = None, balance_records: bool = False,
) -> tuple[tuple[tuple[int | None, ...], ...], ...]:
    """Use one physical placement for recovery, rank admission and delivery."""
    from titaninfra.data.elastic_plan import place_record_pairs, place_rows

    if type(balance_records) is not bool:
        raise ValueError("Record placement requires a boolean balance_records value.")
    if packed_trace is not None:
        if (dp, local_batch_size, pipeline_microbatches) != (1, 1, 1) or record_batch_size is not None:
            raise ValueError("Grain packed_trace requires its original single-rank sequential placement")
        # Attention cost sorting would reorder a historical accumulation.
        return (tuple((i,) for i in range(len(plan.rows))),)
    if record_batch_size is not None:
        if pipeline_microbatches != 1:
            raise ValueError("no_pack supervised records require pipeline_microbatches=1")
        validate_record_update(
            plan, record_batch_size=record_batch_size, record_trajectories=record_trajectories, repeating=repeating,
        )
        if balance_records and repeating is False and record_trajectories == 1 and local_batch_size == 2:
            validate_record_geometry(len(plan.rows), dp=dp, local_batch_size=local_batch_size)
            return place_record_pairs(plan, dp=dp)
        return place_record_rows(len(plan.rows), dp=dp, local_batch_size=local_batch_size, repeating=repeating)
    return place_rows(plan, dp=dp, local_batch_size=local_batch_size, pipeline_microbatches=pipeline_microbatches)


def finite_steps(total: int, longest: int, target: int, *, full_row_tail: bool = False) -> int:
    """Match whole-row finite Grain scheduling, including ties at half an update."""
    if full_row_tail:
        if total <= target or not total % target or total % longest or target % longest:
            raise ValueError("The saved full-row tail requires whole text rows and an incomplete last update.")
        return (total + target - 1) // target
    nearest = (2 * total + target - 1) // (2 * target)
    return min(max(1, nearest), total // longest)


def _restores_grain_cursor(train: TrainConfig) -> bool:
    return bool(train.resume_from or (
        train.initial_load_path and not train.initial_load_in_hf and not train.initial_load_model_only
    ))


def resolve_grain_budget(train: TrainConfig, streams: list[StreamConfig]) -> Literal["exact", "cumulative"]:
    """Only fresh finite message quotas imply a whole-row budget."""
    from titaninfra.config import PackStrategy

    if (
        not train.uses_grain or "grain_budget_policy" in train.model_fields_set
        or train.grain_end_policy != "strict" or "steps" in train.model_fields_set
        or train.requires_loss_token_cursor or _restores_grain_cursor(train)
        or not streams
        or any(s.data_type != "messages" or s.pack_strategy != PackStrategy.FULL_SAMPLE for s in streams)
    ):
        return train.grain_budget_policy
    if all(s.choose is not None for s in streams) or all(s.repeat is not None for s in streams):
        return "cumulative"
    return train.grain_budget_policy


def resolve_grain_training(train: TrainConfig, streams: list[StreamConfig]) -> TrainConfig:
    """Bind the budget without mutating the caller's recipe or its explicit fields."""
    budget = resolve_grain_budget(train, streams)
    if budget == train.grain_budget_policy:
        return train
    # ConfigModel.model_copy validates edits through TrainConfig.model_validate.
    return train.model_copy(update={"grain_budget_policy": budget})


def _grain_inputs(
    train: TrainConfig, dp: int, capacity: int, saved_target: int | None, *, pipeline_microbatches: int,
    execution: Execution | None = None, streams: list[StreamConfig] | None = None,
) -> InputPlan:
    from titaninfra.config._execution import uses_grain_graph
    from titaninfra.config.data import grain_full_row_layout

    if saved_target is not None and (type(saved_target) is not int or saved_target < 1):
        raise ValueError("saved_target must be a positive integer. Supply the Grain checkpoint's planner.target.")

    pending = [
        "train.data_loading='streaming' needs stream metadata to check sample availability, packing and DP rows."
    ]
    restore = _restores_grain_cursor(train)
    if restore or saved_target is not None:
        pending.append("Grain restart requires checkpoint metadata and a compatible stream cursor.")
        if saved_target is None:
            pending.append("Supply saved_target from the Grain checkpoint to verify the logical token budget.")
    # A full restore may have been saved on a different DP mesh. Its automatic
    # budget cannot be reconstructed from the proposed allocation.
    target = None
    source: Literal["saved", "explicit", "auto", "planned"] | None = None
    if train.global_batch_size != -1 or saved_target is not None or not restore:
        try:
            target = bind_target(
                train.seq_len,
                train.global_batch_size,
                dp=dp,
                local_batch_size=train.local_batch_size,
                pipeline_microbatches=pipeline_microbatches,
                saved=saved_target,
            )
        except ValueError as exc:
            raise ValueError(
                f"train.global_batch_size={train.global_batch_size} * train.seq_len={train.seq_len} "
                f"conflicts with saved_target={saved_target}. Set train.global_batch_size=-1 to reuse the saved budget."
            ) from exc
        full_rows = streams is not None and grain_full_row_layout(
            streams, train.grain_end_policy, train.grain_budget_policy,
        )
        captured = uses_grain_graph(train, execution)
        if (full_rows or captured) and target % train.seq_len:
            reason = "Grain accelerator_graph" if captured else "Grain exact hard_truncate"
            raise ValueError(
                f"{reason} requires saved_target={target} divisible by "
                f"train.seq_len={train.seq_len}. Restore a checkpoint with whole rows."
            )
        if train.grain_budget_policy == "cumulative" and target < train.seq_len:
            raise ValueError(
                f"train.grain_budget_policy='cumulative' needs saved_target={target} >= train.seq_len={train.seq_len}. "
                "Restore a checkpoint with at least one row of input tokens."
            )
        if train.global_batch_size != -1:
            source = "explicit"
        else:
            source = "saved" if saved_target is not None else "auto"
    return InputPlan(
        kind="grain",
        tokens_per_microbatch_per_dp_rank=capacity,
        pending=tuple(pending),
        token_target=target,
        budget_policy=train.grain_budget_policy,
        target_source=source,
    )


def plan_inputs(
    model: ModelConfig,
    train: TrainConfig,
    *,
    dp: int | None,
    rl: RLConfig | None = None,
    saved_target: int | None = None,
    serving_replicas: int | None = None,
    execution: Execution | None = None,
    streams: list[StreamConfig] | None = None,
) -> InputPlan:
    """Resolve only configuration-derived counts for the proposed trainer DP degree."""
    # The public config namespace also exports preflight, which imports InputPlan.
    from titaninfra.config._execution import _single_rl_group, requested_rollout_slots
    from titaninfra.config._pipeline import validate_pipeline_batch, validate_rl_mesh

    trainer_dp = validate_rl_mesh(rl)["dp"] if rl is not None else None
    if dp is None:
        dp = trainer_dp
    if type(dp) is not int or dp < 1:
        raise ValueError("dp must be a positive integer. Supply the data-parallel degree of the trainer mesh.")
    if rl is None and serving_replicas is not None:
        raise ValueError("serving_replicas requires an RLConfig. Omit it for ordinary training.")
    if saved_target is not None and (rl is not None or not train.uses_grain):
        raise ValueError("saved_target requires train.data_loading='streaming'. Omit it for full_preload and RL.")
    if rl is not None and (model != rl.model or train != rl.train):
        raise ValueError("RL input planning requires rl.model and rl.train. Use both from the same RLConfig.")
    validate_pipeline_batch(model, train, dp_degree=dp, stage="rl" if rl is not None else "pretrain")
    capacity = microbatch_token_capacity(train)

    if rl is not None:
        from titaninfra.config import AsyncConfig
        from titaninfra.config.task_pair import screened_draw_ids

        if trainer_dp != dp:
            raise ValueError(
                f"dp={dp} conflicts with rl.resources.trainer_gpus={rl.resources.trainer_gpus}. "
                f"Use the trainer mesh DP degree {trainer_dp}."
            )
        groups = rl.algorithm.num_prompts_per_step
        size = rl.algorithm.group_size
        # RLConfig already resolved omitted/-1 values. Reject a stale or
        # independently edited shape instead of choosing a second budget.
        slots = train.global_batch_size
        expected = requested_rollout_slots(rl)
        if type(slots) is not int or slots != expected:
            raise ValueError(
                f"Set train.global_batch_size={expected} to match rl.algorithm.num_prompts_per_step={groups} "
                f"* rl.algorithm.group_size={size}."
            )
        fixed_group = _single_rl_group(rl)
        pending = [
            "rl.algorithm.num_prompts_per_step requires available prompts. Admitted groups depend on rollouts.",
            "RL packing requires admitted rollout lengths and the padded DP grid.",
        ]
        if not fixed_group:
            pending.append("RL accumulation depends on the number of packed microbatches.")
        replicas = rl.resources.generator_gpus if serving_replicas is None else serving_replicas
        max_groups = getattr(rl.algorithm, "max_candidate_groups", None) or groups
        update_target: RLUpdateTarget = "fixed_draw"
        if isinstance(rl.schedule, AsyncConfig) and rl.schedule.group_mode:
            update_target = "eligible_groups"
        elif max_groups > groups:
            update_target = "bounded_refill"
        # The screened reader commits each draw, including empty draws.
        # Validation already bound the number of train IDs to train.steps.
        screened = screened_draw_ids(rl) is not None
        return RLInputPlan(
            kind="rl",
            rollout_capacity=_rollout_capacity(rl, replicas),
            max_candidate_groups=max_groups,
            max_candidate_requests=max_groups * size if update_target == "bounded_refill" else slots,
            tokens_per_microbatch_per_dp_rank=capacity,
            prompt_groups=groups,
            group_size=size,
            rollout_slots=slots,
            update_target=update_target,
            draw_limit=train.steps if screened else None,
            nonempty_update_groups=1 if fixed_group else None,
            pending=tuple(pending),
        )

    if train.uses_grain:
        return _grain_inputs(
            train, dp, capacity, saved_target, pipeline_microbatches=model.num_pp_microbatches, execution=execution,
            streams=streams,
        )

    rows_per_group = train.local_batch_size * dp * model.num_pp_microbatches
    rows = rows_per_group if train.global_batch_size == -1 else train.global_batch_size
    accumulation = rows // rows_per_group
    return InputPlan(
        kind="in_memory",
        tokens_per_microbatch_per_dp_rank=capacity,
        rows_per_accumulation_group=rows_per_group,
        rows_per_step=rows,
        gradient_accumulation_steps=accumulation,
        microbatches_per_step=accumulation * model.num_pp_microbatches,
        pending=("train.data_loading='full_preload' needs the dataset to check sample availability and packing.",),
    )
