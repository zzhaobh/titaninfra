"""Plan input budgets from a proposed trainer mesh without opening a dataset or checkpoint."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from titaninfra.config import ModelConfig, RLConfig, TrainConfig


@dataclass(frozen=True, slots=True)
class InputPlan:
    """Input capacity for one step. Unknown or inapplicable counts stay unset.

    Dense rows count physical sequences across DP. RL slots count requested
    rollouts before filtering. An RL update can be skipped, so any proven
    accumulation count applies only to nonempty updates.
    Grain targets count logical input tokens, even when the cumulative
    policy rounds a step to a whole-row boundary.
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


def bind_target(seq_len, global_batch_size, *, dp, local_batch_size, pipeline_microbatches=1, saved=None):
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


def finite_steps(total: int, longest: int, target: int) -> int:
    """Match whole-row finite Grain scheduling, including ties at half an update."""
    nearest = (2 * total + target - 1) // (2 * target)
    return min(max(1, nearest), total // longest)


def _grain_inputs(train: TrainConfig, dp: int, capacity: int, saved_target: int | None) -> InputPlan:
    if saved_target is not None and (type(saved_target) is not int or saved_target < 1):
        raise ValueError("saved_target must be a positive integer. Supply the Grain checkpoint's planner.target.")

    pending = [
        "train.data_loading='streaming' needs stream metadata to check sample availability, packing and DP rows."
    ]
    restore = train.resume_from or (
        train.initial_load_path and not train.initial_load_in_hf and not train.initial_load_model_only
    )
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
                saved=saved_target,
            )
        except ValueError as exc:
            raise ValueError(
                f"train.global_batch_size={train.global_batch_size} * train.seq_len={train.seq_len} "
                f"conflicts with saved_target={saved_target}. Set train.global_batch_size=-1 to reuse the saved budget."
            ) from exc
        if train.grain_end_policy == "cycle" and target % train.seq_len:
            raise ValueError(
                f"train.grain_end_policy='cycle' requires saved_target={target} divisible by "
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
    dp: int,
    rl: RLConfig | None = None,
    saved_target: int | None = None,
    serving_replicas: int | None = None,
) -> InputPlan:
    """Resolve only configuration-derived counts for the proposed trainer DP degree."""
    # The public config namespace also exports preflight, which imports InputPlan.
    from titaninfra.config._execution import _single_rl_group
    from titaninfra.config._pipeline import validate_pipeline_batch, validate_rl_mesh

    if type(dp) is not int or dp < 1:
        raise ValueError("dp must be a positive integer. Supply the data-parallel degree of the trainer mesh.")
    if rl is None and serving_replicas is not None:
        raise ValueError("serving_replicas requires an RLConfig. Omit it for ordinary training.")
    if saved_target is not None and (rl is not None or not train.uses_grain):
        raise ValueError("saved_target requires train.data_loading='streaming'. Omit it for full_preload and RL.")
    if rl is not None and (model != rl.model or train != rl.train):
        raise ValueError("RL input planning requires rl.model and rl.train. Use both from the same RLConfig.")
    validate_pipeline_batch(model, train, dp_degree=dp, stage="rl" if rl is not None else "pretrain")
    capacity = train.local_batch_size * train.seq_len

    if rl is not None:
        trainer_dp = validate_rl_mesh(rl)["dp"]
        if trainer_dp != dp:
            raise ValueError(
                f"dp={dp} conflicts with rl.resources.trainer_gpus={rl.resources.trainer_gpus}. "
                f"Use the trainer mesh DP degree {trainer_dp}."
            )
        groups = rl.algorithm.num_prompts_per_step
        size = rl.algorithm.group_size
        if train.global_batch_size != groups * size:
            raise ValueError(
                f"Set train.global_batch_size={groups * size} to match rl.algorithm.num_prompts_per_step={groups} "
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
        return RLInputPlan(
            kind="rl",
            rollout_capacity=_rollout_capacity(rl, replicas),
            max_candidate_groups=max_groups,
            max_candidate_requests=max_groups * size,
            tokens_per_microbatch_per_dp_rank=capacity,
            prompt_groups=groups,
            group_size=size,
            rollout_slots=groups * size,
            nonempty_update_groups=1 if fixed_group else None,
            pending=tuple(pending),
        )

    if train.uses_grain:
        return _grain_inputs(train, dp, capacity, saved_target)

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
