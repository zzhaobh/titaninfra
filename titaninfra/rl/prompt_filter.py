"""Screen fresh prompt candidates using frozen single-turn GRPO rollouts."""

from __future__ import annotations

import inspect
import math
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from titaninfra.rl.backends.vllm.client import _derive_request_seed
from titaninfra.rl.config import FunctionRubricConfig, MessageEnvironmentConfig, RLConfig, SyncConfig
from titaninfra.rl.rubrics.math import _canonical_boxed_value
from titaninfra.rl.scheduling.controller import RunState, StepResult, _environment_seconds
from titaninfra.rl.services.rollout import evaluation_request_id
from titaninfra.rl.task_pair import _digest
from titaninfra.rl.types import Rollout, RolloutGroup, RolloutStatus, RubricOutput, Sample

_BOXED_MATH = "titaninfra.rl.rubrics.math:boxed_math_reward"
_BOX_FIELDS = ("observed", "unknown", "extracted_none", "zero_with_nonempty_extraction", "noncanonical_extraction")


@dataclass(frozen=True, slots=True, kw_only=True)
class _ScreeningReward(RubricOutput):
    """Worker-local elapsed time kept out of the rubric's own breakdown."""

    elapsed_seconds: float


def timed_screening_rubric(score):
    """Measure the trusted scorer including an awaited message-environment judge."""

    def measured(sample, completion):
        start = time.monotonic()

        def finish(value):
            elapsed = time.monotonic() - start
            reward = value if isinstance(value, RubricOutput) else RubricOutput(float(value))
            return _ScreeningReward(reward.reward, reward.breakdown, elapsed_seconds=elapsed)

        result = score(sample, completion)
        if inspect.isawaitable(result):

            async def wait_score():
                return finish(await result)

            return wait_score()
        return finish(result)

    return measured


class _FrozenRuntime(Protocol):
    def run_rollout_test(
        self, samples: Sequence[Sample], *, include_groups: bool, request_seed: int, prompt_screening: bool = False
    ) -> StepResult: ...

    def run_prompt_screening(self, candidates: Sequence[Sample]) -> tuple[StepResult, ...]: ...


def _boxed_counts(rollout, enabled):
    counts = dict.fromkeys(_BOX_FIELDS, 0)
    breakdown = rollout.reward.breakdown
    value = breakdown.get("extracted") if isinstance(breakdown, Mapping) else None
    if (
        not enabled
        or not isinstance(breakdown, Mapping)
        or "extracted" not in breakdown
        or (value is not None and not isinstance(value, str))
    ):
        counts["unknown"] = 1
        return counts
    counts["observed"] = 1
    counts["extracted_none"] = int(value is None)
    counts["zero_with_nonempty_extraction"] = int(bool(value and value.strip()) and rollout.reward.reward == 0)
    counts["noncanonical_extraction"] = int(value is not None and _canonical_boxed_value(value) is None)
    return counts


def _validate_rollout(rollout: Rollout, sample_id, request, sampling_seed):
    if rollout.sample_id != sample_id or rollout.policy_version != 0:
        raise ValueError(f"{request}: rollout does not belong to the requested v0 prompt")
    if rollout.status not in (RolloutStatus.COMPLETED, RolloutStatus.TRUNCATED_MAX_LENGTH):
        raise ValueError(f"{request}: cannot screen with rollout status {rollout.status.value}")
    if len(rollout.turns) != 1:
        raise ValueError(f"{request}: expected a single generated turn")
    turn = rollout.turns[0]
    completion = turn.completion
    if completion.request_id != request or completion.policy_version != 0 or completion.sampling_seed != sampling_seed:
        raise ValueError(f"{request}: frozen completion request, policy or sampling seed differs")
    finish = "length" if rollout.status is RolloutStatus.TRUNCATED_MAX_LENGTH else "stop"
    if completion.finish_reason != finish or not turn.prompt_token_ids:
        raise ValueError(f"{request}: incomplete or inconsistent terminal completion")
    reward = rollout.reward.reward if rollout.reward is not None else None
    if reward not in (0, 1):
        raise ValueError(f"{request}: screening requires a finite binary rubric reward")
    return turn, finish, int(reward)


def _prompt_summary(sample_id, requests, boxed_counts, settings):
    """Derive selection statistics without claiming prompt-token observation."""
    valid = [row for row in requests if row["finish_reason"] == "stop"]
    raw_histogram = {str(reward): sum(row["reward"] == reward for row in requests) for reward in (0, 1)}
    valid_histogram = {str(reward): sum(row["reward"] == reward for row in valid) for reward in (0, 1)}
    truncated = len(requests) - len(valid)
    pass_rate = valid_histogram["1"] / len(valid) if valid else None
    truncation_rate = truncated / len(requests)
    if not valid:
        category = "fully_truncated"
    elif len(valid) == 1:
        category = "singleton"
    elif 0 < pass_rate < 1:
        category = "mixed_reward"
    elif truncated:
        category = "same_reward_after_truncation"
    else:
        category = "all_one" if pass_rate else "all_zero"

    reason = None
    if truncation_rate > settings["max_truncation_rate"]:
        reason = "truncation_rate_above_max"
    elif len(valid) < settings["min_valid_responses"]:
        reason = "insufficient_valid_responses"
    elif pass_rate <= settings["min_pass_rate"]:
        reason = "pass_rate_below_or_equal_min"
    elif pass_rate >= settings["max_pass_rate"]:
        reason = "pass_rate_above_or_equal_max"

    return {
        "sample_id": sample_id,
        "category": category,
        "selected": reason is None,
        "exclude_reason": reason,
        "raw_responses": len(requests),
        "valid_responses": len(valid),
        "length_responses": truncated,
        "raw_generated_tokens": sum(row["tokens"] for row in requests),
        "valid_generated_tokens": sum(row["tokens"] for row in valid),
        "length_generated_tokens": sum(row["tokens"] for row in requests if row["finish_reason"] == "length"),
        "raw_reward_histogram": raw_histogram,
        "valid_reward_histogram": valid_histogram,
        "valid_pass_rate": pass_rate,
        "truncation_rate": truncation_rate,
        "boxed_math": {"status": "observed" if boxed_counts["observed"] else "unknown", **boxed_counts},
        "requests": requests,
    }


def _prompt_report(sample_id, requests, boxed_counts, settings, *, prompt_token_ids):
    if not prompt_token_ids:
        raise ValueError("screening report requires observed prompt token IDs")
    # Every sibling has matched these IDs. Keep one receipt without prompt text.
    return {
        **_prompt_summary(sample_id, requests, boxed_counts, settings),
        "prompt_tokens": len(prompt_token_ids),
        "prompt_token_ids_sha256": _digest(prompt_token_ids),
    }


def _nonnegative_seconds(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _duration_summary(values, *, include_tail=False):
    ordered = sorted(values)

    def percentile(p):
        return ordered[math.ceil(len(ordered) * p) - 1] if ordered else None

    return {
        "observations": len(ordered),
        "p50": percentile(0.5),
        "p95": percentile(0.95),
        **({"p99": percentile(0.99), "max": ordered[-1] if ordered else None} if include_tail else {}),
    }


def _round_timing(result, *, single_worker, streaming=False):
    samples = {
        "controller_rollout_seconds": [],
        "request_wall_seconds": [],
        "reward_call_seconds": [],
        "environment_interval_seconds": [],
        "environment_observed_wall_seconds": [],
        "group_finish_span_seconds": [],
    }
    rollout_seconds = (result.phase_seconds or {}).get("rollout")
    if not streaming and _nonnegative_seconds(rollout_seconds):
        samples["controller_rollout_seconds"].append(rollout_seconds)
    coverage = {"requests_expected": 0, "groups_expected": len(result.rollout_groups), "groups_with_intervals": 0}
    worker_intervals, group_finishes = [], []
    for group in result.rollout_groups:
        intervals = [
            (start, end)
            for start, end in group.environment_intervals
            if _nonnegative_seconds(start) and _nonnegative_seconds(end) and start <= end
        ]
        if intervals:
            coverage["groups_with_intervals"] += 1
            samples["environment_interval_seconds"].extend(end - start for start, end in intervals)
            if single_worker:
                worker_intervals.extend(intervals)
                group_finishes.append(max(end for _, end in intervals))
        for rollout in group.rollouts:
            coverage["requests_expected"] += 1
            if isinstance(rollout.reward, _ScreeningReward):
                samples["reward_call_seconds"].append(rollout.reward.elapsed_seconds)
            wall_ms = rollout.turns[0].completion.wall_time_ms
            if _nonnegative_seconds(wall_ms):
                samples["request_wall_seconds"].append(wall_ms / 1000)
    if worker_intervals:
        samples["environment_observed_wall_seconds"].append(_environment_seconds(worker_intervals))
    if len(group_finishes) >= 2 and len(group_finishes) == coverage["groups_expected"]:
        samples["group_finish_span_seconds"].append(max(group_finishes) - min(group_finishes))
    return samples, coverage


def _screening_batches(runtime, candidates, *, batch_size, rounds_per_batch, window_batches, walls):
    """Preserve logical batches while letting a single frozen call schedule consecutive batches."""
    width = batch_size * window_batches
    for start in range(0, len(candidates), width):
        window = candidates[start : start + width]
        rounds = None
        if walls is not None:
            started = time.monotonic()
            rounds = runtime.run_prompt_screening(window)
            walls.append(time.monotonic() - started)
            batch_count = (len(window) + batch_size - 1) // batch_size
            if not isinstance(rounds, tuple) or len(rounds) != batch_count * rounds_per_batch:
                raise ValueError("streaming prompt filtering requires one result per logical screening round")
        for index, offset in enumerate(range(0, len(window), batch_size)):
            first = index * rounds_per_batch
            yield (
                window[offset : offset + batch_size],
                None if rounds is None else rounds[first : first + rounds_per_batch],
            )
        # Drop completed groups before the next call starts capturing responses.
        del rounds


def screen_prompts(
    config: RLConfig, runtime: _FrozenRuntime, candidates: Sequence[Sample]
) -> tuple[tuple[Sample, ...], dict[str, Any]]:
    """Return selected source samples and JSON-safe receipts. No sampled trajectories are retained for training."""
    filter_config = config.prompt_filter
    if (
        filter_config is None
        or not filter_config.enabled
        or not isinstance(config.schedule, SyncConfig)
        or config.algorithm.name != "grpo"
        or config.environment.max_turns != 1
        or config.environment.dataset_mode != "stream"
        or type(config.generator.seed) is not int
    ):
        raise ValueError("prompt filtering requires enabled, seeded, synchronous single-turn streaming GRPO")
    group_size = config.algorithm.group_size
    batch_size = filter_config.resolve_prompts_per_batch(
        authorized_gpu_count=config.resources.generator_gpus, group_size=group_size
    )
    samples_per_prompt = (
        filter_config.samples_per_prompt if filter_config.samples_per_prompt is not None else group_size
    )
    candidate_count = filter_config.sample_count
    candidates = tuple(candidates)
    if len(candidates) != candidate_count:
        raise ValueError("prompt filtering requires exactly sample_count candidates")
    if samples_per_prompt < group_size or samples_per_prompt % group_size:
        raise ValueError("samples_per_prompt must be a positive multiple of the native rollout group size")
    if not all(isinstance(sample, Sample) for sample in candidates):
        raise TypeError("prompt filtering candidates must be Sample records")
    ids = [sample.sample_id for sample in candidates]
    if len(set(ids)) != len(ids):
        raise ValueError("prompt filtering candidate sample IDs must be unique")

    settings = {
        "sample_count": candidate_count,
        "samples_per_prompt": samples_per_prompt,
        "native_group_size": group_size,
        "prompts_per_batch": batch_size,
        "seed": filter_config.seed,
        "generator_seed": config.generator.seed,
        "min_pass_rate": filter_config.min_pass_rate,
        "max_pass_rate": filter_config.max_pass_rate,
        "min_valid_responses": filter_config.min_valid_responses,
        "max_truncation_rate": filter_config.max_truncation_rate,
    }
    rounds_per_batch = samples_per_prompt // group_size
    streaming = filter_config.streaming
    window_batches = filter_config.streaming_window_batches
    window_walls = [] if streaming else None
    wall_key = "streaming_window_wall_seconds" if window_batches > 1 else "streaming_batch_wall_seconds"
    if streaming:
        settings["streaming"] = True
        if window_batches > 1:
            settings["streaming_window_batches"] = window_batches
    boxed = isinstance(config.rubric, FunctionRubricConfig) and config.rubric.fn == _BOXED_MATH
    suffix = "-turn-0" if isinstance(config.environment, MessageEnvironmentConfig) else ""
    seen_groups, seen_requests = set(), set()
    rounds, reports, selected = [], [], []
    all_timings = defaultdict(list)
    timing_coverage = Counter()
    single_worker = getattr(getattr(config, "resources", None), "rollout_workers", None) == 1

    def record_batch(batch, streamed):
        prompts = {}
        requests = {sample.sample_id: [] for sample in batch}
        sampling_seeds = {sample.sample_id: set() for sample in batch}
        boxed_counts = {sample.sample_id: Counter() for sample in batch}
        for within_batch_round in range(rounds_per_batch):
            round_index = len(rounds)
            request_seed = filter_config.seed + within_batch_round
            if streamed is not None:
                result = streamed[within_batch_round]
                # The measured interval belongs to the entire dispatch window.
                wall_seconds = None
            else:
                started = time.monotonic()
                result = runtime.run_rollout_test(
                    batch, include_groups=True, request_seed=request_seed, prompt_screening=True
                )
                wall_seconds = time.monotonic() - started
            if not isinstance(result, StepResult):
                raise TypeError("prompt filtering requires StepResult from the frozen runtime")
            if result.state is not RunState.COMMITTED or result.error is not None:
                raise RuntimeError(f"prompt filtering round {round_index} failed ({result.state}): {result.error}")
            if (
                type(result.committed_version) is not int
                or result.committed_version != 0
                or result.optimizer_updated is not False
                or result.weight_verification is not None
                or result.training_metrics is not None
                or any(
                    type(value) is not int or value < 0 for value in (result.accepted, result.excluded, result.pending)
                )
                or result.pending != 0
                or result.accepted + result.excluded != len(batch) * group_size
                or result.rollout_groups is None
                or len(result.rollout_groups) != len(batch)
            ):
                raise ValueError(f"prompt filtering round {round_index} lacks a complete frozen v0 rollout")
            group_ids = []
            for sample, group in zip(batch, result.rollout_groups, strict=True):
                sample_id = sample.sample_id
                if (
                    not isinstance(group, RolloutGroup)
                    or group.sample_id != sample_id
                    or group.group_id in seen_groups
                    or len(group.rollouts) != group_size
                ):
                    raise ValueError(f"{sample_id}: invalid or repeated prompt filtering group")
                seen_groups.add(group.group_id)
                group_ids.append(group.group_id)
                for sibling, rollout in enumerate(group.rollouts):
                    request = evaluation_request_id(request_seed, sample_id, sibling) + suffix
                    sampling_seed = _derive_request_seed(config.generator.seed, request)
                    if request in seen_requests or sampling_seed in sampling_seeds[sample_id]:
                        raise ValueError(f"{request}: repeated request or non-independent prompt sample seed")
                    turn, finish, reward = _validate_rollout(rollout, sample_id, request, sampling_seed)
                    if prompts.setdefault(sample_id, turn.prompt_token_ids) != turn.prompt_token_ids:
                        raise ValueError(f"{request}: prompt tokens changed across sibling samples")
                    seen_requests.add(request)
                    sampling_seeds[sample_id].add(sampling_seed)
                    requests[sample_id].append(
                        {
                            "round": round_index,
                            "sibling": sibling,
                            "request_id": request,
                            "sampling_seed": sampling_seed,
                            "finish_reason": finish,
                            "reward": reward,
                            "tokens": len(turn.completion.token_ids),
                        }
                    )
                    if finish == "stop":
                        boxed_counts[sample_id].update(_boxed_counts(rollout, boxed))
            timings, coverage = _round_timing(result, single_worker=single_worker, streaming=streaming)
            for key, values in timings.items():
                all_timings[key].extend(values)
            timing_coverage.update(coverage)
            rounds.append(
                {
                    "round": round_index,
                    "within_batch_round": within_batch_round,
                    "request_seed": request_seed,
                    "group_ids": group_ids,
                    "wall_seconds": wall_seconds,
                    "timing": {
                        **coverage,
                        **{
                            key: _duration_summary(values, include_tail=key == "request_wall_seconds")
                            for key, values in timings.items()
                        },
                    },
                }
            )
        for sample in batch:
            sample_id = sample.sample_id
            counts = {key: boxed_counts[sample_id][key] for key in _BOX_FIELDS}
            report = _prompt_report(
                sample_id, requests[sample_id], counts, settings, prompt_token_ids=prompts[sample_id]
            )
            reports.append(report)
            if report["selected"]:
                selected.append(sample)

    for batch, streamed in _screening_batches(
        runtime,
        candidates,
        batch_size=batch_size,
        rounds_per_batch=rounds_per_batch,
        window_batches=window_batches,
        walls=window_walls,
    ):
        record_batch(batch, streamed)
        # Release the yielded slice before advancing the window iterator.
        del streamed

    global_counts = {
        key: sum(row[key] for row in reports)
        for key in (
            "raw_responses",
            "valid_responses",
            "length_responses",
            "raw_generated_tokens",
            "valid_generated_tokens",
            "length_generated_tokens",
        )
    }
    round_wall = [row["wall_seconds"] for row in rounds] if not streaming else []
    return tuple(selected), {
        "schema_version": 1,
        "status": "ok" if selected else "no_signal",
        "policy_version": 0,
        "candidate_ids": ids,
        "selected_ids": [sample.sample_id for sample in selected],
        "settings": settings,
        "global": global_counts
        | {
            "candidate_count": len(ids),
            "selected_count": len(selected),
            "timing": {
                "round_wall_seconds_total": None if streaming else sum(round_wall),
                "round_wall_seconds": _duration_summary(round_wall),
                **(
                    {wall_key: window_walls, "screening_wall_seconds": sum(window_walls)}
                    if window_walls is not None
                    else {}
                ),
                **timing_coverage,
                **{
                    key: _duration_summary(values, include_tail=key == "request_wall_seconds")
                    for key, values in all_timings.items()
                },
                "generation_only_seconds": None,
                "reward_only_seconds": (
                    sum(all_timings["reward_call_seconds"])
                    if len(all_timings["reward_call_seconds"]) == timing_coverage["requests_expected"]
                    else None
                ),
                "replica_idle_seconds": None,
                "scope": (
                    (
                        "Screening wall sums sequential window calls. Batches and rounds can overlap within a window. "
                        if window_batches > 1
                        else "Screening wall sums sequential batch calls. Logical rounds within each batch overlap. "
                        if streaming
                        else "Round wall includes the frozen runtime call and its probes. "
                    )
                    + "Request wall uses recorded transport durations for returned completions. It can include engine "
                    "queueing and network time. Reward time sums measured calls when coverage is complete. "
                    "Judge calls can overlap. Environment intervals include scoring and other non-generation "
                    "work. Their wall union and group finish span require a single rollout worker clock. "
                    "Finish span measures skew between observed group completions."
                ),
            },
            "categories": dict(Counter(row["category"] for row in reports)),
            "exclude_reasons": dict(Counter(row["exclude_reason"] for row in reports if not row["selected"])),
            **{
                field: {key: sum(row[field][key] for row in reports) for key in ("0", "1")}
                for field in ("raw_reward_histogram", "valid_reward_histogram")
            },
            "boxed_math": {
                "status": "observed" if boxed and any(row["boxed_math"]["observed"] for row in reports) else "unknown",
                **{key: sum(row["boxed_math"][key] for row in reports) for key in _BOX_FIELDS},
            },
        },
        "scope": "Screening counts include discarded responses and exclude probes. Training generates new rollouts.",
        "rounds": rounds,
        "by_prompt": reports,
    }
