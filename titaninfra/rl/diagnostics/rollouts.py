"""Rollout diagnostics: pure-data summaries, JSON records and paired metrics.

Generic layer over the frozen domain records in
:class:`titaninfra.rl.types`. Pure stdlib (``math`` / ``random`` / mapping
ABC); no torch / numpy / Monarch / vLLM. The layer never parses completion
text, never re-tokenizes, and never judges boxed-answer or task correctness:
rewards are reported exactly as the rubric recorded them, and rubric
exceptions propagate instead of being swallowed.

Three entry points:

* :func:`summarize_rollout_groups` — aggregate statistics (counts, ratios,
  token stats, per-group reward statistics, policy-version range) that are
  JSON-safe by construction, with explicit zeros/``None`` for empty input.
* :func:`rollout_json_records` — one JSON-safe record per (rollout, turn)
  preserving the original sampled token ids, behavior logprobs, finish/stop
  reasons, message, reward and breakdown. Rollouts without turns still emit
  one record so nothing silently disappears. The captured MoE routing
  artifact (R3) rides along as base64-encoded artifact bytes under
  ``routed_experts`` only when ``record_artifacts=True`` — the default adds
  no field and never emits the raw array. Breakdown values are converted
  recursively: basic types pass through, containers recurse (sets become
  lists sorted by ``repr`` for determinism), and non-finite floats or
  unknown objects become ``{"__type__": <class name>, "repr": <repr>}`` so
  no field is ever silently dropped.
* :func:`paired_prompt_metrics` — paired comparison of two record lists
  *as produced by* :func:`rollout_json_records` (raw records, not summaries:
  the identical-sequence metric needs token ids, which summaries do not
  retain). Records are paired strictly by ``sample_id``; any mismatch fails
  loud. Exclude whole truncated trajectories on each side before comparing
  prompts represented on both sides. Reward statistics deduplicate multi-turn rollouts by ``rollout_id``
  (falling back to ``request_id``) because the rollout-level reward is
  repeated on every turn record. Samples with no reward-bearing rollout in
  either version stay in the token-identity counts but are excluded from
  reward statistics.
"""

from __future__ import annotations

import base64
import hashlib
import math
import random
import re
from collections import Counter
from collections.abc import Mapping
from typing import Any

from titaninfra.rl.types import RolloutGroup, RolloutStatus

__all__ = [
    "summarize_rollout_groups",
    "rollout_json_records",
    "paired_prompt_metrics",
]


def _checked_groups(groups: Any) -> list[RolloutGroup]:
    checked = []
    for group in groups:
        if not isinstance(group, RolloutGroup):
            raise ValueError(
                "groups must contain RolloutGroup records, got "
                f"{type(group).__name__}"
            )
        checked.append(group)
    return checked


def _mean(values: Any) -> float | None:
    values = list(values)
    if not values:
        return None
    return math.fsum(values) / len(values)


def _population_std(values: Any) -> float | None:
    values = list(values)
    if not values:
        return None
    mean = math.fsum(values) / len(values)
    variance = math.fsum((value - mean) ** 2 for value in values) / len(values)
    return math.sqrt(variance)


def _token_percentiles(counts: list[int]) -> dict[str, int | None]:
    """Nearest-rank length percentiles over the observed samples."""
    ordered = sorted(counts)
    return {
        key: ordered[math.ceil(q * len(ordered)) - 1] if ordered else None
        for key, q in (("p50", 0.50), ("p90", 0.90), ("p99", 0.99))
    }


def _json_safe(value: Any) -> Any:
    """Recursively convert ``value`` to JSON-safe data without dropping fields."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        return {"__type__": "float", "repr": repr(value)}
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return [_json_safe(item) for item in sorted(value, key=repr)]
    return {"__type__": type(value).__name__, "repr": repr(value)}


def _unshaped_grpo_count(group: RolloutGroup) -> int:
    """Standalone diagnostics have no controller decision or estimator configuration."""
    slots = group.candidate_indices
    if len(slots) < 2 or any(
        rollout.status in (RolloutStatus.ERROR_INFRA, RolloutStatus.ERROR_UNKNOWN) for rollout in group.rollouts
    ):
        return 0
    scores = set()
    for index in slots:
        reward = group.rollouts[index].reward
        if reward is None:
            return 0
        scores.add(reward.reward)
    return len(slots) if len(scores) > 1 else 0


def summarize_rollout_groups(groups: Any, *, accepted_trajectories: int | None = None) -> dict:
    """Aggregate statistics over an iterable of :class:`RolloutGroup`.

    See the module docstring for field definitions. Population std (ddof=0)
    matches GRPO advantage normalization. Empty input returns explicit
    zeros/``None`` and never divides by zero.

    For resolved groups, ``signals`` records the denominators for rollout and
    reward coverage. Sampled trajectories have at least one turn. Score
    eligibility requires a sampled trajectory, trainable status and no
    truncation in any turn. Admission additionally applies group-level
    requirements and algorithm-specific signal checks. Pass the controller's
    accepted count for actual decisions, including frozen diagnostics. Without
    it, report the unshaped GRPO estimate over eligible siblings. Per-group
    reward statistics omit truncated trajectories, including earlier turns.
    The eligible counts include unscored attempts that were not truncated.
    Groups without remaining siblings are absent from rewards.per_group.
    Attempt counts, identities, statuses and finish reasons remain available
    for audit. Ratios with no denominator are unavailable.

    Generated token totals include every retained completion, regardless of
    reward, admission or truncation. Stop tokens count completions whose
    recorded finish reason is "stop". Request latency covers the measured
    wall clock of individual retained completions. Failed requests without
    a retained completion are outside this population.
    """
    checked = _checked_groups(groups)

    eligible_groups: list[RolloutGroup] = []
    observe_blocks = False
    generated_tokens = 0
    attempted_turns = 0
    num_rollouts = 0
    identities: list[dict] = []
    finish_reasons: dict[str, int] = {}
    truncated = 0
    empty_text = 0
    token_counts: list[int] = []
    stop_generated_tokens = 0
    request_wall_times_ms: list[float] = []
    trajectory_token_counts: list[int] = []
    statuses: Counter[str] = Counter()
    length_excluded = 0
    score_eligible = 0
    scored_eligible = 0
    positive_eligible = 0
    completed_eligible = 0
    answer_extraction_observed = 0
    answer_extracted = 0
    per_group: list[dict] = []
    all_rewards: list[float] = []
    all_successes: list[bool] = []
    zero_variance_groups = 0
    policy_versions: list[int] = []
    duplicate_rollouts = 0
    duplicate_sampled_trajectories = 0
    multi_scored_groups = 0
    multi_scored_zero_variance_groups = 0
    group_success_counts: list[tuple[int, int]] = []

    for group in checked:
        identities.append(
            {
                "group_id": group.group_id,
                "sample_id": group.sample_id,
                "num_rollouts": len(group.rollouts),
            }
        )
        group_rewards: list[float] = []
        group_successes: list[bool] = []
        group_keys: list[tuple] = []
        retained = []
        for rollout in group.rollouts:
            num_rollouts += 1
            statuses[rollout.status.value] += 1
            cut = rollout.is_truncated
            if cut:
                truncated += 1
                length_excluded += rollout.has_length_finish
            attempted_turns += len(rollout.turns)
            trajectory_tokens = 0
            for turn in rollout.turns:
                completion = turn.completion
                finish_reasons[completion.finish_reason] = (
                    finish_reasons.get(completion.finish_reason, 0) + 1
                )
                num_tokens = len(completion.token_ids)
                generated_tokens += num_tokens
                if not cut:
                    token_counts.append(num_tokens)
                if completion.finish_reason == "stop":
                    stop_generated_tokens += num_tokens
                wall_ms = completion.wall_time_ms
                if (
                    type(wall_ms) in (int, float)
                    and math.isfinite(wall_ms)
                    and wall_ms >= 0
                    and completion.num_behavior_calls in (None, 1)
                    and len(completion.behavior_request_ids or ()) <= 1
                ):
                    request_wall_times_ms.append(wall_ms)
                trajectory_tokens += num_tokens
            if cut:
                continue
            retained.append(rollout)
            observe_blocks = observe_blocks or rollout.block_observed
            policy_versions.append(rollout.policy_version)
            eligible = bool(rollout.turns) and rollout.status.is_trainable
            if eligible:
                score_eligible += 1
                completed_eligible += rollout.status is RolloutStatus.COMPLETED
            if rollout.turns:
                trajectory_token_counts.append(trajectory_tokens)
                content = rollout.turns[-1].completion.message.get("content", "")
                if isinstance(content, str) and content.strip() == "":
                    empty_text += 1
            group_keys.append(
                tuple(tuple(turn.completion.token_ids) for turn in rollout.turns)
            )
            if rollout.reward is not None:
                reward = rollout.reward.reward
                group_rewards.append(reward)
                all_rewards.append(reward)
                success = getattr(rollout.reward, "success", None)
                if type(success) is not bool:
                    breakdown = rollout.reward.breakdown
                    success = breakdown.get("solved") if isinstance(breakdown, Mapping) else None
                if type(success) is not bool and isinstance(rollout.reward.breakdown, Mapping):
                    binary_correct = rollout.reward.breakdown.get("correct")
                    if type(binary_correct) is bool:
                        success = binary_correct
                    elif type(binary_correct) in (int, float) and binary_correct in (0, 1):
                        success = bool(binary_correct)
                if type(success) is bool:
                    group_successes.append(success)
                    all_successes.append(success)
                if eligible:
                    scored_eligible += 1
                    positive_eligible += reward > 0.0
                    breakdown = rollout.reward.breakdown
                    if isinstance(breakdown, Mapping) and isinstance(breakdown.get("expected"), str):
                        # Missing extraction evidence and a reported failed extraction are distinct.
                        extracted = breakdown.get("extracted", ...)
                        if extracted is None or isinstance(extracted, str):
                            answer_extraction_observed += 1
                            answer_extracted += isinstance(extracted, str) and bool(extracted.strip())
        if not retained:
            continue
        eligible_groups.append(
            group if len(retained) == len(group.rollouts)
            else RolloutGroup(group.group_id, group.sample_id, tuple(retained))
        )
        # Rollouts of one group that sampled the very same token stream: the
        # sampling has collapsed onto one answer.
        seen_keys = Counter(group_keys)
        sampled_duplicates = sum(count - 1 for key, count in seen_keys.items() if key)
        duplicate_rollouts += sampled_duplicates + max(0, seen_keys[()] - 1)
        duplicate_sampled_trajectories += sampled_duplicates
        successes = sum(group_successes)
        if group_successes:
            group_success_counts.append((len(group_successes), successes))
        group_std = _population_std(group_rewards)
        if group_rewards and group_std == 0.0:
            zero_variance_groups += 1
        if len(group_rewards) >= 2:
            multi_scored_groups += 1
            multi_scored_zero_variance_groups += group_std == 0.0
        per_group.append(
            {
                "group_id": group.group_id,
                "sample_id": group.sample_id,
                "num_rollouts": len(retained),
                "num_rewards": len(group_rewards),
                "mean": _mean(group_rewards),
                "std": group_std,
                "rewards": list(group_rewards),
            }
        )

    eligible_rollouts = num_rollouts - truncated
    block_metrics = {}
    if observe_blocks:
        from titaninfra.rl.diagnostics.blocks import rollout_counts

        block_metrics = rollout_counts(eligible_groups)

    def ratio(count: int, total: int) -> float | None:
        return count / total if total else None

    # Unbiased pass@k: the chance that at least one of k draws from the group
    # succeeds, 1 - C(n - c, k) / C(n, k), averaged over the groups that can
    # supply k draws.
    pass_at_k: dict[str, float] = {}
    pass_at_k_groups: dict[str, int] = {}
    for k in (1, 2, 4, 8):
        values = [
            1.0 - (math.comb(n - c, k) / math.comb(n, k))
            if n >= k and n - c >= k
            else (1.0 if c > 0 and n >= k else None)
            for n, c in group_success_counts
        ]
        usable = [value for value in values if value is not None]
        if usable:
            pass_at_k[str(k)] = sum(usable) / len(usable)
            pass_at_k_groups[str(k)] = len(usable)

    if accepted_trajectories is None:
        accepted_trajectories = sum(_unshaped_grpo_count(group) for group in eligible_groups)
    elif type(accepted_trajectories) is not int or not 0 <= accepted_trajectories <= eligible_rollouts:
        raise ValueError("accepted_trajectories must be an integer within the eligible rollout count")

    signals = {}
    if num_rollouts:
        signals["signals"] = {
            "num_turns": len(token_counts),
            "sampled_trajectories": len(trajectory_token_counts),
            "trajectory_tokens": _token_percentiles(trajectory_token_counts),
            "statuses": dict(statuses),
            "length_excluded": length_excluded,
            "completed_eligible": completed_eligible,
            "duplicate_sampled_trajectories": duplicate_sampled_trajectories,
            "pass_at_k_groups": pass_at_k_groups,
            "score_eligible": score_eligible,
            "scored_eligible": scored_eligible,
            "positive": sum(reward > 0.0 for reward in all_rewards),
            "positive_eligible": positive_eligible,
            "accepted_trajectories": accepted_trajectories,
            "multi_scored_groups": multi_scored_groups,
            "multi_scored_zero_variance_groups": multi_scored_zero_variance_groups,
            "answer_extraction_observed": answer_extraction_observed,
            "answer_extracted": answer_extracted,
        }

    # A percentile over only the timed siblings would hide missing tail evidence.
    full_latency_coverage = bool(attempted_turns) and len(request_wall_times_ms) == attempted_turns
    if full_latency_coverage:
        request_wall_times_ms.sort()

    return {
        **signals,
        **block_metrics,
        "num_groups": len(checked),
        "num_rollouts": num_rollouts,
        "eligible_rollouts": eligible_rollouts,
        "eligible_groups": len(eligible_groups),
        "groups": identities,
        "finish_reasons": finish_reasons,
        "generated_tokens": generated_tokens,
        "stop_generated_tokens": stop_generated_tokens,
        "request_latency_ms": {
            "expected_count": attempted_turns,
            "observed_count": len(request_wall_times_ms),
            "p99": request_wall_times_ms[math.ceil(0.99 * attempted_turns) - 1] if full_latency_coverage else None,
            "max": request_wall_times_ms[-1] if full_latency_coverage else None,
        },
        "truncated": {"count": truncated, "ratio": ratio(truncated, num_rollouts)},
        "empty_text": {"count": empty_text, "ratio": ratio(empty_text, eligible_rollouts)},
        "response_tokens": {
            "min": min(token_counts) if token_counts else None,
            "max": max(token_counts) if token_counts else None,
            "mean": _mean(token_counts),
            **_token_percentiles(token_counts),
        },
        "duplicate_rollouts": {
            "count": duplicate_rollouts,
            "ratio": ratio(duplicate_rollouts, eligible_rollouts),
        },
        "pass_at_k": pass_at_k,
        "success": {
            "known": len(all_successes),
            "unknown": len(all_rewards) - len(all_successes),
            "coverage": ratio(len(all_successes), len(all_rewards)),
            "rate": sum(all_successes) / len(all_successes) if all_successes else None,
        },
        "rewards": {
            "per_group": per_group,
            "mean": _mean(all_rewards),
            "std": _population_std(all_rewards),
            "zero_variance_groups": zero_variance_groups,
        },
        "policy_versions": {
            "min": min(policy_versions) if policy_versions else None,
            "max": max(policy_versions) if policy_versions else None,
        },
    }


def rollout_json_records(groups: Any, *, record_artifacts: bool = False, record_cache: bool = False) -> list[dict]:
    """One JSON-safe record per (rollout, turn), in original order.

    Token ids, behavior logprobs, finish/stop reasons, message and reward
    are the verbatim original values — never re-tokenized, never truncated.
    A rollout with zero turns still yields exactly one record with
    ``turn_index=None`` and empty/``None`` turn fields.

    ``record_artifacts`` gates the heavy R3 artifact: when ``True`` every
    record carries a ``routed_experts`` field — the base64-encoded artifact
    bytes of the completion's captured routing (``None`` when the completion
    carries no artifact), decoding back to the immutable ``.npy`` payload;
    when ``False`` (the default) the field is absent entirely and the raw
    array never enters the records. Salted R3 records include a digest
    of the cache namespace and the observed prompt hit count. A null
    count means that the backend did not report it. Set ``record_cache``
    to keep just these two fields without serializing the R3 arrays.
    """
    return _records(groups, record_artifacts=record_artifacts, include_prompts=True, record_cache=record_cache)


def _records(groups, *, record_artifacts, include_prompts, record_cache=False):
    if not isinstance(record_cache, bool):
        raise ValueError(f"record_cache must be a bool, got {record_cache!r}")
    if not isinstance(record_artifacts, bool):
        raise ValueError(f"record_artifacts must be a bool, got {record_artifacts!r}")
    checked = _checked_groups(groups)
    records: list[dict] = []
    for group in checked:
        for rollout in group.rollouts:
            base = {
                "group_id": group.group_id,
                "sample_id": group.sample_id,
                "policy_version": rollout.policy_version,
                "status": rollout.status.value,
            }
            reward = None
            reward_breakdown = None
            success = None
            if rollout.reward is not None:
                reward = rollout.reward.reward
                success = getattr(rollout.reward, "success", None)
                if rollout.reward.breakdown is not None:
                    reward_breakdown = _json_safe(rollout.reward.breakdown)
            if rollout.environment_score is not None:
                from dataclasses import asdict

                # Keep the original score schema for non-vector environments.
                base["environment_score"] = {
                    key: value for key, value in asdict(rollout.environment_score).items() if value is not None
                }
            base["reward"] = reward
            base["reward_breakdown"] = reward_breakdown
            base["success"] = success
            if not rollout.turns:
                record = {
                    **base,
                    "rollout_id": None,
                    "request_id": None,
                    "turn_index": None,
                    "prompt_token_ids": [],
                    "completion_token_ids": [],
                    "behavior_logprobs": [],
                    "finish_reason": None,
                    "stop_reason": None,
                    "message": None,
                }
                if record_artifacts:
                    record["routed_experts"] = None
                records.append(record)
                continue
            for turn_index, turn in enumerate(rollout.turns):
                completion = turn.completion
                record = {
                    **base,
                    "rollout_id": completion.rollout_id,
                    "request_id": completion.request_id,
                    "turn_index": turn_index,
                    "prompt_token_ids": list(turn.prompt_token_ids) if include_prompts else None,
                    "completion_token_ids": list(completion.token_ids),
                    "behavior_logprobs": list(completion.behavior_logprobs),
                    "finish_reason": completion.finish_reason,
                    "stop_reason": completion.stop_reason,
                    "message": _json_safe(completion.message),
                }
                if completion.spec_decode_metrics is not None:
                    record["spec_decode_metrics"] = completion.spec_decode_metrics.to_dict()
                if completion.sampling_seed is not None:
                    record["sampling_seed"] = completion.sampling_seed
                if turn.query_start is not None or turn.bridge_action is not None:
                    record.update(
                        query_start=turn.query_start,
                        bridge_action=turn.bridge_action.value if turn.bridge_action else None,
                        prompt_prefix_len=turn.prompt_prefix_len,
                    )
                if turn.message_mask_json is not None:
                    import json

                    record["message_mask"] = json.loads(turn.message_mask_json)
                    record["token_scales"] = list(turn.token_scales)
                if turn.images:
                    record['image_sha256'] = [image.digest for image in turn.images]
                if record_artifacts or record_cache:
                    artifact = completion.routed_experts
                    if artifact is not None and completion.cache_salt is not None:
                        record["prefix_cache"] = {
                            "salt_sha256": hashlib.sha256(completion.cache_salt.encode("utf-8")).hexdigest(),
                            "cached_tokens": completion.cached_tokens,
                        }
                if record_artifacts:
                    record["routed_experts"] = (
                        None
                        if artifact is None
                        else base64.b64encode(artifact.data).decode("ascii")
                    )
                records.append(record)
    return records


def pairing_records(groups: list[RolloutGroup]) -> list[dict[str, Any]]:
    """Keep only paired_prompt_metrics inputs, sharing immutable token tuples.

    Preserve the original order and the single placeholder for a missing
    trajectory. A multi-turn response keeps its per-turn request identities.
    """
    records = []
    for group in groups:
        for rollout in group.rollouts:
            reward = rollout.reward.reward if rollout.reward is not None else None
            success = getattr(rollout.reward, "success", None) if rollout.reward is not None else None
            reward_breakdown = _json_safe(rollout.reward.breakdown) if rollout.reward is not None else None
            for i, turn in enumerate(rollout.turns or (None,)):
                completion = turn.completion if turn is not None else None
                records.append({
                    "sample_id": group.sample_id,
                    "rollout_id": completion.rollout_id if completion else None,
                    "request_id": completion.request_id if completion else None,
                    "turn_index": i if completion else None,
                    "status": rollout.status.value,
                    "finish_reason": completion.finish_reason if completion else None,
                    "reward": reward,
                    "success": success,
                    "reward_breakdown": reward_breakdown,
                    "completion_token_ids": completion.token_ids if completion else (),
                })
    return records


def _require_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _require_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return value


def _require_ci(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"ci must be a number strictly between 0 and 1, got {value!r}")
    ci = float(value)
    if not 0.0 < ci < 1.0:
        raise ValueError(f"ci must be strictly between 0 and 1, got {value!r}")
    return ci


def _index_by_sample(records: Any, label: str) -> dict[str, list[Mapping[str, Any]]]:
    index: dict[str, list[Mapping[str, Any]]] = {}
    for record in records:
        if not isinstance(record, Mapping):
            raise ValueError(
                f"{label} records must be mappings, got {type(record).__name__}"
            )
        sample_id = record.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError(f"{label} record has no nonempty 'sample_id': {record!r}")
        index.setdefault(sample_id, []).append(record)
    return index


_REQUEST_ID_TURN_SUFFIX = re.compile(r"^(?P<key>.+)-turn-(?P<turn>\d+)$")


def _canonical_request_key(request_id: Any) -> Any:
    """Rollout identity carried by a raw request id.

    Real multi-turn turn records repeat one request id stem with a
    ``-turn-<n>`` suffix per turn (``g1-0-0-1-turn-0`` / ``-turn-1`` in real
    runs, always with ``rollout_id=None``); stripping ONLY the last such
    suffix makes every turn record of one trajectory share a single dedup
    identity, matching p7's ``_rollout_key``. Plain single-turn request ids
    (no ``-turn-<digits>`` at the end) pass through unchanged.
    """
    if not isinstance(request_id, str):
        return request_id
    match = _REQUEST_ID_TURN_SUFFIX.match(request_id)
    return match.group("key") if match is not None else request_id


def _eligible_turns(records: list[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Validate even discarded turns. Preserve raw order and never edit the audit records."""
    keys: list[Any] = []
    excluded: set[Any] = set()
    start = None
    for offset, row in enumerate(records):
        for field in ("reward", "completion_token_ids"):
            if field not in row:
                raise ValueError(f"missing {field} in paired record")
        reward = row["reward"]
        if reward is not None and (type(reward) not in (float, int) or not math.isfinite(reward)):
            raise ValueError("paired reward must be finite or None")
        if not isinstance(row["completion_token_ids"], (list, tuple)):
            raise ValueError("missing completion_token_ids in paired record")

        # Published records are contiguous in rollout order. Different turns may
        # have unrelated request IDs. Legacy compact rows carry only the ID.
        if "turn_index" in row or "group_id" in row:
            for field in ("turn_index", "status", "finish_reason", "request_id"):
                if field not in row:
                    raise ValueError(f"missing {field} in paired record")
            index = row["turn_index"]
            if index is None:
                start = None
                key = offset
            else:
                if type(index) is not int or index < 0:
                    raise ValueError("invalid turn_index in paired record")
                if index == 0:
                    start = offset
                if start is None or index != offset - start:
                    raise ValueError("missing or out-of-order turn_index in paired record")
                if not row["request_id"] or not row["finish_reason"]:
                    raise ValueError("missing request_id or finish_reason in paired record")
                key = start
        else:
            start = None
            key = row.get("rollout_id")
            if key is None:
                key = ("request_id", _canonical_request_key(row.get("request_id")))
        keys.append(key)
        truncated = "status" in row and RolloutStatus(row["status"]).is_truncated
        if truncated or row.get("finish_reason") == "length":
            excluded.add(key)
    return [row for key, row in zip(keys, records, strict=True) if key not in excluded]


def _sample_reward_stats(records: list[Mapping[str, Any]]) -> tuple[float | None, float | None]:
    """Per-rollout (accuracy, mean reward) for one sample.

    Multi-turn rollouts repeat the rollout-level reward on every turn
    record, so rollouts are deduplicated by ``rollout_id`` when present,
    else by the canonical request key (the request id without its last
    ``-turn-<n>`` suffix — a full turn-carrying request id would count the
    same trajectory once per turn). Returns ``(None, None)`` when no record
    carries a reward.
    """
    seen: set[Any] = set()
    rewards: list[float] = []
    for record in records:
        key: Any = record.get("rollout_id")
        if key is None:
            key = ("request_id", _canonical_request_key(record.get("request_id")))
        if key in seen:
            continue
        seen.add(key)
        reward = record.get("reward")
        if reward is not None:
            rewards.append(float(reward))
    if not rewards:
        return None, None
    correct = sum(1 for reward in rewards if reward > 0.0)
    return correct / len(rewards), math.fsum(rewards) / len(rewards)


def _sample_success_stats(records: list[Mapping[str, Any]]) -> tuple[float | None, int, int]:
    """Per-prompt success rate, known outcomes and scored rollouts.

    Multi-turn records are deduplicated by trajectory. Coverage uses only
    reward-bearing rollouts, matching :func:`summarize_rollout_groups`.
    """
    seen: set[Any] = set()
    outcomes: list[bool] = []
    scored = 0
    for record in records:
        key: Any = record.get("rollout_id")
        if key is None:
            key = ("request_id", _canonical_request_key(record.get("request_id")))
        if key in seen:
            continue
        seen.add(key)
        if record.get("reward") is None:
            continue
        scored += 1
        success = record.get("success")
        breakdown = record.get("reward_breakdown")
        if type(success) is not bool and isinstance(breakdown, Mapping):
            success = breakdown.get("solved")
        if type(success) is not bool and isinstance(breakdown, Mapping):
            correct = breakdown.get("correct")
            if type(correct) is bool:
                success = correct
            elif type(correct) in (int, float) and correct in (0, 1):
                success = bool(correct)
        if type(success) is bool:
            outcomes.append(success)
    return (sum(outcomes) / len(outcomes) if outcomes else None, len(outcomes), scored)


def _token_sequence(records: list[Mapping[str, Any]]) -> list[int]:
    return [
        token
        for record in records
        for token in (record.get("completion_token_ids") or ())
    ]


def _bootstrap_ci(
    values: list[float], resamples: int, seed: int, ci: float
) -> tuple[float, float]:
    """Fixed-seed cluster bootstrap CI (cluster = sample) for the mean.

    Percentile method on the order statistics at ``int(p * resamples)``
    (clamped). Pure stdlib ``random.Random(seed)``; deterministic for a
    fixed ``seed``.
    """
    n = len(values)
    rng = random.Random(seed)
    stats = sorted(
        math.fsum(values[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(resamples)
    )

    def percentile(p: float) -> float:
        index = int(p * resamples)
        index = min(resamples - 1, max(0, index))
        return stats[index]

    lower_p = (1.0 - ci) / 2.0
    return percentile(lower_p), percentile(1.0 - lower_p)


def paired_prompt_metrics(
    previous: Any,
    current: Any,
    *,
    resamples: int = 1000,
    seed: int = 0,
    ci: float = 0.95,
) -> dict:
    """Paired comparison of two rollout-record lists by ``sample_id``.

    ``previous`` and ``current`` must be record lists as produced by
    :func:`rollout_json_records`. Sample-id sets must match exactly, else
    ``ValueError``. See the module docstring for metric definitions.
    """
    resamples = _require_positive_int(resamples, "resamples")
    seed = _require_int(seed, "seed")
    ci = _require_ci(ci)

    previous_index = _index_by_sample(previous, "previous")
    current_index = _index_by_sample(current, "current")
    previous_ids = set(previous_index)
    current_ids = set(current_index)
    if previous_ids != current_ids:
        missing = sorted(previous_ids - current_ids)
        extra = sorted(current_ids - previous_ids)
        raise ValueError(
            "sample_id mismatch between previous and current records: "
            f"missing_in_current={missing}, extra_in_current={extra}"
        )
    # Check the complete roster first, including prompts with no surviving sibling.
    previous_index = {key: _eligible_turns(rows) for key, rows in previous_index.items()}
    current_index = {key: _eligible_turns(rows) for key, rows in current_index.items()}
    sample_ids = sorted(key for key in previous_ids if previous_index[key] and current_index[key])

    accuracy_deltas: dict[str, float] = {}
    mean_deltas: dict[str, float] = {}
    previous_accuracies: dict[str, float] = {}
    current_accuracies: dict[str, float] = {}
    previous_means: dict[str, float] = {}
    current_means: dict[str, float] = {}
    previous_success: dict[str, float] = {}
    current_success: dict[str, float] = {}
    for sample_id in sample_ids:
        previous_accuracy, previous_mean = _sample_reward_stats(previous_index[sample_id])
        current_accuracy, current_mean = _sample_reward_stats(current_index[sample_id])
        previous_success_rate, _, _ = _sample_success_stats(previous_index[sample_id])
        current_success_rate, _, _ = _sample_success_stats(current_index[sample_id])
        if previous_success_rate is not None and current_success_rate is not None:
            previous_success[sample_id] = previous_success_rate
            current_success[sample_id] = current_success_rate
        if previous_accuracy is None or current_accuracy is None:
            continue
        previous_accuracies[sample_id] = previous_accuracy
        current_accuracies[sample_id] = current_accuracy
        previous_means[sample_id] = previous_mean  # type: ignore[assignment]
        current_means[sample_id] = current_mean  # type: ignore[assignment]
        accuracy_deltas[sample_id] = current_accuracy - previous_accuracy
        mean_deltas[sample_id] = current_mean - previous_mean  # type: ignore[operator]

    delta_values = [mean_deltas[sample_id] for sample_id in sorted(mean_deltas)]
    if delta_values:
        lower, upper = _bootstrap_ci(delta_values, resamples, seed, ci)
    else:
        lower = upper = None

    def block(
        previous_values: dict[str, float],
        current_values: dict[str, float],
        deltas: dict[str, float],
    ) -> dict:
        return {
            "previous_mean": _mean(previous_values.values()),
            "current_mean": _mean(current_values.values()),
            "mean_delta": _mean(deltas.values()),
            "per_sample_delta": dict(deltas),
        }

    success_deltas = {
        sample_id: current_success[sample_id] - previous_success[sample_id]
        for sample_id in sorted(previous_success.keys() & current_success.keys())
    }
    previous_success_counts = [
        _sample_success_stats(previous_index[sample_id])[1] for sample_id in sample_ids
    ]
    current_success_counts = [
        _sample_success_stats(current_index[sample_id])[1] for sample_id in sample_ids
    ]
    previous_scored_counts = [
        _sample_success_stats(previous_index[sample_id])[2] for sample_id in sample_ids
    ]
    current_scored_counts = [
        _sample_success_stats(current_index[sample_id])[2] for sample_id in sample_ids
    ]
    known_previous = sum(previous_success_counts)
    known_current = sum(current_success_counts)
    scored_previous = sum(previous_scored_counts)
    scored_current = sum(current_scored_counts)

    identical = sum(
        1
        for sample_id in sample_ids
        if _token_sequence(previous_index[sample_id])
        == _token_sequence(current_index[sample_id])
    )
    improved = regressed = tied = 0
    for delta in mean_deltas.values():
        if delta > 0.0:
            improved += 1
        elif delta < 0.0:
            regressed += 1
        else:
            tied += 1

    return {
        "num_samples": len(sample_ids),
        "sample_ids": sample_ids,
        "num_reward_samples": len(mean_deltas),
        "accuracy": block(previous_accuracies, current_accuracies, accuracy_deltas),
        "task_success": {
            **block(previous_success, current_success, success_deltas),
            "paired_samples": len(success_deltas),
            # Coverage denominators are all reward-bearing trajectories on
            # that side, not just prompts with a known result on both sides.
            "known_previous": known_previous,
            "known_current": known_current,
            "scored_previous": scored_previous,
            "scored_current": scored_current,
            "coverage_previous": known_previous / scored_previous if scored_previous else None,
            "coverage_current": known_current / scored_current if scored_current else None,
        },
        "reward_mean": block(previous_means, current_means, mean_deltas),
        "bootstrap_ci": {
            "statistic": "mean per-sample reward-mean delta",
            "ci_level": ci,
            "resamples": resamples,
            "seed": seed,
            "lower": lower,
            "upper": upper,
        },
        "identical_token_sequences": {
            "ratio": identical / len(sample_ids) if sample_ids else None,
            "count": identical,
            "num_samples": len(sample_ids),
        },
        "reward_transitions": {
            "improved": improved,
            "regressed": regressed,
            "tied": tied,
        },
    }
