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
  loud. Reward statistics deduplicate multi-turn rollouts by ``rollout_id``
  (falling back to ``request_id``) because the rollout-level reward is
  repeated on every turn record. Samples with no reward-bearing rollout in
  either version stay in the token-identity counts but are excluded from
  reward statistics.
"""

from __future__ import annotations

import base64
import math
import random
import re
from collections.abc import Mapping
from typing import Any

from titaninfra.rl.types import RolloutGroup, RolloutStatus

__all__ = [
    "summarize_rollout_groups",
    "rollout_json_records",
    "paired_prompt_metrics",
]

_TRUNCATED_STATUSES = frozenset(
    {
        RolloutStatus.TRUNCATED_MAX_LENGTH,
        RolloutStatus.TRUNCATED_MAX_TURNS,
    }
)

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


def summarize_rollout_groups(groups: Any) -> dict:
    """Aggregate statistics over an iterable of :class:`RolloutGroup`.

    See the module docstring for field definitions. Population std (ddof=0)
    matches GRPO advantage normalization. Empty input returns explicit
    zeros/``None`` and never divides by zero.
    """
    checked = _checked_groups(groups)

    block_metrics = {}
    num_rollouts = 0
    identities: list[dict] = []
    finish_reasons: dict[str, int] = {}
    truncated = 0
    empty_text = 0
    token_counts: list[int] = []
    per_group: list[dict] = []
    all_rewards: list[float] = []
    zero_variance_groups = 0
    policy_versions: list[int] = []

    for group in checked:
        identities.append(
            {
                "group_id": group.group_id,
                "sample_id": group.sample_id,
                "num_rollouts": len(group.rollouts),
            }
        )
        group_rewards: list[float] = []
        for rollout in group.rollouts:
            if rollout.block_observed and not block_metrics:
                from titaninfra.rl.diagnostics.blocks import rollout_counts

                block_metrics = rollout_counts(checked)
            num_rollouts += 1
            policy_versions.append(rollout.policy_version)
            if rollout.status in _TRUNCATED_STATUSES:
                truncated += 1
            for turn in rollout.turns:
                completion = turn.completion
                finish_reasons[completion.finish_reason] = (
                    finish_reasons.get(completion.finish_reason, 0) + 1
                )
                token_counts.append(len(completion.token_ids))
            if rollout.turns:
                content = rollout.turns[-1].completion.message.get("content", "")
                if isinstance(content, str) and content.strip() == "":
                    empty_text += 1
            if rollout.reward is not None:
                reward = rollout.reward.reward
                group_rewards.append(reward)
                all_rewards.append(reward)
        group_std = _population_std(group_rewards)
        if group_rewards and group_std == 0.0:
            zero_variance_groups += 1
        per_group.append(
            {
                "group_id": group.group_id,
                "sample_id": group.sample_id,
                "num_rollouts": len(group.rollouts),
                "num_rewards": len(group_rewards),
                "mean": _mean(group_rewards),
                "std": group_std,
                "rewards": list(group_rewards),
            }
        )

    def ratio(count: int) -> float:
        return count / num_rollouts if num_rollouts else 0.0

    return {
        **block_metrics,
        "num_groups": len(checked),
        "num_rollouts": num_rollouts,
        "groups": identities,
        "finish_reasons": finish_reasons,
        "truncated": {"count": truncated, "ratio": ratio(truncated)},
        "empty_text": {"count": empty_text, "ratio": ratio(empty_text)},
        "response_tokens": {
            "min": min(token_counts) if token_counts else None,
            "max": max(token_counts) if token_counts else None,
            "mean": _mean(token_counts),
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


def rollout_json_records(groups: Any, *, record_artifacts: bool = False) -> list[dict]:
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
    array never enters the records.
    """
    return _records(groups, record_artifacts=record_artifacts, include_prompts=True)


def _records(groups, *, record_artifacts, include_prompts):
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
            if rollout.reward is not None:
                reward = rollout.reward.reward
                if rollout.reward.breakdown is not None:
                    reward_breakdown = _json_safe(rollout.reward.breakdown)
            if rollout.environment_score is not None:
                from dataclasses import asdict

                base['environment_score'] = asdict(rollout.environment_score)
            base["reward"] = reward
            base["reward_breakdown"] = reward_breakdown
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
                if record_artifacts:
                    artifact = completion.routed_experts
                    record["routed_experts"] = (
                        None
                        if artifact is None
                        else base64.b64encode(artifact.data).decode("ascii")
                    )
                records.append(record)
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
    sample_ids = sorted(previous_ids)

    accuracy_deltas: dict[str, float] = {}
    mean_deltas: dict[str, float] = {}
    previous_accuracies: dict[str, float] = {}
    current_accuracies: dict[str, float] = {}
    previous_means: dict[str, float] = {}
    current_means: dict[str, float] = {}
    for sample_id in sample_ids:
        previous_accuracy, previous_mean = _sample_reward_stats(previous_index[sample_id])
        current_accuracy, current_mean = _sample_reward_stats(current_index[sample_id])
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
            "ratio": identical / len(sample_ids) if sample_ids else 0.0,
            "count": identical,
            "num_samples": len(sample_ids),
        },
        "reward_transitions": {
            "improved": improved,
            "regressed": regressed,
            "tied": tied,
        },
    }
