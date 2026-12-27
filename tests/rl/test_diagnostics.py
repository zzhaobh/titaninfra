"""RED-phase contract for the pure-stdlib rollout diagnostics layer.

Expected production interface (``titaninfra.rl.diagnostics.rollouts``) — three pure
functions, generic over the frozen domain records in
``titaninfra.rl.types`` and free of torch / numpy / Monarch:

* ``summarize_rollout_groups(groups) -> dict`` — aggregate statistics over an
  iterable of :class:`~titaninfra.rl.types.RolloutGroup`:

  - ``num_groups`` / ``num_rollouts`` count attempts; ``eligible_groups`` /
    ``eligible_rollouts`` exclude cutoffs and omit groups left empty;
  - ``groups``: per-group identity ``[{"group_id", "sample_id",
    "num_rollouts"}]`` in input order;
  - ``finish_reasons``: counts over *every* completion across *every* turn;
  - ``truncated``: ``{"count", "ratio"}`` — any length finish or an
    explicit trajectory cutoff, counted once per attempted trajectory;
  - ``empty_text``: ``{"count", "ratio"}`` — rollouts whose *last* turn's
    completion message content is whitespace-only (rollouts with no turns
    are never empty_text);
  - ``response_tokens``: ``{"min", "max", "mean"}`` over every completion's
    token count on non-truncated trajectories (ints / float);
  - ``rewards``: ``{"per_group": [{"group_id", "sample_id", "num_rollouts",
    "num_rewards", "mean", "std", "rewards"}], "mean", "std",
    "zero_variance_groups"}`` — population std (ddof=0, matching GRPO
    advantage normalization); only non-truncated rollouts carrying a reward are counted,
    in original order; ``mean``/``std`` are ``None`` when a group has no
    rewards; ``zero_variance_groups`` counts groups with at least one reward
    and population std exactly 0.0; pooled ``mean``/``std`` are over retained
    rewards (``None`` when there are none);
  - ``policy_versions``: ``{"min", "max"}`` over ``rollout.policy_version``.
  Empty input returns explicit zeros/``None`` (empty ratios and stats ``None``)
  and never divides by zero; every value is JSON-safe; non-group input
  raises ``ValueError``. The generic layer never parses text, never
  re-tokenizes and never judges boxed-answer or task correctness.

* ``rollout_json_records(groups) -> list[dict]`` — one JSON-safe record per
  (rollout, turn) in groups -> rollouts -> turns order. A rollout with zero
  turns still yields exactly one record with ``turn_index=None`` and
  empty/``None`` turn fields, so no rollout silently disappears. Record keys
  are exactly: ``group_id``, ``sample_id``, ``rollout_id``,
  ``request_id``, ``policy_version`` (the rollout's), ``status`` (string
  value), ``turn_index``, ``prompt_token_ids`` (the renderer's original
  ids), ``completion_token_ids``, ``behavior_logprobs``, ``finish_reason``,
  ``stop_reason``, ``message``, ``reward``, ``reward_breakdown``. Token ids
  and logprobs are the verbatim originals — never re-tokenized from text,
  never truncated. ``reward`` / ``reward_breakdown`` are the rubric's
  verbatim values; the breakdown is converted recursively to JSON-safe data:
  ``None``/bool/int/str and finite floats pass through, mappings / lists /
  tuples recurse (sets become lists sorted by ``repr`` for determinism), and
  non-finite floats or unknown objects become ``{"__type__": <class name>,
  "repr": <repr>}`` — no field is ever silently dropped and nothing is
  swallowed.

* ``paired_prompt_metrics(previous, current, *, resamples=1000, seed=0,
  ci=0.95) -> dict`` — paired comparison of two record lists *as produced by
  ``rollout_json_records``* (this — raw records, not summaries — is the
  chosen input form: summaries do not retain token ids, which the
  identical-sequence metric needs). Records are paired strictly by
  ``sample_id``; any sample-id set mismatch (missing or extra) raises
  ``ValueError``. Rollout-level rewards are deduplicated by ``rollout_id``
  when present, else by ``request_id`` (multi-turn rollouts repeat the
  rollout-level reward on every turn record). Samples with no reward-bearing
  rollout in either version are excluded from reward statistics but kept for
  token-sequence identity. Output:

  - ``num_samples`` / ``sample_ids`` (sorted, deterministic) /
    ``num_reward_samples``;
  - ``accuracy``: fraction of reward-bearing rollouts with reward > 0 per
    sample — ``{"previous_mean", "current_mean", "mean_delta",
    "per_sample_delta"}``;
  - ``reward_mean``: per-sample mean reward — same shape;
  - ``bootstrap_ci``: fixed-seed cluster bootstrap (cluster = sample) over
    per-sample reward-mean deltas, percentile CI at order statistic
    ``int(p * resamples)`` (clamped), stdlib ``random.Random(seed)`` only —
    ``{"statistic", "ci_level", "resamples", "seed", "lower", "upper"}``;
  - ``identical_token_sequences``: ``{"ratio", "count", "num_samples"}`` —
    per-sample concatenation of all completion token ids, previous vs
    current;
  - ``reward_transitions``: ``{"improved", "regressed", "tied"}`` by the
    sign of the per-sample reward-mean delta (tie iff exactly 0.0).
  ``resamples`` must be a positive int (bools rejected), ``seed`` an int
    (bools rejected), ``ci`` strictly inside ``(0, 1)`` — all ``ValueError``.
  Two empty inputs return explicit zeros/``None`` without raising.
"""

import ast
import json
import math
from pathlib import Path

import pytest

from titaninfra.rl.types import (
    Completion,
    Rollout,
    RolloutGroup,
    RolloutStatus,
    RubricOutput,
    Turn,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]

_RECORD_KEYS = {
    "group_id",
    "sample_id",
    "rollout_id",
    "request_id",
    "policy_version",
    "status",
    "success",
    "turn_index",
    "prompt_token_ids",
    "completion_token_ids",
    "behavior_logprobs",
    "finish_reason",
    "stop_reason",
    "message",
    "reward",
    "reward_breakdown",
}


def _completion(**overrides):
    kwargs = dict(
        token_ids=(11, 12),
        behavior_logprobs=(-0.1, -0.2),
        finish_reason="stop",
        policy_version=0,
        request_id="req-0",
        message={"role": "assistant", "content": "ok"},
    )
    kwargs.update(overrides)
    return Completion(**kwargs)


def _turn(completion=None, prompt_token_ids=(1, 2, 3)):
    return Turn(
        completion=completion if completion is not None else _completion(),
        prompt_token_ids=prompt_token_ids,
    )


def _rollout(sample_id="s-1", policy_version=0, status=RolloutStatus.COMPLETED,
             turns=(), reward=None, rollout_id=None, request_id=None):
    if turns == () and status is RolloutStatus.COMPLETED:
        turns = (
            _turn(
                _completion(rollout_id=rollout_id, request_id=request_id or "req-0"),
            ),
        )
    return Rollout(
        sample_id=sample_id,
        policy_version=policy_version,
        status=status,
        turns=turns,
        reward=reward,
    )


def _group(group_id, sample_id, rollouts):
    return RolloutGroup(group_id=group_id, sample_id=sample_id, rollouts=tuple(rollouts))


# --------------------------------------------------------------------------
# summarize_rollout_groups
# --------------------------------------------------------------------------


def test_summarize_empty_groups_returns_explicit_zero_none():
    from titaninfra.rl.diagnostics.rollouts import summarize_rollout_groups

    summary = summarize_rollout_groups([])

    assert summary == {
        "num_groups": 0,
        "num_rollouts": 0,
        "eligible_groups": 0,
        "eligible_rollouts": 0,
        "groups": [],
        "finish_reasons": {},
        "generated_tokens": 0,
        "stop_generated_tokens": 0,
        "request_latency_ms": {"expected_count": 0, "observed_count": 0, "p99": None, "max": None},
        "truncated": {"count": 0, "ratio": None},
        "empty_text": {"count": 0, "ratio": None},
        "response_tokens": {
            "min": None,
            "max": None,
            "mean": None,
            "p50": None,
            "p90": None,
            "p99": None,
        },
        "duplicate_rollouts": {"count": 0, "ratio": None},
        "pass_at_k": {},
        "success": {"known": 0, "unknown": 0, "coverage": None, "rate": None},
        "rewards": {
            "per_group": [],
            "mean": None,
            "std": None,
            "zero_variance_groups": 0,
        },
        "policy_versions": {"min": None, "max": None},
    }
    json.dumps(summary)


def test_summarize_counts_identities_and_policy_version_range():
    from titaninfra.rl.diagnostics.rollouts import summarize_rollout_groups

    groups = [
        _group("grp-1", "s-1", [
            _rollout(policy_version=3),
            _rollout(policy_version=5),
        ]),
        _group("grp-2", "s-2", [_rollout(policy_version=4)]),
    ]

    summary = summarize_rollout_groups(groups)

    assert summary["num_groups"] == 2
    assert summary["num_rollouts"] == 3
    assert summary["groups"] == [
        {"group_id": "grp-1", "sample_id": "s-1", "num_rollouts": 2},
        {"group_id": "grp-2", "sample_id": "s-2", "num_rollouts": 1},
    ]
    assert summary["policy_versions"] == {"min": 3, "max": 5}


def test_summarize_finish_reason_counts_cover_every_turn():
    from titaninfra.rl.diagnostics.rollouts import summarize_rollout_groups

    groups = [
        _group("g1", "s-1", [
            _rollout(turns=(
                _turn(_completion(finish_reason="stop", request_id="a")),
                _turn(_completion(finish_reason="stop", request_id="b"), (4,)),
            )),
            _rollout(turns=(
                _turn(_completion(finish_reason="length", request_id="c")),
            )),
        ]),
        _group("g2", "s-2", [
            _rollout(turns=(
                _turn(_completion(finish_reason="stop", request_id="d")),
            )),
        ]),
    ]

    summary = summarize_rollout_groups(groups)

    assert summary["finish_reasons"] == {"stop": 3, "length": 1}


def test_summarize_truncated_and_empty_text_counts_and_ratios():
    from titaninfra.rl.diagnostics.rollouts import summarize_rollout_groups

    groups = [
        _group("g1", "s-1", [
            _rollout(status=RolloutStatus.COMPLETED,
                     turns=(_turn(_completion(message={"role": "assistant", "content": "hi"})),)),
            _rollout(status=RolloutStatus.TRUNCATED_MAX_LENGTH,
                     turns=(_turn(_completion(message={"role": "assistant", "content": ""})),)),
            _rollout(status=RolloutStatus.TRUNCATED_MAX_TURNS,
                     turns=(_turn(_completion(message={"role": "assistant", "content": "ok"})),)),
            _rollout(status=RolloutStatus.FIRST_PROMPT_TOO_LONG, turns=()),
        ]),
    ]

    summary = summarize_rollout_groups(groups)

    assert summary["truncated"] == {"count": 2, "ratio": 0.5}
    assert summary["empty_text"] == {"count": 0, "ratio": 0.0}


def test_summarize_response_token_stats_cover_all_completions():
    from titaninfra.rl.diagnostics.rollouts import summarize_rollout_groups

    groups = [
        _group("g1", "s-1", [
            _rollout(turns=(_turn(_completion(token_ids=(11,), behavior_logprobs=(-0.1,))),)),
            _rollout(turns=(
                _turn(_completion(token_ids=(11, 12, 13),
                                  behavior_logprobs=(-0.1, -0.2, -0.3))),
                _turn(_completion(token_ids=(11, 12),
                                  behavior_logprobs=(-0.1, -0.2), request_id="x")),
            )),
        ]),
    ]

    summary = summarize_rollout_groups(groups)

    assert summary["response_tokens"]["min"] == 1
    assert summary["response_tokens"]["max"] == 3
    assert summary["response_tokens"]["mean"] == pytest.approx(2.0)


def test_summarize_reward_stats_zero_variance_and_missing_rewards():
    from titaninfra.rl.diagnostics.rollouts import summarize_rollout_groups

    groups = [
        _group("g1", "s-1", [
            _rollout(reward=RubricOutput(reward=1.0)),
            _rollout(reward=RubricOutput(reward=0.0)),
        ]),
        _group("g2", "s-2", [
            _rollout(reward=RubricOutput(reward=1.0)),
            _rollout(reward=RubricOutput(reward=1.0)),
        ]),
        _group("g3", "s-3", [
            _rollout(status=RolloutStatus.ERROR_INFRA),
            _rollout(status=RolloutStatus.ERROR_INFRA),
        ]),
    ]

    summary = summarize_rollout_groups(groups)

    per_group = summary["rewards"]["per_group"]
    assert per_group[0] == {
        "group_id": "g1",
        "sample_id": "s-1",
        "num_rollouts": 2,
        "num_rewards": 2,
        "mean": 0.5,
        "std": 0.5,
        "rewards": [1.0, 0.0],
    }
    assert per_group[1]["mean"] == 1.0
    assert per_group[1]["std"] == 0.0
    assert per_group[1]["rewards"] == [1.0, 1.0]
    assert per_group[2] == {
        "group_id": "g3",
        "sample_id": "s-3",
        "num_rollouts": 2,
        "num_rewards": 0,
        "mean": None,
        "std": None,
        "rewards": [],
    }
    assert summary["rewards"]["mean"] == pytest.approx(0.75)
    assert summary["rewards"]["std"] == pytest.approx(math.sqrt(0.1875))
    assert summary["rewards"]["zero_variance_groups"] == 1


def test_summarize_uses_rubric_success_for_pass_rate_and_counts_zero_variance_once():
    from titaninfra.rl.diagnostics.metrics_projection import reward_scalars
    from titaninfra.rl.diagnostics.rollouts import summarize_rollout_groups

    group = _group(
        "g1",
        "s-1",
        [
            _rollout(
                turns=(_turn(_completion(rollout_id=f"ro-{index}")), _turn(_completion(rollout_id=f"ro-{index}"))),
                reward=RubricOutput(reward=0.25, breakdown={"solved": True}, success=False),
            )
            for index in range(16)
        ],
    )

    summary = summarize_rollout_groups([group])
    scalars = reward_scalars(summary)

    assert summary["rewards"]["mean"] == pytest.approx(0.25)
    assert scalars["reward/pass_rate"] == pytest.approx(1.0)
    assert summary["success"] == {"known": 16, "unknown": 0, "coverage": 1.0, "rate": 0.0}
    assert summary["pass_at_k"] == {"1": 0.0, "2": 0.0, "4": 0.0, "8": 0.0}
    assert scalars["reward/success_rate"] == 0.0
    assert scalars["reward/success_coverage"] == 1.0
    assert summary["signals"]["pass_at_k_groups"] == {"1": 1, "2": 1, "4": 1, "8": 1}
    assert summary["signals"]["accepted_trajectories"] == 0
    assert summary["signals"]["sampled_trajectories"] == 16
    assert summary["signals"]["num_turns"] == 32


def test_summarize_success_uses_legacy_solved_then_binary_correct_and_skips_unknown_k():
    from titaninfra.rl.diagnostics.rollouts import summarize_rollout_groups

    group = _group(
        "g1",
        "s-1",
        [
            _rollout(reward=RubricOutput(reward=0.0, breakdown={"solved": False, "correct": 1})),
            _rollout(reward=RubricOutput(reward=0.5, breakdown={"correct": 0.0})),
            _rollout(reward=RubricOutput(reward=0.5, breakdown={"correct": 0.5})),
        ],
    )

    summary = summarize_rollout_groups([group])

    assert summary["success"] == {"known": 2, "unknown": 1, "coverage": pytest.approx(2 / 3), "rate": 0.0}
    assert summary["pass_at_k"] == {"1": 0.0, "2": 0.0}
    assert summary["signals"]["pass_at_k_groups"] == {"1": 1, "2": 1}


def test_summarize_rejects_non_group_input():
    from titaninfra.rl.diagnostics.rollouts import summarize_rollout_groups

    with pytest.raises(ValueError, match="RolloutGroup"):
        summarize_rollout_groups([object()])


def test_summarize_output_is_json_safe():
    from titaninfra.rl.diagnostics.rollouts import summarize_rollout_groups

    groups = [
        _group("g1", "s-1", [
            _rollout(reward=RubricOutput(reward=1.0)),
            _rollout(status=RolloutStatus.TRUNCATED_MAX_LENGTH,
                     turns=(_turn(_completion(message={"role": "assistant", "content": ""})),)),
        ]),
    ]

    json.dumps(summarize_rollout_groups(groups))


# --------------------------------------------------------------------------
# rollout_json_records
# --------------------------------------------------------------------------


def _records_groups():
    group = _group("grp-a", "s-1", [
        _rollout(
            sample_id="s-1", policy_version=7,
            reward=RubricOutput(reward=1.0, breakdown={"correct": 1.0}),
            turns=(
                _turn(
                    _completion(
                        token_ids=(11, 12),
                        behavior_logprobs=(-0.1, -0.2),
                        finish_reason="stop",
                        stop_reason=13,
                        rollout_id="ro-a",
                        request_id="req-a0",
                        message={"role": "assistant", "content": "part one"},
                    ),
                    prompt_token_ids=(1, 2, 3),
                ),
                _turn(
                    _completion(
                        token_ids=(13,),
                        behavior_logprobs=(-0.3,),
                        finish_reason="stop",
                        stop_reason=None,
                        rollout_id="ro-a",
                        request_id="req-a1",
                        message={"role": "assistant", "content": "part two"},
                    ),
                    prompt_token_ids=(4, 5),
                ),
            ),
        ),
        _rollout(sample_id="s-1", policy_version=8, rollout_id=None, request_id="req-b"),
    ])
    return [group]


def test_rollout_json_records_cover_every_turn_in_original_order():
    from titaninfra.rl.diagnostics.rollouts import rollout_json_records

    records = rollout_json_records(_records_groups())

    assert len(records) == 3
    first, second, third = records

    assert set(first) == _RECORD_KEYS
    assert first == {
        "group_id": "grp-a",
        "sample_id": "s-1",
        "rollout_id": "ro-a",
        "request_id": "req-a0",
        "policy_version": 7,
        "status": "completed",
        "turn_index": 0,
        "prompt_token_ids": [1, 2, 3],
        "completion_token_ids": [11, 12],
        "behavior_logprobs": [-0.1, -0.2],
        "finish_reason": "stop",
        "stop_reason": 13,
        "message": {"role": "assistant", "content": "part one"},
        "reward": 1.0,
        "reward_breakdown": {"correct": 1.0},
        "success": None,
    }
    assert second["turn_index"] == 1
    assert second["request_id"] == "req-a1"
    assert second["prompt_token_ids"] == [4, 5]
    assert second["completion_token_ids"] == [13]
    assert second["stop_reason"] is None

    assert third["turn_index"] == 0
    assert third["rollout_id"] is None
    assert third["request_id"] == "req-b"
    assert third["policy_version"] == 8
    assert third["reward"] is None
    assert third["reward_breakdown"] is None


def test_rollout_json_records_keep_rollout_without_turns():
    from titaninfra.rl.diagnostics.rollouts import rollout_json_records

    groups = [
        _group("g1", "s-1", [_rollout(status=RolloutStatus.FIRST_PROMPT_TOO_LONG, turns=())]),
    ]

    records = rollout_json_records(groups)

    assert len(records) == 1
    record = records[0]
    assert set(record) == _RECORD_KEYS
    assert record["status"] == "first_prompt_too_long"
    assert record["turn_index"] is None
    assert record["prompt_token_ids"] == []
    assert record["completion_token_ids"] == []
    assert record["behavior_logprobs"] == []
    assert record["finish_reason"] is None
    assert record["stop_reason"] is None
    assert record["message"] is None
    assert record["reward"] is None


def test_rollout_json_records_never_retokenize_or_truncate():
    from titaninfra.rl.diagnostics.rollouts import rollout_json_records

    long_text = "答案：✅ " * 1000
    groups = [
        _group("g1", "s-1", [
            _rollout(turns=(
                _turn(
                    _completion(
                        token_ids=(7, 7, 7),
                        behavior_logprobs=(-0.1, -0.2, -0.3),
                        message={"role": "assistant", "content": long_text},
                    ),
                    prompt_token_ids=(99, 98, 97),
                ),
            )),
        ]),
    ]

    records = rollout_json_records(groups)

    assert records[0]["prompt_token_ids"] == [99, 98, 97]
    assert records[0]["completion_token_ids"] == [7, 7, 7]
    assert records[0]["message"]["content"] == long_text


class _Weird:
    def __repr__(self):
        return "weird!"


def test_rollout_json_records_breakdown_conversion_drops_nothing():
    from titaninfra.rl.diagnostics.rollouts import rollout_json_records

    breakdown = {
        "ok": 1.5,
        "flag": True,
        "nothing": None,
        "text": "x",
        "tuple": (1, 2),
        "nested": {"set": {3, 1}},
        "raw": b"\x00",
        "obj": _Weird(),
        "nan": float("nan"),
    }
    groups = [
        _group("g1", "s-1", [
            _rollout(reward=RubricOutput(reward=0.5, breakdown=breakdown)),
        ]),
    ]

    records = rollout_json_records(groups)

    converted = records[0]["reward_breakdown"]
    assert set(converted) == set(breakdown)
    assert converted["ok"] == 1.5
    assert converted["flag"] is True
    assert converted["nothing"] is None
    assert converted["text"] == "x"
    assert converted["tuple"] == [1, 2]
    assert converted["nested"] == {"set": [1, 3]}
    assert converted["raw"] == {"__type__": "bytes", "repr": "b'\\x00'"}
    assert converted["obj"] == {"__type__": "_Weird", "repr": "weird!"}
    assert converted["nan"] == {"__type__": "float", "repr": "nan"}
    json.dumps(records)


def test_rollout_json_records_preserve_explicit_success_outcome():
    from titaninfra.rl.diagnostics.rollouts import rollout_json_records

    groups = [
        _group(
            "g1",
            "s-1",
            [_rollout(reward=RubricOutput(reward=0.25, breakdown={"solved": True}, success=False))],
        ),
    ]

    records = rollout_json_records(groups)

    assert records[0]["success"] is False


def test_pairing_projection_matches_full_records_for_multiple_turns_and_missing_answers():
    from titaninfra.rl.diagnostics.rollouts import paired_prompt_metrics, pairing_records, rollout_json_records

    groups = _records_groups()
    missing = _rollout(sample_id="s-2", status=RolloutStatus.ERROR_PARSE, turns=())
    groups.append(_group("grp-b", "s-2", [missing]))
    full = rollout_json_records(groups)
    compact = pairing_records(groups)
    assert compact[0]["completion_token_ids"] is groups[0].rollouts[0].turns[0].completion.token_ids
    assert compact[-1]["request_id"] is None and not compact[-1]["completion_token_ids"]
    assert len(compact) == len(full)
    for item, raw in zip(compact, full, strict=True):
        assert list(item["completion_token_ids"]) == raw["completion_token_ids"]
        for field in ("sample_id", "rollout_id", "request_id", "reward", "success", "reward_breakdown"):
            assert item[field] == raw[field]
    assert paired_prompt_metrics(compact, full) == paired_prompt_metrics(full, full)


def test_rollout_json_records_preserve_group_and_rollout_order():
    from titaninfra.rl.diagnostics.rollouts import rollout_json_records

    groups = [
        _group("g1", "s-1", [
            _rollout(request_id="r1"),
            _rollout(request_id="r2"),
        ]),
        _group("g2", "s-2", [_rollout(sample_id="s-2", request_id="r3")]),
    ]

    records = rollout_json_records(groups)

    assert [r["request_id"] for r in records] == ["r1", "r2", "r3"]
    assert [r["group_id"] for r in records] == ["g1", "g1", "g2"]


# --------------------------------------------------------------------------
# paired_prompt_metrics
# --------------------------------------------------------------------------


def _records_for_samples(sample_specs):
    """Build records from {sample_id: [(token_ids, reward), ...]} specs."""

    from titaninfra.rl.diagnostics.rollouts import rollout_json_records

    groups = []
    for sample_id, specs in sample_specs.items():
        rollouts = []
        for token_ids, reward in specs:
            completion = _completion(
                token_ids=token_ids,
                behavior_logprobs=tuple(-0.1 for _ in token_ids),
                request_id=f"req-{sample_id}-{len(rollouts)}",
                rollout_id=f"ro-{sample_id}-{len(rollouts)}",
            )
            rollouts.append(Rollout(
                sample_id=sample_id,
                policy_version=0,
                status=RolloutStatus.COMPLETED,
                turns=(_turn(completion, (1,)),),
                reward=None if reward is None else RubricOutput(reward=reward),
            ))
        groups.append(_group(f"g-{sample_id}", sample_id, rollouts))
    return rollout_json_records(groups)


def test_paired_prompt_metrics_pairs_by_sample_id_with_deltas():
    from titaninfra.rl.diagnostics.rollouts import paired_prompt_metrics

    previous = _records_for_samples({
        "s1": [((11,), 1.0), ((12,), 0.0)],
        "s2": [((21, 22), 0.0)],
    })
    current = _records_for_samples({
        "s1": [((11,), 1.0), ((12,), 1.0)],
        "s2": [((99,), 0.0)],
    })

    metrics = paired_prompt_metrics(previous, current)

    assert metrics["num_samples"] == 2
    assert metrics["sample_ids"] == ["s1", "s2"]
    assert metrics["num_reward_samples"] == 2
    assert metrics["accuracy"] == {
        "previous_mean": 0.25,
        "current_mean": 0.5,
        "mean_delta": 0.25,
        "per_sample_delta": {"s1": 0.5, "s2": 0.0},
    }
    assert metrics["reward_mean"] == {
        "previous_mean": 0.25,
        "current_mean": 0.5,
        "mean_delta": 0.25,
        "per_sample_delta": {"s1": 0.5, "s2": 0.0},
    }
    assert metrics["identical_token_sequences"] == {
        "ratio": 0.5,
        "count": 1,
        "num_samples": 2,
    }
    assert metrics["reward_transitions"] == {"improved": 1, "regressed": 0, "tied": 1}
    assert metrics["bootstrap_ci"]["ci_level"] == 0.95
    assert metrics["bootstrap_ci"]["resamples"] == 1000
    assert metrics["bootstrap_ci"]["seed"] == 0
    assert metrics["bootstrap_ci"]["lower"] <= 0.25 <= metrics["bootstrap_ci"]["upper"]
    json.dumps(metrics)


def test_paired_prompt_metrics_bootstrap_is_fixed_seed_deterministic():
    from titaninfra.rl.diagnostics.rollouts import paired_prompt_metrics

    previous = (
        _records_for_samples({"s1": [((11,), 0.0)]})
        + _records_for_samples({"s2": [((21,), 1.0)]})
    )
    current = (
        _records_for_samples({"s1": [((11,), 1.0)]})
        + _records_for_samples({"s2": [((21,), 1.0)]})
    )

    first = paired_prompt_metrics(previous, current, resamples=2000, seed=123, ci=0.9)
    second = paired_prompt_metrics(previous, current, resamples=2000, seed=123, ci=0.9)

    assert first == second
    assert first["bootstrap_ci"]["resamples"] == 2000
    assert first["bootstrap_ci"]["seed"] == 123
    assert first["bootstrap_ci"]["ci_level"] == 0.9
    assert first["bootstrap_ci"]["lower"] <= first["reward_mean"]["mean_delta"]
    assert first["reward_mean"]["mean_delta"] <= first["bootstrap_ci"]["upper"]


def test_paired_prompt_metrics_bootstrap_collapses_when_deltas_identical():
    from titaninfra.rl.diagnostics.rollouts import paired_prompt_metrics, rollout_json_records

    def records_for(specs):
        groups = []
        for sample_id, rewards in specs.items():
            rollouts = []
            for index, reward in enumerate(rewards):
                completion = _completion(
                    token_ids=(10 + index,),
                    behavior_logprobs=(-0.1,),
                    request_id=f"req-{sample_id}-{index}",
                    rollout_id=f"ro-{sample_id}-{index}",
                )
                rollouts.append(Rollout(
                    sample_id=sample_id,
                    policy_version=0,
                    status=RolloutStatus.COMPLETED,
                    turns=(_turn(completion, (1,)),),
                    reward=RubricOutput(reward=reward),
                ))
            groups.append(_group(f"g-{sample_id}", sample_id, rollouts))
        return rollout_json_records(groups)

    previous = records_for({"s1": [0.0], "s2": [0.0, 0.0]})
    current = records_for({"s1": [1.0], "s2": [1.0, 1.0]})

    metrics = paired_prompt_metrics(previous, current, resamples=500, seed=7)

    assert metrics["reward_mean"]["mean_delta"] == 1.0
    assert metrics["bootstrap_ci"]["lower"] == 1.0
    assert metrics["bootstrap_ci"]["upper"] == 1.0


def test_paired_prompt_metrics_sample_id_mismatch_fails_loud():
    from titaninfra.rl.diagnostics.rollouts import paired_prompt_metrics, rollout_json_records

    def one(sample_id, token_ids, reward):
        completion = _completion(
            token_ids=token_ids,
            behavior_logprobs=tuple(-0.1 for _ in token_ids),
            request_id=f"req-{sample_id}",
        )
        return rollout_json_records([
            _group(f"g-{sample_id}", sample_id, [
                Rollout(
                    sample_id=sample_id,
                    policy_version=0,
                    status=RolloutStatus.COMPLETED,
                    turns=(_turn(completion, (1,)),),
                    reward=RubricOutput(reward=reward),
                ),
            ]),
        ])

    with pytest.raises(ValueError, match="sample_id"):
        paired_prompt_metrics(one("s1", (11,), 1.0), one("s2", (11,), 1.0))
    with pytest.raises(ValueError, match="sample_id"):
        paired_prompt_metrics(
            one("s1", (11,), 1.0),
            one("s1", (11,), 1.0) + one("s2", (11,), 1.0),
        )


def test_paired_prompt_metrics_validates_resamples_seed_and_ci():
    from titaninfra.rl.diagnostics.rollouts import paired_prompt_metrics, rollout_json_records

    def one(sample_id, reward):
        completion = _completion(
            token_ids=(11,),
            behavior_logprobs=(-0.1,),
            request_id=f"req-{sample_id}",
        )
        return rollout_json_records([
            _group(f"g-{sample_id}", sample_id, [
                Rollout(
                    sample_id=sample_id,
                    policy_version=0,
                    status=RolloutStatus.COMPLETED,
                    turns=(_turn(completion, (1,)),),
                    reward=RubricOutput(reward=reward),
                ),
            ]),
        ])

    previous = one("s1", 0.0)
    current = one("s1", 1.0)

    for bad_resamples in (0, -1, True, 2.5, "100"):
        with pytest.raises(ValueError, match="resamples"):
            paired_prompt_metrics(previous, current, resamples=bad_resamples)
    for bad_seed in (True, 1.5, "x"):
        with pytest.raises(ValueError, match="seed"):
            paired_prompt_metrics(previous, current, seed=bad_seed)
    for bad_ci in (0, 1, -0.5, 1.5):
        with pytest.raises(ValueError, match="ci"):
            paired_prompt_metrics(previous, current, ci=bad_ci)


def test_paired_prompt_metrics_empty_inputs_return_explicit_zero_none():
    from titaninfra.rl.diagnostics.rollouts import paired_prompt_metrics

    metrics = paired_prompt_metrics([], [])

    assert metrics["num_samples"] == 0
    assert metrics["sample_ids"] == []
    assert metrics["num_reward_samples"] == 0
    assert metrics["accuracy"]["previous_mean"] is None
    assert metrics["accuracy"]["current_mean"] is None
    assert metrics["accuracy"]["mean_delta"] is None
    assert metrics["accuracy"]["per_sample_delta"] == {}
    assert metrics["task_success"]["paired_samples"] == 0
    assert metrics["task_success"]["previous_mean"] is None
    assert metrics["task_success"]["current_mean"] is None
    assert metrics["reward_mean"]["previous_mean"] is None
    assert metrics["bootstrap_ci"]["lower"] is None
    assert metrics["bootstrap_ci"]["upper"] is None
    assert metrics["identical_token_sequences"] == {"ratio": None, "count": 0, "num_samples": 0}
    assert metrics["reward_transitions"] == {"improved": 0, "regressed": 0, "tied": 0}
    json.dumps(metrics)


def test_paired_prompt_metrics_separates_shaped_reward_from_task_success():
    from titaninfra.rl.diagnostics.rollouts import paired_prompt_metrics, rollout_json_records

    def records(success):
        group = _group(
            "g1",
            "invoice-1",
            [_rollout(reward=RubricOutput(reward=0.25, breakdown={"solved": not success}, success=success))],
        )
        return rollout_json_records([group])

    metrics = paired_prompt_metrics(records(False), records(True))

    assert metrics["accuracy"]["previous_mean"] == 1.0
    assert metrics["accuracy"]["current_mean"] == 1.0
    assert metrics["reward_mean"]["mean_delta"] == 0.0
    assert metrics["task_success"] == {
        "previous_mean": 0.0,
        "current_mean": 1.0,
        "mean_delta": 1.0,
        "per_sample_delta": {"invoice-1": 1.0},
        "paired_samples": 1,
        "known_previous": 1,
        "known_current": 1,
        "scored_previous": 1,
        "scored_current": 1,
        "coverage_previous": 1.0,
        "coverage_current": 1.0,
    }


def test_paired_prompt_metrics_reports_success_coverage_for_mixed_known_outcomes():
    from titaninfra.rl.diagnostics.rollouts import paired_prompt_metrics

    def records(specs):
        rows = []
        for sample_id, rollout_id, reward, success, turns in specs:
            for turn_index in range(turns):
                rows.append({
                    "sample_id": sample_id,
                    "rollout_id": rollout_id,
                    "request_id": f"{rollout_id}-turn-{turn_index}",
                    "reward": reward,
                    "success": success,
                    "reward_breakdown": None,
                    "completion_token_ids": [turn_index + 1],
                })
        return rows

    previous = records([
        ("s1", "s1-fail", 0.25, False, 2),  # a repeated multi-turn record counts once
        ("s1", "s1-unknown", 0.0, None, 1),
        ("s2", "s2-known", 1.0, True, 1),
        ("s3", "s3-unknown", 0.0, None, 1),
        ("s4", "s4-unscored", None, True, 1),  # no reward means no scored outcome
    ])
    current = records([
        ("s1", "s1-fail", 0.25, False, 1),
        ("s1", "s1-pass", 1.0, True, 1),
        ("s2", "s2-unknown", 1.0, None, 1),
        ("s3", "s3-known", 1.0, True, 1),
        ("s4", "s4-unscored", None, True, 1),
    ])

    metrics = paired_prompt_metrics(previous, current)

    assert metrics["task_success"]["per_sample_delta"] == {"s1": 0.5}
    assert metrics["task_success"]["paired_samples"] == 1
    assert metrics["task_success"]["known_previous"] == 2
    assert metrics["task_success"]["known_current"] == 3
    assert metrics["task_success"]["scored_previous"] == 4
    assert metrics["task_success"]["scored_current"] == 4
    assert metrics["task_success"]["coverage_previous"] == 0.5
    assert metrics["task_success"]["coverage_current"] == 0.75


def test_paired_prompt_metrics_reward_free_samples_still_count_for_tokens():
    from titaninfra.rl.diagnostics.rollouts import paired_prompt_metrics, rollout_json_records

    def records_for(specs):
        groups = []
        for sample_id, reward, token_ids in specs:
            completion = _completion(
                token_ids=token_ids,
                behavior_logprobs=tuple(-0.1 for _ in token_ids),
                request_id=f"req-{sample_id}",
            )
            groups.append(_group(f"g-{sample_id}", sample_id, [
                Rollout(
                    sample_id=sample_id,
                    policy_version=0,
                    status=RolloutStatus.COMPLETED,
                    turns=(_turn(completion, (1,)),),
                    reward=None if reward is None else RubricOutput(reward=reward),
                ),
            ]))
        return rollout_json_records(groups)

    previous = records_for([
        ("s1", 1.0, (7,)),
        ("s2", None, (5,)),
    ])
    current = records_for([
        ("s1", 0.0, (8,)),
        ("s2", None, (5,)),
    ])

    metrics = paired_prompt_metrics(previous, current)

    assert metrics["num_samples"] == 2
    assert metrics["sample_ids"] == ["s1", "s2"]
    assert metrics["num_reward_samples"] == 1
    assert metrics["accuracy"]["per_sample_delta"] == {"s1": -1.0}
    assert metrics["accuracy"]["previous_mean"] == 1.0
    assert metrics["accuracy"]["current_mean"] == 0.0
    assert metrics["bootstrap_ci"]["lower"] == -1.0
    assert metrics["bootstrap_ci"]["upper"] == -1.0
    assert metrics["identical_token_sequences"] == {"ratio": 0.5, "count": 1, "num_samples": 2}
    assert metrics["reward_transitions"] == {"improved": 0, "regressed": 1, "tied": 0}


def test_paired_prompt_metrics_dedupes_rollout_reward_across_turns():
    from titaninfra.rl.diagnostics.rollouts import paired_prompt_metrics, rollout_json_records

    def records_for(multi_turn_reward, single_reward):
        multi_completion_0 = _completion(
            token_ids=(31,), behavior_logprobs=(-0.1,),
            request_id="req-m0", rollout_id="ro-m",
        )
        multi_completion_1 = _completion(
            token_ids=(32,), behavior_logprobs=(-0.1,),
            request_id="req-m1", rollout_id="ro-m",
        )
        single_completion = _completion(
            token_ids=(33,), behavior_logprobs=(-0.1,),
            request_id="req-n", rollout_id=None,
        )
        return rollout_json_records([
            _group("g-s1", "s1", [
                Rollout(
                    sample_id="s1",
                    policy_version=0,
                    status=RolloutStatus.COMPLETED,
                    turns=(_turn(multi_completion_0, (1,)), _turn(multi_completion_1, (2,))),
                    reward=RubricOutput(reward=multi_turn_reward),
                ),
                Rollout(
                    sample_id="s1",
                    policy_version=0,
                    status=RolloutStatus.COMPLETED,
                    turns=(_turn(single_completion, (3,)),),
                    reward=RubricOutput(reward=single_reward),
                ),
            ]),
        ])

    previous = records_for(1.0, 0.0)
    current = records_for(1.0, 1.0)

    metrics = paired_prompt_metrics(previous, current)

    # (1.0 + 0.0) / 2 -> 0.5, (1.0 + 1.0) / 2 -> 1.0; the repeated reward on
    # the two turn records of ro-m must count once.
    assert metrics["reward_mean"]["per_sample_delta"] == {"s1": 0.5}
    assert metrics["identical_token_sequences"]["ratio"] == 1.0
    assert metrics["reward_transitions"] == {"improved": 1, "regressed": 0, "tied": 0}


def test_paired_prompt_metrics_dedupes_multi_turn_request_id_suffix():
    # Real rollout-service records carry rollout_id=None and identify turns by
    # request_id "<group>-<serial>-turn-<n>" (observed in real two-turn runs).
    # The dedup identity must strip only the LAST "-turn-<digits>" suffix —
    # the same as p7's _rollout_key — so a two-record trajectory counts once
    # while a sibling single-turn trajectory still counts once; plain request
    # ids without the suffix stay untouched.
    from titaninfra.rl.diagnostics.rollouts import paired_prompt_metrics, rollout_json_records

    def records_for(multi_reward, single_reward):
        multi_turn_0 = _completion(
            token_ids=(31,), behavior_logprobs=(-0.1,),
            request_id="g1-0-0-1-turn-0", rollout_id=None,
        )
        multi_turn_1 = _completion(
            token_ids=(32,), behavior_logprobs=(-0.1,),
            request_id="g1-0-0-1-turn-1", rollout_id=None,
        )
        single_turn = _completion(
            token_ids=(33,), behavior_logprobs=(-0.1,),
            request_id="legacy-turn-x", rollout_id=None,
        )
        return rollout_json_records([
            _group("g1-0", "s1", [
                Rollout(
                    sample_id="s1",
                    policy_version=0,
                    status=RolloutStatus.COMPLETED,
                    turns=(_turn(multi_turn_0, (1,)), _turn(multi_turn_1, (2,))),
                    reward=RubricOutput(reward=multi_reward),
                ),
                Rollout(
                    sample_id="s1",
                    policy_version=0,
                    status=RolloutStatus.COMPLETED,
                    turns=(_turn(single_turn, (3,)),),
                    reward=RubricOutput(reward=single_reward),
                ),
            ]),
        ])

    previous = records_for(1.0, 0.0)
    current = records_for(0.0, 1.0)

    metrics = paired_prompt_metrics(previous, current)

    # Two rollouts per side: means (1.0 + 0.0) / 2 = 0.5 and (0.0 + 1.0) / 2 =
    # 0.5. If the two turn records of the multi-turn trajectory were counted
    # separately, the means would be 2/3 and 1/3 and the sample would look
    # regressed. The plain "legacy-turn-x" id must not be stripped (no digit
    # suffix), so it still dedupes to its own single rollout.
    assert metrics["reward_mean"]["per_sample_delta"] == {"s1": 0.0}
    assert metrics["reward_transitions"] == {"improved": 0, "regressed": 0, "tied": 1}


# --------------------------------------------------------------------------
# dependency boundary
# --------------------------------------------------------------------------


def test_diagnostics_module_has_no_heavy_imports():
    path = _REPO_ROOT / "titaninfra" / "rl" / "diagnostics" / "rollouts.py"
    if not path.is_file():
        pytest.fail(f"titaninfra/rl/diagnostics/rollouts.py does not exist: {path}")

    tree = ast.parse(path.read_text(encoding="utf-8"))
    banned = {"monarch", "torchstore", "verl", "vllm", "torch", "numpy"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots = [alias.name.split(".")[0] for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and not node.level:
            roots = [node.module.split(".")[0]]
        else:
            continue
        for root in roots:
            assert root not in banned, f"banned import {root!r} in diagnostics.py"
