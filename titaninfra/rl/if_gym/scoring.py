"""Cumulative per-turn instruction-following group rubric.

``if_turn_rewards`` scores every completed assistant turn of every scoreable
sibling against that turn's own cumulative ``instruction_id_list``/``kwargs``
(from the sample metadata), never only the final completion. The scalar
reward is the fraction of satisfied constraint instances across all turns;
turns the rollout never attempted (timeout, truncation, parse stop) count as
failed — every constraint instance of a missing turn is scored ``False`` and
the breakdown names them in ``missing_turns`` — so a partial rollout can
never reach a full score. The breakdown carries per-turn pass fractions with
per-instruction verdicts, the strict turn average and the strict-all
indicator, all JSON-safe. Non-scoreable siblings (per the shared
:func:`~titaninfra.rl.rubrics.composed.is_scoreable` predicate) receive
``None`` and never become a negative reward. Unknown instruction IDs,
malformed metadata, verifier exceptions and non-finite rewards fail loudly —
they are never converted into a model-negative score.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

from titaninfra.rl.if_gym.config import IF_GYM_VERSION
from titaninfra.rl.if_gym.instructions import check_instruction
from titaninfra.rl.rubrics.composed import is_scoreable
from titaninfra.rl.types import Rollout, RubricOutput

VERIFIER_VERSION = f"if_gym/{IF_GYM_VERSION}"


def _turn_constraints(metadata: Mapping[str, Any]) -> tuple[tuple[Mapping[str, Any], ...], ...]:
    raw = metadata.get("turn_constraints")
    if isinstance(raw, (str, bytes)) or not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError(
            f"sample metadata.turn_constraints must be a nonempty sequence of "
            f"per-turn constraint sequences, got {raw!r}"
        )
    turns = []
    for index, turn in enumerate(raw):
        if isinstance(turn, (str, bytes)) or not isinstance(turn, (list, tuple)):
            raise ValueError(f"turn_constraints[{index}] must be a sequence of constraints, got {turn!r}")
        constraints = []
        for position, constraint in enumerate(turn):
            if not isinstance(constraint, Mapping):
                raise ValueError(f"turn_constraints[{index}][{position}] must be a mapping, got {constraint!r}")
            instruction_id = constraint.get("instruction_id")
            kwargs = constraint.get("kwargs")
            if not isinstance(instruction_id, str) or not instruction_id:
                raise ValueError(f"turn_constraints[{index}][{position}] must name a nonempty instruction_id")
            if not isinstance(kwargs, Mapping):
                raise ValueError(f"turn_constraints[{index}][{position}].kwargs must be a mapping, got {kwargs!r}")
            constraints.append({"instruction_id": instruction_id, "kwargs": dict(kwargs)})
        turns.append(tuple(constraints))
    return tuple(turns)


def _turn_prompts(metadata: Mapping[str, Any], num_turns: int) -> tuple[str | None, ...]:
    raw = metadata.get("turn_prompts")
    if raw is None:
        return (None,) * num_turns
    if isinstance(raw, (str, bytes)) or not isinstance(raw, (list, tuple)) or len(raw) != num_turns:
        raise ValueError(f"sample metadata.turn_prompts must be a sequence of {num_turns} prompt strings, got {raw!r}")
    prompts = []
    for index, prompt in enumerate(raw):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"turn_prompts[{index}] must be a nonempty string, got {prompt!r}")
        prompts.append(prompt)
    return tuple(prompts)


def _json_safe(value: Any, *, context: str) -> Any:
    try:
        return json.loads(json.dumps(value))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context} must be JSON-serializable evidence: {exc}") from exc


def _score_rollout(
    sample: Any,
    rollout: Rollout,
    turn_constraints: tuple[tuple[Mapping[str, Any], ...], ...],
    turn_prompts: tuple[str | None, ...],
) -> RubricOutput:
    if len(rollout.turns) > len(turn_constraints):
        raise ValueError(
            f"rollout {rollout.sample_id!r} has {len(rollout.turns)} turns but the sample "
            f"defines only {len(turn_constraints)} constraint turns"
        )
    metadata = getattr(sample, "metadata", {}) or {}
    turn_reports = []
    missing_turns = []
    total = 0
    passed_total = 0
    for index, constraints in enumerate(turn_constraints):
        if not constraints:
            raise ValueError(
                f"turn {index} of rollout {rollout.sample_id!r} has no constraints; refusing to score a vacuous turn"
            )
        total += len(constraints)
        if index >= len(rollout.turns):
            # The rollout stopped (timeout, truncation, parse failure) before
            # this turn: every constraint instance of an unattempted turn
            # counts as failed — a partial rollout can never score full marks.
            missing_turns.append(index)
            turn_reports.append(
                {
                    "turn_index": index,
                    "missing": True,
                    "num_constraints": len(constraints),
                    "num_passed": 0,
                    "pass_fraction": 0.0,
                    "strict_pass": False,
                    "instructions": [
                        {
                            "instruction_id": constraint["instruction_id"],
                            "kwargs": _json_safe(constraint["kwargs"], context="instruction kwargs"),
                            "passed": False,
                        }
                        for constraint in constraints
                    ],
                }
            )
            continue
        turn = rollout.turns[index]
        message = turn.completion.message
        response = message.get("content") if isinstance(message, Mapping) else None
        if not isinstance(response, str):
            raise ValueError(
                f"rollout {rollout.sample_id!r} turn {index} completion message must carry "
                f"a string content, got {response!r}"
            )
        prompt = turn_prompts[index]
        instructions = []
        passed = 0
        for constraint in constraints:
            ok = check_instruction(
                constraint["instruction_id"],
                constraint["kwargs"],
                response,
                prompt=prompt,
            )
            passed += int(ok)
            instructions.append(
                {
                    "instruction_id": constraint["instruction_id"],
                    "kwargs": _json_safe(constraint["kwargs"], context="instruction kwargs"),
                    "passed": bool(ok),
                }
            )
        passed_total += passed
        turn_reports.append(
            {
                "turn_index": index,
                "missing": False,
                "num_constraints": len(constraints),
                "num_passed": passed,
                "pass_fraction": passed / len(constraints),
                "strict_pass": passed == len(constraints),
                "instructions": instructions,
            }
        )
    if total == 0:
        raise ValueError(f"rollout {rollout.sample_id!r} has no constraint instances to score")
    reward = passed_total / total
    if not math.isfinite(reward):
        raise ValueError(f"computed reward must be finite, got {reward!r}")
    strict_turn_average = sum(report["pass_fraction"] for report in turn_reports) / len(turn_reports)
    breakdown = {
        "verifier_version": VERIFIER_VERSION,
        "source_dataset": metadata.get("source_dataset"),
        "source_index": metadata.get("source_index"),
        "task_id": metadata.get("task_id"),
        "num_turns": len(turn_constraints),
        "num_turns_attempted": len(rollout.turns),
        "missing_turns": missing_turns,
        "num_constraints": total,
        "num_passed": passed_total,
        "turns": turn_reports,
        "strict_turn_average": strict_turn_average,
        "strict_all": 1.0 if passed_total == total else 0.0,
    }
    return RubricOutput(reward=reward, breakdown=breakdown)


def if_turn_rewards(sample: Any, rollouts: Sequence[Rollout]) -> tuple[RubricOutput | None, ...]:
    """Score one sibling group with cumulative per-turn constraint checks.

    Returns one ordered output per rollout: a :class:`RubricOutput` for every
    scoreable sibling (trainable status and at least one turn) and ``None``
    for the rest, matching the group-rubric contract of
    :class:`~titaninfra.rl.rubrics.composed.GroupRewardFn`.
    """
    metadata = getattr(sample, "metadata", {}) or {}
    if not isinstance(metadata, Mapping):
        raise ValueError(f"sample metadata must be a mapping, got {type(metadata).__name__}")
    turn_constraints = _turn_constraints(metadata)
    turn_prompts = _turn_prompts(metadata, len(turn_constraints))
    results = []
    for rollout in tuple(rollouts):
        if not is_scoreable(rollout):
            results.append(None)
            continue
        results.append(_score_rollout(sample, rollout, turn_constraints, turn_prompts))
    return tuple(results)


__all__ = ["VERIFIER_VERSION", "if_turn_rewards"]
