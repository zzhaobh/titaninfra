"""Offline RL attention evidence. No hooks are installed in either worker.

Read the original, independently checked Mini prefix and width probes. For
score comparisons use the admitted Lance draw and the corresponding unpadded
trainer traces, keeping the optimizer and publication checks independent.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from titaninfra.diagnostics.score_drift import score_drift

if TYPE_CHECKING:
    from titaninfra.config import RLConfig
    from titaninfra.config._rl_numerics import ResolvedNumerics
    from titaninfra.rl.diagnostics.lance_records import LanceDraw
    from titaninfra.rl.types import Rollout


def attention_calls(
    settings: ResolvedNumerics,
    *,
    trainer_frames: Iterable[Mapping[str, Any]] = (),
    prefix_workers: Iterable[Mapping[str, Any]] = (),
) -> dict[str, dict[str, int] | None]:
    """Count captured calls only. None means no implementation observed.

    Width frames probe the first layer-zero visit. A prefix worker captures
    the target position on successive local and full attention visits. Neither
    a split plan nor a draft acceptance counter observes a verification kernel.
    """
    calls: dict[str, Counter[str]] = {phase: Counter() for phase in settings.attention.pending}
    for frame in trainer_frames:
        stages = frame.get("attention_stages")
        if not stages:
            continue
        names = [key for key, value in stages if value is not None]
        if frame["width"] == 1:
            if "flex.output" in names or "flex.lse" in names:
                raise ValueError("Unexpected Mini singleton Flex call")
            continue
        if not {"flex.relative_query", "flex.output", "flex.lse", "attention.output"} <= set(names):
            raise ValueError("Incomplete Mini trainer attention trace")
        calls["trainer"]["flex"] += 1

    for worker in prefix_workers:
        visits = worker.get("attention", ())
        if not visits or not any("executed_branch" in visit for visit in visits):
            continue
        positions = [step["positions"] for step in worker["positions"]]
        if not positions or not all(positions):
            raise ValueError("Missing Mini prefix positions")
        q = len(positions[-1])
        kv = sum(map(len, positions))
        if q == 0 or [i for step in positions for i in step] != list(range(kv)):
            raise ValueError("Noncontiguous Mini prefix positions")
        if q == kv:
            phase = "prefill"
        elif q == 1:
            phase = "cached_decode"
        else:
            raise ValueError("Chunked prefill or speculative verification needs an independent probe")
        for visit in visits:
            branch = visit.get("executed_branch")
            if visit["query_lens"] != [q] or visit["kv_lens"] != [kv]:
                raise ValueError("Mini query or KV extent changed")
            decode = branch == "decode"
            if (
                branch not in ("decode", "prefill")
                or (visit["decode_tokens"], visit["prefill_tokens"]) != ((q, 0) if decode else (0, q))
                or type(visit["executed_splits"]) is not int
                or visit["executed_splits"] < 1
                or visit["executed_splits"] != (visit["decode_splits"] if decode else 1)
                or (settings.attention.inkling2_single_decode_split and visit["executed_splits"] != 1)
                or type(visit["local"]) is not bool
            ):
                raise ValueError("Incomplete or contradictory Mini attention branch evidence")
            kind = "local" if visit["local"] else "full"
            calls[phase][f"{kind}.{branch}"] += 1
    if any(calls.values()) and settings.model_name != "inkling2_loop/Mini":
        raise ValueError("Mini probes cannot establish another model's attention implementation")
    return {name: dict(hits) if hits else None for name, hits in calls.items()}


@dataclass(frozen=True, slots=True)
class PolicyEvidence:
    """Independent weight, sampling support and ordered transformed image evidence."""

    version: int
    weights_sha256: str
    support_sha256: str
    temperature: float
    pixels_sha256: str | None = None

    def __post_init__(self) -> None:
        if (
            type(self.version) is not int
            or self.version < 0
            or type(self.temperature) not in (float, int)
            or not math.isfinite(self.temperature)
            or self.temperature <= 0
        ):
            raise ValueError("Invalid RL version or temperature")
        pins = (self.weights_sha256, self.support_sha256)
        if self.pixels_sha256 is not None:
            pins = (*pins, self.pixels_sha256)
        for pin in pins:
            if not isinstance(pin, str) or not re.fullmatch("[0-9a-f]{64}", pin):
                raise ValueError("Invalid policy evidence SHA-256")


def verify_fresh_request(
    rollout: Rollout, *, expected: PolicyEvidence, observed: PolicyEvidence, previous_requests: set[str]
) -> None:
    """After publish, restart or rollback, bind a fresh request to the verified live receiver."""
    if expected != observed or rollout.policy_version != expected.version:
        raise ValueError("Request policy, weights or sampling evidence changed")
    if rollout.is_truncated or not rollout.status.is_trainable or not rollout.turns:
        raise ValueError("Expected a complete trajectory")
    seen = set()
    for turn in rollout.turns:
        if turn.images and observed.pixels_sha256 is None:
            raise ValueError("Missing transformed image evidence")
        completion = turn.completion
        if (
            completion.policy_version != expected.version
            or completion.provenance != "behavior"
            or completion.num_behavior_calls not in (None, 1)
            or any(key != completion.request_id for key in completion.behavior_request_ids or ())
            or not all(map(math.isfinite, completion.behavior_logprobs))
        ):
            raise ValueError("Expected finite, fresh behavior actions")
        if completion.request_id in previous_requests or completion.request_id in seen:
            raise ValueError("Reused request ID")
        seen.add(completion.request_id)


def fixed_action_drift(
    config: RLConfig,
    draw: LanceDraw,
    replay: Mapping[tuple[str, int], Mapping[str, Any]],
    *,
    behavior: PolicyEvidence,
    trainer: PolicyEvidence,
    expected_tokens: int,
) -> dict:
    """Pool a same-policy GRPO update in original document order across all ranks.

    Key each trainer trace by (group_id, sibling). Slice the packed batch to
    the unpadded document. Scores are in active action order. Supply the real
    global loss count. Only compare target scores, never draft proposals.
    This does not verify the gradient, optimizer state or parameter update.
    """
    import numpy as np

    if (
        config.algorithm.name != "grpo"
        or config.algorithm.loss_reduction != "token_mean"
        or config.algorithm.tis is not None
    ):
        raise ValueError("Expected token GRPO without importance correction")
    if behavior != trainer or behavior.temperature != config.rollout.temperature:
        raise ValueError("Different policy, weights, sampling support or temperature")
    if not draw.committed or not draw.optimizer_updated or draw.committed_version != behavior.version + 1:
        raise ValueError("Expected a committed update from the behavior version")
    samples = draw.samples_by_slot()
    if samples.keys() != replay.keys():
        raise ValueError("Replay slots differ from admitted trajectories")
    groups = {group.group_id: group for group in draw.admitted or ()}
    deltas, advantages = [], []
    requests: set[str] = set()
    for key, sample in samples.items():
        rollout = groups[key[0]].rollouts[key[1]]
        verify_fresh_request(rollout, expected=behavior, observed=trainer, previous_requests=requests)
        row = replay[key]
        ids = tuple(turn.completion.request_id for turn in rollout.turns)
        if tuple(row["request_ids"]) != ids:
            raise ValueError("Replay request order changed")
        requests.update(ids)
        mask = sample.loss_mask[1:]
        exact = {
            "input_ids": sample.token_ids[:-1],
            "labels": sample.token_ids[1:],
            "positions": np.arange(len(mask)),
            "padding_mask": np.zeros_like(mask),
            "loss_mask": mask,
            "action_indices": np.flatnonzero(mask),
            "advantages": sample.advantage[1:],
            "behavior_logprobs": sample.logprobs[1:][mask],
        }
        for name, expected in exact.items():
            if not np.array_equal(expected, row[name]):
                raise ValueError(f"Fixed action {name} changed")
        if any(np.asarray(row[name]).dtype != np.bool_ for name in ("padding_mask", "loss_mask")):
            raise ValueError("Expected boolean masks")
        temperatures = np.asarray(row["temperature"], dtype=np.float32)
        if temperatures.shape != mask.shape or not np.all(temperatures[mask] == np.float32(behavior.temperature)):
            raise ValueError("Changed packed action temperature")
        if row.get("old_logprobs") is not None:
            raise ValueError("Separate old-policy clipping needs its own denominator")
        weights = getattr(sample, "loss_weight", None)
        if weights is not None and not np.array_equal(weights[1:], row.get("loss_weight")):
            raise ValueError("Replay supervision weights changed")
        if tuple(row.get("image_sha256", ())) != tuple(image.hash_value for image in sample.images):
            raise ValueError("Replay image ownership changed")
        routes = getattr(sample, "routed_experts", None)
        if (routes is not None) != config.algorithm.expert_replay.enabled or not np.array_equal(
            routes, row.get("routed_experts")
        ):
            raise ValueError("Ordered replay routes changed")
        current = np.asarray(row["current_logprobs"], dtype=np.float64)
        if current.shape != exact["behavior_logprobs"].shape or not np.isfinite(current).all():
            raise ValueError("Invalid active target scores")
        deltas.extend((current - exact["behavior_logprobs"]).tolist())
        advantages.extend(exact["advantages"][mask].tolist())
    if type(expected_tokens) is not int or not deltas or len(deltas) != expected_tokens:
        raise ValueError("Invalid global active action count")
    epsilon = config.algorithm.clip_epsilon
    lower, upper = 1 - epsilon, 1 + epsilon
    report = score_drift(deltas)
    try:
        ratios = [math.exp(delta) for delta in deltas]
    except OverflowError as error:
        raise ValueError("Nonfinite action ratio") from error
    if not all(map(math.isfinite, advantages)) or not all(0 < x < math.inf for x in ratios):
        raise ValueError("Invalid action ratio or advantage")
    peak = max(ratios)
    scaled = [value / peak for value in ratios]
    report.update(
        ratio_min=min(ratios),
        ratio_max=peak,
        k3=math.fsum((math.expm1(delta) - delta) / expected_tokens for delta in deltas),
        ess_fraction=math.fsum(scaled) ** 2 / (expected_tokens * math.fsum(r * r for r in scaled)),
        ratio_clipped_fraction=sum(abs(r - min(upper, max(lower, r))) > 1e-6 for r in ratios) / expected_tokens,
        binding_clips=sum(
            (a > 0 and r > upper) or (a < 0 and r < lower) for r, a in zip(ratios, advantages, strict=True)
        ),
    )
    return report
