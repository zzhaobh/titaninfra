"""Offline source and admission audit over complete, previously validated Lance draws.

Call source_acceptance(read_rollout_lance(attempt), source_by_sample=manifest,
requested_shares=shares, metrics=events) with the matching ordered rl_step events.
The audit never reads prompt text or infers a source from a task ID or a reward.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from itertools import chain
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from titaninfra.rl.diagnostics.lance_records import LanceDraw
    from titaninfra.rl.types import Rollout

_UNMAPPED = "<unmapped>"


def _ratio(n: int, d: int) -> float | None:
    return n / d if d else None


def _length(n: int) -> str:
    if not n:
        return "unknown"
    for edge in (128, 512, 2048):
        if n <= edge:
            return f"up_to_{edge}"
    return "over_2048"


@dataclass
class _Counts:
    groups: int = 0
    eligible_groups: int = 0
    committed_groups: int = 0
    attempts: int = 0
    truncated: int = 0
    generated: int = 0
    cut_tokens: int = 0
    committed: int = 0
    effective: int = 0
    scored: int = 0
    reward: float = 0.0
    buckets: dict = field(default_factory=lambda: defaultdict(Counter))

    def observe(self, rollout: Rollout, tokens: int | None, age: str) -> None:
        generated = sum(len(t.completion.token_ids) for t in rollout.turns)
        self.attempts += 1
        self.generated += generated
        if rollout.is_truncated:
            if tokens is not None:
                raise ValueError("Truncated trajectory in a training slot")
            self.truncated += 1
            self.cut_tokens += generated
            return
        if rollout.reward is not None:
            self.scored += 1
            self.reward += rollout.reward.reward
        self.committed += tokens is not None
        self.effective += tokens or 0
        prompt = len(rollout.turns[0].prompt_token_ids) if rollout.turns else 0
        for key, value in (
            ("prompt_tokens", _length(prompt)),
            ("response_tokens", _length(generated)),
            ("policy_age", age),
        ):
            bucket = self.buckets[key, value]
            bucket["eligible"] += 1
            bucket["committed"] += tokens is not None
            bucket["effective_tokens"] += tokens or 0

    def report(self, total: _Counts, requested: float | None) -> dict:
        eligible = self.attempts - self.truncated
        cohorts = {k: {} for k in ("prompt_tokens", "response_tokens", "policy_age")}
        for (axis, label), counts in sorted(self.buckets.items()):
            cohorts[axis][label] = {
                **counts,
                "commit_rate": _ratio(counts["committed"], counts["eligible"]),
                "eligible_share": _ratio(counts["eligible"], eligible),
                "committed_share": _ratio(counts["committed"], self.committed),
            }
        return {
            "requested_prompt_share": requested,
            "attempted_groups": self.groups,
            "attempted_group_share": _ratio(self.groups, total.groups),
            "eligible_groups": self.eligible_groups,
            "eligible_group_share": _ratio(self.eligible_groups, total.eligible_groups),
            "committed_groups": self.committed_groups,
            "committed_group_share": _ratio(self.committed_groups, total.committed_groups),
            "attempted_trajectories": self.attempts,
            "truncated_trajectories": self.truncated,
            "truncation_rate": _ratio(self.truncated, self.attempts),
            "eligible_trajectories": eligible,
            "scored_trajectories": self.scored,
            "reward_mean": self.reward / self.scored if self.scored else None,
            "committed_trajectories": self.committed,
            "committed_trajectory_share": _ratio(self.committed, total.committed),
            "generated_tokens": self.generated,
            "truncated_generated_tokens": self.cut_tokens,
            "generated_token_share": _ratio(self.generated, total.generated),
            "effective_tokens": self.effective,
            "effective_token_share": _ratio(self.effective, total.effective),
            "cohorts": cohorts,
        }


def _committed_slots(draw: LanceDraw) -> dict[tuple[str, int], int]:
    if not draw.optimizer_updated:
        return {}
    if not draw.committed or not draw.admitted or draw.committed_version < 1:
        raise ValueError("Update lacks committed admission evidence")
    from titaninfra.rl.services.policy_age import sample_loss_tokens

    groups = {g.group_id: g for g in draw.groups}
    for g in draw.admitted:
        raw = groups.get(g.group_id)
        if raw is None or g.sample_id != raw.sample_id or g.rollouts != raw.rollouts:
            raise ValueError("Admitted group differs from the attempted group")
    slots = {key: sample_loss_tokens(sample) for key, sample in draw.samples_by_slot().items()}
    tokens = sum(slots.values())
    if not tokens or len(slots) != sum(len(g.candidate_indices) for g in draw.admitted):
        raise ValueError("Invalid committed training slots")
    if draw.columns is not None and (
        sum(c["tokens"] for c in draw.columns) != tokens or any(c["global_tokens"] != tokens for c in draw.columns)
    ):
        raise ValueError("Packed column denominator mismatch")
    return slots


def _matches_all_ranks(value, expected) -> bool:
    values = value if isinstance(value, list) else [value]
    return bool(values) and all(type(x) is type(expected) and x == expected for x in values)


def _check_event(draw: LanceDraw, event: Mapping, slots: dict, by_age: Counter) -> None:
    if (
        event["event"] != "rl_step"
        or event["rl/step_serial"] != draw.step - 1
        or event["optimizer_updated"] is not draw.optimizer_updated
        or (event["state"] == "committed") != draw.committed
        or event["committed_version"] != draw.committed_version
        or (draw.identity and any(draw.identity[k] != event[k] for k in ("run_id", "attempt")))
    ):
        raise ValueError("Metrics and draw identities disagree")
    summary = event.get("rollout_metrics") or {}
    if "groups" in summary and summary["groups"] != [
        {"group_id": g.group_id, "sample_id": g.sample_id, "num_rollouts": len(g.rollouts)} for g in draw.groups
    ]:
        raise ValueError("Metrics and attempted prompts disagree")
    if summary:
        attempts = [r for g in draw.groups for r in g.rollouts]
        cut = sum(r.is_truncated for r in attempts)
        expected = {
            "num_groups": len(draw.groups),
            "num_rollouts": len(attempts),
            "eligible_groups": sum(any(not r.is_truncated for r in g.rollouts) for g in draw.groups),
            "eligible_rollouts": len(attempts) - cut,
            "generated_tokens": sum(len(t.completion.token_ids) for r in attempts for t in r.turns),
        }
        if (
            any(summary.get(k, v) != v for k, v in expected.items())
            or summary.get("truncated", {}).get("count", cut) != cut
        ):
            raise ValueError("Rollout denominator mismatch")
    if draw.committed and event["admission"]["accepted"] != len(slots):
        raise ValueError("Committed trajectory count mismatch")
    if not draw.optimizer_updated:
        return
    train = event.get("training_metrics") or {}
    checks = {"batch/num_loss_tokens": sum(slots.values()), "batch/loss_tokens_by_policy_age": dict(by_age)}
    for key, expected in checks.items():
        if key not in train:
            continue
        value = train[key]
        if (draw.columns and isinstance(value, list) and len(value) != len(draw.columns)) or not _matches_all_ranks(
            value, expected
        ):
            raise ValueError(f"Training denominator mismatch for {key}")


def source_acceptance(
    draws: Iterable[LanceDraw],
    *,
    source_by_sample: Mapping[str, str],
    requested_shares: Mapping[str, float] | None = None,
    metrics: Iterable[Mapping] | None = None,
) -> dict:
    """Compare exact sample-ID assignments to accepted training work.

    Like rollout_metrics, eligible means retained after whole-trajectory cutoff.
    A group is eligible with at least one such sibling. Only actual candidate
    slots of a committed update count as committed. Effective counts replay
    shifted training masks and are checked against available global receipts.

    Per-source cohorts partition eligible trajectories by first prompt,
    sum of response lengths, or consumption age on an actual optimizer step.
    Each cohort reports its committed / eligible rate and shares within its
    source. Unobserved groups have no trajectory records or attributable cost.
    Step seconds cover whole draws, including empty work, never divided by source.
    """
    shares = requested_shares or {}
    if any(type(k) is not str or not k.strip() or k == _UNMAPPED for k in chain(shares, source_by_sample.values())):
        raise ValueError("Invalid or reserved source label")
    if requested_shares is not None and (
        any(type(v) not in (int, float) or not 0 <= v <= 1 for v in shares.values())
        or not math.isclose(math.fsum(shares.values()), 1.0)
    ):
        raise ValueError("Requested prompt shares must be nonnegative and sum to one")
    sources = defaultdict(_Counts, {name: _Counts() for name in shares})
    total = _Counts()
    unmapped = set()
    seen = updates = checked = unobserved = previous_step = 0
    seconds = []
    pairs = zip(draws, metrics, strict=True) if metrics is not None else ((d, None) for d in draws)
    for draw, event in pairs:
        if (
            draw.step <= previous_step
            or draw.drawn_groups < len(draw.groups)
            or len({g.group_id for g in draw.groups}) != len(draw.groups)
        ):
            raise ValueError("Duplicate draw or invalid attempted group count")
        previous_step = draw.step
        seen += 1
        updates += draw.optimizer_updated
        missing = draw.drawn_groups - len(draw.groups)
        if missing:
            sources[_UNMAPPED].groups += missing
            total.groups += missing
            unobserved += missing
        slots = _committed_slots(draw)
        by_age = Counter()
        for group in draw.groups:
            name = source_by_sample.get(group.sample_id, _UNMAPPED)
            if name == _UNMAPPED:
                unmapped.add(group.sample_id)
            source = sources[name]
            retained = any(not r.is_truncated for r in group.rollouts)
            committed = any((group.group_id, i) in slots for i in group.candidate_indices)
            for counts in (source, total):
                counts.groups += 1
                counts.eligible_groups += retained
                counts.committed_groups += committed
            for i, r in enumerate(group.rollouts):
                if r.sample_id != group.sample_id:
                    raise ValueError("Rollout and group sample identities disagree")
                tokens = slots.get((group.group_id, i))
                age = "unknown"
                if draw.optimizer_updated and r.turns and not r.is_truncated:
                    delta = draw.committed_version - 1 - r.policy_version
                    if delta < 0:
                        raise ValueError("Rollout policy newer than trainer")
                    if tokens:
                        by_age[str(delta)] += tokens
                    if all(t.completion.policy_version == r.policy_version for t in r.turns):
                        age = str(delta)
                source.observe(r, tokens, age)
                total.observe(r, tokens, age)
        if metrics is not None:
            _check_event(draw, event, slots, by_age)
            duration = (event.get("phase_seconds") or {}).get("total_step")
            if duration is not None:
                if type(duration) not in (int, float) or not math.isfinite(duration) or duration < 0:
                    raise ValueError("Invalid step duration")
                seconds.append(duration)
        if draw.optimizer_updated and (
            draw.columns or (event is not None and "batch/num_loss_tokens" in (event.get("training_metrics") or {}))
        ):
            checked += 1
    return {
        "draws": seen,
        "updates": updates,
        "denominator_checked_updates": checked,
        "unobserved_groups": unobserved,
        "unmapped_sample_count": len(unmapped),
        "step_seconds": math.fsum(seconds) if seen and len(seconds) == seen else None,
        "total": total.report(total, None),
        "sources": {name: counts.report(total, shares.get(name)) for name, counts in sorted(sources.items())},
    }
