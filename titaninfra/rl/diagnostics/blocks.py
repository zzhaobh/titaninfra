from collections import Counter
from dataclasses import replace

from titaninfra.data.sft.types import SegKind, TokenClass

KINDS = ("unclassified", "text", "thinking", "tool_use", "stop")
_TAGS = {
    SegKind.CONTENT: "text",
    SegKind.THINKING: "thinking",
    SegKind.TOOL_CALL: "tool_use",
    SegKind.STOP_MARKER: "stop",
}


def classify(rollout, renderer):
    turns = []
    for t in rollout.turns:
        c = t.completion
        try:
            parsed = renderer.parse_completion(c.token_ids, c.finish_reason)
            spans = (
                renderer.supervision_spans(c.token_ids, parsed)
                if hasattr(renderer, "supervision_spans")
                else parsed.token_spans
            )
            cursor = 0
            labels = []
            for s in spans:
                if (
                    s.start != cursor
                    or s.role != "assistant"
                    or not s.is_generation
                    or s.token_class != TokenClass.DECODED
                ):
                    raise ValueError("unverified span")
                labels.append((s.start, s.end, _TAGS.get(s.kind, "unclassified")))
                cursor = s.end
            if cursor != len(c.token_ids):
                raise ValueError("partial coverage")
            turns.append(replace(t, block_spans=tuple(labels)))
        except (ValueError, AttributeError, NotImplementedError, TypeError, KeyError):
            turns.append(t)
    return replace(rollout, turns=tuple(turns), block_observed=True)


def rollout_counts(groups):
    counts = Counter()
    observed = tasks = wins = 0
    enabled = False
    for group in groups:
        for r in group.rollouts:
            if not r.block_observed and r.tool_events is None:
                continue
            enabled = True
            if r.tool_events is not None:
                observed += 1
                counts.update(r.tool_events)
            signal = (r.reward.breakdown or {}).get("task_success") if r.reward else None
            if type(signal) is bool:
                tasks += 1
                wins += signal
    if not enabled:
        return {}
    calls = counts["success"] + counts["failure"]
    attempts = calls + counts["schema"] + counts["parse"]
    m = {
        "tools/observed_rollouts": observed,
        "tools/executions": calls,
        "tools/attempts": attempts,
        "agent/scored_rollouts": tasks,
    }
    if observed:
        m["tools/calls_per_rollout"] = calls / observed
    for k, n, d in [
        ("execution_success", "success", calls),
        ("execution_failure", "failure", calls),
        ("parse_error", "parse", attempts),
        ("schema_error", "schema", attempts),
    ]:
        if d:
            m["tools/" + k + "_rate"] = counts[n] / d
    if tasks:
        m["agent/task_success_rate"] = wins / tasks
    return {"block_metrics": m}


def policy_counts(groups):
    import torch

    counts = torch.zeros(len(KINDS), dtype=torch.long)
    for group in groups:
        for mb in group:
            mask = mb.loss_mask & torch.isfinite(mb.generator_logprobs)
            ids = getattr(mb, "block_ids", None)
            if ids is None:
                counts[0] += mask.sum()
            else:
                counts += torch.bincount(ids[mask].long(), minlength=len(KINDS))
    return {"rl_block_tokens/" + k: v for k, v in zip(KINDS, counts.tolist(), strict=True)}
