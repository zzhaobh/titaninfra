from collections import Counter
from dataclasses import replace
from functools import lru_cache

from titaninfra.data.sft.types import SegKind, TokenClass
from titaninfra.rl.types import TokenProvenance

# Block IDs are stored in packed uint8 arrays. Append new categories to
# preserve the IDs of previously defined token kinds.
KINDS = ("unclassified", "text", "thinking", "tool_use", "stop", "action")
_TAGS = {
    SegKind.CONTENT: "text",
    SegKind.ACTION: "action",
    SegKind.THINKING: "thinking",
    SegKind.TOOL_CALL: "tool_use",
    SegKind.STOP_MARKER: "stop",
}


@lru_cache(maxsize=8)
def _inkling_markers(renderer):
    from titaninfra.data.sft.encoders.inkling2_loop import _ROLE
    from titaninfra.data.templates.definition import _INKLING2
    from titaninfra.recipes.action.protocol import PROTOCOLS, action_enabled, check_action_tokens

    tokenizer = renderer._tokenizer
    thinking, end = _INKLING2.thought_words
    text = _INKLING2.assistant_role.prefix.removeprefix(_ROLE["assistant"])
    names = (*_ROLE.values(), thinking, end, text, _INKLING2.eos_token)
    added = tokenizer.get_added_vocab()
    decoder = tokenizer.added_tokens_decoder
    ids = {}
    for name in names:
        token = added.get(name)
        if (
            type(token) is not int
            or not decoder[token].special
            or list(tokenizer.encode(name, add_special_tokens=False)) != [token]
        ):
            return None
        ids[name] = token
    eos = ids[_INKLING2.eos_token]
    if len(set(ids.values())) != len(names) or tuple(renderer.stop_token_ids) != (eos,):
        return None
    action = None
    if action_enabled(tokenizer):
        check_action_tokens(tokenizer, renderer.family)
        action = added[PROTOCOLS[renderer.family].opening]
        if action in ids.values():
            return None
    return (
        ids[_ROLE["assistant"]],
        ids[thinking],
        ids[end],
        ids[text],
        eos,
        action,
        frozenset(ids.values()) | frozenset(token for token, entry in decoder.items() if entry.special),
    )


def _inkling_turn(completion, markers):
    """Count assistant frames within one original sampled turn.

    A native end-message token closes a frame. EOS ends the turn and
    cannot replace a missing frame boundary. A final visible turn has a
    complete text or action frame as its last nonempty frame.
    """
    model, thinking, end, text, eos, action, special = markers
    ids = completion.token_ids
    tally = Counter(observed_turns=1)
    start = 0
    followed_thinking = False
    last_visible = False
    for index, value in enumerate(ids):
        if value not in (end, eos) and index != len(ids) - 1:
            continue
        frame_end = index + int(value not in (end, eos))
        if start < frame_end:
            tag = ids[start + 1] if ids[start] == model and frame_end - start >= 2 else None
            closed = value == end
            if tag in (thinking, text) or action is not None and tag == action:
                payload = ids[start + 2 : frame_end]
                # A fresh protocol header inside a frame cannot supply its
                # predecessor's missing end marker.
                closed = closed and not any(token in (model, thinking, text, action) for token in payload)
                if tag == thinking:
                    tally["opened_frames"] += 1
                    tally["closed_frames" if closed else "unclosed_frames"] += 1
                    if closed and action is not None:
                        tally["action_eligible_closed_frames"] += 1
                    followed_thinking = closed
                    last_visible = False
                else:
                    last_visible = closed and (
                        bool(payload) and all(token not in special for token in payload)
                        if tag == action
                        else any(token not in special for token in payload)
                    )
                    if last_visible and followed_thinking:
                        tally["followed_by_action_frames" if tag == action else "followed_by_text_frames"] += 1
                    followed_thinking = False
            else:
                followed_thinking = last_visible = False
        start = index + 1
        if value == eos:
            if start == len(ids) and completion.finish_reason == "stop" and completion.stop_reason in (None, eos):
                tally["eos_turns"] += 1
            else:
                last_visible = False
            break
    tally["thinking_turns"] = int(tally["opened_frames"] > 0)
    tally["final_visible_turns"] = int(last_visible)
    return tally


def _inkling_counts(rollout, renderer):
    if getattr(renderer, "family", None) != "inkling2_loop":
        return None
    try:
        markers = _inkling_markers(renderer)
    except (AttributeError, KeyError, TypeError, ValueError, NotImplementedError):
        return None
    if markers is None:
        return None
    counts = Counter()
    for turn in rollout.turns:
        c = turn.completion
        if c.provenance is TokenProvenance.BEHAVIOR:
            counts.update(_inkling_turn(c, markers))
    return tuple(sorted(counts.items())) if counts else None


def classify(rollout, renderer):
    inkling_counts = _inkling_counts(rollout, renderer)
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
    return replace(rollout, turns=tuple(turns), block_observed=True, inkling2_thinking_counts=inkling_counts)


def rollout_counts(groups):
    counts = Counter()
    thinking = Counter()
    observed = tasks = wins = 0
    enabled = False
    for group in groups:
        for r in group.rollouts:
            if not r.block_observed and r.tool_events is None:
                continue
            enabled = True
            inkling_counts = getattr(r, "inkling2_thinking_counts", None)
            if inkling_counts is not None:
                thinking.update(dict(inkling_counts))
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
    if thinking["observed_turns"]:
        for key in (
            "observed_turns",
            "thinking_turns",
            "opened_frames",
            "closed_frames",
            "unclosed_frames",
            "followed_by_text_frames",
            "followed_by_action_frames",
            "final_visible_turns",
            "eos_turns",
        ):
            m[f"thinking/{key}"] = thinking[key]
        for key, numerator, denominator in (
            ("opening_rate", "thinking_turns", "observed_turns"),
            ("closure_rate", "closed_frames", "opened_frames"),
            ("unclosed_rate", "unclosed_frames", "opened_frames"),
            ("followed_by_text_rate", "followed_by_text_frames", "closed_frames"),
            ("followed_by_action_rate", "followed_by_action_frames", "action_eligible_closed_frames"),
            ("final_visible_rate", "final_visible_turns", "observed_turns"),
            ("eos_rate", "eos_turns", "observed_turns"),
        ):
            if thinking[denominator]:
                m[f"thinking/{key}"] = thinking[numerator] / thinking[denominator]
        if thinking["action_eligible_closed_frames"]:
            m["thinking/action_eligible_closed_frames"] = thinking["action_eligible_closed_frames"]
    return {"block_metrics": m}


def policy_counts(groups, *, include_action=False):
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
    return {
        "rl_block_tokens/" + k: v
        for k, v in zip(KINDS, counts.tolist(), strict=True)
        if k != "action" or include_action or v > 0
    }
