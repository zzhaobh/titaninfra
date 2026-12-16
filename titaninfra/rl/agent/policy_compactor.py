"""Current-policy summaries of complete, oldest-first interactions."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from titaninfra.data.schema import HistoryPolicy
from titaninfra.data.sft.history import HistoryWindow
from titaninfra.rl.agent.compaction import compact
from titaninfra.rl.agent.config import CompactionConfig as BaseCompactionConfig
from titaninfra.rl.agent.trajectory import require_current_turn, validate_completion_versions

if TYPE_CHECKING:
    from titaninfra.rl.types import Completion

logger = logging.getLogger(__name__)


class PolicyCompactionConfig(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    enabled: bool = False
    max_summary_tokens: int = Field(default=128, gt=0)
    train_summary_tokens: bool = False
    summarizer_policy: Literal["current"] = "current"
    on_invalid_summary: Literal["drop_oldest", "fail"] = "drop_oldest"

    @model_validator(mode="after")
    def _validate_training(self) -> PolicyCompactionConfig:
        if self.train_summary_tokens and not self.enabled:
            raise ValueError("train_summary_tokens requires enabled policy compaction")
        return self


class CompactionConfig(BaseCompactionConfig):
    policy: PolicyCompactionConfig = PolicyCompactionConfig()


@dataclass(frozen=True, slots=True)
class PolicyCompactionReceipt:
    """Keep the complete behavior record, including the sampled stop and its logprob."""

    prompt_token_ids: tuple[int, ...]
    completion: Completion
    replaced_turn_span: tuple[int, int]
    summary_token_ids: tuple[int, ...]
    policy_version: int
    train_summary_tokens: bool
    max_summary_tokens: int

    def __post_init__(self):
        self.validate(self.policy_version)

    def validate(self, committed_version: int) -> None:
        c = self.completion
        require_current_turn(c, committed_version)
        validate_completion_versions(c, committed_version)
        if self.train_summary_tokens and not c.weight_version_spans:
            raise ValueError("trainable summaries require explicit weight_version_spans")
        if (type(self.policy_version) is not int or self.policy_version != committed_version
                or type(self.train_summary_tokens) is not bool or type(self.max_summary_tokens) is not int
                or c.routed_experts is not None):
            raise ValueError("invalid summary policy_version or configuration")
        if not self.prompt_token_ids or any(type(t) is not int or t < 0 for t in self.prompt_token_ids):
            raise ValueError("invalid summary prompt")
        start, end = self.replaced_turn_span
        if type(start) is not int or type(end) is not int or start != 0 or end <= start:
            raise ValueError("invalid replaced turn span")
        expected = c.token_ids[:-1] if c.finish_reason == "stop" else c.token_ids
        if (
            c.finish_reason not in ("stop", "length")
            or not self.summary_token_ids
            or expected != self.summary_token_ids
        ):
            raise ValueError("summary must be a nonempty stopped or token-capped completion")
        if len(self.summary_token_ids) > self.max_summary_tokens:
            raise ValueError("policy summary exceeds max_summary_tokens")


async def compact_with_policy(
    renderer, messages, starts, before, budget: CompactionConfig, *, previous: HistoryWindow | None,
    generate, request_id: str, policy_version: int, context_limit: int,
):
    """Retain the newest interaction and summarize once per boundary, including prior memory.

    Version/protocol mismatches always fail loudly. Policy output-quality
    failures (empty text or exceeding ``max_summary_tokens``) follow
    ``policy.on_invalid_summary``: ``"fail"`` raises, while ``"drop_oldest"``
    (default) logs a warning and prunes the oldest interactions without
    training a new summary.
    """
    if len(starts) < 2:
        return None
    window = HistoryWindow.resolve(messages, starts, HistoryPolicy(keep_last_n=1), family=renderer.family)
    old = messages[previous.end if previous else window.start:window.end]
    prior = previous.summary.text if previous and previous.summary else ""
    payload = json.dumps({"memory": prior, "interactions": [dict(m) for m in old]}, ensure_ascii=False)
    instruction = f"Summarize progress and unresolved tasks in at most {budget.policy.max_summary_tokens} tokens."
    prompt = renderer.render_prompt(({"role": "user", "content": f"{instruction}\n{payload}"},))
    if len(prompt) > context_limit:
        return None
    completion = await generate(
        request_id, prompt, max_tokens=budget.policy.max_summary_tokens,
        cache_salt=f"rl:{request_id}:v{policy_version}",
    )
    if (
        completion.request_id != request_id
        or completion.policy_version != policy_version
        or completion.finish_reason not in ("stop", "length")
    ):
        raise ValueError("summary request, policy_version or finish_reason mismatch")
    if budget.policy.train_summary_tokens and not completion.weight_version_spans:
        raise ValueError("trainable summaries require explicit weight_version_spans")
    summary_ids = completion.token_ids[:-1] if completion.finish_reason == "stop" else completion.token_ids
    parsed = renderer.parse_completion(completion.token_ids, completion.finish_reason)
    if parsed.content != renderer.detokenize(summary_ids):
        raise ValueError("summary text does not match sampled tokens")
    if not parsed.content.strip() or not summary_ids or len(summary_ids) > budget.policy.max_summary_tokens:
        if budget.policy.on_invalid_summary == "fail":
            raise ValueError("policy summary exceeds max_summary_tokens or is nonempty plain text required")
        logger.warning(
            "policy compaction summary rejected (tokens=%d, max=%d, finish=%s) for %s; falling back to %s",
            len(summary_ids), budget.policy.max_summary_tokens, completion.finish_reason, request_id,
            "carry_forward" if prior else "drop_oldest",
        )
        if not prior:
            return compact(renderer, messages, starts, before, budget.trigger_tokens, previous=previous)
        return compact(
            renderer, messages, starts, before, budget.trigger_tokens, previous=previous,
            summarize=lambda _: prior, carry_forward=True,
        )
    receipt = PolicyCompactionReceipt(
        prompt, completion, (0, len(starts) - 1), summary_ids, policy_version,
        budget.policy.train_summary_tokens, budget.policy.max_summary_tokens,
    )
    return compact(
        renderer, messages, starts, before, budget.trigger_tokens, previous=previous,
        summarize=lambda _: parsed.content, policy_receipt=receipt,
    )
