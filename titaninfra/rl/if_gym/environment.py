"""Instruction-following MessageEnv: single-turn terminal or three-turn follow-ups.

The environment owns only the message interaction: ``init`` returns the
original sample messages and stores the follow-up user messages carried in
``metadata["followup_messages"]``; each nonterminal step appends exactly one
follow-up; the final assistant step returns ``done=True,
status=COMPLETED`` with no extra message. Double-init, step-before-init,
step-after-done and use-after-close fail loudly (they are wiring bugs, never
model-negative signals); ``close`` is idempotent. The same implementation
runs inline and behind the CPU environment-actor session adapter.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from titaninfra.rl.environments.message import EnvInit, EnvStep, Message
from titaninfra.rl.types import RolloutStatus, Sample


def _validated_followups(sample: Sample) -> tuple[Message, ...]:
    metadata = sample.metadata if isinstance(sample.metadata, Mapping) else {}
    raw = metadata.get("followup_messages", ())
    if raw is None:
        return ()
    if isinstance(raw, (str, bytes)) or not isinstance(raw, (list, tuple)):
        raise ValueError(f"metadata.followup_messages must be a sequence of user messages, got {raw!r}")
    followups = []
    for position, message in enumerate(raw):
        if not isinstance(message, Mapping):
            raise ValueError(f"followup_messages[{position}] must be a mapping, got {message!r}")
        if message.get("role") != "user":
            raise ValueError(f"followup_messages[{position}] must have role 'user', got {message.get('role')!r}")
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"followup_messages[{position}] must have nonempty string content")
        followups.append({"role": "user", "content": content})
    return tuple(followups)


class IFMessageEnv:
    """One instruction-following conversation; follow-ups come from the sample."""

    def __init__(self) -> None:
        self._closed = False
        self._initialized = False
        self._done = False
        self._followups: tuple[Message, ...] = ()
        self._next_followup = 0

    async def init(self, env_input: Sample) -> EnvInit:
        if self._closed:
            raise ValueError("environment is closed")
        if self._initialized:
            raise ValueError("environment is already initialized")
        followups = _validated_followups(env_input)
        self._followups = followups
        self._next_followup = 0
        self._initialized = True
        return EnvInit(messages=tuple(env_input.messages))

    async def step(self, assistant_message: Mapping[str, Any]) -> EnvStep:
        if self._closed:
            raise ValueError("environment is closed")
        if not self._initialized:
            raise ValueError("environment.init must run before step")
        if self._done:
            raise ValueError("environment is already done")
        if self._next_followup < len(self._followups):
            message = self._followups[self._next_followup]
            self._next_followup += 1
            return EnvStep(messages=(message,), done=False)
        self._done = True
        return EnvStep(done=True, status=RolloutStatus.COMPLETED)

    async def close(self) -> None:
        self._closed = True


def make_environment() -> IFMessageEnv:
    """Fresh ``IFMessageEnv`` per sibling rollout (trusted factory path)."""
    return IFMessageEnv()


__all__ = ["IFMessageEnv", "make_environment"]
