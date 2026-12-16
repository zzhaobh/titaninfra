"""Unified gym message environments: RL-gym task dispatch and IF conversations.

The RL-gym half dispatches per-sample task kinds onto the existing local-tool
lifecycle; the instruction-following half owns only the message interaction
(single-turn terminal or follow-up turns carried in the sample metadata).
Both factories build one fresh environment per sibling; task state is never
shared. The same implementations run inline and behind the CPU
environment-actor session adapter.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from titaninfra.rl.environments.message import (
    EnvInit,
    EnvStep,
    LocalToolEnv,
    Message,
    MessageEnv,
)
from titaninfra.rl.gym.tools import calculator, make_search_tool
from titaninfra.rl.types import RolloutStatus, Sample


class _DirectAnswerEnv:
    def __init__(self) -> None:
        self._messages = ()
        self._closed = False

    async def init(self, env_input: Sample) -> EnvInit:
        if self._closed:
            raise ValueError("environment is closed")
        if self._messages:
            raise ValueError("environment is already initialized")
        self._messages = tuple(env_input.messages)
        return EnvInit(messages=self._messages)

    async def step(self, assistant_message: Mapping[str, Any]) -> EnvStep:
        if self._closed:
            raise ValueError("environment is closed")
        if not self._messages:
            raise ValueError("environment.init must run before step")
        return EnvStep(done=True, status=RolloutStatus.COMPLETED)

    async def close(self) -> None:
        self._closed = True


def make_image_qa_environment() -> MessageEnv:
    return _DirectAnswerEnv()


class RLGym:
    """One fresh message environment per sibling; task state is never shared."""

    def __init__(self) -> None:
        self._delegate: MessageEnv | None = None
        self._closed = False

    def _make_delegate(self, sample: Sample) -> MessageEnv:
        kind = sample.metadata.get("kind", sample.metadata.get("task_id"))
        if kind == "curriculum":
            from titaninfra.rl.gym.curriculum import InvoiceChain

            return InvoiceChain()
        if kind == "arithmetic":
            return LocalToolEnv("calculator", calculator)
        if kind == "search":
            corpus = sample.metadata.get("search_corpus")
            if not isinstance(corpus, (list, tuple)) or not corpus:
                raise ValueError(
                    "search sample must provide metadata['search_corpus'] as a nonempty "
                    "list of {'question', 'context'} documents"
                )
            corpus_samples = []
            for position, document in enumerate(corpus):
                if not isinstance(document, Mapping):
                    raise ValueError(f"search_corpus entry {position} must be a mapping with 'question' and 'context'")
                try:
                    question = document["question"]
                    context = document["context"]
                except KeyError as exc:
                    raise ValueError(f"search_corpus entry {position} is missing {exc.args[0]!r}") from exc
                if not isinstance(question, str) or not question.strip():
                    raise ValueError(f"search_corpus entry {position} must provide a nonempty 'question' string")
                if not isinstance(context, str) or not context.strip():
                    raise ValueError(f"search_corpus entry {position} must provide a nonempty 'context' string")
                corpus_samples.append(
                    Sample(
                        sample_id=f"{sample.sample_id}-corpus-{position}",
                        messages=({"role": "user", "content": question},),
                        metadata={"context": context},
                    )
                )
            return LocalToolEnv("search", make_search_tool(corpus_samples))
        if kind in {"word_sorting", "decimal_arithmetic", "leg_counting"}:
            return _DirectAnswerEnv()
        raise ValueError(f"unsupported rl_gym task kind {kind!r}")

    async def init(self, env_input: Sample) -> EnvInit:
        if self._closed:
            raise ValueError("environment is closed")
        if self._delegate is not None:
            raise ValueError("environment is already initialized")
        delegate = self._make_delegate(env_input)
        initialized = await delegate.init(env_input)
        self._delegate = delegate
        return initialized

    async def step(self, assistant_message: Mapping[str, Any]) -> EnvStep:
        if self._closed:
            raise ValueError("environment is closed")
        if self._delegate is None:
            raise ValueError("environment.init must run before step")
        return await self._delegate.step(assistant_message)

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._delegate is not None:
            await self._delegate.close()


def make_rl_gym_environment() -> RLGym:
    """Fresh ``RLGym`` per sibling rollout (trusted factory path)."""
    return RLGym()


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


def make_if_environment() -> IFMessageEnv:
    """Fresh ``IFMessageEnv`` per sibling rollout (trusted factory path)."""
    return IFMessageEnv()


__all__ = [
    "IFMessageEnv",
    "RLGym",
    "make_if_environment",
    "make_rl_gym_environment",
]
