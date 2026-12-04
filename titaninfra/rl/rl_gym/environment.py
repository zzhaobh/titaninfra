"""Message-only task dispatch, reusing the existing local-tool lifecycle."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from titaninfra.rl.environments.message import (
    EnvInit,
    EnvStep,
    LocalToolEnv,
    MessageEnv,
)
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


class RLGym:
    """One fresh message environment per sibling; task state is never shared."""

    def __init__(self) -> None:
        self._delegate: MessageEnv | None = None
        self._closed = False

    def _make_delegate(self, sample: Sample) -> MessageEnv:
        kind = sample.metadata.get("kind", sample.metadata.get("task_id"))
        if kind == "arithmetic":
            from examples.rl.kimi_tool_math import calculator

            return LocalToolEnv("calculator", calculator)
        if kind == "search":
            from examples.rl.kimi_search_qa import make_search_tool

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


def make_environment() -> RLGym:
    return RLGym()


__all__ = ["RLGym", "make_environment"]
