"""Contract tests for the pure-domain bounded N-turn message environment.

Expected production interfaces (``titaninfra.rl.environments.message`` is new;
this file must stay RED until it lands):

* ``MessageRolloutConfig(BaseModel, frozen, extra="forbid")`` — the bounded
  turn budget: ``max_turns: int = Field(default=2, strict=True, ge=1, le=8)``
  (bool, float, string, zero, negative and above-8 values are validation
  errors), ``timeout_seconds: float | None = None`` and
  ``max_context_tokens: int | None = None``.
* ``EnvInit(messages: tuple[Mapping, ...])`` — the environment's view of the
  initial conversation. ``EnvStep(messages: tuple[Mapping, ...] = (),
  done: bool = False, status: RolloutStatus | None = None)``.
* ``MessageEnv`` protocol — ``async init(env_input) -> EnvInit`` (the runner
  passes the domain ``Sample``; ``EnvInit.messages`` mirrors its messages),
  ``async step(assistant_message) -> EnvStep`` (the assistant message
  mapping, i.e. ``Completion.message``) and ``async close()``.
* ``LocalToolEnv(tool_name, tool_fn, observation_prefix="Observation:")`` —
  the first assistant content must be strict JSON
  ``{"name": tool_name, "arguments": {...}}``. A legal call returns the tool
  result as a user-role observation (``f"{observation_prefix} {tool_result}"``)
  with ``done=False``; the second assistant message returns ``done=True``.
  Malformed JSON, a wrong tool name or non-mapping arguments return
  ``done=True, status=RolloutStatus.ERROR_PARSE``. A ``tool_fn`` exception
  propagates out of ``step`` — it is never converted into a model-negative
  reward. ``close()`` is idempotent.
* ``run_message_rollout(sample, *, environment, renderer, generate_ids_fn,
  reward_fn=None, request_id_prefix, policy_version, config,
  prompt_token_ids=None) -> Rollout``:

  - ``generate_ids_fn(request_id, token_ids)`` returns ``Completion``;
    request ids look like ``f"{request_id_prefix}-turn-{i}"`` (unique across
    the rollout and recorded on the completion). Each ``Turn`` keeps the very
    ``Completion`` object the backend returned; a stale ``policy_version``
    raises ``ValueError`` (fail loud, never silently scored).
  - Turn 1 uses the caller-provided ``prompt_token_ids`` verbatim when given.
    Every later turn must come from ``renderer.bridge(...,
    allow_full_render=False)``:
    ``BridgeAction.EXTEND`` generates, ``BridgeAction.REJECT`` stops with
    ``RolloutStatus.ERROR_PARSE`` keeping only the already generated turns.
  - ``finish_reason="length"`` stops before ``environment.step`` with
    ``RolloutStatus.TRUNCATED_MAX_LENGTH``. A later-turn prompt longer than
    ``config.max_context_tokens`` stops before that turn's generation with the
    NEW ``RolloutStatus.TRUNCATED_PROMPT_TOO_LONG`` enum (``is_trainable``
    False). A total-timeout yields ``ERROR_INFRA``; an external
    ``asyncio.CancelledError`` propagates unchanged.
  - ``environment.close()`` runs exactly once on every path — including
    cancellation, version mismatches and rubric exceptions.
  - ``reward_fn(sample, final_completion)`` runs for every trainable policy
    outcome, including ``ERROR_PARSE`` and length/turn truncations; its
    exceptions propagate. Infrastructure failures and bridge rejection are
    never scored.

Fake backend only: a special-token-aware Kimi-VL tokenizer double, a scripted
``generate_ids_fn`` double and recording env/rubric doubles. No Monarch, no
vLLM, no torch; no helpers are imported from other test files.
"""

from __future__ import annotations

import asyncio
import re

import pytest
from pydantic import ValidationError

from titaninfra.config import MessageRolloutConfig
from titaninfra.rl.environments import EnvInit, EnvStep, LocalToolEnv, run_message_rollout
from titaninfra.rl.environments.renderer import KimiVLRenderer
from titaninfra.rl.types import BridgeAction, Completion, RolloutStatus, Sample

_IM_END = 163586
_SPECIAL_IDS = {
    "<|im_system|>": 163580,
    "<|im_user|>": 163581,
    "<|im_assistant|>": 163582,
    "<|im_middle|>": 163583,
    "<|im_end|>": _IM_END,
}
_SPECIAL_PATTERN = re.compile("(" + "|".join(re.escape(token) for token in _SPECIAL_IDS) + ")")

_POLICY_VERSION = 3
_REQUEST_ID_PREFIX = "req-message"

_TOOL_NAME = "calculator"
_TOOL_CALL = '{"name": "calculator", "arguments": {"expression": "2+2"}}'
_TOOL_ARGUMENTS = {"expression": "2+2"}
_TOOL_RESULT = "4"
_OBSERVATION = {"role": "user", "content": "Observation: 4"}
_FINAL_ANSWER = "\\boxed{4}"


class _KimiTokenizerDouble:
    """Duck-typed Kimi-VL tokenizer double with special-token awareness.

    ``encode`` maps special tokens to their family ids and every other
    character to ``ord(character)``, so assistant content re-encodes to
    exactly the ids a completion of that content sampled — the property the
    bridge EXTEND check relies on. ``decode`` inverts the mapping.
    """

    eos_token_id = 163585

    def convert_tokens_to_ids(self, token):
        return _SPECIAL_IDS.get(token)

    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        ids = []
        for part in _SPECIAL_PATTERN.split(text):
            if not part:
                continue
            if part in _SPECIAL_IDS:
                ids.append(_SPECIAL_IDS[part])
            else:
                ids.extend(ord(character) for character in part)
        return ids

    def decode(self, token_ids):
        reverse = {value: key for key, value in _SPECIAL_IDS.items()}
        return "".join(reverse.get(token_id, chr(token_id)) for token_id in token_ids)


def _make_renderer():
    tokenizer = _KimiTokenizerDouble()
    return KimiVLRenderer(tokenizer), tokenizer


def _sample() -> Sample:
    return Sample(
        sample_id="s1",
        messages=({"role": "user", "content": "Calculate 2+2."},),
        metadata={"answer": _TOOL_RESULT},
    )


class _ScriptedGenerateIds:
    """``generate_ids_fn`` double serving a fixed per-call completion script.

    Each script entry is ``(content, finish_reason)`` or ``(content,
    finish_reason, include_stop)``; a ``"stop"`` entry appends the sampled
    ``<|im_end|>`` to the completion ids, mirroring the engine contract.
    ``park_from`` makes every call from that 1-based index on block forever
    (timeout / external-cancellation scenarios).
    """

    def __init__(self, tokenizer, script, *, policy_version=_POLICY_VERSION, park_from=None) -> None:
        self._tokenizer = tokenizer
        self._script = [entry if len(entry) == 3 else (*entry, True) for entry in script]
        self._policy_version = policy_version
        self._park_from = park_from
        self.calls: list[tuple[str, tuple[int, ...]]] = []
        self.completions: list[Completion] = []
        self.started = asyncio.Event()

    async def __call__(self, request_id, token_ids) -> Completion:
        self.calls.append((request_id, tuple(token_ids)))
        self.started.set()
        if self._park_from is not None and len(self.calls) >= self._park_from:
            await asyncio.Event().wait()
        content, finish_reason, include_stop = self._script[len(self.calls) - 1]
        ids = tuple(self._tokenizer.encode(content))
        if include_stop:
            ids = (*ids, _IM_END)
        completion = Completion(
            token_ids=ids,
            behavior_logprobs=tuple(-0.05 for _ in ids),
            finish_reason=finish_reason,
            policy_version=self._policy_version,
            message={"role": "assistant", "content": content},
            request_id=request_id,
        )
        self.completions.append(completion)
        return completion


class TrackingEnv:
    """``MessageEnv`` double recording its lifecycle (init/step/close counts).

    With ``inner`` it forwards to a real environment (close counting on top
    of ``LocalToolEnv``); otherwise it scripts steps via ``on_step`` and
    answers ``EnvStep(done=True)`` by default.
    """

    def __init__(self, inner=None, on_step=None) -> None:
        self.init_calls = 0
        self.step_calls = 0
        self.close_calls = 0
        self.steps: list = []
        self._inner = inner
        self._on_step = on_step

    async def init(self, env_input):
        self.init_calls += 1
        if self._inner is not None:
            return await self._inner.init(env_input)
        return EnvInit(messages=tuple(env_input.messages))

    async def step(self, assistant_message):
        self.step_calls += 1
        self.steps.append(assistant_message)
        if self._inner is not None:
            return await self._inner.step(assistant_message)
        if self._on_step is not None:
            return self._on_step(assistant_message)
        return EnvStep(done=True)

    async def close(self) -> None:
        self.close_calls += 1
        if self._inner is not None:
            await self._inner.close()


class _RecordingRubric:
    """``reward_fn`` double recording ``(sample, completion)`` calls."""

    def __init__(self, reward=1.0) -> None:
        self.calls: list = []
        self._reward = reward

    def __call__(self, sample, completion):
        self.calls.append((sample, completion))
        return self._reward


async def _run(
    sample,
    *,
    environment,
    renderer,
    generate_ids_fn,
    reward_fn=None,
    request_id_prefix=_REQUEST_ID_PREFIX,
    policy_version=_POLICY_VERSION,
    config=None,
    prompt_token_ids=None,
):
    return await run_message_rollout(
        sample,
        environment=environment,
        renderer=renderer,
        generate_ids_fn=generate_ids_fn,
        reward_fn=reward_fn,
        request_id_prefix=request_id_prefix,
        policy_version=policy_version,
        config=config if config is not None else MessageRolloutConfig(),
        prompt_token_ids=prompt_token_ids,
    )


def _calculator(records=None):
    def tool_fn(arguments):
        if records is not None:
            records.append(dict(arguments))
        return _TOOL_RESULT

    return tool_fn


# ---------------------------------------------------------------------------
# MessageRolloutConfig
# ---------------------------------------------------------------------------


def test_message_rollout_config_is_a_frozen_bounded_turn_budget():
    config = MessageRolloutConfig()
    assert config.max_turns == 2
    assert config.timeout_seconds is None
    assert config.max_context_tokens is None
    with pytest.raises(ValidationError):
        config.timeout_seconds = 1.0  # frozen
    with pytest.raises(ValidationError):
        MessageRolloutConfig(unknown_field=True)  # extra="forbid"


def test_message_rollout_config_history_policy_roundtrip():
    from titaninfra.data.schema import HistoryAction, HistoryPolicy

    policy = HistoryPolicy(per_type={"thinking": HistoryAction(action="drop")}, keep_last_n=1)
    config = MessageRolloutConfig(history_policy=policy)
    saved = config.model_dump(mode="json")
    restored = MessageRolloutConfig.model_validate_json(config.model_dump_json())

    assert saved["history_policy"] == {
        "per_type": {"thinking": {"action": "drop", "summary_template": None}},
        "insert_summary": False,
        "keep_last_n": 1,
    }
    assert restored.history_policy == policy


@pytest.mark.parametrize(
    "policy",
    [
        {"keep_last_n": -1},
        {"keep_last_n": 1, "per_type": {"mystery": {"action": "drop"}}},
        {"keep_last_n": 1, "per_type": {"thinking": {"action": "drop", "oops": True}}},
    ],
)
def test_message_rollout_config_rejects_invalid_history_policy(policy):
    with pytest.raises(ValueError, match="history_policy"):
        MessageRolloutConfig(history_policy=policy)


@pytest.mark.parametrize("recipe", [False, True], ids=["rollout", "environment"])
def test_message_history_config_validates_typed_and_wire_policies(recipe):
    from titaninfra.config import MessageEnvironmentConfig
    from titaninfra.data.schema import HistoryAction, HistoryPolicy

    cls = MessageEnvironmentConfig if recipe else MessageRolloutConfig
    args = {"factory": "tests:factory"} if recipe else {}
    for invalid in (
        HistoryPolicy(keep_last_n=0),
        HistoryPolicy(keep_last_n=True),
        HistoryPolicy(insert_summary=True, keep_last_n=1),
        HistoryPolicy(per_type={"unknown": HistoryAction(action="drop")}),
        {"per_type": {"text": HistoryAction(action="bad")}},
        {"per_type": {"thinking": {"action": "keep", "summary_template": "ignored"}}},
        {"per_type": {"thinking": {"action": "summarize", "summary_template": " "}}},
    ):
        with pytest.raises(ValidationError, match="history_policy"):
            cls(**args, max_context_tokens=256, history_policy=invalid)

    policy = HistoryPolicy(per_type={"thinking": HistoryAction(action="drop")})
    config = cls(**args, max_context_tokens=256, history_policy=policy)
    policy.per_type.clear()
    assert config.history_policy.per_type["thinking"].action == "drop"
    assert cls.model_validate_json(config.model_dump_json()) == config


@pytest.mark.parametrize("recipe", [False, True], ids=["rollout", "environment"])
def test_message_history_rewrite_and_budget_compaction_require_separate_configs(recipe):
    from titaninfra.config import MessageEnvironmentConfig

    cls = MessageEnvironmentConfig if recipe else MessageRolloutConfig
    args = {"factory": "tests:factory"} if recipe else {}
    with pytest.raises(ValidationError, match="history_policy.*compaction"):
        cls(
            **args, max_turns=4, max_context_tokens=256, compaction={"trigger_tokens": 128},
            history_policy={"per_type": {"text": {"action": "drop"}}},
        )


@pytest.mark.parametrize("value", [1, 2, 3, 8])
def test_message_rollout_accepts_bounded_turn_counts(value):
    assert MessageRolloutConfig(max_turns=value).max_turns == value


@pytest.mark.parametrize("value", [0, -1, 9, True, 1.0, "3"])
def test_message_rollout_rejects_invalid_turn_counts(value):
    with pytest.raises(ValidationError):
        MessageRolloutConfig(max_turns=value)


# ---------------------------------------------------------------------------
# LocalToolEnv
# ---------------------------------------------------------------------------


def test_local_tool_env_observation_then_done_and_idempotent_close():
    async def exercise():
        seen = []
        env = LocalToolEnv(_TOOL_NAME, _calculator(seen))
        init = await env.init(_sample())
        assert isinstance(init, EnvInit)
        assert init.messages == _sample().messages

        step1 = await env.step({"role": "assistant", "content": _TOOL_CALL})
        assert isinstance(step1, EnvStep)
        assert step1.done is False
        assert step1.status is None
        assert step1.messages == (_OBSERVATION,)
        assert seen == [_TOOL_ARGUMENTS]

        step2 = await env.step({"role": "assistant", "content": _FINAL_ANSWER})
        assert step2.done is True
        assert step2.status is None
        assert step2.messages == ()

        await env.close()
        await env.close()  # idempotent: a second close is a no-op

    asyncio.run(exercise())


def test_local_tool_env_rejects_reuse_after_close():
    async def exercise():
        env = LocalToolEnv(_TOOL_NAME, _calculator())
        await env.init(_sample())
        await env.close()
        with pytest.raises(ValueError, match="closed"):
            await env.init(_sample())

    asyncio.run(exercise())


def test_local_tool_env_observation_prefix_is_configurable():
    async def exercise():
        env = LocalToolEnv(_TOOL_NAME, _calculator(), observation_prefix="Result:")
        await env.init(_sample())
        step = await env.step({"role": "assistant", "content": _TOOL_CALL})
        assert step.done is False
        assert step.messages == ({"role": "user", "content": "Result: 4"},)

    asyncio.run(exercise())


@pytest.mark.parametrize("invalid_parent", [False, True])
def test_history_rewrite_requires_a_real_query_and_exact_sampled_parent(invalid_parent):
    from titaninfra.data.schema import HistoryAction, HistoryPolicy

    renderer, tokenizer = _make_renderer()
    sample = _sample()
    policy = HistoryPolicy(per_type={"text": HistoryAction(action="drop")})
    steps = iter((
        EnvStep(({"role": "user", "content": "Calculate 3+4."},), user_query=True),
        EnvStep(({"role": "user", "content": "Observation: 7", "user_query": False},)),
        EnvStep(done=True),
    ))
    generate = _ScriptedGenerateIds(tokenizer, [("first answer", "stop"), ("call", "stop"), ("7", "stop")])
    parent = renderer.render_prompt(sample.messages, history_policy=policy)
    rollout = asyncio.run(_run(
        sample, environment=TrackingEnv(on_step=lambda _: next(steps)), renderer=renderer,
        generate_ids_fn=generate, prompt_token_ids=(999, *parent) if invalid_parent else parent,
        config=MessageRolloutConfig(max_turns=3, history_policy=policy),
    ))

    if invalid_parent:
        assert rollout.status is RolloutStatus.ERROR_INFRA
        assert len(generate.calls) == 1
        return
    assert rollout.status is RolloutStatus.COMPLETED
    first, second, last = rollout.turns
    assert [turn.query_start for turn in rollout.turns] == [0, 1, 1]
    assert second.bridge_action is BridgeAction.FULL_RENDER
    assert second.prompt_prefix_len == 0 and second.compaction_event is None
    assert second.history_rewrite.policy == policy
    second.history_rewrite.validate_for((*parent, *first.completion.token_ids), second.prompt_token_ids)
    assert last.bridge_action is BridgeAction.EXTEND and last.history_rewrite is None
    assert [(s.turn_start, s.turn_end) for s in rollout.segments] == [(0, 1), (1, 3)]
    visible = renderer.detokenize(last.prompt_token_ids)
    assert "first answer" not in visible and "Calculate 2+2." not in visible
    assert "Calculate 3+4." in visible and "Observation: 7" in visible


def test_keep_last_n_preserves_tool_prefix_until_a_real_query_change():
    from titaninfra.data.schema import HistoryAction, HistoryPolicy

    renderer, tokenizer = _make_renderer()
    policy = HistoryPolicy(per_type={"text": HistoryAction(action="drop")}, keep_last_n=1)
    steps = iter((
        EnvStep(({"role": "user", "content": "observed 4"},), user_query=False),
        EnvStep(({"role": "user", "content": "observed 8"},), user_query=False),
        EnvStep(({"role": "user", "content": "New question"},), user_query=True),
        EnvStep(({"role": "user", "content": "observed 9"},), user_query=False),
        EnvStep(done=True),
    ))
    generated = _ScriptedGenerateIds(tokenizer, [(s, "stop") for s in ("call1", "call2", "8", "call3", "9")])
    rollout = asyncio.run(_run(
        _sample(), environment=TrackingEnv(on_step=lambda _: next(steps)), renderer=renderer,
        generate_ids_fn=generated, config=MessageRolloutConfig(max_turns=5, history_policy=policy),
    ))
    assert rollout.status is RolloutStatus.COMPLETED
    assert [turn.query_start for turn in rollout.turns] == [0, 0, 0, 3, 3]
    assert [(s.turn_start, s.turn_end) for s in rollout.segments] == [(0, 3), (3, 5)]
    assert rollout.turns[3].history_rewrite.policy == policy
    before = renderer.detokenize(rollout.turns[2].prompt_token_ids)
    after = renderer.detokenize(rollout.turns[4].prompt_token_ids)
    assert "call1" in before and "observed 4" in before
    assert "call1" not in after and "New question" in after and "observed 9" in after
    assert policy.keep_last_n == 1


def test_local_tool_observation_is_not_a_new_user_query():
    async def exercise():
        env = LocalToolEnv(_TOOL_NAME, _calculator())
        await env.init(_sample())
        return await env.step({"role": "assistant", "content": _TOOL_CALL})

    assert asyncio.run(exercise()).user_query is False


def test_multiple_observations_in_one_query_keep_the_same_query_start():
    renderer, tokenizer = _make_renderer()
    sample = _sample()

    class ObservationEnv:
        async def init(self, env_input):
            return EnvInit(env_input.messages)

        async def step(self, _message):
            if len(generated.completions) == 4:
                return EnvStep(done=True)
            return EnvStep(({'role': 'user', 'content': 'tool observation'},), user_query=False)

        async def close(self):
            pass

    generated = _ScriptedGenerateIds(tokenizer, [('work', 'stop')] * 4)
    rollout = asyncio.run(_run(
        sample, environment=ObservationEnv(), renderer=renderer, generate_ids_fn=generated,
        prompt_token_ids=renderer.render_prompt(sample.messages), config=MessageRolloutConfig(max_turns=4),
    ))
    assert [turn.query_start for turn in rollout.turns] == [0, 0, 0, 0]


@pytest.mark.parametrize('configured', [False, True])
def test_message_rollout_forwards_history_policy_to_render_and_bridge(monkeypatch, configured):
    from titaninfra.data.schema import HistoryAction, HistoryPolicy

    renderer, tokenizer = _make_renderer()
    sample = _sample()
    policy = HistoryPolicy(per_type={'thinking': HistoryAction(action='drop')}, keep_last_n=1)
    observed = {'render': [], 'bridge': []}
    original_render_prompt = renderer.render_prompt
    original_bridge = renderer.bridge

    def render_prompt(messages, **kwargs):
        observed['render'].append(kwargs.get('history_policy'))
        return original_render_prompt(messages, **kwargs)

    def bridge(*args, **kwargs):
        observed['bridge'].append(kwargs.get('history_policy'))
        return original_bridge(*args, **kwargs)

    monkeypatch.setattr(renderer, 'render_prompt', render_prompt)
    monkeypatch.setattr(renderer, 'bridge', bridge)
    generate = _ScriptedGenerateIds(tokenizer, [(_TOOL_CALL, 'stop'), (_FINAL_ANSWER, 'stop')])
    config = MessageRolloutConfig(max_turns=2, history_policy=policy if configured else None)
    rollout = asyncio.run(_run(
        sample, environment=TrackingEnv(inner=LocalToolEnv(_TOOL_NAME, _calculator())),
        renderer=renderer, generate_ids_fn=generate, config=config,
    ))
    assert rollout.status is RolloutStatus.COMPLETED
    assert observed['render'] == [policy if configured else None]
    assert observed['bridge'] == [policy if configured else None]


@pytest.mark.parametrize(
    "content",
    (
        "not json at all",
        "{'name': 'calculator', 'arguments': {}}",  # strict JSON: single quotes are invalid
        '{"name": "calculator", "arguments": {}} trailing garbage',
        '{"name": "other_tool", "arguments": {}}',
        '{"name": "calculator"}',
        '{"name": "calculator", "arguments": [1, 2]}',
        '{"arguments": {}}',
    ),
)
def test_local_tool_env_rejects_malformed_or_mismatched_tool_calls(content):
    async def exercise():
        env = LocalToolEnv(_TOOL_NAME, _calculator())
        await env.init(_sample())
        return await env.step({"role": "assistant", "content": content})

    step = asyncio.run(exercise())
    assert step.done is True
    assert step.status is RolloutStatus.ERROR_PARSE
    assert step.messages == ()


def test_local_tool_env_propagates_tool_fn_exceptions():
    def broken(arguments):
        raise RuntimeError("calculator exploded")

    async def exercise():
        env = LocalToolEnv(_TOOL_NAME, broken)
        await env.init(_sample())
        with pytest.raises(RuntimeError, match="calculator exploded"):
            await env.step({"role": "assistant", "content": _TOOL_CALL})

    asyncio.run(exercise())


# ---------------------------------------------------------------------------
# run_message_rollout
# ---------------------------------------------------------------------------


def test_happy_path_runs_exactly_two_turns_and_scores_the_final_completion():
    renderer, tokenizer = _make_renderer()
    sample = _sample()
    prompt_ids = renderer.render_prompt(sample.messages)
    env = TrackingEnv(inner=LocalToolEnv(_TOOL_NAME, _calculator()))
    generate = _ScriptedGenerateIds(
        tokenizer,
        [(_TOOL_CALL, "stop"), (_FINAL_ANSWER, "stop")],
    )
    rubric = _RecordingRubric(reward=1.0)

    async def exercise():
        return await _run(
            sample,
            environment=env,
            renderer=renderer,
            generate_ids_fn=generate,
            reward_fn=rubric,
            prompt_token_ids=prompt_ids,
        )

    rollout = asyncio.run(exercise())

    assert rollout.status is RolloutStatus.COMPLETED
    assert rollout.sample_id == "s1"
    assert rollout.policy_version == _POLICY_VERSION
    assert len(rollout.turns) == 2

    first, second = rollout.turns
    # Each turn keeps the very Completion object the backend returned.
    assert first.completion is generate.completions[0]
    assert second.completion is generate.completions[1]
    # First-turn prompt ids pass through verbatim.
    assert first.prompt_token_ids == prompt_ids
    assert generate.calls[0][1] == prompt_ids

    # Request ids are unique, carry the turn prefix and are recorded on the completion.
    request_ids = [request_id for request_id, _ in generate.calls]
    assert len(request_ids) == 2
    assert len(set(request_ids)) == 2
    assert all(request_id.startswith(f"{_REQUEST_ID_PREFIX}-turn-") for request_id in request_ids)
    assert first.completion.request_id == request_ids[0]
    assert second.completion.request_id == request_ids[1]
    assert env.init_calls == 1
    assert env.step_calls == 2

    # Second-turn prompt: original token prefix + user observation via bridge EXTEND.
    expected_messages = (
        *sample.messages,
        {"role": "assistant", "content": _TOOL_CALL},
        _OBSERVATION,
    )
    expected_second_prompt = renderer.render(expected_messages).token_ids
    prefix = (*prompt_ids, *first.completion.token_ids)
    assert second.bridge_action is BridgeAction.EXTEND
    assert second.prompt_prefix_len == len(prefix)
    assert second.prompt_token_ids[: len(prefix)] == prefix
    assert second.prompt_token_ids == expected_second_prompt
    assert generate.calls[1][1] == expected_second_prompt
    # The user-role observation literally appears in the second-turn prompt text.
    assert "Observation: 4" in renderer.detokenize(generate.calls[1][1])

    # reward_fn ran exactly once, on the final completion.
    assert len(rubric.calls) == 1
    scored_sample, scored_completion = rubric.calls[0]
    assert scored_sample is sample
    assert scored_completion is generate.completions[1]
    assert rollout.reward is not None
    assert rollout.reward.reward == 1.0

    assert env.close_calls == 1


def test_three_turn_env_extends_every_later_turn_and_completes_with_one_close():
    renderer, tokenizer = _make_renderer()
    sample = _sample()
    prompt_ids = renderer.render_prompt(sample.messages)

    observations = iter(("Observation: 4", "Observation: 8"))

    def on_step(assistant_message):
        del assistant_message
        try:
            observation = next(observations)
        except StopIteration:
            return EnvStep(done=True)
        return EnvStep(messages=({"role": "user", "content": observation},))

    env = TrackingEnv(on_step=on_step)
    generate = _ScriptedGenerateIds(
        tokenizer,
        [(_TOOL_CALL, "stop"), ("the partial sum is 4", "stop"), (_FINAL_ANSWER, "stop")],
    )
    rubric = _RecordingRubric(reward=1.0)

    async def exercise():
        return await _run(
            sample,
            environment=env,
            renderer=renderer,
            generate_ids_fn=generate,
            reward_fn=rubric,
            config=MessageRolloutConfig(max_turns=3),
            prompt_token_ids=prompt_ids,
        )

    rollout = asyncio.run(exercise())

    assert rollout.status is RolloutStatus.COMPLETED
    assert len(rollout.turns) == 3
    # Three generations, requested in turn order under the shared prefix.
    assert [request_id for request_id, _ in generate.calls] == [
        f"{_REQUEST_ID_PREFIX}-turn-{index}" for index in range(3)
    ]
    first, second, third = rollout.turns
    # Each turn keeps the very Completion object the backend returned.
    assert [turn.completion for turn in rollout.turns] == generate.completions
    # Turn 1 renders the initial prompt; every later turn bridges EXTEND on
    # the sibling's own sampled history.
    assert first.prompt_token_ids == prompt_ids
    assert first.bridge_action is None
    assert second.bridge_action is BridgeAction.EXTEND
    second_prefix = (*prompt_ids, *first.completion.token_ids)
    assert second.prompt_prefix_len == len(second_prefix)
    assert second.prompt_token_ids[: len(second_prefix)] == second_prefix
    assert third.bridge_action is BridgeAction.EXTEND
    third_prefix = (*second.prompt_token_ids, *second.completion.token_ids)
    assert third.prompt_prefix_len == len(third_prefix)
    assert third.prompt_token_ids[: len(third_prefix)] == third_prefix
    assert "Observation: 4" in renderer.detokenize(second.prompt_token_ids)
    assert "Observation: 8" in renderer.detokenize(third.prompt_token_ids)

    # The terminal step came from the env's third (done) answer; close ran
    # exactly once; reward_fn scored only the final completion.
    assert env.init_calls == 1
    assert env.step_calls == 3
    assert env.close_calls == 1
    assert rubric.calls == [(sample, generate.completions[-1])]
    assert rollout.reward is not None
    assert rollout.reward.reward == 1.0


def test_non_terminating_env_truncates_at_the_configured_three_turn_bound():
    renderer, tokenizer = _make_renderer()
    sample = _sample()
    prompt_ids = renderer.render_prompt(sample.messages)

    def on_step(assistant_message):
        del assistant_message
        return EnvStep(messages=({"role": "user", "content": "Observation: again"},))

    env = TrackingEnv(on_step=on_step)
    generate = _ScriptedGenerateIds(
        tokenizer,
        [(_TOOL_CALL, "stop"), ("still going", "stop"), ("and going", "stop")],
    )
    rubric = _RecordingRubric(reward=0.5)

    async def exercise():
        return await _run(
            sample,
            environment=env,
            renderer=renderer,
            generate_ids_fn=generate,
            reward_fn=rubric,
            config=MessageRolloutConfig(max_turns=3),
            prompt_token_ids=prompt_ids,
        )

    rollout = asyncio.run(exercise())

    # The bound, not the env, ends the rollout: exactly three generations.
    assert rollout.status is RolloutStatus.TRUNCATED_MAX_TURNS
    assert len(rollout.turns) == 3
    assert len(generate.calls) == 3
    assert rollout.turns[1].bridge_action is BridgeAction.EXTEND
    assert rollout.turns[2].bridge_action is BridgeAction.EXTEND
    assert env.step_calls == 3
    assert env.close_calls == 1
    # Truncations are trainable policy outcomes and are still scored once.
    assert rubric.calls == [(sample, generate.completions[-1])]
    assert rollout.reward is not None
    assert rollout.reward.reward == 0.5


@pytest.mark.parametrize(
    ("max_turns", "complete_at", "expected_status"),
    [
        (1, 1, RolloutStatus.COMPLETED),
        (8, 8, RolloutStatus.COMPLETED),
        (8, None, RolloutStatus.TRUNCATED_MAX_TURNS),
    ],
    ids=["one-turn-completes", "eight-turns-complete", "eight-turn-bound-truncates"],
)
def test_run_message_rollout_honors_the_max_turns_boundary_behavior(max_turns, complete_at, expected_status):
    # Behavior smoke at the [1, 8] config boundaries (not just config
    # validation): a 1-turn budget completes in exactly one turn, an 8-turn
    # conversation completes at turn 8, and a never-done env truncates at the
    # 8-turn bound — with exact turn/generation/step/close counts throughout.
    renderer, tokenizer = _make_renderer()
    sample = _sample()
    prompt_ids = renderer.render_prompt(sample.messages)
    step_count = [0]

    def on_step(assistant_message):
        del assistant_message
        step_count[0] += 1
        if complete_at is not None and step_count[0] >= complete_at:
            return EnvStep(done=True)
        return EnvStep(messages=({"role": "user", "content": f"Observation: step {step_count[0]}"},))

    env = TrackingEnv(on_step=on_step)
    generate = _ScriptedGenerateIds(
        tokenizer,
        [(f"draft {index}", "stop") for index in range(max_turns)],
    )

    async def exercise():
        return await _run(
            sample,
            environment=env,
            renderer=renderer,
            generate_ids_fn=generate,
            config=MessageRolloutConfig(max_turns=max_turns),
            prompt_token_ids=prompt_ids,
        )

    rollout = asyncio.run(exercise())

    assert rollout.status is expected_status
    assert len(rollout.turns) == max_turns
    assert len(generate.calls) == max_turns
    assert [request_id for request_id, _ in generate.calls] == [
        f"{_REQUEST_ID_PREFIX}-turn-{index}" for index in range(max_turns)
    ]
    assert env.init_calls == 1
    assert env.step_calls == max_turns
    assert env.close_calls == 1
    # Every later turn bridges EXTEND on the sibling's own sampled history.
    for turn in rollout.turns[1:]:
        assert turn.bridge_action is BridgeAction.EXTEND
    assert rollout.turns[0].bridge_action is None


def test_invalid_tool_call_json_stops_with_error_parse_and_single_generation():
    renderer, tokenizer = _make_renderer()
    sample = _sample()
    env = TrackingEnv(inner=LocalToolEnv(_TOOL_NAME, _calculator()))
    generate = _ScriptedGenerateIds(tokenizer, [("this is not json", "stop")])
    rubric = _RecordingRubric(reward=0.0)

    async def exercise():
        return await _run(
            sample,
            environment=env,
            renderer=renderer,
            generate_ids_fn=generate,
            reward_fn=rubric,
            prompt_token_ids=renderer.render_prompt(sample.messages),
        )

    rollout = asyncio.run(exercise())
    assert rollout.status is RolloutStatus.ERROR_PARSE
    assert RolloutStatus.ERROR_PARSE.is_trainable
    assert len(generate.calls) == 1  # the env stopped the loop after turn 1
    assert env.step_calls == 1
    assert len(rollout.turns) == 1  # generated turns are kept
    assert rollout.turns[0].completion is generate.completions[0]
    assert rollout.reward is not None
    assert rollout.reward.reward == 0.0
    assert rubric.calls == [(sample, generate.completions[0])]
    assert env.close_calls == 1


def test_stop_finish_without_sampled_stop_token_is_infra_not_extend():
    renderer, tokenizer = _make_renderer()
    sample = _sample()
    env = TrackingEnv(inner=LocalToolEnv(_TOOL_NAME, _calculator()))
    # finish_reason="stop" but the sampled ids carry no <|im_end|>:
    # the engine contract broke, so the bridge must REJECT, never EXTEND.
    generate = _ScriptedGenerateIds(tokenizer, [(_TOOL_CALL, "stop", False)])
    rubric = _RecordingRubric()

    async def exercise():
        return await _run(
            sample,
            environment=env,
            renderer=renderer,
            generate_ids_fn=generate,
            reward_fn=rubric,
            prompt_token_ids=renderer.render_prompt(sample.messages),
        )

    rollout = asyncio.run(exercise())
    assert rollout.status is RolloutStatus.ERROR_INFRA
    assert not rollout.status.is_trainable
    assert len(generate.calls) == 1
    assert len(rollout.turns) == 1  # only the already generated turn is kept
    assert rollout.turns[0].completion is generate.completions[0]
    assert rollout.reward is None
    assert rubric.calls == []
    assert env.close_calls == 1


def test_tool_fn_exception_becomes_error_infra_without_reward():
    def exploding(arguments):
        raise RuntimeError("calculator exploded")

    renderer, tokenizer = _make_renderer()
    sample = _sample()
    env = TrackingEnv(inner=LocalToolEnv(_TOOL_NAME, exploding))
    generate = _ScriptedGenerateIds(tokenizer, [(_TOOL_CALL, "stop")])
    rubric = _RecordingRubric()

    async def exercise():
        return await _run(
            sample,
            environment=env,
            renderer=renderer,
            generate_ids_fn=generate,
            reward_fn=rubric,
            prompt_token_ids=renderer.render_prompt(sample.messages),
        )

    rollout = asyncio.run(exercise())
    assert rollout.status is RolloutStatus.ERROR_INFRA
    assert not rollout.status.is_trainable  # a tool bug is never a model reward signal
    assert len(generate.calls) == 1
    assert rollout.reward is None
    assert rubric.calls == []
    assert env.close_calls == 1


def test_env_step_value_error_is_an_infra_failure_not_a_group_level_exception():
    renderer, tokenizer = _make_renderer()
    sample = _sample()

    def invalid_step(message):
        raise ValueError("invalid environment transition")

    env = TrackingEnv(on_step=invalid_step)
    generate = _ScriptedGenerateIds(tokenizer, [(_TOOL_CALL, "stop")])

    rollout = asyncio.run(
        _run(
            sample,
            environment=env,
            renderer=renderer,
            generate_ids_fn=generate,
            reward_fn=_RecordingRubric(),
            prompt_token_ids=renderer.render_prompt(sample.messages),
        )
    )

    assert rollout.status is RolloutStatus.ERROR_INFRA
    assert rollout.reward is None
    assert env.close_calls == 1


def test_non_user_observation_is_an_infra_failure_not_a_group_level_exception():
    renderer, tokenizer = _make_renderer()
    sample = _sample()
    forged = {"role": "assistant", "content": "environment forged an assistant"}
    env = TrackingEnv(on_step=lambda message: EnvStep(messages=(forged,), done=False))
    generate = _ScriptedGenerateIds(tokenizer, [(_TOOL_CALL, "stop")])

    rollout = asyncio.run(
        _run(
            sample,
            environment=env,
            renderer=renderer,
            generate_ids_fn=generate,
            reward_fn=_RecordingRubric(),
            prompt_token_ids=renderer.render_prompt(sample.messages),
        )
    )

    assert rollout.status is RolloutStatus.ERROR_INFRA
    assert rollout.reward is None
    assert env.close_calls == 1


def test_invalid_prompt_ids_are_rejected_before_the_first_generation():
    renderer, tokenizer = _make_renderer()
    sample = _sample()
    env = TrackingEnv()
    generate = _ScriptedGenerateIds(tokenizer, [(_TOOL_CALL, "stop")])

    with pytest.raises(ValueError, match="prompt_token_ids"):
        asyncio.run(
            _run(
                sample,
                environment=env,
                renderer=renderer,
                generate_ids_fn=generate,
                prompt_token_ids=(1, "not-an-int"),
            )
        )

    assert generate.calls == []
    assert env.close_calls == 1


def test_length_finish_truncates_before_env_step_and_is_still_scored():
    renderer, tokenizer = _make_renderer()
    sample = _sample()
    seen = []
    env = TrackingEnv(inner=LocalToolEnv(_TOOL_NAME, _calculator(seen)))
    generate = _ScriptedGenerateIds(
        tokenizer,
        [("partial reasoning that never stopped", "length")],
    )
    rubric = _RecordingRubric(reward=0.5)

    async def exercise():
        return await _run(
            sample,
            environment=env,
            renderer=renderer,
            generate_ids_fn=generate,
            reward_fn=rubric,
            prompt_token_ids=renderer.render_prompt(sample.messages),
        )

    rollout = asyncio.run(exercise())
    assert rollout.status is RolloutStatus.TRUNCATED_MAX_LENGTH
    assert rollout.status.is_trainable
    assert len(generate.calls) == 1
    assert env.step_calls == 0  # the env never saw the partial completion
    assert env.steps == []
    assert seen == []  # the tool was never invoked
    assert len(rollout.turns) == 1
    assert rollout.turns[0].completion is generate.completions[0]
    # Length truncation is scored, on the truncated completion itself.
    assert len(rubric.calls) == 1
    assert rubric.calls[0][1] is generate.completions[0]
    assert rollout.reward is not None
    assert rollout.reward.reward == 0.5
    assert env.close_calls == 1


def test_stale_policy_version_fails_loud_with_value_error():
    renderer, tokenizer = _make_renderer()
    sample = _sample()
    env = TrackingEnv(inner=LocalToolEnv(_TOOL_NAME, _calculator()))
    generate = _ScriptedGenerateIds(
        tokenizer,
        [(_TOOL_CALL, "stop")],
        policy_version=_POLICY_VERSION + 1,
    )

    async def exercise():
        await _run(
            sample,
            environment=env,
            renderer=renderer,
            generate_ids_fn=generate,
            reward_fn=_RecordingRubric(),
            prompt_token_ids=renderer.render_prompt(sample.messages),
        )

    with pytest.raises(ValueError, match="policy_version"):
        asyncio.run(exercise())
    assert len(generate.calls) == 1
    assert env.close_calls == 1  # the failure path still closed the environment


def test_total_timeout_becomes_error_infra_and_closes_the_environment():
    renderer, tokenizer = _make_renderer()
    sample = _sample()
    env = TrackingEnv(on_step=lambda message: EnvStep(messages=(_OBSERVATION,), done=False))
    generate = _ScriptedGenerateIds(tokenizer, [(_TOOL_CALL, "stop")], park_from=1)
    rubric = _RecordingRubric()

    async def exercise():
        return await _run(
            sample,
            environment=env,
            renderer=renderer,
            generate_ids_fn=generate,
            reward_fn=rubric,
            prompt_token_ids=renderer.render_prompt(sample.messages),
            config=MessageRolloutConfig(timeout_seconds=0.01),
        )

    rollout = asyncio.run(exercise())
    assert rollout.status is RolloutStatus.ERROR_INFRA
    assert not rollout.status.is_trainable
    assert len(generate.calls) == 1
    assert rollout.reward is None
    assert rubric.calls == []
    assert env.close_calls == 1


def test_external_cancellation_propagates_and_still_closes_the_environment():
    renderer, tokenizer = _make_renderer()
    sample = _sample()
    env = TrackingEnv(on_step=lambda message: EnvStep(messages=(_OBSERVATION,), done=False))
    generate = _ScriptedGenerateIds(tokenizer, [(_TOOL_CALL, "stop")], park_from=1)

    async def exercise():
        task = asyncio.create_task(
            _run(
                sample,
                environment=env,
                renderer=renderer,
                generate_ids_fn=generate,
                reward_fn=_RecordingRubric(),
                prompt_token_ids=renderer.render_prompt(sample.messages),
            )
        )
        await asyncio.wait_for(generate.started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(exercise())
    # Cancellation is never rewritten into a rollout status, and the runner
    # still closed the environment exactly once while unwinding.
    assert env.close_calls == 1


def test_second_turn_prompt_over_budget_stops_before_generating_again():
    renderer, tokenizer = _make_renderer()
    sample = _sample()
    prompt_ids = renderer.render_prompt(sample.messages)
    env = TrackingEnv(inner=LocalToolEnv(_TOOL_NAME, _calculator()))
    generate = _ScriptedGenerateIds(
        tokenizer,
        [(_TOOL_CALL, "stop"), (_FINAL_ANSWER, "stop")],
    )
    rubric = _RecordingRubric()
    # The first-turn prompt exactly fits the budget; the bridged second-turn
    # prompt (prompt + completion + observation) is strictly longer, so the
    # second generation must never fire.

    async def exercise():
        return await _run(
            sample,
            environment=env,
            renderer=renderer,
            generate_ids_fn=generate,
            reward_fn=rubric,
            prompt_token_ids=prompt_ids,
            config=MessageRolloutConfig(max_context_tokens=len(prompt_ids)),
        )

    rollout = asyncio.run(exercise())
    assert rollout.status is RolloutStatus.TRUNCATED_PROMPT_TOO_LONG
    assert rollout.status.is_trainable is False
    assert len(generate.calls) == 1
    assert rubric.calls == []
    assert rollout.reward is None
    assert env.close_calls == 1


def test_reward_fn_exception_propagates_and_still_closes_the_environment():
    def broken_reward(sample, completion):
        raise RuntimeError("rubric bug")

    renderer, tokenizer = _make_renderer()
    sample = _sample()
    env = TrackingEnv(inner=LocalToolEnv(_TOOL_NAME, _calculator()))
    generate = _ScriptedGenerateIds(
        tokenizer,
        [(_TOOL_CALL, "stop"), (_FINAL_ANSWER, "stop")],
    )

    async def exercise():
        await _run(
            sample,
            environment=env,
            renderer=renderer,
            generate_ids_fn=generate,
            reward_fn=broken_reward,
            prompt_token_ids=renderer.render_prompt(sample.messages),
        )

    with pytest.raises(RuntimeError, match="rubric bug"):
        asyncio.run(exercise())
    # The rubric exception propagated unchanged, and the environment was
    # still closed exactly once.
    assert env.close_calls == 1


# ---------------------------------------------------------------------------
# ToolCallError (model-negative tool rejections vs infrastructure failures)
# ---------------------------------------------------------------------------


def test_local_tool_env_tool_call_error_becomes_error_parse():
    from titaninfra.rl.environments import ToolCallError

    def rejecting(arguments):
        raise ToolCallError("unsupported expression")

    async def exercise():
        env = LocalToolEnv(_TOOL_NAME, rejecting)
        await env.init(_sample())
        return await env.step({"role": "assistant", "content": _TOOL_CALL})

    step = asyncio.run(exercise())
    assert step.done is True
    assert step.status is RolloutStatus.ERROR_PARSE
    assert step.messages == ()


def test_opt_in_tool_factory_returns_recoverable_argument_error_observation():
    from titaninfra.rl.environments import ToolCallError

    calls = []

    def factory():
        def tool(arguments):
            calls.append(arguments['expression'])
            if arguments['expression'] != '2+2':
                raise ToolCallError('expression must be 2+2')
            return '4'
        return tool

    async def exercise():
        env = LocalToolEnv(_TOOL_NAME, _calculator(), tool_factory=factory)
        await env.init(_sample())
        rejected = await env.step({'role': 'assistant', 'content':
                                   '{"name":"calculator","arguments":{"expression":"2+3"}}'})
        corrected = await env.step({'role': 'assistant', 'content': _TOOL_CALL})
        final = await env.step({'role': 'assistant', 'content': _FINAL_ANSWER})
        return rejected, corrected, final

    rejected, corrected, final = asyncio.run(exercise())
    assert rejected.done is False and rejected.status is None
    assert rejected.user_query is False
    assert 'expression must be 2+2' in rejected.messages[0]['content']
    assert corrected.messages[0]['content'] == 'Observation: 4'
    assert final.done is True
    assert calls == ['2+3', '2+2']


def test_recoverable_tool_error_keeps_failed_action_correction_and_final_with_observation_masked():
    from titaninfra.rl.environments import ToolCallError
    from titaninfra.rl.training import rollout_to_training_sample

    def factory():
        def tool(arguments):
            if arguments['expression'] != '2+2':
                raise ToolCallError('expression must be 2+2')
            return '4'
        return tool

    renderer, tokenizer = _make_renderer()
    sample = _sample()
    env = TrackingEnv(inner=LocalToolEnv(_TOOL_NAME, tool_factory=factory))
    failed = '{"name":"calculator","arguments":{"expression":"2+3"}}'
    corrected = _TOOL_CALL
    generate = _ScriptedGenerateIds(tokenizer, [(failed, 'stop'), (corrected, 'stop'), (_FINAL_ANSWER, 'stop')])

    async def exercise():
        return await _run(
            sample, environment=env, renderer=renderer, generate_ids_fn=generate,
            prompt_token_ids=renderer.render_prompt(sample.messages),
            config=MessageRolloutConfig(max_turns=3),
        )

    rollout = asyncio.run(exercise())
    assert rollout.status is RolloutStatus.COMPLETED
    assert [turn.completion.message['content'] for turn in rollout.turns] == [failed, corrected, _FINAL_ANSWER]
    assert 'expression must be 2+2' in renderer.detokenize(rollout.turns[1].prompt_token_ids)
    assert 'Observation: 4' in renderer.detokenize(rollout.turns[2].prompt_token_ids)
    # Tool feedback is carried in prompt ids. The sampled completion ids are
    # only the failed action, correction, and final answer, so feedback has no
    # generated policy-loss target.
    assert all(turn.completion.token_ids == completion.token_ids
               for turn, completion in zip(rollout.turns, generate.completions, strict=True))
    assert len(rollout.turns) == 3
    packed = rollout_to_training_sample(rollout, 1.0)
    expected_mask = [False] * len(packed.token_ids)
    offset = 0
    for index, turn in enumerate(rollout.turns):
        prompt_delta = len(turn.prompt_token_ids) if index == 0 else len(turn.prompt_token_ids) - turn.prompt_prefix_len
        offset += prompt_delta
        expected_mask[offset:offset + len(turn.completion.token_ids)] = [True] * len(turn.completion.token_ids)
        offset += len(turn.completion.token_ids)
    assert packed.loss_mask.tolist() == expected_mask
    assert int(packed.loss_mask.sum()) == sum(len(turn.completion.token_ids) for turn in rollout.turns)


def test_recoverable_factory_service_failure_remains_infrastructure_error():
    def factory():
        def tool(_arguments):
            raise RuntimeError('tool service unavailable')
        return tool

    renderer, tokenizer = _make_renderer()
    sample = _sample()
    env = TrackingEnv(inner=LocalToolEnv(_TOOL_NAME, tool_factory=factory))
    generate = _ScriptedGenerateIds(tokenizer, [(_TOOL_CALL, 'stop')])
    rubric = _RecordingRubric(reward=1.0)

    async def exercise():
        return await _run(sample, environment=env, renderer=renderer, generate_ids_fn=generate,
                          reward_fn=rubric, prompt_token_ids=renderer.render_prompt(sample.messages))

    rollout = asyncio.run(exercise())
    assert rollout.status is RolloutStatus.ERROR_INFRA
    assert rollout.reward is None
    assert rubric.calls == []


def test_local_tool_env_unexpected_value_error_stays_an_infrastructure_failure():
    from titaninfra.rl.environments import ToolCallError

    def broken(arguments):
        raise ValueError("unexpected tool bug")

    async def exercise():
        env = LocalToolEnv(_TOOL_NAME, broken)
        await env.init(_sample())
        with pytest.raises(ValueError, match="unexpected tool bug"):
            await env.step({"role": "assistant", "content": _TOOL_CALL})

    asyncio.run(exercise())
    # Only ToolCallError is model-negative; a bare ValueError from the tool
    # stays an unexpected exception (never re-classified as ERROR_PARSE).
    assert not issubclass(ValueError, ToolCallError)


def test_message_rollout_tool_call_error_is_parse_not_infra():
    from titaninfra.rl.environments import ToolCallError

    def rejecting(arguments):
        raise ToolCallError("unsupported expression")

    renderer, tokenizer = _make_renderer()
    sample = _sample()
    env = TrackingEnv(inner=LocalToolEnv(_TOOL_NAME, rejecting))
    generate = _ScriptedGenerateIds(tokenizer, [(_TOOL_CALL, "stop")])
    rubric = _RecordingRubric(reward=0.0)

    async def exercise():
        return await _run(
            sample,
            environment=env,
            renderer=renderer,
            generate_ids_fn=generate,
            reward_fn=rubric,
            prompt_token_ids=renderer.render_prompt(sample.messages),
        )

    rollout = asyncio.run(exercise())
    assert rollout.status is RolloutStatus.ERROR_PARSE
    assert rollout.status.is_trainable
    assert len(generate.calls) == 1  # the env stopped the loop after turn 1
    assert rollout.reward is not None and rollout.reward.reward == 0.0
    assert rubric.calls == [(sample, generate.completions[0])]
    assert env.close_calls == 1



def test_parallel_tool_results_bounded_ordered_and_isolated():
    from titaninfra.data.schema import ToolUseBlock
    from titaninfra.rl.environments import ToolCallError

    async def run():
        active = peak = 0
        started = asyncio.Event()

        async def tool(args):
            nonlocal active, peak
            active += 1
            peak = max(active, peak)
            try:
                if args['n'] == 0:
                    await started.wait()
                    return 'first'
                if args['n'] == 1:
                    started.set()
                    raise ToolCallError('bad args')
                if args['n'] == 2:
                    await asyncio.Event().wait()
                return 'last'
            finally:
                active -= 1

        env = LocalToolEnv('tool', tool, max_parallel_tools=2, tool_timeout_seconds=0.2)
        await env.init(_sample())
        calls = [ToolUseBlock(str(i), 'tool', {'n': i}) for i in range(4)]
        step = await env.step({'role': 'assistant', 'blocks': calls})
        results = [b for m in step.messages for b in m.get('blocks', [])]
        assert [r.tool_use_id for r in results] == ['0', '1', '2', '3']
        assert [r.is_error for r in results] == [False, True, True, False]
        assert results[0].text == 'first' and results[-1].text == 'last'
        assert peak == 2 and active == 0
        await env.close()

    asyncio.run(run())


def test_parallel_tools_real_chatml_extend(monkeypatch):
    from titaninfra.rl.environments.renderer import FamilyMessageRenderer

    for i, token in enumerate(('<|im_start|>', '<|endoftext|>', '<tool_call>', '</tool_call>', '<think>', '</think>')):
        monkeypatch.setitem(_SPECIAL_IDS, token, 164000 + i)
    monkeypatch.setitem(globals(), '_SPECIAL_PATTERN', re.compile('(' + '|'.join(map(re.escape, _SPECIAL_IDS)) + ')'))
    tokenizer = _KimiTokenizerDouble()
    tokenizer.all_special_ids = list(_SPECIAL_IDS.values())
    renderer = FamilyMessageRenderer(tokenizer, 'qwen3')
    calls = '\n'.join(f'<tool_call>\n{_TOOL_CALL}\n</tool_call>' for _ in range(2))
    generate = _ScriptedGenerateIds(tokenizer, [(calls, 'stop'), ('answer', 'stop')])
    rollout = asyncio.run(run_message_rollout(
        _sample(), environment=LocalToolEnv(_TOOL_NAME, lambda args: 'success'), renderer=renderer,
        generate_ids_fn=generate, request_id_prefix='parallel', policy_version=_POLICY_VERSION,
        config=MessageRolloutConfig(),
    ))
    assert rollout.status is RolloutStatus.COMPLETED
    first, second = rollout.turns
    assert second.bridge_action is BridgeAction.EXTEND
    assert second.prompt_token_ids[:second.prompt_prefix_len] == first.prompt_token_ids + first.completion.token_ids
    assert tokenizer.decode(second.prompt_token_ids).count('success') == 2



def test_parallel_infra_preserves_siblings_and_rejects_rollout():
    from titaninfra.data.schema import ToolUseBlock

    def tool(args):
        if args['fail']:
            raise RuntimeError('unavailable')
        return 'ok'

    async def run():
        env = LocalToolEnv('tool', tool)
        await env.init(_sample())
        calls = [ToolUseBlock(str(i), 'tool', {'fail': i == 0}) for i in range(2)]
        step = await env.step({'role': 'assistant', 'blocks': calls})
        assert step.done and step.status is RolloutStatus.ERROR_INFRA
        assert step.messages[0]['blocks'][0].is_error
        assert step.messages[1]['blocks'][0].text == 'ok'
        await env.close()

    asyncio.run(run())


def test_message_env_awaits_the_terminal_reward_without_rewriting_the_completion():
    from titaninfra.rl.gym import make_image_qa_environment

    renderer, tokenizer = _make_renderer()
    generate = _ScriptedGenerateIds(tokenizer, [(_FINAL_ANSWER, "stop")])

    async def score(sample, completion):
        await asyncio.sleep(0)
        assert sample.sample_id == "s1"
        assert completion is generate.completions[0]
        return 0.75

    rollout = asyncio.run(_run(
        _sample(), environment=make_image_qa_environment(), renderer=renderer,
        generate_ids_fn=generate, reward_fn=score,
    ))
    assert rollout.reward.reward == 0.75
