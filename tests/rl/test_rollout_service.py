"""Contract tests for the Kimi-VL renderer and the group rollout service.

Expected production interfaces (both modules are new; this file must stay RED
until they land):

* ``titaninfra.rl.environments.renderer.KimiVLRenderer(tokenizer)`` -- the thin renderer
  foundation over ``titaninfra.data.sft.rl_prompt.build_rl_prompt_ids``
  (family ``kimi_vl``). ``render_prompt(messages) -> tuple[int, ...]`` returns
  the prompt token ids; ``detokenize`` maps sampled token ids to text;
  ``stop_token_ids == (163586,)`` -- Kimi's ``<|im_end|>``, passed explicitly
  because the model generation config only declares EOS 163585 (P2 plan
  Global Constraints).

* ``titaninfra.rl.services.rollout.RolloutService(renderer, generator,
  rollout_fn, reward_fn, config=FunctionEnvConfig(),
  max_concurrent_rollouts=None)`` -- async group rollout on top of the
  existing single-turn function environment
  (``titaninfra.rl.environments.function.run_function_rollout``, which
  already accepts the optional ``prompt_token_ids`` parameter -- the currently
  approved carrier contract). ``run_group(sample, group_id, group_size,
  policy_version) -> RolloutGroup`` runs exactly ``group_size`` siblings for
  the one sample. ``max_concurrent_rollouts`` bounds intra-group parallelism:
  ``None`` (the default) keeps the original single-file serial execution; a
  positive integer ``N`` keeps at most ``N`` siblings in flight at any
  moment. Request ids are allocated in sibling order before the sibling
  tasks are created, and ``group.rollouts`` stays in sibling order no matter
  the completion order. An external ``asyncio.CancelledError`` or a rubric
  exception cancels every inflight sibling and propagates unchanged.
  Invalid ``max_concurrent_rollouts`` (zero, negative, non-integer) raises
  ``ValueError`` before any generator call. Per sibling:

    - the production prompt uses ``renderer.render`` and its exact IDs;
      ``renderer.render_prompt`` remains the tested tuple compatibility view
      exact ids are handed to ``generator.generate(request_id, token_ids)``;
      the same ids are stored verbatim on ``Turn.prompt_token_ids`` and are
      never re-tokenized from message text;
    - the completion's original sampled ``token_ids`` / ``behavior_logprobs``
      are preserved untouched (the turn carries the very object the
      generator returned);
    - every rollout is stamped with the group-wide ``policy_version``; a
      stale completion coming back from the generator raises ``ValueError``
      (fail loud) instead of being silently scored;
    - ``reward_fn`` is evaluated independently per sibling against the
      original completion; rubric exceptions propagate.

  Request ids are unique across a group (and across groups). Empty groups /
  invalid ``group_size`` (zero, negative, non-integer) raise ``ValueError``
  before any generator call. External ``asyncio.CancelledError`` propagates
  out of ``run_group`` and is never rewritten into a rollout status.
  ``close()`` is idempotent and terminal: a second ``close()`` is a no-op and
  ``run_group`` after ``close()`` raises ``RuntimeError``.

  Sticky session leases: when the generator exposes the local lease seam
  (``active_session_leases`` / ``release_session``), ``run_group`` rejects a
  group whose predecessor leaked leases (``RuntimeError`` before rendering or
  any generator call), and every sibling that actually starts releases its
  session lease exactly once -- on success, policy-version mismatch, rubric
  exception, environment failure, timeout and external cancellation alike.
  The pre-generation prompt-budget rejection neither acquires nor releases a
  lease, and generators without the seam run exactly as before.

* Neither module may import Monarch, vLLM, TorchStore, torch or an
  external RL framework
  (``test_rollout_modules_have_no_backend_imports`` scans them with ``ast``).

These tests are fake-backend only: the tokenizer, the generator and the
rubric are test doubles; no Monarch, no vLLM, no torch.
"""

import ast
import asyncio
import json
import re
from pathlib import Path

import pytest

from titaninfra.config import FunctionEnvConfig, MessageEnvironmentConfig
from titaninfra.rl.environments.message import EnvInit, EnvStep, LocalToolEnv
from titaninfra.rl.environments.renderer import KimiVLRenderer
from titaninfra.rl.services.rollout import RolloutService
from titaninfra.rl.types import (
    BridgeAction,
    Completion,
    RolloutGroup,
    RolloutStatus,
    RubricOutput,
    Sample,
)

_GROUP_SIZE = 4
_POLICY_VERSION = 2

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BANNED_ROOT_MODULES = frozenset({"monarch", "torchstore", "verl", "vllm", "torch"})


class _TextDerivedTokenizer:
    """Duck-typed Kimi-VL tokenizer double.

    ``encode`` derives ids deterministically from the exact text it receives
    (one id per character), so rendered ids are stable across calls, while any
    re-tokenization from different text (message content instead of the wire
    prompt, or a decode->encode round-trip, which ``decode`` deliberately does
    not invert) produces different ids and fails the pass-through assertions.
    """

    def __init__(self) -> None:
        self.encoded_texts: list[str] = []

    def encode(self, text, add_special_tokens=False):
        self.encoded_texts.append(text)
        return [ord(ch) for ch in text]

    def decode(self, token_ids):
        return "<stub-detok>"


def _renderer() -> KimiVLRenderer:
    return KimiVLRenderer(_TextDerivedTokenizer())


def _sample() -> Sample:
    return Sample(sample_id="s1", messages=({"role": "user", "content": "1+1?"},), metadata={"answer": "2"})


async def _single_turn_rollout(sample, ctx):
    return await ctx.generate(sample.messages)


def _sibling_index(request_id: str) -> int:
    """Sibling index encoded in ids of the form ``{group_id}-{index}-{serial}``."""
    return int(request_id.rsplit("-", 2)[-2])


def _completion_from_request_id(request_id: str, *, policy_version: int) -> Completion:
    """Deterministic completion derived from the request id, never from call order.

    Concurrent scheduling must not change what a sibling is scored on, so the
    content is a pure function of the sibling index carried by the request id.
    """
    number = _sibling_index(request_id) + 1
    return Completion(
        token_ids=(900 + number, 17),
        behavior_logprobs=(-0.2 - number / 100.0, -0.31),
        finish_reason="stop",
        policy_version=policy_version,
        request_id=request_id,
        message={"role": "assistant", "content": f"completion-{number}"},
    )


class _FakeGenerator:
    """Duck-typed generator: records ``generate`` calls, returns fresh completions."""

    def __init__(self, *, policy_version: int = _POLICY_VERSION) -> None:
        self._policy_version = policy_version
        self.calls: list[tuple[str, tuple[int, ...]]] = []
        self.completions: list[Completion] = []

    async def generate(self, request_id, token_ids, *, max_tokens=None) -> Completion:
        token_ids = tuple(token_ids)
        self.calls.append((request_id, token_ids))
        completion = _completion_from_request_id(request_id, policy_version=self._policy_version)
        self.completions.append(completion)
        return completion


class _ConcurrencyTrackingGenerator:
    """Returns after one event-loop tick while tracking in-flight overlap.

    The single ``sleep(0)`` keeps every started sibling in flight while the
    scheduler starts the next one, so peak concurrency is observable
    deterministically instead of racing on wall-clock timing.
    """

    def __init__(self, *, policy_version: int = _POLICY_VERSION) -> None:
        self._policy_version = policy_version
        self.calls: list[tuple[str, tuple[int, ...]]] = []
        self.started: list[str] = []
        self.finished: list[str] = []
        self.in_flight = 0
        self.max_in_flight = 0

    async def generate(self, request_id, token_ids, *, max_tokens=None) -> Completion:
        self.calls.append((request_id, tuple(token_ids)))
        self.started.append(request_id)
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            await asyncio.sleep(0)
            return _completion_from_request_id(request_id, policy_version=self._policy_version)
        finally:
            self.in_flight -= 1
            self.finished.append(request_id)


class _ReverseFinishGenerator:
    """Finishes siblings in exactly reverse sibling order using loop ticks."""

    def __init__(self, group_size: int, *, policy_version: int = _POLICY_VERSION) -> None:
        self._policy_version = policy_version
        self._group_size = group_size
        self.finished: list[str] = []

    async def generate(self, request_id, token_ids, *, max_tokens=None) -> Completion:
        for _ in range(self._group_size - _sibling_index(request_id)):
            await asyncio.sleep(0)
        self.finished.append(request_id)
        return _completion_from_request_id(request_id, policy_version=self._policy_version)


class _ParkedGateGenerator:
    """Deterministic pacing: ``fast_indexes`` return after one tick, the rest park.

    Parked siblings wait forever and record their cancellation, letting the
    tests prove that an aborted group cancels all of its inflight siblings.
    """

    def __init__(
        self,
        group_size: int,
        *,
        fast_indexes: tuple[int, ...] = (),
        policy_version: int = _POLICY_VERSION,
    ) -> None:
        self._policy_version = policy_version
        self._group_size = group_size
        self._fast_indexes = frozenset(fast_indexes)
        self.calls: list[tuple[str, tuple[int, ...]]] = []
        self.parked: list[str] = []
        self.cancelled: list[str] = []
        self.completed: list[str] = []
        self._started = 0
        self.all_started = asyncio.Event()

    async def generate(self, request_id, token_ids, *, max_tokens=None) -> Completion:
        self.calls.append((request_id, tuple(token_ids)))
        self._started += 1
        if self._started == self._group_size:
            self.all_started.set()
        if _sibling_index(request_id) in self._fast_indexes:
            await asyncio.sleep(0)
            self.completed.append(request_id)
            return _completion_from_request_id(request_id, policy_version=self._policy_version)
        self.parked.append(request_id)
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled.append(request_id)
            raise


class _RecordingRubric:
    """Rubric double: records (sample, completion) calls, rewards the first token id."""

    def __init__(self) -> None:
        self.calls: list[tuple[Sample, Completion]] = []

    def __call__(self, sample, completion):
        self.calls.append((sample, completion))
        return RubricOutput(reward=completion.token_ids[0] / 1000.0)


# ---------------------------------------------------------------------------
# KimiVLRenderer contract
# ---------------------------------------------------------------------------

def test_kimi_vl_renderer_exposes_kimi_stop_token_ids():
    renderer = _renderer()
    assert renderer.stop_token_ids == (163586,)


def test_kimi_vl_renderer_render_prompt_returns_deterministic_tuple_of_ints():
    renderer = _renderer()
    messages = _sample().messages
    prompt_ids = renderer.render_prompt(messages)
    assert isinstance(prompt_ids, tuple)
    assert prompt_ids
    assert all(isinstance(token_id, int) and not isinstance(token_id, bool) for token_id in prompt_ids)
    assert renderer.render_prompt(messages) == prompt_ids


def test_kimi_vl_renderer_detokenize_returns_text():
    renderer = _renderer()
    assert isinstance(renderer.detokenize((60, 61)), str)


# ---------------------------------------------------------------------------
# RolloutService group semantics
# ---------------------------------------------------------------------------

def test_run_group_returns_one_group_with_group_size_siblings():
    async def exercise():
        service = RolloutService(_renderer(), _FakeGenerator(), _single_turn_rollout, _RecordingRubric())
        return await service.run_group(_sample(), "g1", _GROUP_SIZE, _POLICY_VERSION)

    group = asyncio.run(exercise())
    assert isinstance(group, RolloutGroup)
    assert group.group_id == "g1"
    assert group.sample_id == "s1"
    assert len(group.rollouts) == _GROUP_SIZE
    for rollout in group.rollouts:
        assert rollout.sample_id == "s1"
        assert rollout.policy_version == _POLICY_VERSION
        assert rollout.status is RolloutStatus.COMPLETED
        assert len(rollout.turns) == 1


def test_renderer_prompt_ids_reach_generator_and_turn_verbatim():
    async def exercise():
        renderer = _renderer()
        generator = _FakeGenerator()
        service = RolloutService(renderer, generator, _single_turn_rollout, _RecordingRubric())
        sample = _sample()
        expected_prompt_ids = renderer.render_prompt(sample.messages)
        group = await service.run_group(sample, "g1", _GROUP_SIZE, _POLICY_VERSION)
        return generator, group, expected_prompt_ids

    generator, group, expected_prompt_ids = asyncio.run(exercise())
    assert len(generator.calls) == _GROUP_SIZE
    request_ids = [request_id for request_id, _ in generator.calls]
    assert len(set(request_ids)) == _GROUP_SIZE
    for index, (request_id, token_ids) in enumerate(generator.calls):
        assert token_ids == expected_prompt_ids
        turn = group.rollouts[index].turns[0]
        assert turn.prompt_token_ids == expected_prompt_ids
        assert turn.completion.request_id == request_id


def test_request_ids_are_unique_across_groups():
    async def exercise():
        generator = _FakeGenerator()
        service = RolloutService(_renderer(), generator, _single_turn_rollout, _RecordingRubric())
        sample = _sample()
        await service.run_group(sample, "g1", _GROUP_SIZE, _POLICY_VERSION)
        await service.run_group(sample, "g2", _GROUP_SIZE, _POLICY_VERSION)
        return generator

    generator = asyncio.run(exercise())
    request_ids = [request_id for request_id, _ in generator.calls]
    assert len(request_ids) == 2 * _GROUP_SIZE
    assert len(set(request_ids)) == len(request_ids)


def test_siblings_keep_original_tokens_logprobs_and_score_independently():
    async def exercise():
        generator = _FakeGenerator()
        rubric = _RecordingRubric()
        service = RolloutService(_renderer(), generator, _single_turn_rollout, rubric)
        sample = _sample()
        group = await service.run_group(sample, "g1", _GROUP_SIZE, _POLICY_VERSION)
        return generator, rubric, group, sample

    generator, rubric, group, sample = asyncio.run(exercise())
    # The turn carries the very completion object the generator returned:
    # original sampled token ids and behavior logprobs, never re-rendered.
    for index, rollout in enumerate(group.rollouts):
        turn_completion = rollout.turns[0].completion
        assert turn_completion is generator.completions[index]
        assert turn_completion.token_ids == (900 + index + 1, 17)
        assert turn_completion.behavior_logprobs == (-0.2 - (index + 1) / 100.0, -0.31)
    assert len({completion.token_ids for completion in generator.completions}) == _GROUP_SIZE
    # The rubric ran once per sibling, independently, on the original completion.
    assert len(rubric.calls) == _GROUP_SIZE
    for index, (scored_sample, scored_completion) in enumerate(rubric.calls):
        assert scored_sample is sample
        assert scored_completion is generator.completions[index]
        assert group.rollouts[index].reward.reward == (900 + index + 1) / 1000.0


def test_policy_version_mismatch_fails_loud():
    async def exercise():
        stale_generator = _FakeGenerator(policy_version=_POLICY_VERSION + 1)
        service = RolloutService(_renderer(), stale_generator, _single_turn_rollout, _RecordingRubric())
        return await service.run_group(_sample(), "g1", _GROUP_SIZE, _POLICY_VERSION)

    with pytest.raises(ValueError, match="policy_version"):
        asyncio.run(exercise())


def test_rubric_exceptions_propagate_instead_of_becoming_rewards():
    async def exercise():
        def exploding_rubric(sample, completion):
            raise RuntimeError("rubric-boom")

        service = RolloutService(_renderer(), _FakeGenerator(), _single_turn_rollout, exploding_rubric)
        return await service.run_group(_sample(), "g1", _GROUP_SIZE, _POLICY_VERSION)

    with pytest.raises(RuntimeError, match="rubric-boom"):
        asyncio.run(exercise())


@pytest.mark.parametrize("group_size", (0, -1, 2.5, "2", True))
def test_run_group_rejects_invalid_group_size_before_generating(group_size):
    generator = _FakeGenerator()
    service = RolloutService(_renderer(), generator, _single_turn_rollout, _RecordingRubric())

    async def exercise():
        return await service.run_group(_sample(), "g1", group_size, _POLICY_VERSION)

    with pytest.raises(ValueError, match="group_size"):
        asyncio.run(exercise())
    assert generator.calls == []


def test_external_cancellation_propagates():
    async def exercise():
        started = asyncio.Event()

        class _BlockingGenerator:
            def __init__(self) -> None:
                self.calls = []

            async def generate(self, request_id, token_ids, *, max_tokens=None):
                self.calls.append((request_id, tuple(token_ids)))
                started.set()
                await asyncio.Event().wait()  # released only by external cancellation

        service = RolloutService(_renderer(), _BlockingGenerator(), _single_turn_rollout, _RecordingRubric())
        task = asyncio.create_task(service.run_group(_sample(), "g-cancel", 3, _POLICY_VERSION))
        await started.wait()
        task.cancel()
        await task

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(exercise())


def test_close_is_idempotent_and_terminal():
    async def exercise():
        service = RolloutService(_renderer(), _FakeGenerator(), _single_turn_rollout, _RecordingRubric())
        await service.close()
        await service.close()  # idempotent: second close is a no-op
        return service

    service = asyncio.run(exercise())
    with pytest.raises(RuntimeError, match="closed"):
        asyncio.run(service.run_group(_sample(), "g1", _GROUP_SIZE, _POLICY_VERSION))


def test_run_group_uses_default_function_env_config_when_omitted():
    async def exercise():
        service = RolloutService(_renderer(), _FakeGenerator(), _single_turn_rollout, _RecordingRubric())
        return await service.run_group(_sample(), "g1", _GROUP_SIZE, _POLICY_VERSION)

    group = asyncio.run(exercise())
    assert len(group.rollouts) == _GROUP_SIZE
    assert all(rollout.status is RolloutStatus.COMPLETED for rollout in group.rollouts)


def test_run_group_runs_with_explicit_function_env_config():
    async def exercise():
        config = FunctionEnvConfig()
        service = RolloutService(
            _renderer(), _FakeGenerator(), _single_turn_rollout, _RecordingRubric(), config=config
        )
        return await service.run_group(_sample(), "g1", _GROUP_SIZE, _POLICY_VERSION)

    group = asyncio.run(exercise())
    assert len(group.rollouts) == _GROUP_SIZE


# ---------------------------------------------------------------------------
# RolloutService bounded concurrency (max_concurrent_rollouts)
# ---------------------------------------------------------------------------

_GROUP16 = 16


def test_run_group_with_cap_16_runs_all_siblings_concurrently():
    async def exercise():
        tracker = _ConcurrencyTrackingGenerator()
        service = RolloutService(
            _renderer(),
            tracker,
            _single_turn_rollout,
            _RecordingRubric(),
            max_concurrent_rollouts=_GROUP16,
        )
        group = await service.run_group(_sample(), "g1", _GROUP16, _POLICY_VERSION)
        return tracker, group

    tracker, group = asyncio.run(exercise())
    assert len(group.rollouts) == _GROUP16
    assert all(rollout.status is RolloutStatus.COMPLETED for rollout in group.rollouts)
    assert len(tracker.calls) == _GROUP16
    # True overlap: every sibling was in flight before any sibling finished.
    assert tracker.max_in_flight == _GROUP16
    # Request ids were still allocated in sibling order before task creation.
    assert [_sibling_index(request_id) for request_id in tracker.started] == list(range(_GROUP16))


def test_run_group_with_cap_4_bounds_peak_concurrency_and_completes_all():
    async def exercise():
        tracker = _ConcurrencyTrackingGenerator()
        service = RolloutService(
            _renderer(),
            tracker,
            _single_turn_rollout,
            _RecordingRubric(),
            max_concurrent_rollouts=4,
        )
        group = await service.run_group(_sample(), "g1", _GROUP16, _POLICY_VERSION)
        return tracker, group

    tracker, group = asyncio.run(exercise())
    assert len(tracker.calls) == _GROUP16
    # More than one sibling in flight (not serial), never more than the cap.
    assert 2 <= tracker.max_in_flight <= 4
    assert len(group.rollouts) == _GROUP16
    assert all(rollout.status is RolloutStatus.COMPLETED for rollout in group.rollouts)


def test_results_stay_in_sibling_order_when_completions_finish_in_reverse():
    async def exercise():
        generator = _ReverseFinishGenerator(_GROUP16)
        service = RolloutService(
            _renderer(),
            generator,
            _single_turn_rollout,
            _RecordingRubric(),
            max_concurrent_rollouts=_GROUP16,
        )
        group = await service.run_group(_sample(), "g1", _GROUP16, _POLICY_VERSION)
        return generator, group

    generator, group = asyncio.run(exercise())
    # The exercise really finished siblings last-to-first.
    assert [_sibling_index(request_id) for request_id in generator.finished] == list(
        range(_GROUP16 - 1, -1, -1)
    )
    assert len(group.rollouts) == _GROUP16
    for index, rollout in enumerate(group.rollouts):
        assert rollout.status is RolloutStatus.COMPLETED
        completion = rollout.turns[0].completion
        assert _sibling_index(completion.request_id) == index
        assert completion.token_ids == (900 + index + 1, 17)
        assert rollout.reward.reward == (900 + index + 1) / 1000.0


def test_external_cancellation_cancels_all_inflight_siblings():
    async def exercise():
        generator = _ParkedGateGenerator(_GROUP16)
        service = RolloutService(
            _renderer(),
            generator,
            _single_turn_rollout,
            _RecordingRubric(),
            max_concurrent_rollouts=_GROUP16,
        )
        task = asyncio.create_task(service.run_group(_sample(), "g-cancel", _GROUP16, _POLICY_VERSION))
        await asyncio.wait_for(generator.all_started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        # Cancellation already propagated here: the service itself must have
        # cancelled every inflight sibling before run_group unwound.
        assert len(generator.calls) == _GROUP16
        assert generator.completed == []
        assert sorted(generator.cancelled) == sorted(request_id for request_id, _ in generator.calls)

    asyncio.run(exercise())


def test_rubric_exception_cancels_inflight_siblings_and_propagates():
    async def exercise():
        generator = _ParkedGateGenerator(_GROUP16, fast_indexes=(0,))

        def picky_rubric(sample, completion):
            if _sibling_index(completion.request_id) == 0:
                raise RuntimeError("rubric-boom")
            return RubricOutput(reward=1.0)

        service = RolloutService(
            _renderer(),
            generator,
            _single_turn_rollout,
            picky_rubric,
            max_concurrent_rollouts=_GROUP16,
        )
        with pytest.raises(RuntimeError, match="rubric-boom"):
            await service.run_group(_sample(), "g1", _GROUP16, _POLICY_VERSION)
        # run_group already raised: every parked sibling must have been
        # cancelled by the service itself, not by event-loop teardown.
        assert len(generator.completed) == 1
        parked = sorted(generator.parked)
        assert len(parked) == _GROUP16 - 1
        assert sorted(generator.cancelled) == parked

    asyncio.run(exercise())


@pytest.mark.parametrize("cap", (0, -1, 2.5, "4", True))
def test_invalid_max_concurrent_rollouts_rejected_before_any_generation(cap):
    generator = _FakeGenerator()
    with pytest.raises(ValueError, match="max_concurrent_rollouts"):
        RolloutService(
            _renderer(),
            generator,
            _single_turn_rollout,
            _RecordingRubric(),
            max_concurrent_rollouts=cap,
        )
    assert generator.calls == []


@pytest.mark.parametrize("cap", (None, 1))
def test_max_concurrent_rollouts_none_and_one_stay_serial(cap):
    async def exercise():
        tracker = _ConcurrencyTrackingGenerator()
        service = RolloutService(
            _renderer(),
            tracker,
            _single_turn_rollout,
            _RecordingRubric(),
            max_concurrent_rollouts=cap,
        )
        group = await service.run_group(_sample(), "g1", _GROUP_SIZE, _POLICY_VERSION)
        return tracker, group

    tracker, group = asyncio.run(exercise())
    assert tracker.max_in_flight == 1
    assert len(group.rollouts) == _GROUP_SIZE
    assert all(rollout.status is RolloutStatus.COMPLETED for rollout in group.rollouts)


# ---------------------------------------------------------------------------
# RolloutService prompt budget (max_prompt_tokens)
# ---------------------------------------------------------------------------


def _rendered_prompt_length() -> int:
    return len(_renderer().render_prompt(_sample().messages))


@pytest.mark.parametrize("budget", (0, -1, 2.5, "128", True))
def test_invalid_max_prompt_tokens_rejected_before_any_generation(budget):
    generator = _FakeGenerator()
    with pytest.raises(ValueError, match="max_prompt_tokens"):
        RolloutService(
            _renderer(),
            generator,
            _single_turn_rollout,
            _RecordingRubric(),
            max_prompt_tokens=budget,
        )
    assert generator.calls == []


def test_max_prompt_tokens_is_keyword_only():
    generator = _FakeGenerator()
    with pytest.raises(TypeError):
        RolloutService(
            _renderer(),
            generator,
            _single_turn_rollout,
            _RecordingRubric(),
            None,
            None,
            128,
        )
    assert generator.calls == []


@pytest.mark.parametrize("budget", (None, 1_000_000))
def test_prompt_within_budget_or_unconstrained_keeps_real_generation(budget):
    async def exercise():
        generator = _FakeGenerator()
        rubric = _RecordingRubric()
        service = RolloutService(
            _renderer(),
            generator,
            _single_turn_rollout,
            rubric,
            max_prompt_tokens=budget,
        )
        group = await service.run_group(_sample(), "g1", _GROUP_SIZE, _POLICY_VERSION)
        return generator, rubric, group

    generator, rubric, group = asyncio.run(exercise())
    assert len(generator.calls) == _GROUP_SIZE
    assert len(rubric.calls) == _GROUP_SIZE
    assert len(group.rollouts) == _GROUP_SIZE
    for index, rollout in enumerate(group.rollouts):
        assert rollout.status is RolloutStatus.COMPLETED
        assert rollout.turns[0].completion.request_id is not None
        assert rollout.reward.reward == (900 + index + 1) / 1000.0


def test_prompt_exactly_at_budget_still_generates_every_sibling():
    async def exercise():
        budget = _rendered_prompt_length()
        generator = _FakeGenerator()
        rubric = _RecordingRubric()
        service = RolloutService(
            _renderer(),
            generator,
            _single_turn_rollout,
            rubric,
            max_prompt_tokens=budget,
        )
        group = await service.run_group(_sample(), "g1", _GROUP_SIZE, _POLICY_VERSION)
        return generator, rubric, group

    generator, rubric, group = asyncio.run(exercise())
    assert len(generator.calls) == _GROUP_SIZE
    assert len(rubric.calls) == _GROUP_SIZE
    assert all(rollout.status is RolloutStatus.COMPLETED for rollout in group.rollouts)


def test_prompt_one_over_budget_rejects_every_sibling_before_generating():
    async def exercise():
        budget = _rendered_prompt_length() - 1
        generator = _FakeGenerator()
        rubric = _RecordingRubric()
        service = RolloutService(
            _renderer(),
            generator,
            _single_turn_rollout,
            rubric,
            max_prompt_tokens=budget,
        )
        group = await service.run_group(_sample(), "g1", _GROUP_SIZE, _POLICY_VERSION)
        return generator, rubric, group

    generator, rubric, group = asyncio.run(exercise())
    assert group.group_id == "g1"
    assert group.sample_id == "s1"
    assert len(group.rollouts) == _GROUP_SIZE
    for rollout in group.rollouts:
        assert rollout.status is RolloutStatus.FIRST_PROMPT_TOO_LONG
        assert rollout.status.is_trainable is False
        assert rollout.turns == ()
        assert rollout.reward is None
        assert rollout.sample_id == "s1"
        assert rollout.policy_version == _POLICY_VERSION
    # Rejection is a preflight decision: no sibling is generated or scored,
    # and no reward is fabricated for a reward gate.
    assert generator.calls == []
    assert rubric.calls == []


def test_over_budget_group_with_parallel_cap_makes_zero_generator_calls():
    async def exercise():
        generator = _ConcurrencyTrackingGenerator()
        service = RolloutService(
            _renderer(),
            generator,
            _single_turn_rollout,
            _RecordingRubric(),
            max_concurrent_rollouts=_GROUP16,
            max_prompt_tokens=1,
        )
        group = await service.run_group(_sample(), "g1", _GROUP16, _POLICY_VERSION)
        return generator, group

    generator, group = asyncio.run(exercise())
    assert generator.calls == []
    assert generator.max_in_flight == 0
    assert len(group.rollouts) == _GROUP16
    assert all(rollout.status is RolloutStatus.FIRST_PROMPT_TOO_LONG for rollout in group.rollouts)


def test_over_budget_group_consumes_no_request_ids():
    async def exercise():
        renderer = _renderer()
        short_sample = _sample()
        long_sample = Sample(
            sample_id="s-long",
            messages=({"role": "user", "content": "1+1?" * 100},),
            metadata={"answer": "2"},
        )
        budget = len(renderer.render_prompt(short_sample.messages))
        assert len(renderer.render_prompt(long_sample.messages)) > budget
        generator = _FakeGenerator()
        service = RolloutService(
            renderer,
            generator,
            _single_turn_rollout,
            _RecordingRubric(),
            max_prompt_tokens=budget,
        )
        # A preflight-rejected group allocates no request ids, so the next
        # real group's ids are exactly the first allocations in sibling order.
        rejected = await service.run_group(long_sample, "g1", _GROUP_SIZE, _POLICY_VERSION)
        group = await service.run_group(short_sample, "g2", _GROUP_SIZE, _POLICY_VERSION)
        return generator, rejected, group

    generator, rejected, group = asyncio.run(exercise())
    assert all(rollout.status is RolloutStatus.FIRST_PROMPT_TOO_LONG for rollout in rejected.rollouts)
    assert len(generator.calls) == _GROUP_SIZE
    request_ids = [request_id for request_id, _ in generator.calls]
    assert request_ids == [f"g2-{index}-{index + 1}" for index in range(_GROUP_SIZE)]
    assert all(rollout.status is RolloutStatus.COMPLETED for rollout in group.rollouts)


# ---------------------------------------------------------------------------
# RolloutService group rubric (keyword-only group_reward_fn)
# ---------------------------------------------------------------------------


def test_group_scorer_runs_once_after_parallel_siblings_in_input_order():
    async def exercise():
        calls = []

        def score_group(sample, rollouts):
            calls.append(tuple(rollout.turns[-1].completion.token_ids[0] for rollout in rollouts))
            return tuple(float(index) for index in range(len(rollouts)))

        from titaninfra.rl.rubrics.composed import GroupRewardFn, ResolvedGroupTerm

        service = RolloutService(
            _renderer(),
            _ReverseFinishGenerator(2, policy_version=0),
            reward_fn=None,
            config=FunctionEnvConfig(),
            group_reward_fn=GroupRewardFn(
                group=ResolvedGroupTerm(path="pkg:rank", fn=score_group, weight=1.0),
                term_weight_sum=0.0,
            ),
            max_concurrent_rollouts=2,
        )
        group = await service.run_group(_sample(), "g1", 2, 0)
        assert calls == [(901, 902)]
        assert tuple(rollout.reward.reward for rollout in group.rollouts) == (0.0, 1.0)

    asyncio.run(exercise())


def test_group_scorer_runs_once_after_all_serial_siblings():
    async def exercise():
        from titaninfra.rl.rubrics.composed import GroupRewardFn, ResolvedGroupTerm

        generator = _FakeGenerator()
        calls = []

        def score_group(sample, rollouts):
            # The scorer runs exactly once, after every sibling generated.
            calls.append(
                (len(generator.calls), tuple(rollout.turns[-1].completion.token_ids[0] for rollout in rollouts))
            )
            return tuple(float(index) for index in range(len(rollouts)))

        service = RolloutService(
            _renderer(),
            generator,
            _single_turn_rollout,
            None,
            group_reward_fn=GroupRewardFn(
                group=ResolvedGroupTerm(path="pkg:rank", fn=score_group, weight=1.0),
                term_weight_sum=0.0,
            ),
        )
        group = await service.run_group(_sample(), "g1", 2, _POLICY_VERSION)
        return calls, group

    calls, group = asyncio.run(exercise())
    assert calls == [(2, (901, 902))]
    assert tuple(rollout.reward.reward for rollout in group.rollouts) == (0.0, 1.0)


def test_group_scorer_merges_with_per_sibling_composite_terms():
    async def exercise():
        from titaninfra.rl.rubrics.composed import (
            ComposedRewardFn,
            GroupRewardFn,
            ResolvedGroupTerm,
            ResolvedRewardTerm,
        )

        composed = ComposedRewardFn((
            ResolvedRewardTerm(path="pkg:acc", fn=lambda sample, completion: 1.0, weight=1.0),
        ))
        group_fn = GroupRewardFn(
            group=ResolvedGroupTerm(
                path="pkg:rank",
                fn=lambda sample, rollouts: tuple(0.5 * index for index in range(len(rollouts))),
                weight=1.0,
            ),
            term_weight_sum=1.0,
        )
        service = RolloutService(
            _renderer(),
            _FakeGenerator(),
            _single_turn_rollout,
            composed,
            group_reward_fn=group_fn,
        )
        return await service.run_group(_sample(), "g1", 2, _POLICY_VERSION)

    group = asyncio.run(exercise())
    # alpha = beta = 0.5 over the sibling composite reward (1.0) and the group
    # reward (0.0 / 0.5), merged per sibling in input order.
    assert group.rollouts[0].reward.reward == 0.5 * 1.0 + 0.5 * 0.0
    assert group.rollouts[1].reward.reward == 0.5 * 1.0 + 0.5 * 0.5
    assert group.rollouts[0].reward.breakdown["weights"] == {"pkg:acc": 0.5, "pkg:rank": 0.5}
    assert group.rollouts[1].reward.breakdown["group"] == {"fn": "pkg:rank", "reward": 0.5, "breakdown": {}}


class _InfraFailGenerator:
    """Completes every sibling except the chosen indexes, which hit an infra error."""

    def __init__(self, fail_indexes, *, policy_version: int = _POLICY_VERSION) -> None:
        self._fail_indexes = frozenset(fail_indexes)
        self._policy_version = policy_version
        self.calls: list[tuple[str, tuple[int, ...]]] = []

    async def generate(self, request_id, token_ids, *, max_tokens=None) -> Completion:
        self.calls.append((request_id, tuple(token_ids)))
        if _sibling_index(request_id) in self._fail_indexes:
            raise RuntimeError("generator-boom")
        return _completion_from_request_id(request_id, policy_version=self._policy_version)


def test_group_scorer_writes_none_for_an_infrastructure_sibling():
    async def exercise():
        from titaninfra.rl.rubrics.composed import GroupRewardFn, ResolvedGroupTerm

        calls = []

        def score_group(sample, rollouts):
            calls.append(tuple(rollout.turns[-1].completion.token_ids[0] for rollout in rollouts))
            return tuple(1.0 for _ in rollouts)

        service = RolloutService(
            _renderer(),
            _InfraFailGenerator((1,)),
            _single_turn_rollout,
            None,
            group_reward_fn=GroupRewardFn(
                group=ResolvedGroupTerm(path="pkg:rank", fn=score_group, weight=1.0),
                term_weight_sum=0.0,
            ),
        )
        group = await service.run_group(_sample(), "g1", 2, _POLICY_VERSION)
        return calls, group

    calls, group = asyncio.run(exercise())
    assert calls == [(901,)]
    assert group.rollouts[0].status is RolloutStatus.COMPLETED
    assert group.rollouts[0].reward.reward == 1.0
    # The infra sibling keeps no reward: the group output for it is None.
    assert group.rollouts[1].status is RolloutStatus.ERROR_INFRA
    assert group.rollouts[1].reward is None


def test_group_rank_keeps_task_failures_and_excludes_budget_cut_siblings():
    from dataclasses import replace

    from titaninfra.rl.rubrics.composed import GroupRewardFn, ResolvedGroupTerm

    class CutGenerator(_FakeGenerator):
        async def generate(self, request_id, token_ids, **kwargs):
            completion = await super().generate(request_id, token_ids, **kwargs)
            index = _sibling_index(request_id)
            if index == 1:
                return replace(completion, finish_reason="parse_error")
            if index == 2:
                return replace(completion, finish_reason="length")
            return completion

    calls = []

    def rank(sample, rollouts):
        calls.append(tuple(_sibling_index(r.turns[-1].completion.request_id) for r in rollouts))
        return (1.0, -1.0)

    service = RolloutService(
        _renderer(),
        CutGenerator(),
        _single_turn_rollout,
        None,
        group_reward_fn=GroupRewardFn(
            group=ResolvedGroupTerm(path="pkg:rank", fn=rank, weight=1.0), term_weight_sum=0.0,
        ),
    )
    group = asyncio.run(service.run_group(_sample(), "g1", 3, _POLICY_VERSION))

    assert calls == [(0, 1)]
    assert group.candidate_indices == (0, 1)
    assert tuple(rollout.reward.reward if rollout.reward else None for rollout in group.rollouts) == (1.0, -1.0, None)
    assert group.rollouts[1].status is RolloutStatus.ERROR_PARSE
    assert group.rollouts[2].has_length_finish


def test_later_non_scoreable_sibling_preserves_earlier_group_rewards():
    from titaninfra.rl.rubrics.composed import GroupRewardFn, ResolvedGroupTerm, is_group_candidate

    calls = []

    def rank(sample, rollouts):
        calls.append(tuple(_sibling_index(r.turns[-1].completion.request_id) for r in rollouts))
        return (1.0, -1.0)

    service = RolloutService(
        _renderer(), _InfraFailGenerator((2,)), _single_turn_rollout, None,
        group_reward_fn=GroupRewardFn(
            group=ResolvedGroupTerm(path="pkg:rank", fn=rank, weight=1.0), term_weight_sum=0.0,
        ),
    )
    group = asyncio.run(service.run_group(_sample(), "g1", 3, _POLICY_VERSION))

    assert calls == [(0, 1)]
    assert tuple(rollout.reward.reward if rollout.reward else None for rollout in group.rollouts) == (1.0, -1.0, None)
    assert [is_group_candidate(rollout) for rollout in group.rollouts] == [True, True, False]


def test_group_scorer_rejects_wrong_output_count():
    async def exercise():
        from titaninfra.rl.rubrics.composed import GroupRewardFn, ResolvedGroupTerm

        service = RolloutService(
            _renderer(),
            _FakeGenerator(),
            _single_turn_rollout,
            None,
            group_reward_fn=GroupRewardFn(
                group=ResolvedGroupTerm(path="pkg:rank", fn=lambda sample, rollouts: (0.0,), weight=1.0),
                term_weight_sum=0.0,
            ),
        )
        return await service.run_group(_sample(), "g1", 2, _POLICY_VERSION)

    with pytest.raises(ValueError, match="outputs"):
        asyncio.run(exercise())


def test_group_scorer_not_called_when_no_sibling_is_scoreable():
    async def exercise():
        from titaninfra.rl.rubrics.composed import GroupRewardFn, ResolvedGroupTerm

        calls = []

        def score_group(sample, rollouts):
            calls.append(rollouts)
            return tuple(1.0 for _ in rollouts)

        service = RolloutService(
            _renderer(),
            _InfraFailGenerator((0, 1)),
            _single_turn_rollout,
            None,
            group_reward_fn=GroupRewardFn(
                group=ResolvedGroupTerm(path="pkg:rank", fn=score_group, weight=1.0),
                term_weight_sum=0.0,
            ),
        )
        group = await service.run_group(_sample(), "g1", 2, _POLICY_VERSION)
        return calls, group

    calls, group = asyncio.run(exercise())
    # Every sibling failed on infra: no scoreable sibling exists, so the
    # scorer is never invoked and no reward is fabricated.
    assert calls == []
    assert all(rollout.status is RolloutStatus.ERROR_INFRA for rollout in group.rollouts)
    assert all(rollout.reward is None for rollout in group.rollouts)


def test_group_scorer_exception_propagates_out_of_run_group():
    async def exercise():
        from titaninfra.rl.rubrics.composed import GroupRewardFn, ResolvedGroupTerm

        def exploding_group(sample, rollouts):
            raise RuntimeError("group-boom")

        service = RolloutService(
            _renderer(),
            _FakeGenerator(),
            _single_turn_rollout,
            None,
            group_reward_fn=GroupRewardFn(
                group=ResolvedGroupTerm(path="pkg:rank", fn=exploding_group, weight=1.0),
                term_weight_sum=0.0,
            ),
        )
        return await service.run_group(_sample(), "g1", 2, _POLICY_VERSION)

    with pytest.raises(RuntimeError, match="group-boom"):
        asyncio.run(exercise())


def test_group_scorer_rewards_are_identical_for_serial_and_parallel_groups():
    async def exercise():
        from titaninfra.rl.rubrics.composed import GroupRewardFn, ResolvedGroupTerm

        def make_group_fn():
            return GroupRewardFn(
                group=ResolvedGroupTerm(
                    path="pkg:rank",
                    fn=lambda sample, rollouts: tuple(0.5 * index for index in range(len(rollouts))),
                    weight=1.0,
                ),
                term_weight_sum=0.0,
            )

        serial_service = RolloutService(
            _renderer(), _FakeGenerator(), _single_turn_rollout, None, group_reward_fn=make_group_fn()
        )
        parallel_service = RolloutService(
            _renderer(),
            _ReverseFinishGenerator(_GROUP_SIZE),
            _single_turn_rollout,
            None,
            group_reward_fn=make_group_fn(),
            max_concurrent_rollouts=_GROUP_SIZE,
        )
        serial_group = await serial_service.run_group(_sample(), "g1", _GROUP_SIZE, _POLICY_VERSION)
        parallel_group = await parallel_service.run_group(_sample(), "g2", _GROUP_SIZE, _POLICY_VERSION)
        return serial_group, parallel_group

    serial_group, parallel_group = asyncio.run(exercise())
    serial_rewards = tuple((rollout.reward.reward, rollout.reward.breakdown) for rollout in serial_group.rollouts)
    parallel_rewards = tuple((rollout.reward.reward, rollout.reward.breakdown) for rollout in parallel_group.rollouts)
    assert serial_rewards == parallel_rewards


def test_group_scorer_not_called_when_group_is_rejected_before_generation():
    async def exercise():
        from titaninfra.rl.rubrics.composed import GroupRewardFn, ResolvedGroupTerm

        calls = []

        def score_group(sample, rollouts):
            calls.append(rollouts)
            return tuple(1.0 for _ in rollouts)

        service = RolloutService(
            _renderer(),
            _FakeGenerator(),
            _single_turn_rollout,
            _RecordingRubric(),
            max_prompt_tokens=1,
            group_reward_fn=GroupRewardFn(
                group=ResolvedGroupTerm(path="pkg:rank", fn=score_group, weight=1.0),
                term_weight_sum=0.0,
            ),
        )
        group = await service.run_group(_sample(), "g1", _GROUP_SIZE, _POLICY_VERSION)
        return calls, group

    calls, group = asyncio.run(exercise())
    assert calls == []
    assert all(rollout.status is RolloutStatus.FIRST_PROMPT_TOO_LONG for rollout in group.rollouts)
    assert all(rollout.reward is None for rollout in group.rollouts)


# ---------------------------------------------------------------------------
# Backend dependency boundary
# ---------------------------------------------------------------------------

def _banned_imports(tree):
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in _BANNED_ROOT_MODULES:
                    found.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                continue  # relative import; root module is this package itself
            if node.module.split(".")[0] in _BANNED_ROOT_MODULES:
                found.append((node.lineno, node.module))
    return found


@pytest.mark.parametrize(
    "relative",
    ("environments/renderer.py", "services/rollout.py", "environments/message.py"),
)
def test_rollout_modules_have_no_backend_imports(relative):
    path = _REPO_ROOT / "titaninfra" / "rl" / relative
    if not path.is_file():
        pytest.skip(f"{relative} not implemented yet")
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    violations = [
        f"{path.relative_to(_REPO_ROOT)}:{lineno}: {name}"
        for lineno, name in _banned_imports(tree)
    ]
    assert not violations, "Banned backend imports in the rollout path:\n" + "\n".join(violations)


# ---------------------------------------------------------------------------
# RolloutService message path (environment_factory / run_message_rollout)
# ---------------------------------------------------------------------------

_IM_END_ID = 163586
_SPECIAL_IDS = {
    "<|im_system|>": 163580,
    "<|im_user|>": 163581,
    "<|im_assistant|>": 163582,
    "<|im_middle|>": 163583,
    "<|im_end|>": _IM_END_ID,
}


class _SpecialAwareTokenizer:
    """Special-token-aware Kimi-VL tokenizer double (mirrors the message-env
    contract): special tokens encode to their family ids, other characters to
    ``ord(character)``, and ``decode`` inverts the mapping, so an assistant
    completion re-encodes to exactly the ids it sampled — the property the
    second-turn bridge EXTEND check relies on."""

    eos_token_id = 163585

    def convert_tokens_to_ids(self, token):
        return _SPECIAL_IDS.get(token)

    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        pattern = "(" + "|".join(re.escape(token) for token in _SPECIAL_IDS) + ")"
        ids = []
        for part in re.split(pattern, text):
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


def _message_renderer() -> KimiVLRenderer:
    return KimiVLRenderer(_SpecialAwareTokenizer())


def _add_tool(arguments):
    return str(arguments["a"] + arguments["b"])


class _RecordingToolEnv(LocalToolEnv):
    """``LocalToolEnv`` double answering ``a + b`` tool calls while recording
    its lifecycle, so the tests can prove one fresh instance per sibling."""

    def __init__(self) -> None:
        super().__init__("calculator", _add_tool)
        self.init_calls = 0
        self.close_calls = 0

    async def init(self, env_input):
        self.init_calls += 1
        return await super().init(env_input)

    async def close(self) -> None:
        self.close_calls += 1
        await super().close()


def _env_factory(registry, env_cls=_RecordingToolEnv):
    """Factory returning a fresh recording env, mirroring the trusted
    ``module:attr`` factory contract resolved on the rollout worker."""

    def factory() -> _RecordingToolEnv:
        env = env_cls()
        registry.append(env)
        return env

    return factory


def _message_service(*, registry, generator, rubric=None, max_concurrent_rollouts=None, config=None, group_reward_fn=None, env_cls=_RecordingToolEnv):
    if config is None:
        config = MessageEnvironmentConfig(
            dataset="titaninfra.config:ArithmeticDatasetConfig",
            factory="tests.rl.test_rollout_service:_RecordingToolEnv",
            max_context_tokens=4096,
        )
    kwargs = {"config": config, "environment_factory": _env_factory(registry, env_cls)}
    if max_concurrent_rollouts is not None:
        kwargs["max_concurrent_rollouts"] = max_concurrent_rollouts
    if group_reward_fn is not None:
        kwargs["group_reward_fn"] = group_reward_fn
    return RolloutService(
        _message_renderer(),
        generator,
        None,
        rubric if rubric is not None else _RecordingRubric(),
        **kwargs,
    )


class _ScriptedMessageGenerator:
    """Multi-turn generator deriving every completion from the sibling index
    in the request id: turn 0 issues the tool call, every later turn answers,
    so sibling observations (and thus later-turn prompts) provably diverge
    while the shared initial prompt does not."""

    def __init__(self, tokenizer, *, policy_version: int = _POLICY_VERSION) -> None:
        self._tokenizer = tokenizer
        self._policy_version = policy_version
        self.calls: list[tuple[str, tuple[int, ...]]] = []
        self.completions: list[Completion] = []

    async def generate(self, request_id, token_ids, *, max_tokens=None) -> Completion:
        del max_tokens
        token_ids = tuple(token_ids)
        self.calls.append((request_id, token_ids))
        head, turn = request_id.rsplit("-turn-", 1)
        index = int(head.rsplit("-", 2)[-2])
        a, b = 2 + index, 3 + index
        if turn == "0":
            content = json.dumps({"name": "calculator", "arguments": {"a": a, "b": b}})
        else:
            content = f"the answer is {a + b}"
        ids = (*self._tokenizer.encode(content), _IM_END_ID)
        completion = Completion(
            token_ids=ids,
            behavior_logprobs=tuple(-0.05 for _ in ids),
            finish_reason="stop",
            policy_version=self._policy_version,
            message={"role": "assistant", "content": content},
            request_id=request_id,
        )
        self.completions.append(completion)
        return completion


class _ParkedMessageGenerator:
    """Records calls then parks forever, released only by cancellation."""

    def __init__(self, expected_calls: int) -> None:
        self.calls: list[tuple[str, tuple[int, ...]]] = []
        self._expected_calls = expected_calls
        self.all_started = asyncio.Event()

    async def generate(self, request_id, token_ids, *, max_tokens=None) -> Completion:
        del max_tokens
        self.calls.append((request_id, tuple(token_ids)))
        if len(self.calls) == self._expected_calls:
            self.all_started.set()
        await asyncio.Event().wait()
        raise AssertionError("parked generator released without cancellation")


def test_message_path_siblings_share_initial_prompt_then_diverge_on_env_observation():
    async def exercise():
        renderer = _message_renderer()
        tokenizer = renderer._tokenizer  # noqa: SLF001  (test double access)
        registry = []
        generator = _ScriptedMessageGenerator(tokenizer)
        rubric = _RecordingRubric()
        service = _message_service(registry=registry, generator=generator, rubric=rubric)
        sample = _sample()
        group = await service.run_group(sample, "g1", 2, _POLICY_VERSION)
        return renderer, registry, generator, rubric, group, sample

    renderer, registry, generator, rubric, group, sample = asyncio.run(exercise())

    # One fresh environment instance per sibling, each initialized and closed
    # exactly once (run_message_rollout owns the per-sibling lifecycle).
    assert len(registry) == 2
    assert registry[0] is not registry[1]
    assert [env.init_calls for env in registry] == [1, 1]
    assert [env.close_calls for env in registry] == [1, 1]

    assert group.group_id == "g1"
    assert len(group.rollouts) == 2
    first_prompt = renderer.render_prompt(sample.messages)
    second_prompts = []
    for index, rollout in enumerate(group.rollouts):
        assert rollout.sample_id == "s1"
        assert rollout.policy_version == _POLICY_VERSION
        assert rollout.status is RolloutStatus.COMPLETED
        assert len(rollout.turns) == 2
        turn0, turn1 = rollout.turns
        # The initial prompt is rendered once per group and shared verbatim.
        assert turn0.prompt_token_ids == first_prompt
        assert turn0.completion is generator.completions[2 * index]
        assert turn1.completion is generator.completions[2 * index + 1]
        # The second turn bridges on the sibling's own sampled history.
        expected_prefix = (*turn0.prompt_token_ids, *turn0.completion.token_ids)
        assert turn1.bridge_action is BridgeAction.EXTEND
        assert turn1.prompt_prefix_len == len(expected_prefix)
        assert turn1.prompt_token_ids[: len(expected_prefix)] == expected_prefix
        second_prompts.append(turn1.prompt_token_ids)
        # Reward evaluated independently per sibling on its own final completion.
        assert rollout.reward is not None
        assert rollout.reward.reward == turn1.completion.token_ids[0] / 1000.0

    # Sibling order is preserved in the group regardless of env divergence.
    scored = [completion.token_ids[0] for _, completion in rubric.calls]
    assert len(rubric.calls) == 2
    assert scored == [rollout.turns[-1].completion.token_ids[0] for rollout in group.rollouts]

    # Request ids carry the turn suffix, are allocated in sibling order and
    # stay unique across the whole group.
    request_ids = [request_id for request_id, _ in generator.calls]
    assert request_ids == [
        "g1-0-1-turn-0",
        "g1-0-1-turn-1",
        "g1-1-2-turn-0",
        "g1-1-2-turn-1",
    ]
    assert len(set(request_ids)) == len(request_ids)

    # The env observations diverge per sibling, and each second-turn prompt
    # carries exactly its own observation text.
    assert second_prompts[0] != second_prompts[1]
    assert "Observation: 5" in renderer.detokenize(second_prompts[0])
    assert "Observation: 7" in renderer.detokenize(second_prompts[1])


def test_message_path_one_env_instance_per_sibling_with_parallel_cap():
    async def exercise():
        registry = []
        generator = _ScriptedMessageGenerator(_SpecialAwareTokenizer())
        service = _message_service(
            registry=registry, generator=generator, max_concurrent_rollouts=2
        )
        group = await service.run_group(_sample(), "g1", 4, _POLICY_VERSION)
        return registry, generator, group

    registry, generator, group = asyncio.run(exercise())
    assert len(registry) == 4
    assert len({id(env) for env in registry}) == 4
    assert all(env.init_calls == 1 for env in registry)
    assert all(env.close_calls == 1 for env in registry)
    assert len(group.rollouts) == 4
    assert all(rollout.status is RolloutStatus.COMPLETED for rollout in group.rollouts)
    request_ids = [request_id for request_id, _ in generator.calls]
    assert len(request_ids) == 8
    assert len(set(request_ids)) == 8
    assert {request_id.rsplit("-turn-", 1)[1] for request_id in request_ids} == {"0", "1"}
    # Sibling order preserved: each rollout's turn-0 request id encodes its index.
    for index, rollout in enumerate(group.rollouts):
        assert rollout.turns[0].completion.request_id == f"g1-{index}-{index + 1}-turn-0"


def test_message_path_request_ids_stay_unique_across_groups():
    async def exercise():
        registry = []
        generator = _ScriptedMessageGenerator(_SpecialAwareTokenizer())
        service = _message_service(registry=registry, generator=generator)
        await service.run_group(_sample(), "g1", 2, _POLICY_VERSION)
        await service.run_group(_sample(), "g2", 2, _POLICY_VERSION)
        return registry, generator

    registry, generator = asyncio.run(exercise())
    request_ids = [request_id for request_id, _ in generator.calls]
    assert len(request_ids) == 8
    assert len(set(request_ids)) == 8
    assert all("-turn-" in request_id for request_id in request_ids)
    assert len(registry) == 4


class _BindRecordingToolEnv(_RecordingToolEnv):
    """Tool env double that also records the optional ``bind_session`` hook."""

    def __init__(self) -> None:
        super().__init__()
        self.bound_sessions: list = []
        self.bound_at_init: list = []

    def bind_session(self, session_id) -> None:
        self.bound_sessions.append(session_id)

    async def init(self, env_input):
        self.bound_at_init.append(tuple(self.bound_sessions))
        return await super().init(env_input)


def test_message_path_binds_the_sibling_root_request_id_before_init():
    async def exercise():
        registry = []
        generator = _ScriptedMessageGenerator(_SpecialAwareTokenizer())
        service = _message_service(
            registry=registry, generator=generator, env_cls=_BindRecordingToolEnv
        )
        group = await service.run_group(_sample(), "g1", 2, _POLICY_VERSION)
        return registry, generator, group

    registry, generator, group = asyncio.run(exercise())
    assert len(registry) == 2
    assert all(rollout.status is RolloutStatus.COMPLETED for rollout in group.rollouts)
    roots = []
    for env in registry:
        # Exactly one bind per sibling, and it ran before the env's init.
        assert len(env.bound_sessions) == 1
        assert env.bound_at_init == [tuple(env.bound_sessions)]
        roots.append(env.bound_sessions[0])
    # The bound IDs are exactly the sibling root request IDs — the generator
    # request IDs minus the "-turn-N" suffix — in sibling order, which is
    # also the generator sticky session key for the sibling.
    expected_roots = []
    for request_id, _ in generator.calls:
        root = request_id.rsplit("-turn-", 1)[0]
        if root not in expected_roots:
            expected_roots.append(root)
    assert roots == expected_roots
    assert all("-turn-" not in root for root in roots)


def test_message_path_envs_without_bind_session_run_unchanged():
    # The hook is optional: a plain env without ``bind_session`` (every
    # existing inline factory) is used exactly as before.
    async def exercise():
        registry = []
        generator = _ScriptedMessageGenerator(_SpecialAwareTokenizer())
        service = _message_service(registry=registry, generator=generator)
        group = await service.run_group(_sample(), "g1", 2, _POLICY_VERSION)
        return registry, group

    registry, group = asyncio.run(exercise())
    assert all(not hasattr(env, "bind_session") for env in registry)
    assert [env.init_calls for env in registry] == [1, 1]
    assert [env.close_calls for env in registry] == [1, 1]
    assert all(rollout.status is RolloutStatus.COMPLETED for rollout in group.rollouts)


class _ThreeTurnEnv:
    """``MessageEnv`` double answering two observations before terminating."""

    def __init__(self) -> None:
        self.init_calls = 0
        self.step_calls = 0
        self.close_calls = 0

    async def init(self, env_input):
        self.init_calls += 1
        return EnvInit(messages=tuple(env_input.messages))

    async def step(self, assistant_message):
        del assistant_message
        self.step_calls += 1
        if self.step_calls < 3:
            return EnvStep(
                messages=({"role": "user", "content": f"Observation: hop {self.step_calls}"},)
            )
        return EnvStep(done=True)

    async def close(self) -> None:
        self.close_calls += 1


@pytest.mark.parametrize("budget_delta", [0, -1])
def test_message_group_checks_and_sends_the_same_policy_filtered_prompt(budget_delta):
    from titaninfra.data.schema import HistoryAction, HistoryPolicy

    sample = Sample(
        sample_id="with-history",
        messages=(
            {"role": "user", "content": "prior question"},
            {"role": "assistant", "content": "prior answer"},
            {"role": "user", "content": "current question"},
        ),
        metadata={"answer": "5"},
    )
    policy = HistoryPolicy(per_type={"text": HistoryAction(action="drop")})
    renderer = _message_renderer()
    prompt = renderer.render_prompt(sample.messages, history_policy=policy)
    assert len(prompt) < len(renderer.render_prompt(sample.messages))
    assert "prior" not in renderer.detokenize(prompt)
    assert "current question" in renderer.detokenize(prompt)
    generator = _ScriptedMessageGenerator(_SpecialAwareTokenizer())
    registry = []
    service = RolloutService(
        renderer, generator, None, _RecordingRubric(),
        config=MessageEnvironmentConfig(
            dataset="titaninfra.config:ArithmeticDatasetConfig",
            factory="tests.rl.test_rollout_service:_RecordingToolEnv",
            max_context_tokens=4096,
            history_policy=policy,
        ),
        environment_factory=_env_factory(registry),
        max_prompt_tokens=len(prompt) + budget_delta,
    )

    group = asyncio.run(service.run_group(sample, "g1", 2, _POLICY_VERSION))

    if budget_delta < 0:
        assert all(row.status is RolloutStatus.FIRST_PROMPT_TOO_LONG for row in group.rollouts)
        assert not generator.calls and not registry
    else:
        assert [ids for key, ids in generator.calls if key.endswith("-turn-0")] == [prompt, prompt]
        assert all(row.turns[0].prompt_token_ids == prompt for row in group.rollouts)
        assert all(row.status is RolloutStatus.COMPLETED for row in group.rollouts)


def test_message_path_forwards_recipe_max_turns_to_the_rollout_config(monkeypatch):
    from titaninfra.data.schema import HistoryAction, HistoryPolicy
    from titaninfra.rl.services import rollout as rollout_module

    captured_configs = []
    history_policy = HistoryPolicy(
        per_type={"thinking": HistoryAction(action="drop")}, keep_last_n=1,
    )
    real_run_message_rollout = rollout_module.run_message_rollout

    async def _spy(*args, **kwargs):
        captured_configs.append(kwargs["config"])
        return await real_run_message_rollout(*args, **kwargs)

    monkeypatch.setattr(rollout_module, "run_message_rollout", _spy)

    async def exercise():
        registry = []
        generator = _ScriptedMessageGenerator(_SpecialAwareTokenizer())
        config = MessageEnvironmentConfig(
            dataset="titaninfra.config:ArithmeticDatasetConfig",
            factory="tests.rl.test_rollout_service:_ThreeTurnEnv",
            max_context_tokens=4096,
            max_turns=3,
            history_policy=history_policy,
        )
        service = _message_service(
            registry=registry, generator=generator, config=config, env_cls=_ThreeTurnEnv
        )
        group = await service.run_group(_sample(), "g1", 1, _POLICY_VERSION)
        return registry, generator, group

    registry, generator, group = asyncio.run(exercise())

    # The constructed MessageRolloutConfig carries the recipe's max_turns.
    assert len(captured_configs) == 1
    assert captured_configs[0].max_turns == 3
    assert captured_configs[0].history_policy == history_policy
    # Behaviorally: three generations bridge through two EXTENDs to a
    # terminal COMPLETED, and the env closes exactly once.
    assert len(group.rollouts) == 1
    rollout = group.rollouts[0]
    assert rollout.status is RolloutStatus.COMPLETED
    assert len(rollout.turns) == 3
    assert len(generator.calls) == 3
    assert [request_id for request_id, _ in generator.calls] == [
        f"g1-0-1-turn-{index}" for index in range(3)
    ]
    assert rollout.turns[1].bridge_action is BridgeAction.EXTEND
    assert rollout.turns[2].bridge_action is BridgeAction.EXTEND
    assert [env.close_calls for env in registry] == [1]


def test_message_path_external_cancellation_cancels_inflight_siblings_and_closes_envs():
    async def exercise():
        registry = []
        generator = _ParkedMessageGenerator(expected_calls=2)
        service = _message_service(registry=registry, generator=generator, max_concurrent_rollouts=2)
        task = asyncio.create_task(service.run_group(_sample(), "g-cancel", 2, _POLICY_VERSION))
        await asyncio.wait_for(generator.all_started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return registry, generator

    registry, generator = asyncio.run(exercise())
    assert len(generator.calls) == 2  # one parked generation per sibling
    # Every environment created before the cancellation was closed exactly
    # once while the group unwound; cancellation stayed a CancelledError.
    assert len(registry) == 2
    assert all(env.close_calls == 1 for env in registry)


def test_message_path_close_is_idempotent_and_terminal():
    registry = []

    async def exercise():
        service = _message_service(
            registry=registry, generator=_ScriptedMessageGenerator(_SpecialAwareTokenizer())
        )
        await service.close()
        await service.close()  # idempotent: second close is a no-op
        return service

    service = asyncio.run(exercise())
    with pytest.raises(RuntimeError, match="closed"):
        asyncio.run(service.run_group(_sample(), "g1", 2, _POLICY_VERSION))
    assert registry == []  # a closed service never invoked the factory


def test_message_path_requires_message_environment_config():
    generator = _FakeGenerator()
    with pytest.raises(ValueError, match="MessageEnvironmentConfig"):
        RolloutService(
            _message_renderer(),
            generator,
            None,
            _RecordingRubric(),
            config=FunctionEnvConfig(),
            environment_factory=_env_factory([]),
        )
    assert generator.calls == []


def test_message_path_group_scorer_runs_once_in_sibling_order():
    async def exercise():
        from titaninfra.rl.rubrics.composed import GroupRewardFn, ResolvedGroupTerm

        registry = []
        generator = _ScriptedMessageGenerator(_SpecialAwareTokenizer())
        calls = []

        def score_group(sample, rollouts):
            calls.append(tuple(rollout.turns[-1].completion.token_ids[0] for rollout in rollouts))
            return tuple(1.0 for _ in rollouts)

        service = _message_service(
            registry=registry,
            generator=generator,
            group_reward_fn=GroupRewardFn(
                group=ResolvedGroupTerm(path="pkg:rank", fn=score_group, weight=1.0),
                term_weight_sum=0.0,
            ),
        )
        group = await service.run_group(_sample(), "g1", 2, _POLICY_VERSION)
        return calls, group

    calls, group = asyncio.run(exercise())
    # The scorer ran exactly once over the two-turn siblings, in sibling
    # order, after every sibling resolved; group-only rewards replace the
    # per-sibling rewards written by the environment.
    assert len(calls) == 1
    assert calls[0] == tuple(rollout.turns[-1].completion.token_ids[0] for rollout in group.rollouts)
    assert tuple(rollout.reward.reward for rollout in group.rollouts) == (1.0, 1.0)
    assert group.rollouts[0].reward.breakdown["group"] == {"fn": "pkg:rank", "reward": 1.0, "breakdown": {}}


# ---------------------------------------------------------------------------
# RolloutService sticky session leases (release on every sibling exit)
# ---------------------------------------------------------------------------


class _LeaseTrackingGenerator(_FakeGenerator):
    """Function-path fake that also records the local sticky-lease seam."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.released = []
        self.active_session_leases = ()

    def release_session(self, request_id):
        self.released.append(request_id)


class _LeaseTrackingProxy:
    """Wrap any fake generator with the local lease seam, recording event order.

    ``events`` interleaves ``("generate", request_id)`` and
    ``("release", request_id)`` so tests can prove a sibling's lease was
    released only after its last turn, exactly once, on every exit path.
    """

    def __init__(self, inner):
        self._inner = inner
        self.released: list[str] = []
        self.active_session_leases: tuple[str, ...] = ()
        self.events: list[tuple[str, str]] = []

    async def generate(self, request_id, token_ids, *, max_tokens=None):
        self.events.append(("generate", request_id))
        return await self._inner.generate(request_id, token_ids, max_tokens=max_tokens)

    def release_session(self, request_id):
        self.events.append(("release", request_id))
        self.released.append(request_id)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def test_single_turn_siblings_release_exactly_once_in_request_order():
    async def exercise():
        generator = _LeaseTrackingGenerator(policy_version=0)
        service = RolloutService(_renderer(), generator, config=FunctionEnvConfig())
        await service.run_group(_sample(), "g", 2, 0)
        assert generator.released == ["g-0-1", "g-1-2"]

    asyncio.run(exercise())


def test_group_rejects_stale_lease_before_render_or_generate():
    async def exercise():
        tokenizer = _TextDerivedTokenizer()
        generator = _LeaseTrackingGenerator(policy_version=0)
        generator.active_session_leases = ("stale-session",)
        service = RolloutService(KimiVLRenderer(tokenizer), generator, config=FunctionEnvConfig())
        with pytest.raises(RuntimeError, match="stale-session"):
            await service.run_group(_sample(), "g", 1, 0)
        assert generator.calls == []
        assert generator.released == []
        assert tokenizer.encoded_texts == []

    asyncio.run(exercise())


def test_entry_lease_guard_precedes_prompt_budget_preflight():
    async def exercise():
        generator = _LeaseTrackingGenerator(policy_version=0)
        generator.active_session_leases = ("stale-session",)
        service = RolloutService(
            _renderer(), generator, config=FunctionEnvConfig(), max_prompt_tokens=1
        )
        with pytest.raises(RuntimeError, match="stale-session"):
            await service.run_group(_sample(), "g", 1, 0)
        assert generator.calls == []
        assert generator.released == []

    asyncio.run(exercise())


def test_prompt_budget_rejection_neither_acquires_nor_releases():
    async def exercise():
        generator = _LeaseTrackingGenerator(policy_version=0)
        service = RolloutService(
            _renderer(), generator, config=FunctionEnvConfig(), max_prompt_tokens=1
        )
        group = await service.run_group(_sample(), "g", 2, 0)
        assert all(
            rollout.status is RolloutStatus.FIRST_PROMPT_TOO_LONG for rollout in group.rollouts
        )
        assert generator.calls == []
        assert generator.released == []
        assert generator.active_session_leases == ()

    asyncio.run(exercise())


def test_message_two_turn_siblings_release_once_per_sibling_after_both_turns():
    async def exercise():
        registry = []
        generator = _LeaseTrackingProxy(_ScriptedMessageGenerator(_SpecialAwareTokenizer()))
        service = _message_service(registry=registry, generator=generator)
        group = await service.run_group(_sample(), "g1", 2, _POLICY_VERSION)
        return generator, group

    generator, group = asyncio.run(exercise())
    assert all(rollout.status is RolloutStatus.COMPLETED for rollout in group.rollouts)
    # Each sibling's lease is released exactly once, only after both of its
    # turns, in sibling order on the serial path.
    assert generator.events == [
        ("generate", "g1-0-1-turn-0"),
        ("generate", "g1-0-1-turn-1"),
        ("release", "g1-0-1"),
        ("generate", "g1-1-2-turn-0"),
        ("generate", "g1-1-2-turn-1"),
        ("release", "g1-1-2"),
    ]
    assert generator.released == ["g1-0-1", "g1-1-2"]


def test_reverse_finish_parallel_releases_match_completion_order():
    async def exercise():
        generator = _LeaseTrackingProxy(_ReverseFinishGenerator(_GROUP_SIZE))
        service = RolloutService(
            _renderer(),
            generator,
            _single_turn_rollout,
            _RecordingRubric(),
            max_concurrent_rollouts=_GROUP_SIZE,
        )
        group = await service.run_group(_sample(), "g", _GROUP_SIZE, _POLICY_VERSION)
        return generator, group

    generator, group = asyncio.run(exercise())
    assert all(rollout.status is RolloutStatus.COMPLETED for rollout in group.rollouts)
    expected_ids = [f"g-{index}-{index + 1}" for index in range(_GROUP_SIZE)]
    assert sorted(generator.released) == sorted(expected_ids)
    # Siblings finished last-to-first and each lease was released as its own
    # sibling unwound, so the releases follow the reverse completion order.
    assert generator.released == list(reversed(expected_ids))


def test_policy_mismatch_releases_only_the_started_sibling():
    async def exercise():
        generator = _LeaseTrackingGenerator(policy_version=_POLICY_VERSION + 1)
        service = RolloutService(_renderer(), generator, _single_turn_rollout, _RecordingRubric())
        with pytest.raises(ValueError, match="policy_version"):
            await service.run_group(_sample(), "g", 3, _POLICY_VERSION)
        # Serial execution: only the first sibling ever started, and its lease
        # was released on the way out; later siblings never acquired one.
        assert generator.released == ["g-0-1"]

    asyncio.run(exercise())


def test_parallel_policy_mismatch_releases_every_started_sibling_once():
    async def exercise():
        generator = _LeaseTrackingProxy(_FakeGenerator(policy_version=_POLICY_VERSION + 1))
        service = RolloutService(
            _renderer(),
            generator,
            _single_turn_rollout,
            _RecordingRubric(),
            max_concurrent_rollouts=_GROUP_SIZE,
        )
        with pytest.raises(ValueError, match="policy_version"):
            await service.run_group(_sample(), "g", _GROUP_SIZE, _POLICY_VERSION)
        expected_ids = [f"g-{index}-{index + 1}" for index in range(_GROUP_SIZE)]
        assert sorted(generator.released) == sorted(expected_ids)
        assert len(generator.released) == _GROUP_SIZE

    asyncio.run(exercise())


def test_rubric_exception_releases_only_the_started_sibling():
    async def exercise():
        def exploding_rubric(sample, completion):
            raise RuntimeError("rubric-boom")

        generator = _LeaseTrackingGenerator(policy_version=_POLICY_VERSION)
        service = RolloutService(_renderer(), generator, _single_turn_rollout, exploding_rubric)
        with pytest.raises(RuntimeError, match="rubric-boom"):
            await service.run_group(_sample(), "g", 3, _POLICY_VERSION)
        assert generator.released == ["g-0-1"]

    asyncio.run(exercise())


def test_parallel_rubric_exception_releases_all_started_siblings_once():
    async def exercise():
        generator = _LeaseTrackingProxy(_ParkedGateGenerator(_GROUP_SIZE, fast_indexes=(0,)))

        def picky_rubric(sample, completion):
            if _sibling_index(completion.request_id) == 0:
                raise RuntimeError("rubric-boom")
            return RubricOutput(reward=1.0)

        service = RolloutService(
            _renderer(),
            generator,
            _single_turn_rollout,
            picky_rubric,
            max_concurrent_rollouts=_GROUP_SIZE,
        )
        with pytest.raises(RuntimeError, match="rubric-boom"):
            await service.run_group(_sample(), "g", _GROUP_SIZE, _POLICY_VERSION)
        # Every sibling started (one completed, three were parked and then
        # cancelled); each released its lease exactly once.
        expected_ids = [f"g-{index}-{index + 1}" for index in range(_GROUP_SIZE)]
        assert sorted(generator.released) == sorted(expected_ids)
        assert len(generator.released) == _GROUP_SIZE

    asyncio.run(exercise())


def test_function_infra_failure_still_releases_once():
    async def exercise():
        generator = _LeaseTrackingProxy(_InfraFailGenerator((1,)))
        service = RolloutService(_renderer(), generator, _single_turn_rollout, None)
        group = await service.run_group(_sample(), "g", 2, _POLICY_VERSION)
        return generator, group

    generator, group = asyncio.run(exercise())
    assert group.rollouts[0].status is RolloutStatus.COMPLETED
    assert group.rollouts[1].status is RolloutStatus.ERROR_INFRA
    # The infra-failed sibling still started (its generate call raised), so
    # its lease was released exactly like a successful sibling's.
    assert generator.released == ["g-0-1", "g-1-2"]


class _ExplodingToolEnv(_RecordingToolEnv):
    """Tool env double whose step fails with a non-ValueError infra error."""

    async def step(self, assistant_message):
        raise RuntimeError("env-boom")


def test_message_env_exception_releases_once_and_returns_error_infra():
    async def exercise():
        registry = []
        generator = _LeaseTrackingProxy(_ScriptedMessageGenerator(_SpecialAwareTokenizer()))
        service = _message_service(registry=registry, generator=generator, env_cls=_ExplodingToolEnv)
        group = await service.run_group(_sample(), "g1", 2, _POLICY_VERSION)
        return generator, registry, group

    generator, registry, group = asyncio.run(exercise())
    assert all(rollout.status is RolloutStatus.ERROR_INFRA for rollout in group.rollouts)
    assert [env.close_calls for env in registry] == [1, 1]
    assert generator.released == ["g1-0-1", "g1-1-2"]


def test_function_timeout_releases_once_per_sibling():
    async def exercise():
        generator = _LeaseTrackingProxy(_ParkedGateGenerator(2))
        service = RolloutService(
            _renderer(),
            generator,
            _single_turn_rollout,
            _RecordingRubric(),
            config=FunctionEnvConfig(timeout_seconds=0.05),
        )
        group = await service.run_group(_sample(), "g", 2, _POLICY_VERSION)
        return generator, group

    generator, group = asyncio.run(exercise())
    assert all(rollout.status is RolloutStatus.ERROR_INFRA for rollout in group.rollouts)
    assert generator.released == ["g-0-1", "g-1-2"]


def test_message_timeout_releases_once_per_sibling():
    async def exercise():
        registry = []
        generator = _LeaseTrackingProxy(_ParkedMessageGenerator(expected_calls=2))
        config = MessageEnvironmentConfig(
            dataset="titaninfra.config:ArithmeticDatasetConfig",
            factory="tests.rl.test_rollout_service:_RecordingToolEnv",
            max_context_tokens=4096,
            timeout_seconds=0.05,
        )
        service = _message_service(registry=registry, generator=generator, config=config)
        group = await service.run_group(_sample(), "g1", 2, _POLICY_VERSION)
        return generator, registry, group

    generator, registry, group = asyncio.run(exercise())
    assert all(rollout.status is RolloutStatus.ERROR_INFRA for rollout in group.rollouts)
    assert [env.close_calls for env in registry] == [1, 1]
    assert generator.released == ["g1-0-1", "g1-1-2"]


def test_external_cancellation_releases_every_started_sibling_once():
    async def exercise():
        generator = _LeaseTrackingProxy(_ParkedGateGenerator(_GROUP_SIZE))
        service = RolloutService(
            _renderer(),
            generator,
            _single_turn_rollout,
            _RecordingRubric(),
            max_concurrent_rollouts=_GROUP_SIZE,
        )
        task = asyncio.create_task(service.run_group(_sample(), "g", _GROUP_SIZE, _POLICY_VERSION))
        await asyncio.wait_for(generator.all_started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        expected_ids = [f"g-{index}-{index + 1}" for index in range(_GROUP_SIZE)]
        assert sorted(generator.released) == sorted(expected_ids)
        assert len(generator.released) == _GROUP_SIZE

    asyncio.run(exercise())


def test_message_external_cancellation_releases_started_siblings_once():
    async def exercise():
        registry = []
        generator = _LeaseTrackingProxy(_ParkedMessageGenerator(expected_calls=2))
        service = _message_service(registry=registry, generator=generator, max_concurrent_rollouts=2)
        task = asyncio.create_task(service.run_group(_sample(), "g-cancel", 2, _POLICY_VERSION))
        await asyncio.wait_for(generator.all_started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return generator, registry

    generator, registry = asyncio.run(exercise())
    assert [env.close_calls for env in registry] == [1, 1]
    assert sorted(generator.released) == ["g-cancel-0-1", "g-cancel-1-2"]
    assert len(generator.released) == 2


def test_group_reward_fn_runs_after_every_sibling_lease_released():
    async def exercise():
        from titaninfra.rl.rubrics.composed import GroupRewardFn, ResolvedGroupTerm

        generator = _LeaseTrackingProxy(_FakeGenerator())
        observed = []

        def score_group(sample, rollouts):
            observed.append(list(generator.released))
            return tuple(1.0 for _ in rollouts)

        service = RolloutService(
            _renderer(),
            generator,
            _single_turn_rollout,
            None,
            group_reward_fn=GroupRewardFn(
                group=ResolvedGroupTerm(path="pkg:rank", fn=score_group, weight=1.0),
                term_weight_sum=0.0,
            ),
            max_concurrent_rollouts=2,
        )
        group = await service.run_group(_sample(), "g", 2, _POLICY_VERSION)
        return generator, observed, group

    generator, observed, group = asyncio.run(exercise())
    # Post-group scoring runs only after every sibling lease was released.
    assert observed == [["g-0-1", "g-1-2"]]
    assert tuple(rollout.reward.reward for rollout in group.rollouts) == (1.0, 1.0)


def test_raw_generator_without_lease_seam_runs_groups_unchanged():
    async def exercise():
        generator = _FakeGenerator()
        assert not hasattr(generator, "release_session")
        assert not hasattr(generator, "active_session_leases")
        service = RolloutService(_renderer(), generator, _single_turn_rollout, _RecordingRubric())
        first = await service.run_group(_sample(), "g1", 2, _POLICY_VERSION)
        second = await service.run_group(_sample(), "g2", 2, _POLICY_VERSION)
        return first, second

    first, second = asyncio.run(exercise())
    assert all(rollout.status is RolloutStatus.COMPLETED for rollout in first.rollouts)
    assert all(rollout.status is RolloutStatus.COMPLETED for rollout in second.rollouts)


class _GateTracker:
    """Shared start tracking and open gate for the concurrent-groups test."""

    def __init__(self) -> None:
        self.started: list[str] = []
        self.gate = asyncio.Event()


class _GatedConcurrencyGenerator:
    """Parks every generate on the shared gate while recording start order."""

    def __init__(self, tracker: _GateTracker, *, policy_version: int = _POLICY_VERSION) -> None:
        self._tracker = tracker
        self._policy_version = policy_version
        self.calls: list[str] = []

    async def generate(self, request_id, token_ids, *, max_tokens=None) -> Completion:
        self.calls.append(request_id)
        self._tracker.started.append(request_id)
        await self._tracker.gate.wait()
        return _completion_from_request_id(request_id, policy_version=self._policy_version)


def test_concurrent_groups_sharing_one_pool_service_do_not_false_positive_stale_leases():
    async def exercise():
        from titaninfra.rl.services.generator_pool import GeneratorPool

        tracker = _GateTracker()
        pool = GeneratorPool(
            [_GatedConcurrencyGenerator(tracker), _GatedConcurrencyGenerator(tracker)]
        )
        service = RolloutService(
            _renderer(),
            pool,
            _single_turn_rollout,
            _RecordingRubric(),
            max_concurrent_rollouts=2,
        )
        group_a_task = asyncio.create_task(service.run_group(_sample(), "gA", 2, _POLICY_VERSION))
        while len(tracker.started) < 2 and not group_a_task.done():
            await asyncio.sleep(0)
        # Group A's two sibling leases are live on the shared pool; group B
        # entering now must not mistake them for a leaked predecessor.
        group_b_task = asyncio.create_task(service.run_group(_sample(), "gB", 2, _POLICY_VERSION))
        while len(tracker.started) < 4 and not group_b_task.done():
            await asyncio.sleep(0)
        tracker.gate.set()
        group_a, group_b = await asyncio.gather(group_a_task, group_b_task)
        return group_a, group_b, pool, tracker

    group_a, group_b, pool, tracker = asyncio.run(exercise())
    assert [rollout.status for rollout in group_a.rollouts] == [RolloutStatus.COMPLETED] * 2
    assert [rollout.status for rollout in group_b.rollouts] == [RolloutStatus.COMPLETED] * 2
    # Every lease was released by its own sibling on the way out.
    assert pool.active_session_leases == ()
    # Returned groups keep sibling order regardless of interleaving.
    assert [rollout.turns[0].completion.request_id for rollout in group_a.rollouts] == [
        "gA-0-1",
        "gA-1-2",
    ]
    assert [rollout.turns[0].completion.request_id for rollout in group_b.rollouts] == [
        "gB-0-3",
        "gB-1-4",
    ]
    # Group A's siblings were both parked before group B entered.
    assert sorted(tracker.started[:2]) == ["gA-0-1", "gA-1-2"]
    assert sorted(tracker.started[2:]) == ["gB-0-3", "gB-1-4"]


def test_stale_lease_outside_live_siblings_still_fails_before_render_or_generate():
    async def exercise():
        from titaninfra.rl.services.generator_pool import GeneratorPool

        tracker = _GateTracker()
        tracker.gate.set()  # generations return immediately
        pool = GeneratorPool([_GatedConcurrencyGenerator(tracker)])
        # A lease leaked outside any live sibling of this service (bare pool
        # acquire): the entry guard must still reject the group loudly.
        await pool.generate("stale-0-1", (1,))
        assert pool.active_session_leases == ("stale-0-1",)
        tokenizer = _TextDerivedTokenizer()
        service = RolloutService(
            KimiVLRenderer(tokenizer), pool, _single_turn_rollout, _RecordingRubric()
        )
        try:
            with pytest.raises(RuntimeError, match="stale-0-1"):
                await service.run_group(_sample(), "g", 1, 0)
            assert tokenizer.encoded_texts == []
            assert tracker.started == ["stale-0-1"]
        finally:
            pool.release_session("stale-0-1")
        assert pool.active_session_leases == ()

    asyncio.run(exercise())


@pytest.mark.parametrize("cap", [1, 2])
def test_seeded_evaluation_requests(cap):
    from dataclasses import replace

    class Generator(_FakeGenerator):
        async def generate(self, request_id, token_ids, *, max_tokens=None):
            completion = await super().generate("dummy-0-1", token_ids)
            return replace(completion, request_id=request_id)

    service = RolloutService(_renderer(), Generator(), _single_turn_rollout, _RecordingRubric(),
                             max_concurrent_rollouts=cap)

    def ids(group, seed):
        result = asyncio.run(service.run_group(_sample(), group, 2, _POLICY_VERSION, request_seed=seed))
        return [r.turns[0].completion.request_id for r in result.rollouts]

    first = ids("a", 7)
    assert first[0] != first[1]
    assert ids("b", None) == ["b-0-1", "b-1-2"]
    assert first == ids("c", 7)
    service._inflight_request_ids.add(first[1])
    with pytest.raises(RuntimeError, match="in-flight"):
        ids("d", 7)
    for bad in (True, -1, 1.0):
        with pytest.raises(ValueError, match="request_seed"):
            ids("e", bad)


@pytest.mark.parametrize("cut_indices", [{1}, {0, 1, 2}])
def test_length_siblings_cannot_affect_group_ranking(cut_indices):
    from dataclasses import replace

    from titaninfra.rl.rubrics.composed import GroupRewardFn, ResolvedGroupTerm

    class CutGenerator(_FakeGenerator):
        async def generate(self, request_id, token_ids, **kwargs):
            completion = await super().generate(request_id, token_ids, **kwargs)
            if _sibling_index(request_id) in cut_indices:
                return replace(completion, finish_reason="length")
            return completion

    calls = []

    def rank(sample, rollouts):
        calls.append([_sibling_index(r.turns[-1].completion.request_id) for r in rollouts])
        return list(range(len(rollouts)))

    service = RolloutService(
        _renderer(), CutGenerator(), _single_turn_rollout, None,
        group_reward_fn=GroupRewardFn(
            group=ResolvedGroupTerm(path="pkg:rank", fn=rank, weight=1.0), term_weight_sum=0.0,
        ),
    )
    group = asyncio.run(service.run_group(_sample(), "g1", 3, _POLICY_VERSION))
    assert calls == ([[0, 2]] if len(cut_indices) == 1 else [])
    assert len(group.rollouts) == 3
    for index, rollout in enumerate(group.rollouts):
        if index in cut_indices:
            assert rollout.reward is None
            assert rollout.turns[-1].completion.finish_reason == "length"
        else:
            assert rollout.reward.reward == float(index == 2)


@pytest.mark.parametrize("prompts,workers,position,per_step", [(4, 4, 2, 1), (4, 1, 3, 4), (5, 2, 4, 3), (5, 2, 3, 2)])
def test_bound_request_seeds_survive_restart_and_out_of_order_groups(prompts, workers, position, per_step):
    from titaninfra.rl.backends.vllm.client import _derive_request_seed

    def make_service():
        return RolloutService(
            _renderer(), _FakeGenerator(), _single_turn_rollout, _RecordingRubric(),
            request_topology=(prompts, workers),
        )

    async def requests(service, group):
        result = await service.run_group(_sample(), group, 4, _POLICY_VERSION)
        return [item.turns[0].completion.request_id for item in result.rollouts]

    async def exercise():
        service = make_service()
        for step in (1, 2):
            for index in reversed(range(position % workers, prompts, workers)):
                await requests(service, f"g{step}-{index}")
        group = f"g3-{position}"
        return await requests(service, group), await requests(make_service(), group)

    continued, restored = asyncio.run(exercise())
    expected = [f"g3-{position}-{i}-{(2 * per_step + position // workers) * 4 + i + 1}" for i in range(4)]
    assert continued == restored == expected
    assert len({_derive_request_seed(0, value) for value in restored}) == 4
