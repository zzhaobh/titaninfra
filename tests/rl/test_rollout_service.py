"""Contract tests for the Kimi-VL renderer and the group rollout service.

Expected production interfaces (both modules are new; this file must stay RED
until they land):

* ``titaninfra.rl.renderer.KimiVLRenderer(tokenizer)`` -- the thin renderer
  foundation over ``titaninfra.data.sft.renderer.render_prompt``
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

* Neither module may import Monarch, vLLM, TorchStore, an external RL
  framework or torch
  (``test_rollout_modules_have_no_backend_imports`` scans them with ``ast``).

These tests are fake-backend only: the tokenizer, the generator and the
rubric are test doubles; no Monarch, no vLLM, no torch.
"""

import ast
import asyncio
from pathlib import Path

import pytest

from titaninfra.rl.environments.function import FunctionEnvConfig
from titaninfra.rl.renderer import KimiVLRenderer
from titaninfra.rl.services.rollout import RolloutService
from titaninfra.rl.types import Completion, RolloutGroup, RolloutStatus, RubricOutput, Sample

_GROUP_SIZE = 4
_POLICY_VERSION = 2

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BANNED_ROOT_MODULES = frozenset({"monarch", "torchstore", "vllm", "torch"})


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


@pytest.mark.parametrize("relative", ("renderer.py", "services/rollout.py"))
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
