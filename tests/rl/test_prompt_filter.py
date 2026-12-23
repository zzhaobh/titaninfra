import asyncio
import hashlib
import json
import pickle
from dataclasses import replace
from types import SimpleNamespace
from weakref import ref

import pytest

from titaninfra.rl.backends.vllm.client import _derive_request_seed
from titaninfra.rl.config import (
    FunctionRubricConfig,
    GRPOConfig,
    MessageEnvironmentConfig,
    PromptFilterConfig,
    SyncConfig,
)
from titaninfra.rl.environments.function import FunctionEnvConfig
from titaninfra.rl.prompt_filter import screen_prompts, timed_screening_rubric
from titaninfra.rl.rubrics.math import boxed_math_reward
from titaninfra.rl.scheduling.controller import RunState, StepResult, SyncController
from titaninfra.rl.services.rollout import RolloutService, evaluation_request_id
from titaninfra.rl.types import Completion, Rollout, RolloutGroup, RolloutStatus, RubricOutput, Sample, Turn

_BOXED = "titaninfra.rl.rubrics.math:boxed_math_reward"


def _config(count=2, **options):
    return SimpleNamespace(
        schedule=SyncConfig(),
        algorithm=GRPOConfig(
            group_size=2,
            num_prompts_per_step=2,
            clip_epsilon=0.2,
            kl_coef=0,
            normalize_advantage=True,
            advantage_epsilon=1e-6,
        ),
        prompt_filter=PromptFilterConfig(enabled=True, sample_count=count, **options),
        environment=FunctionEnvConfig(),
        generator=SimpleNamespace(seed=9),
        resources=SimpleNamespace(generator_gpus=1),
        rubric=FunctionRubricConfig(fn=_BOXED),
    )


def _samples(*ids):
    return tuple(
        Sample(name, ({"role": "user", "content": f"private prompt {name}"},), {"expected": "1"}) for name in ids
    )


def _complete(config, request, text="\\boxed{1}", finish="stop"):
    return Completion(
        token_ids=(11, 12),
        behavior_logprobs=(-0.2, -0.3),
        finish_reason=finish,
        policy_version=0,
        message={"role": "assistant", "content": text},
        request_id=request,
        sampling_seed=_derive_request_seed(config.generator.seed, request),
    )


def _run_frozen_fixture(config, candidates, reward=boxed_math_reward, *, check_window_release=False):
    outcomes = {}
    base_seed = config.prompt_filter.seed
    for name, finishes in (
        ("mix", (("stop", "1"), ("stop", "0"), ("length", "1"), ("stop", "1"))),
        ("zero", (("stop", "\\sqrt{2}"), ("stop", "2"), ("stop", "3"), ("stop", "4"))),
        ("length", (("length", "0"),) * 4),
        ("last", (("stop", "1"), ("stop", "0"), ("stop", "1"), ("stop", "0"))),
    ):
        for slot, (finish, value) in enumerate(finishes):
            request = evaluation_request_id(base_seed + slot // 2, name, slot % 2)
            outcomes[request] = (finish, f"private output \\boxed{{{value}}}")

    async def generate(request_id, prompt_ids):
        assert prompt_ids == (17, 18)
        finish, text = outcomes.pop(request_id)
        return _complete(config, request_id, text, finish)

    async def probe(version):
        assert version == 0

    rollout = RolloutService(
        renderer=SimpleNamespace(render=lambda messages: SimpleNamespace(token_ids=(17, 18))),
        generator=SimpleNamespace(generate=generate),
        reward_fn=reward,
        config=config.environment,
    )
    controller = SyncController(rollout, None, SimpleNamespace(probe=probe), config.algorithm)

    calls = []
    previous_groups = []

    class TrackableGroup(RolloutGroup):
        __slots__ = ("__weakref__",)

    class Runtime:
        def run_rollout_test(self, batch, **kwargs):
            assert not config.prompt_filter.streaming
            calls.append((len(batch), kwargs.get("prompt_screening")))
            prompt_screening = kwargs.pop("prompt_screening", False)
            if prompt_screening:
                kwargs["evaluation_prompts"] = len(batch)
            return asyncio.run(controller.freeze_step(batch, **kwargs))

        def run_prompt_screening(self, batch):
            assert config.prompt_filter.streaming
            calls.append((len(batch), "streaming"))
            rounds = config.prompt_filter.samples_per_prompt // config.algorithm.group_size
            assert all(group() is None for group in previous_groups)
            results = asyncio.run(
                controller.freeze_screening(
                    batch,
                    request_seeds=tuple(base_seed + index for index in range(rounds)),
                    batch_width=config.prompt_filter.prompts_per_batch,
                )
            )
            if not check_window_release:
                return results
            tracked_results = []
            for result in results:
                groups = tuple(
                    TrackableGroup(
                        group.group_id, group.sample_id, group.rollouts,
                        advantages=group.advantages, environment_intervals=group.environment_intervals,
                    )
                    for group in result.rollout_groups
                )
                previous_groups.extend(ref(group) for group in groups)
                tracked_results.append(replace(result, rollout_groups=groups))
            return tuple(tracked_results)

    selected, report = screen_prompts(config, Runtime(), candidates)
    assert all(group() is None for group in previous_groups)
    assert not outcomes
    assert controller._version == controller._step_serial == controller._data_cursor == 0
    return selected, report, calls


def test_screening_runs_real_freeze_and_rollout_service_in_multiple_rounds():
    config = _config(
        4, prompts_per_batch=2, samples_per_prompt=4, min_pass_rate=0.25, max_pass_rate=0.75, max_truncation_rate=0.25
    )
    candidates = _samples("mix", "zero", "length", "last")
    selected, report, calls = _run_frozen_fixture(config, candidates)
    base_seed = config.prompt_filter.seed
    assert calls == [(2, True)] * 4
    assert selected == (candidates[0], candidates[3])
    assert report["selected_ids"] == ["mix", "last"]
    assert len(report["by_prompt"]) == 4
    for row in report["by_prompt"]:
        assert row["prompt_tokens"] == 2
        assert row["prompt_token_ids_sha256"] == hashlib.sha256(b"[17,18]").hexdigest()
        assert "prompt_token_ids" not in row
    assert report["by_prompt"][0]["valid_pass_rate"] == pytest.approx(2 / 3)
    assert report["by_prompt"][0]["truncation_rate"] == 0.25
    assert report["global"]["raw_generated_tokens"] == 32
    assert report["global"]["length_responses"] == 5
    assert report["global"]["valid_reward_histogram"] == {"0": 7, "1": 4}
    assert report["global"]["exclude_reasons"] == {
        "pass_rate_below_or_equal_min": 1,
        "truncation_rate_above_max": 1,
    }
    assert report["global"]["boxed_math"]["noncanonical_extraction"] == 1
    assert report["global"]["boxed_math"]["zero_with_nonempty_extraction"] == 7
    timing = report["global"]["timing"]
    assert timing["groups_with_intervals"] == timing["groups_expected"] == 8
    assert timing["environment_interval_seconds"]["observations"] == 32
    assert timing["environment_observed_wall_seconds"]["observations"] == 0
    assert timing["request_wall_seconds"] == {"observations": 0, "p50": None, "p95": None, "p99": None, "max": None}
    assert timing["generation_only_seconds"] is timing["reward_only_seconds"] is timing["replica_idle_seconds"] is None
    assert timing["round_wall_seconds_total"] == sum(row["wall_seconds"] for row in report["rounds"])
    assert [row["request_seed"] for row in report["rounds"]] == [base_seed, base_seed + 1] * 2
    assert "\\sqrt" not in json.dumps(report) and "private" not in json.dumps(report)


def test_screening_records_rubric_cost_without_touching_breakdown_or_training():
    from titaninfra.rl.runtime.monarch import _resolve_rubric_callables

    config = _config(4, samples_per_prompt=4)
    regular, _ = _resolve_rubric_callables(config)
    measured, _ = _resolve_rubric_callables(config, screening_only=True)
    assert regular is boxed_math_reward
    candidates = _samples("mix", "zero", "length", "last")
    selected, report, _ = _run_frozen_fixture(config, candidates, measured)
    original, baseline, _ = _run_frozen_fixture(config, candidates, regular)
    assert selected == original and report["by_prompt"] == baseline["by_prompt"]
    timing = report["global"]["timing"]
    assert timing["reward_call_seconds"]["observations"] == 16
    assert 0 <= timing["reward_call_seconds"]["p50"] <= timing["reward_call_seconds"]["p95"]
    assert timing["reward_only_seconds"] >= timing["reward_call_seconds"]["p95"]
    assert baseline["global"]["timing"]["reward_only_seconds"] is None


def test_screening_measures_async_judge_and_preserves_errors():
    async def judge(sample, completion):
        await asyncio.sleep(0)
        if sample == "error":
            raise RuntimeError("judge failed")
        return RubricOutput(1, {"proof": "ok"})

    measured = timed_screening_rubric(judge)
    output = pickle.loads(pickle.dumps(asyncio.run(measured("ok", None))))
    assert output.breakdown == {"proof": "ok"} and output.reward == 1
    assert output.elapsed_seconds >= 0
    with pytest.raises(RuntimeError, match="judge failed"):
        asyncio.run(measured("error", None))
    assert timed_screening_rubric(lambda *_: 0)(None, None).reward == 0


def test_wider_frozen_batch_preserves_candidates_selections_and_request_seeds():
    candidates = _samples("mix", "zero", "length", "last")
    narrow = _config(4, samples_per_prompt=4, prompts_per_batch=3)
    wide = _config(4, samples_per_prompt=4)
    selected_narrow, report_narrow, calls_narrow = _run_frozen_fixture(narrow, candidates)
    selected_wide, report_wide, calls_wide = _run_frozen_fixture(wide, candidates)
    assert calls_narrow == [(3, True)] * 2 + [(1, True)] * 2
    assert calls_wide == [(4, True)] * 2
    assert report_narrow["settings"]["prompts_per_batch"] == 3
    assert [len(row["group_ids"]) for row in report_narrow["rounds"]] == [3, 3, 1, 1]
    assert report_wide["settings"]["prompts_per_batch"] == 4
    assert selected_narrow == selected_wide == (candidates[0], candidates[3])
    for field in ("candidate_ids", "selected_ids"):
        assert report_narrow[field] == report_wide[field]
    assert {k: v for k, v in report_narrow["global"].items() if k != "timing"} == {
        k: v for k, v in report_wide["global"].items() if k != "timing"
    }
    for left, right in zip(report_narrow["by_prompt"], report_wide["by_prompt"], strict=True):
        # The diagnostic call index depends on batching. Sample identity and draws do not.
        for prompt in (left, right):
            for row in prompt["requests"]:
                row.pop("round")
        assert left == right


class _FrozenFixture:
    def __init__(self, config, *, defect=None):
        self.config = config
        self.defect = defect

    def run_rollout_test(self, batch, *, include_groups, request_seed, prompt_screening):
        assert include_groups and prompt_screening
        groups = []
        for slot, sample in enumerate(batch):
            rollouts = []
            for sibling in range(2):
                request = evaluation_request_id(request_seed, sample.sample_id, sibling)
                if isinstance(self.config.environment, MessageEnvironmentConfig):
                    request += "-turn-0"
                completion = _complete(self.config, request)
                turn = Turn(completion, (17, 18))
                rollouts.append(Rollout(sample.sample_id, 0, RolloutStatus.COMPLETED, (turn,), RubricOutput(0)))
            if self.defect and slot == 0:
                first = rollouts[0]
                turn = first.turns[0]
                faults = {
                    "infra": {"status": RolloutStatus.ERROR_INFRA, "turns": (), "reward": None},
                    "no_reward": {"reward": None},
                    "stale": {"policy_version": 1},
                    "seed": {"turns": (replace(turn, completion=replace(turn.completion, sampling_seed=0)),)},
                    "reward": {"reward": RubricOutput(0.5)},
                    "finish": {"turns": (replace(turn, completion=replace(turn.completion, finish_reason="length")),)},
                }
                if self.defect in faults:
                    rollouts[0] = replace(first, **faults[self.defect])
            groups.append(RolloutGroup(f"diagnostic-{slot}", sample.sample_id, tuple(rollouts)))
        return StepResult(RunState.COMMITTED, 0, 0, len(batch) * 2, 0, False, rollout_groups=tuple(groups))


@pytest.mark.parametrize("defect", ["infra", "no_reward", "stale", "seed", "reward", "finish"])
def test_invalid_evidence_never_becomes_zero_reward(defect):
    config = _config()
    with pytest.raises(ValueError):
        screen_prompts(config, _FrozenFixture(config, defect=defect), _samples("a", "b"))


def test_fully_homogeneous_draw_reports_no_signal_and_unknown_box_diagnostics():
    config = _config()
    config.environment = MessageEnvironmentConfig(factory="test:env", max_turns=1, max_context_tokens=100)
    config.rubric = FunctionRubricConfig(fn="test:reward")
    selected, report = screen_prompts(config, _FrozenFixture(config), _samples("a", "b"))
    assert selected == ()
    assert report["status"] == "no_signal"
    assert report["global"]["boxed_math"]["status"] == "unknown"
    assert report["global"]["boxed_math"]["unknown"] == 4
    assert report["global"]["categories"] == {"all_zero": 2}


@pytest.mark.parametrize("workers", [1, 2])
def test_screening_timing_uses_observed_intervals_and_only_combines_a_single_worker_clock(workers):
    config = _config()
    config.resources = SimpleNamespace(generator_gpus=1, rollout_workers=workers)

    class TimedRuntime(_FrozenFixture):
        def run_rollout_test(self, batch, **kwargs):
            result = super().run_rollout_test(batch, **kwargs)
            left, right = result.rollout_groups
            first = left.rollouts[0]
            turn = first.turns[0]
            measured = replace(first, turns=(replace(turn, completion=replace(turn.completion, wall_time_ms=200)),))
            return replace(
                result,
                rollout_groups=(
                    replace(left, rollouts=(measured, left.rollouts[1]), environment_intervals=((10, 11), (12, 13))),
                    replace(right, environment_intervals=((10.5, 12.5), (14, 15))),
                ),
                phase_seconds={"rollout": 7.0},
            )

    _, report = screen_prompts(config, TimedRuntime(config), _samples("a", "b"))
    for timing in (report["rounds"][0]["timing"], report["global"]["timing"]):
        assert timing["requests_expected"] == 4
        assert timing["request_wall_seconds"] == {"observations": 1, "p50": 0.2, "p95": 0.2, "p99": 0.2, "max": 0.2}
        assert timing["controller_rollout_seconds"] == {"observations": 1, "p50": 7.0, "p95": 7.0}
        assert timing["environment_interval_seconds"] == {"observations": 4, "p50": 1, "p95": 2}
        expected_union, expected_span = (4.0, 2) if workers == 1 else (None, None)
        assert timing["environment_observed_wall_seconds"]["p95"] == expected_union
        assert timing["group_finish_span_seconds"]["p95"] == expected_span


def test_opt_in_screening_streams_logical_rounds_per_bounded_batch():
    candidates = _samples("mix", "zero", "length", "last")
    options = dict(samples_per_prompt=4, prompts_per_batch=3)
    legacy = _config(4, **options)
    streaming = _config(4, streaming=True, **options)
    selected, before, _ = _run_frozen_fixture(legacy, candidates)
    actual, after, calls = _run_frozen_fixture(streaming, candidates)
    assert calls == [(3, "streaming"), (1, "streaming")]
    assert actual == selected
    assert after["by_prompt"] == before["by_prompt"]
    assert "streaming" not in before["settings"]
    assert after["settings"]["streaming"] is True
    assert all(row["wall_seconds"] is None for row in after["rounds"])
    timing = after["global"]["timing"]
    assert timing["round_wall_seconds_total"] is None
    assert timing["round_wall_seconds"]["observations"] == 0
    assert len(timing["streaming_batch_wall_seconds"]) == 2
    assert timing["screening_wall_seconds"] == sum(timing["streaming_batch_wall_seconds"]) > 0
    assert "streaming" not in legacy.prompt_filter.model_dump()
    assert streaming.prompt_filter.model_dump()["streaming"] is True


@pytest.mark.parametrize("width, window_batches, sizes", [(3, 2, [4]), (1, 3, [3, 1]), (2, 3, [4])])
def test_streaming_windows_preserve_exact_batches_siblings_and_seeds(width, window_batches, sizes):
    candidates = _samples("mix", "zero", "length", "last")
    options = dict(samples_per_prompt=4, prompts_per_batch=width)
    expected, before, _ = _run_frozen_fixture(_config(4, **options), candidates)
    config = _config(4, streaming=True, streaming_window_batches=window_batches, **options)
    actual, report, calls = _run_frozen_fixture(config, candidates)
    assert calls == [(size, "streaming") for size in sizes]
    assert actual == expected
    assert report["by_prompt"] == before["by_prompt"]
    assert report["settings"]["streaming_window_batches"] == window_batches
    for old, new in zip(before["rounds"], report["rounds"], strict=True):
        for key in ("round", "within_batch_round", "request_seed", "group_ids"):
            assert new[key] == old[key]
        assert new["wall_seconds"] is None
    timing = report["global"]["timing"]
    assert "streaming_batch_wall_seconds" not in timing
    assert len(timing["streaming_window_wall_seconds"]) == len(sizes)
    assert timing["screening_wall_seconds"] == sum(timing["streaming_window_wall_seconds"]) > 0


def test_streaming_releases_previous_window_before_dispatching_next_window():
    config = _config(4, streaming=True, prompts_per_batch=1, samples_per_prompt=4, streaming_window_batches=2)
    _, _, calls = _run_frozen_fixture(
        config, _samples("mix", "zero", "length", "last"), check_window_release=True
    )
    assert calls == [(2, "streaming"), (2, "streaming")]


def test_incomplete_later_batch_cannot_return_a_partial_selection():
    config = _config(4, streaming=True, prompts_per_batch=2, samples_per_prompt=4, streaming_window_batches=2)
    runtime = SimpleNamespace(run_prompt_screening=lambda _: (None,) * 3)
    with pytest.raises(ValueError, match="one result per logical screening round"):
        screen_prompts(config, runtime, _samples("a", "b", "c", "d"))


def test_streaming_incomplete_rounds_fail_closed():
    config = _config(2, streaming=True)
    runtime = SimpleNamespace(run_prompt_screening=lambda _: ())
    with pytest.raises(ValueError, match="one result per logical screening round"):
        screen_prompts(config, runtime, _samples("a", "b"))


def test_request_wall_tail_uses_observed_denominator():
    from titaninfra.rl.prompt_filter import _duration_summary

    assert _duration_summary(range(1, 101), include_tail=True) == {
        "observations": 100,
        "p50": 50,
        "p95": 95,
        "p99": 99,
        "max": 100,
    }
