"""Frozen screening shares group credits across logical rounds."""

import asyncio
from types import SimpleNamespace

import pytest

from titaninfra.rl.config import GRPOConfig
from titaninfra.rl.runtime.monarch import MonarchRuntime
from titaninfra.rl.scheduling.controller import ControllerStateError, SyncController
from titaninfra.rl.services.rollout import evaluation_request_id
from titaninfra.rl.types import Rollout, RolloutGroup, RolloutStatus, RubricOutput, Sample

_SAMPLES = tuple(Sample(f"p{i}", ({"role": "user", "content": "Test"},)) for i in range(4))


def _controller(rollout, probe):
    algorithm = GRPOConfig(
        group_size=4, num_prompts_per_step=2, clip_epsilon=0.2, kl_coef=0.0,
        normalize_advantage=True, advantage_epsilon=1e-6,
    )
    return SyncController(
        SimpleNamespace(run_group=rollout), None, SimpleNamespace(probe=probe),
        algorithm, max_concurrent_rollout_groups=2,
    )


def test_second_round_starts_while_first_round_still_has_a_live_group():
    async def exercise():
        second_round_started = asyncio.Event()
        calls = []
        probes = []

        async def rollout(sample, group_id, siblings, version, *, request_seed):
            calls.append((sample.sample_id, group_id, siblings, version, request_seed))
            if request_seed == 1729 and sample is _SAMPLES[0]:
                await second_round_started.wait()
            if request_seed == 1730:
                second_round_started.set()
            return RolloutGroup(
                group_id, sample.sample_id,
                tuple(
                    Rollout(sample.sample_id, version, RolloutStatus.COMPLETED, (), RubricOutput(float(i == 0)))
                    for i in range(siblings)
                ),
            )

        async def probe(version):
            probes.append(version)

        controller = _controller(rollout, probe)
        results = await asyncio.wait_for(controller.freeze_screening(_SAMPLES, request_seeds=(1729, 1730)), 5)
        assert calls == [
            (sample.sample_id, f"diagnostic{serial}-{index}", 4, 0, seed)
            for serial, seed in enumerate((1729, 1730), start=1)
            for index, sample in enumerate(_SAMPLES)
        ]
        assert len({
            evaluation_request_id(seed, sample_id, sibling)
            for sample_id, _, siblings, _, seed in calls for sibling in range(siblings)
        }) == 32
        assert [
            tuple(g.sample_id for g in result.rollout_groups) for result in results
        ] == [tuple(s.sample_id for s in _SAMPLES)] * 2
        assert all(not result.optimizer_updated and result.committed_version == 0 for result in results)
        assert probes == [0]
        assert controller._step_serial == controller._data_cursor == 0

    asyncio.run(exercise())


def test_frozen_screening_failure_cancels_active_and_queued_groups():
    async def exercise():
        started = []
        cancelled = asyncio.Event()

        async def rollout(sample, group_id, siblings, version, *, request_seed):
            started.append(group_id)
            if sample is _SAMPLES[0]:
                try:
                    await asyncio.Event().wait()
                finally:
                    cancelled.set()
            raise RuntimeError("injected rollout failure")

        controller = _controller(rollout, None)
        with pytest.raises(RuntimeError, match="injected rollout failure"):
            await asyncio.wait_for(controller.freeze_screening(_SAMPLES, request_seeds=(1729, 1730)), 5)
        assert cancelled.is_set()
        assert not controller._evaluation_active
        with pytest.raises(ControllerStateError):
            await controller.freeze_step(_SAMPLES[:2])

    asyncio.run(exercise())


def test_runtime_accepts_short_tail_and_keeps_configured_round_seeds():
    async def exercise():
        calls = []

        async def freeze(samples, *, request_seeds):
            calls.append((samples, request_seeds))
            return ()

        settings = SimpleNamespace(
            enabled=True, samples_per_prompt=8, sample_count=6, seed=1729,
            resolve_prompts_per_batch=lambda **_: 4,
        )
        runtime = SimpleNamespace(
            _step_lock=asyncio.Lock(), _screening_only=True,
            _controller=SimpleNamespace(freeze_screening=freeze),
            _config=SimpleNamespace(
                prompt_filter=settings, algorithm=SimpleNamespace(group_size=4),
                resources=SimpleNamespace(global_rollout_pool=True, generator_gpus=8),
            ),
        )
        run = MonarchRuntime._run_prompt_screening_async
        await run(runtime, _SAMPLES)
        await run(runtime, _SAMPLES[:2])
        assert calls == [(_SAMPLES, (1729, 1730)), (_SAMPLES[:2], (1729, 1730))]
        with pytest.raises(ValueError, match="short final batch"):
            await run(runtime, _SAMPLES[:3])
        runtime._screening_only = False
        with pytest.raises(ValueError, match="dedicated"):
            await run(runtime, _SAMPLES)

    asyncio.run(exercise())


def test_cross_batch_window_admits_the_next_batch_before_earlier_tail_and_preserves_ids():
    async def exercise():
        later = asyncio.Event()
        calls = []
        probes = []
        active = peak = 0

        async def rollout(sample, group_id, siblings, version, *, request_seed):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            calls.append((sample.sample_id, group_id, siblings, version, request_seed))
            try:
                if group_id == "diagnostic1-0":
                    await later.wait()
                if group_id == "diagnostic3-0":
                    later.set()
                return RolloutGroup(
                    group_id,
                    sample.sample_id,
                    tuple(
                        Rollout(sample.sample_id, version, RolloutStatus.COMPLETED, (), RubricOutput(float(i == 0)))
                        for i in range(siblings)
                    ),
                )
            finally:
                active -= 1

        async def probe(version):
            probes.append(version)

        controller = _controller(rollout, probe)
        results = await asyncio.wait_for(
            controller.freeze_screening(_SAMPLES, request_seeds=(1729, 1730), batch_width=3),
            timeout=5,
        )
        batches = (_SAMPLES[:3], _SAMPLES[3:])
        rounds = [(batch, seed) for batch in batches for seed in (1729, 1730)]
        expected = [
            (sample.sample_id, f"diagnostic{serial}-{index}", 4, 0, seed)
            for serial, (batch, seed) in enumerate(rounds, start=1)
            for index, sample in enumerate(batch)
        ]
        assert calls == expected
        assert peak == 2 and active == 0 and probes == [0]
        assert [[(group.sample_id, group.group_id) for group in result.rollout_groups] for result in results] == [
            [(sample.sample_id, f"diagnostic{serial}-{index}") for index, sample in enumerate(batch)]
            for serial, (batch, _) in enumerate(rounds, start=1)
        ]
        assert controller._diagnostic_serial == 4
        assert controller._step_serial == controller._data_cursor == 0
        assert all(not result.optimizer_updated and result.committed_version == 0 for result in results)

    asyncio.run(exercise())


def test_cross_batch_failure_cancels_prior_tail_and_latches_controller():
    async def exercise():
        cancelled = asyncio.Event()
        calls = []

        async def rollout(sample, group_id, siblings, version, *, request_seed):
            calls.append(group_id)
            if group_id == "diagnostic1-0":
                try:
                    await asyncio.Event().wait()
                finally:
                    cancelled.set()
            if group_id == "diagnostic3-0":
                raise RuntimeError("second batch failure")
            return RolloutGroup(
                group_id,
                sample.sample_id,
                tuple(
                    Rollout(sample.sample_id, version, RolloutStatus.COMPLETED, (), RubricOutput(float(i == 0)))
                    for i in range(siblings)
                ),
            )

        controller = _controller(rollout, None)
        with pytest.raises(RuntimeError, match="second batch failure"):
            await asyncio.wait_for(
                controller.freeze_screening(_SAMPLES[:3], request_seeds=(1, 2), batch_width=2), timeout=5
            )
        assert cancelled.is_set()
        assert not controller._evaluation_active
        assert controller._step_serial == controller._data_cursor == 0
        assert calls.count("diagnostic3-0") == 1
        with pytest.raises(ControllerStateError):
            await controller.freeze_screening(_SAMPLES, request_seeds=(1, 2), batch_width=2)

    asyncio.run(exercise())


def test_cancelled_cross_batch_caller_drains_work_and_retries_without_committing():
    async def exercise():
        later_started = asyncio.Event()
        blocked = {}
        active = set()
        calls = []
        probes = []
        interrupt = True

        async def rollout(sample, group_id, siblings, version, *, request_seed):
            calls.append((sample.sample_id, group_id, version, request_seed))
            active.add(group_id)
            try:
                if interrupt and group_id in ("diagnostic1-0", "diagnostic3-0"):
                    blocked[group_id] = asyncio.get_running_loop().create_future()
                    if group_id == "diagnostic3-0":
                        later_started.set()
                    await blocked[group_id]
                return RolloutGroup(
                    group_id,
                    sample.sample_id,
                    tuple(
                        Rollout(sample.sample_id, version, RolloutStatus.COMPLETED, (), RubricOutput(float(i == 0)))
                        for i in range(siblings)
                    ),
                )
            finally:
                active.remove(group_id)

        async def probe(version):
            probes.append(version)

        controller = _controller(rollout, probe)
        totals = dict(controller._totals)
        task = asyncio.create_task(controller.freeze_screening(_SAMPLES, request_seeds=(1729, 1730), batch_width=2))
        await asyncio.wait_for(later_started.wait(), timeout=5)
        assert active == {"diagnostic1-0", "diagnostic3-0"}
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not active and all(future.cancelled() for future in blocked.values())
        assert not controller._evaluation_active and not controller._failed
        assert controller._version == controller._step_serial == controller._data_cursor == 0
        assert controller._totals == totals and controller._prompt_filter is None and not probes
        # Diagnostic IDs are never reused after cancellation. A delayed
        # completion cannot fulfill a cancelled future or enter the retry.
        for future in blocked.values():
            with pytest.raises(asyncio.InvalidStateError):
                future.set_result("late")
        old_ids = {group_id for _, group_id, _, _ in calls}
        interrupt = False
        calls.clear()
        results = await asyncio.wait_for(
            controller.freeze_screening(_SAMPLES, request_seeds=(1729, 1730), batch_width=2), timeout=5
        )
        assert not old_ids.intersection(group_id for _, group_id, _, _ in calls)
        assert len(calls) == 8 and probes == [0]
        assert all(result.committed_version == 0 and not result.optimizer_updated for result in results)
        assert controller._version == controller._step_serial == controller._data_cursor == 0
        assert controller._totals == totals and not active

    asyncio.run(exercise())


def test_runtime_window_preserves_width_and_rejects_partial_or_oversized_calls():
    async def exercise():
        calls = []

        async def freeze(samples, *, request_seeds, batch_width):
            calls.append((samples, request_seeds, batch_width))
            return ()

        settings = SimpleNamespace(
            enabled=True,
            streaming=True,
            streaming_window_batches=2,
            samples_per_prompt=8,
            sample_count=7,
            seed=1729,
            resolve_prompts_per_batch=lambda **_: 2,
        )
        runtime = SimpleNamespace(
            _step_lock=asyncio.Lock(),
            _screening_only=True,
            _controller=SimpleNamespace(freeze_screening=freeze),
            _config=SimpleNamespace(
                prompt_filter=settings,
                algorithm=SimpleNamespace(group_size=4),
                resources=SimpleNamespace(global_rollout_pool=True, generator_gpus=8),
            ),
        )
        run = MonarchRuntime._run_prompt_screening_async
        await run(runtime, _SAMPLES)
        await run(runtime, _SAMPLES[:3])
        assert calls == [(_SAMPLES, (1729, 1730), 2), (_SAMPLES[:3], (1729, 1730), 2)]
        for bad in ((), _SAMPLES[:2], _SAMPLES + _SAMPLES[:1]):
            with pytest.raises(ValueError, match="complete window"):
                await run(runtime, bad)
        settings.sample_count = 3
        await run(runtime, _SAMPLES[:3])
        with pytest.raises(ValueError, match="complete window"):
            await run(runtime, _SAMPLES)
        settings.streaming = False
        with pytest.raises(ValueError, match="requires enabled streaming"):
            await run(runtime, _SAMPLES)

    asyncio.run(exercise())
