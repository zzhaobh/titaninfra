"""CPU contracts for the position-control template. No allocation or simulator SDK required."""

import asyncio
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from recipes.vector_environment.simulation import MAX_STEPS, build, scenes
from titaninfra.rl.environments.vector import ActionBatch, ResetBatch, validate_reset, validate_step


def test_recipe_import_and_plan_need_no_runtime_or_device():
    code = """
import sys
sys.path.insert(0, sys.argv[1])

from recipes.vector_environment.grpo import config
from titaninfra.config import ClusterConfig, RLConfig, SyncConfig, VectorEnvironmentConfig, preflight

recipe = RLConfig.model_validate_json(config.model_dump_json())
env = recipe.environment
assert isinstance(env, VectorEnvironmentConfig)
assert isinstance(recipe.schedule, SyncConfig)
assert env.factory == "recipes.vector_environment.simulation:build"
assert env.dataset == "recipes.vector_environment.simulation:scenes"
assert env.require_session_score and env.max_turns == 8
assert recipe.algorithm.group_size == env.num_envs_per_worker == 4
assert recipe.train.global_batch_size == 4
assert env.max_context_tokens + recipe.rollout.max_response_tokens == recipe.train.seq_len
candidate = preflight(rl=recipe, cluster=ClusterConfig(nodes=1, gpus_per_node=4)).require_valid()
assert candidate.allocation.trainer_device_ids == (0, 1)
assert candidate.allocation.generator_device_ids == (2,)
assert candidate.allocation.environment_device_ids == (3,)
assert candidate.allocation.environment_slots == 4
assert {"torch", "torchtitan", "vllm", "monarch", "titaninfra.rl.trainer"}.isdisjoint(sys.modules)
"""
    subprocess.run(
        [sys.executable, "-IB", "-c", code, str(Path(__file__).resolve().parents[2])], check=True, timeout=60
    )


def test_scene_order_siblings_partial_reset_and_replay():
    samples = tuple(scenes())
    assert samples == tuple(scenes())
    assert len({s.sample_id for s in samples}) == len(samples)
    sample = samples[0]
    seed = sample.metadata["scene_seed"]
    engine = build("cpu", 3)
    try:
        reset = ResetBatch((2, 0), (sample.sample_id,) * 2, (seed,) * 2)
        start = engine.reset(reset)
        validate_reset(reset, start)
        assert start.observations[0] == start.observations[1]
        assert start.state_digests[0] == start.state_digests[1]
        x = json.loads(start.observations[0])["x"]
        action = ((-math.copysign(5.0, x),),)
        request = ActionBatch((2,), (action,))
        first = engine.step(request)
        validate_step(request, first)
        assert first.rewards == (15 / 16,)
        assert json.loads(first.observations[0]) == {"x": x - math.copysign(1, x), "steps": 1}
        assert first.state_digests[0] != start.state_digests[0]

        changed = engine.reset(ResetBatch((2,), (sample.sample_id,), (seed + 1,)))
        assert changed.state_digests[0] != start.state_digests[0]
        replay = engine.reset(ResetBatch((2,), (sample.sample_id,), (seed,)))
        assert replay.state_digests[0] == start.state_digests[0]
        # Slot 0 was waiting during both partial resets and the first action.
        both = engine.step(ActionBatch((0, 2), (action, action)))
        assert both.state_digests == first.state_digests * 2
        assert both.observations == first.observations * 2
    finally:
        engine.close()
        engine.close()
    with pytest.raises(RuntimeError, match="closed"):
        engine.reset(reset)


def test_termination_on_last_step_and_timeout_have_distinct_rewards():
    engine = build("cpu", 2)
    try:
        initial = engine.reset(ResetBatch((1, 0), ("same", "same"), (7, 7)))
        x = json.loads(initial.observations[0])["x"]
        distance = int(abs(x))
        total = [0.0, 0.0]
        for turn in range(1, MAX_STEPS + 1):
            delta = -math.copysign(1.0, x) if turn > MAX_STEPS - distance else 0.0
            request = ActionBatch((1, 0), (((delta,),), ((0.0,),)))
            result = engine.step(request)
            validate_step(request, result)
            assert result.executed_lengths == (1, 1)
            assert result.terminated == (turn == MAX_STEPS, False)
            assert result.truncated == (False, turn == MAX_STEPS)
            total = [a + b for a, b in zip(total, result.rewards, strict=True)]
        assert total == [distance + 1 - MAX_STEPS / 16, -MAX_STEPS / 16]
        with pytest.raises(ValueError, match="reset"):
            engine.step(request)
    finally:
        engine.close()


def test_invalid_actions_and_inactive_slots_do_not_advance_peers():
    engine = build("cpu", 2)
    try:
        engine.reset(ResetBatch((0,), ("one",), (0,)))
        for chunk in (((0.0, 1.0),), ((0.0,), (1.0,))):
            with pytest.raises(ValueError, match="one action"):
                engine.step(ActionBatch((0,), (chunk,)))
        with pytest.raises(ValueError, match="capacity"):
            engine.reset(ResetBatch((2,), ("outside",), (0,)))
        with pytest.raises(ValueError, match="reset"):
            engine.step(ActionBatch((0, 1), (((1.0,),), ((1.0,),))))
        step = engine.step(ActionBatch((0,), (((0.0,),),)))
        assert json.loads(step.observations[0])["steps"] == 1
    finally:
        engine.close()


def test_service_replays_json_actions_and_returns_only_a_private_score():
    from titaninfra.rl.environments.actor import EnvRemoteError
    from titaninfra.rl.environments.message import EnvStep
    from titaninfra.rl.services.vector import VectorEnvironmentService
    from titaninfra.rl.types import RolloutStatus

    async def replay():
        sample = next(scenes())
        service = VectorEnvironmentService.from_factory(build, device="cpu", capacity=1, batch_wait_seconds=0.0)
        try:
            await service.start_session("bad", sample, 3, "old")
            bad = await service.step_session("bad", {"role": "assistant", "content": "[false]"}, "old", 1)
            assert bad == EnvStep(done=True, status=RolloutStatus.ERROR_PARSE)
            assert isinstance(await service.score_session("bad", 3, "old", 1), EnvRemoteError)
            await service.close_session("bad", "old")

            init = await service.start_session("episode", sample, 3, "lease")
            assert init.messages[:-1] == sample.messages
            observation = json.loads(init.messages[-1]["content"])
            assert set(observation) == {"x", "steps"}
            x = observation["x"]
            distance = int(abs(x))
            for turn in range(1, distance + 1):
                action = {"role": "assistant", "content": "[-1]" if x > 0 else "[1]"}
                reply = await service.step_session("episode", action, "lease", turn)
                assert reply.done == (turn == distance)
            score = await service.score_session("episode", 3, "lease", distance)
            assert score.sample_id == sample.sample_id and score.turn_count == distance < MAX_STEPS
            assert score.state_digest != init.initial_state_digest
            assert score.score == distance + 1 - distance / 16
            return score
        finally:
            await service.close_all_sessions()

    assert asyncio.run(replay()) == asyncio.run(replay())
