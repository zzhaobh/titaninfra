"""Monarch prompt-screening startup and GPU handoff with fake process meshes."""

import pytest

from tests.rl.test_runtime import _FakeRolloutMeshActor, _make_config, _make_seams
from titaninfra.rl.config import PromptFilterConfig
from titaninfra.rl.runtime import monarch
from titaninfra.rl.scheduling.controller import ControllerStateError, RunState
from titaninfra.rl.types import Sample


def _screening_seams(monkeypatch, *, generator_close_error=None):
    config = _make_config(trainer_gpus=2, generator_gpus=2)
    config = config.model_copy(
        update={
            "resources": config.resources.model_copy(update={"global_rollout_pool": True}),
            "prompt_filter": PromptFilterConfig(enabled=True, sample_count=4, prompts_per_batch=4),
        }
    )
    rollout_actor = _FakeRolloutMeshActor([], ranks=1)
    seams = _make_seams(config, generator_close_error=generator_close_error, rollout_actor=rollout_actor)

    def reject_training(*args, **kwargs):
        pytest.fail("screening entered a trainer, task-binding or checkpoint startup path")

    monkeypatch.setattr(monarch, "TrainerServiceFactory", reject_training)
    monkeypatch.setattr(monarch, "_bound_checkpoint_step", reject_training)
    monkeypatch.setattr(monarch, "bind_task_pair", reject_training)
    monkeypatch.setattr(monarch, "_make_default_spawn_gpu_meshes", reject_training)

    def spawn_generators(ids):
        assert ids == ["4", "7"]
        yield from seams.generator_meshes

    monkeypatch.setattr(monarch, "_spawn_generator_meshes", spawn_generators)
    kwargs = {
        "device_ids": ["4", "7"],
        "spawn_rollout_mesh": seams.kwargs["spawn_rollout_mesh"],
        "setup_elastic_env": reject_training,
        "screening_only": True,
    }
    return config, seams, kwargs


@pytest.mark.parametrize("scrape", [False, True])
def test_unbound_screening_uses_separate_health_journal(monkeypatch, tmp_path, scrape):
    import asyncio

    from titaninfra.rl.runtime import serving_health

    config, _, kwargs = _screening_seams(monkeypatch)
    data = config.model_dump()
    data["diagnostics"]["resources"] = {"enabled": True, "vllm_scrape": scrape}
    config = type(config).model_validate(data)
    assert config.train.logging.resources.vllm_scrape is scrape
    observations = []

    async def watch(replicas, path, *, interval, timeout, progress):
        observations.append((len(replicas), path, len(progress)))
        await asyncio.Event().wait()

    monkeypatch.setattr(serving_health, "watch_replicas", watch)
    runtime = monarch.MonarchRuntime(config, "/snapshot", screening_root=tmp_path, **kwargs)
    try:
        assert runtime.run_identity is None
        assert (runtime._serving_health is not None) == scrape
    finally:
        runtime.close()
    assert runtime._serving_health is None
    assert observations == ([(2, tmp_path / "screening_health.jsonl", 2)] if scrape else [])


def test_screening_starts_born_generators_and_reward_workers_without_training(monkeypatch):
    config, seams, kwargs = _screening_seams(monkeypatch)
    runtime = monarch.MonarchRuntime(config, "/snapshot", **kwargs)
    try:
        assert runtime.initial_state["policy_version"] == 0
        assert runtime.run_identity is None
        assert not seams.trainer_mesh.spawns
        assert seams.cpu_calls == [1]
        assert "generator_0.start" in seams.events and "generator_1.start" in seams.events
        for mesh in seams.generator_meshes:
            (factory,) = mesh.spawns[0][2]
            assert "--weight-transfer-config" not in factory.server_command
        normal_command, _, _ = monarch._default_generator_server_spec(config, "/snapshot")
        assert "--weight-transfer-config" in normal_command

        samples = tuple(Sample(str(i), ({"role": "user", "content": str(i)},)) for i in range(4))
        rollout = runtime.run_rollout_test(
            samples, include_groups=True, request_seed=config.prompt_filter.seed, prompt_screening=True
        )
        assert rollout.state is RunState.COMMITTED
        assert not rollout.optimizer_updated
        assert tuple(group.sample_id for group in rollout.rollout_groups) == ("0", "1", "2", "3")
        assert len(seams.rollout_actor.ranks[0].run_group.calls) == 4
        assert all(len(group.rollouts) == config.algorithm.group_size for group in rollout.rollout_groups)
        with pytest.raises(ControllerStateError, match="cannot train"):
            runtime.run_step(samples)
        with pytest.raises(RuntimeError, match="active"):
            runtime.bind_prompt_filter({})
    finally:
        runtime.close()

    runtime.close()
    assert [mesh.stop_calls for mesh in [seams.rollout_mesh, *seams.generator_meshes, seams.trainer_mesh]] == [
        1,
        1,
        1,
        0,
    ]


@pytest.mark.parametrize("failing_service", ["actor", "mesh"])
def test_screening_close_failure_never_confirms_handoff(monkeypatch, failing_service):
    error = RuntimeError("failed teardown")
    config, seams, kwargs = _screening_seams(
        monkeypatch, generator_close_error=error if failing_service == "actor" else None
    )
    if failing_service == "mesh":
        seams.generator_meshes[1]._stop_error = error
    runtime = monarch.MonarchRuntime(config, "/snapshot", **kwargs)
    with pytest.raises(RuntimeError, match="did not confirm"):
        runtime.close()
    with pytest.raises(RuntimeError, match="did not confirm"):
        runtime.close()
    assert seams.rollout_mesh.stop_calls == 1
    assert [mesh.stop_calls for mesh in seams.generator_meshes] == [1, 1]


def test_partial_screening_provision_stops_already_allocated_meshes(monkeypatch):
    config, seams, kwargs = _screening_seams(monkeypatch)

    def broken_spawn(_):
        yield seams.generator_meshes[0]
        raise RuntimeError("second generator mesh failed")

    monkeypatch.setattr(monarch, "_spawn_generator_meshes", broken_spawn)
    with pytest.raises(RuntimeError, match="second generator mesh failed"):
        monarch.MonarchRuntime(config, "/snapshot", **kwargs)
    assert seams.rollout_mesh.stop_calls == 1
    assert [mesh.stop_calls for mesh in seams.generator_meshes] == [1, 0]


def test_screening_accepts_only_full_or_configured_final_batch(monkeypatch):
    config, seams, kwargs = _screening_seams(monkeypatch)
    settings = config.prompt_filter.model_copy(update={"sample_count": 5})
    config = config.model_copy(update={"prompt_filter": settings})
    samples = tuple(Sample(str(i), ({"role": "user", "content": str(i)},)) for i in range(5))
    runtime = monarch.MonarchRuntime(config, "/snapshot", **kwargs)
    try:
        options = {"include_groups": True, "request_seed": settings.seed, "prompt_screening": True}
        with pytest.raises(ValueError, match="complete batch or the configured short final batch"):
            runtime.run_rollout_test(samples[:2], **options)
        assert not seams.rollout_actor.ranks[0].run_group.calls
        full = runtime.run_rollout_test(samples[:4], **options)
        tail = runtime.run_rollout_test(samples[4:], **options)
        assert [group.sample_id for group in (*full.rollout_groups, *tail.rollout_groups)] == [str(i) for i in range(5)]
        assert not full.optimizer_updated and not tail.optimizer_updated
    finally:
        runtime.close()
