"""Disabled session diagnostics still have to route, persist and recover."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.rl import test_runtime as runtime_cases
from titaninfra.monitoring.lifecycle import resolve_lifecycle
from titaninfra.rl.runtime import monarch


def _forbidden(*args, **kwargs):
    pytest.fail("optional monitoring ran with train.logging.enabled=False")


def _disabled(config):
    return config.model_copy(update={"train": {"logging": {"enabled": False}}})


def test_environment_session_switch_preserves_errors_and_cleanup(monkeypatch):
    from tests.rl.test_environment_service import _assistant, _Factory, _sample
    from titaninfra.rl.environments.actor import EnvRemoteError
    from titaninfra.rl.services import environment

    factory = _Factory()
    failed = Mock()
    monkeypatch.setattr(monarch, "_resolve_trusted_path", lambda *a, **k: factory)
    monkeypatch.setattr(environment, "configure_worker_logging", _forbidden)
    monkeypatch.setattr(environment.logger, "info", _forbidden)
    monkeypatch.setattr(environment.logger, "exception", failed)
    config = _disabled(runtime_cases._make_config(environment=runtime_cases._actor_environment()))
    service = monarch.EnvironmentActorFactory(config).build()

    async def exercise():
        await service.start_session("ok", _sample())
        assert not (await service.step_session("ok", _assistant("a"))).done
        assert await service.close_session("ok") is None
        assert await service.close_session("ok") is None
        await service.start_session("bad", _sample())
        factory.envs[-1].step_error = ValueError("bad action")
        factory.envs[-1].close_error = RuntimeError("cleanup failed")
        error = await service.step_session("bad", _assistant("b"))
        assert isinstance(error, EnvRemoteError) and "bad action" in error.message
        assert await service.close_all_sessions() == 1
        assert await service.close_all_sessions() == 0

    asyncio.run(exercise())
    assert [env.close_calls for env in factory.envs] == [1, 1]
    failed.assert_called_once()


@pytest.mark.parametrize("reject", [False, True])
def test_rollout_group_switch_preserves_completion_and_budget(monkeypatch, reject):
    from tests.rl import test_rollout_service as cases
    from titaninfra.rl.services import rollout
    from titaninfra.rl.types import RolloutStatus

    monkeypatch.setattr(rollout.logger, "info", _forbidden)
    monkeypatch.setattr(monarch, "_build_renderer", lambda *a, **k: cases._renderer())
    monkeypatch.setattr(monarch, "_resolve_trusted_path", lambda *a, **k: cases._single_turn_rollout)
    monkeypatch.setattr(monarch, "_resolve_rubric_callables", lambda config: (cases._RecordingRubric(), None))
    config = _disabled(runtime_cases._make_config())
    if reject:
        config = config.model_copy(update={"rollout": {"max_prompt_tokens": 1}})
    generator = cases._FakeGenerator()
    service = monarch.RolloutServiceFactory(config, runtime_cases._HF_CKPT_PATH).build(generator=generator)
    group = asyncio.run(service.run_group(cases._sample(), "g1", cases._GROUP_SIZE, cases._POLICY_VERSION))
    expected = RolloutStatus.FIRST_PROMPT_TOO_LONG if reject else RolloutStatus.COMPLETED
    assert [r.status for r in group.rollouts] == [expected] * cases._GROUP_SIZE
    assert len(generator.calls) == (0 if reject else cases._GROUP_SIZE)


def test_disabled_router_and_pipeline_keep_publication_and_checkpoint(monkeypatch):
    from tests.rl import test_pipelined_runtime as pipeline
    from titaninfra.rl.scheduling import pipelined
    from titaninfra.rl.services import rollout_router

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    for module in (rollout_router, pipelined):
        monkeypatch.setattr(module, "configure_worker_logging", _forbidden)
        monkeypatch.setattr(module.logger, "info", _forbidden)
    monkeypatch.setattr(pipelined, "_log_event", _forbidden)
    monkeypatch.setattr(pipelined, "_log_commit_event", _forbidden)
    monkeypatch.setattr(monarch.logger, "info", _forbidden)
    config = _disabled(pipeline._age1_config(rollout_workers=2))
    actor = pipeline._RewardingRolloutMeshActor([], ranks=2)
    seams = runtime_cases._make_seams(config, rollout_actor=actor, train_result=1)
    pipeline._drop_factory(seams)
    runtime = runtime_cases._make_runtime(config, seams)
    try:
        assert seams.generator_mesh.spawns[0][2][0].logging_enabled is False
        batch = runtime.prepare_step(pipeline._samples()).result(timeout=30)
        commit = runtime.commit_prepared(batch)
        result = runtime.wait_checkpoint(commit)
        assert result.committed_version == 1 and result.optimizer_updated and result.policy_age == 0
        assert [len(rank.run_group.calls) for rank in actor.ranks] == [1, 1]
        assert len(seams.trainer_actor.publish_weights.calls) == 1
        [(args, kwargs)] = seams.trainer_actor.save_checkpoint.calls
        assert args[0]["policy_version"] == args[0]["step_serial"] == 1
        assert kwargs == {"optimizer_updated": True}
    finally:
        runtime.close()


def test_disabled_worker_restart_keeps_snapshots_checkpoint_and_failure(tmp_path, monkeypatch):
    from tests.rl.test_monarch_actors import _call, _FakeTrainerService
    from titaninfra.monitoring.evidence import bind_engine_evidence
    from titaninfra.rl.runtime.actors import TrainerActor

    monkeypatch.setattr("titaninfra.rl.runtime.actors.time", SimpleNamespace(monotonic=_forbidden, time_ns=_forbidden))
    monkeypatch.setattr("monarch.actor.current_rank", lambda: SimpleNamespace(rank=0))
    for seam in (
        "titaninfra.monitoring.adapters.open_structured_logging",
        "titaninfra.monitoring.console.NativeConsoleCapture",
        "titaninfra.monitoring.resources.ResourceJournal",
        "titaninfra.monitoring.workers.logging.FileHandler",
    ):
        monkeypatch.setattr(seam, _forbidden)
    config = runtime_cases._make_config().model_copy(
        update={
            "train": {
                "dump_folder": str(tmp_path),
                "logging": {"enabled": False, "run_id": "same-run", "diagnostics": {"resources": {"enabled": True}}},
            }
        }
    )
    attempts = []
    for attempt, operation in enumerate(("save", "load"), start=1):
        identity = resolve_lifecycle(config.train, inferred_task="rl")
        assert identity.attempt == attempt
        factory = SimpleNamespace(run_identity=identity, config=config, build=_FakeTrainerService)
        actor = TrainerActor(factory)
        output = actor._worker_output
        assert output.monitor is output.native_console is output.handler is None
        engine = SimpleNamespace(model_parts=[], checkpointer=SimpleNamespace())
        bind_engine_evidence(output, engine)
        engine.checkpointer.event_observer(
            SimpleNamespace(
                operation=operation,
                step=3,
                stage="returned",
                path="step-3",
                elapsed_seconds=0.1,
            )
        )
        if attempt == 1:
            output.failure(RuntimeError("interrupted after save"))
        asyncio.run(_call(actor, "close"))
        assert output.resources_closed
        assert not list(identity.paths.workers.rglob("*.log"))
        assert not list(identity.paths.workers.rglob("native.*"))
        attempts.append(output.directory)

    for attempt, directory in enumerate(attempts, start=1):
        state = json.loads((directory / "run.json").read_text())
        snapshot = json.loads((directory / "model-snapshot.json").read_text())
        event = json.loads((directory / "checkpoint-events.jsonl").read_text())
        assert state["attempt"] == snapshot["attempt"] == event["attempt"] == attempt
        assert state["run_id"] == event["run_id"] == "same-run"
        assert state["status"] == ("failed" if attempt == 1 else "closed")
        assert event["operation"] == ("save" if attempt == 1 else "load")
        assert event["requested_step"] == 3
        if attempt == 1:
            assert state["primary_failure"]["error"] == "interrupted after save"


@pytest.mark.parametrize("fail", [False, True])
def test_disabled_service_close_skips_timing_but_preserves_shutdown_and_errors(monkeypatch, tmp_path, fail):
    from tests.rl import test_trainer_service as cases
    from titaninfra.rl.services import trainer

    config = cases._config(train=cases._train(logging={"enabled": False}))
    fakes = cases._initialize(cases._make_service(monkeypatch, tmp_path, config=config))
    service = fakes.service
    shutdown = Mock()
    service._transfer_engines = [SimpleNamespace(shutdown=shutdown)]
    failure = RuntimeError("checkpoint flush failed")
    close = Mock(side_effect=failure if fail else None)
    monkeypatch.setattr(fakes.engine, "close", close)
    monkeypatch.setattr(trainer, "time", SimpleNamespace(monotonic=_forbidden))
    monkeypatch.setattr(trainer.logger, "info", _forbidden)
    if fail:
        with pytest.raises(RuntimeError) as exc:
            cases._run(service.close())
        assert exc.value is failure
    else:
        cases._run(service.close())
        assert service._engine is service._batcher is None
    cases._run(service.close())
    shutdown.assert_called_once_with()
    close.assert_called_once_with()
