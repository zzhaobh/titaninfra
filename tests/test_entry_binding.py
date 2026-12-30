"""The public trainers bind once and establish ownership before doing work."""

import json
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.conftest import make_test_model_config, make_test_train_config
from titaninfra.config import StreamConfig


def test_importing_the_entry_points_does_not_provision_engines():
    script = """
import sys
class Block:
    def find_spec(self, fullname, path, target=None):
        if fullname in {"torch", "torchtitan", "vllm", "monarch", "titaninfra.engine", "titaninfra.rl.runtime.monarch"}:
            raise AssertionError(fullname)
sys.meta_path.insert(0, Block())
from titaninfra import RLTrainer, Trainer
from titaninfra.rl import RLTrainer as ExistingRLTrainer
assert ExistingRLTrainer is RLTrainer
assert callable(Trainer) and callable(RLTrainer.run)
"""
    subprocess.run([sys.executable, "-B", "-c", script], check=True, timeout=60)


def test_offline_construction_defers_setup_and_reuses_the_native_loop(monkeypatch):
    from torchtitan.trainer import Trainer as TorchTitanTrainer
    from torchtitan.training_engine import TrainingEngine as TorchTitanTrainingEngine

    from titaninfra import OfflineTrainer, Trainer, TrainResult
    from titaninfra.engine import pretrain
    from titaninfra.engine.train_step import TrainingEngine
    from titaninfra.planning import admission

    assert OfflineTrainer.__bases__ == (TorchTitanTrainer,)
    assert OfflineTrainer.train is TorchTitanTrainer.train
    assert TrainingEngine.__bases__ == (TorchTitanTrainingEngine,)
    setup = Mock(return_value=None)
    monkeypatch.setattr(TorchTitanTrainer, "__init__", setup)
    bind = Mock(return_value=None)
    monkeypatch.setattr(admission, "bind_report", bind)
    model = make_test_model_config(name="qwen3/0.6B")
    train = make_test_train_config(steps=1, scheduler={"warmup_steps": 0})
    streams = [StreamConfig(local="/train", tokenizer_name="qwen3")]
    result = TrainResult("pretrain", None, 1, model.name)
    launch = Mock(return_value=result)
    monkeypatch.setattr(pretrain, "run_train", launch)
    request = OfflineTrainer(model, train, streams)
    setup.assert_not_called()
    bind.assert_not_called()
    launch.assert_not_called()
    assert request.run() is result
    assert launch.call_args.kwargs["_trainer"] is request
    bind.assert_called_once()
    with pytest.raises(RuntimeError, match="already started"):
        request.run()
    launch.assert_called_once()
    assert Trainer(model, train, streams) is result
    assert isinstance(launch.call_args.kwargs["_trainer"], OfflineTrainer)
    assert launch.call_args.kwargs["_trainer"] is not request
    assert launch.call_count == 2


@pytest.mark.parametrize("stale", [False, True])
def test_ordinary_plan_precedes_bundle_resolution_and_is_forwarded_once(monkeypatch, stale):
    from titaninfra import Trainer
    from titaninfra.data import grain_processors
    from titaninfra.engine import pretrain
    from titaninfra.planning import admission
    from titaninfra.utils import distributed

    model = make_test_model_config(name="qwen3/8B")
    stream = StreamConfig(local="/train", tokenizer_name="qwen3")
    validation = StreamConfig(local="/eval", tokenizer_name="qwen3")
    train = make_test_train_config(steps=4, scheduler={"warmup_steps": 1}, val_streams=[validation], eval_steps=1)
    before = train.model_dump_json()
    binding = (object(), "a" * 64)
    events = []

    def bind(*, model, train, streams, world_size):
        events.append("plan")
        assert streams == [stream]
        assert world_size == 4 and train.model_dump_json() == before
        if stale:
            raise ValueError("stale plan")
        return binding

    def bundle(source):
        events.append(source.local)
        return source.model_copy(update={"stream_id": source.local[1:]})

    launch = Mock()
    monkeypatch.setattr(distributed, "worker_world_size", lambda: 4)
    monkeypatch.setattr(admission, "bind_report", bind)
    monkeypatch.setattr(grain_processors, "bind_bundle", bundle)
    monkeypatch.setattr(pretrain, "run_train", launch)

    if stale:
        with pytest.raises(ValueError, match="stale plan"):
            Trainer(model, train, [stream])
        assert events == ["plan"]
        launch.assert_not_called()
    else:
        validator = Mock()
        result = Trainer(model, train, [stream], hf_ckpt_path="weights", task_name="trial", _batch_validator=validator)
        assert result is launch.return_value
        assert events == ["plan", "/train", "/eval"]
        launch.assert_called_once()
        received_model, received_train, streams, path, name = launch.call_args.args
        assert received_model is model and received_train is not train
        assert streams[0].stream_id == "train" and received_train.val_streams[0].stream_id == "eval"
        assert (path, name) == ("weights", "trial")
        assert launch.call_args.kwargs["_binding"] is binding
        assert launch.call_args.kwargs["_batch_validator"] is validator
    assert stream.stream_id is None and train.model_dump_json() == before


def test_rl_admission_rejection_precedes_recovery_and_output(tmp_path, monkeypatch):
    from tests.rl.test_rl_trainer import _make_config
    from titaninfra.planning import admission
    from titaninfra.rl import trainer

    requested = _make_config(tmp_path)
    before = requested.model_dump_json()

    def reject(*, rl):
        assert rl is not requested and rl.train is not requested.train
        assert rl.model_dump_json() == before
        raise ValueError("stale plan")

    monkeypatch.setattr(admission, "bind_launch", reject)
    monkeypatch.setattr(trainer, "_resolve_run_effort", lambda _: pytest.fail("read recovery state"))
    monkeypatch.setattr(trainer.RLTrainer, "_run_with_output", lambda _: pytest.fail("created output"))
    with pytest.raises(ValueError, match="stale plan"):
        trainer.RLTrainer(requested).run()
    assert requested.model_dump_json() == before


@pytest.mark.parametrize("injected, reject", [(False, False), (True, False), (True, True)])
def test_rl_admission_observation_and_cleanup_order(tmp_path, monkeypatch, injected, reject):
    from tests.rl.test_rl_trainer import _committed, _FakeRuntime, _make_config, _train
    from titaninfra.monitoring import preflight
    from titaninfra.planning import admission
    from titaninfra.planning.inputs import plan_inputs
    from titaninfra.rl import metrics_export, trainer
    from titaninfra.rl.runtime import monarch

    config = _make_config(tmp_path, train=_train(tmp_path, steps=1, accelerator_graph="off", enable_wandb=False))
    before = config.model_dump_json()
    candidate = SimpleNamespace(
        shapes=SimpleNamespace(layouts=("planned",)),
        inputs=plan_inputs(config.model, config.train, dp=None, rl=config),
    )
    events = []
    runtime = _FakeRuntime([_committed(1)])
    runtime.trainer_performance = object()
    runtime.gpu_topology = object()
    validate = trainer._validated_initial_state

    def bind(*, rl):
        assert rl.model_dump_json() == before
        events.append("plan")
        return candidate

    def resolve(resources, *, check_available):
        assert check_available is (not injected)
        events.append("devices")
        return ["8", "2", "4"]

    def launch(snapshot, path, **options):
        assert snapshot is not config and path == "weights"
        if injected:
            assert not options
        else:
            assert options["planned_shapes"] is candidate.shapes
            assert options["run_identity"].paths.run_manifest.is_file()
        events.append("runtime")
        return runtime

    def verify(approved, identity, topology, devices):
        assert approved is candidate and topology is runtime.gpu_topology
        assert devices == {0: "8", 1: "2", 2: "4"}
        events.append("workers")
        if reject:
            raise ValueError("worker drift")
        return {"verified": True}

    def exporter(snapshot, output):
        assert json.loads(output.paths.run_manifest.read_text())["preflight"] == {"observed": None}
        events.append("exporter")

        def performance(rl, owner, receipt):
            assert rl is snapshot and owner is output and receipt is runtime.trainer_performance
            assert output.state["preflight"]["observed"] == {"verified": True}
            events.append("performance")

        def close():
            assert runtime.close_calls == 1
            events.append("closed")

        return SimpleNamespace(
            bind_trainer_performance=performance, export_step=lambda **kw: events.append("step"), close=close
        )

    def resume(raw, steps):
        events.append("resume")
        return validate(raw, steps)

    monkeypatch.setattr(admission, "bind_launch", bind)
    monkeypatch.setattr(monarch, "resolve_device_ids", resolve)
    monkeypatch.setattr(preflight, "plan_record", lambda *a, **kw: {"observed": None})
    monkeypatch.setattr(preflight, "verify_rl_workers", verify)
    monkeypatch.setattr(metrics_export, "build_rl_metrics_exporter", exporter)
    monkeypatch.setattr(trainer, "_default_runtime_factory", launch)
    monkeypatch.setattr(trainer, "_validated_initial_state", resume)
    driver = trainer.RLTrainer(config, "weights", runtime_factory=launch if injected else None)
    if reject:
        with pytest.raises(ValueError, match="worker drift"):
            driver.run()
        assert not runtime.received_sample_batches
    else:
        assert driver.run().steps == 1
    after = [] if reject else ["performance", "resume", "step"]
    assert events == ["plan", "devices", "exporter", "runtime", "workers", *after, "closed"]
    assert runtime.close_calls == 1
    assert driver._admitted is None and config.model_dump_json() == before
