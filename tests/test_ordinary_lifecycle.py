import json
import logging
import os
import socket
import subprocess
import sys
from concurrent.futures import CancelledError, Future
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tests.conftest import make_test_model_config, make_test_train_config
from titaninfra.config import StreamConfig


def _streams(task):
    text = StreamConfig(tokenizer_name="qwen3", local="/unused/text")
    message = StreamConfig(tokenizer_name="qwen3", family="qwen3", local="/unused/messages",
                           data_type="messages", add_bos_eos=False)
    return [text] if task == "pretrain" else [message] if task == "sft" else [text, message]


def _checkpoint_output(tmp_path, task, **kwargs):
    from titaninfra.checkpointing.manager import TitanInfraCheckpointManager
    from titaninfra.monitoring.ordinary import OrdinaryRunOutput

    train = make_test_train_config(dump_folder=str(tmp_path), enable_wandb=False, **kwargs)
    output = OrdinaryRunOutput(make_test_model_config(name="qwen3/8B"), train, _streams(task),
                               stage=task, hf_ckpt_path=None, task_name=None)
    manager = object.__new__(TitanInfraCheckpointManager)
    manager.load_only = not train.logging.save_weights
    manager.last_save_model_only = train.last_save_model_only
    manager.async_mode = train.async_checkpoint
    manager.heartbeat_enabled = False
    manager.save_future = manager.staging_future = manager.stager = None
    manager.event_observer = output.observe_checkpoint
    engine = SimpleNamespace(num_completed_steps=0, checkpointer=manager)
    output.trainer = SimpleNamespace(engine=engine, close=manager.close)
    return output


@pytest.mark.parametrize("loading", [None, "streaming", "full_preload"])
def test_ordinary_input_dispatch_reaches_only_the_selected_loader(tmp_path, monkeypatch, loading):
    from titaninfra.checkpointing import grain as checkpoint
    from titaninfra.engine import grain, pretrain

    class Selected(Exception):
        pass

    def stop(name):
        def selected(*args, **kwargs):
            assert args[1] is train
            raise Selected(name)

        return selected

    model = make_test_model_config(name="qwen3/8B")
    options = {} if loading is None else {"data_loading": loading}
    train = make_test_train_config(dump_folder=str(tmp_path), tokenizer_path=str(tmp_path), **options)
    selection = SimpleNamespace(path=None, data=None, setup=lambda setup: setup)
    output = SimpleNamespace(schedule=SimpleNamespace(has_metrics=False), checkpoint=lambda setup: None)
    monkeypatch.setattr(checkpoint, "discover", lambda choose: selection)
    monkeypatch.setattr(grain, "loaders", stop("streaming"))
    monkeypatch.setattr(pretrain, "_run_torchtitan_token_backend", stop("full_preload"))
    with pytest.raises(Selected, match=loading or "streaming"):
        pretrain._run_train(model, train, _streams("pretrain"), _run_output=output, model_spec=SimpleNamespace())


def test_ordinary_entrypoint_rejects_bound_rollout_input_before_any_loader(monkeypatch):
    from tests.rl.public_config_fixtures import _make_config
    from titaninfra.engine import pretrain

    config = _make_config()
    monkeypatch.setattr(pretrain, "check_grain_runtime", lambda: pytest.fail("initialized Grain"))
    monkeypatch.setattr(pretrain, "_run_train", lambda *a, **kw: pytest.fail("started ordinary training"))
    with pytest.raises(ValueError, match="Ordinary training cannot consume an RL rollout"):
        pretrain.run_train(config.model, config.train, _streams("sft"))


@pytest.mark.parametrize("validated", [False, True])
def test_grain_progress_waits_for_validated_restore(tmp_path, validated):
    from titaninfra.checkpointing.manager import CheckpointEvent

    with nullcontext() if validated else pytest.raises(ValueError, match="corrupt"):
        with _checkpoint_output(tmp_path, "sft", logging={"save_weights": False}) as output:
            engine = output.trainer.engine
            output.observe_checkpoint(CheckpointEvent("load", "returned", .1, "ckpt", -1, True))
            assert output.state["last_durable_checkpoint"] is None
            engine.num_completed_steps = 3
            if not validated:
                raise ValueError("corrupt checkpoint")
            output.checkpoint_loaded()
            for path in output.paths.run_manifest, output.worker_state:
                restored = json.loads(path.read_text())
                assert restored["latest_effective_update"] == restored["last_durable_checkpoint"] == 3
            engine.num_completed_steps = 4
            assert engine.checkpointer.save(4, last_step=True) is False
    state = json.loads(output.paths.run_manifest.read_text())
    assert state["save_weights"] is False
    assert state["latest_effective_update"] == (4 if validated else None)
    assert state["last_durable_checkpoint"] == (3 if validated else None)


def test_grain_progress_logging_failure_preserves_training_error(tmp_path, monkeypatch):
    from titaninfra.checkpointing.manager import CheckpointEvent

    def unavailable():
        raise OSError("manifest unavailable")

    primary = RuntimeError("training failed")
    with pytest.raises(RuntimeError) as caught:
        with _checkpoint_output(tmp_path, "sft", logging={"save_weights": False}) as output:
            output.observe_checkpoint(CheckpointEvent("load", "returned", .1, "ckpt", -1, True))
            output.trainer.engine.num_completed_steps = 3
            monkeypatch.setattr(output, "persist", unavailable)
            output.checkpoint_loaded()
            assert output.state["checkpoint_events"]["recorder_failures"] == 1
            raise primary
    assert caught.value is primary
    assert output.state["status"] == "failed"
    assert output.state["last_durable_checkpoint"] == 3


@pytest.mark.parametrize("restored_step", [0, 2])
@pytest.mark.parametrize("loading", [None, "full_preload"])
def test_ordinary_load_persists_once(tmp_path, restored_step, loading):
    from titaninfra.checkpointing.manager import CheckpointEvent

    options = {} if loading is None else {"data_loading": loading}
    with _checkpoint_output(tmp_path, "pretrain", **options) as output:
        output.trainer.engine.num_completed_steps = restored_step
        with patch.object(output, "persist", wraps=output.persist) as persist:
            output.observe_checkpoint(CheckpointEvent("load", "returned", .1, "ckpt", -1, True))
            persist.assert_called_once_with()
            if loading is None:
                # Grain confirms the restored step after validation. The legacy manager confirms it on return.
                assert output.state["last_durable_checkpoint"] is None
                persist.reset_mock()
                output.checkpoint_loaded()
                persist.assert_called_once_with()
        state = json.loads(output.paths.run_manifest.read_text())
        assert state["latest_effective_update"] == restored_step
        assert state["last_durable_checkpoint"] == (restored_step or None)


@pytest.mark.parametrize("loading", ["streaming", "full_preload"])
def test_ordinary_progress_excludes_model_export_and_missing_receipts(tmp_path, loading):
    with _checkpoint_output(tmp_path, "pretrain", data_loading=loading, last_save_model_only=True) as output:
        engine = output.trainer.engine
        receipts = iter([True, False, None, True])
        engine.checkpointer._save = lambda step, last: next(receipts)
        for step in range(1, 5):
            engine.num_completed_steps = step
            engine.checkpointer.save(step, step == 4)
    state = json.loads(output.paths.run_manifest.read_text())
    assert state["save_weights"] is True
    assert state["latest_effective_update"] == 4
    assert state["last_durable_checkpoint"] == 1
    assert state["checkpoint_events"]["durability_claim"] is False


# Async uploads are a legacy-only path. Grain requires synchronous full checkpoints.
class _Upload(Future):
    """Fail immediately if a monitor or cleanup tries to wait on an unfinished fixture."""

    def result(self, timeout=0):
        return super().result(timeout)

    def exception(self, timeout=0):
        return super().exception(timeout)


@pytest.mark.parametrize("outcome", ["uploaded", "failed", "cancelled", "unknown", "terminal"])
def test_ordinary_progress_requires_async_upload_receipt(tmp_path, outcome):
    from titaninfra.checkpointing.manager import CheckpointEvent

    error = {"failed": OSError, "cancelled": CancelledError}.get(outcome)
    with pytest.raises(error) if error else nullcontext():
        with _checkpoint_output(tmp_path, "sft", data_loading="full_preload", async_checkpoint="async") as output:
            engine = output.trainer.engine
            manager = engine.checkpointer
            engine.num_completed_steps = 2
            output.observe_checkpoint(CheckpointEvent("load", "returned", .1, "ckpt", -1, True))
            manager._save = lambda step, last: True
            engine.num_completed_steps = 3
            upload = _Upload()
            if outcome not in ("unknown", "terminal"):
                manager.save_future = upload
            assert manager.save(3, last_step=outcome == "terminal") is True
            assert output.state["last_durable_checkpoint"] == (3 if outcome == "terminal" else 2)
            engine.num_completed_steps = 4
            if outcome == "uploaded":
                upload.set_result(None)
            elif outcome == "failed":
                upload.set_exception(OSError("upload failed"))
            elif outcome == "cancelled":
                upload.cancel()
    state = json.loads(output.paths.run_manifest.read_text())
    assert state["status"] == ("failed" if error else "completed")
    assert state["latest_effective_update"] == 4
    assert state["last_durable_checkpoint"] == (3 if outcome in ("uploaded", "terminal") else 2)


@pytest.mark.parametrize("failed_step", [1, 2])
def test_consecutive_async_saves_keep_the_last_completed_upload(tmp_path, failed_step):
    uploads = {1: _Upload(), 2: _Upload()}

    with pytest.raises(OSError, match=f"upload {failed_step}"):
        with _checkpoint_output(tmp_path, "pretrain", data_loading="full_preload", async_checkpoint="async") as output:
            engine = output.trainer.engine
            manager = engine.checkpointer

            def save(step, last):
                if step == 2:
                    if failed_step == 1:
                        uploads[1].set_exception(OSError("upload 1"))
                    else:
                        uploads[1].set_result(None)
                    manager.maybe_wait_for_saving()
                manager.save_future = uploads[step]
                return True

            manager._save = save
            for step in (1, 2):
                engine.num_completed_steps = step
                assert manager.save(step) is True
            assert json.loads(output.paths.run_manifest.read_text())["last_durable_checkpoint"] == 1
            uploads[2].set_exception(OSError("upload 2"))
    state = json.loads(output.paths.run_manifest.read_text())
    assert state["status"] == "failed"
    assert state["latest_effective_update"] == 2
    assert state["last_durable_checkpoint"] == (None if failed_step == 1 else 1)


@pytest.mark.parametrize("failure", [None, "loader", "manager"])
def test_async_upload_completes_during_close(tmp_path, failure):
    with pytest.raises(OSError, match=failure) if failure else nullcontext():
        with _checkpoint_output(tmp_path, "sft", data_loading="full_preload", async_checkpoint="async") as output:
            engine = output.trainer.engine
            manager = engine.checkpointer
            engine.num_completed_steps = 1
            manager._save = lambda step, last: True
            manager.save_future = upload = _Upload()
            assert manager.save(1) is True
            assert output.state["last_durable_checkpoint"] is None
            wait = manager._wait_for_saving

            def finish():
                upload.set_result(None)
                if failure == "loader":
                    raise OSError("loader")
                wait()
                if failure == "manager":
                    raise OSError("manager")

            if failure == "loader":
                output.trainer.close = finish
            else:
                manager._wait_for_saving = finish
    state = json.loads(output.paths.run_manifest.read_text())
    assert state["status"] == ("failed" if failure else "completed")
    assert state["last_durable_checkpoint"] == 1


@pytest.mark.parametrize("task", ["pretrain", "sft", "cpt"])
def test_model_failure_has_complete_identity_before_load(tmp_path, monkeypatch, task):
    from titaninfra.engine import pretrain

    train = make_test_train_config(dump_folder=str(tmp_path), steps=1)
    error = RuntimeError("model load failure")

    def fail(*args, **kwargs):
        attempts = list((tmp_path / "logs" / task).glob("*/attempt-*"))
        assert len(attempts) == 1
        assert (attempts[0] / "run.json").is_file()
        assert (attempts[0] / "resolved_config.json").is_file()
        logging.getLogger(__name__).warning("before-model-failure")
        raise error

    monkeypatch.setattr(pretrain, "_load_model_spec", fail)
    with pytest.raises(RuntimeError) as caught:
        pretrain.run_train(make_test_model_config(name="qwen3/8B"), train, _streams(task))
    assert caught.value is error
    root = next((tmp_path / "logs" / task).glob("*/attempt-*"))
    state = json.loads((root / "run.json").read_text())
    resolved = json.loads((root / "resolved_config.json").read_text())
    assert state["status"] == "failed" and state["task"] == task
    assert state["resolved_config_sha256"] == resolved["sha256"]
    assert {"model", "train", "streams"} <= resolved.keys()
    assert state["code"]["commit"] and state["software"]["python"]
    assert "before-model-failure" in (root / "console.log").read_text()
    assert list((root / "failures").glob("*.json"))


@pytest.mark.parametrize("close_fails,body_fails", [(False, False), (True, False), (True, True)])
def test_resource_close_once_and_exception_identity(tmp_path, monkeypatch, close_fails, body_fails):
    from titaninfra.engine import pretrain

    original = RuntimeError("body")
    closing = OSError("close")
    calls = []

    class Trainer:
        def close(self):
            calls.append("close")
            if close_fails:
                raise closing

    def body(*args, _run_output, **kwargs):
        _run_output.trainer = Trainer()
        logging.getLogger(__name__).warning("ordinary-body")
        if body_fails:
            raise original
        return "result"

    monkeypatch.setattr(pretrain, "_run_train", body)
    train = make_test_train_config(dump_folder=str(tmp_path))
    if close_fails or body_fails:
        with pytest.raises(type(original if body_fails else closing)) as caught:
            pretrain.run_train(make_test_model_config(name="qwen3/8B"), train, _streams("pretrain"))
        assert caught.value is (original if body_fails else closing)
    else:
        assert pretrain.run_train(make_test_model_config(name="qwen3/8B"), train, _streams("pretrain")) == "result"
    assert calls == ["close"]
    state = json.loads(next((tmp_path / "logs/pretrain").glob("*/attempt-*/run.json")).read_text())
    assert state["status"] == ("failed" if close_fails or body_fails else "completed")


def test_repeated_entrypoint_override_and_cancel(tmp_path, monkeypatch):
    from titaninfra.engine import pretrain

    error = KeyboardInterrupt("cancel")
    train = make_test_train_config(dump_folder=str(tmp_path), logging={"run_id": "repeat", "task": "cpt"})
    count = 0

    def body(*args, **kwargs):
        nonlocal count
        count += 1
        logging.getLogger(__name__).warning("call-%s", count)
        if count == 2:
            raise error
        return "first"

    monkeypatch.setattr(pretrain, "_run_train", body)
    pretrain.run_train(make_test_model_config(name="qwen3/8B"), train, _streams("pretrain"))
    with pytest.raises(KeyboardInterrupt) as caught:
        pretrain.run_train(make_test_model_config(name="qwen3/8B"), train, _streams("pretrain"))
    assert caught.value is error
    first, second = [tmp_path / "logs/cpt/repeat" / f"attempt-{i:04d}" for i in (1, 2)]
    assert "call-1" in (first / "console.log").read_text() and "call-2" not in (first / "console.log").read_text()
    assert "call-2" in (second / "console.log").read_text()
    assert json.loads((second / "run.json").read_text())["status"] == "cancelled"


def test_real_static_entrypoint_before_model_then_gloo(tmp_path):
    worker = tmp_path / "worker.py"
    worker.write_text('''
import json, os, sys
from pathlib import Path
from types import SimpleNamespace
from titaninfra.config import ModelConfig, StreamConfig, TrainConfig
from titaninfra.engine import pretrain
import torch.distributed as dist
root = Path(sys.argv[1])
rank = int(os.environ['RANK'])
train = TrainConfig(
    dump_folder=str(root), local_batch_size=1, global_batch_size=-1, seq_len=128, max_grad_norm=1.,
    optimizer=dict(name='AdamW', lr=.001, beta1=.9, beta2=.95, eps=1e-8, weight_decay=.1, state_dtype='fp32'),
    scheduler=dict(name='cosine', min_lr_ratio=.1, warmup_steps=0),
)
model = ModelConfig(name='qwen3/8B',dtype='bf16',param_dtype='fp32',attn_backend='flex',attn_mask_type='causal',ac_mode='none',compile=False)
def fail(*a,**kw):
 assert not dist.is_initialized()
 print('stdout-kept', flush=True)
 print('stderr-kept', file=sys.stderr, flush=True)
 raise RuntimeError('intentional-model-failure')
pretrain._load_model_spec=fail
try:
 pretrain.run_train(model,train,[StreamConfig(tokenizer_name='qwen3',local='/unused')])
except RuntimeError as e:
 assert str(e)=='intentional-model-failure'
else:
 raise AssertionError('did not fail')
dist.init_process_group('gloo')
dist.barrier()
dist.destroy_process_group()
(root / f'rank-{rank}.json').write_text(json.dumps({'pid':os.getpid(),'gloo':True}))
''')
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    result = subprocess.run([sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=2",
                             f"--master_port={port}", str(worker), str(tmp_path)],
                            env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"},
                            capture_output=True, text=True, timeout=65)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count("stdout-kept") == 2 and result.stderr.count("stderr-kept") == 2
    roots = list((tmp_path / "logs/pretrain").glob("*/attempt-*"))
    assert len(roots) == 1
    assert len(list((roots[0] / "workers").rglob("*.log"))) == 2
    assert len(list((roots[0] / "failures").glob("*.json"))) == 2
    assert all(json.loads((tmp_path / f"rank-{rank}.json").read_text())["gloo"] for rank in (0, 1))


@pytest.fixture
def entry_config(monkeypatch):
    """Capture the real checkpoint selection without reading model or stream assets."""
    from titaninfra.engine import grain, pretrain

    captured = {}

    def loaders(streams, train, *args, **kwargs):
        assert train.uses_grain
        weighted = any(stream.data_type == "messages" for stream in streams)
        return SimpleNamespace(streams=streams, weighted=weighted), None

    def config(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            training=SimpleNamespace(steps=kwargs["train_config"].steps),
            checkpointer=SimpleNamespace(),
            parallelism=SimpleNamespace(),
        )

    monkeypatch.setattr(pretrain, "build_model_spec", lambda *args: SimpleNamespace())
    monkeypatch.setattr(grain, "loaders", loaders)
    monkeypatch.setattr(pretrain, "build_torchtitan_trainer_config", config)
    return captured


@pytest.mark.parametrize("task", ["pretrain", "sft", "cpt"])
@pytest.mark.parametrize("absolute", [False, True])
def test_real_entry_body_preserves_checkpoint_setup(tmp_path, monkeypatch, task, absolute, entry_config):
    from titaninfra.engine import grain, pretrain
    from titaninfra.monitoring.ordinary import OrdinaryRunOutput
    from titaninfra.utils.resume import resolve_checkpoint_config

    train = make_test_train_config(dump_folder=str(tmp_path / "dump"), steps=2,
                                   ckpt_subdir=str(tmp_path / "absolute") if absolute else "checkpoints",
                                   logging={"task": "rl"}, enable_wandb=False)
    model = make_test_model_config(name="qwen3/8B")
    stream = _streams(task)
    monkeypatch.chdir(tmp_path)
    expected = resolve_checkpoint_config(resume_from=train.resume_from, ckpt_subdir=train.ckpt_subdir,
                                         dump_folder=train.dump_folder, hf_ckpt_path=None, task_name="recipe", stage=task)
    captured = entry_config
    for name in ("setup_training_hooks", "build_and_inject_data_metrics"):
        monkeypatch.setattr(pretrain, name, lambda *a, **kw: None)
    monkeypatch.setattr("torch.distributed.barrier", lambda: None)
    calls = []

    class Trainer:
        def __init__(self, cfg, *args, **kwargs):
            self.config = cfg
            self.engine = SimpleNamespace(checkpointer=SimpleNamespace(load=lambda: None), loss_fn=None)
            self.dataloader = SimpleNamespace(
                group=SimpleNamespace(agree=lambda fn: fn()), worker_stats={}, target=train.seq_len, main_steps=train.steps,
            )

        def train(self):
            calls.append("train")
            self.engine.checkpointer.event_observer(SimpleNamespace(operation="save", stage="returned", path="ckpt",
                                                                   elapsed_seconds=.1, step=1))

        def close(self):
            calls.append("close")

    monkeypatch.setattr(grain, "build", Trainer)
    monkeypatch.setattr(grain, "check", lambda trainer, *, finish: calls.append(("check", finish)))
    monkeypatch.setattr(OrdinaryRunOutput, "record_stream_exposure", lambda self, phase: calls.append(phase))
    result = pretrain.run_train(model, train, stream, task_name="recipe")
    assert result.stage == task and result.ckpt_dir == expected.ckpt_subdir
    assert captured["ckpt_setup"] == expected and captured["dump_folder"] == expected.dump_folder
    assert captured["ckpt_dir"] == expected.ckpt_subdir
    assert captured["run_paths"].attempt_root.is_relative_to(tmp_path / "dump/logs/rl")
    assert calls == ["train", ("check", True), "finish", "close"]
    state = json.loads(captured["run_paths"].run_manifest.read_text())
    assert state["checkpoint"] == vars(expected)
    records = [json.loads(line) for path in captured["run_paths"].workers.rglob("*.jsonl")
               for line in path.read_text().splitlines()]
    assert any(r["log_type_name"] == "checkpoint_save_returned" for r in records)
    assert not any("committed" in r["log_type_name"] for r in records)


def test_previous_attempt_wandb_state_is_resume_candidate(tmp_path, monkeypatch):
    from titaninfra.engine import pretrain

    train = make_test_train_config(dump_folder=str(tmp_path), logging={"run_id": "resume"})
    seen = []

    def body(*args, _run_output, **kwargs):
        seen.append(_run_output.resume_folders)
        (_run_output.paths.attempt_root / "wandb_state.json").write_text('{"run_id":"old"}')

    monkeypatch.setattr(pretrain, "_run_train", body)
    model = make_test_model_config(name="qwen3/8B")
    for _ in range(2):
        pretrain.run_train(model, train, _streams("pretrain"))
    assert str(tmp_path / "logs/pretrain/resume/attempt-0001") in seen[1]


def test_sink_close_failure_has_failure_artifact(tmp_path, monkeypatch):
    from titaninfra.engine import pretrain
    from titaninfra.monitoring.logging import LocalLoggingSink

    original_close = LocalLoggingSink.close
    failure = OSError("sink-close-failure")

    def close(self):
        original_close(self)
        raise failure

    monkeypatch.setattr(LocalLoggingSink, "close", close)
    monkeypatch.setattr(pretrain, "_run_train", lambda *a, **kw: None)
    with pytest.raises(OSError) as caught:
        pretrain.run_train(make_test_model_config(name="qwen3/8B"),
                           make_test_train_config(dump_folder=str(tmp_path)), _streams("pretrain"))
    assert caught.value is failure
    root = next((tmp_path / "logs/pretrain").glob("*/attempt-*"))
    assert json.loads((root / "run.json").read_text())["status"] == "failed"
    assert "sink-close-failure" in next((root / "failures").glob("*.json")).read_text()


def test_engine_constructor_failure_keeps_original_and_resolved_checkpoint(tmp_path, monkeypatch, entry_config):
    from titaninfra.engine import pretrain, train_step

    primary = RuntimeError("engine-construction")
    captured = entry_config

    def engine(config, *, engine_cls):
        assert engine_cls is not None
        assert captured["run_paths"].run_manifest.is_file()
        raise primary

    monkeypatch.setattr(train_step.OfflineTrainer, "_bind_runtime", staticmethod(engine))
    train = make_test_train_config(dump_folder=str(tmp_path), ckpt_subdir=str(tmp_path / "ckpt"))
    with pytest.raises(RuntimeError) as caught:
        pretrain.run_train(make_test_model_config(name="qwen3/8B"), train, _streams("pretrain"))
    assert caught.value is primary
    state = json.loads(captured["run_paths"].run_manifest.read_text())
    assert state["status"] == "failed" and state["checkpoint"]["ckpt_subdir"] == str(tmp_path / "ckpt")


@pytest.mark.parametrize("source", ["fresh", "model_only", "hf", "folder"])
def test_grain_initialization_log_follows_selection(tmp_path, monkeypatch, caplog, source):
    from titaninfra.checkpointing import grain
    from titaninfra.engine import pretrain

    path = tmp_path / "step-2"
    path.mkdir()
    config = make_test_train_config(
        dump_folder=str(tmp_path / "out"), ckpt_subdir="ckpt",
        initial_load_path=str(path) if source in ("model_only", "hf") else None,
        initial_load_model_only=True if source == "model_only" else None,
        initial_load_in_hf=source == "hf",
    )
    selected = grain.Selection(
        path=None if source == "fresh" else path, folder=source == "folder",
        hf=source == "hf", model_only=source in ("model_only", "hf"),
    )
    observed = []

    def choose(train, setup):
        assert train is config
        assert setup.dump_folder == str(tmp_path / "out_recipe")
        assert setup.initial_load_path == config.initial_load_path
        assert "随机权重" not in caplog.text
        return selected

    def stop(*args, **kwargs):
        raise RuntimeError("after selection")

    monkeypatch.setattr(pretrain, "build_model_spec", lambda *args: SimpleNamespace())
    monkeypatch.setattr(grain, "select", choose)
    monkeypatch.setattr(pretrain, "validate_initial_checkpoint", observed.append)
    monkeypatch.setattr(pretrain, "setup_wandb_env", stop)
    with caplog.at_level(logging.INFO), pytest.raises(RuntimeError, match="after selection"):
        pretrain._run_train(
            make_test_model_config(name="qwen3/8B"), config, _streams("sft"),
            task_name="recipe", _run_output=SimpleNamespace(resume_folders=()),
        )
    assert len(observed) == 1
    assert observed[0].initial_load_path == (None if source == "folder" else config.initial_load_path)
    assert ("SFT 通常需要从预训练权重初始化" in caplog.text) == (source == "fresh")
    if source != "fresh":
        assert "随机权重" not in caplog.text
        assert f"source={path} model_only={selected.model_only} hf={selected.hf}" in caplog.text


def test_checkpoint_config_failure_still_has_attempt(tmp_path):
    from titaninfra.engine import pretrain

    train = make_test_train_config(dump_folder=str(tmp_path), resume_from=str(tmp_path / "missing"))
    from unittest.mock import patch

    with patch.object(pretrain, "_load_model_spec", return_value=SimpleNamespace(max_context_length=128)), \
         patch.object(pretrain, "_apply_attn_backend", side_effect=lambda s, *a: s):
        with pytest.raises((ValueError, FileNotFoundError)):
            pretrain.run_train(make_test_model_config(name="qwen3/8B"), train, _streams("pretrain"))
    root = next((tmp_path / "logs/pretrain").glob("*/attempt-*"))
    assert json.loads((root / "run.json").read_text())["status"] == "failed"
    assert list((root / "failures").glob("*.json"))


def test_resume_from_enables_wandb_legacy_lookup(tmp_path, monkeypatch):
    from titaninfra.checkpointing import grain
    from titaninfra.engine import pretrain

    monkeypatch.setattr(pretrain, "build_model_spec", lambda *args: SimpleNamespace())
    selection = grain.Selection(path=tmp_path / "source" / "step-2", folder=True)
    monkeypatch.setattr(grain, "select", lambda train, setup: selection)
    calls = []
    stop = RuntimeError("after-resume-lookup")

    def observe(*a, **kw):
        calls.append(kw)
        raise stop

    monkeypatch.setattr(pretrain, "setup_wandb_env", observe)
    with pytest.raises(RuntimeError) as caught:
        pretrain.run_train(make_test_model_config(name="qwen3/8B"),
                           make_test_train_config(dump_folder=str(tmp_path), resume_from=str(tmp_path / "source")),
                           _streams("pretrain"))
    assert caught.value is stop
    assert calls[0]["is_resume"] is True
    assert str(tmp_path / "source") in calls[0]["resume_folders"]


def test_sparse_attempt_numbers_only_use_existing_resume_candidates(tmp_path, monkeypatch):
    from titaninfra.engine import pretrain

    base = tmp_path / "logs/pretrain/sparse"
    (base / "attempt-0001").mkdir(parents=True)
    seen = []
    monkeypatch.setattr(pretrain, "_run_train", lambda *a, _run_output, **kw: seen.append(_run_output.resume_folders))
    pretrain.run_train(make_test_model_config(name="qwen3/8B"), make_test_train_config(
        dump_folder=str(tmp_path), logging={"run_id": "sparse", "attempt": 5}), _streams("pretrain"))
    assert seen == [(str(base / "attempt-0001"),)]


@pytest.mark.parametrize("all_ranks", [False, True])
def test_nonzero_actual_wandb_owner_writes_sdk_identity(tmp_path, monkeypatch, all_ranks):
    from torchtitan.observability.metrics import WandBLogger

    from titaninfra.monitoring.lifecycle import resolve_lifecycle
    from titaninfra.monitoring.ordinary import OrdinaryRunOutput

    train = make_test_train_config(dump_folder=str(tmp_path), enable_wandb=True)
    model = make_test_model_config(name="qwen3/8B")
    identity = resolve_lifecycle(train, inferred_task="pretrain")
    monkeypatch.setenv("TITANINFRA_RUN_IDENTITY", identity.to_json())
    with OrdinaryRunOutput(model, train, _streams("pretrain"), stage="pretrain",
                           hf_ckpt_path=None, task_name=None):
        pass
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("RANK", "3")
    monkeypatch.setenv("WANDB_RUN_ID", "stale-env-id")
    with OrdinaryRunOutput(model, train, _streams("pretrain"), stage="pretrain",
                           hf_ckpt_path=None, task_name=None) as output:
        exporter = object.__new__(WandBLogger)
        exporter.wandb = SimpleNamespace(run=SimpleNamespace(id="fresh-sdk-id"))
        assert output.rank == 3
        output.trainer = SimpleNamespace(metrics_processor=SimpleNamespace(
            loggers=[exporter], config=SimpleNamespace(save_for_all_ranks=all_ranks)), close=lambda: None)
        output.record_wandb()
        state = json.loads(output.worker_state.read_text())
        assert state["wandb"]["effective_run_id"] == "fresh-sdk-id"
        assert state["wandb"]["owner_rank"] == 3
        path = (output.worker_state.parent if all_ranks else output.paths.attempt_root) / "wandb_state.json"
        assert json.loads(path.read_text()) == {"run_id": "fresh-sdk-id"}
        if all_ranks:
            assert not (output.paths.attempt_root / "wandb_state.json").exists()
        root_state = json.loads(output.paths.run_manifest.read_text())
        assert "effective_run_id" not in root_state["wandb"]
        assert "stale-env-id" not in output.paths.run_manifest.read_text()


def test_nonowner_does_not_write_state_or_claim_env_identity(tmp_path, monkeypatch):
    from titaninfra.monitoring.ordinary import OrdinaryRunOutput
    from titaninfra.utils.resume import CheckpointSetup

    monkeypatch.setenv("WANDB_RUN_ID", "not-authoritative")
    with OrdinaryRunOutput(make_test_model_config(name="qwen3/8B"), make_test_train_config(dump_folder=str(tmp_path)),
                           _streams("pretrain"), stage="pretrain", hf_ckpt_path=None, task_name=None) as output:
        output.checkpoint(CheckpointSetup("ckpt", str(tmp_path), None, False))
        output.trainer = SimpleNamespace(metrics_processor=SimpleNamespace(
            loggers=[], config=SimpleNamespace(save_for_all_ranks=False)), close=lambda: None)
        output.record_wandb()
        state = json.loads(output.paths.run_manifest.read_text())
        assert "effective_run_id" not in state["wandb"]
        assert state["wandb"]["owner_records"] == "workers/*/trainer/*/run.json"
        assert not (output.paths.attempt_root / "wandb_state.json").exists()


def test_factory_failure_during_output_init_has_failed_artifact(tmp_path, monkeypatch):
    from titaninfra.engine import pretrain
    from titaninfra.monitoring import adapters

    primary = KeyboardInterrupt("structured-factory-failure")

    def fail(*args, **kwargs):
        root = next((tmp_path / "logs/pretrain").glob("*/attempt-*"))
        assert json.loads((root / "run.json").read_text())["status"] == "starting"
        raise primary

    monkeypatch.setattr(adapters, "open_structured_logging", fail)
    with pytest.raises(KeyboardInterrupt) as caught:
        pretrain.run_train(make_test_model_config(name="qwen3/8B"), make_test_train_config(dump_folder=str(tmp_path)),
                           _streams("pretrain"))
    assert caught.value is primary
    root = next((tmp_path / "logs/pretrain").glob("*/attempt-*"))
    assert json.loads((root / "run.json").read_text())["status"] == "cancelled"
    failure = json.loads(next((root / "failures").glob("*.json")).read_text())
    assert failure["error"] == "structured-factory-failure" and "in fail" in failure["traceback"]


def test_final_persist_failure_marks_failed_and_preserves_first_error(tmp_path, monkeypatch):
    from titaninfra.engine import pretrain
    from titaninfra.monitoring.logging import LocalLoggingSink
    from titaninfra.monitoring.ordinary import OrdinaryRunOutput

    original = OrdinaryRunOutput.persist
    close = LocalLoggingSink.close
    primary, secondary = OSError("final-persist"), OSError("secondary-close")
    failed = False

    def persist(self):
        nonlocal failed
        if self.state["status"] == "completed" and not failed:
            failed = True
            original(self)
            raise primary
        return original(self)

    def broken_close(self):
        close(self)
        raise secondary

    monkeypatch.setattr(OrdinaryRunOutput, "persist", persist)
    monkeypatch.setattr(LocalLoggingSink, "close", broken_close)
    monkeypatch.setattr(pretrain, "_run_train", lambda *a, **kw: None)
    with pytest.raises(OSError) as caught:
        pretrain.run_train(make_test_model_config(name="qwen3/8B"), make_test_train_config(dump_folder=str(tmp_path)),
                           _streams("pretrain"))
    assert caught.value is primary
    root = next((tmp_path / "logs/pretrain").glob("*/attempt-*"))
    assert json.loads((root / "run.json").read_text())["status"] == "failed"
    assert "final-persist" in next((root / "failures").glob("*.json")).read_text()


def test_save_for_all_ranks_has_distinct_worker_state_files(tmp_path, monkeypatch):
    from torchtitan.observability.metrics import WandBLogger

    from titaninfra.monitoring.lifecycle import resolve_lifecycle
    from titaninfra.monitoring.ordinary import OrdinaryRunOutput

    train = make_test_train_config(dump_folder=str(tmp_path))
    identity = resolve_lifecycle(train, inferred_task="pretrain")
    monkeypatch.setenv("TITANINFRA_RUN_IDENTITY", identity.to_json())
    monkeypatch.setenv("WORLD_SIZE", "2")
    paths = []
    for rank in (0, 1):
        monkeypatch.setenv("RANK", str(rank))
        with OrdinaryRunOutput(make_test_model_config(name="qwen3/8B"), train, _streams("pretrain"),
                               stage="pretrain", hf_ckpt_path=None, task_name=None) as output:
            exporter = object.__new__(WandBLogger)
            exporter.wandb = SimpleNamespace(run=SimpleNamespace(id=f"sdk-rank-{rank}"))
            output.trainer = SimpleNamespace(metrics_processor=SimpleNamespace(
                loggers=[exporter], config=SimpleNamespace(save_for_all_ranks=True)), close=lambda: None)
            output.record_wandb()
            paths.append(output.worker_state.parent / "wandb_state.json")
    assert paths[0] != paths[1]
    assert [json.loads(path.read_text())["run_id"] for path in paths] == ["sdk-rank-0", "sdk-rank-1"]
    assert not (identity.paths.attempt_root / "wandb_state.json").exists()


def test_fresh_offline_sdk_generated_id_updates_run_lineage(tmp_path, monkeypatch):
    from titaninfra.monitoring.adapters import RunWandBConfig
    from titaninfra.monitoring.ordinary import OrdinaryRunOutput

    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setenv("WANDB_PROJECT", "ordinary-owner-test")
    monkeypatch.delenv("WANDB_RUN_ID", raising=False)
    monkeypatch.delenv("WANDB_RESUME", raising=False)
    with OrdinaryRunOutput(make_test_model_config(name="qwen3/8B"),
                           make_test_train_config(dump_folder=str(tmp_path), enable_wandb=True),
                           _streams("pretrain"), stage="pretrain", hf_ckpt_path=None, task_name=None) as output:
        exporter = RunWandBConfig(output_dir=str(output.paths.attempt_root)).build(log_dir="unused")
        sdk_id = exporter.wandb.run.id
        assert sdk_id
        output.trainer = SimpleNamespace(metrics_processor=SimpleNamespace(
            loggers=[exporter], config=SimpleNamespace(save_for_all_ranks=False)), close=exporter.close)
        output.record_wandb()
        assert json.loads(output.paths.run_manifest.read_text())["wandb"]["effective_run_id"] == sdk_id
        state_file = output.paths.attempt_root / "wandb_state.json"
        assert json.loads(state_file.read_text()) == {"run_id": sdk_id}
    assert json.loads(output.paths.run_manifest.read_text())["wandb"]["effective_run_id"] == sdk_id


@pytest.mark.parametrize('task', ['pretrain', 'sft', 'cpt'])
def test_ordinary_default_does_not_construct_resource_journal(tmp_path, monkeypatch, task):
    from titaninfra.monitoring import resources
    from titaninfra.monitoring.evidence import bind_engine_evidence
    from titaninfra.monitoring.ordinary import OrdinaryRunOutput

    def forbidden(*args, **kwargs):
        pytest.fail('default ordinary training must not create a resource journal')

    monkeypatch.setattr(resources, 'ResourceJournal', forbidden)
    train = make_test_train_config(dump_folder=str(tmp_path))
    engine = SimpleNamespace(model_parts=[], checkpointer=SimpleNamespace())
    with OrdinaryRunOutput(make_test_model_config(name='qwen3/8B'), train, _streams(task),
                           stage=task, hf_ckpt_path=None, task_name=None) as output:
        assert output.monitor is None
        assert output.monitor_config.enabled is False
        bind_engine_evidence(output, engine)
        assert output.state['resource_journal'] is None
        assert engine.checkpointer.event_observer == output.observe_checkpoint
        resource_dir = output.paths.resources
    assert not list(resource_dir.rglob('*.jsonl'))
