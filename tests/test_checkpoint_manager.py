import ast
import logging
import threading
import time
from dataclasses import asdict, fields
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch
from torchtitan.components.checkpointer import CheckpointManager


@pytest.fixture
def manager_type():
    import titaninfra.checkpointing as checkpointing

    return checkpointing.TitanInfraCheckpointManager


def test_inheritance_config_defaults_and_owner(manager_type):
    assert issubclass(manager_type, CheckpointManager)
    assert issubclass(manager_type.Config, CheckpointManager.Config)
    assert manager_type.Config._owner is manager_type
    assert CheckpointManager.Config._owner is CheckpointManager
    config_values = asdict(manager_type.Config())
    assert config_values.pop("heartbeat_enabled") is True
    assert config_values.pop("heartbeat_interval_seconds") == 30.0
    assert config_values.pop("heartbeat_join_timeout_seconds") == 5.0
    assert config_values == asdict(CheckpointManager.Config())
    assert {f.name for f in fields(manager_type.Config)} == set(config_values) | {
        "heartbeat_enabled", "heartbeat_interval_seconds", "heartbeat_join_timeout_seconds",
    }
    with patch.object(CheckpointManager, "__init__", return_value=None) as init:
        config = manager_type.Config(folder="custom")
        built = config.build(model_parts=[], optimizers=None, lr_schedulers=None,
                             ema=None, extra_states={}, sd_adapter=None)
    assert type(built) is manager_type
    assert init.call_count == 1
    assert init.call_args.kwargs["config"].folder == "custom"


@pytest.mark.parametrize("operation,args,kwargs,step", [
    ("save", (7,), {"last_step": True}, 7),
    ("load", (), {"step": 3}, 3),
    ("close", (), {}, None),
])
@pytest.mark.parametrize("observed", [False, True])
@pytest.mark.parametrize("fails", [False, True])
def test_delegation(manager_type, operation, args, kwargs, step, observed, fails):
    manager = object.__new__(manager_type)
    manager.folder = "checkpoints"
    order = []
    result = object()
    error = RuntimeError("parent failed")

    def parent(*actual_args, **actual_kwargs):
        assert actual_args == args
        assert actual_kwargs == kwargs
        order.append("parent")
        if fails:
            raise error
        return result

    events = []

    def observer(event):
        events.append(event)
        order.append(event.stage)

    if observed:
        manager.event_observer = observer
    with patch.object(CheckpointManager, operation, side_effect=parent) as call:
        if fails:
            with pytest.raises(RuntimeError) as raised:
                getattr(manager, operation)(*args, **kwargs)
            assert raised.value is error
        else:
            assert getattr(manager, operation)(*args, **kwargs) is result
        assert call.call_count == 1
    assert order == (["started", "parent", "failed" if fails else "returned"] if observed else ["parent"])
    for event in events:
        assert event.operation == operation
        assert event.path == "checkpoints"
        assert event.step == step
        assert event.elapsed_seconds >= 0
    if observed:
        assert events[-1].error is (error if fails else None)
        assert events[-1].result is (None if fails else result)


@pytest.mark.parametrize("diagnostic_error", [RuntimeError, SystemExit])
@pytest.mark.parametrize("fails", [False, True])
def test_observer_failure_never_changes_parent(manager_type, fails, caplog, diagnostic_error):
    manager = object.__new__(manager_type)
    manager.folder = "checkpoints"
    error = ValueError("save failed")

    def observer(event):
        raise diagnostic_error("diagnostics failed")

    manager.event_observer = observer
    with patch.object(CheckpointManager, "save", side_effect=error if fails else None, return_value=False) as call:
        if fails:
            with pytest.raises(ValueError) as raised:
                manager.save(4)
            assert raised.value is error
        else:
            assert manager.save(4) is False
        assert call.call_count == 1
    assert "checkpoint observer failed" in caplog.text


def test_async_return_does_not_wait_or_claim_durability(manager_type):
    from concurrent.futures import Future

    from torchtitan.components.checkpointer.dcp import AsyncMode

    manager = object.__new__(manager_type)
    manager.folder = "checkpoints"
    manager.async_mode = AsyncMode.ASYNC
    manager.save_future = Future()
    events = []
    manager.event_observer = events.append
    with patch.object(CheckpointManager, "save", return_value=True), \
         patch.object(CheckpointManager, "maybe_wait_for_saving", side_effect=AssertionError("wait")), \
         patch.object(CheckpointManager, "maybe_wait_for_staging", side_effect=AssertionError("stage")):
        assert manager.save(5) is True
    assert [event.stage for event in events] == ["started", "returned"]
    assert not manager.save_future.done()
    manager.save_future.set_result(None)


def test_enabled_waits_delegate_and_torchtitan_owns_save_lifecycle(manager_type):
    manager = object.__new__(manager_type)
    manager.load_only = False
    for name in ("maybe_wait_for_saving", "maybe_wait_for_staging"):
        with patch.object(CheckpointManager, name) as wait:
            getattr(manager, name)()
            wait.assert_called_once_with()
    # Ordinary snapshots and weight-only loads keep the upstream reader.
    for tag, model_only in ((None, False), ("changed", True)):
        manager._execution_tag = tag
        manager.states = {"model": object(), "train_state": object()}
        manager.exclude_from_loading = []
        states = manager._states_to_load(model_only)
        with patch.object(CheckpointManager, "_load_checkpoint") as load:
            manager._load_checkpoint(states, "selected", from_hf=False, from_quantized=False)
            load.assert_called_once_with(states, "selected", from_hf=False, from_quantized=False)
    # Only the synchronous local storage writer changes. TorchTitan still
    # schedules the save, waits for staging, and prunes older checkpoints.
    for name in ("_save", "_close",
                 "_wait_for_saving",
                 "_maybe_wait_for_staging", "_purge_stale_checkpoints"):
        assert getattr(manager_type, name) is getattr(CheckpointManager, name)


@pytest.mark.parametrize("relative,function", [
    ("titaninfra/engine/_pretrain_helpers.py", "build_torchtitan_trainer_config"),
    ("titaninfra/rl/services/trainer.py", "_default_engine_factory"),
])
def test_factories_select_subclass_without_changing_config_fields(relative, function):
    source = Path(__file__).resolve().parents[1] / relative
    tree = ast.parse(source.read_text())
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == function)
    if function == "build_torchtitan_trainer_config":
        # The native configuration now delegates manager selection to the LoRA-aware factory.
        factory = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_checkpoint_manager_config")
        forwarded = [
            n for n in ast.walk(node)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == factory.name
        ]
        assert len(forwarded) == 1
        node = factory
    imports = [n for n in ast.walk(node) if isinstance(n, ast.ImportFrom)]
    assert any(n.module == "titaninfra.checkpointing" and
               any(a.name == "TitanInfraCheckpointManager" for a in n.names) for n in imports)
    calls = [n for n in ast.walk(node) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and isinstance(n.func.value, ast.Name) and n.func.value.id == "TitanInfraCheckpointManager"]
    assert len(calls) == 1
    assert calls[0].func.attr == "Config"
    options = calls[0].keywords
    if function == "build_torchtitan_trainer_config":
        assert len(options) == 1 and options[0].arg is None
        assert isinstance(options[0].value, ast.Name) and options[0].value.id == "options"
        options = forwarded[0].keywords
    assert {kw.arg for kw in options} == {
        "folder", "load_only", "interval", "keep_latest_k", "initial_load_path", "initial_load_in_hf",
        "initial_load_model_only", "load_step", "exclude_from_loading", "async_mode",
        "last_save_model_only", "last_save_in_hf", "export_dtype", "enable_first_step_checkpoint",
        "model_param_checkpoint_type_map",
    }


@pytest.mark.parametrize("shard_bytes", [None, 8])
def test_real_cpu_dcp_roundtrip(manager_type, tmp_path, monkeypatch, shard_bytes):
    import sys

    if shard_bytes is not None:
        from titaninfra.checkpointing._writer import BoundedFileSystemWriter

        monkeypatch.setattr(BoundedFileSystemWriter, "_shard_bytes", shard_bytes)

    class State:
        def __init__(self):
            self.value = torch.tensor([3.0])

        def state_dict(self):
            return {"value": self.value}

        def load_state_dict(self, state):
            self.value.copy_(state["value"])

    model = torch.nn.Linear(2, 1)
    expected = {name: value.clone() for name, value in model.state_dict().items()}
    state = State()
    manager = manager_type.Config(folder=str(tmp_path), interval=1, keep_latest_k=0,
                                  last_save_model_only=False).build(
        model_parts=[model], optimizers=state, lr_schedulers=State(), ema=None,
        extra_states={"dataloader": state}, sd_adapter=None,
    )
    events = []
    manager.event_observer = events.append
    try:
        assert manager.save(1) is True
        assert (tmp_path / "step-1" / ".metadata").is_file()
        shards = list((tmp_path / "step-1").glob("*.distcp"))
        if shard_bytes is None:
            assert len(shards) == 1
        else:
            assert len(shards) > 1
        with torch.no_grad():
            for param in model.parameters():
                param.zero_()
            state.value.zero_()
        # Restoring a normal data cursor must also work without the retired loader.
        monkeypatch.setitem(sys.modules, "titaninfra.data.token_dataloader", None)
        assert manager.load(step=1) is True
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, expected[name], rtol=0, atol=0)
        torch.testing.assert_close(state.value, torch.tensor([3.0]), rtol=0, atol=0)
    finally:
        manager.close()
    assert [(e.operation, e.stage) for e in events] == [
        (op, stage) for op in ("save", "load", "close") for stage in ("started", "returned")
    ]


@pytest.mark.parametrize("mode,hf,path", [
    ("async", False, "step-1"),
    ("async_with_pinned_mem", False, "step-1"),
    ("disabled", True, "export"),
    ("disabled", False, "s3://bucket/step-1"),
])
def test_non_file_or_async_save_preserves_torchtitan_writer(manager_type, mode, hf, path):
    from torchtitan.components.checkpointer import AsyncMode

    manager = object.__new__(manager_type)
    with patch.object(CheckpointManager, "dcp_save") as parent:
        assert manager.dcp_save({}, path, AsyncMode(mode), True, hf) is parent.return_value
    parent.assert_called_once_with({}, path, AsyncMode(mode), True, hf)


def test_ordinary_factory_builds_subclass_config(manager_type):
    from tests.test_checkpoint_state_audit import TestCheckpointConfigMapping

    config = TestCheckpointConfigMapping._build_config(ckpt_interval=7, keep_latest_k=2)
    assert type(config) is manager_type.Config
    assert config._owner is manager_type
    assert config.interval == 7
    assert config.keep_latest_k == 2


def test_no_observer_does_not_read_clock(manager_type):
    manager = object.__new__(manager_type)
    with patch("titaninfra.checkpointing.manager.monotonic", side_effect=AssertionError("clock")), \
         patch.object(CheckpointManager, "load", return_value=False):
        assert manager.load() is False


def test_warning_handler_failure_cannot_mask_upstream(manager_type):
    manager = object.__new__(manager_type)
    manager.event_observer = lambda event: (_ for _ in ()).throw(RuntimeError("observer"))
    error = RuntimeError("parent")
    with patch("titaninfra.checkpointing.manager.logger.warning", side_effect=RuntimeError("handler")), \
         patch.object(CheckpointManager, "close", side_effect=error):
        with pytest.raises(RuntimeError) as raised:
            manager.close()
    assert raised.value is error


def test_rl_factory_builds_subclass_config(manager_type, monkeypatch, tmp_path):
    from unittest.mock import MagicMock

    from tests.rl.test_trainer_service import _config
    from titaninfra.engine import pretrain
    from titaninfra.rl.services import trainer

    class CaptureEngine:
        def __init__(self, config, **kwargs):
            self.config = config

    spec = MagicMock()
    spec.vocab_size = 128
    monkeypatch.setattr(pretrain, "_load_model_spec", lambda *args, **kwargs: spec)
    for name in ("_apply_attn_backend", "_apply_moe_config", "_apply_moe_comm_backend"):
        monkeypatch.setattr(pretrain, name, lambda model, *args, **kwargs: model)
    monkeypatch.setattr(pretrain, "_is_hf_path", lambda path: True)
    monkeypatch.setattr("titaninfra.engine._pretrain_helpers.validate_initial_checkpoint", lambda setup: None)
    monkeypatch.setattr("torchtitan.config.validation.validate_model_training_config", lambda *args, **kwargs: None)
    monkeypatch.setattr(trainer, "_select_engine_base", lambda *args: (CaptureEngine, {}))
    engine = trainer._default_engine_factory(_config(), str(tmp_path))
    assert type(engine.config.checkpointer) is manager_type.Config
    assert engine.config.checkpointer._owner is manager_type
    assert engine.config.checkpointer.interval == 1
    assert engine.config.checkpointer.async_mode == "disabled"


@pytest.mark.parametrize("interval", [0.01, 0.03])
@pytest.mark.parametrize("fails", [False, True])
def test_save_heartbeat_periodic_and_joined(manager_type, caplog, interval, fails):
    config = manager_type.Config(heartbeat_interval_seconds=interval)
    with patch.object(CheckpointManager, "__init__", return_value=None):
        manager = manager_type(config)
    manager.folder = "checkpoints"
    error = ValueError("save failed")
    result = object()
    threads = []
    real_thread = threading.Thread

    def make_thread(*args, **kwargs):
        thread = real_thread(*args, **kwargs)
        thread.join = Mock(wraps=thread.join)
        threads.append(thread)
        return thread

    def parent(*args, **kwargs):
        time.sleep(interval * 5)
        deadline = time.monotonic() + 2
        while sum("checkpoint save in progress" in r.message for r in caplog.records) < 2:
            assert time.monotonic() < deadline
            time.sleep(interval)
        if fails:
            raise error
        return result

    caplog.set_level(logging.INFO, logger="titaninfra.checkpointing.manager")
    with patch("titaninfra.checkpointing.manager.Thread", side_effect=make_thread), \
         patch.object(CheckpointManager, "save", side_effect=parent):
        if fails:
            with pytest.raises(ValueError) as raised:
                manager.save(7)
            assert raised.value is error
        else:
            assert manager.save(7) is result
    records = [r for r in caplog.records if "checkpoint save in progress" in r.message]
    assert all("elapsed_seconds=" in r.message and "step=7" in r.message for r in records)
    elapsed = [r.args[-1] for r in records]
    assert elapsed[0] >= interval
    assert all(later > earlier for earlier, later in zip(elapsed, elapsed[1:], strict=False))
    assert len(threads) == 1
    assert threads[0].daemon
    threads[0].join.assert_called_once_with(timeout=5.0)
    assert not threads[0].is_alive()
    count = len(caplog.records)
    time.sleep(interval * 2)
    assert len(caplog.records) == count


def test_save_heartbeat_disabled(manager_type, caplog):
    with patch.object(CheckpointManager, "__init__", return_value=None):
        manager = manager_type(manager_type.Config(heartbeat_enabled=False, heartbeat_interval_seconds=0.01))
    with patch("titaninfra.checkpointing.manager.Thread") as thread, \
         patch.object(CheckpointManager, "save", side_effect=lambda *args: time.sleep(0.04)):
        manager.save(1)
    thread.assert_not_called()
    assert "checkpoint save in progress" not in caplog.text


@pytest.mark.parametrize("diagnostic_error", [RuntimeError, SystemExit])
@pytest.mark.parametrize("fails", [False, True])
@pytest.mark.parametrize("debug_fails", [False, True])
def test_save_heartbeat_logging_failure_preserves_parent(manager_type, diagnostic_error, fails, debug_fails):
    with patch.object(CheckpointManager, "__init__", return_value=None):
        manager = manager_type(manager_type.Config(heartbeat_interval_seconds=0.01))
    error = ValueError("parent save")
    attempted = threading.Event()

    def log(*args, **kwargs):
        attempted.set()
        raise diagnostic_error("heartbeat handler")

    def parent(*args, **kwargs):
        assert attempted.wait(2)
        if fails:
            raise error
        return False

    with patch("titaninfra.checkpointing.manager.logger.info", side_effect=log), \
         patch("titaninfra.checkpointing.manager.logger.debug", side_effect=RuntimeError("debug") if debug_fails else None) as debug, \
         patch.object(CheckpointManager, "save", side_effect=parent):
        if fails:
            with pytest.raises(ValueError) as raised:
                manager.save(3)
            assert raised.value is error
        else:
            assert manager.save(3) is False
    debug.assert_called()
    assert not any(t.name == "checkpoint-save-heartbeat" for t in threading.enumerate())


@pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan"), True, "30"])
def test_save_heartbeat_interval_validation(manager_type, value):
    with pytest.raises(ValueError, match="heartbeat_interval_seconds"):
        manager_type.Config(heartbeat_interval_seconds=value)


def test_save_heartbeat_enabled_validation(manager_type):
    with pytest.raises(ValueError, match="heartbeat_enabled"):
        manager_type.Config(heartbeat_enabled="false")


def test_save_heartbeat_start_failure_preserves_parent(manager_type):
    with patch.object(CheckpointManager, "__init__", return_value=None):
        manager = manager_type(manager_type.Config())
    error = ValueError("parent")
    with patch("titaninfra.checkpointing.manager.Thread.start", side_effect=RuntimeError("start")), \
         patch.object(CheckpointManager, "save", side_effect=error), \
         patch("titaninfra.checkpointing.manager.logger.debug") as debug:
        with pytest.raises(ValueError) as raised:
            manager.save(1)
    assert raised.value is error
    debug.assert_called_once()


@pytest.mark.parametrize("fails", [False, True])
def test_blocked_heartbeat_handler_has_bounded_join(manager_type, fails, caplog):
    entered = threading.Event()
    release = threading.Event()
    returned = threading.Event()
    heartbeat_threads = []
    outcome = []
    result = object()
    primary = ValueError("parent save")
    manager = object.__new__(manager_type)
    manager.heartbeat_interval_seconds = 0.01
    manager.heartbeat_join_timeout_seconds = 0.03
    real_thread = threading.Thread

    def make_thread(*args, **kwargs):
        thread = real_thread(*args, **kwargs)
        heartbeat_threads.append(thread)
        return thread

    class BlockedHandler(logging.Handler):
        def emit(self, record):
            if 'checkpoint save in progress' in record.getMessage():
                entered.set()
                release.wait()

    log = logging.getLogger('titaninfra.checkpointing.manager')
    handler = BlockedHandler()
    log.addHandler(handler)
    caplog.set_level(logging.INFO, logger=log.name)

    def parent(*args, **kwargs):
        assert entered.wait(2)
        if fails:
            raise primary
        return result

    def save():
        try:
            outcome.append(manager.save(1))
        except BaseException as error:
            outcome.append(error)
        finally:
            returned.set()

    caller = real_thread(target=save, daemon=True)
    try:
        with patch("titaninfra.checkpointing.manager.Thread", side_effect=make_thread), \
             patch.object(CheckpointManager, "save", side_effect=parent):
            caller.start()
            assert returned.wait(2), "completed parent must not wait indefinitely for its heartbeat"
            assert outcome == [primary if fails else result]
            assert heartbeat_threads[0].name == 'checkpoint-save-heartbeat'
            assert heartbeat_threads[0].daemon and heartbeat_threads[0].is_alive()
    finally:
        release.set()
        caller.join(2)
        for thread in heartbeat_threads:
            thread.join(2)
        log.removeHandler(handler)
        handler.close()
    assert "checkpoint-save-heartbeat" in caplog.text
    assert "alive=True" in caplog.text
    assert not caller.is_alive()
    assert all(not thread.is_alive() for thread in heartbeat_threads)


@pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan"), True, "5"])
def test_heartbeat_join_timeout_validation(manager_type, value):
    with pytest.raises(ValueError, match="heartbeat_join_timeout_seconds"):
        manager_type.Config(heartbeat_join_timeout_seconds=value)


def test_logs_only_config_and_identity():
    from tests.conftest import make_test_train_config
    from tests.test_checkpoint_state_audit import TestCheckpointConfigMapping

    default = make_test_train_config()
    explicit = make_test_train_config(logging={"save_weights": True})
    assert default.model_dump_json() == explicit.model_dump_json()
    assert "save_weights" not in default.model_dump()["logging"]
    disabled = default.model_copy(update={"logging": {"save_weights": False}})
    assert disabled.model_dump()["logging"]["save_weights"] is False
    assert not disabled.model_copy(update={"log_interval": 3}).logging.save_weights
    for bad in (1, 0, "false", None):
        with pytest.raises(ValueError):
            make_test_train_config(logging={"save_weights": bad})
    for flag in ("last_save_model_only", "last_save_in_hf"):
        with pytest.raises(ValueError, match="save_weights"):
            disabled.model_copy(update={flag: True})
    cfg = TestCheckpointConfigMapping._build_config(logging={"save_weights": False})
    assert cfg.load_only and cfg.keep_latest_k == 0 and cfg.async_mode == "disabled"


@pytest.mark.parametrize("load_only", [True, False])
def test_rank_write_disagreement_precedes_async_setup(manager_type, monkeypatch, load_only):
    import torch.distributed as dist

    def disagree(modes, local):
        assert local is load_only
        modes[:] = [local, not local]

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(dist, "all_gather_object", disagree)
    cfg = manager_type.Config(load_only=load_only, async_mode="async")
    with patch.object(CheckpointManager, "__init__", side_effect=AssertionError("backend initialized")):
        with pytest.raises(ValueError, match="save_weights differs across ranks"):
            manager_type(config=cfg)


def test_logs_only_source_and_no_backend_calls(manager_type, tmp_path):
    from titaninfra.checkpointing.grain import Transaction
    from titaninfra.utils.resume import resolve_checkpoint_config

    source = tmp_path / "source"
    model = torch.nn.Linear(2, 1)
    expected = model.weight.detach().clone()
    kwargs = dict(model_parts=[model], optimizers=torch.optim.SGD(model.parameters(), lr=0.1),
                  lr_schedulers=torch.nn.Linear(1, 1), ema=None, extra_states={}, sd_adapter=None)
    writer = manager_type.Config(folder=str(source), interval=3, keep_latest_k=0,
                                 last_save_model_only=False, enable_first_step_checkpoint=True).build(**kwargs)
    try:
        assert writer.save(1)
        assert not writer.save(2)
        assert writer.save(3)
        assert writer.save(4, last_step=True)
    finally:
        writer.close()
    before = {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}
    setup = resolve_checkpoint_config(resume_from=str(source), dump_folder=str(tmp_path), ckpt_subdir="new",
                                      hf_ckpt_path=None, task_name=None, save_weights=False)
    assert setup.ckpt_subdir == str(source)
    assert not (tmp_path / "new").exists()
    config = manager_type.Config(folder=setup.ckpt_subdir, interval=3, keep_latest_k=2, load_only=True,
                                 async_mode="async", enable_first_step_checkpoint=True, last_save_model_only=False)
    reader = config.build(**kwargs)
    assert reader.pg is reader.stager is reader.purge_thread is None
    model.weight.data.zero_()
    assert reader.load(step=4)
    torch.testing.assert_close(model.weight, expected, rtol=0, atol=0)
    tx = object.__new__(Transaction)
    tx.manager = reader
    tx.group = Mock()
    events = []
    reader.event_observer = events.append
    with patch.object(CheckpointManager, "save", side_effect=AssertionError("write")), \
         patch.object(CheckpointManager, "maybe_wait_for_staging", side_effect=AssertionError("stage")), \
         patch.object(CheckpointManager, "maybe_wait_for_saving", side_effect=AssertionError("wait")):
        for step in range(1, 5):
            assert reader.save(step, last_step=step == 4) is False
            assert tx.save(step, last_step=step == 4) is False
        assert not events
        assert not tx.group.mock_calls
        reader.close()
    assert {p: p.read_bytes() for p in source.rglob("*") if p.is_file()} == before
