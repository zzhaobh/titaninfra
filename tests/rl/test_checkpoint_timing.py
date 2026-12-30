"""Checkpoint phase telemetry around the real receipt and sidecar paths."""

import asyncio
import hashlib
import json
import threading
from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch.distributed as dist

from titaninfra.monitoring.resources import ResourceJournal
from titaninfra.rl.checkpoint_integrity import CheckpointIntegrityError, preflight_checkpoint
from titaninfra.rl.services import trainer

_PAIR = "a" * 64
_METADATA = b"metadata"
_SHARDS = {"__0_0.distcp": b"model", "__1_0.distcp": b"optimizer"}


def _service(monkeypatch, root, monitor=None, *, omit=None, rank=0, interval=1):
    step = root / "ckpt" / "step-1"

    def save(*, last_step):
        assert last_step is False
        step.mkdir(parents=True)
        (step / ".metadata").write_bytes(_METADATA)
        for name, data in _SHARDS.items():
            if name != omit:
                (step / name).write_bytes(data)
        return True

    monkeypatch.setattr(trainer, "_trainer_rank", lambda: rank)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: len(_SHARDS))
    engine = SimpleNamespace(
        num_completed_steps=1,
        checkpointer=SimpleNamespace(interval=interval),
        save_checkpoint=Mock(side_effect=save),
    )
    service = SimpleNamespace(
        _checkpoint_lifecycle_lock=asyncio.Lock(),
        _ensure_initialized=lambda: None,
        _require_no_open_stream=lambda: None,
        _vocab_override=None,
        _task_pair_digest=_PAIR,
        _mtp=None,
        _draft_binding=None,
        _muon_expert_probe=None,
        _version=1,
        _engine=engine,
        _joint_state={},
        _resume_state=SimpleNamespace(value=None),
        _config=SimpleNamespace(
            deterministic_training=False,
            resources=SimpleNamespace(checkpoint_hash_workers=4),
            train=SimpleNamespace(
                logging=SimpleNamespace(run_id=None, attempt=None),
                ckpt_subdir="ckpt",
                dump_folder=str(root),
                ckpt_interval=interval,
            ),
        ),
        monitoring_output=SimpleNamespace(monitor=monitor),
    )
    service._save_checkpoint_locked = MethodType(
        trainer.RLTrainerService._save_checkpoint_locked, service
    )
    return service, step


def _pending_save(service, *, optimizer_updated=True, serial=1, force=False):
    state = {
        "state": "committed",
        "schema_version": 1,
        "policy_version": 1,
        "step_serial": serial,
        "data_cursor": serial,
        "totals": {"accepted": 1, "excluded": serial - 1, "pending": 0},
        # Only an effective update publishes. An empty draw reuses the
        # committed pair while advancing the input cursor.
        "weight_receipt": {"policy_version": 1, "weight_version": "1", "channel_workers": [{"pid": 9}]}
        if optimizer_updated else None,
        "weight_verification": {"policy_version": 1, "weight_version": "1", "changed_keys": ["a"]}
        if optimizer_updated else None,
    }
    return trainer.RLTrainerService.save_checkpoint(service, state, optimizer_updated=optimizer_updated, force=force)


def _save(service, **kwargs):
    return asyncio.run(_pending_save(service, **kwargs))


@pytest.mark.parametrize("stage", ["write", "scan"])
def test_checkpoint_keeps_actor_responsive_until_durable(monkeypatch, tmp_path, stage):
    from titaninfra.rl import checkpoint_integrity

    service, step = _service(monkeypatch, tmp_path)
    operation = (
        service._engine.save_checkpoint.side_effect if stage == "write" else checkpoint_integrity.build_checkpoint_integrity
    )

    async def exercise():
        loop = asyncio.get_running_loop()
        acknowledged = threading.Event()

        def check_status():
            assert not (step / "rl_state.json").exists()
            acknowledged.set()

        def slow_operation(*args, **kwargs):
            loop.call_soon_threadsafe(check_status)
            assert acknowledged.wait(2), f"trainer event loop blocked during {stage}"
            return operation(*args, **kwargs)

        if stage == "write":
            service._engine.save_checkpoint.side_effect = slow_operation
        else:
            monkeypatch.setattr(checkpoint_integrity, "build_checkpoint_integrity", slow_operation)
        assert await _pending_save(service)
        assert preflight_checkpoint(step.parent, task_pair_digest=_PAIR) == 1

    asyncio.run(exercise())


def test_cancelled_checkpoint_waits_for_writer_and_skips_commit(monkeypatch, tmp_path):
    service, step = _service(monkeypatch, tmp_path, interval=5)
    service._engine.checkpointer.enable_first_step_checkpoint = True
    save = service._engine.save_checkpoint.side_effect
    release = threading.Event()

    async def exercise():
        loop = asyncio.get_running_loop()
        started = asyncio.Event()

        def blocked_save(*, last_step):
            loop.call_soon_threadsafe(started.set)
            assert release.wait(3)
            return save(last_step=last_step)

        service._engine.save_checkpoint.side_effect = blocked_save
        pending = asyncio.create_task(_pending_save(service))
        await asyncio.wait_for(started.wait(), 4)
        try:
            pending.cancel()
            await asyncio.sleep(0)
            assert not pending.done()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert (step / ".metadata").is_file()
        assert not (step / "rl_state.json").exists()

    asyncio.run(exercise())


def test_final_empty_draw_persists_unsaved_published_version_exactly_once(monkeypatch, tmp_path):
    service, step = _service(monkeypatch, tmp_path, None, interval=10)
    assert not _save(service)
    assert not _save(service, optimizer_updated=False, serial=2)
    assert not step.exists()
    assert _save(service, optimizer_updated=False, serial=3, force=True)
    original = json.loads((step / "rl_state.json").read_bytes())
    assert original["step_serial"] == original["data_cursor"] == 3
    assert original["policy_version"] == original["weight_receipt"]["policy_version"] == 1
    assert original["totals"] == {"accepted": 1, "excluded": 2, "pending": 0}
    assert preflight_checkpoint(step.parent, task_pair_digest=_PAIR) == 1
    assert _save(service, optimizer_updated=False, serial=4, force=True)
    current = json.loads((step / "rl_state.json").read_bytes())
    assert current["checkpoint_integrity"] == original["checkpoint_integrity"]
    assert current["data_cursor"] == 4
    assert service._engine.save_checkpoint.call_count == 1
    assert service._engine.checkpointer.interval == 10


def test_checkpoint_timing_records_real_receipt_and_reuses_it_for_empty_step(monkeypatch, tmp_path):
    identity = SimpleNamespace(run_id="checkpoint-test", attempt=4, task="rl", config_digest="b" * 64)
    journal = ResourceJournal(tmp_path, role="trainer", rank=0, identity=identity)
    try:
        service, step = _service(monkeypatch, tmp_path, journal)
        service.monitoring_output.directory = tmp_path
        assert _save(service) is True
        payload = json.loads((step / "rl_state.json").read_bytes())
        original = payload["checkpoint_integrity"]
        assert original["files"]["__0_0.distcp"]["sha256"] == hashlib.sha256(_SHARDS["__0_0.distcp"]).hexdigest()
        assert preflight_checkpoint(step.parent, task_pair_digest=_PAIR) == 1
        assert _save(service, optimizer_updated=False, serial=2) is True
        assert service._engine.save_checkpoint.call_count == 1
        refreshed = json.loads((step / "rl_state.json").read_bytes())
        assert refreshed["checkpoint_integrity"] == original
        assert refreshed["weight_receipt"] == payload["weight_receipt"]
        assert refreshed["weight_verification"] == payload["weight_verification"]
        assert refreshed.keys() == payload.keys()
        assert refreshed["step_serial"] == 2
        assert "phases" not in refreshed
    finally:
        journal.close()

    assert not (tmp_path / "checkpoint-timing.jsonl").exists()
    # ResourceJournal also records its startup CPU baseline and sampler health.
    events = map(json.loads, journal.path.read_text().splitlines())
    events = list(events)
    first, empty = (event for event in events if event["event"] == "checkpoint_timing")
    stages = [event for event in events if event["event"] == "checkpoint_stage"]
    assert [event["stage"] for event in stages] == [
        "dcp_save_started",
        "dcp_save_returned",
    ]
    assert all(event["rank"] == 0 and event["policy_version"] == 1 for event in stages)
    assert (first["event"], first["status"], first["policy_version"], first["step_serial"]) == (
        "checkpoint_timing",
        "returned",
        1,
        1,
    )
    assert (first["rank"], first["run_id"], first["attempt"]) == (0, "checkpoint-test", 4)
    assert first["dcp_shards"] == 2
    assert first["dcp_shard_bytes"] == sum(map(len, _SHARDS.values()))
    assert first["dcp_metadata_bytes"] == len(_METADATA)
    scan = first["integrity_readback"]
    assert set(scan["shards"]) == set(_SHARDS)
    for name, stats in scan["shards"].items():
        assert stats["size_bytes"] == len(_SHARDS[name])
        assert min(stats["seconds"], stats["start_offset_seconds"]) >= 0
        assert stats["start_offset_seconds"] + stats["seconds"] <= first["phases"]["integrity_scan"]["seconds"]
    assert "integrity_readback" not in empty
    assert "integrity_readback" not in refreshed
    assert set(original) == {"schema_version", "files"}
    for entry in original["files"].values():
        assert set(entry) == {"sha256", "size_bytes"}
    order = ["dcp_save", "integrity_scan", "sidecar_commit"]
    assert list(first["phases"]) == order
    previous = first["started_monotonic_ns"]
    for name in order:
        span = first["phases"][name]
        start, stop = span["started_monotonic_ns"], span["finished_monotonic_ns"]
        assert previous <= start <= stop <= first["finished_monotonic_ns"]
        assert span["seconds"] == (stop - start) / 1_000_000_000
        previous = stop
    assert list(empty["phases"]) == ["integrity_reuse", "sidecar_commit"]
    assert empty["optimizer_updated"] is False
    assert empty["dcp_shard_bytes"] == first["dcp_shard_bytes"]


def test_failed_integrity_scan_logs_failure_without_committing(monkeypatch, tmp_path):
    events = []
    monitor = SimpleNamespace(safe_emit=events.append, flush=Mock())
    service, step = _service(monkeypatch, tmp_path, monitor, omit="__1_0.distcp")
    with pytest.raises(CheckpointIntegrityError, match="shard ranks"):
        _save(service)
    assert not (step / "rl_state.json").exists()
    (failure,) = [event for event in events if event["event"] == "checkpoint_timing"]
    stages = [event for event in events if event["event"] == "checkpoint_stage"]
    assert [event["stage"] for event in stages] == ["dcp_save_started", "dcp_save_returned"]
    assert failure["status"] == "failed"
    assert failure["failed_stage"] == "integrity_scan"
    assert "integrity_readback" not in failure
    assert failure["error_type"] == "CheckpointIntegrityError"
    assert monitor.flush.call_count == 2
    assert list(failure["phases"]) == ["dcp_save", "integrity_scan"]
    assert "dcp_shard_bytes" not in failure


def test_dcp_start_receipt_is_flushed_before_engine_save(monkeypatch, tmp_path):
    events = []
    monitor = SimpleNamespace(safe_emit=events.append, flush=Mock())
    service, step = _service(monkeypatch, tmp_path, monitor)
    error = RuntimeError("simulated DCP stall")

    def fail_save(*, last_step):
        assert last_step is False
        assert events[0]["event"] == "checkpoint_stage"
        assert events[0]["stage"] == "dcp_save_started"
        assert monitor.flush.call_count == 1
        raise error

    service._engine.save_checkpoint.side_effect = fail_save
    with pytest.raises(RuntimeError, match="simulated DCP stall") as raised:
        _save(service)
    assert raised.value is error
    (failure,) = [event for event in events if event["event"] == "checkpoint_timing"]
    assert failure["status"] == "failed"
    assert failure["failed_stage"] == "dcp_save"
    assert not (step / ".metadata").exists()
    assert not (step / "rl_state.json").exists()
    assert monitor.flush.call_count == 2


def test_journal_failure_cannot_replace_sidecar_failure(monkeypatch, tmp_path):
    monitor = SimpleNamespace(safe_emit=Mock(side_effect=OSError("journal I/O error")))
    service, step = _service(monkeypatch, tmp_path, monitor)
    primary = OSError("sidecar I/O error")
    monkeypatch.setattr(trainer, "_write_sidecar_atomically", Mock(side_effect=primary))
    with pytest.raises(OSError, match="sidecar I/O error") as raised:
        _save(service)
    assert raised.value is primary
    assert monitor.safe_emit.call_args.args[0]["failed_stage"] == "sidecar_commit"
    assert not (step / "rl_state.json").exists()


def test_nonwriting_rank_reports_only_dcp_and_non_due_records_nothing(monkeypatch, tmp_path):
    events = []
    monitor = SimpleNamespace(safe_emit=events.append)
    service, step = _service(monkeypatch, tmp_path, monitor, rank=1)
    assert _save(service) is True
    (event,) = [event for event in events if event["event"] == "checkpoint_timing"]
    stages = [event for event in events if event["event"] == "checkpoint_stage"]
    assert [event["stage"] for event in stages] == ["dcp_save_started", "dcp_save_returned"]
    assert list(event["phases"]) == ["dcp_save"]
    assert "dcp_shards" not in event
    assert not (step / "rl_state.json").exists()

    events.clear()
    skipped, step = _service(monkeypatch, tmp_path / "skip", monitor, interval=2)
    assert _save(skipped) is False
    assert not events
    assert not step.exists()


def test_worker_timing_without_resource_monitor_uses_one_scan(monkeypatch, tmp_path):
    from titaninfra.rl import checkpoint_integrity

    read = Mock(wraps=checkpoint_integrity.read_checkpoint_hash)
    monkeypatch.setattr(checkpoint_integrity, "read_checkpoint_hash", read)
    service, step = _service(monkeypatch, tmp_path)
    worker = service.monitoring_output
    worker.directory = tmp_path / "trainer" / "0-42"
    worker.directory.mkdir(parents=True)
    worker.state = dict(role="trainer", rank=0, pid=42, host="test", run_id="run", attempt=2)
    assert _save(service)
    assert _save(service, optimizer_updated=False, serial=2)
    assert sorted(call.args[0].name for call in read.call_args_list) == sorted([".metadata", *_SHARDS])
    first, empty = map(json.loads, (worker.directory / "checkpoint-timing.jsonl").read_text().splitlines())
    assert (first["event"], first["run_id"], first["attempt"], first["rank"]) == ("checkpoint_timing", "run", 2, 0)
    assert list(first["phases"]) == ["dcp_save", "integrity_scan", "sidecar_commit"]
    assert list(empty["phases"]) == ["integrity_reuse", "sidecar_commit"]
    assert "integrity_readback" not in empty
    assert set(first["integrity_readback"]["shards"]) == set(_SHARDS)
    for name, stats in first["integrity_readback"]["shards"].items():
        assert stats["size_bytes"] == len(_SHARDS[name])
        assert 0 <= stats["seconds"] <= first["phases"]["integrity_scan"]["seconds"]
    assert not (worker.directory / "checkpoint-events.jsonl").exists()
    payload = json.loads((step / "rl_state.json").read_bytes())
    assert not {"phases", "integrity_readback"} & payload.keys()
    assert preflight_checkpoint(step.parent, task_pair_digest=_PAIR) == 1


def test_worker_timing_is_rank_local_and_preserves_failures(monkeypatch, tmp_path):
    for rank in (1, 0):
        service, step = _service(monkeypatch, tmp_path / str(rank), rank=rank, omit="__1_0.distcp")
        worker = service.monitoring_output
        worker.directory = tmp_path / "trainer" / f"{rank}-42"
        worker.directory.mkdir(parents=True)
        worker.state = dict(rank=rank)
        if rank:
            assert _save(service)
        else:
            with pytest.raises(CheckpointIntegrityError):
                _save(service)
        event = json.loads((worker.directory / "checkpoint-timing.jsonl").read_text())
        assert event["rank"] == rank
        if rank:
            assert list(event["phases"]) == ["dcp_save"]
        else:
            assert event["failed_stage"] == "integrity_scan"
        assert not (step / "rl_state.json").exists()


@pytest.mark.parametrize("fail_save", [True, False])
def test_missing_worker_directory_does_not_affect_save(monkeypatch, tmp_path, fail_save):
    service, step = _service(monkeypatch, tmp_path, omit="__1_0.distcp" if fail_save else None)
    service.monitoring_output.directory = tmp_path / "missing"
    service.monitoring_output.state = dict(rank=0)
    if fail_save:
        with pytest.raises(CheckpointIntegrityError):
            _save(service)
        assert not (step / "rl_state.json").exists()
    else:
        assert _save(service)
        assert preflight_checkpoint(step.parent, task_pair_digest=_PAIR) == 1
    assert not service.monitoring_output.directory.exists()


def test_checkpoint_is_verified_with_monitoring_disabled(monkeypatch, tmp_path):
    service, step = _service(monkeypatch, tmp_path)
    assert _save(service) is True
    assert preflight_checkpoint(step.parent, task_pair_digest=_PAIR) == 1


def test_checkpoint_binds_deterministic_training_seed_without_changing_legacy_barrier(monkeypatch, tmp_path):
    service, step = _service(monkeypatch, tmp_path, None)
    service._config.deterministic_training = True
    service._config.train.seed = 0
    assert _save(service)
    assert json.loads((step / "rl_state.json").read_bytes())["deterministic_training_seed"] == 0
    assert service._resume_state.value["deterministic_training_seed"] == 0
    assert _save(service, optimizer_updated=False, serial=2)
    assert json.loads((step / "rl_state.json").read_bytes())["deterministic_training_seed"] == 0


def test_checkpoint_scan_respects_reader_budget_and_reports_actual_shard_cap(monkeypatch, tmp_path):
    from titaninfra.rl import checkpoint_integrity

    events = []
    service, _ = _service(monkeypatch, tmp_path, SimpleNamespace(safe_emit=events.append))
    service._config.resources.checkpoint_hash_workers = 8
    service._config.resources.checkpoint_prefetch_depth = 3
    called = []
    original = checkpoint_integrity.build_checkpoint_integrity

    def observe(step, **kwargs):
        called.append((kwargs["hash_workers"], kwargs["prefetch_depth"]))
        return original(step, **kwargs)

    monkeypatch.setattr(checkpoint_integrity, "build_checkpoint_integrity", observe)
    assert _save(service)
    assert _save(service, optimizer_updated=False, serial=2)
    assert called == [(8, 3)]
    timings = [event for event in events if event["event"] == "checkpoint_timing"]
    assert timings[0]["integrity_workers"] == len(_SHARDS)
    assert timings[0]["integrity_prefetch_depth"] == 3
    assert timings[1]["integrity_workers"] == timings[1]["integrity_prefetch_depth"] == 0


def test_checkpoint_binds_opt_in_dynamic_flex_and_refuses_an_empty_mode_change(monkeypatch, tmp_path):
    service, step = _service(monkeypatch, tmp_path)
    service._task_pair_digest = None
    service._config.deterministic_training = True
    service._config.train.seed = 0
    service._config.deterministic_flex_dynamic = True

    assert _save(service)
    sidecar = step / "rl_state.json"
    assert json.loads(sidecar.read_bytes())["deterministic_flex_dynamic"] is True
    assert service._resume_state.value["deterministic_flex_dynamic"] is True
    mirror = dict(service._resume_state.value)
    service._resume_state.loaded = mirror
    assert trainer.RLTrainerService._restore_joint_state(service, service._engine)["deterministic_flex_dynamic"] is True
    service._resume_state.loaded = {key: value for key, value in mirror.items() if key != "deterministic_flex_dynamic"}
    with pytest.raises(trainer.TrainerStateError, match="deterministic_flex_dynamic"):
        trainer.RLTrainerService._restore_joint_state(service, service._engine)
    service._resume_state.loaded = mirror
    assert _save(service, optimizer_updated=False, serial=2)
    committed = sidecar.read_bytes()
    assert json.loads(committed)["deterministic_flex_dynamic"] is True
    service._config.deterministic_flex_dynamic = False
    with pytest.raises(trainer.TrainerStateError, match="deterministic_flex_dynamic"):
        _save(service, optimizer_updated=False, serial=3)
    assert sidecar.read_bytes() == committed
    assert service._engine.save_checkpoint.call_count == 1


@pytest.mark.parametrize("receipt", [False, None])
def test_unconfirmed_engine_save_never_writes_sidecar(monkeypatch, tmp_path, receipt):
    service, step = _service(monkeypatch, tmp_path)
    service._engine.save_checkpoint = Mock(return_value=receipt)
    with pytest.raises(trainer.TrainerStateError, match="did not confirm"):
        _save(service)
    assert not (step / "rl_state.json").exists()


def test_logs_only_bound_skips_scan_writer_and_empty_refresh(monkeypatch, tmp_path):
    from titaninfra.rl import checkpoint_integrity

    events = []
    monitor = SimpleNamespace(safe_emit=events.append)
    service, step = _service(monkeypatch, tmp_path, monitor)
    service._config.train.logging.save_weights = False
    monkeypatch.setattr(checkpoint_integrity, "build_checkpoint_integrity", Mock(side_effect=AssertionError("scan")))
    monkeypatch.setattr(trainer, "_write_sidecar_atomically", Mock(side_effect=AssertionError("write")))
    assert _save(service) is False
    assert _save(service, optimizer_updated=False, serial=2) is False
    assert service._joint_state["data_cursor"] == 2
    assert service._joint_state["policy_version"] == 1
    assert service._joint_state["weight_receipt"]["channel_workers"] == [{"pid": 9}]
    assert service._joint_state["weight_verification"]["changed_keys"] == ["a"]
    service._engine.save_checkpoint.assert_not_called()
    assert not step.exists() and not events
