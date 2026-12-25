import json
import logging
import os
import pickle
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from titaninfra.config import LoggingConfig

_WORKER = '''
import json, os, pickle, sys, time
from pathlib import Path
from types import SimpleNamespace
import torch
import torch.distributed as dist
from titaninfra.config import LoggingConfig
from titaninfra.monitoring.lifecycle import resolve_lifecycle
rank = int(os.environ['RANK'])
root = Path(sys.argv[1])
mode = sys.argv[2]
calls = []
original_store = dist.TCPStore
original_pg = dist.init_process_group

def client(*args, **kwargs):
    assert kwargs['is_master'] is False, kwargs
    assert not dist.is_initialized()
    calls.append(kwargs['is_master'])
    return original_store(*args, **kwargs)

def forbidden(*a, **kw):
    raise AssertionError('bootstrap created PG')

dist.TCPStore = client
dist.init_process_group = forbidden
config = SimpleNamespace(logging=LoggingConfig(), dump_folder=str(root / 'outputs'))
if mode == 'archive':
    config.logging = LoggingConfig(experiment_name='test-run')
if mode == 'mismatch' and rank == 1:
    config.logging.task = 'sft'
if mode == 'lr_restart':
    rules = {"^layers[.](5|6)[.]": 0.25, "^layers[.](6|17)[.]": 0.5}
    config.model_dump = lambda **kw: {"dump_folder": config.dump_folder, "optimizer": {"layer_lr_overrides": rules}}
if mode == 'owner_failure':
    config.logging.run_id = 'collision'
    config.logging.attempt = 1
if mode == 'missing' and rank == 1:
    time.sleep(6)
    sys.exit(0)
result = {'rank': rank, 'pid': os.getpid(), 'rdzv': os.environ['TORCHELASTIC_RUN_ID']}
try:
    first = resolve_lifecycle(config, inferred_task='pretrain', timeout_seconds=2)
    assert pickle.loads(pickle.dumps(first)) == first
    result['first'] = first.to_json()
    if mode == 'lr_restart':
        # Both ranks agree on the new order, but it differs from their first attempt.
        rules = dict(reversed(list(rules.items())))
        os.environ['TORCHELASTIC_RESTART_COUNT'] = '1'
        resolve_lifecycle(config, inferred_task='pretrain', timeout_seconds=2)
    if mode in ('success', 'archive'):
        second = resolve_lifecycle(config, inferred_task='pretrain', timeout_seconds=2)
        result['second'] = second.to_json()
        os.environ['TORCHELASTIC_RESTART_COUNT'] = '1'
        result['restart'] = resolve_lifecycle(config, inferred_task='pretrain', timeout_seconds=2).to_json()
        dist.init_process_group = original_pg
        original_pg('gloo')
        value = torch.tensor(rank + 1)
        dist.all_reduce(value)
        assert value.item() == 3
        dist.destroy_process_group()
        result['gloo'] = True
except Exception as error:
    result['error'] = str(error)
result['clients'] = calls
result['cuda_initialized'] = torch.cuda.is_initialized()
(root / f'{rank}.json').write_text(json.dumps(result))
'''


def _train(tmp_path, **kw):
    return SimpleNamespace(logging=LoggingConfig(**kw), dump_folder=str(tmp_path / "outputs"))


def test_driver_claim_resume_pickle_and_cwd(tmp_path, monkeypatch):
    from titaninfra.monitoring.lifecycle import resolve_lifecycle

    config = _train(tmp_path, run_id="shared")
    first = resolve_lifecycle(config, inferred_task="rl")
    (first.paths.attempt_root / "retained").write_text("history")
    monkeypatch.chdir(tmp_path)
    second = resolve_lifecycle(config, inferred_task="rl")
    assert first.attempt == 1 and second.attempt == 2
    assert first.paths.attempt_root.is_absolute()
    assert pickle.loads(pickle.dumps(first)) == first
    assert (first.paths.attempt_root / "retained").read_text() == "history"
    assert first.config_digest == second.config_digest


def test_explicit_launcher_identity_reuse_and_conflict(tmp_path, monkeypatch):
    from titaninfra.monitoring.lifecycle import resolve_lifecycle

    config = _train(tmp_path)
    identity = resolve_lifecycle(config, inferred_task="rl")
    monkeypatch.setenv("TITANINFRA_RUN_IDENTITY", identity.to_json())
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("RANK", "1")
    assert resolve_lifecycle(config, inferred_task="rl") == identity
    config.logging.run_id = "conflicting"
    with pytest.raises(ValueError, match="identity|configuration"):
        resolve_lifecycle(config, inferred_task="rl")


@pytest.mark.parametrize(
    "policy,change",
    [
        ({"enabled": False, "checkpoint": {"interval": 7}}, {"checkpoint": {"interval": 8}}),
        (
            {"metrics": {"interval": 3}, "diagnostics": {"interval": 7, "weight_norm": {"enabled": True}}},
            # The effective period is unchanged, but future edits will no longer inherit it.
            {"diagnostics": {"weight_norm": {"interval": 7}}},
        ),
    ],
)
def test_launcher_digest_survives_full_recipe_reload(tmp_path, monkeypatch, policy, change):
    from tests.conftest import make_test_train_config
    from titaninfra.config import TrainConfig
    from titaninfra.monitoring.lifecycle import _configuration, resolve_lifecycle

    for key in ("TITANINFRA_RUN_IDENTITY", "WORLD_SIZE", "RANK", "TORCHELASTIC_RUN_ID", "TORCHELASTIC_RESTART_COUNT"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)
    train = make_test_train_config(dump_folder="outputs", logging={"log_root": "runs", **policy})
    train.logging.run_id = "shared"
    restored = TrainConfig.model_validate_json(train.model_dump_json())
    assert restored.model_dump(mode="json") == train.model_dump(mode="json")
    identity = resolve_lifecycle(train, inferred_task="sft")
    assert _configuration(restored, "sft")[2] == identity.config_digest

    worker = tmp_path / "worker"
    worker.mkdir()
    monkeypatch.chdir(worker)
    monkeypatch.setenv("TITANINFRA_RUN_IDENTITY", identity.to_json())
    assert resolve_lifecycle(restored, inferred_task="sft") == identity
    for patch in (change, {"log_root": "other"}):
        changed = restored.model_copy(update={"logging": patch})
        assert _configuration(changed, "sft", launcher_root=identity.paths.log_root)[2] != identity.config_digest
        with pytest.raises(ValueError, match="launcher identity conflicts"):
            resolve_lifecycle(changed, inferred_task="sft")


@pytest.mark.parametrize("task", ["sft", "rl"])
def test_launcher_identity_preserves_layer_lr_rule_order_after_reload(tmp_path, monkeypatch, task):
    from tests.conftest import make_test_train_config
    from tests.rl.public_config_fixtures import _make_config
    from tests.rl.public_config_fixtures import _train as rl_train
    from titaninfra.monitoring.lifecycle import resolve_lifecycle

    for key in ("TITANINFRA_RUN_IDENTITY", "WORLD_SIZE", "RANK", "TORCHELASTIC_RUN_ID", "TORCHELASTIC_RESTART_COUNT"):
        monkeypatch.delenv(key, raising=False)
    # Layer 6 matches both patterns. Layers 5 and 17 keep both groups populated in either order.
    rules = {"^layers[.](5|6)[.]": 0.25, "^layers[.](6|17)[.]": 0.5}
    args = {"dump_folder": str(tmp_path), "optimizer": {"layer_lr_overrides": rules}}
    if task == "rl":
        train = _make_config(train=rl_train(**args)).train
    else:
        train = make_test_train_config(data_loading="full_preload", **args)
    identity = resolve_lifecycle(train, inferred_task=task)
    monkeypatch.setenv("TITANINFRA_RUN_IDENTITY", identity.to_json())
    fields = json.loads(train.model_dump_json())
    restored = type(train).model_validate(dict(reversed(list(fields.items()))))
    assert resolve_lifecycle(restored, inferred_task=task) == identity
    fields["optimizer"]["layer_lr_overrides"] = dict(reversed(list(rules.items())))
    changed = type(train).model_validate(fields)
    assert changed.model_dump(mode="json") == train.model_dump(mode="json")
    with pytest.raises(ValueError, match="launcher identity conflicts"):
        resolve_lifecycle(changed, inferred_task=task)


@pytest.mark.parametrize("rules", [None, {}, {"^layers[.]6[.]": 0.5}])
def test_launcher_keeps_legacy_digest_when_layer_order_cannot_matter(tmp_path, rules):
    import hashlib

    from tests.conftest import make_test_train_config
    from titaninfra.monitoring.lifecycle import _configuration

    train = make_test_train_config(logging={"log_root": str(tmp_path)}, optimizer={"layer_lr_overrides": rules})
    payload = train.model_dump(mode="json")
    payload.update(configured_log_root=str(tmp_path), inferred_task="sft")
    legacy = hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()
    assert _configuration(train, "sft")[2] == legacy


def test_launcher_digest_falls_back_to_logging_on_partial_train_objects(tmp_path):
    from titaninfra.monitoring.lifecycle import _configuration

    config = _train(tmp_path)
    digest = _configuration(config, "rl")[2]
    config.model_dump = lambda **kwargs: {"dump_folder": config.dump_folder}
    assert _configuration(config, "rl")[2] == digest
    config.logging = LoggingConfig(enabled=False)
    assert _configuration(config, "rl")[2] != digest


def test_missing_agent_store_fails_without_infrastructure(tmp_path, monkeypatch):
    from titaninfra.monitoring.lifecycle import resolve_lifecycle

    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.delenv("TORCHELASTIC_USE_AGENT_STORE", raising=False)
    monkeypatch.delenv("TITANINFRA_RUN_IDENTITY", raising=False)
    with pytest.raises(RuntimeError, match="agent-owned"):
        resolve_lifecycle(_train(tmp_path), inferred_task="pretrain")
    assert not (tmp_path / "outputs").exists()


@pytest.mark.parametrize("mode", ["success", "archive", "mismatch", "owner_failure", "missing", "lr_restart"])
def test_real_static_torchrun_clients_and_failures(tmp_path, mode):
    worker = tmp_path / "worker.py"
    worker.write_text(_WORKER)
    if mode == "owner_failure":
        retained = tmp_path / "outputs/logs/pretrain/collision/attempt-0001/retained"
        retained.parent.mkdir(parents=True)
        retained.write_text("history")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"}
    for key in ("TITANINFRA_RUN_IDENTITY", "TORCHELASTIC_RESTART_COUNT"):
        env.pop(key, None)
    proc = subprocess.run(
        [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=2",
         f"--master_port={port}", str(worker), str(tmp_path), mode],
        capture_output=True, text=True, env=env, timeout=65,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    records = [json.loads((tmp_path / f"{rank}.json").read_text()) for rank in range(1 if mode == "missing" else 2)]
    assert all(record["rdzv"] == "none" and record["clients"] for record in records)
    assert all(not any(record["clients"]) and not record["cuda_initialized"] for record in records)
    if mode in ("success", "archive"):
        assert records[0]["pid"] != records[1]["pid"]
        for key in ("first", "second", "restart"):
            assert records[0][key] == records[1][key]
        assert len({records[0][key] for key in ("first", "second", "restart")}) == 3
        assert all(record["gloo"] for record in records)
        root = tmp_path / "outputs/logs"
        if mode == "archive":
            root /= "titaninfra"
            first, second, restart = (json.loads(records[0][key]) for key in ("first", "second", "restart"))
            assert first["run_id"] != second["run_id"]
            assert first["run_id"] == restart["run_id"] and restart["attempt"] == 2
        assert len(list((root / "pretrain").glob("*/attempt-*"))) == 3
    else:
        assert all("error" in record for record in records), records
        expected = {
            "mismatch": "configuration",
            "owner_failure": "FileExistsError",
            "missing": "bootstrap",
            "lr_restart": "restart configuration differs",
        }[mode]
        if mode == "lr_restart":
            assert records[0]["first"] == records[1]["first"]
            assert len(list((tmp_path / "outputs/logs/pretrain").glob("*/attempt-*"))) == 1
        assert all(expected in record["error"] for record in records), records
        if mode == "owner_failure":
            assert retained.read_text() == "history"


def test_real_structured_events_preserve_external_handlers_and_attempts(tmp_path):
    from torchtitan.observability import structured_logger as sl
    from torchtitan.observability.structured_logger.jsonl_handler import TraceJsonlFormatter

    from titaninfra.monitoring.adapters import RunTraceJsonlFormatter, open_structured_logging
    from titaninfra.monitoring.lifecycle import resolve_lifecycle

    assert issubclass(RunTraceJsonlFormatter, TraceJsonlFormatter)
    target = logging.getLogger("torchtitan.structured_logger")
    external = logging.NullHandler()
    target.addHandler(external)
    config = _train(tmp_path, run_id="structured")
    try:
        first = resolve_lifecycle(config, inferred_task="pretrain")
        handle = open_structured_logging(first, role="trainer", rank=0)
        sl.log_trace_instant("first-only")
        handle.close()
        handle.close()
        second = resolve_lifecycle(config, inferred_task="pretrain")
        with open_structured_logging(second, role="trainer", rank=0):
            sl.log_trace_scalar({"loss": 1.25})
        assert external in target.handlers
        a = [json.loads(line) for p in first.paths.attempt_root.rglob("*.jsonl") for line in p.read_text().splitlines()]
        b = [json.loads(line) for p in second.paths.attempt_root.rglob("*.jsonl") for line in p.read_text().splitlines()]
        assert any(r["log_type_name"] == "first-only" for r in a)
        assert not any(r["log_type_name"] == "first-only" for r in b)
        assert any(r.get("event_name") == "loss" and r["value"] == 1.25 for r in b)
        assert all(r["run_id"] == first.run_id and r["attempt"] == 1 for r in a)
        assert all({"seq_id", "time_us", "source", "rank", "pid", "config_digest"} <= r.keys() for r in a + b)
    finally:
        target.removeHandler(external)


@pytest.mark.parametrize("name,backend", [("RunTensorBoardConfig", "TensorBoardLogger"), ("RunWandBConfig", "WandBLogger")])
def test_exporter_build_changes_only_directory(tmp_path, monkeypatch, name, backend):
    from torchtitan.observability import metrics

    from titaninfra.monitoring import adapters

    owner = adapters.RunWandBLogger if name == 'RunWandBConfig' else getattr(metrics, backend)
    config_type = getattr(adapters, name)
    calls = []
    monkeypatch.setattr(owner, "__init__", lambda self, config, **kw: calls.append(kw))
    config = config_type(output_dir=str(tmp_path / "explicit"))
    instance = config.build(log_dir="must-not-use", config_dict={"a": 1}, tag="same")
    assert isinstance(instance, owner)
    assert calls == [{"log_dir": str(tmp_path / "explicit"), "config_dict": {"a": 1}, "tag": "same"}]


def test_launcher_relative_config_is_bound_to_original_cwd(tmp_path, monkeypatch):
    from titaninfra.monitoring.lifecycle import resolve_lifecycle

    monkeypatch.chdir(tmp_path)
    config = SimpleNamespace(logging=LoggingConfig(), dump_folder="relative")
    identity = resolve_lifecycle(config, inferred_task="rl")
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.chdir(other)
    monkeypatch.setenv("TITANINFRA_RUN_IDENTITY", identity.to_json())
    assert resolve_lifecycle(config, inferred_task="rl") == identity


def test_structured_overlapping_attempts_rejected(tmp_path):
    from titaninfra.monitoring.adapters import open_structured_logging
    from titaninfra.monitoring.lifecycle import resolve_lifecycle

    config = _train(tmp_path)
    a = resolve_lifecycle(config, inferred_task="rl")
    b = resolve_lifecycle(config, inferred_task="rl")
    with open_structured_logging(a, role="driver", rank=0):
        with pytest.raises(RuntimeError, match="active"):
            open_structured_logging(b, role="driver", rank=0)


def test_structured_cleanup_preserves_primary_when_warning_also_fails(tmp_path, monkeypatch):
    from titaninfra.monitoring.adapters import open_structured_logging
    from titaninfra.monitoring.lifecycle import resolve_lifecycle

    handle = open_structured_logging(resolve_lifecycle(_train(tmp_path), inferred_task="rl"), role="driver", rank=0)
    handle.close()
    primary = KeyboardInterrupt("original")

    def fail(*a, **kw):
        raise OSError("secondary")

    monkeypatch.setattr(handle, "close", fail)
    monkeypatch.setattr(logging.getLogger("titaninfra.monitoring.adapters"), "warning", fail)
    with pytest.raises(KeyboardInterrupt) as caught, handle:
        raise primary
    assert caught.value is primary


def test_custom_structured_factory_remains_active(tmp_path):
    script = '''
import logging, os, sys
from pathlib import Path
from types import SimpleNamespace
from titaninfra.config import LoggingConfig
from titaninfra.monitoring.lifecycle import resolve_lifecycle
from titaninfra.monitoring.adapters import open_structured_logging
from torchtitan.observability import structured_logger as sl
root = Path(sys.argv[1])
external = None

def factory(*, structured_logger, **kwargs):
    global external
    external = logging.FileHandler(root / 'external.log')
    structured_logger.addHandler(external)

os.environ['TITAN_STRUCT_LOGGER_HANDLERS'] = '__main__.factory'
config = SimpleNamespace(logging=LoggingConfig(), dump_folder=str(root))
identity = resolve_lifecycle(config, inferred_task='rl')
with open_structured_logging(identity, role='driver', rank=0):
    sl.log_trace_instant('inside')
assert external not in logging.getLogger('torchtitan.structured_logger').handlers
assert external.stream is None
sl.log_trace_instant('outside')
assert 'inside' in (root / 'external.log').read_text()
assert 'outside' not in (root / 'external.log').read_text()
assert os.environ['TITAN_STRUCT_LOGGER_HANDLERS'] == '__main__.factory'
external.close()
'''
    result = subprocess.run([sys.executable, "-c", script, str(tmp_path)], capture_output=True, text=True, timeout=35)
    assert result.returncode == 0, result.stdout + result.stderr


def test_real_tensorboard_and_offline_wandb_artifacts(tmp_path, monkeypatch):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    from titaninfra.monitoring.adapters import RunTensorBoardConfig, RunWandBConfig

    tb_root = tmp_path / "tensorboard"
    logger = RunTensorBoardConfig(output_dir=str(tb_root)).build(log_dir="ignored")
    logger.log({"loss": 2.5}, 7)
    logger.close()
    events = EventAccumulator(str(tb_root)).Reload().Scalars("loss")
    assert [(event.step, event.value) for event in events] == [(7, 2.5)]
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setenv("WANDB_PROJECT", "task2a-offline-test")
    monkeypatch.delenv("WANDB_RUN_ID", raising=False)
    wb = RunWandBConfig(output_dir=str(tmp_path)).build(log_dir="ignored")
    try:
        wb.log({"loss": 2.5}, 7)
        assert wb.wandb.run.summary["trainer/step"] == 7
        assert Path(wb.wandb.run.dir).is_relative_to(tmp_path / "wandb")
    finally:
        wb.close()
    files = list((tmp_path / "wandb").glob("offline-run-*/run-*.wandb"))
    assert len(files) == 1 and files[0].stat().st_size > 0


def test_launcher_rejects_changed_relative_log_root(tmp_path, monkeypatch):
    from titaninfra.monitoring.lifecycle import resolve_lifecycle

    monkeypatch.chdir(tmp_path)
    config = SimpleNamespace(logging=LoggingConfig(log_root="original"), dump_folder="outputs")
    identity = resolve_lifecycle(config, inferred_task="rl")
    monkeypatch.setenv("TITANINFRA_RUN_IDENTITY", identity.to_json())
    config.logging.log_root = "different"
    with pytest.raises(ValueError, match="configuration"):
        resolve_lifecycle(config, inferred_task="rl")


@pytest.mark.parametrize("field,value", [("attempt", True), ("task", "invalid"), ("restart_count", -1)])
def test_launcher_rejects_invalid_identity_fields(tmp_path, field, value):
    from titaninfra.monitoring.lifecycle import RunIdentity, resolve_lifecycle

    identity = resolve_lifecycle(_train(tmp_path), inferred_task="rl")
    payload = json.loads(identity.to_json())
    payload[field] = value
    with pytest.raises(ValueError):
        RunIdentity.from_json(json.dumps(payload))


@pytest.mark.parametrize("explicit_run", [True, False])
def test_real_agent_restart_keeps_client_ownership(tmp_path, explicit_run):
    script = tmp_path / "restart.py"
    script.write_text('''
import json, os, sys, time
from pathlib import Path
from types import SimpleNamespace
import torch
import torch.distributed as dist
from titaninfra.config import LoggingConfig
from titaninfra.monitoring.lifecycle import resolve_lifecycle
root = Path(sys.argv[1])
rank, restart = int(os.environ['RANK']), int(os.environ['TORCHELASTIC_RESTART_COUNT'])
real = dist.TCPStore
calls = []
def client(*args, **kwargs):
    assert kwargs['is_master'] is False
    calls.append(False)
    return real(*args, **kwargs)
dist.TCPStore = client
config = SimpleNamespace(logging=LoggingConfig(run_id='restarted' if sys.argv[2] == 'True' else None), dump_folder=str(root / 'outputs'))
identity = resolve_lifecycle(config, inferred_task='rl', timeout_seconds=4)
other = resolve_lifecycle(config, inferred_task='rl', timeout_seconds=4)
(root / f'{restart}-{rank}.json').write_text(json.dumps({'identity': identity.to_json(), 'other': other.to_json(), 'clients': calls}))
if restart == 0:
    if rank == 0:
        time.sleep(1)
        sys.exit(17)
    time.sleep(12)
else:
    from titaninfra.monitoring.adapters import open_structured_logging
    from torchtitan.observability import structured_logger as sl
    with open_structured_logging(identity, role='trainer', rank=rank):
        sl.log_trace_instant('after-agent-restart')
    assert not torch.cuda.is_initialized() and not dist.is_initialized()
''')
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"}
    env.pop("TITANINFRA_RUN_IDENTITY", None)
    result = subprocess.run(
        [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=2", "--max_restarts=1",
         f"--master_port={port}", str(script), str(tmp_path), str(explicit_run)],
        env=env, capture_output=True, text=True, timeout=75,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    initial = [json.loads((tmp_path / f"0-{rank}.json").read_text()) for rank in range(2)]
    restarted = [json.loads((tmp_path / f"1-{rank}.json").read_text()) for rank in range(2)]
    assert initial[0]["identity"] == initial[1]["identity"]
    assert restarted[0]["identity"] == restarted[1]["identity"]
    assert initial[0]["identity"] != restarted[0]["identity"]
    assert all(r["clients"] == [False, False] for r in initial + restarted)
    for key in ("identity", "other"):
        before, after = json.loads(initial[0][key]), json.loads(restarted[0][key])
        assert before["run_id"] == after["run_id"]
        assert after["attempt"] > before["attempt"]
        assert restarted[0][key] == restarted[1][key]
    if not explicit_run:
        assert json.loads(initial[0]["identity"])["run_id"] != json.loads(initial[0]["other"])["run_id"]
    identity = json.loads(restarted[0]["identity"])
    assert identity["attempt"] == (3 if explicit_run else 2) and identity["restart_count"] == 1
    paths = list(Path(identity["paths"]["workers"]).rglob("*.jsonl"))
    assert len(paths) == 2
    records = [json.loads(p.read_text().splitlines()[-1]) for p in paths]
    assert {r["rank"] for r in records} == {0, 1}
    assert len({r["pid"] for r in records}) == 2


@pytest.mark.parametrize("field,value", [("TORCHELASTIC_RUN_ID", "different"), ("TORCHELASTIC_RESTART_COUNT", "1")])
def test_inherited_launcher_identity_rejects_elastic_epoch_conflict(tmp_path, monkeypatch, field, value):
    from titaninfra.monitoring.lifecycle import resolve_lifecycle

    config = _train(tmp_path)
    identity = resolve_lifecycle(config, inferred_task="rl")
    monkeypatch.setenv("TITANINFRA_RUN_IDENTITY", identity.to_json())
    monkeypatch.setenv("TORCHELASTIC_RUN_ID", identity.rendezvous_id or "none")
    monkeypatch.setenv("TORCHELASTIC_RESTART_COUNT", str(identity.restart_count))
    monkeypatch.setenv(field, value)
    with pytest.raises(ValueError, match="elastic|restart|lineage"):
        resolve_lifecycle(config, inferred_task="rl")


@pytest.mark.parametrize("ancestor", [False, True])
def test_launcher_claim_validation_rejects_symlink_tamper(tmp_path, monkeypatch, ancestor):
    from titaninfra.monitoring.lifecycle import resolve_lifecycle

    config = _train(tmp_path)
    identity = resolve_lifecycle(config, inferred_task="rl")
    root = identity.paths.attempt_root.parent if ancestor else identity.paths.attempt_root
    retained = root / "retained"
    retained.write_text("history")
    moved = root.with_name(root.name + "-moved")
    root.rename(moved)
    root.symlink_to(moved, target_is_directory=True)
    monkeypatch.setenv("TITANINFRA_RUN_IDENTITY", identity.to_json())
    with pytest.raises(ValueError, match="symlink"):
        resolve_lifecycle(config, inferred_task="rl")
    assert (moved / "retained").read_text() == "history"


def test_default_structured_exactly_once_per_attempt(tmp_path):
    from torchtitan.observability import structured_logger as sl

    from titaninfra.monitoring.adapters import open_structured_logging
    from titaninfra.monitoring.lifecycle import resolve_lifecycle

    identities = [resolve_lifecycle(_train(tmp_path, run_id="exact"), inferred_task="rl") for _ in range(2)]
    for index, identity in enumerate(identities):
        with open_structured_logging(identity, role="driver", rank=0):
            sl.log_trace_instant(f"exact-{index}")
    for index, identity in enumerate(identities):
        rows = [json.loads(line) for p in identity.paths.attempt_root.rglob("*.jsonl") for line in p.read_text().splitlines()]
        assert [(r["log_type_name"], r["attempt"]) for r in rows] == [(f"exact-{index}", identity.attempt)]


def test_attempt_scoped_custom_factory_rotates_and_closes(tmp_path):
    script = '''
import json, logging, os, sys
from pathlib import Path
from types import SimpleNamespace
from titaninfra.config import LoggingConfig
from titaninfra.monitoring.lifecycle import resolve_lifecycle
from titaninfra.monitoring.adapters import open_structured_logging
from torchtitan.observability import structured_logger as sl
root = Path(sys.argv[1])
target = logging.getLogger('torchtitan.structured_logger')
external = logging.NullHandler()
target.addHandler(external)
created = []
def factory(*, structured_logger, output_dir, **kwargs):
    p = Path(output_dir) / 'user.log'
    p.parent.mkdir(parents=True, exist_ok=True)
    h = logging.FileHandler(p)
    h.setFormatter(logging.Formatter('%(log_type_name)s'))
    structured_logger.addHandler(h)
    created.append(h)
os.environ['TITAN_STRUCT_LOGGER_HANDLERS'] = '__main__.factory'
config = SimpleNamespace(logging=LoggingConfig(run_id='user'), dump_folder=str(root))
for index in range(2):
    identity = resolve_lifecycle(config, inferred_task='rl')
    with open_structured_logging(identity, role='driver', rank=0):
        sl.log_trace_instant(f'event-{index}')
    assert external in target.handlers
    assert created[-1] not in target.handlers and created[-1].stream is None
assert len(created) == 2
for index, handler in enumerate(created):
    assert Path(handler.baseFilename).read_text().splitlines() == [f'event-{index}']
'''
    result = subprocess.run([sys.executable, "-c", script, str(tmp_path)], capture_output=True, text=True, timeout=35)
    assert result.returncode == 0, result.stdout + result.stderr


def test_open_preserves_primary_when_owned_cleanup_fails(tmp_path, monkeypatch):
    from titaninfra.monitoring import adapters
    from titaninfra.monitoring.lifecycle import resolve_lifecycle

    primary = KeyboardInterrupt("factory original")
    secondary = OSError("close secondary")

    class Handler(logging.Handler):
        failing = True

        def close(self):
            if self.failing:
                raise secondary
            super().close()

    handler = Handler()
    target = logging.getLogger("torchtitan.structured_logger")

    def factory(**kw):
        target.addHandler(handler)
        raise primary

    monkeypatch.setattr(adapters, "register_jsonl_handler", factory)
    try:
        with pytest.raises(KeyboardInterrupt) as caught:
            adapters.open_structured_logging(resolve_lifecycle(_train(tmp_path), inferred_task="rl"), role="driver", rank=0)
        assert caught.value is primary
        with pytest.raises(RuntimeError, match="active|unclosed"):
            adapters.open_structured_logging(resolve_lifecycle(_train(tmp_path), inferred_task="rl"), role="driver", rank=0)
    finally:
        handler.failing = False
        if adapters._ACTIVE is not None:
            adapters._ACTIVE.close()
        target.removeHandler(handler)


def test_close_all_handlers_then_retry_failed_only(tmp_path, monkeypatch):
    from titaninfra.monitoring import adapters
    from titaninfra.monitoring.lifecycle import resolve_lifecycle

    identity = resolve_lifecycle(_train(tmp_path), inferred_task="rl")
    handle = adapters.open_structured_logging(identity, role="driver", rank=0)
    handle.close()
    calls = []
    first_error = OSError("first owned failure")

    class Handler(logging.Handler):
        def __init__(self, name, fail):
            super().__init__()
            self.label, self.fail = name, fail

        def close(self):
            calls.append(self.label)
            if self.fail:
                raise first_error
            super().close()

    a, b = Handler("a", True), Handler("b", False)
    handle = adapters.StructuredLoggingHandle(logging.getLogger("torchtitan.structured_logger"))
    handle.handlers = [a, b]
    monkeypatch.setattr(adapters, "_ACTIVE", handle)
    try:
        with pytest.raises(OSError) as caught:
            handle.close()
        assert caught.value is first_error
        assert calls == ["a", "b"]
        assert handle.unclosed_handlers == [a] and not handle._closed
        with pytest.raises(RuntimeError, match="active|unclosed"):
            adapters.open_structured_logging(identity, role="driver", rank=0)
        a.fail = False
        handle.close()
        assert calls == ["a", "b", "a"]
        assert adapters._ACTIVE is None
    finally:
        a.fail = False
        handle.close()


def test_matching_elastic_launcher_identity_is_readonly(tmp_path, monkeypatch):
    from titaninfra.monitoring.lifecycle import resolve_lifecycle

    monkeypatch.setenv("TORCHELASTIC_RUN_ID", "current-agent")
    monkeypatch.setenv("TORCHELASTIC_RESTART_COUNT", "2")
    config = _train(tmp_path)
    identity = resolve_lifecycle(config, inferred_task="rl")
    before = identity.paths.attempt_root.stat()
    monkeypatch.setenv("TITANINFRA_RUN_IDENTITY", identity.to_json())
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("RANK", "1")
    assert resolve_lifecycle(config, inferred_task="rl") == identity
    after = identity.paths.attempt_root.stat()
    assert (before.st_ino, before.st_mode, before.st_mtime_ns) == (after.st_ino, after.st_mode, after.st_mtime_ns)


def test_reused_rendezvous_token_new_agent_has_new_run(tmp_path):
    worker = tmp_path / "worker.py"
    worker.write_text(_WORKER)
    identities = []
    for invocation in range(2):
        root = tmp_path / str(invocation)
        root.mkdir()
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"}
        env.pop("TITANINFRA_RUN_IDENTITY", None)
        result = subprocess.run(
            [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=2", "--rdzv-id=reused-review-token",
             f"--master_port={port}", str(worker), str(root), "success"],
            env=env, capture_output=True, text=True, timeout=65,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        rows = [json.loads((root / f"{rank}.json").read_text()) for rank in range(2)]
        assert rows[0]["first"] == rows[1]["first"]
        assert all(r["rdzv"] == "reused-review-token" and r["gloo"] and not r["cuda_initialized"] for r in rows)
        identities.append(json.loads(rows[0]["first"])["run_id"])
    assert identities[0] != identities[1]


@pytest.mark.parametrize('enabled', [False, True])
def test_ordinary_training_memory_config_reaches_engine_observer(tmp_path, monkeypatch, enabled):
    from unittest.mock import Mock

    from tests.conftest import make_test_train_config
    from titaninfra.monitoring import evidence, memory
    from titaninfra.monitoring.ordinary import OrdinaryRunOutput
    from titaninfra.utils.resume import resolve_checkpoint_config

    checkpoint_dir = tmp_path / 'storage' / 'checkpoints'
    train = make_test_train_config(
        dump_folder=str(tmp_path / 'run'),
        ckpt_subdir=str(checkpoint_dir),
        logging={'diagnostics': {'resources': {'enabled': True, 'training_memory': enabled}}},
    )
    setup = resolve_checkpoint_config(
        dump_folder=train.dump_folder, ckpt_subdir=train.ckpt_subdir,
        resume_from=None, hf_ckpt_path=None, task_name=None,
    )
    model = SimpleNamespace(model_dump=lambda **kw: {})
    install = Mock()
    monkeypatch.setattr(memory, 'install_training_memory_observer', install)
    monkeypatch.setattr(evidence, 'model_snapshot', lambda *args, **kw: {})

    class Monitor:
        def __init__(self, root, *, role, rank, identity, interval, capacity, checkpoint_path):
            self.path = Path(root) / 'resources' / f'{role}-{rank}.jsonl'
            self.checkpoint_path = checkpoint_path
            self.activated = False

        def activate(self):
            self.activated = True

        def close(self):
            pass

        def failure(self, error):
            pass

    monkeypatch.setattr('titaninfra.monitoring.resources.ResourceJournal', Monitor)
    engine = SimpleNamespace(model_parts=[], checkpointer=SimpleNamespace())
    with OrdinaryRunOutput(model, train, [], stage='pretrain', hf_ckpt_path=None, task_name=None) as output:
        assert output.monitor is not None and output.monitor.activated
        assert output.monitor.checkpoint_path is None
        output.checkpoint(setup)
        evidence.bind_engine_evidence(output, engine)
        assert output.monitor_config is output.schedule.diagnostics.resources
        assert output.monitor_config.training_memory is enabled
        assert output.monitor.checkpoint_path == checkpoint_dir
        assert output.state['resource_journal'] == str(output.monitor.path)
        assert output.monitor.path.is_relative_to(output.paths.resources)
        assert engine.checkpointer.event_observer == output.observe_checkpoint
        assert install.call_count == int(enabled)
        if enabled:
            install.assert_called_once_with(engine, output.monitor)


def test_archive_atomic_collision_and_resume(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from datetime import UTC, datetime

    from titaninfra.monitoring import lifecycle

    class FixedClock:
        @staticmethod
        def now(tz):
            assert tz is UTC
            return datetime(2026, 12, 23, 14, 30, 25, tzinfo=tz)

    monkeypatch.setattr(lifecycle, "datetime", FixedClock)
    cfg = _train(tmp_path, project="lab", experiment_name="test", log_root=str(tmp_path))
    with ThreadPoolExecutor(max_workers=4) as pool:
        runs = list(pool.map(lambda _: lifecycle.resolve_lifecycle(cfg, inferred_task="sft"), range(4)))
    base = "test_20261223_143025"
    assert len({run.run_id for run in runs}) == 4
    assert all(run.run_id.startswith(base) and run.attempt == 1 for run in runs)
    first = next(run for run in runs if run.run_id == base)
    assert first.paths.attempt_root == tmp_path / "lab" / "sft" / base / "attempt-0001"
    assert first.paths.trackio_dir == tmp_path / "trackio"
    first.paths.console.write_text("retain")
    monkeypatch.setenv("TITANINFRA_RUN_IDENTITY", first.to_json())
    assert lifecycle.resolve_lifecycle(cfg, inferred_task="sft") == first
    monkeypatch.delenv("TITANINFRA_RUN_IDENTITY")
    cfg.logging.run_id = base
    resumed = lifecycle.resolve_lifecycle(cfg, inferred_task="sft")
    assert resumed.paths.attempt_root == first.paths.attempt_root.with_name("attempt-0002")
    cfg.logging.attempt = 1
    with pytest.raises(FileExistsError):
        lifecycle.resolve_lifecycle(cfg, inferred_task="sft")
    assert first.paths.console.read_text() == "retain"


def test_archive_grain_resume_uses_source_lineage(tmp_path):
    from titaninfra.monitoring.lifecycle import resolve_lifecycle

    train = _train(tmp_path, experiment_name="probe")
    train.data_loading = "streaming"
    train.uses_grain = True
    train.receives_rollouts = False
    first = resolve_lifecycle(train, inferred_task="sft")
    source = tmp_path / "source"
    for step, run in ((1, "older"), (2, first.run_id)):
        path = source / f"step-{step}"
        path.mkdir(parents=True)
        (path / ".metadata").touch()
        (path / "READY").touch()
        (path / "steps.jsonl").write_text(json.dumps({"run_id": run}) + "\n")
    train.resume_from = str(source / "step-1")
    resumed = resolve_lifecycle(train, inferred_task="sft")
    assert resumed.run_id == first.run_id and resumed.attempt == 2
    assert train.logging.run_id is None
    train.logging.run_id = "explicit"
    assert resolve_lifecycle(train, inferred_task="sft").run_id == "explicit"


@pytest.mark.parametrize("stage", ["pretrain", "sft", "rl"])
def test_schedule_resolved_recipe_and_digest(tmp_path, stage):
    import hashlib

    from tests.conftest import make_test_train_config
    from titaninfra.config.schedule import resolve_schedule
    from titaninfra.monitoring.ordinary import OrdinaryRunOutput
    from titaninfra.monitoring.output import RunOutput

    logging_options = {"metrics": {"interval": 3}, "checkpoint": {"save_last": False}}
    if stage == "rl":
        from tests.rl.public_config_fixtures import _make_config, _train

        recipe = _make_config(train=_train(dump_folder=str(tmp_path), logging=logging_options))
        train = recipe.train
        expected = recipe.model_dump(mode="json")
        output = RunOutput(train, recipe.model_dump, inferred_task="rl", role="driver")
    else:
        logging_options["diagnostics"] = {"interval": 7, "moe_health": {"enabled": True}}
        train = make_test_train_config(dump_folder=str(tmp_path), logging=logging_options)
        model = SimpleNamespace(model_dump=lambda **kw: {"name": "tiny"})
        expected = {"model": {"name": "tiny"}, "train": train.model_dump(mode="json"),
                    "streams": [], "hf_ckpt_path": None, "task_name": None}
        output = OrdinaryRunOutput(model, train, [], stage=stage, hf_ckpt_path=None, task_name=None)
    with output:
        paths = output.paths
    payload = json.loads(paths.resolved_config.read_text())
    manifest = json.loads(paths.run_manifest.read_text())
    digest = payload.pop("sha256")
    assert payload == expected
    canonical = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    assert digest == manifest["resolved_config_sha256"] == canonical
    schedule = resolve_schedule(train, rl=stage == "rl").model_dump(mode="json")
    assert manifest["logging_schedule"] == schedule
    assert payload["train"]["ckpt_interval"] == schedule["checkpoint"]["interval"]
    assert payload["train"]["enable_first_step_checkpoint"] == schedule["checkpoint"]["save_first"]
    assert payload["train"]["log_interval"] == schedule["metrics"]["interval"]
    for key in logging_options:
        assert payload["train"]["logging"][key] == schedule[key]
    if stage == "rl":
        assert payload["schedule"] == recipe.schedule.model_dump(mode="json")
        restored = type(recipe).model_validate(payload)
        assert restored.model_dump(mode="json") == payload
    else:
        assert payload["train"]["logging"]["diagnostics"]["moe_health"]["interval"] == 7
        assert type(train).model_validate(payload["train"]).model_dump(mode="json") == payload["train"]
