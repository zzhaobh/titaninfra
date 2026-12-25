"""Observe the bound allocation without mixing attempt evidence into recovery or SDK history."""

import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.conftest import make_test_model_config, make_test_train_config
from tests.rl.public_config_fixtures import _make_config
from titaninfra.config import ClusterConfig, ColocatedGPUConfig, DisjointGPUConfig, MetricQueueConfig, preflight
from titaninfra.config.schedule import resolve_schedule
from titaninfra.monitoring.preflight import plan_record, verify_rl_workers
from titaninfra.planning.verification import GROUP_AXES


def _groups(mesh, rank):
    return {axis: list(mesh.group(axis, rank)) for axis in GROUP_AXES}


@pytest.mark.parametrize("loading", ["streaming", "full_preload"])
def test_only_rank_local_engine_widths_reach_ordinary_sdks(loading, monkeypatch):
    dist = pytest.importorskip("torch.distributed")
    from titaninfra.engine.pretrain import _verify_admitted_mesh
    from titaninfra.monitoring.adapters import PendingWandB
    from titaninfra.monitoring.ordinary import OrdinaryRunOutput

    model = make_test_model_config(name="qwen3/0.6B", dp_shard=-1)
    train = make_test_train_config(
        data_loading=loading,
        steps=10,
        global_batch_size=4,
        enable_wandb=True,
        dump_folder="/private/training",
        wandb_notes="secret prompt",
    )
    candidate = preflight(model=model, train=train, cluster=ClusterConfig(gpus_per_node=2)).require_valid()
    sentinel = Mock(side_effect=AssertionError("do not serialize shapes or read tensor storage"))
    sentinel.layouts = ()
    candidate = replace(candidate, shapes=sentinel, costs=sentinel)
    before = model.model_dump_json(), train.model_dump_json()
    owner = object.__new__(OrdinaryRunOutput)
    owner._model, owner._train = model, train
    owner.schedule = resolve_schedule(train)
    owner.state = {"preflight": plan_record(candidate, model, train), "secret": "/private/data"}
    assert owner.state["preflight"]["observed"] is None
    owner.persist = Mock()
    owner.rank = owner.metrics_rank = 0
    logger = Mock()
    monkeypatch.setattr(PendingWandB, "start", logger)
    owner.trainer = SimpleNamespace(
        metrics_processor=SimpleNamespace(loggers=[PendingWandB(None, "", None)]),
        dataloader=SimpleNamespace(main_steps=10),
        grain_target=4 * train.seq_len,
    )
    rank = 1
    monkeypatch.setattr(dist, "get_rank", lambda: rank)
    groups = _groups(candidate.mesh, rank)
    views = {
        key: SimpleNamespace(
            mesh=Mock(tolist=Mock(return_value=value)), get_coordinate=Mock(return_value=[value.index(rank)])
        )
        for key, value in groups.items()
    }
    context = SimpleNamespace(world_size=2, _single_axis_meshes=views)
    _verify_admitted_mesh(owner, SimpleNamespace(parallelism_context=context), candidate)
    owner.initialize_experiment(train, resolved_global_batch_size=4)
    params = logger.call_args.args[0]
    assert owner.state["observed_groups"] == groups
    assert owner._hparams == params
    receipt = params["preflight"]
    assert receipt["requested"]["dp_shard"] == -1
    assert receipt["resolved"]["mesh"]["dp_shard"] == 2
    assert receipt["observed"] == {
        "verified_trainer_ranks": 1,
        "group_sizes": {axis: len(members) for axis, members in groups.items()},
    }
    assert len(json.dumps(receipt)) < 1200
    assert all(key not in json.dumps(receipt) for key in ("/private", "secret", "shapes", "costs", "observed_groups"))
    assert before == (model.model_dump_json(), train.model_dump_json())


def _worker_files(candidate, identity, devices):
    trainers = [devices[i] for i in candidate.allocation.trainer_device_ids]
    generators = [devices[i] for i in candidate.allocation.generator_device_ids]
    topology = {"trainer_device_ids": trainers, "generator_device_ids": generators, "private": "/secret"}
    common = dict(
        task=identity.task,
        run_id=identity.run_id,
        attempt=identity.attempt,
        config_digest=identity.config_digest,
        status="ready",
        model_snapshot={"path": "/secret"},
        source="private-source",
    )

    def write(label, rank, **fields):
        directory = identity.paths.workers / "host" / label / f"{rank}-99"
        directory.mkdir(parents=True)
        (directory / "run.json").write_text(json.dumps(dict(common, rank=rank, **fields)))

    for rank, device in enumerate(trainers):
        placement = dict(rank=rank, device_id=device, trainer_device_ids=trainers, groups=_groups(candidate.mesh, rank))
        write("trainer", rank, role="trainer", trainer_placement=placement)
    for index in range(len(generators)):
        write(f"generator-{index}", 0, role="generator", replica_index=index, server={"pid": 123, "owned": True})
    return topology


def _fixture(tmp_path, *, shared=False):
    resources = (
        ColocatedGPUConfig(gpus=4, trainer_gpus=2)
        if shared
        else DisjointGPUConfig(trainer_gpus=2, generator_gpus=1, device_ids=("6", "3", "2"))
    )
    config = _make_config(resources=resources).model_copy(update={"model": {"ep": 2}})
    candidate = preflight(rl=config, cluster=ClusterConfig(gpus_per_node=8)).require_valid()
    identity = SimpleNamespace(
        paths=SimpleNamespace(workers=tmp_path), task="rl", run_id="sensitive-run", attempt=1, config_digest="private"
    )
    devices = {i: f"GPU-53a8f50e-2342-33e0-af4d-0000000000{i:02}" for i in range(8)}
    topology = _worker_files(candidate, identity, devices)
    return config, candidate, identity, topology, devices


def _environment_evidence(root):
    _, candidate, identity, topology, devices = _fixture(root)
    allocation = replace(candidate.allocation, environment_device_ids=(4, 5), num_envs_per_worker=8)
    assigned = [devices[i] for i in allocation.environment_device_ids]
    records = []
    for rank, device in enumerate(assigned):
        pid = 400 + rank
        binding = dict(rank=rank, pid=pid, device_id=device, gpu_uuid=device[4:], device="cuda:0", capacity=8)
        directory = root / "host" / "environment" / f"{rank}-{pid}"
        directory.mkdir(parents=True)
        row = dict(
            run_id=identity.run_id, task=identity.task, attempt=identity.attempt, config_digest=identity.config_digest,
            rank=rank, pid=pid, role="environment", status="ready", environment_binding=binding,
        )
        (directory / "run.json").write_text(json.dumps(row))
        records.append(binding)
    topology.update(environment_device_ids=assigned, environment_gpus=2, environment_workers=records)
    return replace(candidate, allocation=allocation), identity, topology, devices


def test_environment_receipts_are_local_and_do_not_add_trainer_ranks(tmp_path):
    observed = verify_rl_workers(*_environment_evidence(tmp_path))
    assert observed["verified_trainer_ranks"] == 2
    assert observed["started_environment_workers"] == 2
    assert observed["started_generator_replicas"] == 1
    assert not any(word in json.dumps(observed) for word in ("GPU-", "device_id", "pid", "uuid", "private"))


@pytest.mark.parametrize("case", ["stale", "missing", "overlap", "swap", "capacity", "uuid", "pid", "bool"])
def test_environment_bindings_must_match_the_current_attempt(tmp_path, case):
    candidate, identity, topology, devices = _environment_evidence(tmp_path)
    workers = topology["environment_workers"]
    path = tmp_path / "host/environment/1-401/run.json"
    if case == "missing":
        path.unlink()
    elif case == "stale":
        path.write_text(json.dumps(dict(json.loads(path.read_text()), attempt=0)))
    elif case == "overlap":
        devices[4] = devices[6]
        topology["environment_device_ids"][0] = devices[6]
    elif case == "swap":
        workers.reverse()
    elif case == "capacity":
        workers[1]["capacity"] += 1
    elif case == "uuid":
        workers[1]["gpu_uuid"] = workers[0]["gpu_uuid"]
    elif case == "pid":
        workers[1]["pid"] = workers[0]["pid"]
    else:
        workers[1]["rank"] = True
    with pytest.raises(ValueError, match="environment|Environment|device order"):
        verify_rl_workers(candidate, identity, topology, devices)


def test_planned_rl_shapes_need_rank_local_evidence(tmp_path):
    _, candidate, identity, topology, devices = _fixture(tmp_path)
    shapes = SimpleNamespace(layouts=("expected",), local_parameters=(112, 111))
    candidate = replace(candidate, shapes=shapes)
    with pytest.raises(ValueError, match="parameter layout observation"):
        verify_rl_workers(candidate, identity, topology, devices)
    for rank in (0, 1):
        path = identity.paths.workers / "host" / "trainer" / f"{rank}-99" / "run.json"
        data = json.loads(path.read_bytes())
        data["observed_layouts"] = {
            "rank": rank,
            "dp_shard_rank": rank,
            "local_parameters": shapes.local_parameters[rank],
            "status": "pending" if rank else "pass",
            "regions": ["private"],
        }
        path.write_text(json.dumps(data))
    observed = verify_rl_workers(candidate, identity, topology, devices)
    assert observed["parameter_layout"] == "pending"
    assert "private" not in json.dumps(observed)


@pytest.mark.parametrize("shared", [False, True])
def test_verified_roles_are_bounded_and_identical_in_both_sdk_configs(tmp_path, shared):
    from titaninfra.config._execution import resolve_execution
    from titaninfra.monitoring.experiment import TrackioProjection, performance_hparams
    from titaninfra.monitoring.trackio import TrackioLogger
    from titaninfra.rl.diagnostics.metric_queue import QueuedLogger
    from titaninfra.rl.metrics_export import RLMetricsExporter, RLWandBLogger

    config, candidate, identity, topology, devices = _fixture(tmp_path, shared=shared)
    before = config.model_dump_json()
    record = plan_record(candidate, config.model, config.train, rl=config)
    record["observed"] = verify_rl_workers(candidate, identity, topology, devices)
    assert record["resolved"]["allocated_gpus"] == (4 if shared else 3)
    assert record["observed"]["verified_trainer_ranks"] == 2
    assert record["observed"]["group_sizes"]["ep"] == 2
    assert record["observed"]["started_generator_replicas"] == (4 if shared else 1)
    assert len(json.dumps(record)) < 1200
    assert all(key not in json.dumps(record) for key in ("GPU-", "device_ids", "/secret", "private", "sensitive"))

    wandb = object.__new__(RLWandBLogger)
    update = Mock()
    wandb.wandb = SimpleNamespace(run=SimpleNamespace(config=SimpleNamespace(update=update)))
    writer = TrackioLogger(directory=tmp_path, project="proj", run_id="run", attempt=1, config={})
    trackio = object.__new__(TrackioProjection)
    trackio._queue = QueuedLogger(writer, MetricQueueConfig())
    exporter = RLMetricsExporter(
        sink=None, loggers=[QueuedLogger(wandb, MetricQueueConfig()), trackio], task="rl", run_id="run", attempt=1
    )
    output = SimpleNamespace(state={"preflight": record, "code": "/secret"})
    decision = resolve_execution(config.train, config.model, rl=config)
    trainer = SimpleNamespace(training=decision, parallelism=config.model)
    performance = performance_hparams(config.model, config.train, trainer_config=trainer)
    try:
        exporter.bind_trainer_performance(config, output, performance)
        assert update.call_args.kwargs == {"allow_val_change": True}
        assert (
            json.loads(writer._header)[2]
            == update.call_args.args[0]
            == {
                "preflight": record,
                "trainer_performance": performance,
            }
        )
        assert writer._process is None
        assert "preflight" not in output.state["trainer_performance"]
        assert config.model_dump_json() == before
    finally:
        exporter.close()


@pytest.mark.parametrize(
    "invalid",
    [
        "missing rank",
        "duplicate rank",
        "stale attempt",
        "bad device",
        "wrong order",
        "bool rank",
        "missing replica",
        "duplicate replica",
        "unowned replica",
        "wrong mask",
    ],
)
def test_driver_requires_each_observation_and_never_echoes_private_values(tmp_path, invalid):
    _, candidate, identity, topology, devices = _fixture(tmp_path)
    label = "generator-0" if "replica" in invalid else "trainer"
    path = tmp_path / "host" / label / "0-99" / "run.json"
    row = json.loads(path.read_text())
    if invalid.startswith("missing"):
        path.unlink()
    elif invalid.startswith("duplicate"):
        duplicate = path.parent.with_name("0-100")
        duplicate.mkdir()
        (duplicate / "run.json").write_text(path.read_text())
    else:
        if invalid == "stale attempt":
            row["attempt"] += 1
        elif invalid == "bad device":
            row["trainer_placement"]["device_id"] = devices[7]
        elif invalid == "wrong order":
            row["trainer_placement"]["groups"]["ep"].reverse()
        elif invalid == "bool rank":
            row["trainer_placement"]["groups"]["dp"][0] = False
        elif invalid == "unowned replica":
            row["server"]["owned"] = False
        elif invalid == "wrong mask":
            topology["generator_device_ids"][0] = devices[7]
        path.write_text(json.dumps(row))
    with pytest.raises(ValueError) as error:
        verify_rl_workers(candidate, identity, topology, devices)
    assert all(key not in str(error.value) for key in ("GPU-", str(tmp_path), "private", "sensitive"))


@pytest.mark.parametrize("missing", [False, True])
def test_admitted_driver_rechecks_workers_before_update_and_keeps_identity(tmp_path, monkeypatch, missing):
    from tests.rl.test_rl_trainer import _committed, _FakeRuntime, _make_config, _train
    from titaninfra.config._execution import resolve_execution
    from titaninfra.monitoring.experiment import performance_hparams
    from titaninfra.rl import trainer
    from titaninfra.rl.runtime import monarch

    config = _make_config(tmp_path, train=_train(tmp_path, steps=1, accelerator_graph="off", enable_wandb=False))
    before = config.model_dump_json()
    report = preflight(rl=config, cluster=ClusterConfig(gpus_per_node=3))
    path = tmp_path / "private-plan.json"
    path.write_text(report.to_json())
    monkeypatch.setenv("TITANINFRA_PLAN", str(path))
    monkeypatch.setenv("NPROC_PER_NODE", "3")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "8,2,4")
    monkeypatch.setattr(monarch, "_cuda_device_count", lambda: 3)
    runtime = _FakeRuntime([_committed(1)])
    attempts = []

    def launch(config, hf_ckpt_path, *, run_identity):
        attempts.append(run_identity.paths)
        runtime.gpu_topology = _worker_files(report.require_valid(), run_identity, {0: "8", 1: "2", 2: "4"})
        if missing:
            (run_identity.paths.workers / "host/trainer/1-99/run.json").unlink()
        decision = resolve_execution(config.train, config.model, rl=config)
        bound = SimpleNamespace(training=decision, parallelism=config.model)
        runtime.trainer_performance = performance_hparams(config.model, config.train, trainer_config=bound)
        return runtime

    monkeypatch.setattr(trainer, "_default_runtime_factory", launch)
    driver = trainer.RLTrainer(config)
    if missing:
        with pytest.raises(ValueError, match="Missing trainer"):
            driver.run()
        assert not runtime.received_sample_batches
    else:
        assert driver.run().steps == 1
        assert len(runtime.received_sample_batches) == 1
    assert runtime.close_calls == 1
    assert config.model_dump_json() == before
    assert "preflight" not in runtime.initial_state
    (paths,) = attempts
    manifest = json.loads(paths.run_manifest.read_text())
    recipe = json.loads(paths.resolved_config.read_text())
    assert recipe["sha256"] == manifest["resolved_config_sha256"]
    assert "preflight" not in recipe
    assert manifest["preflight"]["requested"]["trainer_gpus"] == 2
    assert manifest["preflight"]["resolved"]["input_kind"] == "rl"
    observed = manifest["preflight"]["observed"]
    if missing:
        assert observed is None
    else:
        assert observed["verified_trainer_ranks"] == 2
        assert observed["started_generator_replicas"] == 1
