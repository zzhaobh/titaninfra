"""Check trainer allocations before startup, without creating process groups."""

import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.conftest import make_test_model_config, make_test_train_config
from tests.rl.public_config_fixtures import _make_config, _rl
from titaninfra.config import ColocatedGPUConfig, DisjointGPUConfig, RLConfig
from titaninfra.config._pipeline import resolve_dp_degree, validate_pipeline_batch, validate_rl_mesh
from titaninfra.engine import pretrain
from titaninfra.rl import RLTrainer
from titaninfra.utils.distributed import worker_world_size


@pytest.mark.parametrize("shard", [-1, 2])
def test_ep_borrows_dense_ranks_without_consuming_replicas_or_stages(shard):
    model = make_test_model_config(
        name="qwen3/30B-A3B", dp_replicate=2, dp_shard=shard, tp=2, cp=2, pp=2, num_pp_microbatches=2, ep=8
    )
    assert resolve_dp_degree(model, 32) == 4
    # Keep the legacy batch check here. Grain rejects combined MoE PP/TP before checking DP.
    train = make_test_train_config(data_loading="full_preload", global_batch_size=8)
    validate_pipeline_batch(model, train, world_size=32)
    with pytest.raises(ValueError, match=r"model.ep=16.*model.dp_shard \* model.cp \* model.tp \(8\)"):
        resolve_dp_degree(model.model_copy(update={"ep": 16}), 32)
    with pytest.raises(ValueError, match="WORLD_SIZE=32.*DP degree 4"):
        validate_pipeline_batch(model, train, world_size=32, dp_degree=8)


def test_unallocated_config_and_grain_token_budget_remain_independent(monkeypatch):
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    assert worker_world_size() is None
    model = make_test_model_config(name="qwen3/30B-A3B", dp_shard=8, cp=2, ep=8)
    train = make_test_train_config(global_batch_size=3)
    assert train.uses_grain
    validate_pipeline_batch(model, train)
    validate_pipeline_batch(model, train, world_size=16)
    assert resolve_dp_degree(model, 16) == 8
    with pytest.raises(ValueError, match="WORLD_SIZE=16.*DP degree 8"):
        validate_pipeline_batch(model, train, world_size=16, dp_degree=4)


@pytest.mark.parametrize(
    ("train_options", "options", "world", "error"),
    [
        ({}, {"cp": 2}, "3", "WORLD_SIZE=3.*model.cp=2"),
        ({}, {"dp_shard": 2}, "4", "WORLD_SIZE=4.*model.dp_shard=2"),
        ({}, {"dp_replicate": 2, "ep": 8}, "8", "model.ep=8.*divide"),
        ({}, {"tp": 2}, "2", "streaming.*model.tp=1"),
        ({}, {"pp": 2, "num_pp_microbatches": 2}, "8", "streaming.*model.pp=1"),
        pytest.param(
            {"data_loading": "full_preload"}, {"pp": 2, "num_pp_microbatches": 2}, "8",
            "train.global_batch_size=4.*DP", id="legacy-pp-row-divisibility",
        ),
        ({}, {}, "invalid", "WORLD_SIZE.*positive integer"),
        ({}, {}, "0", "WORLD_SIZE.*positive integer"),
    ],
)
def test_ordinary_preflight_rejects_bad_allocation_before_runtime(monkeypatch, train_options, options, world, error):
    monkeypatch.setenv("WORLD_SIZE", world)
    monkeypatch.setattr(pretrain, "check_grain_runtime", lambda: pytest.fail("initialized Grain"))
    monkeypatch.setattr(pretrain, "_run_train", lambda *a, **kw: pytest.fail("started worker"))
    model = make_test_model_config(name="qwen3/30B-A3B", **options)
    train = make_test_train_config(global_batch_size=4, **train_options)
    with pytest.raises(ValueError, match=error):
        pretrain.run_train(model, train, [])


def test_initialized_group_takes_precedence_over_launcher_env(monkeypatch):
    dist = pytest.importorskip("torch.distributed")
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 4)
    model = make_test_model_config(name="qwen3/8B", dp_shard=2)
    with pytest.raises(ValueError, match="WORLD_SIZE=4.*model.dp_shard=2"):
        pretrain.run_train(model, make_test_train_config(), [])


@pytest.mark.parametrize(("trainers", "layout"), [(9, {"cp": 2}), (4, {"dp_shard": 2}), (4, {"dp_replicate": 3})])
def test_rl_bad_allocation_rejected_on_edit_reload_and_launch(monkeypatch, trainers, layout):
    from titaninfra.rl.runtime import monarch

    recipe = _rl(trainers=trainers)
    error = "resources.trainer_gpus.*model.dp_shard"
    with pytest.raises(ValueError, match=error):
        recipe.model_copy(update={"model": layout})
    archived = recipe.model_dump(mode="json")
    archived["model"].update(layout)
    for reader in (RLConfig.from_manifest, RLConfig.model_validate):
        with pytest.raises(ValueError, match=error):
            reader(archived)
    monkeypatch.setattr(RLTrainer, "_run_with_output", lambda *_: pytest.fail("created output"))
    monkeypatch.setattr(monarch, "_LoopThread", lambda: pytest.fail("started runtime"))
    driver = RLTrainer(recipe)
    for key, value in layout.items():
        setattr(recipe.model, key, value)
    with pytest.raises(ValueError, match=error):
        driver.run()
    with pytest.raises(ValueError, match=error):
        monarch.MonarchRuntime(recipe)


def test_rl_driver_ignores_its_own_world_and_rechecks_edited_resources(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "1")
    recipe = _rl(trainers=4).model_copy(update={"model": {"dp_shard": 4}})
    monkeypatch.setattr(RLTrainer, "_run_with_output", lambda *_: "ready")
    driver = RLTrainer(recipe, runtime_factory=Mock())
    assert driver.run() == "ready"
    # Resources are immutable. A replacement allocation must be checked
    # independently without changing the existing driver's recipe.
    with pytest.raises(ValueError, match="resources.trainer_gpus=2.*model.dp_shard=4"):
        recipe.model_copy(update={"resources": {"trainer_gpus": 2}})
    assert recipe.resources.trainer_gpus == 4
    # ModelConfig is shared and editable. Recheck it on the same driver's next invocation.
    recipe.model.dp_shard = 2
    with pytest.raises(ValueError, match="resources.trainer_gpus=4.*model.dp_shard=2"):
        driver.run()


def test_trainer_worker_checks_allocation_before_factory_and_after_engine_init(monkeypatch, tmp_path):
    from titaninfra.rl.services.trainer import RLTrainerService, _default_engine_factory

    monkeypatch.setenv("WORLD_SIZE", "2")
    engine = SimpleNamespace(initialize=Mock(), parallelism_context=SimpleNamespace(world_size=2))
    factory = Mock(return_value=engine)
    config = _rl(trainers=4)
    error = "WORLD_SIZE=2.*resources.trainer_gpus=4"
    with pytest.raises(ValueError, match=error):
        _default_engine_factory(config, str(tmp_path))
    with pytest.raises(ValueError, match=error):
        asyncio.run(RLTrainerService(config, str(tmp_path), engine_factory=factory).initialize())
    factory.assert_not_called()
    monkeypatch.setenv("WORLD_SIZE", "4")
    with pytest.raises(ValueError, match=error):
        asyncio.run(RLTrainerService(config, str(tmp_path), engine_factory=factory).initialize())
    engine.initialize.assert_called_once()


@pytest.mark.parametrize(
    ("resources", "replicas", "ep", "shard", "expert_shard"),
    [
        (ColocatedGPUConfig(gpus=8), 1, 8, 8, 1),
        (ColocatedGPUConfig(gpus=8), 2, 4, 4, 1),
        (ColocatedGPUConfig(gpus=8, trainer_gpus=4), 1, 4, 4, 1),
        (DisjointGPUConfig(trainer_gpus=4, generator_gpus=4), 1, 2, 4, 2),
        (DisjointGPUConfig(trainer_gpus=2, generator_gpus=6), 1, 2, 2, 1),
        (DisjointGPUConfig(trainer_gpus=6, generator_gpus=2), 1, 2, 6, 3),
    ],
)
def test_training_mesh_depends_only_on_trainer_prefix(monkeypatch, resources, replicas, ep, shard, expert_shard):
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7,6,5,4,3,2,1,0")
    config = _make_config(resources=resources).model_copy(update={"model": {"dp_replicate": replicas, "ep": ep}})
    expected = dict(
        dp=replicas * shard, dp_shard=shard, dp_replicate=replicas, cp=1, tp=1, pp=1, ep=ep, edp_shard=expert_shard
    )
    assert validate_rl_mesh(config) == expected
    restored = RLConfig.model_validate_json(config.model_dump_json())
    assert validate_rl_mesh(restored, worker_world_size=resources.trainer_gpus) == expected


def test_ep_cannot_span_replicas_or_split_a_routed_expert():
    config = _make_config(resources=ColocatedGPUConfig(gpus=8))
    with pytest.raises(ValueError, match=r"model.ep=8.*divide.*\(4\)"):
        config.model_copy(update={"model": {"dp_replicate": 2, "ep": 8}})
    with pytest.raises(ValueError, match="model.ep=6.*64 experts"):
        config.model_copy(update={"resources": {"gpus": 6}, "model": {"ep": 6}})


def test_default_launch_checks_visible_allocation_before_creating_output(monkeypatch):
    from titaninfra.rl.runtime import monarch

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,6")
    monkeypatch.setattr(monarch, "_cuda_device_count", lambda: 2)
    monkeypatch.setattr(RLTrainer, "_run_with_output", lambda *_: pytest.fail("created output"))
    with pytest.raises(ValueError, match="resources.device_ids.*2 GPUs"):
        RLTrainer(_rl(trainers=2)).run()


def test_worker_rejects_different_physical_order_before_initializing(monkeypatch, tmp_path):
    from titaninfra.rl.services.trainer import RLTrainerService

    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,5")
    factory = Mock()
    service = RLTrainerService(_rl(trainers=2), str(tmp_path), trainer_device_ids=("5", "2"), engine_factory=factory)
    with pytest.raises(ValueError, match="CUDA_VISIBLE_DEVICES.*trainer_device_ids"):
        asyncio.run(service.initialize())
    factory.assert_not_called()


def test_worker_checks_ordinal_and_actual_expert_mesh(monkeypatch):
    import torch

    from titaninfra.rl.services.trainer import _trainer_device_rank, _verify_trainer_placement

    config = _make_config().model_copy(update={"model": {"ep": 2}})
    ids = ("5", "2")
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", ",".join(ids))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    rank = _trainer_device_rank(config, ids)
    sizes = validate_rl_mesh(config)

    def view(members):
        return SimpleNamespace(
            mesh=SimpleNamespace(tolist=lambda: members), get_coordinate=lambda: [members.index(rank)]
        )

    groups = {k: [0, 1] if v == 2 else [rank] for k, v in sizes.items()}
    groups["loss"] = [0, 1]
    views = {k: view(v) for k, v in groups.items()}
    context = SimpleNamespace(world_size=2, _single_axis_meshes=views)
    receipt = _verify_trainer_placement(config, context, ids, rank)
    assert receipt == dict(rank=1, device_id="2", trainer_device_ids=list(ids), groups=groups, **sizes)
    views["edp_shard"] = view([0, 1])
    with pytest.raises(ValueError, match="edp_shard=2.*edp_shard=1"):
        _verify_trainer_placement(config, context, ids, rank)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    with pytest.raises(ValueError, match="current_device=0.*LOCAL_RANK=1"):
        _verify_trainer_placement(config, context, ids, rank)
    monkeypatch.setenv("RANK", "0")
    with pytest.raises(ValueError, match="RANK must equal LOCAL_RANK"):
        _trainer_device_rank(config, ids)
