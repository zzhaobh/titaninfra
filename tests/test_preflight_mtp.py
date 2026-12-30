"""Recipe admission and physical MTP layouts against the production meta models."""

from math import prod

import pytest

from tests.conftest import make_test_model_config, make_test_train_config
from tests.rl.public_config_fixtures import _algorithm, _generator, _make_config, _train
from titaninfra.config import ClusterConfig, MTPConfig, preflight
from titaninfra.planning.layouts import verify_parameter_layouts


def _ordinary(name, **changes):
    return dict(
        model=make_test_model_config(name=name, **changes),
        train=make_test_train_config(data_loading="full_preload", mtp=MTPConfig()),
    )


def _policy(name, *, enabled=True):
    model = make_test_model_config(name=name)
    return _make_config(
        model=model,
        train=_train(freeze_params=["vision_encoder"] if model.family == "qwen3_5" else None),
        renderer={"family": model.family},
        generator=_generator(stop_token_ids=()),
        algorithm=_algorithm(expert_replay={"enabled": False}),
        mtp=MTPConfig() if enabled else None,
    )


def _layouts(report):
    return {name: layout for layout in report.layouts for name in layout.names}


@pytest.mark.parametrize("enabled", [False, True])
def test_effective_layer_visits_do_not_select_the_mtp_objective(enabled):
    from dataclasses import replace

    from titaninfra.planning._mtp import training_inventory
    from titaninfra.planning.shapes import inspect_shapes

    rl = _policy("qwen3_5/debugmodel", enabled=enabled)
    report = inspect_shapes(rl.model, rl=rl, dp_shard=2, layouts=False)
    # Simulate extra loop visits without MTP, and a trunk-only count with MTP.
    report = replace(report, effective_layers=report.num_layers * (1 if enabled else 2))
    inventory, depth = training_inventory(rl.model, rl.train, rl, report)
    assert depth == int(enabled)
    assert any(name.startswith("mtp_layers.") for name in inventory) is enabled


def test_grain_worker_binds_a_renamed_routed_predictor_and_checks_actual_depth():
    from dataclasses import replace

    from titaninfra.engine.grain import _verify_builtin_mtp
    from titaninfra.models import deepseek_v4

    model = make_test_model_config(name="fixture/renamed")
    train = make_test_train_config(mtp=MTPConfig())
    spec = deepseek_v4.enable_mtp(deepseek_v4.model_registry("debugmodel"))
    _verify_builtin_mtp(model, train, spec)
    with pytest.raises(ValueError, match="Expected 2 prediction layers"):
        _verify_builtin_mtp(model, train, replace(spec, num_nextn_predict_layers=2))


@pytest.mark.parametrize(
    "name",
    [
        "deepseek_v3/debugmodel",
        "deepseek_v4/debugmodel-p3",
        "qwen3_5/debugmodel",
        "qwen3_5/debugmodel_moe",
    ],
)
def test_training_plan_checks_real_predictor_inventory_and_rejects_a_missing_weight(name):
    import torch

    from titaninfra.engine.pretrain import build_model_spec

    recipe = _ordinary(name)
    cluster = ClusterConfig(gpus_per_node=1)
    candidate = preflight(cluster=cluster, analyze_shapes=True, **recipe).require_valid()
    report = candidate.shapes
    with torch.device("meta"):
        model = build_model_spec(recipe["model"], recipe["train"]).build()
    inventory = _layouts(report)
    assert report.num_layers == len(model.layers)
    assert report.effective_layers == len(model.layers) + len(model.mtp_layers)
    assert report.global_parameters == sum(p.numel() for p in model.parameters()) == sum(report.local_parameters)
    receipt = verify_parameter_layouts(report, candidate.mesh, [model], rank=0)
    assert receipt["parameters"] == len(inventory)
    prefix = "mtp." if name.startswith("deepseek_v4") else "mtp_layers."
    head = sum(prod(row.shape) for key, row in inventory.items() if key.startswith(prefix))
    assert head > 0
    floor = candidate.costs.ranks[0].weight_lower_bound_bytes
    assert floor == report.global_parameters * 4
    # A trunk-only estimate would incorrectly admit this device.
    limited = ClusterConfig(gpus_per_node=1, gpu_memory_gb=(floor - head) / 1e9)
    with pytest.raises(ValueError, match="needs at least"):
        preflight(cluster=limited, analyze_shapes=True, **recipe).require_valid()
    del model.mtp_layers[0].mtp_norm.weight
    with pytest.raises(ValueError, match="mtp_norm"):
        verify_parameter_layouts(report, candidate.mesh, [model], rank=0)


@pytest.mark.parametrize(
    "name",
    [
        "deepseek_v3/debugmodel",
        "deepseek_v4/debugmodel",
        "qwen3_5/debugmodel_moe",
        "qwen3_5/0.8B",
    ],
)
def test_rl_trainer_includes_the_predictor_and_excludes_it_from_publication(name):
    cluster = ClusterConfig(gpus_per_node=3)
    rl = _policy(name)
    assert rl.train.mtp is None and rl.mtp is not None
    candidate = preflight(cluster=cluster, rl=rl, analyze_shapes=True).require_valid()
    report = candidate.shapes
    inventory = _layouts(report)
    head = sum(prod(row.shape) for key, row in inventory.items() if key.startswith(("mtp.", "mtp_layers.")))
    assert head > 0 and report.effective_layers == report.num_layers + 1
    trainer = [r for r in candidate.costs.ranks if r.trainer_rank is not None]
    assert sum(r.weight_lower_bound_bytes for r in trainer) == report.global_parameters * 4
    trainable = report.global_parameters - report.global_vision_parameters
    assert sum(r.phases[0].gradients_bytes for r in trainer) == trainable * 4
    assert sum(r.phases[0].optimizer_bytes for r in trainer) == trainable * 8
    generator = next(r for r in candidate.costs.ranks if r.generator_replica is not None)
    assert generator.publication_payload_bytes == (trainable - head) * 2
    rollout = next(p for p in generator.phases if p.phase == "rollout")
    assert rollout.generator_weights_bytes == (report.global_parameters - head) * 2
    if name.endswith("0.8B"):
        disabled = preflight(cluster=cluster, rl=_policy(name, enabled=False), analyze_shapes=True).require_valid()
        assert disabled.shapes.aliases == report.aliases == (("lm_head.weight", "tok_embeddings.weight"),)
        assert "lm_head.weight" not in inventory
        assert disabled.shapes.global_parameters == report.global_parameters - head
        assert disabled.costs.ranks[-1].publication_payload_bytes == generator.publication_payload_bytes


@pytest.mark.parametrize("shards", [4, 16])
def test_prediction_expert_uses_the_same_ep_then_edp_mapping_as_the_trunk(shards):
    recipe = _ordinary("deepseek_v3/debugmodel", ep=2)
    plan = preflight(cluster=ClusterConfig(gpus_per_node=shards), analyze_shapes=True, **recipe)
    report = plan.require_valid().shapes
    inventory = _layouts(report)
    assert report.experts_per_rank == 4
    for projection in ("w13", "w2"):
        suffix = f"feed_forward.routed_experts.{projection}.weight"
        main = inventory[f"layers.5.{suffix}"]
        future = inventory[f"mtp_layers.0.{suffix}"]
        assert future.first_axis == main.first_axis and future.matrix_rows == main.matrix_rows
        assert bool(future.matrix_rows) is (shards > 8)
    assert report.global_parameters == sum(report.local_parameters)


def test_geometry_checks_expert_counts_without_materializing_weights():
    model = _ordinary("deepseek_v4/Pro", ep=5)
    with pytest.raises(ValueError, match="num_experts=384"):
        preflight(cluster=ClusterConfig(gpus_per_node=5), **model).require_valid()
    small = preflight(cluster=ClusterConfig(gpus_per_node=1), **_ordinary("qwen3_5/4B")).require_valid()
    assert small.shapes.tied_embeddings and not small.shapes.layouts
    assert small.shapes.effective_layers == 33


def test_v4_costs_use_all_configured_depths_and_hyper_connection_streams(monkeypatch):
    from dataclasses import replace

    from titaninfra.models import deepseek_v4

    spec = replace(deepseek_v4.model_registry("debugmodel"), num_nextn_predict_layers=2)
    monkeypatch.setattr(deepseek_v4, "model_registry", lambda flavor, **kwargs: spec)
    recipe = _ordinary("deepseek_v4/debugmodel")
    candidate = preflight(cluster=ClusterConfig(gpus_per_node=1), analyze_shapes=True, **recipe).require_valid()
    assert candidate.shapes.effective_layers == len(spec.layers) + 2
    inventory = _layouts(candidate.shapes)
    assert "mtp.1.h_proj.weight" in inventory
    hidden_bytes = recipe["train"].seq_len * spec.dim * 2
    assert candidate.costs.ranks[0].phases[0].activations_bytes == hidden_bytes * (
        candidate.shapes.effective_layers * spec.hc_mult + 2
    )
