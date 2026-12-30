"""V4 Grain selects a hybrid recipe only after the decoder proves its matrix ownership."""

from types import SimpleNamespace as NS

import pytest
import torch

from tests.conftest import make_test_model_config, make_test_train_config
from titaninfra.checkpointing import grain
from titaninfra.config import StreamConfig, TrainConfig
from titaninfra.config._dist_muon import resolve_dist_muon
from titaninfra.config._grain import validate_grain_decoder
from titaninfra.config._optimizer_manifest import MATRIX_DIST_MUON_KEY, V4_DIST_MUON_KEY, matrix_dist_muon_recipe
from titaninfra.engine._pretrain_helpers import _build_optimizer_config
from titaninfra.models.deepseek_v4.config_registry import model_registry
from titaninfra.monitoring.ordinary import _train_manifest
from titaninfra.optimizers._dist_muon_v4 import V4DistMuonContainer, build_v4_plan, validate_v4_spec
from titaninfra.planning.recovery import _source_dp
from titaninfra.planning.resolution import _rates


def _train(**settings):
    return make_test_train_config(
        optimizer={"name": "DistMuon", **settings},
        steps=3,
        global_batch_size=2,
        scheduler={"warmup_steps": 0},
        grain_end_policy="infinite",
    )


def _model(flavor="torchtitan_debugmodel", **updates):
    return make_test_model_config(
        name=f"deepseek_v4/{flavor}", attn_mask_type="block_causal", ep_backend="standard", **updates
    )


def _recipe(model, train):
    return matrix_dist_muon_recipe(train, resolve_dist_muon(train, model, dp_shard=2), model)


@pytest.mark.parametrize("flavor", ["Flash", "Pro", "deepseek_v4_flash", "deepseek_v4_pro", "torchtitan_debugmodel"])
def test_v4_grain_static_factory_and_bound_projection_axes(flavor):
    model, train = _model(flavor), _train()
    assert validate_grain_decoder(model, train, world_size=2) == "v4_hybrid"
    validate_v4_spec(model, model_registry(flavor))
    recipe = _recipe(model, train)["muon"]
    assert recipe["muon_min_ndim_size"] == 1
    assert recipe["muon_scale_factor"] == 0.18 and recipe["muon_ns_steps"] == 10
    assert recipe["muon_lr"] == train.optimizer.lr
    rates = _rates(train, (), value_head_multiplier=None, dist_muon=resolve_dist_muon(train, model))
    assert next(r.initial_lr.resolved for r in rates if r.optimizer_type == "DistMuon") == recipe["muon_lr"]
    assert recipe["muon_weight_decay"] == train.optimizer.weight_decay
    assert recipe["muon_include_router"] and recipe["muon_gather_mode"]
    assert not train.optimizer.has_matrix_threshold


def test_real_builder_checks_released_meta_ownership_and_preserves_explicit_group_rates():
    model, train = _model(), _train(muon_lr=0.015, muon_weight_decay=0.03)
    stream = StreamConfig(local="text.jsonl", tokenizer_name="deepseek_v4", data_type="text", proportion=1.0)
    spec = model_registry(model.flavor)
    config = _build_optimizer_config(train, [], model, spec, streams=[stream])
    assert isinstance(config, V4DistMuonContainer.Config)
    assert (config.muon_min_ndim_size, config.muon_scale_factor, config.muon_ns_steps) == (1, 0.18, 10)
    assert (config.muon_lr, config.muon_weight_decay) == (0.015, 0.03)
    assert (config.adamw.lr, config.adamw.weight_decay) == (train.optimizer.lr, train.optimizer.weight_decay)
    with torch.device("meta"):
        assert config.matrix_signature == build_v4_plan(spec.build()).signature()
    spec.layers[0].attention.n_groups *= 2
    with pytest.raises(ValueError, match="layout changed"):
        _build_optimizer_config(train, [], model, spec, streams=[stream])
    with pytest.raises(ValueError, match="released"):
        _build_optimizer_config(train, [], model, model_registry("debugmodel"), streams=[stream])


def test_v4_archive_records_the_bound_optimizer_and_preserves_explicit_rates():
    model, train = _model(), _train(muon_lr=0.015, muon_weight_decay=0.03)
    explicit = _train(muon_min_ndim_size=1, muon_lr=0.015, muon_weight_decay=0.03)
    data = _train_manifest(model, train)
    assert data == explicit.model_dump(mode="json")
    assert not train.optimizer.has_matrix_threshold
    for wire in (data, explicit.model_dump(mode="json", exclude_defaults=True)):
        restored = TrainConfig.from_manifest(wire)
        assert _recipe(model, restored) == _recipe(model, train) == _recipe(model, explicit)
        del wire["optimizer"]["muon_min_ndim_size"]
        with pytest.raises(ValueError, match="matrix selection"):
            TrainConfig.from_manifest(wire)
    # A full unpaired dump materializes the named-matrix defaults. Never
    # silently treat these explicit values as the hybrid settings on reload.
    with pytest.raises(ValueError, match="muon_min_ndim_size=1"):
        resolve_dist_muon(TrainConfig.from_manifest(train.model_dump(mode="json")), model)


def test_infinite_does_not_select_the_optimizer_or_override_a_saved_layout():
    model, train = _model(), _train()
    k3 = make_test_model_config(
        name="kimi_k3/debugmodel", dp_shard=2, attn_backend="varlen", attn_mask_type="block_causal"
    )
    assert resolve_dist_muon(train, k3).layout == "mla_kda"
    assert _train_manifest(k3, train) == train.model_dump(mode="json")
    assert "muon_min_ndim_size" not in _recipe(k3, train)["muon"]
    assert not train.optimizer.has_matrix_threshold
    with pytest.raises(ValueError, match="MLA/KDA"):
        validate_grain_decoder(k3, train, world_size=2)
    with pytest.raises(ValueError, match="incompatible"):
        resolve_dist_muon(train, model, saved_matrix_layout="mla_kda")
    with pytest.raises(ValueError, match="incompatible"):
        resolve_dist_muon(train, k3, saved_matrix_layout="v4_hybrid")
    with pytest.raises(ValueError, match="named matrices|V4"):
        resolve_dist_muon(_train(muon_min_ndim_size=1), k3)
    with pytest.raises(ValueError, match="explicit full-matrix settings"):
        resolve_dist_muon(train, make_test_model_config(name="qwen3/0.6B"))
    with pytest.raises(ValueError, match="V4"):
        resolve_dist_muon(_train(muon_min_ndim_size=1), make_test_model_config(name="qwen3/0.6B"))
    for flavor in ("debugmodel", "debugmodel-p3", "16B", "16B-csa"):
        with pytest.raises(ValueError, match="DistMuon"):
            resolve_dist_muon(train, _model(flavor))
    with pytest.raises(ValueError, match="DP2"):
        resolve_dist_muon(train, model, dp_shard=1)
    preload = make_test_train_config(data_loading="full_preload", optimizer={"name": "DistMuon", "muon_ns_steps": 10})
    assert resolve_dist_muon(preload, k3).layout == "mla_kda"
    with pytest.raises(ValueError, match="V4 hybrid"):
        resolve_dist_muon(preload, model)
    with pytest.raises(ValueError, match="exact infinite"):
        validate_grain_decoder(model, train.model_copy(update={"grain_end_policy": "strict"}), world_size=2)


@pytest.mark.parametrize(
    "change",
    [
        {"muon_ns_steps": 5},
        {"muon_scale_factor": 0.2},
        {"muon_nesterov": False},
        {"dist_muon_compile_ns": True},
        {"dist_muon_ns_backend": "torchtitan"},
        {"max_nccl_ctas_for_comms": 8},
    ],
)
def test_v4_conflicts_fail_before_training(change):
    with pytest.raises(ValueError, match="V4 hybrid"):
        resolve_dist_muon(_train(**change), _model())


@pytest.mark.parametrize("ep", [1, 2])
def test_v4_restore_checks_live_groups_saved_schedule_mesh_and_exclusive_marker(ep):
    model, train = _model(ep=ep), _train()
    recipe = _recipe(model, train)
    sha = "8" * 64
    container = NS(dist_muon_layout="v4_hybrid", _checkpoint_key=V4_DIST_MUON_KEY, _checkpoint_digest=sha)
    parallel = NS(data_parallel_shard_degree=2, data_parallel_replicate_degree=1, expert_parallel_degree=ep)
    trainer = NS(engine=NS(optim=NS(optimizers=container)), config=NS(parallelism=parallel))
    loader = NS(dp_size=2)
    schedule = grain._dist_muon_schedule(trainer, loader, train, model_config=model)
    assert schedule["matrix_dist_muon"] == recipe
    info = {"dp": 2, "source_mesh": {"dp_replicate": 1, "dp_shard": 2, "ep": ep}, "schedule": schedule}
    assert _source_dp(info, model, train, 2, []) == 2
    selection = grain.Selection(info=info, optimizer_digest=sha)
    assert grain._dist_muon_schedule(trainer, loader, train, model_config=model, selection=selection) == schedule
    assert grain._flex_digest({V4_DIST_MUON_KEY: sha}, schedule) == sha
    for keys in ((MATRIX_DIST_MUON_KEY,), (MATRIX_DIST_MUON_KEY, V4_DIST_MUON_KEY), ()):
        with pytest.raises(ValueError):
            grain._flex_digest(dict.fromkeys(keys, sha), schedule)
    for mutation in (
        {"layout": "matrix"},
        {"muon": recipe["muon"] | {"muon_min_ndim_size": 4096}},
        {"ns_schedule": "quintic"},
        {"momentum_rule": "ema"},
        {"hash_routes": recipe["hash_routes"] | {"layers": 1}},
    ):
        changed = info | {"schedule": schedule | {"matrix_dist_muon": recipe | mutation}}
        with pytest.raises(ValueError, match="matrix_dist_muon"):
            _source_dp(changed, model, train, 2, [])
        with pytest.raises(ValueError):
            grain._validate_source_mesh(changed)
    container._checkpoint_digest = "b" * 64
    with pytest.raises(ValueError, match="groups"):
        grain._dist_muon_schedule(trainer, loader, train, model_config=model, selection=selection)


def test_v4_hash_buffers_require_declared_owners_integer_values_and_complete_rows():
    model, train = _model(), _train()
    schedule = {"matrix_dist_muon": _recipe(model, train)}
    with torch.device("meta"):
        module = model_registry(model.flavor).build()
    expected = {f"layers.{i}.feed_forward.router.tid2eid": (None, (2048, 3), torch.int64) for i in range(2)}
    for i in range(2):
        module.layers[str(i)].feed_forward.router.tid2eid = torch.arange(3).expand(2048, 3).clone()
    assert grain._v4_hash_buffers([module], schedule, check_values=True) == expected
    router = module.layers["0"].feed_forward.router
    router.tid2eid[0, 0] = 1
    with pytest.raises(ValueError, match="Repeated expert"):
        grain._v4_hash_buffers(module, schedule, check_values=True)
    router.tid2eid[0, 0] = 4
    with pytest.raises(ValueError, match="out of range"):
        grain._v4_hash_buffers(module, schedule, check_values=True)
    router.tid2eid = router.tid2eid.float()
    with pytest.raises(ValueError):
        grain._v4_hash_buffers(module, schedule)
    del router.tid2eid
    with pytest.raises(ValueError):
        grain._v4_hash_buffers(module, schedule)
