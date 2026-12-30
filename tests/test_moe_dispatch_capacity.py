"""Check routed token capacity against the pinned MoE layouts without starting workers."""

import pytest

from tests.conftest import make_test_model_config, make_test_train_config
from tests.rl.public_config_fixtures import _make_config
from titaninfra.config._pipeline import validate_pipeline_batch


def _model(sp, backend="deepep"):
    return make_test_model_config(
        name="qwen3/debugmodel_moe", cp=2, tp=4, ep=4, ep_backend=backend, enable_sequence_parallel=sp
    )


def _check_layout(spec, *, sp):
    from torchtitan.models.common.decoder_sharding import (
        dense_sequence_parallel_placement,
        residual_activation_placement,
    )

    residual = residual_activation_placement(enable_sp=sp).local_type
    routed = dense_sequence_parallel_placement().local_type
    assert spec.layers
    for layer in spec.layers:
        moe = layer.feed_forward
        assert moe.sharding_config.input_shardings["x_TD"].local_type == residual
        assert moe.router.sharding_config.input_shardings["x_TD"].local_type == routed
        assert moe.routed_experts.sharding_config.input_shardings["x_TD"].local_type == routed
        assert moe.routed_experts.token_dispatcher.num_max_tokens_per_rank == 3  # 2 * 12 / (CP 2 * TP 4)


@pytest.mark.parametrize("backend", ["deepep", "hybridep"])
@pytest.mark.parametrize("sp", [False, True])
def test_routed_experts_always_shard_tokens_across_tp(backend, sp):
    from titaninfra.engine.pretrain import build_model_spec

    model = _model(sp, backend)
    train = make_test_train_config(local_batch_size=2, seq_len=12)
    # The native dispatcher supports this CP2/TP4 shape. Grain does not yet
    # admit this loader topology, so keep the previous positive control.
    validate_pipeline_batch(model, train.model_copy(update={"data_loading": "full_preload"}))
    with pytest.raises(ValueError, match="streaming.*requires model.tp=1"):
        validate_pipeline_batch(model, train)
    _check_layout(build_model_spec(model, train), sp=sp)


def test_rl_factory_preserves_routed_tp_when_dense_sp_is_disabled(monkeypatch):
    from titaninfra.config import RLConfig, _regions
    from titaninfra.rl.services import trainer

    # The public RL recipe currently requires TP=1. Isolate its model adapter
    # and stop at the first operation after dispatcher selection.
    class ModelReady(Exception):
        pass

    def inspect_spec(model, spec, *, stage):
        assert stage == "rl"
        _check_layout(spec, sp=False)
        raise ModelReady

    monkeypatch.setattr(_regions, "apply_model_regions", inspect_spec)
    # Supply the full sampling and precision contract and an allocated CP2/TP4
    # mesh. This is an engine-level probe, not a new supported rollout layout.
    config = _make_config()
    train = config.train.model_copy(update={"local_batch_size": 2, "seq_len": 12})
    resources = config.resources.model_copy(update={"trainer_gpus": 8})
    probe = RLConfig.model_construct(**{**vars(config), "model": _model(False), "train": train, "resources": resources})
    monkeypatch.setattr(trainer, "worker_world_size", lambda: 8)
    with pytest.raises(ModelReady):
        trainer._default_engine_factory(probe, "")


@pytest.mark.parametrize("backend", ["standard", "deepep", "hybridep"])
@pytest.mark.parametrize("sp", [False, True])
def test_uneven_routed_shards_fail_before_workers_and_at_dispatcher_construction(monkeypatch, backend, sp):
    from titaninfra.engine import pretrain

    model = _model(sp, backend)
    train = make_test_train_config(seq_len=18)
    message = r"model.ep>1.*18 tokens.*model.cp \* model.tp.*2 \* 4 = 8"
    monkeypatch.setattr(pretrain, "_run_train", lambda *a, **kw: pytest.fail("worker started"))
    with pytest.raises(ValueError, match=message):
        pretrain.run_train(model, train, [])
    with pytest.raises(ValueError, match=message):
        validate_pipeline_batch(model, train.model_copy(update={"data_loading": "streaming"}))
    rollout_train = _make_config().train.model_copy(update={"seq_len": 18})
    with pytest.raises(ValueError, match=message):
        validate_pipeline_batch(model, rollout_train, stage="rl")
    with pytest.raises(ValueError, match=message):
        pretrain.build_model_spec(model, train)


def test_dense_layers_without_sp_only_require_cp_divisibility():
    model = make_test_model_config(name="qwen3/debugmodel", cp=2, tp=4, enable_sequence_parallel=False)
    # CP and TP together are outside the ordinary Grain dense profile.
    train = make_test_train_config(seq_len=18, data_loading="full_preload")
    validate_pipeline_batch(model, train)
    with pytest.raises(ValueError, match="divisible by 8"):
        validate_pipeline_batch(model.model_copy(update={"enable_sequence_parallel": True}), train)


@pytest.mark.parametrize(
    ("name", "ep", "tp", "message"),
    [
        ("inkling2_loop/debugmodel", 2, 1, "ep_backend='deepep'.*multiple of 256.*hidden_dim=64"),
        ("qwen3/debugmodel_moe", 3, 1, r"layers\.0\.feed_forward\.num_experts=64.*model.ep=3"),
        ("qwen3/debugmodel_moe", 2, 4, "model.ep=2 >= model.tp=4"),
    ],
)
def test_deepep_rejects_invalid_spec_before_output_and_workers(monkeypatch, name, ep, tp, message):
    from titaninfra.engine import pretrain
    from titaninfra.monitoring import ordinary

    model = make_test_model_config(name=name, ep=ep, tp=tp, ep_backend="deepep")
    # These invalid shapes hit Grain admission before the dispatcher can
    # validate the actual spec. Keep the pre-output launch check as well.
    train = make_test_train_config(seq_len=128, data_loading="full_preload")
    monkeypatch.setattr(pretrain, "worker_world_size", lambda: None)
    monkeypatch.setattr(ordinary, "OrdinaryRunOutput", lambda *a, **kw: pytest.fail("opened output"))
    monkeypatch.setattr(pretrain, "_run_train", lambda *a, **kw: pytest.fail("worker started"))
    with pytest.raises(ValueError, match=message):
        pretrain.run_train(model, train, [])
    with pytest.raises(ValueError, match=message):
        pretrain.build_model_spec(model, make_test_train_config(seq_len=128))


def test_unsupported_routed_branch_never_falls_back_to_standard():
    from titaninfra.engine.pretrain import _apply_moe_comm_backend, _load_model_spec

    spec = _load_model_spec("gemma4", "debugmodel", seq_len=128)
    options = dict(local_batch_size=1, seq_len=128, cp=1, tp=1, ep=2)
    assert _apply_moe_comm_backend(spec, "standard", **options) is spec
    with pytest.raises(ValueError, match="ep_backend='deepep'.*feed_forward MoE.*'standard'"):
        _apply_moe_comm_backend(spec, "deepep", **options)


def test_ep1_cannot_skip_an_explicit_dispatcher_when_binding_external_state():
    from titaninfra.config import ModelConfig

    model = make_test_model_config(name="inkling2_loop/Mini")
    restored = ModelConfig.model_construct(**{**model.model_dump(), "ep_backend": "deepep"})
    with pytest.raises(ValueError, match="ep_backend='deepep'.*ep>1.*ep=1.*standard"):
        restored.to_torchtitan_parallelism_config()


def test_deepep_detects_one_dispatcher_falling_back_to_all_to_all(monkeypatch):
    from titaninfra.engine.pretrain import build_model_spec
    from titaninfra.models import _tt_compat

    make_dispatcher = _tt_compat.make_token_dispatcher_config
    calls = 0

    def replace_second(**options):
        nonlocal calls
        calls += 1
        if calls == 2:
            options["comm_backend"] = "standard"
        return make_dispatcher(**options)

    monkeypatch.setattr(_tt_compat, "make_token_dispatcher_config", replace_second)
    model = make_test_model_config(name="qwen3/debugmodel_moe", ep=2, ep_backend="deepep")
    train = make_test_train_config(seq_len=128)
    with pytest.raises(ValueError, match=r"ep_backend='deepep'.*layers\.1\.feed_forward.*AllToAllTokenDispatcher"):
        build_model_spec(model, train)
