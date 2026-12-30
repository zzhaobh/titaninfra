"""Check graph and preprocessing decisions before allocating training devices."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from tests.conftest import make_test_model_config, make_test_train_config
from tests.rl.public_config_fixtures import (
    _algorithm,
    _dense,
    _gae_ppo_algorithm,
    _make_config,
    _message_environment,
    _resources,
    _rl,
    _train,
)
from titaninfra.config import RLConfig, StreamConfig
from titaninfra.config._execution import resolve_execution
from titaninfra.rl import RLTrainer


def _decision(config):
    return resolve_execution(config.train, config.model, rl=config, graphs_supported=True)


def _text_stream():
    return StreamConfig(local="train", tokenizer_name="qwen3", pack_strategy="hard_truncate")


@pytest.mark.parametrize(
    ("requested", "mode", "disabled", "per_group"),
    [
        ("auto", "all_groups", False, False),
        ("off", "off", True, False),
        ("all_groups", "all_groups", False, False),
        ("per_group", "per_group", False, True),
    ],
)
def test_grain_training_flags(requested, mode, disabled, per_group):
    train = make_test_train_config(steps=4, grain_end_policy="infinite", accelerator_graph=requested)
    result = resolve_execution(train, _dense(), streams=[_text_stream()], graphs_supported=True)
    assert result.mode == mode
    assert result.disable_accelerator_graphs is disabled
    assert result.accelerator_graph_per_microbatch_group is per_group
    assert result.preprocess_microbatch_groups_lazily is False
    assert result.reason


@pytest.mark.parametrize("proportion", [None, 0.5])
def test_graph_needs_complete_rows_on_every_infinite_text_stream(proportion):
    streams = [_text_stream().model_copy(update={"stream_id": sid, "proportion": proportion}) for sid in ("a", "b")]
    train = make_test_train_config(steps=4, grain_end_policy="infinite", grain_budget_policy="exact")
    assert resolve_execution(train, _dense(), streams=streams, graphs_supported=True).mode == "all_groups"

    streams[1] = streams[1].model_copy(update={"pack_strategy": "full_sample"})
    result = resolve_execution(train, _dense(), streams=streams, graphs_supported=True)
    assert result.disable_accelerator_graphs and "hard_truncate" in result.reason
    explicit = train.model_copy(update={"accelerator_graph": "all_groups"})
    with pytest.raises(ValueError, match="hard_truncate"):
        resolve_execution(explicit, _dense(), streams=streams, graphs_supported=True)


@pytest.mark.parametrize("mode", ["per_group", "all_groups"])
def test_dynamic_grain_and_lazy_preprocessing_require_eager_execution(mode):
    grain = make_test_train_config(steps=2)
    assert grain.accelerator_graph == "auto"
    assert "train.data_loading" in resolve_execution(grain).reason
    with pytest.raises(ValidationError, match="train.accelerator_graph.*train.data_loading.*'off'"):
        grain.accelerator_graph = mode
    assert grain.accelerator_graph == "auto"
    loop = make_test_train_config(steps=2, grain_end_policy="infinite")
    explicit = loop.model_copy(update={"accelerator_graph": mode})
    for train in (grain, loop):
        train.preprocess_microbatch_groups_lazily = True
        result = resolve_execution(train, _dense(), graphs_supported=True)
        assert result.disable_accelerator_graphs and result.preprocess_microbatch_groups_lazily
        assert "train.preprocess_microbatch_groups_lazily" in result.reason
        with pytest.raises(ValidationError, match="train.accelerator_graph.*train.preprocess_microbatch_groups_lazily"):
            train.model_copy(update={"accelerator_graph": mode})
    with pytest.raises(ValidationError, match="train.accelerator_graph.*train.preprocess_microbatch_groups_lazily"):
        explicit.preprocess_microbatch_groups_lazily = True
    assert explicit.preprocess_microbatch_groups_lazily is False


@pytest.mark.parametrize("mode", ["per_group", "all_groups"])
def test_grain_loop_capture_without_streams_requires_an_explicit_supported_pair(mode):
    train = make_test_train_config(steps=4, grain_end_policy="infinite")
    model = make_test_model_config(name="qwen3/0.6B", attn_mask_type="block_causal")
    assert resolve_execution(train, model, graphs_supported=True).mode == "off"
    train = train.model_copy(update={"accelerator_graph": mode})
    assert resolve_execution(train, model, graphs_supported=True).mode == mode
    with pytest.raises(ValueError, match="device"):
        resolve_execution(train, model, graphs_supported=False)
    deferred = model.model_copy(update={"fsdp_defer_gradient_reduction": True})
    if mode == "per_group":
        with pytest.raises(ValueError, match="fsdp_defer_gradient_reduction"):
            resolve_execution(train, deferred)
    else:
        assert resolve_execution(train, deferred).mode == mode
    for update, cause in (
        ({"attn_mask_type": "causal"}, "block_causal"),
        ({"attn_backend": "varlen"}, "flex"),
        ({"name": "qwen3/30B-A3B"}, "dense"),
        ({"tp": 2}, "TP"),
        ({"cpu_offload": True}, "offload"),
    ):
        with pytest.raises(ValueError, match=cause):
            resolve_execution(train, model.model_copy(update=update))


@pytest.mark.parametrize(
    ("options", "cause"),
    [
        ({"optimizer": {"name": "MuonAdamW"}}, "AdamW"),
        ({"val_streams": [{"local": "eval", "tokenizer_name": "qwen3"}]}, "val_streams"),
        ({"logging": {"diagnostics": {"moe_health": {"enabled": True}}}}, "probes"),
        ({"logging": {"diagnostics": {"block_metrics": {"enabled": True}}}}, "probes"),
        ({"preprocess_microbatch_groups_lazily": True}, "lazily"),
        ({"grain_trim_alignment": 128}, "trim_alignment"),
    ],
)
@pytest.mark.parametrize("mode", ["all_groups", "per_group"])
def test_grain_capture_rejects_incompatible_training_before_device_setup(options, cause, mode):
    with pytest.raises(ValidationError, match=f"accelerator_graph.*{cause}"):
        make_test_train_config(steps=4, grain_end_policy="infinite", accelerator_graph=mode, **options)


@pytest.mark.parametrize("invalid", [1, "true", None])
def test_execution_fields_reject_coercions(invalid):
    with pytest.raises(ValidationError, match="preprocess_microbatch_groups_lazily"):
        _train(preprocess_microbatch_groups_lazily=invalid)
    with pytest.raises(ValidationError, match="accelerator_graph"):
        _train(accelerator_graph=invalid)


@pytest.mark.parametrize(
    ("model_updates", "probe", "cause"),
    [
        ({"ep": 2}, {}, "model.ep"),
        ({}, {"model_spec": SimpleNamespace(multimodal_encoder_fqns=("vision_encoder",))}, "multimodal_encoder_fqns"),
        (
            {},
            {"model_spec": SimpleNamespace(_owner=SimpleNamespace(multimodal_encoder_fqns=("vision_encoder",)))},
            "multimodal_encoder_fqns",
        ),
        ({}, {"graphs_supported": False}, "device"),
    ],
)
def test_runtime_constraints_disable_auto_and_reject_forced_capture(model_updates, probe, cause):
    if "ep" in model_updates:
        # Grain rejects MoE before the generic EP dispatch guard.
        model = make_test_model_config(name="deepseek_v3/16B", **model_updates)
        train = make_test_train_config(data_loading="full_preload")
    else:
        model = _dense()
        train = make_test_train_config(steps=4, grain_end_policy="infinite")
    result = resolve_execution(train, model, **probe)
    assert result.mode == "off" and cause in result.reason
    for mode in ("all_groups", "per_group"):
        with pytest.raises(ValueError, match=f"train.accelerator_graph.*{cause}.*'off'"):
            resolve_execution(train.model_copy(update={"accelerator_graph": mode}), model, **probe)


@pytest.mark.parametrize("mode", ["all_groups", "per_group"])
def test_kimi_vl_graphs_rejected_for_text_rl_without_replay_before_output(monkeypatch, mode):
    recipe = _make_config(
        algorithm=_algorithm(expert_replay={"enabled": False}),
        resources=_resources(trainer_gpus=4),
    )
    assert recipe.model.name == "kimi_k2_7/Kimi-VL-A3B" and not recipe.generator.image_inputs
    assert "multimodal_encoder_fqns" in _decision(recipe).reason
    message = "train.accelerator_graph.*model.name.*multimodal_encoder_fqns.*'off'"
    with pytest.raises(ValidationError, match=message):
        recipe.model_copy(update={"train": {"accelerator_graph": mode}})
    monkeypatch.setattr(RLTrainer, "_run_with_output", lambda self: pytest.fail("unexpected output creation"))
    recipe.train.accelerator_graph = mode
    with pytest.raises(ValidationError, match=message):
        RLTrainer(recipe).run()


@pytest.mark.parametrize(
    ("section", "key", "value", "message"),
    [
        ("model", "pp", 2, r"RL weight publication requires model\.pp=1"),
        ("train", "use_torchtitan_npu", True, r"train\.use_torchtitan_npu=False"),
        ("train", "torchtitan_overrides", ["pkg.apply"], r"train\.torchtitan_overrides="),
        ("train", "chunked_loss", True, r"train\.chunked_loss=False.*algorithm\.num_loss_chunks"),
    ],
)
def test_launch_rechecks_nested_edits_before_creating_output_or_workers(
    monkeypatch, section, key, value, message
):
    recipe = _rl(train=_train(accelerator_graph="off"))
    factory = Mock(side_effect=AssertionError("unexpected worker startup"))
    output = Mock(side_effect=AssertionError("unexpected output creation"))
    monkeypatch.setattr(RLTrainer, "_run_with_output", output)
    trainer = RLTrainer(recipe, runtime_factory=factory)
    setattr(getattr(recipe, section), key, value)
    before = recipe.model_dump_json()
    with pytest.raises(ValidationError, match=message):
        trainer.run()
    factory.assert_not_called()
    output.assert_not_called()
    assert recipe.model_dump_json() == before


@pytest.mark.parametrize("loading", ["streaming", "full_preload"])
def test_rl_launch_rejects_unvalidated_loader_before_output_or_workers(monkeypatch, loading):
    # Exercise launch-time validation even if the recipe bypassed normal construction.
    recipe = RLConfig.model_construct(**{**vars(_rl()), "train": _train(data_loading=loading)})
    factory = Mock(side_effect=AssertionError("unexpected worker startup"))
    output = Mock(side_effect=AssertionError("unexpected output creation"))
    monkeypatch.setattr(RLTrainer, "_run_with_output", output)
    before = recipe.model_dump_json()
    with pytest.raises(ValidationError, match="Omit train.data_loading"):
        RLTrainer(recipe, runtime_factory=factory).run()
    factory.assert_not_called()
    output.assert_not_called()
    assert recipe.model_dump_json() == before


def test_launch_keeps_explicit_fields_and_changes_only_the_per_run_copy(monkeypatch):
    recipe = _rl()
    recipe.train.accelerator_graph = "off"
    before = recipe.model_dump_json()
    monkeypatch.setattr(RLTrainer, "_run_with_output", lambda trainer: trainer._config)
    snapshot = RLTrainer(recipe, runtime_factory=Mock()).run()
    assert snapshot.model_dump_json() == before
    assert snapshot.model_fields_set == recipe.model_fields_set
    for key in ("model", "train", "generator", "renderer"):
        assert getattr(snapshot, key).model_fields_set == getattr(recipe, key).model_fields_set
    snapshot.train.accelerator_graph = "auto"
    assert recipe.model_dump_json() == before


def test_per_group_reduction_conflict_rechecks_both_sides_before_startup():
    graph = _rl().model_copy(update={"train": {"accelerator_graph": "per_group"}})
    deferred = _rl().model_copy(update={"model": {"fsdp_defer_gradient_reduction": True}})
    assert _decision(deferred).mode == "all_groups"
    factory = Mock(side_effect=AssertionError("unexpected worker startup"))
    message = "train.accelerator_graph.*model.fsdp_defer_gradient_reduction.*'off'"
    for config, patch in (
        (graph, {"model": {"fsdp_defer_gradient_reduction": True}}),
        (deferred, {"train": {"accelerator_graph": "per_group"}}),
    ):
        with pytest.raises(ValidationError, match=message):
            RLTrainer(config.model_copy(update=patch), runtime_factory=factory).run()
        payload = json.loads(config.model_dump_json())
        for key, fields in patch.items():
            payload[key].update(fields)
        with pytest.raises(ValidationError, match=message):
            RLConfig.model_validate_json(json.dumps(payload))
    factory.assert_not_called()
    assert not graph.model.fsdp_defer_gradient_reduction
    assert deferred.train.accelerator_graph == "auto"


def test_rl_all_groups_requires_a_fixed_group_count_but_per_group_can_replay_each_padded_group():
    fixed = _rl()
    assert _decision(fixed).mode == "all_groups"
    explicit = fixed.model_copy(update={"train": {"accelerator_graph": "all_groups"}})
    assert _decision(explicit).mode == "all_groups"
    with pytest.raises(ValidationError, match="train.accelerator_graph.*fixed group count"):
        explicit.model_copy(update={"resources": {"trainer_gpus": 2}})
    for variable in (
        _rl(trainers=2, max_num_documents=1),
        _rl(environment=_message_environment()),
        fixed.model_copy(update={"model": {"cp": 2}}),
    ):
        result = _decision(variable)
        assert result.mode == "off" and "fixed group count" in result.reason
        with pytest.raises(ValidationError, match="train.accelerator_graph.*fixed group count"):
            variable.model_copy(update={"train": {"accelerator_graph": "all_groups"}})
        per_group = variable.model_copy(update={"train": {"accelerator_graph": "per_group"}})
        assert _decision(RLConfig.model_validate_json(per_group.model_dump_json())).mode == "per_group"


@pytest.mark.parametrize(("trainers", "layout"), [(9, {"cp": 2}), (4, {"dp_shard": 2}), (4, {"dp_replicate": 3})])
def test_uncertain_dp_degree_cannot_prove_a_constant_packed_group_count(trainers, layout):
    config = _rl(trainers=trainers)
    message = rf"resources\.trainer_gpus={trainers} cannot realize"
    with pytest.raises(ValidationError, match=message):
        config.model_copy(update={"model": layout})

    # Edits inside a nested model are visible before the next parent validation.
    for name, value in layout.items():
        setattr(config.model, name, value)
    assert _decision(config).mode == "off"
    factory = Mock(side_effect=AssertionError("invalid allocation started a worker"))
    with pytest.raises(ValidationError, match=message):
        RLTrainer(config, runtime_factory=factory).run()
    factory.assert_not_called()
    config.train.accelerator_graph = "all_groups"
    with pytest.raises(ValueError, match="train.accelerator_graph.*fixed group count"):
        _decision(config)


@pytest.mark.parametrize("mode", ["per_group", "all_groups"])
def test_varlen_capture_needs_fixed_document_metadata(mode):
    model = _dense(attn_backend="varlen")
    # Grain currently requires Flex for all capture, even with a document bound.
    train = make_test_train_config(data_loading="full_preload")
    assert resolve_execution(train, model).mode == "off"
    with pytest.raises(ValueError, match="train.accelerator_graph.*model.attn_backend.*max_num_documents"):
        resolve_execution(train.model_copy(update={"accelerator_graph": mode}), model)
    config = _rl().model_copy(update={"model": model})
    assert "max_num_documents" in _decision(config).reason
    bounded = config.model_copy(update={"train": {"accelerator_graph": mode}, "max_num_documents": 1})
    assert _decision(bounded).mode == mode
    with pytest.raises(ValidationError, match="train.accelerator_graph.*max_num_documents"):
        bounded.model_copy(update={"max_num_documents": None})


@pytest.mark.parametrize(
    ("change", "path"),
    [
        ({"packed_trim_alignment": 128}, "packed_trim_alignment"),
        ({"train": {"logging": {"rl": {"logprob_ulp": True}}}}, "train.logging.rl.logprob_ulp"),
        ({"train": {"logging": {"rl": {"parity": {"mode": "native"}}}}}, "train.logging.rl.parity.mode"),
        ({"algorithm": {"num_loss_chunks": 2}}, "algorithm.num_loss_chunks"),
        ({"algorithm": {"tis": {}}}, "algorithm.tis"),
        ({"rollout": {"message_mask": {"type_overrides": {"thinking": 0.5}}}}, "rollout.message_mask"),
    ],
)
def test_rl_eager_features_reject_per_group_replay(change, path):
    config = _rl().model_copy(update=change)
    result = _decision(config)
    assert result.mode == "off" and path in result.reason
    with pytest.raises(ValidationError, match=f"train.accelerator_graph.*{path}"):
        config.model_copy(update={"train": {"accelerator_graph": "per_group"}})


def test_rl_resolves_replay_defaults_and_critic_before_graph_validation():
    for config, path in (
        (_make_config(), "algorithm.expert_replay.enabled"),
        (_rl(algorithm=_gae_ppo_algorithm()), "algorithm.critic"),
    ):
        assert path in _decision(config).reason
        with pytest.raises(ValidationError, match=f"train.accelerator_graph.*{path}"):
            config.model_copy(update={"train": {"accelerator_graph": "per_group"}})
        lazy = config.model_copy(update={"train": {"preprocess_microbatch_groups_lazily": True}})
        result = _decision(RLConfig.model_validate_json(lazy.model_dump_json()))
        assert result.mode == "off" and result.preprocess_microbatch_groups_lazily


@pytest.mark.parametrize("mode", ["all_groups", "per_group"])
def test_ordinary_forced_capture_checks_device_before_output(monkeypatch, mode):
    from torchtitan.distributed import accelerator_graph

    from titaninfra.engine import pretrain
    from titaninfra.monitoring import ordinary

    monkeypatch.delenv("WORLD_SIZE", raising=False)
    support = Mock(return_value=False)
    monkeypatch.setattr(accelerator_graph, "accelerator_graphs_supported", support)
    monkeypatch.setattr(ordinary, "OrdinaryRunOutput", lambda *a, **kw: pytest.fail("opened training output"))
    monkeypatch.setattr(pretrain, "_run_train", lambda *a, **kw: pytest.fail("started a worker"))
    train = make_test_train_config(steps=4, grain_end_policy="infinite", accelerator_graph=mode)
    with pytest.raises(ValueError, match=rf"train.accelerator_graph='{mode}'.*device.*'off'"):
        pretrain.run_train(_dense(), train, [_text_stream()])
    support.assert_called_once_with()


@pytest.mark.parametrize("mode", ["all_groups", "per_group"])
def test_rl_forced_capture_checks_device_before_output(monkeypatch, mode):
    from torchtitan.distributed import accelerator_graph

    from titaninfra.rl.runtime import monarch

    config = _rl().model_copy(update={"train": {"accelerator_graph": mode}})
    before = config.model_dump_json()
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(monarch, "_cuda_device_count", lambda: config.resources.allocated_gpu_count)
    support = Mock(return_value=False)
    monkeypatch.setattr(accelerator_graph, "accelerator_graphs_supported", support)
    output = Mock()
    monkeypatch.setattr(RLTrainer, "_run_with_output", output)
    with pytest.raises(ValueError, match=rf"train.accelerator_graph='{mode}'.*device.*'off'"):
        RLTrainer(config).run()
    support.assert_called_once_with()
    output.assert_not_called()
    assert config.model_dump_json() == before
    support.return_value = True
    RLTrainer(config).run()
    output.assert_called_once_with()


@pytest.mark.parametrize("mode, native", [("auto", True), ("off", True), ("all_groups", False)])
def test_rl_driver_skips_device_probe_without_native_forced_capture(monkeypatch, mode, native):
    from torchtitan.distributed import accelerator_graph

    from titaninfra.rl.runtime import monarch

    config = _rl().model_copy(update={"train": {"accelerator_graph": mode}})
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(monarch, "_cuda_device_count", lambda: config.resources.allocated_gpu_count)
    support = Mock(side_effect=AssertionError("unexpected graph support probe"))
    monkeypatch.setattr(accelerator_graph, "accelerator_graphs_supported", support)
    monkeypatch.setattr(RLTrainer, "_run_with_output", lambda trainer: trainer._config.train.accelerator_graph)
    assert RLTrainer(config, runtime_factory=None if native else Mock()).run() == mode
    support.assert_not_called()
