"""Keep explicit parameter freezes consistent across AdamW and RL."""

from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from tests.conftest import make_test_model_config, make_test_train_config
from tests.training_controls import build_ordinary_config
from titaninfra.config._grain import validate_grain_decoder
from titaninfra.rl.services.trainer import (
    TrainerStateError,
    _apply_explicit_freeze,
    _assert_freeze_params_applied,
)


def _part(*names):
    from torch import empty
    from torch.nn import Parameter

    parameters = {name: Parameter(empty(1, device="cpu")) for name in names}
    return SimpleNamespace(named_parameters=parameters.items, params=parameters)


@pytest.mark.parametrize("bad", ["", "  ", "[", "*router", "a{999999999999999}"])
def test_invalid_freeze_patterns_fail_on_construction_assignment_and_copy(bad):
    with pytest.raises(ValidationError, match="freeze_params"):
        make_test_train_config(freeze_params=["router", bad])
    train = make_test_train_config(freeze_params=["router"])
    with pytest.raises(ValidationError, match="freeze_params"):
        train.freeze_params = [bad]
    with pytest.raises(ValidationError, match="freeze_params"):
        train.model_copy(update={"freeze_params": [bad]})
    assert train.freeze_params == ["router"]


@pytest.mark.parametrize("patterns", [None, [], ["(?i)router"], [r"^layers\.\d+\.ffn$"]])
def test_standalone_patterns_survive_serialization(patterns):
    train = make_test_train_config(freeze_params=patterns)
    assert type(train).model_validate_json(train.model_dump_json()).freeze_params == patterns


def test_ordinary_and_rl_search_the_same_standalone_regexes():
    from titaninfra.optimizers.resume import OptimizersContainer

    norms = ("layers.0.attention_norm.weight", "layers.1.ffn_norm.weight")
    head = "output.weight"
    other = "layers.0.output.weight"
    patterns = ["(?i)ATTENTION_NORM|FFN_NORM", r"^output\.weight$"]
    model = make_test_model_config(name="qwen3/0.6B")
    train = make_test_train_config(freeze_params=patterns)
    assert validate_grain_decoder(model, train) == "dense"
    assert len(build_ordinary_config(model, train).optim.optimizer.optimizers) == 1
    legacy = train.model_copy(update={"data_loading": "full_preload"})
    groups = build_ordinary_config(model, legacy, legacy_zero_lr=True).optim.optimizer.optimizers
    assert [group.lr for group in groups] == [0.0, 0.0, train.optimizer.lr]
    part = _part(*norms, head, other)
    claimed = set()
    names = [OptimizersContainer._build_param_group(part, group, claimed)["param_names"] for group in groups]
    assert names == [list(norms), [head], [other]]
    assert all(param.requires_grad for param in part.params.values())

    _apply_explicit_freeze([part], patterns)
    assert [name for name, param in part.named_parameters() if param.requires_grad] == [other]
    engine = SimpleNamespace(model_parts=[part])
    _assert_freeze_params_applied(engine, patterns)
    part.params[norms[0]].requires_grad_(True)
    with pytest.raises(TrainerStateError, match="attention_norm"):
        _assert_freeze_params_applied(engine, patterns)


def test_parameter_rates_match_standalone_patterns_against_real_optimizer_groups():
    from titaninfra.optimizers.resume import OptimizersContainer

    model = make_test_model_config(name="qwen3/0.6B")
    train = make_test_train_config(
        optimizer={"layer_lr_overrides": {"(?i)ATTENTION_NORM|FFN_NORM": 0.25, r"^output\.weight$": 0.5}},
    )
    assert validate_grain_decoder(model, train) == "dense"
    names = ["layers.0.attention_norm.weight", "layers.1.ffn_norm.weight", "output.weight", "layer.output.weight"]
    groups = build_ordinary_config(model, train).optim.optimizer.optimizers
    assert [group.lr for group in groups] == [train.optimizer.lr * 0.25, train.optimizer.lr * 0.5, train.optimizer.lr]
    claimed = set()
    part = _part(*names)
    actual = [OptimizersContainer._build_param_group(part, group, claimed)["param_names"] for group in groups]
    assert actual == [names[:2], names[2:3], names[3:]]
    with pytest.raises(ValidationError, match="layer_lr_overrides"):
        train.optimizer.layer_lr_overrides = {"a{999999999999999}": 0.5}


def test_user_wildcard_does_not_become_the_base_optimizer_sentinel():
    model = make_test_model_config(name="qwen3/0.6B")
    legacy = make_test_train_config(data_loading="full_preload", freeze_params=[".*"])
    rule, base = build_ordinary_config(model, legacy, legacy_zero_lr=True).optim.optimizer.optimizers
    assert rule.lr == 0 and rule.pattern != base.pattern == ".*"
    train = make_test_train_config(optimizer={"layer_lr_overrides": {".*": 0.25}})
    assert validate_grain_decoder(model, train) == "dense"
    rule, base = build_ordinary_config(model, train).optim.optimizer.optimizers
    assert rule.lr == train.optimizer.lr * 0.25 and rule.pattern != base.pattern == ".*"


def test_fresh_freeze_happens_before_parallelization_and_preserves_zero_multiplier():
    import torch

    from titaninfra.config import ClusterConfig, preflight
    from titaninfra.planning.resolution import RuntimeReceipt

    model = make_test_model_config(name="qwen3/0.6B")
    train = make_test_train_config(
        freeze_params=["tok_embeddings|lm_head"],
        optimizer={"layer_lr_overrides": {"norm": 0.0}},
    )
    assert validate_grain_decoder(model, train) == "dense"
    config = build_ordinary_config(model, train)
    with torch.device("meta"):
        target = config.model.build()
    owners = target._target_ownership
    assert not target.tok_embeddings.weight.requires_grad
    assert target.norm.weight.requires_grad
    owners.verify([target])
    assert [entry.pattern for entry in config.optim.optimizer.optimizers] == ["norm", ".*"]
    plan = preflight(model=model, train=train, cluster=ClusterConfig(gpus_per_node=1), analyze_shapes=True)
    assert plan.require_valid().inputs.kind == "grain"
    baseline = plan.explain(model=model, train=train)
    assert baseline.frozen_parameters.status == "pending"
    assert all(rate.role != "freeze" for rate in baseline.learning_rates)
    receipt = RuntimeReceipt(
        rank=0, trainable_parameters=owners.trainable_parameters, frozen_parameters=owners.frozen_parameters
    )
    reported = plan.explain(model=model, train=train, observed=receipt)
    assert reported.frozen_parameters.status == reported.trainable_parameters.status == "verified"
    assert reported.frozen_parameters.resolved == target.tok_embeddings.weight.numel()
    with pytest.raises(ValueError, match="frozen_parameters"):
        plan.explain(
            model=model, train=train,
            observed=RuntimeReceipt(rank=0, trainable_parameters=owners.trainable_parameters, frozen_parameters=0),
        )


def test_fresh_freeze_checks_complete_root_before_slicing():
    import torch

    model = make_test_model_config(name="qwen3/0.6B")
    for pattern, reason in ((".*", "No trainable"), ("missing_parameter", "matched no")):
        train = make_test_train_config(freeze_params=[pattern])
        config = build_ordinary_config(model, train)
        with torch.device("meta"), pytest.raises(ValueError, match=reason):
            config.model.build()


@pytest.mark.parametrize("missing", ["rouetr", "vision_encoder"])
def test_one_valid_rule_cannot_hide_an_unmatched_rule(missing):
    part = _part("layers.0.router.weight")
    rules = ("router", missing)
    with pytest.raises(TrainerStateError, match=missing):
        _apply_explicit_freeze([part], rules)
    assert all(param.requires_grad for param in part.params.values())
    _apply_explicit_freeze([part], ["router"])
    with pytest.raises(TrainerStateError, match=missing):
        _assert_freeze_params_applied(SimpleNamespace(model_parts=[part]), rules)


def test_unrelated_substring_does_not_activate_vision_root_alternatives():
    with pytest.raises(TrainerStateError, match="vision_encoder"):
        _apply_explicit_freeze([_part("language.projector.weight")], ["projector", "vision_encoder"])


@pytest.mark.parametrize(
    "vision", [("vision_tower.weight", "projector.weight"), ("vision_encoder.patch_embed.weight",)]
)
def test_shared_vision_recipe_matches_across_all_rl_parts(vision):
    parts = [_part("layers.0.router.weight"), _part(*vision)]
    patterns = ["vision_tower", "vision_encoder", "projector", "router"]
    _apply_explicit_freeze(parts, patterns)
    _assert_freeze_params_applied(SimpleNamespace(model_parts=parts), patterns)
    assert not any(param.requires_grad for part in parts for param in part.params.values())
