"""CPU regressions for explicit predictor training and empty-depth diagnostics."""

import pytest
import torch
from torchtitan.training_engine import ForwardBackwardResult

from tests.test_mtp_objective import _batch, _trainer
from tests.test_preflight_mtp import _ordinary, _policy
from titaninfra.config import ClusterConfig, preflight
from titaninfra.monitoring.mtp_loss import draft_loss_scalar
from titaninfra.rl.algorithms.mtp import bind_grpo_mtp
from titaninfra.rl.services.supervision import MessageGRPOLoss

_V3 = "deepseek_v3/debugmodel"
_V4 = "deepseek_v4/debugmodel"
_QWEN = "qwen3_5/debugmodel_moe"


def _plan(name, *, rl=False, freeze=None, scales=None):
    # Pretraining and SFT share the public (model, train) admission path.
    recipe = {"rl": _policy(name)} if rl else _ordinary(name)
    train = recipe["rl"].train if rl else recipe["train"]
    if freeze is not None:
        train = train.model_copy(update={"freeze_params": freeze})
    if scales is not None:
        train = train.model_copy(
            update={"optimizer": train.optimizer.model_copy(update={"layer_lr_overrides": scales})}
        )
    if rl:
        recipe["rl"] = recipe["rl"].model_copy(update={"train": train})
    else:
        recipe["train"] = train
    return preflight(
        cluster=ClusterConfig(gpus_per_node=3 if rl else 1), analyze_shapes=True, **recipe
    ).require_valid()


@pytest.mark.parametrize("name,rl", [(_V3, False), (_V4, False), (_QWEN, False), (_V3, True), (_V4, True)])
def test_preflight_rejects_fully_frozen_predictor(name, rl):
    # Split the freeze across rules to rule out literal-prefix checks.
    with pytest.raises(ValueError, match="no trainable MTP parameters"):
        _plan(name, rl=rl, freeze=[r"^mtp.*mtp_norm\.", r"^mtp(?!.*mtp_norm\.)"])


@pytest.mark.parametrize("name,rl", [(_V3, False), (_V4, True), (_QWEN, True)])
def test_preflight_rejects_zero_rate_predictor(name, rl):
    with pytest.raises(ValueError, match="no trainable MTP parameters"):
        _plan(name, rl=rl, scales={"^mtp": 0.0})


def test_partial_freeze_and_positive_first_match_stay_valid():
    _plan(_V3, rl=True, freeze=[r"^mtp_layers\.0\.mtp_norm\."])
    _plan(_V4, scales={r"^mtp\.0\.mtp_norm\.": 0.5, "^mtp": 0.0})
    _plan(_QWEN, rl=True)


def test_empty_depth_reports_no_loss_but_adamw_can_move_the_predictor():
    # Characterize the existing optimizer contract. No gradient skips,
    # no weight decay, and the main objective remains supervised both times.
    policy = MessageGRPOLoss(MessageGRPOLoss.Config(global_vocab_size=3))
    engine = _trainer(policy, depths=1).engine
    bind_grpo_mtp(engine, mtp_scale=0.3, collect_metrics=True)
    head = torch.nn.Parameter(torch.zeros(2, 3))
    optimizer = torch.optim.AdamW([head], lr=0.01, weight_decay=0.0, foreach=False)
    batch = _batch([0, 1])
    labels = (batch.labels, batch.labels.roll(-1))
    for step in (1, 2):
        optimizer.zero_grad(set_to_none=True)
        actions = {
            "loss_mask": torch.tensor([True, step == 1]),
            "generator_logprobs": torch.full((2,), -1.1),
            "advantages": torch.tensor([0.2, -0.2]),
            "temperature": torch.ones(2),
        }
        targets = engine.builtin_mtp.targets(batch.labels, batch.as_input_dict(), actions)
        counts = torch.stack((actions["loss_mask"].sum(), targets.weights.gt(0).sum()))
        assert counts.tolist() == ([2, 1] if step == 1 else [1, 0])
        pred = (torch.zeros_like(head, requires_grad=True), head)
        loss, row = engine.loss_fn(pred, labels, counts, mtp_weights=targets.weights, **actions)
        loss.backward()
        engine.builtin_mtp.finish(engine, ForwardBackwardResult(loss.detach(), [[row]], 0), counts)
        metrics = engine.builtin_mtp_metrics
        assert metrics["mtp/updated"] == int(step == 1)
        assert head.grad is not None and bool(head.grad.any()) == (step == 1)
        assert (draft_loss_scalar(metrics) is not None) == (step == 1)
        if step == 2:
            assert "mtp/loss" not in metrics
            momentum = optimizer.state[head]["exp_avg"].clone()
        before = head.detach().clone()
        optimizer.step()
        assert not torch.equal(head, before)
        assert optimizer.state[head]["step"].item() == step
        if step == 2:
            torch.testing.assert_close(optimizer.state[head]["exp_avg"], 0.9 * momentum)


@pytest.fixture
def wrapped_predictor():
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        checkpoint_wrapper,
    )
    from torchtitan.components.checkpointer.utils import canonical_fqn

    decoder = torch.nn.Module()
    decoder.mtp_layers = torch.nn.ModuleList([checkpoint_wrapper(torch.nn.Linear(3, 2))])
    raw_names = set(dict(decoder.named_parameters()))
    assert raw_names == {f"mtp_layers.0._checkpoint_wrapped_module.{key}" for key in ("weight", "bias")}
    assert {canonical_fqn(name) for name in raw_names} == {"mtp_layers.0.weight", "mtp_layers.0.bias"}
    return decoder


def test_wrapped_matrix_groups_keep_canonical_anchored_override(wrapped_predictor):
    from tests.conftest import make_test_train_config
    from titaninfra.config.mtp import validate_prediction_updates
    from titaninfra.optimizers.mixed_optimizer import _layer_lr_groups

    scales = {r"^mtp_layers\.0\.weight$": 0.5, r"^mtp_layers\.": 0.0}
    train = make_test_train_config(optimizer={"name": "MuonAdamW", "layer_lr_overrides": scales})
    ((_, adamw),) = _layer_lr_groups([wrapped_predictor], scales, train.optimizer.muon_min_ndim_size, False)
    assert adamw[next(iter(scales))][0] is wrapped_predictor.mtp_layers[0].weight
    validate_prediction_updates(train, wrapped_predictor, rl=False)


def test_wrapped_full_preload_freeze_uses_canonical_names(wrapped_predictor):
    from titaninfra.config.mtp import validate_prediction_updates

    rules = [r"^mtp_layers\.0\.(weight|bias)$"]
    train = _ordinary(_V3)["train"].model_copy(update={"freeze_params": rules})
    with pytest.raises(ValueError, match="no trainable MTP parameters"):
        validate_prediction_updates(train, wrapped_predictor, rl=False)


def test_wrapped_legacy_zero_lr_group_uses_raw_names(wrapped_predictor):
    from tests.training_controls import build_ordinary_config
    from titaninfra.config.mtp import validate_prediction_updates
    from titaninfra.planning.ownership import resolve_parameter_ownership

    wrapped_predictor.trunk = torch.nn.Linear(3, 2)
    rules = [r"^(?:trunk|mtp_layers\.0)\.(weight|bias)$"]
    recipe = _ordinary(_V3)
    train = recipe["train"].model_copy(update={"freeze_params": rules})
    wrapped_predictor._target_ownership = resolve_parameter_ownership(
        [wrapped_predictor], freeze_params=rules, legacy_zero_lr=True
    )
    # The historical rule is an optimizer group. Only the trunk matches
    # after wrapping, so the predictor retains the base learning rate.
    cfg = build_ordinary_config(recipe["model"], train, legacy_zero_lr=True)
    opt = cfg.optim.optimizer.build(model_parts=[wrapped_predictor])
    zero, active = (leaf.param_groups[0] for leaf in opt.optimizers)
    assert zero["lr"] == 0 and zero["param_names"] == ["trunk.weight", "trunk.bias"]
    assert active["lr"] == train.optimizer.lr
    assert active["param_names"] == ["mtp_layers.0.weight", "mtp_layers.0.bias"]
    validate_prediction_updates(train, wrapped_predictor, rl=False)


def test_wrapped_custom_rl_freeze_uses_raw_names_before_optimizer_rules(wrapped_predictor):
    from titaninfra.config.mtp import validate_prediction_updates
    from titaninfra.rl.services.trainer import _explicit_freeze_targets

    train = _policy(_V3).train
    rules = [r"^mtp_layers\.0\._checkpoint_wrapped_module\.weight$"]
    matches = _explicit_freeze_targets([wrapped_predictor], rules)
    assert [name for name, _ in matches] == ["mtp_layers.0._checkpoint_wrapped_module.weight"]
    # Only the raw weight is frozen. With its bias at zero LR, the whole
    # layer is inactive even though the weight has a positive override.
    scales = {rules[0]: 0.5, r"^mtp_layers\.0\._checkpoint_wrapped_module\.bias$": 0.0}
    train = train.model_copy(
        update={
            "freeze_params": rules,
            "optimizer": train.optimizer.model_copy(update={"layer_lr_overrides": scales}),
        }
    )
    with pytest.raises(ValueError, match="no trainable MTP parameters"):
        validate_prediction_updates(train, wrapped_predictor, rl=True)
