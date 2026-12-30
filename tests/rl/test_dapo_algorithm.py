import math
from types import SimpleNamespace

import pytest
import torch
from pydantic import ValidationError

from titaninfra.config import DAPOConfig, GRPOConfig, RLDiagnosticsConfig, TISConfig
from titaninfra.rl.algorithms import advantages_for_groups
from titaninfra.rl.algorithms.dapo import dapo_objective
from titaninfra.rl.algorithms.grpo import grpo_objective
from titaninfra.rl.services.trainer import (
    RLTrainerService,
    _build_training_sample_group,
    _default_loss_config,
)


def _config(**changes):
    return DAPOConfig(name="dapo", **dict({"group_size": 2, "num_prompts_per_step": 1}, **changes))


@pytest.mark.parametrize("bad", [
    {"group_size": 1}, {"group_size": True}, {"num_prompts_per_step": True},
    {"num_prompts_per_step": 0}, {"num_loss_chunks": False}, {"num_loss_chunks": 0},
    {"group_size": 2.0}, {"ratio_clip_low": 0}, {"ratio_clip_high": 1},
    {"ratio_clip_low": 0.29}, {"ratio_clip_high": "0.28"}, {"ratio_clip_low": True},
    {"ratio_clip_high": math.inf}, {"ratio_clip_low": math.nan}, {"advantage_epsilon": math.inf},
    {"advantage_epsilon": 0}, {"normalize_advantage": 1}, {"kl_coef": False},
    {"kl_coef": 0.1}, {"loss_reduction": "sequence_mean"}, {"clip_epsilon": 0.2},
])
def test_strict_dapo(bad):
    with pytest.raises(ValidationError):
        _config(**bad)


def test_dispatch_and_trainer_contract():
    config = _config(tis=TISConfig())
    group = SimpleNamespace(group_id="g", advantages=None, rollouts=[
        SimpleNamespace(reward=SimpleNamespace(reward=x)) for x in (0, 1)
    ])
    assert advantages_for_groups([group], config) == ((-1.0, 1.0),)
    assert advantages_for_groups([group], _config(normalize_advantage=False)) == ((-0.5, 0.5),)
    with pytest.raises(ValueError, match="DAPO"):
        _build_training_sample_group(group, config, 0)
    wrapped = _default_loss_config(config, global_vocab_size=2)
    assert wrapped.num_chunks == 1
    assert wrapped.loss_fn.global_vocab_size == 2
    assert wrapped.loss_fn.ratio_clip_high == 0.28


def _run(config, ratios, advantage, observe=False):
    from torchtitan.rl.trainer.losses.dapo import DAPOLoss

    inner = _default_loss_config(config, global_vocab_size=2)
    assert isinstance(inner, DAPOLoss.Config)
    engine = SimpleNamespace(loss_fn=DAPOLoss(inner), parallelism_context=SimpleNamespace(pp=1))
    service = object.__new__(RLTrainerService)
    service._config = SimpleNamespace(algorithm=config)
    service._plan = SimpleNamespace(rl=RLDiagnosticsConfig(logprob_ulp=observe))
    observer = service._maybe_wrap_logprob_ulp(engine)
    n = len(ratios)
    logits = torch.zeros(n, 2, requires_grad=True)
    loss, _ = engine.loss_fn(
        logits, torch.zeros(n, dtype=torch.long), global_loss_token_counts=torch.tensor(n),
        generator_logprobs=torch.log(0.5 / torch.tensor(ratios)), temperature=torch.ones(n),
        advantages=torch.full((n,), advantage), loss_mask=torch.ones(n, dtype=torch.bool),
    )
    loss.backward()
    if observe:
        assert observer.num_observations == 1
    else:
        assert observer is None
    return loss.detach(), logits.grad


@pytest.mark.parametrize("ratio,positive,negative", [
    (0.7, -0.7, 0.8), (1.0, -1.0, 1.0), (1.24, -1.24, 1.24), (1.4, -1.28, 1.4),
])
def test_clip_higher(ratio, positive, negative):
    grpo = GRPOConfig(group_size=2, num_prompts_per_step=1, clip_epsilon=0.2, kl_coef=0,
                      normalize_advantage=True, advantage_epsilon=1e-6, loss_reduction="token_mean")
    for advantage, expected in [(1.0, positive), (-1.0, negative)]:
        delta = math.log(ratio)
        loss, count = dapo_objective([delta], [0.0], [True], [advantage], _config())
        assert loss == pytest.approx(expected)
        assert count == int(advantage > 0 and ratio == 1.24)
        actual, _ = _run(_config(), [ratio], advantage)
        assert actual.item() == pytest.approx(loss)
        symmetric = _config(ratio_clip_high=0.2)
        reference = grpo_objective([[delta]], [[0.0]], [[True]], [advantage], grpo)
        assert dapo_objective([delta], [0.0], [True], [advantage], symmetric) == (reference, 0)
        assert _run(symmetric, [ratio], advantage)[0].item() == pytest.approx(reference)


def test_mask_clamp_and_global_count():
    loss, count = dapo_objective(
        [20, 0, math.log(1.24)], [0, math.nan, 0], [True, True, False], [-1, 1, 1],
        _config(), global_loss_token_count=3,
    )
    assert loss == pytest.approx(math.exp(10) / 3)
    assert count == 0


def test_shadow_observer_bit_identical():
    args = (_config(), [0.7, 1.0, 1.24, 1.4], 1.0)
    plain = _run(*args)
    observed = _run(*args, observe=True)
    assert plain[1].abs().sum() > 0
    for before, after in zip(plain, observed, strict=True):
        assert torch.equal(before.view(torch.int32), after.view(torch.int32))
