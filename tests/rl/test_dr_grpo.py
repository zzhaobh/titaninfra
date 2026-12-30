import math
from types import SimpleNamespace

import pytest
import torch

from titaninfra.rl.algorithms import advantages_for_groups
from titaninfra.rl.algorithms.grpo import grpo_objective
from titaninfra.rl.services.trainer import _default_loss_config


def _config(**kwargs):
    from titaninfra.config import DrGRPOConfig

    return DrGRPOConfig(**dict(dict(group_size=2, num_prompts_per_step=1, token_normalizer=4), **kwargs))


@pytest.mark.parametrize('bad', [
    {'token_normalizer': 0}, {'token_normalizer': True}, {'group_size': 1},
    {'normalize_advantage': True}, {'clip_epsilon': math.nan}, {'loss_reduction': 'token_mean'},
    {'kl_coef': 1.0}, {'num_loss_chunks': 0},
])
def test_strict_config(bad):
    with pytest.raises(ValueError):
        _config(**bad)


def test_center_only_and_recipe():
    from examples.rl.kimi_dr_grpo import build_config
    from titaninfra.config import DrGRPOConfig, RLConfig

    group = SimpleNamespace(rollouts=[SimpleNamespace(reward=SimpleNamespace(reward=r)) for r in (0, 1)])
    assert advantages_for_groups([group], _config()) == ((-0.5, 0.5),)
    recipe = build_config()
    assert isinstance(RLConfig.model_validate_json(recipe.model_dump_json()).algorithm, DrGRPOConfig)
    assert recipe.algorithm.token_normalizer == recipe.rollout.max_response_tokens


@pytest.mark.parametrize('length', [1, 3])
def test_fixed_weight_per_token_vs_sequence_grpo(length):
    from titaninfra.config import GRPOConfig

    n = 1 + length
    logits = torch.zeros(n, 2, requires_grad=True)
    loss_fn = _default_loss_config(_config(), global_vocab_size=2, rollout_slots=2).build()
    loss, metrics = loss_fn(
        logits, torch.zeros(n, dtype=torch.long), torch.tensor([n]),
        generator_logprobs=torch.full((n,), math.log(0.5)), temperature=torch.ones(n),
        advantages=torch.tensor([-1.0] + [1.0] * length), loss_mask=torch.ones(n, dtype=torch.bool),
    )
    loss.backward()
    assert loss.item() == pytest.approx((1 - length) / 8)
    assert metrics['loss/mean'].item() == loss.item()
    assert metrics['loss/ratio_mean'].item() == pytest.approx(1)
    torch.testing.assert_close(logits.grad[:, 0], torch.tensor([1 / 16] + [-1 / 16] * length))
    control = GRPOConfig(group_size=2, num_prompts_per_step=1, clip_epsilon=0.2, kl_coef=0,
                         normalize_advantage=False, advantage_epsilon=1e-6, loss_reduction='sequence_mean')
    seq = [[0.0], [0.0] * length]
    assert grpo_objective(seq, seq, [[1], [1] * length], [-1, 1], control) == 0


@pytest.mark.parametrize("slots", [None, -1, 0, True])
def test_fixed_budget_needs_resolved_slots(slots):
    with pytest.raises(ValueError, match="resolved train.global_batch_size"):
        _default_loss_config(_config(), global_vocab_size=2, rollout_slots=slots)


def test_chunked_fixed_denominator():
    wrapper = _default_loss_config(_config(num_loss_chunks=2), global_vocab_size=2, rollout_slots=2).build()
    losses = []
    for ratio in (1.0, 1.5):
        loss, _ = wrapper.loss_fn(
            torch.zeros(1, 2), torch.tensor([0]), torch.tensor(2),
            generator_logprobs=torch.tensor([math.log(0.5 / ratio)]), temperature=torch.ones(1),
            advantages=torch.ones(1), loss_mask=torch.tensor([True]),
        )
        losses.append(loss.item())
    assert sum(losses) == pytest.approx(-2.2 / 8)
