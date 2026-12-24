"""CPU hand checks for decoupled behavior correction and PPO clipping."""

import json
import math

import pytest
import torch

from titaninfra.rl.services.correction import (
    apply_correction_to_advantages,
    compute_geometric_sequence_mask,
    compute_token_tis_weights,
    ess_fraction,
    kish_ess,
)


def test_icepop_inclusive_boundaries():
    from titaninfra.rl.services.correction import token_tis_keep

    gaps = torch.tensor([-1000, math.log(0.5), 0, math.log(2), 1000], dtype=torch.float64)
    assert token_tis_keep(gaps, 0.5, 2.0).tolist() == [False, True, True, True, False]


def test_icepop_shadow():
    from titaninfra.rl.diagnostics.logprob_ulp import logprob_ulp_metrics

    gaps = torch.tensor([-1000.0, 0.0, 1000.0, float("nan")])
    mask = torch.tensor([True, True, True, False])
    result = logprob_ulp_metrics(gaps, torch.zeros_like(gaps), mask, mask_low=0.5, mask_high=2.0)
    assert result["tis_shadow"]["masked_fraction"] == pytest.approx(2 / 3)
    assert result["tis_shadow"]["clip_fraction"] == pytest.approx(1 / 3)


def _surrogate(ratio, advantages):
    return torch.minimum(ratio * advantages, ratio.clamp(0.8, 1.2) * advantages)


def test_tis_ppo_and_ess():
    behavior = torch.tensor([0.1, 0.4]).log().requires_grad_()
    old = torch.tensor([0.4, 0.2]).log().requires_grad_()
    current = old.detach().clone().requires_grad_()
    advantages = torch.tensor([1.0, -1.0])
    weights = compute_token_tis_weights(old, behavior, torch.tensor([True, True]), cap=2.0)
    assert weights.requires_grad is False
    torch.testing.assert_close(weights, torch.tensor([2.0, 0.5]))
    ratio = (current - old.detach()).exp()
    torch.testing.assert_close(ratio, torch.ones(2))
    surrogate = _surrogate(ratio, advantages)
    torch.testing.assert_close(surrogate, advantages)
    loss = -(weights * surrogate).mean()
    assert loss.item() == pytest.approx(-0.75)
    loss.backward()
    torch.testing.assert_close(current.grad, torch.tensor([-1.0, 0.25]))
    assert old.grad is None and behavior.grad is None
    assert kish_ess(weights) == pytest.approx(50 / 34)
    assert ess_fraction(weights, 2) == pytest.approx(25 / 34)


def test_capped_score_gradient():
    old = torch.tensor([math.log(0.4)])
    current = old.clone().requires_grad_()
    weights = compute_token_tis_weights(old, torch.tensor([math.log(0.1)]), torch.tensor([True]))
    advantages = torch.tensor([1.5])
    loss = -(weights * current * advantages).mean()
    loss.backward()
    assert current.grad.item() == -(weights * advantages).mean().item() == -3.0


def test_both_clip_sides_and_advantage_signs():
    ratio = torch.tensor([1.5, 0.5, 1.5, 0.5])
    advantages = torch.tensor([1.0, 1.0, -1.0, -1.0])
    weights = torch.tensor([2.0, 0.5, 2.0, 0.5])
    expected = weights * _surrogate(ratio, advantages)
    torch.testing.assert_close(expected, torch.tensor([2.4, 0.25, -3.0, -0.4]))
    corrected = apply_correction_to_advantages(advantages, weights)
    torch.testing.assert_close(_surrogate(ratio, corrected), expected)


def test_masked_advantage_dtype():
    advantages = torch.tensor([3.0, math.nan, 4.0], dtype=torch.float16)
    weights = torch.tensor([0.5, 2.0, 0.0])
    result = apply_correction_to_advantages(advantages, weights, torch.tensor([True, False, True]))
    torch.testing.assert_close(result, advantages.new_tensor([1.5, 0.0, 0.0]))


@pytest.mark.parametrize('mode,keep_low', [('geometric', False), ('upper_only', True)])
def test_sequence_filter(mode, keep_low):
    ids = torch.tensor([7, 1, 7, 7, 1, 9, 4, 1, 1])
    mask = torch.tensor([True, True, False, True, True, True, False, False, False])
    delta = torch.tensor([4.0, 3.0, 1e20, 0.25, 3.0, 0.1, math.nan, 1.0, 1.0]).log()
    kept, stats = compute_geometric_sequence_mask(delta, torch.zeros_like(delta), mask, ids, mode=mode)
    assert kept.dtype == torch.bool
    assert kept.tolist() == [True, False, False, True, False, keep_low, False, False, False]
    assert json.loads(json.dumps(stats, allow_nan=False)) == {
        'num_sequences': 4,
        'kept_sequences': 1 + keep_low,
        'rejected_sequences': 2 - keep_low,
        'empty_sequences': 1,
        'rejected_fraction': (2 - keep_low) / 3,
    }


def test_closed_bounds_and_fp64_sum():
    delta = torch.tensor([math.log(0.5), math.log(2.0), 1e9, 3.0, -1e9], dtype=torch.float64)
    kept, _ = compute_geometric_sequence_mask(
        delta, torch.zeros_like(delta), torch.ones(5, dtype=torch.bool), torch.tensor([0, 1, 2, 2, 2])
    )
    assert kept.tolist() == [True, True, False, False, False]


def test_sequence_mask_without_scalar_reads(monkeypatch):
    def unexpected(*args):
        raise AssertionError("sequence diagnostics read a scalar")

    gaps = torch.tensor([1.0, 0.25, 3.0]).log()
    mask = torch.ones_like(gaps, dtype=torch.bool)
    ids = torch.tensor([0, 1, 2])
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "item", unexpected)
        kept, stats = compute_geometric_sequence_mask(gaps, torch.zeros_like(gaps), mask, ids, collect_metrics=False)
    assert kept.tolist() == [True, False, False]
    assert stats == {}


def test_empty_sequences():
    data = torch.zeros(2)
    kept, stats = compute_geometric_sequence_mask(data, data, data.bool(), torch.arange(2))
    assert not kept.any()
    assert stats['empty_sequences'] == 2
    assert stats['rejected_fraction'] == 0.0


def test_extreme_ratios():
    old = torch.tensor([1000.0, -1000.0, math.nan], dtype=torch.float64)
    weights = compute_token_tis_weights(old, torch.zeros_like(old), torch.tensor([True, True, False]), cap=3.0)
    torch.testing.assert_close(weights, torch.tensor([3.0, 0.0, 0.0]))


@pytest.mark.parametrize('bad', [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize('index', [0, 1])
def test_nonfinite_action(bad, index):
    args = [torch.zeros(1), torch.zeros(1), torch.tensor([True])]
    args[index][0] = bad
    with pytest.raises(ValueError, match='finite'):
        compute_token_tis_weights(*args)
    with pytest.raises(ValueError, match='finite'):
        compute_geometric_sequence_mask(*args, torch.tensor([0]))


def test_invalid_options():
    args = (torch.zeros(1), torch.zeros(1), torch.tensor([True]))
    for cap in (0.5, 1.0, math.inf, math.nan):
        with pytest.raises(ValueError, match='cap'):
            compute_token_tis_weights(*args, cap=cap)
    for low, high in [(0, 2), (2, 2), (1, 2), (0.5, 1), (0.5, math.inf)]:
        with pytest.raises(ValueError, match='low'):
            compute_geometric_sequence_mask(*args, torch.tensor([0]), low=low, high=high)
    with pytest.raises(ValueError, match='mode'):
        compute_geometric_sequence_mask(*args, torch.tensor([0]), mode='unknown')


def test_invalid_tensors():
    x = torch.zeros(2)
    mask = x.bool()
    for args in [(x, x[:1], mask), (x, x.double(), mask), (x, x, x), (x.long(), x.long(), mask),
                 (x[None], x[None], mask[None])]:
        with pytest.raises(ValueError):
            compute_token_tis_weights(*args)
        with pytest.raises(ValueError):
            compute_geometric_sequence_mask(*args, torch.arange(2))
    for ids in (x, torch.arange(1)):
        with pytest.raises(ValueError):
            compute_geometric_sequence_mask(x, x, mask, ids)
    for args in [(x, x[:1]), (x, mask), (x, x, x), (x, x, mask[:1])]:
        with pytest.raises(ValueError):
            apply_correction_to_advantages(*args)


def test_ess_scaling_and_zeros():
    weights = torch.tensor([1e308, 1e308, 0.0], dtype=torch.float64)
    assert kish_ess(weights) == 2.0
    assert ess_fraction(weights, 3) == pytest.approx(2 / 3)
    assert kish_ess(torch.zeros(3)) == 0.0
    assert ess_fraction(torch.empty(0), 0) == 0.0
