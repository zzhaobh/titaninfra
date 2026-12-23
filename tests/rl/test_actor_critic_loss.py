"""RED-phase contract for the actor-critic policy+value loss wrapper.

Expected production surface:
``titaninfra.rl.services.actor_critic.loss.ActorCriticLossWrapper`` — a
torchtitan ``Loss`` whose ``Config`` nests the EXISTING clipped policy loss
(``policy_loss: Loss.Config``, e.g. ``GRPOLoss.Config`` — reused unmodified),
a positive finite ``value_coef`` and an optional positive finite
``value_clip_eps``. ``__call__(logits, labels, global_loss_token_counts=None,
*, generator_logprobs, temperature, advantages, loss_mask, values, returns,
old_values)`` returns ``policy_loss + value_coef * value_loss`` where the value
loss is the masked (clipped) squared error over the SAME effective tokens as
the policy loss (``loss_mask & isfinite(generator_logprobs)``) with the SAME
token-mean denominator:

    unclipped:  (values - returns)^2
    clipped:    max((values - returns)^2,
                    (old_values + clamp(values - old_values, +/- eps) - returns)^2)
    value_loss  = sum over effective tokens / global_loss_token_counts
                  (counts None -> the raw sum, mirroring the upstream policy loss)

Positions outside the effective mask (prompt/user/env/padding) contribute
exactly zero loss and zero gradient. ``values``/``returns``/``old_values``
misaligned with ``loss_mask``, non-finite ``returns``/``old_values`` anywhere,
or non-finite ``values`` on an effective token raise ``ValueError`` before any
backward. Non-finite ``values`` at masked positions are excluded before any
arithmetic (no NaN leaks into the loss or the gradient). Metrics add
``value_loss/mean`` (and ``value_loss/clip_frac`` when clipping) on top of the
untouched policy metrics, pre-normalized like the upstream ones.

Hand-computed oracle (V=2, zero logits -> trainer logprob -ln2 per token,
temperature 1): loss_mask=[T,T,T,F], generator_logprobs=[-ln2,-ln2,-ln2,0],
advantages=[0.5,-1.0,2.0,0.0] -> policy surrogate sum -(0.5-1+2) = -1.5,
policy_loss = -1.5/3 = -0.5. returns=[2,2,1,0], old_values=[0,1,0.5,0],
values=[1,0,0.75,9.9]: unclipped value sum 1+4+0.0625 = 5.0625 ->
value_loss = 5.0625/3 = 1.6875; total (coef 2) = -0.5 + 2*1.6875 = 2.875.
With value_clip_eps=0.5 the per-token max picks [2.25, 4.0, 0.0625] (clip
taken on token 0 only) -> value_loss = 6.3125/3, clip_frac = 1/3.

Local-environment note: the upstream torchtitan import chain is not installed
on the editing host; these tests run on a CUDA dev node.
"""

import math

import numpy as np
import pytest
import torch
from torchtitan.rl.trainer.losses.grpo import GRPOLoss

from titaninfra.rl.services.actor_critic.loss import ActorCriticLossWrapper

_LN2 = math.log(2.0)
_T = 4
_VOCAB = 2

_MASK = [True, True, True, False]
_GEN_LOGPROBS = [-_LN2, -_LN2, -_LN2, 0.0]
_ADVANTAGES = [0.5, -1.0, 2.0, 0.0]
_RETURNS = [2.0, 2.0, 1.0, 0.0]
_OLD_VALUES = [0.0, 1.0, 0.5, 0.0]
_VALUES = [1.0, 0.0, 0.75, 9.9]


def _loss(*, value_coef=2.0, value_clip_eps=None, clip_eps=0.2) -> ActorCriticLossWrapper:
    return ActorCriticLossWrapper.Config(
        policy_loss=GRPOLoss.Config(clip_eps=clip_eps, global_vocab_size=_VOCAB),
        value_coef=value_coef,
        value_clip_eps=value_clip_eps,
    ).build()


def _call(loss, *, values=_VALUES, returns=_RETURNS, old_values=_OLD_VALUES,
          counts=3.0, gen_logprobs=_GEN_LOGPROBS, loss_mask=_MASK,
          advantages=_ADVANTAGES):
    t = len(loss_mask)
    logits = torch.zeros(t, _VOCAB)
    labels = torch.ones(t, dtype=torch.int64)
    counts_tensor = None if counts is None else torch.tensor(counts)
    return loss(
        logits,
        labels,
        counts_tensor,
        generator_logprobs=torch.tensor(gen_logprobs, dtype=torch.float32),
        temperature=torch.ones(t),
        advantages=torch.tensor(advantages, dtype=torch.float32),
        loss_mask=torch.tensor(loss_mask),
        values=torch.tensor(values, dtype=torch.float32),
        returns=torch.tensor(returns, dtype=torch.float32),
        old_values=torch.tensor(old_values, dtype=torch.float32),
    )


# ---------------------------------------------------------------------------
# Config validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad", (0.0, -1.0, float("nan"), float("inf"), "0.5", True))
def test_config_rejects_non_positive_or_non_finite_value_coef(bad):
    with pytest.raises((ValueError, TypeError)):
        ActorCriticLossWrapper.Config(
            policy_loss=GRPOLoss.Config(clip_eps=0.2, global_vocab_size=_VOCAB),
            value_coef=bad,
        )


@pytest.mark.parametrize("bad", (0.0, -0.5, float("nan"), float("inf"), "0.2", True))
def test_config_rejects_bad_value_clip_eps(bad):
    with pytest.raises((ValueError, TypeError)):
        ActorCriticLossWrapper.Config(
            policy_loss=GRPOLoss.Config(clip_eps=0.2, global_vocab_size=_VOCAB),
            value_coef=1.0,
            value_clip_eps=bad,
        )


def test_config_accepts_none_clip_and_rejects_a_non_loss_policy():
    config = ActorCriticLossWrapper.Config(
        policy_loss=GRPOLoss.Config(clip_eps=0.2, global_vocab_size=_VOCAB),
        value_coef=1.0,
        value_clip_eps=None,
    )
    assert config.value_clip_eps is None
    with pytest.raises((ValueError, TypeError)):
        ActorCriticLossWrapper.Config(policy_loss="not-a-loss", value_coef=1.0)


# ---------------------------------------------------------------------------
# Hand-computed loss values
# ---------------------------------------------------------------------------


def test_unclipped_value_loss_and_total_are_hand_computed():
    total, metrics = _call(_loss(value_coef=2.0))
    # policy: ratios exactly 1 at effective tokens -> -(0.5 - 1.0 + 2.0)/3 = -0.5
    # value:  (1 + 4 + 0.0625)/3 = 1.6875; total = -0.5 + 2 * 1.6875 = 2.875
    assert metrics["value_loss/mean"].item() == pytest.approx(1.6875, rel=1e-6)
    assert total.item() == pytest.approx(2.875, rel=1e-6)
    assert "loss/mean" in metrics  # untouched policy metrics pass through


def test_clipped_value_loss_picks_the_pessimistic_branch_per_token():
    total, metrics = _call(_loss(value_coef=2.0, value_clip_eps=0.5))
    # token0: unclipped (1-2)^2=1.0 vs clipped (0.5-2)^2=2.25 -> 2.25 (clip taken)
    # token1: unclipped (0-2)^2=4.0 vs clipped (0.5-2)^2=2.25 -> 4.0
    # token2: inside the clip range -> 0.0625
    assert metrics["value_loss/mean"].item() == pytest.approx(6.3125 / 3, rel=1e-6)
    assert metrics["value_loss/clip_frac"].item() == pytest.approx(1 / 3, rel=1e-6)
    assert total.item() == pytest.approx(-0.5 + 2 * (6.3125 / 3), rel=1e-6)


def test_policy_term_is_the_existing_clipped_surrogate():
    # ratio = exp(-ln2 + ln3) = 1.5 -> clipped to 1.2 -> min(1.5, 1.2) = 1.2.
    total, _ = _call(
        _loss(value_coef=1.0),
        values=[0.5, 7.7],
        returns=[0.5, 0.0],
        old_values=[0.5, 0.0],
        counts=1.0,
        gen_logprobs=[-math.log(3.0), 0.0],
        loss_mask=[True, False],
        advantages=[1.0, 0.0],
    )
    assert total.item() == pytest.approx(-1.2, rel=1e-6)


def test_token_mean_without_global_counts_is_the_masked_sum():
    total, metrics = _call(_loss(value_coef=2.0), counts=None)
    # counts None mirrors the upstream policy loss: the masked SUM, not a mean.
    assert metrics["value_loss/mean"].item() == pytest.approx(5.0625, rel=1e-6)
    assert total.item() == pytest.approx(-1.5 + 2 * 5.0625, rel=1e-6)


def test_one_dimensional_global_counts_normalize_like_the_policy_loss():
    total, _ = _call(_loss(value_coef=2.0), counts=[3.0])
    assert total.item() == pytest.approx(2.875, rel=1e-6)


# ---------------------------------------------------------------------------
# Masking: user/env/padding positions carry no value loss or gradient
# ---------------------------------------------------------------------------


def test_masked_positions_do_not_affect_the_loss():
    baseline, _ = _call(_loss(value_coef=2.0))
    changed, _ = _call(
        _loss(value_coef=2.0),
        values=[1.0, 0.0, 0.75, -123.0],
        returns=[2.0, 2.0, 1.0, 55.0],
        old_values=[0.0, 1.0, 0.5, 77.0],
    )
    assert changed.item() == pytest.approx(baseline.item(), rel=1e-6)


def test_value_gradient_flows_only_through_effective_value_predictions():
    values = torch.tensor(_VALUES, dtype=torch.float32, requires_grad=True)
    loss = _loss(value_coef=2.0)
    t = len(_MASK)
    total, _ = loss(
        torch.zeros(t, _VOCAB),
        torch.ones(t, dtype=torch.int64),
        torch.tensor(3.0),
        generator_logprobs=torch.tensor(_GEN_LOGPROBS, dtype=torch.float32),
        temperature=torch.ones(t),
        advantages=torch.tensor(_ADVANTAGES, dtype=torch.float32),
        loss_mask=torch.tensor(_MASK),
        values=values,
        returns=torch.tensor(_RETURNS, dtype=torch.float32),
        old_values=torch.tensor(_OLD_VALUES, dtype=torch.float32),
    )
    total.backward()
    # d total / d values[i] = value_coef * 2 * (v_i - r_i) / 3 on effective tokens.
    expected = [2.0 * 2 * (1.0 - 2.0) / 3, 2.0 * 2 * (0.0 - 2.0) / 3, 2.0 * 2 * (0.75 - 1.0) / 3, 0.0]
    np.testing.assert_allclose(values.grad.numpy(), expected, rtol=1e-6)


def test_non_finite_values_at_masked_positions_are_excluded_everywhere():
    values = torch.tensor([1.0, 0.0, 0.75, float("nan")], dtype=torch.float32, requires_grad=True)
    loss = _loss(value_coef=2.0)
    t = len(_MASK)
    total, metrics = loss(
        torch.zeros(t, _VOCAB),
        torch.ones(t, dtype=torch.int64),
        torch.tensor(3.0),
        generator_logprobs=torch.tensor(_GEN_LOGPROBS, dtype=torch.float32),
        temperature=torch.ones(t),
        advantages=torch.tensor(_ADVANTAGES, dtype=torch.float32),
        loss_mask=torch.tensor(_MASK),
        values=values,
        returns=torch.tensor(_RETURNS, dtype=torch.float32),
        old_values=torch.tensor(_OLD_VALUES, dtype=torch.float32),
    )
    assert torch.isfinite(total)
    assert metrics["value_loss/mean"].item() == pytest.approx(1.6875, rel=1e-6)
    total.backward()
    assert torch.isfinite(values.grad).all()
    assert values.grad[3] == 0.0


# ---------------------------------------------------------------------------
# Loud failures: non-finite and misaligned inputs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("position", (0, 1, 2))
def test_non_finite_values_on_effective_tokens_raise(position):
    values = list(_VALUES)
    values[position] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        _call(_loss(), values=values)


@pytest.mark.parametrize("field", ("returns", "old_values"))
def test_non_finite_returns_or_old_values_raise_even_at_masked_positions(field):
    kwargs = {field: [2.0, 2.0, 1.0, float("inf")]}
    with pytest.raises(ValueError, match="finite"):
        _call(_loss(), **kwargs)


@pytest.mark.parametrize("field", ("values", "returns", "old_values"))
def test_misaligned_value_tensors_raise(field):
    kwargs = {field: [0.0, 0.0, 0.0]}  # loss_mask has 4 positions
    with pytest.raises(ValueError, match="align"):
        _call(_loss(), **kwargs)


# ---------------------------------------------------------------------------
# Batcher -> loss wiring: the packed loss_kwargs feed the wrapper directly
# ---------------------------------------------------------------------------


def test_packed_microbatch_loss_kwargs_drive_the_wrapper():
    from torchtitan.rl.rollout.types import RolloutTurnID

    from titaninfra.rl.services.actor_critic.batcher import ActorCriticBatcher
    from titaninfra.rl.training import ActorCriticTrainingSample

    sample = ActorCriticTrainingSample(
        min_policy_version=0,
        max_policy_version=0,
        rollout_id=RolloutTurnID(group_id=0, rollout_id=0, turn_id=0),
        token_ids=np.array([10, 11, 12, 13], dtype=np.int64),
        loss_mask=np.array([False, False, True, True]),
        logprobs=np.array([0.0, 0.0, -0.2, -0.3], dtype=np.float32),
        advantage=np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32),
        rewards=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        terminated=True,
        returns=np.array([0.0, 0.0, 0.5, 2.0], dtype=np.float32),
        old_values=np.array([0.0, 0.0, 0.1, 0.4], dtype=np.float32),
    )
    batcher = ActorCriticBatcher.Config(rdma_min_tensor_bytes=None).build(
        num_tokens_per_microbatch_per_dp_rank=8,
        max_context_length=8,
        num_prompts_per_train_step=1,
        dp_degree=1,
        pad_id=0,
        temperature=1.0,
    )
    microbatch = batcher._pack_training_samples([sample])
    loss_kwargs = microbatch.as_input_dict()["loss_kwargs"]

    loss = _loss(value_coef=2.0)
    values = torch.tensor([9.0, 0.6, 2.5, 0.0, 0.0, 0.0, 0.0, 0.0])
    total, metrics = loss(
        torch.zeros(8, 16),  # wide enough for the sample's token ids (<= 13)
        microbatch.labels,
        torch.tensor(2.0),
        values=values,
        **loss_kwargs,
    )
    # The value part by hand: effective rows 1 and 2 (loss_mask[1:] of the
    # sample), value_loss = ((0.6 - 0.5)^2 + (2.5 - 2.0)^2) / 2 = 0.13.
    assert metrics["value_loss/mean"].item() == pytest.approx(0.13, rel=1e-5)
    # And the identical call with manually sliced tensors agrees exactly.
    manual, _ = loss(
        torch.zeros(8, 16),
        microbatch.labels,
        torch.tensor(2.0),
        generator_logprobs=microbatch.generator_logprobs,
        temperature=microbatch.temperature,
        advantages=microbatch.advantages,
        loss_mask=microbatch.loss_mask,
        values=values,
        returns=microbatch.returns,
        old_values=microbatch.old_values,
    )
    assert total.item() == manual.item()


@pytest.mark.parametrize("counts", [[3.0, 0.0], [[3.0]], []])
def test_critic_refuses_extra_or_missing_policy_denominators(counts):
    with pytest.raises(ValueError, match="global_loss_token_counts has an unsupported shape"):
        _call(_loss(), counts=counts)
