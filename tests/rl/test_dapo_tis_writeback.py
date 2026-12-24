"""Check the packed TIS write-back and DAPO loss together."""

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
from torchtitan.rl.trainer.losses.dapo import DAPOLoss

from titaninfra.config import DAPOConfig, TISConfig
from titaninfra.rl.services.old_policy import run_tis_correction_writeback
from titaninfra.rl.services.trainer import _default_loss_config


@dataclass(frozen=True)
class _Batch:
    global_loss_token_counts: torch.Tensor
    global_routing_token_counts: torch.Tensor


@pytest.mark.parametrize("replace_denominator", [True, False], ids=["frozen-old", "behavior-ablation"])
@pytest.mark.parametrize("collect_metrics", [True, False])
def test_dapo_loss_and_gradient_after_tis_writeback(replace_denominator, collect_metrics):
    tis = TISConfig(cap=1.5, mask_low=0.5, mask_high=3.0, replace_denominator=replace_denominator)
    config = DAPOConfig(name="dapo", group_size=2, num_prompts_per_step=1, tis=tis)
    # TIS owns a chunk wrapper even for one chunk. Here logits have already been projected.
    wrapper = _default_loss_config(config, global_vocab_size=2)
    assert wrapper.num_chunks == 1
    loss_fn = DAPOLoss(wrapper.loss_fn)

    prob = torch.tensor([0.35, 0.42, 0.39, 0.60, 0.12, 0.60])
    temperature = torch.full_like(prob, 0.5)
    logits = (torch.stack((prob, 1 - prob), dim=-1).log() * temperature[:, None]).requires_grad_()
    old = (prob / torch.tensor([1.0, 1.24, 0.70, 1.10, 1.0, 1.0])).log().requires_grad_()
    behavior = old.detach() - torch.tensor([1.0, 2.0, 1.25, 0.8, 0.25, 1.0]).log()
    behavior[-1] = float("nan")
    raw_advantages = torch.tensor([9.0, 2.0, -3.0, -1.0, 4.0, 8.0], requires_grad=True)
    mb = SimpleNamespace(
        generator_logprobs=behavior,
        loss_mask=torch.tensor([False, True, True, True, True, True]),
        loss_token_counts=torch.tensor([4]),
        advantages=raw_advantages,
    )
    batch = _Batch(mb.loss_token_counts.clone(), torch.tensor([6]))
    engine = SimpleNamespace(
        forward_old_logprobs=lambda **kwargs: [[old]],
        parallelism_context=SimpleNamespace(dp_enabled=False),
    )

    corrected, metrics = run_tis_correction_writeback(engine, [[mb]], batch, tis, collect_metrics=collect_metrics)
    assert bool(metrics) is collect_metrics
    assert mb.loss_mask.tolist() == [False, True, True, True, False, False]
    assert batch.global_loss_token_counts.item() == 4
    assert corrected.global_loss_token_counts.item() == mb.loss_token_counts.item() == 3
    assert corrected.global_routing_token_counts is batch.global_routing_token_counts
    expected_denominator = old.detach() if replace_denominator else behavior
    torch.testing.assert_close(mb.generator_logprobs, expected_denominator, rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(mb.advantages, torch.tensor([0.0, 3.0, -3.75, -0.8, 0.0, 0.0]))
    assert not mb.generator_logprobs.requires_grad
    assert not mb.advantages.requires_grad

    loss, _ = loss_fn(
        logits,
        torch.zeros_like(prob, dtype=torch.long),
        global_loss_token_counts=corrected.global_loss_token_counts,
        generator_logprobs=mb.generator_logprobs,
        loss_mask=mb.loss_mask,
        temperature=temperature,
        advantages=mb.advantages,
    )
    loss.backward()

    # Only the selected branch contributes to d(loss)/d(log p). With frozen old,
    # the positive action at 1.24 stays live and the negative action at 0.70 clips.
    # With behavior, their ratios are 2.48 and 0.875, reversing the active branches.
    # The 2.48 uses the raw ratio of 2.0; TIS caps only the advantage multiplier.
    if replace_denominator:
        terms = [-1.24 * 3.0, 0.80 * 3.75, 1.10 * 0.8]
        slopes = [0.0, terms[0], 0.0, terms[2], 0.0, 0.0]
    else:
        terms = [-1.28 * 3.0, 0.875 * 3.75, 0.88 * 0.8]
        slopes = [0.0, 0.0, terms[1], terms[2], 0.0, 0.0]
    assert loss.item() == pytest.approx(sum(terms) / 3, abs=1e-6)
    d_logp_d_logit0 = (1 - prob) / temperature
    grad0 = torch.tensor(slopes) * d_logp_d_logit0 / 3
    torch.testing.assert_close(logits.grad, torch.stack((grad0, -grad0), dim=-1), rtol=1e-6, atol=1e-7)
    assert old.grad is None and raw_advantages.grad is None
