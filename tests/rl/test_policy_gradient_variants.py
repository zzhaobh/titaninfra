# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU tests for CISPO, IcePop and DPPO config inheritance and loss wiring."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
from pydantic import ValidationError

from titaninfra.config import AsyncConfig, CISPOConfig, DPPOConfig, IcePopConfig, PipelinedConfig, TISConfig
from titaninfra.rl.algorithms import advantages_for_groups
from titaninfra.rl.services.trainer import _default_loss_config

_LOSS_META = [
    (
        CISPOConfig,
        "titaninfra.config",
        "titaninfra.rl.backends.policy_gradient",
        "CISPOLoss",
        {"max_ratio": 2.0},
        {"max_ratio": 1.0},
    ),
    (
        IcePopConfig,
        "titaninfra.config",
        "titaninfra.rl.backends.policy_gradient",
        "IcePopLoss",
        {"ratio_mask_low": 0.5, "ratio_mask_high": 5.0},
        {"ratio_mask_low": 0.4, "ratio_mask_high": 4.0},
    ),
    (
        DPPOConfig,
        "titaninfra.config",
        "titaninfra.rl.backends.policy_gradient",
        "DPPOLoss",
        {"divergence_threshold": 0.2, "max_ratio": 5.0},
        {"divergence_threshold": 0.15, "max_ratio": 4.0},
    ),
]


def _load_cls(module_name: str, attr: str):
    import importlib

    return getattr(importlib.import_module(module_name), attr)


def _make_config(cls, **overrides):
    base = {"group_size": 4, "num_prompts_per_step": 2}
    base.update(overrides)
    return cls(**base)


@pytest.mark.parametrize("cls,config_mod,loss_mod,loss_name,defaults,custom", _LOSS_META)
def test_config_strict_validation(cls, config_mod, loss_mod, loss_name, defaults, custom):
    assert _load_cls(config_mod, cls.__name__) is cls
    cfg = _make_config(cls, **custom)
    assert cfg.group_size == 4 and cfg.num_prompts_per_step == 2
    assert cfg.loss_reduction == "token_mean" and cfg.kl_coef == 0.0
    assert cfg.tis is None and cfg.off_policy_correction is None
    assert cfg.expert_replay.enabled is False
    for k, v in custom.items():
        assert getattr(cfg, k) == v

    bad_common = [
        {"group_size": 1},
        {"group_size": True},
        {"group_size": 2.0},
        {"num_prompts_per_step": 0},
        {"num_prompts_per_step": False},
        {"num_loss_chunks": 0},
        {"num_loss_chunks": True},
        {"kl_coef": 0.1},
        {"kl_coef": False},
        {"normalize_advantage": 1},
        {"advantage_epsilon": 0},
        {"advantage_epsilon": float("nan")},
        {"advantage_epsilon": "1e-6"},
        {"loss_reduction": "sequence_mean"},
        {"tis": TISConfig()},
        {"tis": {"cap": 2.0}},
        {"off_policy_correction": "ppo_clip"},
        {"clip_epsilon": 0.2},
        {"unexpected_field": 1},
    ]
    for bad in bad_common:
        with pytest.raises(ValidationError):
            _make_config(cls, **bad)

    with pytest.raises(ValidationError):
        _make_config(cls, expert_replay={"enabled": True, "num_hidden_layers": 4, "top_k": 2, "num_experts": 8})


@pytest.mark.parametrize("bad", [
    {"max_ratio": 0.9},
    {"max_ratio": float("inf")},
])
def test_cispo_specific_bounds(bad):
    with pytest.raises(ValidationError):
        _make_config(CISPOConfig, **bad)


@pytest.mark.parametrize("low,high,ok", [
    (0.5, 5.0, True),
    (1.0, 1.0, True),
    (0.0, 5.0, False),
    (1.2, 5.0, False),
    (0.8, 0.5, False),
])
def test_icepop_band_bounds(low, high, ok):
    if ok:
        cfg = _make_config(IcePopConfig, ratio_mask_low=low, ratio_mask_high=high)
        assert (cfg.ratio_mask_low, cfg.ratio_mask_high) == (low, high)
    else:
        with pytest.raises(ValidationError):
            _make_config(IcePopConfig, ratio_mask_low=low, ratio_mask_high=high)


def test_dppo_specific_bounds():
    with pytest.raises(ValidationError):
        _make_config(DPPOConfig, divergence_threshold=0)
    with pytest.raises(ValidationError):
        _make_config(DPPOConfig, max_ratio=0.5)


@pytest.mark.parametrize("cls,_,loss_mod,loss_name,defaults,custom", _LOSS_META)
def test_loss_config_and_advantage_dispatch(cls, _, loss_mod, loss_name, defaults, custom):
    from torchtitan.components.loss import ChunkedLossWrapper

    loss_cls = _load_cls(loss_mod, loss_name)
    cfg = _make_config(cls, **custom)
    loss_cfg = _default_loss_config(cfg, global_vocab_size=128)
    assert isinstance(loss_cfg, loss_cls.Config)
    assert type(loss_cfg.build()) is loss_cls
    assert loss_cfg.global_vocab_size == 128
    for k, v in custom.items():
        assert getattr(loss_cfg, k) == v

    chunked = _make_config(cls, num_loss_chunks=3, **custom)
    wrapped = _default_loss_config(chunked, global_vocab_size=128)
    assert isinstance(wrapped, ChunkedLossWrapper.Config)
    assert wrapped.num_chunks == 3
    assert isinstance(wrapped.loss_fn, loss_cls.Config)

    group = SimpleNamespace(
        group_id="g",
        rollouts=[SimpleNamespace(reward=SimpleNamespace(reward=x)) for x in (1.0, 2.0, 4.0, 5.0)],
    )
    adv = advantages_for_groups([group], cfg)
    assert len(adv) == 1 and adv[0] is not None and len(adv[0]) == 4
    assert sum(adv[0]) == pytest.approx(0.0)


def _run_loss(algorithm, ratios, advantages, p_values, *, nan_indices=(), global_count=None):
    loss_cfg = _default_loss_config(algorithm, global_vocab_size=2)
    fn = loss_cfg.build()

    n = len(ratios)
    p = torch.tensor(p_values, dtype=torch.float32)
    q = p / torch.tensor(ratios, dtype=torch.float32)
    assert bool((q <= 1.0 + 1e-6).all()), "test fixture requires q = p/r <= 1"
    logit_gap = torch.log(p / (1.0 - p))
    logits = torch.zeros(n, 2, dtype=torch.float32)
    logits[:, 0] = logit_gap
    logits.requires_grad_(True)
    labels = torch.zeros(n, dtype=torch.long)
    gen_lp = torch.log(q)
    for idx in nan_indices:
        gen_lp[idx] = float("nan")
    n_valid = n - len(nan_indices) if global_count is None else global_count
    loss, metrics = fn(
        logits,
        labels,
        torch.tensor(float(n_valid), dtype=torch.float32),
        generator_logprobs=gen_lp,
        temperature=torch.ones(n),
        advantages=torch.tensor(advantages, dtype=torch.float32),
        loss_mask=torch.ones(n, dtype=torch.bool),
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(logits.grad).all()
    return loss.detach(), logits.grad.detach(), metrics, fn


def test_cispo_truncates_weight_without_zeroing_gradient():
    ratios = [0.8, 1.0, 3.0]
    p = [0.2, 0.2, 0.2]
    adv = [1.0, 1.0, 1.0]
    loss, grad, metrics, _ = _run_loss(_make_config(CISPOConfig, max_ratio=2.0), ratios, adv, p)
    weights = [0.8, 1.0, 2.0]
    expected = sum(-a * w * math.log(pi) for a, w, pi in zip(adv, weights, p, strict=True)) / 3.0
    assert loss.item() == pytest.approx(expected, rel=1e-5)
    for i in range(3):
        assert torch.count_nonzero(grad[i]).item() > 0, f"CISPO token {i} must keep gradient"
    assert "loss/ratio_truncated_frac" in metrics
    assert metrics["loss/ratio_truncated_frac"].item() == pytest.approx(1.0 / 3.0, rel=1e-5)


def test_icepop_masks_band_on_p_over_q_not_old_over_q():
    # Interior band ratios avoid float32 exp(log_ratio) rounding exactly at 0.5/5.0.
    ratios = [0.25, 0.8, 1.0, 4.0, 6.0]
    p = [0.1, 0.2, 0.2, 0.2, 0.2]
    adv = [1.0] * 5
    loss, grad, metrics, _ = _run_loss(_make_config(IcePopConfig), ratios, adv, p)
    weights = [0.0, 0.8, 1.0, 4.0, 0.0]
    expected = sum(-a * w * math.log(pi) for a, w, pi in zip(adv, weights, p, strict=True)) / 5.0
    assert loss.item() == pytest.approx(expected, rel=1e-5)
    assert torch.count_nonzero(grad[0]).item() == 0
    assert torch.count_nonzero(grad[4]).item() == 0
    for i in (1, 2, 3):
        assert torch.count_nonzero(grad[i]).item() > 0
    assert metrics["loss/ratio_masked_frac"].item() == pytest.approx(2.0 / 5.0, rel=1e-5)

    # Token 0 has p=0.1, q=0.4 -> p/q=0.25 (outside band). Choose a separate
    # frozen-old policy logprob o with old=0.35: old/q=0.875 lies inside the
    # band. IcePop still masks token 0 because its mask reads p/q, proving it
    # is not TIS's old/q decoupled mask.
    old_over_q = 0.35 / 0.4
    assert 0.5 <= old_over_q <= 5.0
    fn = _default_loss_config(_make_config(IcePopConfig), global_vocab_size=2)
    icepop_loss = _load_cls("titaninfra.rl.backends.policy_gradient", "IcePopLoss")(fn)
    lw = icepop_loss.log_token_weight(
        log_ratio=torch.tensor([math.log(0.25)]),
        advantages=torch.tensor([1.0]),
        trainer_logprobs=torch.tensor([math.log(0.1)]),
    )
    assert torch.isneginf(lw).all()


def test_dppo_trust_region_drops_and_ratio_cap_keeps_gradient():
    # Token 0: A=+1, p-q=+0.3 (>0.2) -> dropped.
    # Token 1: A=+1, p=0.05, q=0.01 -> ratio=5, p-q=0.04 -> kept with w=5.
    # Token 2: A=-1, q-p=0.3 (move against A) -> dropped.
    # Token 3: A=-1, p=0.3, q=0.01 -> ratio=30 capped to max_ratio=5 -> kept w=5.
    ratios = [2.5, 5.0, 0.25, 30.0]
    p = [0.5, 0.05, 0.1, 0.3]
    adv = [1.0, 1.0, -1.0, -1.0]
    loss, grad, metrics, _ = _run_loss(
        _make_config(DPPOConfig, divergence_threshold=0.2, max_ratio=5.0), ratios, adv, p
    )
    expected = (-1.0 * 5.0 * math.log(0.05) + 1.0 * 5.0 * math.log(0.3)) / 4.0
    assert loss.item() == pytest.approx(expected, rel=1e-5)
    assert torch.count_nonzero(grad[0]).item() == 0
    assert torch.count_nonzero(grad[2]).item() == 0
    assert torch.count_nonzero(grad[1]).item() > 0
    assert torch.count_nonzero(grad[3]).item() > 0
    assert metrics["loss/trust_region_dropped_frac"].item() == pytest.approx(0.5, rel=1e-5)


def test_nonfinite_generator_logprobs_excluded_from_loss_and_gradient():
    ratios = [1.0, 1.5]
    p = [0.2, 0.2]
    adv = [1.0, 1.0]
    loss, grad, _, _ = _run_loss(
        _make_config(CISPOConfig), ratios, adv, p, nan_indices=(1,), global_count=1
    )
    assert torch.count_nonzero(grad[1]).item() == 0
    assert loss.item() == pytest.approx(-1.0 * 1.0 * math.log(0.2), rel=1e-5)


@pytest.mark.parametrize("cls,_,loss_mod,loss_name,defaults,custom", _LOSS_META)
@pytest.mark.parametrize(
    "schedule",
    [
        PipelinedConfig(max_policy_age=0, overlap="dcp_save"),
        AsyncConfig(stale_policy="wait"),
        AsyncConfig(stale_policy="drop"),
        AsyncConfig(stale_policy="correct"),
    ],
    ids=["pipeline-age0", "fifo-wait", "fifo-drop", "fifo-correct"],
)
def test_rl_config_union_and_sync_schedule_gate(cls, _, loss_mod, loss_name, defaults, custom, schedule):
    from examples.rl.kimi_dr_grpo import build_config
    from titaninfra.config import RLConfig

    base = build_config()
    algorithm = _make_config(cls, **custom)
    data = base.model_dump()
    data["algorithm"] = algorithm
    data["train"]["global_batch_size"] = algorithm.group_size * algorithm.num_prompts_per_step
    with pytest.raises(ValueError, match="expert_replay"):
        RLConfig(**data)
    data["algorithm"] = algorithm.model_copy(update={"expert_replay": base.algorithm.expert_replay})
    recipe = RLConfig(**data)
    assert type(recipe.algorithm) is cls
    restored = RLConfig.model_validate_json(recipe.model_dump_json())
    assert type(restored.algorithm) is cls

    bad_schedule = dict(data)
    bad_schedule["schedule"] = schedule
    reason = f"{algorithm.name} requires a synchronous schedule"
    if isinstance(schedule, AsyncConfig) and schedule.stale_policy == "correct":
        reason = "stale_policy='correct' requires algorithm.off_policy_correction or algorithm.tis"
    with pytest.raises(ValidationError) as error:
        RLConfig(**bad_schedule)
    assert [(item["loc"], item["msg"]) for item in error.value.errors()] == [((), f"Value error, {reason}")]


@pytest.mark.parametrize("cls", [CISPOConfig, IcePopConfig, DPPOConfig])
def test_split_policy_losses_share_global_counts_and_ignore_invalid_tokens(cls):
    """Both slices use the global token count, including an entirely masked slice."""
    loss_fn = _default_loss_config(_make_config(cls), global_vocab_size=2).build()
    logits = torch.tensor([[0.0, 0.0]] * 4, requires_grad=True)
    inputs = {
        "labels": torch.zeros(4, dtype=torch.long),
        "temperature": torch.ones(4),
        "generator_logprobs": torch.tensor([math.log(0.5), math.log(0.5), float("nan"), -100.0]),
        "advantages": torch.tensor([1.0, -0.5, 2.0, 2.0]),
        "loss_mask": torch.tensor([True, True, True, False]),
    }
    counts = torch.tensor([2], dtype=torch.long)

    def call(indices):
        return loss_fn(
            logits[indices], global_loss_token_counts=counts,
            **{key: value[indices] for key, value in inputs.items()},
        )

    full, metrics = call(slice(None))
    pieces = [call(slice(0, 1)), call(slice(1, 2)), call(slice(2, 4))]
    total = sum(part for part, _ in pieces)
    assert full.item() == pytest.approx(math.log(2.0) / 4)
    assert pieces[-1][0].item() == 0
    torch.testing.assert_close(total, full)
    for key, value in metrics.items():
        observed = [chunk[key] for _, chunk in pieces]
        combined = max(observed) if key.endswith("/max") else sum(observed)
        torch.testing.assert_close(combined, value)
    (split_grad,) = torch.autograd.grad(total, logits)
    (full_grad,) = torch.autograd.grad(full, logits)
    torch.testing.assert_close(split_grad, full_grad)
    assert torch.count_nonzero(full_grad[2:]) == 0


@pytest.mark.parametrize(
    "cls,active",
    [
        (CISPOConfig, [0, 1, 2, 3, 4, 5]),
        (IcePopConfig, [0, 1, 4, 5]),
        (DPPOConfig, [1, 3, 4, 5]),
    ],
)
def test_unmetered_policy_loss_preserves_weights_and_chunk_gradients(monkeypatch, cls, active):
    from unittest.mock import Mock

    from torchtitan.components.loss import ChunkedLossWrapper

    from titaninfra.rl.backends import policy_gradient

    calls = []
    compute = policy_gradient.compute_logprobs

    def observe(*args, **kwargs):
        calls.append(kwargs["return_entropy"])
        return compute(*args, **kwargs)

    monkeypatch.setattr(policy_gradient, "compute_logprobs", observe)
    normalize = Mock(wraps=policy_gradient._normalize)
    monkeypatch.setattr(policy_gradient, "_normalize", normalize)
    # Ratios and signed moves exercise the two rejection rules and a kept, capped ratio.
    # The final chunk has no live token after the generator and explicit masks.
    p = torch.tensor([0.5, 0.05, 0.1, 0.3, 0.2, 0.2, 0.2, 0.2])
    ratio = torch.tensor([2.5, 4.0, 0.25, 30.0, 0.9, 4.0, float("nan"), 1.0])
    temperature = torch.full((8,), 0.75)
    inputs = dict(
        generator_logprobs=(p / ratio).log(),
        temperature=temperature,
        advantages=torch.tensor([1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0]),
        loss_mask=torch.tensor([True] * 7 + [False]),
    )

    def run(chunks, count, **options):
        algorithm = _make_config(cls, num_loss_chunks=chunks)
        fn = _default_loss_config(algorithm, global_vocab_size=2, **options).build()
        hidden = torch.stack((p.logit() * temperature, torch.zeros_like(p)), dim=1).requires_grad_()
        head = torch.nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            head.weight.copy_(torch.eye(2))
        if chunks > 1:
            assert isinstance(fn, ChunkedLossWrapper)
            fn.set_lm_head(head)
        loss, metrics = fn(hidden if chunks > 1 else head(hidden), torch.zeros(8, dtype=torch.long), count, **inputs)
        loss.backward()
        return (loss.detach(), hidden.grad, head.weight.grad), metrics

    reference = None
    count = torch.tensor([6])
    for chunks in (1, 4):
        calls.clear()
        baseline, full = run(chunks, count)
        normalize.reset_mock()
        result, metrics = run(chunks, count, collect_metrics=False)
        assert calls == [True] * chunks + [False] * chunks
        assert normalize.call_count == chunks  # Only the training loss uses the global denominator.
        assert "trainer/entropy/mean" in full and "bit_wise/logprob_diff/max" in full
        assert metrics.keys() == {"loss/mean"} and not metrics["loss/mean"].requires_grad
        assert torch.equal(metrics["loss/mean"], result[0])
        assert result[1].abs().sum(dim=1).nonzero().flatten().tolist() == active
        torch.testing.assert_close(result, baseline, rtol=0, atol=0)
        if reference is None:
            reference = result
        else:
            torch.testing.assert_close(result, reference)
    with pytest.raises(ValueError, match="global_loss_token_counts"):
        run(1, torch.tensor([6, 1]), collect_metrics=False)
