"""Ordinary Grain freezes real decoder owners before native AdamW is constructed."""

import math

import pytest
import torch

from tests.conftest import make_test_model_config, make_test_train_config
from tests.grain_train_support import recipe
from tests.training_controls import build_ordinary_config
from titaninfra.config._grain import supports_grain_adamw_freeze, validate_grain_decoder
from titaninfra.engine._pretrain_helpers import _build_optimizer_config
from titaninfra.engine.pretrain import build_model_spec
from titaninfra.engine.vision_optimizer import bind_trainable_clipping


def _model(name="qwen3/debugmodel", **options):
    return make_test_model_config(name=name, attn_mask_type="block_causal", **options)


def _train(*patterns):
    return recipe(
        steps=3,
        seq_len=64,
        freeze_params=list(patterns),
        optimizer={"implementation": "for-loop"},
        scheduler={"warmup_steps": 0},
    )


@pytest.mark.parametrize(
    "name,backend,pattern,tied",
    [
        ("qwen2_5/debugmodel", "flex", "tok_embeddings", False),
        ("qwen3/0.6B", "varlen", "tok_embeddings|lm_head", True),
        ("llama3/1B", "flex", "tok_embeddings|lm_head", True),
    ],
)
def test_freeze_applies_at_the_complete_decoder_and_preserves_aliases(name, backend, pattern, tied):
    model = _model(name, attn_backend=backend)
    train = _train(pattern, r"(?i)^LAYERS\.0\.ATTENTION_NORM\.weight$")
    assert validate_grain_decoder(model, train, world_size=2) == "dense"
    cfg = build_ordinary_config(model, train)
    with torch.device("meta"):
        target = cfg.model.build()
    owner = target._target_ownership
    assert not owner.legacy_zero_lr and not owner.draft_only
    assert [rule for rule, _ in owner.matches] == train.freeze_params
    assert (target.lm_head.weight is target.tok_embeddings.weight) is tied
    assert not target.tok_embeddings.weight.requires_grad
    assert target.lm_head.weight.requires_grad is not tied
    assert not target.layers["0"].attention_norm.weight.requires_grad
    assert target.layers["1"].attention_norm.weight.requires_grad
    assert (
        owner.frozen_parameters
        == target.tok_embeddings.weight.numel() + target.layers["0"].attention_norm.weight.numel()
    )
    container = cfg.optim.optimizer.build(model_parts=[target])
    owner.verify([target], container)
    (leaf,) = container.optimizers
    (group,) = leaf.param_groups
    assert group["lr"] == train.optimizer.lr
    assert tuple(group["param_names"]) == owner.trainable


@pytest.mark.parametrize("source_rate", [None, 0.0, 0.5])
def test_dense_adamw_clips_and_updates_only_the_two_live_norms(source_rate):
    # Keep only two small vectors live. The intervening frozen weight
    # participates in the backward graph, but must not acquire moments.
    train = _train(r"^(?!(?:norm|layers\.0\.attention_norm)\.weight$).+")
    if source_rate is not None:
        train.optimizer.layer_lr_overrides = {"attention_norm": source_rate}
    model = _model()
    assert validate_grain_decoder(model, train) == "dense"
    cfg = build_ordinary_config(model, train)
    target = cfg.model.build()
    source = target.layers["0"].attention_norm.weight
    frozen = target.layers["0"].ffn_norm.weight
    output = target.norm.weight
    with torch.no_grad():
        source.fill_(1)
        frozen.fill_(2)
        output.fill_(1)
    optim = cfg.optim.build(
        model_parts=[target], parallelism_context=None, training_steps=train.steps, pp_has_last_stage=True
    )
    assert frozen in set(optim.parameters)
    bind_trainable_clipping(optim, [target])
    assert len(optim.parameters) == 2 and set(optim.parameters) == {source, output}
    leaves = optim.optimizers.optimizers
    expected_rates = [train.optimizer.lr]
    if source_rate is not None:
        expected_rates.insert(0, train.optimizer.lr * source_rate)
    assert [leaf.param_groups[0]["lr"] for leaf in leaves] == expected_rates
    before = [p.detach().clone() for p in (source, frozen, output)]
    optim.optimizers.zero_grad(set_to_none=True)
    (source * frozen + output).sum().backward()
    assert frozen.grad is None and source.grad.equal(frozen) and output.grad.eq(1).all()
    norm = torch.nn.utils.clip_grad_norm_(optim.parameters, train.max_grad_norm, error_if_nonfinite=True)
    assert norm.item() == pytest.approx(math.sqrt(5 * source.numel()))
    optim.optimizers.step()
    assert {p for leaf in leaves for p in leaf.state} == {source, output}
    assert source.equal(before[0]) == (source_rate == 0.0)
    assert frozen.equal(before[1]) and not output.equal(before[2])
    owner = target._target_ownership
    owner.verify([target], optim.optimizers, clipping=optim.parameters)
    for stale in ([source], [source, output, output], [source, frozen, output]):
        with pytest.raises(ValueError, match="Gradient clipping"):
            owner.verify([target], optim.optimizers, clipping=stale)


@pytest.mark.parametrize(
    "patterns,reason",
    [
        (("tok_embeddings",), "Conflicting freeze_params"),
        (("norm", "missing_layer"), "matched no"),
        ((".*",), "No trainable"),
    ],
)
def test_invalid_ownership_fails_on_the_intact_model(patterns, reason):
    cfg = build_ordinary_config(_model(), _train(*patterns))
    with torch.device("meta"), pytest.raises(ValueError, match=reason):
        cfg.model.build()


def test_dense_optimizer_rejects_missing_changed_or_legacy_binding():
    model = _model()
    train = _train("norm")
    historical = make_test_train_config(data_loading="full_preload", freeze_params=["norm"])
    spec = build_model_spec(model, train)
    opt = _build_optimizer_config(train, [], model, spec)
    alternate = build_ordinary_config(model, _train(r"norm\.weight$"))
    legacy = build_ordinary_config(model, historical, legacy_zero_lr=True)
    config = build_ordinary_config(model, train)
    with torch.device("meta"):
        raw = spec.build()
        different = alternate.model.build()
        old = legacy.model.build()
        changed = config.model.build()
    assert old._target_ownership.legacy_zero_lr and old.norm.weight.requires_grad
    for parts in ([raw], [different], [old], [raw, different]):
        with pytest.raises(ValueError, match="bound freeze_params"):
            opt.build(model_parts=parts)
    changed.norm.weight.requires_grad_(True)
    with pytest.raises(ValueError, match="still trainable"):
        opt.build(model_parts=[changed])
    with pytest.raises(ValueError, match="Legacy zero-LR"):
        build_ordinary_config(model, train, legacy_zero_lr=True)


@pytest.mark.parametrize("edit", [dict(tp=2), dict(pp=2, num_pp_microbatches=2), dict(cp=2), dict(lora={"rank": 8})])
def test_dense_freeze_does_not_extend_to_partitioned_or_adapter_training(edit):
    model = _model(**edit)
    train = _train("norm")
    assert not supports_grain_adamw_freeze(model, train)
    with pytest.raises(ValueError, match="freeze_params"):
        validate_grain_decoder(model, train, world_size=2)
