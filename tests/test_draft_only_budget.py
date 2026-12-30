"""Offline DSpark consumes the Grain budget, while only the private optimizer can advance."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from recipes.inkling2_mini import pretrain, sft
from titaninfra.config import DSparkConfig, preflight
from titaninfra.monitoring.experiment import selected_hparams
from titaninfra.monitoring.ordinary import OrdinaryRunOutput


def _offline(recipe):
    return recipe.train.model_copy(
        update={"speculative": DSparkConfig(raw_model_path="/unopened", draft_only=True, lr=3e-5)}
    )


def _output(recipe, train, supervised):
    output = object.__new__(OrdinaryRunOutput)
    output._model, output._train = recipe.model, train
    output.trainer = SimpleNamespace(
        engine=SimpleNamespace(draft_only=supervised.draft.draft_only, mini_draft=supervised, num_completed_steps=0),
        dataloader=SimpleNamespace(main_steps=train.steps, cfg=SimpleNamespace(calibration=0)),
        config=SimpleNamespace(training=SimpleNamespace()),
    )
    return output


@pytest.mark.parametrize(("recipe", "steps"), [(pretrain, 20), (sft, 15)], ids=["text", "image-sft"])
@pytest.mark.parametrize("planned", [False, True], ids=["direct", "admitted"])
def test_offline_budget_and_bound_sdk_rates(tmp_path, monkeypatch, recipe, steps, planned):
    from titaninfra.engine import pretrain as engine
    from titaninfra.engine.grain import bind_schedule
    from titaninfra.engine.inkling2_mtp import SupervisedDraft
    from titaninfra.planning.admission import bind_grain_target
    from titaninfra.speculative.binding import bind_draft_optimizer
    from titaninfra.trainer import Trainer

    train = _offline(recipe)
    reporting = selected_hparams(recipe.model, train)
    assert reporting["draft_only"] and "draft_lr" not in reporting
    assert "lr" not in reporting and "warmup_steps" not in reporting

    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    monkeypatch.delenv("TITANINFRA_PLAN", raising=False)
    if planned:
        report = preflight(model=recipe.model, train=train, cluster=recipe.cluster)
        path = tmp_path / "plan.json"
        path.write_text(report.to_json())
        monkeypatch.setenv("TITANINFRA_PLAN", str(path))

    # Stop at the live worker boundary before opening assets or devices.
    monkeypatch.setattr("titaninfra.compile_cache.launch.training_cache", lambda *_: nullcontext())
    monkeypatch.setattr(engine, "run_train", lambda *args, **kwargs: (args, kwargs.get("_binding")))
    args, binding = Trainer(model=recipe.model, train=train, streams=recipe.streams)
    assert args[:3] == (recipe.model, train, recipe.streams)
    assert (binding is not None) == planned
    candidate = binding[0] if planned else None
    target = train.global_batch_size * train.seq_len
    assert target == 32768
    if planned:
        assert bind_grain_target(candidate, recipe.model, train, SimpleNamespace(data=None)) == target
    private = bind_draft_optimizer(
        train.speculative, train.optimizer, planned=candidate.draft_optimizer if planned else None
    )
    supervised = SupervisedDraft(train.speculative, optimizer=private.optimizer, grain=True)
    owner = _output(recipe, train, supervised)
    config = owner.trainer.config  # No target optimizer or scheduler.
    bind_schedule(config, train, owner.trainer.dataloader)
    settings = owner._experiment_hparams(train, config, None)
    assert settings["steps"] == config.training.steps == steps
    assert settings["global_batch_size"] * settings["seq_len"] == target
    assert settings["draft_optimizer_name"] == private.optimizer.name == "DistMuon"
    assert settings["draft_muon_lr"] == settings["draft_lr"] == train.speculative.lr != train.optimizer.lr
    assert settings["draft_weight_decay"] == private.optimizer.weight_decay
    assert "max_nccl_ctas_for_comms" not in settings["performance"]["resolved"]
    assert not {
        "lr",
        "optimizer_name",
        "muon_lr",
        "layer_lr_overrides",
        "warmup_steps",
        "lr_decay_type",
        "min_lr_ratio",
    }.intersection(settings)


def test_bound_private_adamw_omits_target_matrix_rates():
    from titaninfra.engine.inkling2_mtp import SupervisedDraft

    train = _offline(sft)
    supervised = SupervisedDraft(train.speculative, grain=True)
    owner = _output(sft, train, supervised)
    settings = owner._experiment_hparams(train, owner.trainer.config, None)
    assert settings["draft_optimizer_name"] == "AdamW"
    assert settings["draft_lr"] == train.speculative.lr
    assert "draft_muon_lr" not in settings and "muon_lr" not in settings


def test_offline_progress_counts_only_commits_and_keeps_the_durable_data_step(monkeypatch):
    from tests.rl.test_mtp_draft_replicas import _policy
    from tests.test_draft_only_handoff import _supervised
    from tests.test_speculative_restore import _advance

    supervised = _supervised()
    draft = supervised.draft
    target = _policy().requires_grad_(False).eval()
    output = _output(sft, _offline(sft), supervised)
    output.state = {}
    output._loading = True
    output.persist = lambda: None
    engine = output.trainer.engine
    _advance(draft, target, [1, 4, 7, 2])
    _advance(draft, target, [9])
    engine.num_completed_steps = 2
    output._record_progress()
    assert not output.state
    output.checkpoint_loaded()
    assert output.state == {"latest_effective_update": 1, "consumed_steps": 2, "last_durable_checkpoint": 2}

    _advance(draft, target, [1])
    engine.num_completed_steps = 3
    output._record_progress()
    assert output.state == {"latest_effective_update": 1, "consumed_steps": 3, "last_durable_checkpoint": 2}
    monkeypatch.setattr(draft, "receipt", lambda *_: pytest.fail("must not request an uncommitted receipt"))
    engine.num_completed_steps = 4
    draft.pending = True
    output._record_progress()
    draft.pending = None
    supervised.abort()
    output._record_progress()
    assert output.state == {"latest_effective_update": 1, "consumed_steps": 3, "last_durable_checkpoint": 2}
