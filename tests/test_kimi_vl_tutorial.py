"""Exercise the tutorial through public entry points without launching workers."""

import runpy
from pathlib import Path

import pytest

from tests.grain_train_support import recipe
from titaninfra import Trainer
from titaninfra.config import StreamConfig, TrainConfig
from titaninfra.config.data import validate_scheduling_combination

SCRIPTS = Path(__file__).resolve().parents[1] / "docs" / "assets" / "kimi_vl"


@pytest.mark.parametrize("loading", ["streaming", "full_preload"])
def test_loader_name_and_recipe_round_trip(loading):
    config = recipe(data_loading=loading, steps=2)
    assert config.data_loading == loading
    assert config.model_dump()["data_loading"] == loading
    assert TrainConfig.model_validate_json(config.model_dump_json()) == config
    assert recipe(steps=2).model_copy(update={"data_loading": loading}) == config
    with pytest.raises(ValueError, match="data_loading"):
        config.model_copy(update={"data_loading": "torch"})


def test_unknown_optimizer_does_not_fall_back_to_adamw():
    with pytest.raises(ValueError, match="optimizer"):
        recipe(data_loading="full_preload", optimizer={"name": "Adam"})
    with pytest.raises(ValueError, match="optimizer"):
        recipe(data_loading="full_preload").model_copy(update={"optimizer": {"name": "Adam"}})


def test_full_preload_choose_does_not_silently_run_default_steps():
    stream = StreamConfig(local="train", family="kimi_vl", tokenizer_name="kimi_vl", choose=4)
    validate_scheduling_combination([stream], recipe())
    with pytest.raises(ValueError, match="explicit steps"):
        validate_scheduling_combination([stream], recipe(data_loading="full_preload"))
    validate_scheduling_combination([stream], recipe(data_loading="full_preload", steps=2))


def test_default_grain_reports_kimi_loader_before_launch():
    scope = runpy.run_path(str(SCRIPTS / "train_pretrain.py"))
    with pytest.raises(ValueError, match="data_loading='full_preload'"):
        Trainer(model=scope["model"], train=recipe(steps=2), streams=scope["streams"])


@pytest.mark.parametrize(("stage", "rows"), [("pretrain", 4), ("sft", 4), ("cpt", 8)])
def test_tutorial_builds_trainer_configuration(monkeypatch, tmp_path, stage, rows):
    from titaninfra.data.token_dataloader import TokenTextDataLoader
    from titaninfra.engine import train_step
    from titaninfra.engine._pretrain_helpers import _adamw_shared_kwargs, _layer_lr_adamw_groups
    from titaninfra.monitoring.lifecycle import resolve_lifecycle

    class ConfigReady(Exception):
        pass

    def capture(config):
        assert isinstance(config.dataloader, TokenTextDataLoader.Config)
        assert config.training.num_tokens_per_train_step == rows * train.seq_len
        assert config.precision.dtype == "float32"
        assert config.precision.param_dtype == "bfloat16"
        raise ConfigReady

    monkeypatch.setattr(train_step, "TitanInfraTrainer", capture)
    scope = runpy.run_path(str(SCRIPTS / f"train_{stage}.py"))
    train = scope["train"].model_copy(update={"dump_folder": str(tmp_path)})
    # Claim the run once as the launcher would, then build rank 0 of a four-rank job.
    for key in ("TORCHELASTIC_RUN_ID", "TORCHELASTIC_RESTART_COUNT", "TITANINFRA_RUN_IDENTITY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("RANK", "0")
    identity = resolve_lifecycle(train, inferred_task=stage)
    monkeypatch.setenv("TITANINFRA_RUN_IDENTITY", identity.to_json())
    monkeypatch.setenv("WORLD_SIZE", "4")
    assert train.data_loading == "full_preload"
    assert not train.uses_grain and not train.receives_rollouts and train.num_workers == 0
    if stage == "sft":
        from torch import nn

        from titaninfra.optimizers.resume import OptimizersContainer

        groups = _layer_lr_adamw_groups(train, _adamw_shared_kwargs(train))
        assert [group.lr for group in groups] == pytest.approx([5e-6, 1e-6], rel=1e-12, abs=0)
        # Exercise the pinned optimizer's first-match search on actual parameter names.
        model = nn.Module()
        model.layers = nn.ModuleDict({str(i): nn.Linear(1, 1, bias=False) for i in (0, 3, 4, 30)})
        model.vision_encoder = nn.Module()
        model.vision_encoder.layers = nn.ModuleList([nn.Linear(1, 1, bias=False)])
        model.tok_embeddings = nn.Embedding(2, 1)
        claimed = set()
        assigned = [OptimizersContainer._build_param_group(model, group, claimed) for group in groups]
        assert assigned[0]["param_names"] == ["layers.0.weight", "layers.3.weight"]
        assert assigned[1]["param_names"] == ["tok_embeddings.weight"]
        assert set(dict(model.named_parameters())) - claimed == {
            "layers.4.weight",
            "layers.30.weight",
            "vision_encoder.layers.0.weight",
        }
    with pytest.raises(ConfigReady):
        Trainer(model=scope["model"], train=train, streams=scope["streams"])


@pytest.mark.parametrize("stage", ["grpo", "ppo"])
def test_rl_inputs_use_the_environment(stage):
    from titaninfra.config import RLConfig

    scope = runpy.run_path(str(SCRIPTS / f"train_{stage}.py"))
    assert "data_loading" not in scope["train"].model_fields_set
    config = scope["config"]
    assert config.train.receives_rollouts and not config.train.uses_grain
    assert config.train.num_workers == 0
    assert config.environment.dataset
    if stage == "grpo":
        assert config.environment.rollout_fn == "examples.rl.math_env:rollout"
    else:
        assert config.environment.factory == "examples.rl.kimi_tool_math:make_environment"
        assert config.environment.rollout_fn is None
    assert config.resources.trainer_gpus == config.model.dp_shard == config.model.ep == 2
    raw = config.model_dump()
    assert "data_loading" not in raw["train"]
    assert RLConfig.model_validate(raw).train.receives_rollouts
    raw["train"]["data_backend"] = "torchtitan"
    with pytest.raises(ValueError, match="data_backend"):
        RLConfig.model_validate(raw)


def test_full_preload_rejects_unapplied_loss_weights(monkeypatch):
    from types import SimpleNamespace

    from titaninfra.data import token_dataloader as loader

    stream = StreamConfig(local="train", family="kimi_vl", tokenizer_name="kimi_vl")
    encoded = SimpleNamespace(document=[(1, -100, 0.0), (2, 2, 0.25), (3, 3, 1.0)], reason=None)
    monkeypatch.setattr(loader, "process_window", lambda *args, **kwargs: [encoded])
    with pytest.raises(ValueError, match="binary loss masks"):
        loader.pack_stream_pool([{}], stream, None, 8, 0, shuffle=False, shuffle_seed=0, stream_index=0)
