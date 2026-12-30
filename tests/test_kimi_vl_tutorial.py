"""Exercise the tutorial through public entry points without launching workers."""

import json
import os
import runpy
from pathlib import Path

import pytest

from tests.grain_train_support import recipe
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


@pytest.mark.parametrize("loading", ["streaming", "full_preload"])
def test_supervision_is_not_a_recipe_mix_unit(loading):
    train = recipe(data_loading=loading, steps=2)
    with pytest.raises(ValueError, match="loss_tokens.*row"):
        train.model_copy(update={"mix_unit": "loss_tokens"})
    with pytest.raises(ValueError, match="loss_tokens.*row"):
        recipe(data_loading=loading, steps=2, mix_unit="loss_tokens")


def test_unknown_optimizer_does_not_fall_back_to_adamw():
    with pytest.raises(ValueError, match="optimizer"):
        recipe(optimizer={"name": "Adam"})
    with pytest.raises(ValueError, match="optimizer"):
        recipe().model_copy(update={"optimizer": {"name": "Adam"}})


@pytest.mark.parametrize("loading", ["streaming", "full_preload"])
@pytest.mark.parametrize("quota", [{"choose": 4}, {"repeat": 1.5}])
def test_finite_steps_preserve_request_until_packing(loading, quota):
    from titaninfra.config.train import resolve_lr_schedule

    stream = StreamConfig(local="train", family="kimi_vl", tokenizer_name="kimi_vl", **quota)
    train = recipe(data_loading=loading, scheduler={"warmup_ratio": 0.25})
    restored = TrainConfig.model_validate_json(train.model_dump_json())
    validate_scheduling_combination([stream], restored)
    assert "steps" not in restored.model_fields_set
    assert resolve_lr_schedule(restored, main_steps=12)["warmup_steps"] == 3

    # An explicit count, even the scalar default, must survive until the loader
    # can check the packed horizon or identify a historical cursor.
    explicit = train.model_copy(update={"steps": train.steps})
    restored = TrainConfig.model_validate_json(explicit.model_dump_json())
    validate_scheduling_combination([stream], restored)
    assert "steps" in restored.model_fields_set
    assert restored.steps == train.steps


@pytest.mark.parametrize("loading", ["streaming", "full_preload"])
@pytest.mark.parametrize("mix", [{}, {"proportion": 1.0}])
def test_unbounded_streams_still_require_explicit_steps(loading, mix):
    stream = StreamConfig(local="train", family="kimi_vl", tokenizer_name="kimi_vl", **mix)
    with pytest.raises(ValueError, match="proportion.*steps"):
        validate_scheduling_combination([stream], recipe(data_loading=loading))
    validate_scheduling_combination([stream], recipe(data_loading=loading, steps=2))


def test_grain_rejects_incompatible_kimi_router_before_opening_streams():
    from titaninfra.config._grain import validate_grain_decoder

    scope = runpy.run_path(str(SCRIPTS / "train_pretrain.py"))
    model, train = scope["model"], scope["train"]
    assert validate_grain_decoder(model, train, world_size=4) == "kimi_vl"
    with pytest.raises(ValueError, match="native router"):
        validate_grain_decoder(model.model_copy(update={"moe_top_k": 4}), train, world_size=4)


@pytest.mark.parametrize(("stage", "rows"), [("pretrain", 4), ("sft", 4), ("cpt", 8)])
def test_tutorial_builds_trainer_configuration(monkeypatch, tmp_path, stage, rows):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from titaninfra import OfflineTrainer
    from titaninfra.checkpointing import grain as checkpointing
    from titaninfra.data import grain_startup
    from titaninfra.data.grain_loader import GrainLoader
    from titaninfra.engine import grain
    from titaninfra.engine._pretrain_helpers import _adamw_shared_kwargs, _layer_lr_adamw_groups
    from titaninfra.monitoring.lifecycle import resolve_lifecycle

    class ConfigReady(Exception):
        pass

    def capture(config, *args, **kwargs):
        dl = config.dataloader
        assert isinstance(dl, GrainLoader.Config)
        assert dl.global_batch_size == rows and dl.steps == train.steps
        assert dl.budget_policy == ("exact" if stage == "pretrain" else "cumulative")
        assert dl.weighted == (stage != "pretrain")
        assert dl.pinned and len(dl.pinned) == len(streams)
        assert config.training.num_tokens_per_train_step == -1
        assert config.training.num_tokens_per_microbatch_per_dp_rank == train.seq_len
        assert config.precision.dtype == "float32"
        assert config.precision.param_dtype == "bfloat16"
        raise ConfigReady

    # Construct the real per-rank loader on one CPU without a four-process rendezvous.
    resolve = grain_startup.resolve_sources
    monkeypatch.setattr(checkpointing, "discover", lambda choose: choose())
    monkeypatch.setattr(grain_startup, "resolve_sources", lambda cfg, opener, **kw: resolve(cfg, opener))
    monkeypatch.setattr(grain, "build", capture)
    scope = runpy.run_path(str(SCRIPTS / f"train_{stage}.py"))
    assets = os.environ.get("KIMI_VL_TOKENIZER_DIR")
    if not assets:
        pytest.skip("set KIMI_VL_TOKENIZER_DIR to exercise the tutorial with native assets")
    train = scope["train"].model_copy(update={"dump_folder": str(tmp_path / "run"), "tokenizer_path": assets})
    streams = []
    for stream in scope["streams"]:
        path = tmp_path / Path(stream.local).name
        row = {"id": stream.stream_id}
        if stream.data_type == "text":
            row["text"] = "A packed document."
        else:
            row["messages"] = [
                {"role": role, "blocks": [{"type": "text", "text": text}]}
                for role, text in (("user", "Two plus two?"), ("assistant", "Four."))
            ]
        if path.suffix == ".parquet":
            pq.write_table(pa.Table.from_pylist([row]), path)
        else:
            path.write_text(json.dumps(row) + "\n")
        streams.append(stream.model_copy(update={"local": str(path)}))
    # Claim the run once as the launcher would, then build rank 0 of a four-rank job.
    for key in ("TORCHELASTIC_RUN_ID", "TORCHELASTIC_RESTART_COUNT", "TITANINFRA_RUN_IDENTITY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("RANK", "0")
    identity = resolve_lifecycle(train, inferred_task=stage)
    monkeypatch.setenv("TITANINFRA_RUN_IDENTITY", identity.to_json())
    monkeypatch.setenv("WORLD_SIZE", "4")
    assert "data_loading" not in train.model_fields_set
    assert train.uses_grain and not train.receives_rollouts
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
        OfflineTrainer(model=scope["model"], train=train, streams=streams).run()


@pytest.mark.parametrize("stage", ["grpo", "ppo"])
def test_rl_inputs_use_the_environment(stage):
    from titaninfra.config import RLConfig

    scope = runpy.run_path(str(SCRIPTS / f"train_{stage}.py"))
    assert "data_loading" not in scope["train"].model_fields_set
    config = scope["config"]
    assert config.train.receives_rollouts and not config.train.uses_grain
    assert "num_workers" not in config.train.model_dump()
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
