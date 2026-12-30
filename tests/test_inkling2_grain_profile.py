import runpy
import sys
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from pydantic import ValidationError

from examples.inkling2_loop import build_config
from tests.conftest import make_test_model_config, make_test_train_config
from titaninfra.engine import grain
from titaninfra.engine.pretrain import build_model_spec


@pytest.mark.parametrize("stage", ["pretrain", "sft"])
@pytest.mark.parametrize("world,local", [(8, 8), (12, 4)])
def test_mini_recipe_switches_only_the_dispatcher(stage, world, local, monkeypatch, tmp_path):
    from torchtitan.models.common.moe.token_dispatcher import AllToAllTokenDispatcher

    from titaninfra import OfflineTrainer
    from titaninfra.config import ModelConfig
    from titaninfra.engine import pretrain
    from titaninfra.models._deepep_group_uniform import GroupUniformDeepEPTokenDispatcher
    from titaninfra.monitoring import ordinary

    monkeypatch.setenv("WORLD_SIZE", str(world))
    monkeypatch.setenv("LOCAL_WORLD_SIZE", str(local))
    path = Path(__file__).resolve().parents[1] / "recipes" / "inkling2_mini" / f"{stage}_adamw.py"
    monkeypatch.setattr(sys, "argv", [str(path)])
    with patch("titaninfra.OfflineTrainer") as launch:
        recipe = runpy.run_path(str(path), run_name="__main__")
    model, train, streams = recipe["model"], recipe["train"], recipe["streams"]
    launch.assert_called_once_with(model=model, train=train, streams=streams)
    launch.return_value.run.assert_called_once_with()
    assert (model.dp_replicate, model.dp_shard, model.ep) == (world // local, local, local)
    assert model.ep_backend == "standard"
    selected = model.model_copy(update={"ep_backend": "deepep"})
    selected = ModelConfig.model_validate_json(selected.model_dump_json())
    assert selected.model_dump() == {**model.model_dump(), "ep_backend": "deepep"}
    with pytest.raises(ValidationError, match="ep_backend='deepep'.*ep>1"):
        selected.ep = 1
    assert selected.ep == local

    # Keep the public launch and Grain profile checks. Stop before device
    # preflight, creating output or opening any data files.
    monkeypatch.setattr(ordinary, "OrdinaryRunOutput", lambda *a, **kw: nullcontext())
    prepare = Mock(wraps=build_model_spec)
    monkeypatch.setattr(pretrain, "build_model_spec", prepare)
    native = Mock(return_value=(object(), None))
    monkeypatch.setattr(grain, "data_loaders", native)

    def inspect(model, train, streams, *args, model_spec, **kwargs):
        if model.ep_backend == "deepep":
            assert model_spec is not None
        if model_spec is None:
            model_spec = pretrain.build_model_spec(model, train)
        assert grain.loaders(streams, train, model, model_spec, tmp_path) == native.return_value
        return model_spec

    monkeypatch.setattr(pretrain, "_run_train", inspect)
    regular = OfflineTrainer(model, train, streams).run()
    deep = OfflineTrainer(selected, train, streams).run()
    assert prepare.call_count == native.call_count == 2
    assert len(deep.layers) == len(regular.layers) == 24
    for standard_layer, deep_layer in zip(regular.layers, deep.layers, strict=True):
        assert type(standard_layer.feed_forward.routed_experts.token_dispatcher) is AllToAllTokenDispatcher.Config
        dispatcher = deep_layer.feed_forward.routed_experts.token_dispatcher
        assert type(dispatcher) is GroupUniformDeepEPTokenDispatcher.Config
        assert (dispatcher.hidden_dim, dispatcher.num_max_tokens_per_rank) == (2304, train.seq_len)
    with pytest.raises(ValueError, match="ep_backend='deepep'.*AllToAllTokenDispatcher"):
        grain.loaders(streams, train, selected, regular, tmp_path)
    wider = train.model_copy(update={"local_batch_size": 2})
    with pytest.raises(ValueError, match=f"num_max_tokens_per_rank={2 * train.seq_len}"):
        grain.loaders(streams, wider, selected, deep, tmp_path)
    assert native.call_count == 2


@pytest.fixture
def eight_rank_profile(tmp_path, monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    path = tmp_path / "mini"
    path.mkdir()
    model, train, streams = build_config(
        "sft",
        hf_path=str(path),
        data=str(tmp_path / "messages.parquet"),
        output=str(tmp_path / "output"),
        seq_len=512,
        dp_shard=4,
        ep=4,
        freeze_router=True,
    )
    train = train.model_copy(
        update={
            "global_batch_size": 8,
            "grain_budget_policy": "cumulative",
            "grain_end_policy": "infinite",
            "shuffle": False,
            "deterministic_training": True,
            "steps": 2,
            "scheduler": {"warmup_steps": 1},
            "ckpt_interval": 1,
        }
    )
    return streams, train, model, build_model_spec(model, train), path


@pytest.mark.parametrize("mode", ["scratch", "pretrain", "sft", "vision-sft"])
@pytest.mark.parametrize("width", [2048, 32768])
def test_four_rank_mini_grain_widths(mode, width, tmp_path, monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    model, train, streams = build_config(
        mode,
        hf_path=str(tmp_path),
        data=str(tmp_path / "train.jsonl"),
        output=str(tmp_path / "out"),
        check_data=True,
        seq_len=None if width == 32768 else width,
    )
    spec = build_model_spec(model, train)
    assert spec.max_context_length == train.seq_len == width
    native = Mock(return_value=(object(), None))
    monkeypatch.setattr(grain, "data_loaders", native)
    assert grain.loaders(streams, train, model, spec, tmp_path) == native.return_value
    native.assert_called_once()


@pytest.mark.parametrize("mode", ["sft", "vision-sft"])
def test_full_shard_long_sft_keeps_eight_data_ranks(mode, tmp_path, monkeypatch):
    from titaninfra.models.inkling2_loop.sharding import resolve_data_parallel

    monkeypatch.setenv("WORLD_SIZE", "8")
    model, train, streams = build_config(
        mode, hf_path=str(tmp_path), data=str(tmp_path / "train.parquet"), output=str(tmp_path / "run")
    )
    assert resolve_data_parallel(model) == (8, 8)
    assert (model.dp_replicate, model.ep, train.seq_len, train.global_batch_size) == (1, 8, 32768, -1)
    spec = build_model_spec(model, train)
    native = Mock(return_value=(object(), None))
    monkeypatch.setattr(grain, "data_loaders", native)
    assert grain.loaders(streams, train, model, spec, tmp_path) == native.return_value
    native.assert_called_once()


@pytest.mark.parametrize("optimizer", ["AdamW", "DistMuon"])
def test_eight_rank_mini_sft_requires_the_bound_context(eight_rank_profile, monkeypatch, optimizer):
    streams, train, model, short_spec, path = eight_rank_profile
    native = Mock(return_value=(object(), None))
    monkeypatch.setattr(grain, "data_loaders", native)
    train = train.model_copy(update={"seq_len": 32768})
    if optimizer == "DistMuon":
        train = train.model_copy(update=_mini_dist_settings(train))
    spec = build_model_spec(model, train)
    assert train.optimizer.name == optimizer
    assert short_spec.max_context_length == 512
    assert spec.max_context_length == train.seq_len == 32768
    with pytest.raises(ValueError, match="unsupported Inkling-2-Mini Grain profile"):
        grain.loaders(streams, train, model, short_spec, path)
    native.assert_not_called()
    assert grain.loaders(streams, train, model, spec, path) == native.return_value
    native.assert_called_once()


def test_eight_rank_mini_sft_dispatch_preserves_restore_options(eight_rank_profile, monkeypatch):
    streams, train, model, spec, path = eight_rank_profile
    native = Mock(return_value=(object(), None))
    monkeypatch.setattr(grain, "data_loaders", native)
    restore = dict(saved_target=12, saved_pad=200005, saved_weighted=False, saved_streams={"train": 1})
    assert grain.loaders(*eight_rank_profile, **restore) == native.return_value
    native.assert_called_once_with(streams, train, model, path, spec, dump_folder=None, **restore)


@pytest.mark.parametrize("replicas, shard, ep", [(2, 4, 4), (1, 8, 8)])
def test_budgeted_frozen_vision_dispatches_on_both_eight_rank_meshes(
    eight_rank_profile, monkeypatch, replicas, shard, ep
):
    from titaninfra.config import ResolutionPolicy, StreamConfig, VisionTrainingConfig
    from titaninfra.models.inkling2_loop.sharding import resolve_data_parallel

    streams, train, model, _, path = eight_rank_profile
    model = model.model_copy(update={"dp_replicate": replicas, "dp_shard": shard, "ep": ep})
    train = train.model_copy(
        update={
            "vision_training": VisionTrainingConfig.model_validate(
                {
                    "backbone": {"freeze": True},
                    "connector": {"freeze": True},
                }
            )
        }
    )
    stream = StreamConfig.model_validate(
        {
            **streams[0].model_dump(),
            "resolution_policy": {"min_pixels": 1, "max_pixels": 4096**2},
            "image_budget": {
                "min_side": 40,
                "max_side": 4096,
                "max_tokens_per_image": 4,
                "max_tokens_total": 6,
            },
        }
    )
    spec = build_model_spec(model, train)
    assert resolve_data_parallel(model) == (8, shard)
    assert spec._owner.vision_parameter_layout.roots == ("vision_encoder",)
    native = Mock(return_value=(object(), None))
    monkeypatch.setattr(grain, "data_loaders", native)
    assert grain.loaders([stream], train, model, spec, path) == native.return_value
    native.assert_called_once_with(
        [stream],
        train,
        model,
        path,
        spec,
        saved_target=None,
        saved_pad=...,
        saved_weighted=...,
        saved_streams=None,
        dump_folder=None,
    )

    wrong_policy = stream.model_copy(update={"resolution_policy": ResolutionPolicy(min_pixels=1, max_pixels=2048**2)})
    with pytest.raises(ValueError, match="unsupported Inkling-2-Mini Grain SFT profile"):
        grain.loaders([wrong_policy], train, model, spec, path)
    native.assert_called_once()


@pytest.mark.parametrize("invalid", ["router", "lr", "optimizer", "ranks", "action", "vision", "remote"])
def test_eight_rank_mini_sft_rejects_unvalidated_profiles(eight_rank_profile, invalid, monkeypatch):
    streams, train, model, spec, path = eight_rank_profile
    native = Mock()
    monkeypatch.setattr(grain, "data_loaders", native)
    if invalid == "router":
        model = model.model_copy(update={"freeze_router": False})
    elif invalid == "lr":
        train = train.model_copy(update={"optimizer": {"layer_lr_overrides": {".*": 0.5}}})
    elif invalid == "optimizer":
        train = make_test_train_config(
            **train.model_dump(exclude_unset=True, exclude={"optimizer"}),
            optimizer={**train.optimizer.model_dump(), "name": "MuonAdamW", "state_dtype": "fp32"},
        )
    elif invalid == "ranks":
        monkeypatch.setenv("WORLD_SIZE", "6")
    elif invalid == "action":
        (path / "vocab_override.json").touch()
    elif invalid == "vision":
        from titaninfra.config import ResolutionPolicy

        streams = [
            streams[0].model_copy(update={"resolution_policy": ResolutionPolicy(min_pixels=1, max_pixels=4096**2)})
        ]
    else:
        streams = [streams[0].model_copy(update={"remote": "remote-only"})]
    with pytest.raises(
        ValueError, match="WORLD_SIZE=6 cannot realize" if invalid == "ranks" else "unsupported .*Inkling-2-Mini Grain"
    ):
        grain.loaders(streams, train, model, spec, path)
    native.assert_not_called()


@pytest.mark.parametrize(
    "world,replicas,shard,ep",
    [
        (1, 1, 1, 1),
        (2, 1, -1, 2),
        (4, 2, 2, 2),
        (8, 2, -1, 4),
        (8, 1, 8, 8),
    ],
)
def test_mini_grain_follows_mesh_and_preserves_saved_budget(
    eight_rank_profile, monkeypatch, world, replicas, shard, ep
):
    from titaninfra.data.grain_plan import bind_target
    from titaninfra.models.inkling2_loop.sharding import resolve_data_parallel

    streams, train, model, _, path = eight_rank_profile
    monkeypatch.setenv("WORLD_SIZE", str(world))
    monkeypatch.setenv("LOCAL_WORLD_SIZE", str(min(world, 4)))
    model = model.model_copy(update={"dp_shard": shard, "dp_replicate": replicas, "ep": ep})
    train = train.model_copy(update={"global_batch_size": -1, "local_batch_size": 2, "seq_len": 3072})
    streams = [streams[0].model_copy(update={"local": str(path / "messages.jsonl")})]
    spec = build_model_spec(model, train)
    assert resolve_data_parallel(model) == (world, world // replicas)

    def target(streams, train, model, path, spec, *, saved_target, **kwargs):
        return bind_target(
            spec.max_context_length,
            train.global_batch_size,
            dp=world,
            local_batch_size=train.local_batch_size,
            saved=saved_target,
        )

    monkeypatch.setattr(grain, "data_loaders", target)
    assert grain.loaders(streams, train, model, spec, path) == world * 2 * 3072
    saved = 16 * 3072
    assert grain.loaders(streams, train, model, spec, path, saved_target=saved) == saved
    explicit = train.model_copy(update={"global_batch_size": 4})
    with pytest.raises(ValueError, match="saved budget"):
        grain.loaders(streams, explicit, model, spec, path, saved_target=saved)


@pytest.mark.parametrize(
    "update",
    [
        {"dp_shard": 8},
        {"dp_shard": -1, "dp_replicate": 3},
        {"dp_shard": -1, "ep": 8},
        {"tp": 2},
        {"pp": 2},
        {"cp": 2},
    ],
)
def test_mini_mesh_rejects_inconsistent_topology(eight_rank_profile, update):
    from types import SimpleNamespace

    from titaninfra.models.inkling2_loop.sharding import resolve_data_parallel

    original = eight_rank_profile[2]
    if update.keys() & {"tp", "cp", "pp"}:
        with pytest.raises(ValidationError, match="inkling2_loop requires .*pp=1"):
            original.model_copy(update=update)
        assert original.tp == original.cp == original.pp == 1
        # Also exercise the runtime guard with a layout supplied outside the recipe API.
        model = SimpleNamespace(**(original.model_dump() | update))
    else:
        model = original.model_copy(update=update)
    with pytest.raises(ValueError):
        resolve_data_parallel(model, world_size=8)


@pytest.mark.parametrize("field", ["dp_shard", "ep"])
def test_mini_mesh_rejects_zero_degrees_before_resolution(eight_rank_profile, field):
    model = eight_rank_profile[2]
    with pytest.raises(ValidationError, match=field):
        model.model_copy(update={field: 0})


def test_mini_grain_rejects_width_incompatible_with_loss_chunks(eight_rank_profile):
    train = eight_rank_profile[1]
    with pytest.raises(ValidationError, match="seq_len.*loss_num_chunks"):
        train.model_copy(update={"seq_len": 3073})


def _mini_dist_settings(train=None, **changes):
    # A branch replacement carries the complete AdamW group of the originating recipe.
    adam = train.optimizer.model_dump(exclude={"adamw_moment_cpu_offload_fraction"}) if train is not None else {}
    return {
        "freeze_params": ["vision_encoder"],
        "optimizer": {
            **adam,
            "name": "DistMuon",
            "dist_muon_compile_ns": False,
            "muon_lr": 5e-6,
            "muon_momentum": 0.95,
            "muon_nesterov": True,
            "muon_ns_steps": 5,
            "muon_weight_decay": 0.01,
            "muon_min_ndim_size": 4096,
            "muon_ns_dtype": "bf16",
            "muon_scale_factor": 0.2,
            "muon_gather_mode": True,
            "muon_include_router": False,
            **changes,
        },
    }


def test_mini_dist_muon_grain_opt_in_and_engine(eight_rank_profile, monkeypatch):
    # Keep the original public selector bound to its two-replica EP4 topology.
    _assert_mini_dist_muon_engine(eight_rank_profile, monkeypatch, replicas=2, shard=4, ep=4)


@pytest.mark.parametrize("shard", [8, -1], ids=["explicit", "inferred"])
@pytest.mark.parametrize("backend", ["standard", "deepep"])
def test_mini_dist_muon_grain_ep8(eight_rank_profile, monkeypatch, shard, backend):
    _assert_mini_dist_muon_engine(eight_rank_profile, monkeypatch, replicas=1, shard=shard, ep=8, backend=backend)


def _assert_mini_dist_muon_engine(eight_rank_profile, monkeypatch, *, replicas, shard, ep, backend="standard"):
    from titaninfra.engine._pretrain_helpers import (
        _adamw_shared_kwargs,
        _build_optimizer_config,
        _layer_lr_adamw_groups,
    )
    from titaninfra.models.inkling2_loop.training import layer_lr_overrides
    from titaninfra.optimizers.inkling2_dist_muon_container import Inkling2DistMuonContainer

    streams, train, model, spec, path = eight_rank_profile
    assert "dist_muon_compile_ns" not in train.optimizer.model_dump()
    assert "dist_muon_ns_backend" not in train.optimizer.model_dump()
    with pytest.raises(ValueError, match="dist_muon_ns_backend"):
        train.model_copy(update={"optimizer": {"dist_muon_ns_backend": "torchtitan"}})
    model = model.model_copy(update={"dp_replicate": replicas, "dp_shard": shard, "ep": ep, "ep_backend": backend})
    overrides = layer_lr_overrides("Mini", loop_lr_multiplier=0.5, freeze_router=True)
    trial = train.model_copy(update=_mini_dist_settings(train, layer_lr_overrides=overrides))
    spec = build_model_spec(model, trial)
    native = Mock(return_value=(object(), None))
    monkeypatch.setattr(grain, "data_loaders", native)
    assert grain.loaders(streams, trial, model, spec, path) == native.return_value
    assert not _layer_lr_adamw_groups(trial, _adamw_shared_kwargs(trial))
    config = _build_optimizer_config(trial, [], model, spec, streams=streams)
    inner = config.full_matrix_optimizer
    assert isinstance(inner, Inkling2DistMuonContainer.Config)
    assert inner.ep == ep
    assert inner.muon_lr == trial.optimizer.muon_lr and inner.adamw.lr == trial.optimizer.lr
    assert inner.adamw.fused is True and inner.adamw.moment_dtype == "bfloat16"
    assert inner.layer_lr_overrides == overrides
    assert inner.muon_adjust_lr_fn == "match_rms_adamw" and inner.muon_compile_ns is False
    assert inner.muon_ns_backend == "titaninfra"
    reference = trial.model_copy(update={"optimizer": {"dist_muon_ns_backend": "torchtitan"}})
    config = _build_optimizer_config(reference, [], model, spec, streams=streams)
    assert config.full_matrix_optimizer.muon_ns_backend == "torchtitan"
    for invalid in ({"muon_ns_dtype": "fp32"}, {"dist_muon_compile_ns": True}, {"dist_muon_ns_backend": "shard"}):
        with pytest.raises(ValueError):
            reference.model_copy(update={"optimizer": invalid})
    with pytest.raises(ValueError, match="DistMuon requires a single Grain stream or rollout GRPO with frozen vision"):
        _build_optimizer_config(trial, [], model, spec, streams=streams, stage="rl")
    with pytest.raises(ValueError, match="Grain SFT"):
        invalid = model.model_copy(update={"dp_replicate": 1, "dp_shard": 8, "ep": 4})
        _build_optimizer_config(trial, [], invalid, spec, streams=streams)
    wrong_resolution = streams[0].model_copy(update={"resolution_policy": {"min_pixels": 1, "max_pixels": 2048**2}})
    with pytest.raises(ValueError, match="Grain SFT"):
        _build_optimizer_config(trial, [], model, spec, streams=[wrong_resolution])


@pytest.mark.parametrize("settings", [{"muon_ns_dtype": "fp32"}, {"dist_muon_compile_ns": True}])
def test_ep8_dist_muon_requires_eager_bf16_in_loader_and_builder(eight_rank_profile, monkeypatch, settings):
    from titaninfra.engine._pretrain_helpers import _build_optimizer_config

    streams, train, model, _, path = eight_rank_profile
    model = model.model_copy(update={"dp_replicate": 1, "dp_shard": 8, "ep": 8})
    trial = train.model_copy(update=_mini_dist_settings(train, **settings))
    spec = build_model_spec(model, trial)
    native = Mock()
    monkeypatch.setattr(grain, "data_loaders", native)
    with pytest.raises(ValueError, match="EP8.*eager BF16"):
        grain.loaders(streams, trial, model, spec, path)
    with pytest.raises(ValueError, match="EP8.*eager BF16"):
        _build_optimizer_config(trial, [], model, spec, streams=streams)
    native.assert_not_called()


@pytest.mark.parametrize(
    "override",
    [
        {"optimizer": {"dist_muon_compile_ns": 1}},
        {"optimizer": {"muon_ns_inductor_deterministic": True}},
        {"optimizer": {"muon_scale_factor": 1.0}},
        {"optimizer": {"muon_gather_mode": False}},
        {"optimizer": {"muon_include_router": True}},
        {"optimizer": {"muon_min_ndim_size": 1}},
        {"optimizer": {"muon_lr": 0.0}},
        {"optimizer": {"muon_lr": float("inf")}},
        {"optimizer": {"name": "AdamW", "muon_lr": 5e-6}},
        {"data_loading": "unsupported"},
    ],
)
def test_mini_dist_muon_rejects_invalid_copy(override):
    from tests.grain_train_support import recipe

    train = recipe(**_mini_dist_settings())
    with pytest.raises(ValueError):
        train.model_copy(update=override)
    assert (
        train.model_copy(
            update={"optimizer": {"dist_muon_compile_ns": True, "muon_ns_inductor_deterministic": True}}
        ).optimizer.muon_ns_inductor_deterministic
        is True
    )


def test_mini_dist_muon_requires_frozen_vision_when_paired_with_model():
    from tests.grain_train_support import recipe
    from titaninfra.config._dist_muon import validate_muon_layout

    model = make_test_model_config(name="inkling2_loop/Mini", dp_replicate=2, dp_shard=4, ep=4)
    train = recipe(**_mini_dist_settings())
    # A generic Grain recipe can also be used with text-only decoders. The
    # Mini matrix adapter must reject an unfrozen tower before any allocation.
    unfrozen = train.model_copy(update={"freeze_params": None})
    assert unfrozen.freeze_params is None
    with pytest.raises(ValueError, match=r"Mini DistMuon requires freeze_params=\['vision_encoder'\]"):
        validate_muon_layout(unfrozen, model)
    assert validate_muon_layout(train, model).layout == "loop"


@pytest.mark.parametrize("compiled", [False, True])
def test_mini_dist_muon_rejects_ordinary_full_preload_and_non_mini_rl(tmp_path, compiled):
    from examples.rl.kimi_math import make_kimi_math_config
    from tests.grain_train_support import recipe
    from tests.rl.test_mtp_renderer_config import _policy
    from tests.rl.test_qwen3_chat_renderer import _chat_config
    from titaninfra.config import RLConfig
    from titaninfra.config._dist_muon import validate_muon_layout

    trial = recipe(**_mini_dist_settings(dist_muon_compile_ns=compiled))
    config = make_kimi_math_config(dump_folder=str(tmp_path), ckpt_subdir="checkpoints")
    fields = trial.model_dump(exclude_unset=True)
    with pytest.raises(ValidationError, match="Omit train.data_loading"):
        RLConfig.model_validate(config.model_dump() | {"train": fields})
    with pytest.raises(ValidationError, match="Omit train.data_loading"):
        config.model_copy(update={"train": trial})
    # Kimi-VL now has its own DistMuon adapter, but this two-trainer mesh cannot use it.
    del fields["data_loading"]
    with pytest.raises(ValidationError, match="Kimi-VL DistMuon needs HSDP 2x2 EP2"):
        RLConfig.model_validate(config.model_dump() | {"train": fields})

    # Qwen3 lacks the frozen vision encoder and fails the earlier train-level check.
    text_only = _chat_config().model_dump()
    text_only["train"]["optimizer"] = fields["optimizer"]
    with pytest.raises(ValidationError, match=r"requires freeze_params=\['vision_encoder'\] and no vision_training"):
        RLConfig.model_validate(text_only)

    # Qwen3.5 already freezes its vision encoder but has no DistMuon matrix adapter.
    unsupported = _policy("qwen3_5/debugmodel", mtp=None).model_dump()
    assert unsupported["train"]["freeze_params"] == ["vision_encoder"]
    unsupported["train"]["optimizer"] = fields["optimizer"]
    with pytest.raises(ValidationError, match="DistMuon requires a registered .*complete-matrix layout.*qwen3_5"):
        RLConfig.model_validate(unsupported)
    inline = trial.model_copy(update={"data_loading": "full_preload"})
    assert not inline.uses_grain and not inline.receives_rollouts
    assert "num_workers" not in inline.model_dump()
    with pytest.raises(ValueError, match="Mini DistMuon requires streaming for ordinary text SFT"):
        validate_muon_layout(inline, make_test_model_config(name="inkling2_loop/Mini"))
    assert trial.data_loading == "streaming" and trial.optimizer.dist_muon_compile_ns is compiled


@pytest.mark.parametrize("foreach", [False, True])
def test_grain_full_matrix_momentum_has_no_synthetic_adam_step(foreach):
    import torch

    from titaninfra.checkpointing.grain import contract
    from titaninfra.optimizers.inkling2_dist_muon import Inkling2DistMuon, _ForeachInkling2DistMuon

    opt = object.__new__(_ForeachInkling2DistMuon if foreach else Inkling2DistMuon)
    model = torch.nn.Linear(4, 2, bias=False)
    p = model.weight
    opt.param_groups = [{"params": [p], "lr": 1e-5}]
    opt.state = {p: {"momentum_buffer": torch.zeros_like(p)}}
    schedule = {"mini_dist_muon": {"compile_ns": False}}
    layout, groups = contract(model, [opt], 2, schedule)
    assert groups["weight"][0] == "Inkling2DistMuon" and layout["weight"][1] == (2, 4)
    with pytest.raises(ValueError):
        contract(model, [opt], 2)
    for invalid in [
        {},
        {"step": 2, **opt.state[p]},
        {"momentum_buffer": torch.zeros(1)},
        {"momentum_buffer": p.bfloat16()},
    ]:
        opt.state[p] = invalid
        with pytest.raises(ValueError):
            contract(model, [opt], 2, schedule)
