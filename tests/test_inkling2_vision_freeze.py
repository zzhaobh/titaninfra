from types import SimpleNamespace as NS

import pytest
import torch


def test_public_recipe_vision_freeze_is_explicit_sft_only(tmp_path):
    from examples.inkling2_loop import build_config

    _, default_train, default_streams = build_config("sft", hf_path="mini", data="data", output=str(tmp_path))
    _, frozen_train, frozen_streams = build_config(
        "sft", hf_path="mini", data="data", output=str(tmp_path), freeze_vision_encoder=True
    )
    _, image_train, image_streams = build_config(
        "vision-sft", hf_path="mini", data="data", output=str(tmp_path), freeze_vision_encoder=True
    )
    assert default_train.freeze_params is None
    assert default_streams[0].resolution_policy is None
    assert frozen_train.freeze_params == ["vision_encoder"]
    assert frozen_streams[0].resolution_policy is None
    assert image_train.freeze_params == ["vision_encoder"]
    assert image_streams[0].resolution_policy is not None
    with pytest.raises(ValueError, match="only supported for sft and vision-sft"):
        build_config("pretrain", hf_path="mini", data="data", output=str(tmp_path), freeze_vision_encoder=True)


class _Gate(torch.nn.Module):
    def __init__(self, *, frozen: bool):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(2, 2), requires_grad=not frozen)


class _Layer(torch.nn.Module):
    def __init__(self, *, frozen_router: bool):
        super().__init__()
        self.attention = torch.nn.Linear(2, 2)
        self.feed_forward = torch.nn.Module()
        self.feed_forward.router = torch.nn.Module()
        self.feed_forward.router.gate = _Gate(frozen=frozen_router)


class _FakeMini(torch.nn.Module):
    multimodal_encoder_fqns = ("vision_encoder",)

    def __init__(self, *, frozen_router: bool):
        super().__init__()
        self.vision_encoder = torch.nn.Module()
        self.vision_encoder.patch_embed = torch.nn.Linear(2, 2)
        self.vision_encoder.merger = torch.nn.Linear(2, 2)
        self.text = torch.nn.Linear(2, 2)
        self.layers = torch.nn.ModuleList([_Layer(frozen_router=frozen_router) for _ in range(24)])


class _FakeMiniModuleDict(_FakeMini):
    def __init__(self, *, frozen_router: bool):
        super().__init__(frozen_router=frozen_router)
        self.layers = torch.nn.ModuleDict({str(index): _Layer(frozen_router=frozen_router) for index in range(24)})


def test_mini_grain_freeze_excludes_full_vision_and_composes_t16_t17_groups():
    from tests.grain_train_support import recipe
    from titaninfra.engine._pretrain_helpers import (
        _adamw_shared_kwargs,
        _build_optimizer_config,
        _layer_lr_adamw_groups,
    )
    from titaninfra.models.inkling2_loop.training import layer_lr_overrides

    overrides = layer_lr_overrides("Mini", loop_lr_multiplier=0.5, router_lr_multiplier=0.3)
    train = recipe(
        freeze_params=["vision_encoder"],
        optimizer={"layer_lr_overrides": overrides, "implementation": "for-loop"},
    )
    groups = _layer_lr_adamw_groups(train, _adamw_shared_kwargs(train))
    config = NS(name="inkling2_loop/Mini", pp=1, tp=1, cp=1, ep=4, dp_replicate=1, dp_shard=4)
    spec = NS(
        _owner=NS(
            multimodal_encoder_fqns=("vision_encoder",),
            vision_parameter_layout=NS(roots=("vision_encoder",)),
        )
    )
    model = _FakeMini(frozen_router=False)
    optimizer_config = _build_optimizer_config(
        train,
        groups,
        config,
        spec,
        streams=[NS(data_type="messages", resolution_policy=None)],
    )
    container = optimizer_config.build(model_parts=[model])
    groups = [group for optimizer in container.optimizers for group in optimizer.param_groups]
    vision = set(model.vision_encoder.parameters())
    owned = {parameter for group in groups for parameter in group["params"]}
    assert len(owned) == sum(len(group["params"]) for group in groups)
    assert owned == set(model.parameters()) - vision
    assert vision and not vision & owned
    assert all(not parameter.requires_grad and parameter.grad is None for parameter in vision)
    assert all("vision_encoder" not in pattern for pattern in (group.pattern for group in optimizer_config.optimizers))
    assert model.vision_encoder.merger.weight not in owned
    rates = {parameter: group["lr"] for group in groups for parameter in group["params"]}
    assert rates[model.layers[6].attention.weight] == pytest.approx(train.optimizer.lr * 0.5)
    assert rates[model.layers[0].attention.weight] == pytest.approx(train.optimizer.lr)
    assert rates[model.layers[6].feed_forward.router.gate.weight] == pytest.approx(train.optimizer.lr * 0.15)
    assert rates[model.layers[0].feed_forward.router.gate.weight] == pytest.approx(train.optimizer.lr * 0.3)

    # The Mini router freeze remains an independent model-level opt-in and can
    # coexist with the vision freeze and T16 physical-loop LR groups.
    frozen_train = recipe(
        freeze_params=["vision_encoder"],
        optimizer={
            "layer_lr_overrides": layer_lr_overrides("Mini", loop_lr_multiplier=0.5, freeze_router=True),
            "implementation": "for-loop",
        },
    )
    frozen_groups = _layer_lr_adamw_groups(frozen_train, _adamw_shared_kwargs(frozen_train))
    frozen_config = _build_optimizer_config(
        frozen_train,
        frozen_groups,
        config,
        spec,
        streams=[NS(data_type="messages", resolution_policy=None)],
    )
    frozen_model = _FakeMini(frozen_router=True)
    frozen_container = frozen_config.build(model_parts=[frozen_model])
    frozen_routers = {layer.feed_forward.router.gate.weight for layer in frozen_model.layers}
    frozen_groups = [group for optimizer in frozen_container.optimizers for group in optimizer.param_groups]
    frozen_owned = {parameter for group in frozen_groups for parameter in group["params"]}
    assert (
        frozen_owned == set(frozen_model.parameters()) - set(frozen_model.vision_encoder.parameters()) - frozen_routers
    )
    assert all(not parameter.requires_grad for parameter in frozen_routers)
    assert not frozen_routers & frozen_owned
    frozen_rates = {parameter: group["lr"] for group in frozen_groups for parameter in group["params"]}
    assert frozen_rates[frozen_model.layers[6].attention.weight] == pytest.approx(frozen_train.optimizer.lr * 0.5)


def test_mini_freeze_walks_numeric_module_dict_routers():
    from tests.grain_train_support import recipe
    from titaninfra.engine._pretrain_helpers import (
        _adamw_shared_kwargs,
        _build_optimizer_config,
        _layer_lr_adamw_groups,
    )
    from titaninfra.models.inkling2_loop.training import layer_lr_overrides

    train = recipe(
        freeze_params=["vision_encoder"],
        optimizer={
            "layer_lr_overrides": layer_lr_overrides("Mini", loop_lr_multiplier=0.5, freeze_router=True),
            "implementation": "for-loop",
        },
    )
    groups = _layer_lr_adamw_groups(train, _adamw_shared_kwargs(train))
    config = NS(name="inkling2_loop/Mini", pp=1, tp=1, cp=1, ep=4, dp_replicate=1, dp_shard=4, freeze_router=True)
    spec = NS(
        _owner=NS(
            multimodal_encoder_fqns=("vision_encoder",),
            vision_parameter_layout=NS(roots=("vision_encoder",)),
        )
    )
    model = _FakeMiniModuleDict(frozen_router=True)
    optimizer_config = _build_optimizer_config(
        train,
        groups,
        config,
        spec,
        streams=[NS(data_type="messages", resolution_policy=None)],
    )
    container = optimizer_config.build(model_parts=[model])
    routers = {
        name: parameter
        for name, parameter in model.named_parameters()
        if name.endswith(".feed_forward.router.gate.weight")
    }
    owned = {
        parameter
        for optimizer in container.optimizers
        for group in optimizer.param_groups
        for parameter in group["params"]
    }

    assert len(routers) == 24
    assert set(routers) == {f"layers.{index}.feed_forward.router.gate.weight" for index in range(24)}
    assert all(not parameter.requires_grad and parameter not in owned for parameter in routers.values())
    assert not set(model.vision_encoder.parameters()) & owned
    assert model.layers["6"].attention.weight in owned
    assert model.layers["6"].attention.weight.requires_grad
    rates = {
        parameter: group["lr"]
        for optimizer in container.optimizers
        for group in optimizer.param_groups
        for parameter in group["params"]
    }
    assert rates[model.layers["6"].attention.weight] == pytest.approx(train.optimizer.lr * 0.5)


def test_mini_grain_freeze_rejects_unsupported_stream_or_lr_scope():
    from tests.grain_train_support import recipe
    from titaninfra.engine._pretrain_helpers import _build_optimizer_config

    train = recipe(freeze_params=["vision_encoder"], optimizer={"implementation": "for-loop"})
    config = NS(name="inkling2_loop/Mini", pp=1, tp=1, cp=1, ep=4, dp_replicate=1, dp_shard=4)
    spec = NS(
        _owner=NS(
            multimodal_encoder_fqns=("vision_encoder",),
            vision_parameter_layout=NS(roots=("vision_encoder",)),
        )
    )
    with pytest.raises(ValueError, match="vision freeze layout"):
        _build_optimizer_config(train, [], config, spec, streams=[NS(data_type="text", resolution_policy=None)])
    with pytest.raises(ValueError, match="may not select frozen vision_encoder"):
        _build_optimizer_config(
            train,
            [NS(pattern=".*vision_encoder.*")],
            config,
            spec,
            streams=[NS(data_type="messages", resolution_policy=None)],
        )


def test_legacy_ep1_text_freeze_accepts_name_less_config_fixture():
    from tests.grain_train_support import recipe
    from titaninfra.engine._pretrain_helpers import _build_optimizer_config

    model_config = NS(pp=1, tp=1, cp=1, ep=1)
    spec = NS(_owner=NS(multimodal_encoder_fqns=("vision_encoder",)))
    train = recipe(freeze_params=["vision_encoder"], optimizer={"implementation": "for-loop"})
    config = _build_optimizer_config(
        train,
        [],
        model_config,
        spec,
        streams=[NS(data_type="text", resolution_policy=None)],
    )
    model = torch.nn.Module()
    model.multimodal_encoder_fqns = ("vision_encoder",)
    model.vision_encoder = torch.nn.Linear(2, 2)
    model.text = torch.nn.Linear(2, 2)
    container = config.build(model_parts=[model])
    (optimizer,) = container.optimizers
    owned = {parameter for group in optimizer.param_groups for parameter in group["params"]}
    assert not set(model.vision_encoder.parameters()) & owned
    assert all(not parameter.requires_grad for parameter in model.vision_encoder.parameters())


@pytest.mark.parametrize("mode", ["sft", "vision-sft"])
def test_mini_grain_sft_freeze_on_four_ranks(mode, tmp_path, monkeypatch):
    from examples.inkling2_loop import build_config
    from titaninfra.engine import grain
    from titaninfra.engine.pretrain import build_model_spec

    model, train, streams = build_config(
        mode,
        hf_path="mini",
        data="dataset",
        output=str(tmp_path),
        freeze_vision_encoder=True,
    )
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    monkeypatch.setattr(grain, "data_loaders", lambda *args, **kwargs: ("train", None))
    spec = build_model_spec(model, train)
    assert spec._owner.vision_parameter_layout.roots == ("vision_encoder",)
    assert grain.loaders(streams, train, model, spec, "mini") == ("train", None)


def test_mini_grain_eight_rank_sft_freeze_allows_exact_vision_policy_only(tmp_path, monkeypatch):
    from examples.inkling2_loop import build_config
    from titaninfra.config import ImageBudgetConfig, ResolutionPolicy
    from titaninfra.engine import grain
    from titaninfra.engine.pretrain import build_model_spec

    model, train, streams = build_config(
        "sft",
        hf_path="mini",
        data="dataset.parquet",
        output=str(tmp_path),
        freeze_vision_encoder=True,
        seq_len=512,
    )
    model = model.model_copy(update={"dp_replicate": 2})
    train = train.model_copy(
        update={
            "global_batch_size": 8,
            "grain_budget_policy": "cumulative",
            "grain_end_policy": "infinite",
            "deterministic_training": True,
            "shuffle": False,
            "num_workers": 0,
        }
    )
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    monkeypatch.setattr(grain, "data_loaders", lambda *args, **kwargs: ("train", None))
    spec = build_model_spec(model, train)
    assert grain.loaders(streams, train, model, spec, "mini") == ("train", None)
    image_stream = streams[0].model_copy(
        update={"resolution_policy": ResolutionPolicy(min_pixels=1, max_pixels=4096**2)}
    )
    assert grain.loaders([image_stream], train, model, spec, "mini") == ("train", None)
    image_budget_stream = image_stream.model_copy(
        update={
            "image_budget": ImageBudgetConfig(
                min_side=40,
                max_side=4096,
                max_tokens_per_image=1024,
                max_tokens_total=2048,
            )
        }
    )
    assert grain.loaders([image_budget_stream], train, model, spec, "mini") == ("train", None)

    train_without_freeze = train.model_copy(update={"freeze_params": None})
    with pytest.raises(ValueError, match="Inkling-2-Mini Grain SFT profile"):
        grain.loaders([image_stream], train_without_freeze, model, spec, "mini")
