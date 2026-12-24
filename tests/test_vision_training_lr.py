"""Pydantic controls and physical ownership for declared vision parameter layouts."""

import pytest
from pydantic import ValidationError

from titaninfra.config import VisionGroupTrainingConfig, VisionTrainingConfig
from titaninfra.models.vision_training import VisionParameterLayout, resolve_vision_training


@pytest.mark.parametrize(
    ("layout", "backbone", "connector"),
    [
        (
            VisionParameterLayout("vision_encoder", "vision_encoder.merger"),
            "vision_encoder.patch_embed.weight",
            "vision_encoder.merger.linear_1.weight",
        ),
        (
            VisionParameterLayout("vision_tower", "projector"),
            "vision_tower.patch_embed.weight",
            "projector.linear_1.weight",
        ),
    ],
)
@pytest.mark.parametrize("freeze_backbone", [False, True])
@pytest.mark.parametrize("freeze_connector", [False, True])
def test_mini_and_kimi_disjoint_rates_and_freeze_precedence(
    layout, backbone, connector, freeze_backbone, freeze_connector
):
    tower, merger = object(), object()
    config = VisionTrainingConfig(
        backbone={"freeze": freeze_backbone, "lr_multiplier": 0.1},
        connector={"freeze": freeze_connector, "lr_multiplier": 0.7},
    )
    plan = resolve_vision_training(
        config,
        layout=layout,
        named_parameters=[
            (backbone, tower),
            (backbone + "_alias", tower),
            (connector, merger),
            (connector, merger),
            (f"layers.0.{connector}", object()),
            (f"{layout.connector}_other.weight", object()),
        ],
        stage="sft",
    )
    assert [group.name for group in plan.groups] == ["backbone", "connector"]
    assert plan.backbone.parameter_names == (
        (backbone, f"{layout.connector}_other.weight") if layout.roots == (layout.backbone,) else (backbone,)
    )
    assert plan.connector.parameter_names == (connector,)
    assert plan.backbone.frozen is freeze_backbone and plan.connector.frozen is freeze_connector
    assert plan.backbone.lr_multiplier == (None if freeze_backbone else 0.1)
    assert plan.connector.lr_multiplier == (None if freeze_connector else 0.7)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"freeze": 1},
        {"lr_multiplier": True},
        {"lr_multiplier": "0.1"},
        {"lr_multiplier": 0},
        {"lr_multiplier": -0.1},
        {"lr_multiplier": float("inf")},
        {"lr_multiplier": float("nan")},
        {"unexpected": 1},
    ],
)
def test_invalid_group_config(kwargs):
    with pytest.raises(ValidationError):
        VisionGroupTrainingConfig(**kwargs)


def test_none_and_empty_do_not_inspect_model():
    def invalid_parameters():
        raise AssertionError("legacy optimizer path must not inspect parameters")
        yield

    for config in (None, VisionTrainingConfig()):
        assert resolve_vision_training(config, layout=None, named_parameters=invalid_parameters(), stage="sft") is None


def test_rl_unfreeze_requires_group_specific_publication():
    names = [("vision.weight", object()), ("projector.weight", object())]
    arguments = {"layout": VisionParameterLayout("vision", "projector"), "named_parameters": names, "stage": "rl"}
    config = VisionTrainingConfig(connector={"freeze": False, "lr_multiplier": 0.2})
    with pytest.raises(ValueError, match="connector training requires verified weight publication"):
        resolve_vision_training(config, **arguments, published_groups=("backbone",))
    plan = resolve_vision_training(config, **arguments, published_groups=("connector",))
    assert plan.backbone.frozen and plan.backbone.lr_multiplier is None
    assert plan.connector.lr_multiplier == 0.2
    frozen = resolve_vision_training(
        VisionTrainingConfig(connector={"freeze": True, "lr_multiplier": 0.2}), **arguments
    )
    assert frozen.connector.lr_multiplier is None
    with pytest.raises(ValueError, match="requires an active group or explicit freeze"):
        resolve_vision_training(VisionTrainingConfig(connector={"lr_multiplier": 0.2}), **arguments)


@pytest.mark.parametrize("alias", ["vision.merger.alias", "lm_head.weight", "same_name", "none"])
def test_invalid_parameter_ownership(alias):
    shared = object()
    names = [("vision.weight", shared), ("vision.merger.weight", object())]
    if alias == "same_name":
        names.append(("vision.weight", object()))
        error = "multiple physical parameters"
    elif alias == "none":
        names.pop()
        error = "missing backbone or connector"
    else:
        names.append((alias, shared))
        error = "aliases .* across optimizer groups"
    with pytest.raises(ValueError, match=error):
        resolve_vision_training(
            VisionTrainingConfig(backbone={"lr_multiplier": 0.3}),
            layout=VisionParameterLayout("vision", "vision.merger"),
            named_parameters=names,
            stage="sft",
        )


def test_real_family_declarations_match_resolver_boundaries():
    pytest.importorskip("torchtitan")
    from titaninfra.models.inkling2_loop.model import Inkling2Mini
    from titaninfra.models.kimi_vl.model import KimiVLModel

    for owner, expected in (
        (Inkling2Mini, ("vision_encoder", "vision_encoder.merger")),
        (KimiVLModel, ("vision_tower", "projector")),
    ):
        layout = owner.vision_parameter_layout
        assert (layout.backbone, layout.connector) == expected
        backbone_name, connector_name = (f"{root}.weight" for root in expected)
        plan = resolve_vision_training(
            VisionTrainingConfig(connector={"lr_multiplier": 0.25}),
            layout=layout,
            named_parameters=[(backbone_name, object()), (connector_name, object())],
            stage="sft",
        )
        assert plan.backbone.parameter_names == (backbone_name,)
        assert plan.backbone.lr_multiplier == 1.0
        assert plan.connector.parameter_names == (connector_name,)
        assert plan.connector.lr_multiplier == 0.25
