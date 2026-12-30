from copy import deepcopy
from types import SimpleNamespace as NS

import pytest
import torch
import torch.distributed.checkpoint as dcp

from tests.conftest import make_test_train_config
from titaninfra.checkpointing import grain as ck


@pytest.mark.parametrize("nested", [True, False])
@pytest.mark.parametrize("freeze_backbone", [True, False])
@pytest.mark.parametrize("freeze_connector", [True, False])
def test_vision_backward_and_one_update(nested, freeze_backbone, freeze_connector):
    from tests.grain_train_support import recipe
    from tests.test_vision_optimizer import _build, _parts

    model, spec = _parts(nested)
    layout = model.vision_parameter_layout
    tower = model.get_submodule(layout.backbone)
    tower.repeat = tower.layers["1"] if nested else tower.blocks[1]
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(0.25)
    reference = deepcopy(model)
    train = recipe(
        optimizer={"implementation": "for-loop", "weight_decay": 0.0},
        vision_training={"backbone": {"freeze": freeze_backbone}, "connector": {"freeze": freeze_connector}},
    )
    optim = _build(train, model, spec)
    named = dict(model.named_parameters())
    backbone, connector = layout.partition(named)
    frozen = (backbone if freeze_backbone else set()) | (connector if freeze_connector else set())
    active = {p for name, p in named.items() if name not in frozen}
    leaves = optim.optimizers.optimizers
    owned = [p for leaf in leaves for group in leaf.param_groups for p in group["params"]]
    assert len(owned) == len(optim.parameters) == len(active)
    assert set(owned) == set(optim.parameters) == active

    def backward(part):
        inputs = torch.ones(2, 2, requires_grad=True)
        encoder = part.get_submodule(layout.backbone)
        first, last = encoder.layers.values() if nested else encoder.blocks
        assert encoder.repeat is last
        features = encoder.repeat(last(first(inputs)))
        projected = part.get_submodule(layout.connector)(features)
        part.layers["6"](part.language(projected)).sum().backward()
        return inputs.grad

    # Freezing the merger must preserve the tower's derivative, even when
    # one physical block is used twice. Compare to a fully trainable graph.
    upstream = backward(model)
    torch.testing.assert_close(upstream, backward(reference))
    assert upstream.abs().sum() > 0
    original = dict(reference.named_parameters())
    for name, p in named.items():
        if name in frozen:
            assert not p.requires_grad and p.grad is None
        else:
            torch.testing.assert_close(p.grad, original[name].grad)
            assert p.grad.abs().sum() > 0
    torch.nn.utils.clip_grad_norm_(optim.parameters, train.max_grad_norm, error_if_nonfinite=True)
    optim.optimizers.step()
    for name, p in named.items():
        assert torch.equal(p, original[name]) == (name in frozen)
        states = [leaf.state[p] for leaf in leaves if p in leaf.state]
        assert [int(state["step"]) for state in states] == ([] if name in frozen else [1])


def test_aliased_tower_and_merger_are_rejected_before_freezing():
    from tests.grain_train_support import recipe
    from tests.test_vision_optimizer import _build, _parts

    model, spec = _parts()
    model.vision_encoder.merger.weight = model.vision_encoder.layers["1"].weight
    train = recipe(vision_training={"connector": {"freeze": True}}, optimizer={"implementation": "for-loop"})
    with pytest.raises(ValueError, match="aliases.*across optimizer groups"):
        _build(train, model, spec)
    assert all(p.requires_grad for p in model.parameters())


@pytest.mark.parametrize(
    "freeze_tower,freeze_connector,pixel_grad",
    [(True, True, False), (True, False, False), (False, True, False), (False, False, False), (True, True, True)],
)
def test_moonvit_retains_activations_only_on_required_paths(freeze_tower, freeze_connector, pixel_grad):
    """Run the eager image blocks and projector, without compile or checkpoint wrappers."""
    from tests.grain_train_support import recipe
    from tests.test_frozen_parameter_resources import _saved_during
    from tests.test_vision_optimizer import _build, _parts
    from titaninfra.models.kimi_vl.model import KimiVLMultiModalProjector
    from titaninfra.models.kimi_vl.vision_encoder import MoonViT

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(73)
        model, spec = _parts(nested=False)
        model.vision_tower = MoonViT(8, 1, 2, 16, patch_size=2, init_pos_emb_hw=2, attn_impl="sdpa")
        model.projector = KimiVLMultiModalProjector(vision_hidden=8, text_hidden=3)
    tower = model.vision_tower
    tower.rope_2d.max_height = tower.rope_2d.max_width = 2
    train = recipe(
        optimizer={"implementation": "for-loop"},
        vision_training={"backbone": {"freeze": freeze_tower}, "connector": {"freeze": freeze_connector}},
    )
    _build(train, model, spec)
    pixels = torch.linspace(-1, 1, 96).reshape(8, 3, 2, 2).requires_grad_(pixel_grad)
    grids = torch.tensor([[2, 2], [2, 2]])
    calls = []
    tower.blocks[0].wqkv.register_forward_pre_hook(lambda *_: calls.append("qkv"))
    features, tower_saved = _saved_during(lambda x: tower(x, grids), pixels)
    projected, connector_saved = _saved_during(model.projector, features)
    tower_graph = pixel_grad or not freeze_tower
    connector_graph = tower_graph or not freeze_connector
    assert bool(tower_saved) == tower_graph and all(x.requires_grad == tower_graph for x in features)
    assert bool(connector_saved) == projected.requires_grad == connector_graph
    model.language(projected).sum().backward()
    assert calls == ["qkv"]
    assert (tower.blocks[0].wqkv.weight.grad is None) == freeze_tower
    assert (model.projector.linear_2.weight.grad is None) == freeze_connector
    if pixel_grad:
        assert pixels.grad.abs().sum() > 0
    if not freeze_tower:
        assert tower.patch_embed.proj.weight.grad.abs().sum() > 0


def test_frozen_vision(tmp_path):
    model = torch.nn.Module()
    model.multimodal_encoder_fqns = ("vision_encoder",)
    model.vision_encoder = torch.nn.Linear(2, 2).requires_grad_(False)
    model.text = torch.nn.Linear(2, 1)
    opt = torch.optim.AdamW(model.text.parameters(), lr=0.01)
    engine = NS(model_parts=[model], optim=NS(lr_schedulers=NS(schedulers=[NS(optimizer=opt)])))
    trainer = NS(engine=engine, dataloader=NS(mm=False))
    before = {k: v.clone() for k, v in model.state_dict().items()}
    model.text(torch.ones(2)).sum().backward()
    opt.step()
    layout, groups = ck.live(trainer, 1)
    assert set(layout) == set(before) and set(groups) == {"text.weight", "text.bias"}
    assert set(opt.state) == set(model.text.parameters())
    assert torch.equal(before["vision_encoder.weight"], model.vision_encoder.weight)
    assert not torch.equal(before["text.weight"], model.text.weight)
    transaction = NS(trainer=trainer, schedule={})
    assert not ck.Transaction._idle_encoders(transaction)
    path = tmp_path / "dcp"
    saved = {k: v.clone() for k, v in model.state_dict().items()}
    dcp.save({"model": model, "optimizer": opt}, checkpoint_id=path, no_dist=True)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        for state in opt.state.values():
            state["step"].zero_()
    dcp.load({"model": model, "optimizer": opt}, checkpoint_id=path, no_dist=True)
    for k, v in saved.items():
        torch.testing.assert_close(model.state_dict()[k], v)
    assert ck.live(trainer, 1) == (layout, groups)
    model.vision_encoder.weight.requires_grad_(True)
    assert ck.Transaction._idle_encoders(transaction) == {"vision_encoder.weight"}
    with pytest.raises(ValueError):
        ck.live(trainer, 0)
    model.vision_encoder.requires_grad_(False)
    trainer.dataloader.mm = True
    with pytest.raises(ValueError):
        ck.live(trainer, 0)
    trainer.dataloader.mm = False
    with pytest.raises(ValueError):
        ck.contract(
            model, [torch.optim.AdamW(model.parameters())], 0, inactive=ck._text_encoders(model, trainer.dataloader)
        )
    model.text.bias.requires_grad_(False)
    with pytest.raises(ValueError):
        ck.live(trainer, 0)


def test_vision_optimizer():
    from tests.grain_train_support import recipe
    from titaninfra.config import ModelConfig
    from titaninfra.engine._pretrain_helpers import _build_optimizer_config
    from titaninfra.engine.pretrain import build_model_spec

    train = recipe(freeze_params=["vision_encoder"], optimizer={"implementation": "for-loop"})
    config = ModelConfig(
        name="kimi_k2_7/debugmodel",
        dtype="bf16",
        param_dtype="fp32",
        attn_backend="flex",
        attn_mask_type="block_causal",
        ac_mode="none",
        compile=False,
    )
    spec = build_model_spec(config, train)
    model = spec.build()
    cfg = _build_optimizer_config(train, [], config, spec, streams=[NS(data_type="text", resolution_policy=None)])
    container = cfg.build(model_parts=[model])
    (opt,) = container.optimizers
    vision = set(model.vision_encoder.parameters())
    text = set(model.parameters()) - vision
    assert vision and text and all(not p.requires_grad for p in vision)
    assert set(p for group in opt.param_groups for p in group["params"]) == text
    assert all(p.requires_grad for p in text)
    first = next(iter(vision))
    with torch.no_grad():
        first.fill_(0.5)
    p = min(text, key=lambda p: p.numel())
    with torch.no_grad():
        p.fill_(1)
    before = p.clone()
    p.sum().backward()
    assert p.grad.abs().sum() > 0
    container.step()
    assert not torch.equal(before, p) and not vision.intersection(opt.state)
    assert all(p.grad is None for p in vision) and first.eq(0.5).all()
    ck.contract(model, [opt], 0, inactive=ck._text_encoders(model, NS(mm=False)))


def test_freeze_layout():
    from tests.grain_train_support import recipe
    from titaninfra.config import ModelConfig, StreamConfig
    from titaninfra.engine._pretrain_helpers import _build_optimizer_config
    from titaninfra.engine.pretrain import build_model_spec

    train = recipe(freeze_params=["vision_encoder"], optimizer={"implementation": "for-loop"})
    config = ModelConfig(
        name="kimi_k2_7/debugmodel",
        dtype="bf16",
        param_dtype="fp32",
        attn_backend="flex",
        attn_mask_type="block_causal",
        ac_mode="none",
        compile=False,
    )
    spec = build_model_spec(config, train)
    cfg = _build_optimizer_config(train, [], config, spec, streams=[NS(data_type="text", resolution_policy=None)])
    for streams in (
        None,
        [NS(data_type="messages", resolution_policy=None)],
        [NS(data_type="text", resolution_policy=object())],
    ):
        with pytest.raises(ValueError, match="vision freeze layout"):
            _build_optimizer_config(train, [], config, spec, streams=streams)
    model = torch.nn.Module()
    model.vision_encoder = torch.nn.Linear(2, 2)
    model.text = torch.nn.Linear(2, 2)
    with pytest.raises(ValueError):
        cfg.build(model_parts=[model])
    model.multimodal_encoder_fqns = ("vision_encoder",)
    with pytest.raises(TypeError):
        cfg.build(model_parts=[model], invalid_option=True)
    assert all(p.requires_grad for p in model.parameters())
    model.text.weight = model.vision_encoder.weight
    with pytest.raises(ValueError):
        cfg.build(model_parts=[model])
    assert all(p.requires_grad for p in model.parameters())
    for opts in (
        dict(freeze_params=["vision"]),
        dict(freeze_params=["vision_encoder"], optimizer={"name": "MuonAdamW"}),
    ):
        bad_train = make_test_train_config(**(train.model_dump(exclude_unset=True) | opts))
        with pytest.raises(ValueError, match="vision freeze layout"):
            _build_optimizer_config(bad_train, [], config, spec, streams=[NS(data_type="text", resolution_policy=None)])
    from titaninfra.engine.grain import loaders

    with pytest.raises(ValueError, match="layer_lr_overrides"):
        loaders(
            [StreamConfig(local="unopened", data_type="text")],
            recipe(optimizer={"layer_lr_overrides": {"foo": 1.0}}),
            config,
            spec,
            "unused",
        )
