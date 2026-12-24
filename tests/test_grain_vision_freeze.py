from types import SimpleNamespace as NS

import pytest
import torch
import torch.distributed.checkpoint as dcp

from tests.conftest import make_test_train_config
from titaninfra.checkpointing import grain as ck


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
    assert not ck.Transaction._idle_encoders(NS(trainer=trainer))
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
    cfg = _build_optimizer_config(train, [], config, spec, streams=[NS(data_type="text", resolution_policy=None)])
    for streams in (None, [NS(data_type="messages")], [NS(data_type="text", resolution_policy=object())]):
        with pytest.raises(ValueError):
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
            [NS(data_type="text", resolution_policy=None)],
            recipe(optimizer={"layer_lr_overrides": {"foo": 1.0}}),
            config,
            spec,
            "unused",
        )
