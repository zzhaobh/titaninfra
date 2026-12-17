import pytest
from torch import nn

from examples.rl.kimi_math import make_kimi_math_config
from titaninfra.rl.config import RLConfig


def recipe(tmp_path, name="MuonAdamW", **kwargs):
    data = make_kimi_math_config(dump_folder=str(tmp_path), ckpt_subdir="checkpoints").model_dump()
    data["train"].update(optimizer_name=name, **kwargs)
    return RLConfig(**data)


def build_optimizer(config):
    from titaninfra.engine._pretrain_helpers import _adamw_shared_kwargs, _build_optimizer_config
    from titaninfra.rl.services.trainer import _rl_param_groups

    groups = _rl_param_groups(config.train, None, _adamw_shared_kwargs(config.train))
    return _build_optimizer_config(config.train, groups, config.model, model_spec=None)


def test_rl_muon_dispatch_and_classification(tmp_path):
    from titaninfra.optimizers.mixed_optimizer import MixedOptimizersContainer, _classify_params

    config = recipe(tmp_path, muon_min_ndim_size=4, muon_lr=0.001)
    optim = build_optimizer(config)
    assert isinstance(optim, MixedOptimizersContainer.Config)
    assert optim.muon_lr == 0.001 and optim.optimizers[0].lr == config.train.lr
    model = nn.ModuleDict(dict(tok_embeddings=nn.Embedding(8, 4), hidden=nn.Linear(4, 4),
                               norm=nn.LayerNorm(4), lm_head=nn.Linear(4, 8), gate=nn.Linear(4, 2),
                               frozen=nn.Linear(4, 4).requires_grad_(False)))
    muon, adam = _classify_params(model, optim.muon_min_ndim_size, include_router=optim.muon_include_router)
    assert {id(p) for p in muon} == {id(model.hidden.weight)}
    assert {id(p) for p in adam} == {id(p) for p in model.parameters() if p.requires_grad and p is not model.hidden.weight}


def test_dist_muon_rejects_unimplemented_layout(tmp_path):
    with pytest.raises(ValueError, match="kimi_k3"):
        build_optimizer(recipe(tmp_path, "DistMuon"))


def test_invalid_muon_lr(tmp_path):
    with pytest.raises(ValueError, match="muon_lr"):
        recipe(tmp_path, muon_lr=0)


def test_inkling_expert_routing():
    import torch

    from titaninfra.optimizers.mixed_optimizer import _classify_params

    model = torch.nn.Module()
    model.routed_experts = torch.nn.Module()
    for name, shape in [('w13', (2, 2, 8, 4)), ('w2', (2, 4, 8))]:
        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(torch.ones(shape))
        setattr(model.routed_experts, name, layer)
    model.message_gate = torch.nn.Linear(4, 4, bias=False)
    muon, adam = _classify_params(model, min_ndim_size=1)
    assert {id(p) for p in muon} == {id(p) for p in model.routed_experts.parameters()}
    assert adam == [model.message_gate.weight]
