"""Exercise Grain vision LR and freezing against the models' actual parameter inventories."""

from types import SimpleNamespace

import pytest
import torch

from titaninfra.checkpointing.grain import _layer_schedule, _schedule_recipe, contract, phase
from titaninfra.config import AdamWConfig, CosineSchedulerConfig, TrainConfig
from titaninfra.engine._pretrain_helpers import _adamw_shared_kwargs, _build_optimizer_config, _layer_lr_adamw_groups
from titaninfra.engine.vision_optimizer import bind_trainable_clipping
from titaninfra.models import load_model_spec


@pytest.mark.parametrize(
    ("family", "flavor", "backbone_prefix", "connector_prefix"),
    [
        ("inkling2_loop", "Mini", "vision_encoder.", "vision_encoder.merger."),
        ("kimi_vl", "A3B", "vision_tower.", "projector."),
    ],
    ids=("mini-ep8", "kimi-vl"),
)
@pytest.mark.parametrize(
    "freeze_backbone,freeze_connector", [(False, False), (True, False), (False, True), (True, True)]
)
def test_real_model_inventory_vision_optimizer(
    family, flavor, backbone_prefix, connector_prefix, freeze_backbone, freeze_connector
):
    from torchtitan.components.optim import LRSchedulersContainer
    from torchtitan.config.parallelism import ParallelismConfig

    mini = family == "inkling2_loop"
    parallelism = (
        ParallelismConfig(data_parallel_replicate_degree=1, data_parallel_shard_degree=8, expert_parallel_degree=8)
        if mini
        else None
    )
    spec = load_model_spec(family, flavor, parallelism=parallelism)
    with torch.device("meta"):
        model = spec.build()
    train = TrainConfig(
        data_loading="streaming",
        seq_len=512,
        global_batch_size=8,
        local_batch_size=1,
        optimizer=AdamWConfig(
            lr=1e-4,
            beta1=0.9,
            beta2=0.95,
            eps=1e-8,
            weight_decay=0.01,
            state_dtype="fp32",
            implementation="for-loop",
            layer_lr_overrides={r"^layers\.6\.": 0.5} if mini else None,
        ),
        max_grad_norm=1,
        scheduler=CosineSchedulerConfig(
            min_lr_ratio=0.1,
            warmup_steps=2,
        ),
        steps=5,
        vision_training={
            "backbone": {"freeze": freeze_backbone, "lr_multiplier": 0.25},
            "connector": {"freeze": freeze_connector, "lr_multiplier": 0.75},
        },
    )
    named = dict(model.named_parameters())
    connector = {name for name in named if name.startswith(connector_prefix)}
    backbone = {name for name in named if name.startswith(backbone_prefix)} - connector
    assert backbone and connector and "tok_embeddings.weight" in named
    if mini:
        assert len(backbone) == 420 and len(connector) == 2
        assert any(name.startswith("vision_encoder.layers.22.") for name in backbone)
    else:
        assert any(name.startswith("vision_tower.blocks.26.") for name in backbone)
        assert all(not name.startswith(backbone_prefix) for name in connector)
    assert all(parameter.is_meta and parameter.requires_grad for parameter in named.values())
    frozen = (backbone if freeze_backbone else set()) | (connector if freeze_connector else set())
    groups = _layer_lr_adamw_groups(train, _adamw_shared_kwargs(train))
    model_config = SimpleNamespace(pp=1)
    if not (freeze_backbone and freeze_connector):
        text_only = _build_optimizer_config(
            train, groups, model_config, spec, streams=[SimpleNamespace(data_type="messages", resolution_policy=None)]
        )
        with pytest.raises(ValueError, match="active vision groups require image-enabled message SFT"):
            text_only.build(model_parts=[model])
        assert all(parameter.requires_grad for parameter in named.values())
    configured = _build_optimizer_config(
        train, groups, model_config, spec, streams=[SimpleNamespace(data_type="messages", resolution_policy=object())]
    )
    optim = SimpleNamespace(parameters=list(named.values()), optimizers=configured.build(model_parts=[model]))
    bind_trainable_clipping(optim, [model])
    assert {name for name, parameter in named.items() if not parameter.requires_grad} == frozen
    assert set(optim.parameters) == {named[name] for name in named.keys() - frozen}
    assert all(parameter.grad is None for parameter in named.values())
    assert all(not optimizer.state for optimizer in optim.optimizers.optimizers)
    optim.lr_schedulers = LRSchedulersContainer.Config(warmup_steps=2, decay_type="cosine").build(
        optimizers=optim.optimizers, training_steps=5
    )
    schedule = _layer_schedule(spec, train)
    schedule["recipe"] = _schedule_recipe(train)
    _, owned = contract(model, optim.optimizers.optimizers, 0, schedule)
    assert owned.keys() == named.keys() - frozen
    trainer = SimpleNamespace(engine=SimpleNamespace(optim=optim, model_parts=[model], num_completed_steps=0))
    report = phase(trainer, schedule)
    for key, base_rate in (("lr", train.optimizer.lr / 2), ("next_lr", train.optimizer.lr)):
        rates = report[key]
        assert rates.keys() == owned.keys()
        assert rates["tok_embeddings.weight"] == pytest.approx(base_rate, rel=1e-6, abs=0)
        for name, rate in rates.items():
            factor = 1.0
            if name in backbone:
                factor = 0.25
            elif name in connector:
                factor = 0.75
            elif mini and name.startswith("layers.6."):
                factor = 0.5
            assert rate == pytest.approx(base_rate * factor, rel=1e-6, abs=0), name
