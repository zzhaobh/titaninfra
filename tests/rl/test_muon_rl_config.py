import pytest
from pydantic import ValidationError
from torch import nn

from examples.rl.kimi_math import make_kimi_math_config
from tests.conftest import _MUON_DEFAULTS
from titaninfra.config import ModelConfig, RLConfig, TrainConfig


def recipe(tmp_path, name="MuonAdamW", **kwargs) -> RLConfig:
    config = make_kimi_math_config(dump_folder=str(tmp_path), ckpt_subdir="checkpoints")
    if name == "MuonAdamW":
        kwargs = {**_MUON_DEFAULTS, **kwargs}
    optimizer = {**config.train.optimizer.model_dump(), "name": name, **kwargs}
    return config.model_copy(update={"train": {"optimizer": optimizer}})


def build_optimizer(train: TrainConfig, model: ModelConfig):
    from titaninfra.engine._pretrain_helpers import _adamw_shared_kwargs, _build_optimizer_config
    from titaninfra.rl.services.trainer import _rl_param_groups

    groups = _rl_param_groups(train, None, _adamw_shared_kwargs(train))
    return _build_optimizer_config(train, groups, model, model_spec=None, stage="rl")


def test_rl_muon_dispatch_and_classification(tmp_path):
    from titaninfra.optimizers.mixed_optimizer import MixedOptimizersContainer, _classify_params

    config = recipe(tmp_path, muon_min_ndim_size=4, muon_lr=0.001)
    optim = build_optimizer(config.train, config.model)
    assert isinstance(optim, MixedOptimizersContainer.Config)
    assert optim.muon_lr == 0.001 and optim.optimizers[0].lr == config.train.optimizer.lr
    model = nn.ModuleDict(dict(tok_embeddings=nn.Embedding(8, 4), hidden=nn.Linear(4, 4),
                               norm=nn.LayerNorm(4), lm_head=nn.Linear(4, 8), gate=nn.Linear(4, 2),
                               frozen=nn.Linear(4, 4).requires_grad_(False)))
    muon, adam = _classify_params(model, optim.muon_min_ndim_size, include_router=optim.muon_include_router)
    assert {id(p) for p in muon} == {id(model.hidden.weight)}
    assert {id(p) for p in adam} == {id(p) for p in model.parameters() if p.requires_grad and p is not model.hidden.weight}


@pytest.mark.parametrize(
    "ep,compiled,backend",
    [(4, True, "titaninfra"), (4, False, "torchtitan"), (8, False, "titaninfra"), (8, False, "torchtitan")],
)
def test_mini_rl_dist_muon_uses_the_full_matrix_container(tmp_path, monkeypatch, ep, compiled, backend):
    from examples.rl.inkling2_mini_grpo import build_config
    from titaninfra.config import ClusterConfig, preflight
    from titaninfra.optimizers.inkling2_dist_muon_container import Inkling2DistMuonContainer

    config = build_config(
        tmp_path, saturated=True, ep=ep, optimizer_name="DistMuon",
        dist_muon_compile_ns=compiled, muon_lr=5e-6, dist_muon_ns_backend=backend
    )
    # Offline admission derives the shard from trainer_gpus, even when a
    # driver environment inherited a different world from the launcher.
    monkeypatch.setenv("WORLD_SIZE", "2")
    config = config.model_copy(update={"model": {"dp_shard": -1}})
    restored = RLConfig.model_validate_json(config.model_dump_json())
    assert restored.train == config.train
    plan = preflight(rl=restored, cluster=ClusterConfig(nodes=1, gpus_per_node=8))
    mesh = plan.require_valid(1).mesh
    assert (mesh.dp_replicate, mesh.dp_shard, mesh.ep) == (8 // ep, ep, ep)
    monkeypatch.setenv("WORLD_SIZE", "8")
    optim = build_optimizer(restored.train, restored.model)
    assert isinstance(optim, Inkling2DistMuonContainer.Config)
    assert optim.ep == ep and not optim.optimizers
    assert optim.muon_compile_ns is compiled and optim.muon_ns_backend == backend
    assert optim.muon_lr == 5e-6 and optim.adamw.lr == config.train.optimizer.lr
    assert optim.muon_adjust_lr_fn == "match_rms_adamw"
    assert optim.layer_lr_overrides == config.train.optimizer.layer_lr_overrides
    assert config.train.freeze_params == ["vision_encoder"]
    monkeypatch.setenv("WORLD_SIZE", "4")
    with pytest.raises(ValueError):
        build_optimizer(restored.train, restored.model)


def test_mini_grpo_preserves_the_original_optimizer_and_requires_an_explicit_rate(tmp_path):
    from examples.rl.inkling2_mini_grpo import build_config

    control = build_config(tmp_path, saturated=True)
    assert control.train.optimizer.name == "MuonAdamW" and control.train.optimizer.muon_lr == 1e-4
    assert "dist_muon_compile_ns" not in control.train.optimizer.model_dump()
    with pytest.raises(ValueError, match="muon_lr"):
        build_config(tmp_path, optimizer_name="DistMuon")
    eager = build_config(tmp_path, optimizer_name="DistMuon", muon_lr=5e-6)
    assert eager.train.optimizer.name == "DistMuon" and eager.train.optimizer.dist_muon_compile_ns is None
    with pytest.raises(ValueError, match="optimizer_name"):
        build_config(tmp_path, dist_muon_compile_ns=False, muon_lr=5e-6)
    with pytest.raises(ValueError, match="dist_muon_compile_ns"):
        build_config(tmp_path, dist_muon_ns_backend="torchtitan")
    with pytest.raises(ValidationError, match="EP8.*eager BF16"):
        build_config(tmp_path, optimizer_name="DistMuon", dist_muon_compile_ns=True, muon_lr=5e-6)
    with pytest.raises(ValidationError, match="EP4.*2x4"):
        build_config(tmp_path, gpus=4, optimizer_name="DistMuon", dist_muon_compile_ns=False, muon_lr=5e-6)


@pytest.mark.parametrize(
    "changes,match",
    [
        ({"train": {"optimizer": {"muon_gather_mode": False}}}, "full matrices"),
        ({"train": {"optimizer": {"muon_scale_factor": 1.0}}}, "scale"),
        ({"train": {"freeze_params": []}}, "vision_encoder"),
        ({"train": {"optimizer": {"muon_include_router": True}}}, "AdamW routers"),
        ({"model": {"ep_backend": "deepep"}}, "standard"),
        ({"train": {"exclude_from_loading": ["optimizer"]}}, "checkpoint"),
    ],
)
def test_mini_grpo_dist_muon_refuses_incompatible_edits(tmp_path, changes, match):
    from examples.rl.inkling2_mini_grpo import build_config

    config = build_config(tmp_path, saturated=True, optimizer_name="DistMuon", muon_lr=5e-6)
    with pytest.raises(ValidationError, match=match):
        config.model_copy(update=changes)


def test_vlm_dist_muon_rejects_incomplete_matrix_settings(tmp_path):
    config = make_kimi_math_config(dump_folder=str(tmp_path), ckpt_subdir="checkpoints")
    optimizer = {**config.train.optimizer.model_dump(), "name": "DistMuon"}
    train = config.train.model_copy(update={"optimizer": optimizer})
    assert config.model.family == "kimi_k2_7"
    assert train.optimizer.muon_scale_factor == 0.2 and train.optimizer.muon_include_router is True
    error = "DistMuon.*explicit Muon settings.*muon_min_ndim_size=4096"
    with pytest.raises(ValidationError, match=error):
        config.model_copy(update={"train": {"optimizer": optimizer}})
    with pytest.raises(ValidationError, match=error):
        config.model_copy(update={"train": train})
    assert config.train.optimizer.name == "AdamW"
    with pytest.raises(ValueError, match=error):
        build_optimizer(train, config.model)


def test_rl_rejects_unsupported_muon_parameter_groups_before_launch(tmp_path):
    from examples.rl.kimi_ppo_critic import make_kimi_ppo_critic_config

    with pytest.raises(ValueError, match="MuonAdamW.*layer_lr_overrides.*Mini"):
        recipe(tmp_path, layer_lr_overrides={"layers": 0.5})
    ppo = make_kimi_ppo_critic_config(dump_folder=str(tmp_path), ckpt_subdir="ckpt", value_lr_multiplier=0.1)
    optimizer = {**ppo.train.optimizer.model_dump(), "name": "MuonAdamW", **_MUON_DEFAULTS}
    mixed = ppo.train.model_copy(update={"optimizer": optimizer})
    with pytest.raises(ValidationError, match="MuonAdamW.*algorithm.critic.lr_multiplier.*AdamW"):
        ppo.model_copy(update={"train": mixed})
    assert ppo.train.optimizer.name == "AdamW"
    shared = ppo.model_copy(update={"algorithm": {"critic": {"lr_multiplier": None}}, "train": mixed})
    assert RLConfig.model_validate_json(shared.model_dump_json()) == shared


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
