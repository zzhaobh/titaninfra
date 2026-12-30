"""Kimi-VL image DistMuon checks at the optimizer and recipe boundaries."""

# ruff: noqa: E402

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchtitan")

from torchtitan.components.optim import AdamW, OptimizersContainer
from torchtitan.config.parallelism import ParallelismConfig

from titaninfra.models.kimi_k2_7 import qk_clip
from titaninfra.models.kimi_k2_7.flavors import build_model_config
from titaninfra.models.kimi_k2_7.model import KimiK25Model
from titaninfra.optimizers import kimi_vl_dist_muon as muon
from titaninfra.optimizers import kimi_vl_dist_muon_container as container
from titaninfra.optimizers.kimi_vl_dist_muon_container import KimiVLDistMuonContainer
from titaninfra.rl.services.kimi_execution import optimizer_receipt
from titaninfra.utils.optim_load_compat import install_preserve_state_dtype_on_load_compat


def _meta_vlm():
    config = build_model_config(
        "Kimi-VL-A3B",
        parallelism=ParallelismConfig(
            data_parallel_replicate_degree=2,
            data_parallel_shard_degree=2,
            expert_parallel_degree=2,
        ),
        seq_len=8192,
    )
    with torch.device("meta"):
        return config.build()


def _cpu_container(monkeypatch, model, adamw):
    # Exercise the actual optimizer container and flattened checkpoint loader.
    # Device mesh construction and the inventory are isolated from the hook test.
    inventory = {"weight": muon.KimiParameter((2, 3), "adamw")}
    context = SimpleNamespace(dp_replicate=2, dp_shard=2, ep=2, tp=1, pp=1, cp=1)
    monkeypatch.setattr(container.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(container.dist, "get_world_size", lambda: 4)
    monkeypatch.setattr(container, "resolve_fsdp_mesh", lambda context: (None, None))
    monkeypatch.setattr(container, "resolve_sparse_fsdp_mesh", lambda context: (object(), None))
    monkeypatch.setattr(container, "kimi_vl_parameter_inventory", lambda: inventory)
    monkeypatch.setattr(muon, "kimi_vl_parameter_inventory", lambda: inventory)
    config = KimiVLDistMuonContainer.Config(adamw=adamw)
    return config.build(model_parts=[model], parallelism_context=context)


@pytest.mark.parametrize("base_first", [False, True])
def test_native_clip_once_across_container_order_and_reload(monkeypatch, base_first):
    # Optimizer.__init__ wraps the concrete type's step method. A previously
    # instantiated base container also has a wrapped step method.
    adamw = AdamW.Config(pattern=".*", lr=0.01, fused=False)
    ordinary = OptimizersContainer.Config(optimizers=[adamw])
    control = torch.nn.Linear(3, 2, bias=False)
    model = torch.nn.Linear(3, 2, bias=False)
    if base_first:
        ordinary.build(model_parts=[control])
    with monkeypatch.context() as setup:
        optimizer = _cpu_container(setup, model, adamw)

    # Only the actual DTensor write is substituted. Let the upstream hook
    # reduce and clear two microbatches' maxima on its real first MLA layer.
    graph = torch.nn.Module()
    graph.layers = torch.nn.ModuleList([_meta_vlm().layers["0"]])
    layer = graph.layers[0].attention
    inner = layer.inner_attention.inner_attention
    assert isinstance(inner, qk_clip.QKClipFlexInnerAttention)
    loss = SimpleNamespace(mesh=torch.tensor([0]), size=lambda: 1)
    context = SimpleNamespace(get_mesh=lambda name: {"loss": loss}[name])
    events = []

    def observe(attention, scales, *, alpha, reduction_ranks):
        assert attention is layer and alpha == 0.5 and reduction_ranks == {0}
        torch.testing.assert_close(scales, torch.tensor([0.5, 1.0]))
        events.append("clip")

    monkeypatch.setattr(qk_clip, "_clip_mla_weights", observe)
    optimizer.register_step_pre_hook(lambda *_: events.append("before"))
    optimizer.optimizers[0].register_step_post_hook(lambda *_: events.append("leaf"))
    KimiK25Model._register_optimizer_hooks(optimizer, [graph], context)
    optimizer.register_step_post_hook(lambda *_: events.append("after"))
    install_preserve_state_dtype_on_load_compat()
    for step in range(2):
        if step:
            if not base_first:
                ordinary.build(model_parts=[control])
            state = optimizer.state_dict()
            optimizer.load_state_dict(state)
        events.clear()
        for maxima in ([200.0, 50.0], [110.0, 75.0]):
            inner._process_aux(SimpleNamespace(max_scores=torch.tensor(maxima).view(1, 2, 1)))
        assert len(inner.max_attention_logits_H) == 2
        model.weight.grad = torch.full_like(model.weight, 0.7)
        if step:
            # Reject a missing scheduler restore before model hooks touch any counters.
            (group,) = optimizer.optimizers[0].param_groups
            rate = group["lr"]
            group["lr"] = rate / 2
            with pytest.raises(ValueError, match="resumed scheduler"):
                optimizer.step()
            assert events == [] and len(inner.max_attention_logits_H) == 2
            group["lr"] = rate
        optimizer.step()
        assert events == ["before", "leaf", "clip", "after"]
        assert inner.max_attention_logits_H == []
        assert optimizer.optimizers[0].state[model.weight]["step"].item() == step + 1


def test_dist_muon_requires_every_native_qk_clip_layer():
    model = _meta_vlm()
    model.vision_encoder.requires_grad_(False)
    assert len(model.layers) == 27
    first = model.layers["0"].attention.inner_attention
    last = model.layers["26"].attention.inner_attention
    original = last.inner_attention
    assert not list(original.parameters())
    last.inner_attention = torch.nn.Identity()
    with pytest.raises(ValueError, match="native MLA QK-Clip"):
        muon.kimi_vl_parameter_groups(model, None)
    last.inner_attention = first.inner_attention
    with pytest.raises(ValueError, match="independent QK-Clip"):
        muon.kimi_vl_parameter_groups(model, None)
    last.inner_attention = original
    muon.kimi_vl_parameter_groups(model, None)


def test_bound_receipt_checks_identity_frozen_projector_and_whole_expert_axes():
    # Use all original FQNs. Only the distributed leaf and local plan are stand-ins.
    model = _meta_vlm()
    model.vision_encoder.requires_grad_(False)
    inventory = muon.kimi_vl_parameter_inventory()
    groups, frozen = muon.kimi_vl_parameter_groups(model, None)
    assert len(frozen) == 443 and any(name.startswith("vision_encoder.projector.") for name in frozen)
    names, params = zip(*groups["adamw", 1.0], strict=True)
    assert "layers.1.feed_forward.router.gate.weight" in names
    adamw = AdamW.Config(pattern=".*", lr=1e-6, fused=False).build(params=[{"params": params, "param_names": names}])
    names, params = zip(*groups["muon", 1.0], strict=True)
    matrices = Mock(spec=muon.KimiVLDistMuon)
    matrices.dist_muon_layout = "kimi_vl"
    matrices.ns_backend = "titaninfra"
    matrices.compile_ns = False
    matrices.ns_dtype = torch.bfloat16
    matrices.param_groups = [
        {
            "params": params,
            "param_names": names,
            "lr": 2.5e-6,
            "initial_lr": 5e-6,
            "weight_decay": 0.0,
            "ns_steps": 5,
            "momentum": 0.95,
            "nesterov": True,
        }
    ]
    matrices._compute_shapes = {
        name: inventory[name].local_shape if inventory[name].expert else inventory[name].shape for name in names
    }
    bound = object.__new__(KimiVLDistMuonContainer)
    bound.model_parts = [model]
    bound.optimizers = [matrices, adamw]
    receipt = optimizer_receipt(bound)
    assert receipt["execution_source"] == "bound_engine"
    assert receipt["frozen_vision"] == 443
    assert receipt["roles"] == {"dense": 162, "expert": 52, "adamw": 110}
    muon_group, adamw_group = receipt["groups"]
    assert muon_group["optimizer_type"] == "DistMuon" and muon_group["type"] == "KimiVLDistMuon"
    assert muon_group["dist_muon_layout"] == "kimi_vl" and muon_group["ns_backend"] == "titaninfra"
    assert muon_group["compile_ns"] is False and muon_group["ns_dtype"] == "bf16"
    assert (muon_group["optimizer_index"], muon_group["group_index"]) == (0, 0)
    assert adamw_group["optimizer_type"] == "AdamW" and "dist_muon_layout" not in adamw_group
    assert muon_group["initial_lr"] == 5e-6 and muon_group["lr"] == 2.5e-6
    assert muon_group["momentum"] == 0.95 and muon_group["ns_steps"] == 5
    assert adamw_group["initial_lr"] == adamw_group["lr"] == 1e-6
    for field, wrong in (
        ("dist_muon_layout", "loop"),
        ("ns_backend", "torchtitan"),
        ("compile_ns", True),
        ("ns_dtype", torch.float32),
    ):
        actual = getattr(matrices, field)
        setattr(matrices, field, wrong)
        with pytest.raises(ValueError, match="kimi_vl layout"):
            optimizer_receipt(bound)
        setattr(matrices, field, actual)
    routed = "layers.1.feed_forward.routed_experts.w13.weight"
    assert matrices._compute_shapes[routed] == (32, 2, 1408, 2048)
    matrices._compute_shapes[routed] = (32, 2, 704, 2048)
    with pytest.raises(ValueError, match="Incomplete Kimi"):
        optimizer_receipt(bound)
    matrices._compute_shapes[routed] = inventory[routed].local_shape
    matrices.param_groups[0]["params"] = params[::-1]
    with pytest.raises(ValueError, match="ownership"):
        optimizer_receipt(bound)
    matrices.param_groups[0]["params"] = params
    model.vision_encoder.projector.requires_grad_(True)
    with pytest.raises(ValueError, match="frozen vision"):
        optimizer_receipt(bound)


def test_kimi_image_grpo_and_grain_bind_same_full_matrix_container():
    from examples.rl.kimi_geometry3k import build_config as adamw_control
    from examples.rl.kimi_geometry3k_dist_muon import build_config
    from titaninfra.config import ResolutionPolicy, RLConfig, StreamConfig, TrainConfig
    from titaninfra.engine._pretrain_helpers import _build_optimizer_config
    from titaninfra.engine.pretrain import _apply_attn_backend, _load_model_spec

    control = adamw_control()
    assert control.train.optimizer.name == "AdamW"
    assert (control.resources.trainer_gpus, control.resources.generator_gpus) == (2, 1)
    candidate = build_config()
    config = RLConfig.model_validate(candidate.model_dump())
    assert config.train.dump_folder != control.train.dump_folder
    assert config.train.optimizer.name == "DistMuon"
    assert config.train.freeze_params == ["vision_encoder"]
    assert config.model.freeze_expert_bias and not config.model.freeze_router
    assert config.generator.image_inputs and not config.algorithm.expert_replay.enabled
    assert config.model.attn_backend == "flex" and config.model.ep_backend == "standard"
    assert (config.model.dp_replicate, config.model.dp_shard, config.model.ep) == (2, 2, 2)
    assert (config.resources.trainer_gpus, config.resources.generator_gpus) == (4, 4)
    assert config.generator.max_tokens == config.rollout.max_response_tokens == 3584
    assert config.train.global_batch_size == 16 and config.evaluation.sample_count == 300
    assert not config.train.last_save_model_only and not config.train.exclude_from_loading

    spec = _load_model_spec(
        *config.model.parse_name(),
        parallelism=config.model.to_torchtitan_parallelism_config(),
        seq_len=config.train.seq_len,
        attn_backend=config.model.attn_backend,
    )
    spec = _apply_attn_backend(spec, config.model.attn_backend)
    assert len(spec.layers) == 27
    assert all(
        isinstance(layer.attention.inner_attention.inner_attention, qk_clip.QKClipFlexInnerAttention.Config)
        for layer in spec.layers
    )
    rl = _build_optimizer_config(config.train, [], config.model, model_spec=spec, stage="rl")
    assert isinstance(rl, KimiVLDistMuonContainer.Config)
    assert (rl.muon_lr, rl.adamw.lr) == (5e-6, 1e-6)
    stream = StreamConfig(
        local="/images",
        data_type="messages",
        family="kimi_vl",
        stream_id="geometry3k",
        pack_strategy="full_sample",
        resolution_policy=ResolutionPolicy(),
        add_bos_eos=False,
    )
    train = TrainConfig(
        data_loading="streaming",
        grain_budget_policy="cumulative",
        grain_end_policy="infinite",
        local_batch_size=1,
        global_batch_size=16,
        steps=2,
        seq_len=config.train.seq_len,
        optimizer=config.train.optimizer,
        max_grad_norm=1.0,
        scheduler=config.train.scheduler,
        freeze_params=["vision_encoder"],
    )
    grain = _build_optimizer_config(train, [], config.model, model_spec=spec, streams=[stream])
    assert grain.full_matrix_optimizer == rl
