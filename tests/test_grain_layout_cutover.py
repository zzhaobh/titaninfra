"""Exercise offline recipes across preflight, native parameter groups and Grain EP headers."""

import runpy
from types import SimpleNamespace as NS

import pytest
import torch

from tests.conftest import make_test_model_config, make_test_train_config
from tests.test_kimi_vl_tutorial import SCRIPTS
from titaninfra.checkpointing import grain
from titaninfra.config import ClusterConfig, LoRAConfig, ResolutionPolicy, StreamConfig, preflight
from titaninfra.config._grain import validate_grain_decoder
from titaninfra.config.data import resolve_mix_unit, validate_scheduling_combination
from titaninfra.engine._pretrain_helpers import (
    _adamw_shared_kwargs,
    _build_optimizer_config,
    _layer_lr_adamw_groups,
)
from titaninfra.engine.pretrain import _infer_stage, build_model_spec
from titaninfra.planning.recovery import _source_dp


def _tutorial(stage):
    scope = runpy.run_path(str(SCRIPTS / f"train_{stage}.py"))
    return scope["model"], scope["train"], scope["streams"]


def _bind_adamw(model, train, streams, spec, decoder):
    overrides = _layer_lr_adamw_groups(train, _adamw_shared_kwargs(train))
    config = _build_optimizer_config(train, overrides, model, spec, streams=streams)
    return config.build(model_parts=[decoder])


@pytest.mark.parametrize(
    "stage,budget,target,peak",
    [
        ("pretrain", "exact", 4 * 16384, 3e-4),
        ("cpt", "cumulative", 8 * 4096, 3e-4),
        ("sft", "cumulative", 4 * 8192, 1e-5),
    ],
)
def test_kimi_grain_plan_and_native_adamw_parameter_owners(stage, budget, target, peak):
    model, train, streams = _tutorial(stage)
    assert train.uses_grain and _infer_stage(streams) == stage
    validate_scheduling_combination(streams, train)
    if stage != "sft":
        assert resolve_mix_unit(streams, train.mix_unit) == "input_tokens"
    candidate = preflight(model=model, train=train, cluster=ClusterConfig(gpus_per_node=4)).require_valid()
    mesh, inputs = candidate.mesh, candidate.inputs
    assert (mesh.world_size, mesh.dp, mesh.ep, mesh.edp_shard) == (4, 4, 4, 1)
    assert mesh.groups("ep") == mesh.groups("dp") == ((0, 1, 2, 3),)
    assert (inputs.kind, inputs.budget_policy, inputs.token_target) == ("grain", budget, target)
    assert inputs.tokens_per_microbatch_per_dp_rank == train.seq_len
    assert inputs.gradient_accumulation_steps is None
    validate_grain_decoder(model, train, world_size=mesh.world_size)

    spec = build_model_spec(model, train)
    with torch.device("meta"):
        decoder = spec.build()
    native = _bind_adamw(model, train, streams, spec, decoder)
    parameters = dict(decoder.named_parameters())
    experts = parameters["layers.1.feed_forward.routed_experts.w13.weight"]
    assert experts.shape[0] == 64 and experts.shape[0] // mesh.ep == 16
    assert all(p.is_meta and p.requires_grad for p in parameters.values())
    assert any(n.startswith("vision_encoder.") for n in parameters)
    rates = {}
    for leaf in native.optimizers:
        assert isinstance(leaf, torch.optim.AdamW)
        for group in leaf.param_groups:
            for name, p in zip(group["param_names"], group["params"], strict=True):
                assert parameters[name] is p and name not in rates
                rates[name] = group["lr"]
    assert rates.keys() == parameters.keys()
    for name, rate in rates.items():
        expected = peak
        if stage == "sft":
            if name.startswith("layers.") and int(name.split(".")[1]) < 4:
                expected = 5e-6
            elif name == "tok_embeddings.weight":
                expected = 1e-6
        assert rate == pytest.approx(expected, rel=1e-12, abs=0), name
    schedule = {"recipe": grain._schedule_recipe(train), **grain._layer_schedule(spec, train)}
    assert schedule.get("layer_lr_overrides", []) == [
        [pattern, factor] for pattern, factor in (train.optimizer.layer_lr_overrides or {}).items()
    ]
    _, owners = grain.contract(decoder, native.optimizers, 0, schedule)
    assert owners.keys() == rates.keys()


def test_kimi_grain_lora_optimizer_and_checkpoint_have_the_same_owners():
    from titaninfra.lora import audit_lora_parameters

    model = make_test_model_config(
        name="kimi_k2_7/Kimi-VL-A3B", attn_mask_type="block_causal", param_dtype="bf16", ac_mode="full",
        lora=LoRAConfig(rank=8, target_modules=["wo", "w13", "w2"], trainable_modules=["vision_encoder"]),
    )
    train = make_test_train_config(
        seq_len=2048, steps=3, global_batch_size=2, scheduler={"warmup_steps": 1},
        initial_load_path="/base", initial_load_model_only=True,
    )
    streams = [StreamConfig(local="messages", family="kimi_vl", data_type="messages")]
    validate_grain_decoder(model, train, world_size=2)
    spec = build_model_spec(model, train)
    with torch.device("meta"):
        decoder = spec.build()
    native = _bind_adamw(model, train, streams, spec, decoder)
    report = audit_lora_parameters(decoder, model.lora, optimizers=native.optimizers)
    binding = dict(
        sha256="1" * 64, base_sha256="2" * 64,
        trainable_paths=tuple(sorted(report["trainable_paths"])),
        buffer_paths=tuple(sorted(key for key in decoder.state_dict() if key.endswith(".expert_bias_E"))),
    )
    schedule = dict(lora=binding, recipe=grain._schedule_recipe(train))
    layout, owners = grain.contract(decoder, native.optimizers, 0, schedule)
    assert len(binding["buffer_paths"]) == 26
    assert len(owners) == 266 + 443
    assert sum(key.startswith("vision_encoder.") for key in owners) == 443
    assert sum(key.endswith((".lora_a.weight", ".lora_b.weight")) for key in owners) == 266
    assert set(owners) == set(binding["trainable_paths"])
    assert all(optimizer.state == {} for optimizer in native.optimizers)

    # A frozen base tensor in the saved adapter manifest must fail before restore.
    frozen = next(key for key, (owner, _, _) in layout.items() if owner and owner not in owners)
    corrupt = dict(binding, trainable_paths=tuple(sorted([*owners, frozen])))
    with pytest.raises(ValueError, match="inconsistent Grain"):
        grain.contract(decoder, native.optimizers, 0, dict(schedule, lora=corrupt))


def test_kimi_sft_native_adamw_updates_scaled_blocks_embeddings_and_vision():
    # Only the optimizer is under test here. Run one CPU step on the small
    # native decoder with the tutorial's rates, without simulating EP collectives.
    model, train, streams = _tutorial("sft")
    model = model.model_copy(update={"name": "kimi_k2_7/debugmodel", "dp_shard": 1, "ep": 1})
    train = train.model_copy(update={"optimizer": train.optimizer.model_copy(update={"implementation": "for-loop"})})
    spec = build_model_spec(model, train)
    decoder = spec.build()
    native = _bind_adamw(model, train, streams, spec, decoder)
    parameters = dict(decoder.named_parameters())
    vision = min(decoder.vision_encoder.parameters(), key=torch.Tensor.numel)
    selected = (
        (parameters["layers.1.feed_forward.router.gate.weight"], 5e-6),
        (parameters["layers.4.feed_forward.router.gate.weight"], 1e-5),
        (parameters["tok_embeddings.weight"], 1e-6),
        (vision, 1e-5),
    )
    with torch.no_grad():
        for parameter, _ in selected:
            parameter.zero_()
    sum(parameter.sum() for parameter, _ in selected).backward()
    native.step()
    for parameter, lr in selected:
        expected = torch.full_like(parameter, -lr / (1 + train.optimizer.eps))
        torch.testing.assert_close(parameter, expected, rtol=1e-5, atol=0)


@pytest.mark.parametrize("ep", [2, 4])
def test_kimi_grain_header_binds_ep_without_enabling_fixed_row_accounting(ep):
    model, train, _ = _tutorial("cpt")
    model = model.model_copy(update={"dp_shard": ep, "ep": ep})
    candidate = preflight(model=model, train=train, cluster=ClusterConfig(gpus_per_node=ep)).require_valid()
    assert (candidate.mesh.dp, candidate.mesh.ep, candidate.mesh.edp_shard) == (ep, ep, 1)
    assert candidate.inputs.token_target == 8 * 4096
    parallelism = model.to_torchtitan_parallelism_config()
    trainer = NS(config=NS(parallelism=parallelism))
    loader = NS(dp_size=ep, cfg=NS(moe=False))
    source = grain._source_mesh(trainer, loader)
    fields = grain._expert_schedule(trainer, loader, model)
    assert fields == {"expert_parallel_degree": ep}
    assert not loader.cfg.moe
    base = dict(end=train.steps, calibration=0, scheduler={}, recipe=grain._schedule_recipe(train))
    info = dict(dp=ep, source_mesh=source, schedule=base | fields)
    assert grain._validate_source_mesh(info) == {"dp_shard": ep, "dp_replicate": 1, "ep": ep}
    assert _source_dp(info, model, train, ep, []) == ep
    wrong_ep = 4 if ep == 2 else 2
    with pytest.raises(ValueError):
        grain._expert_schedule(trainer, loader, model.model_copy(update={"ep": wrong_ep, "dp_shard": wrong_ep}))
    for invalid in (base, base | {"expert_parallel_degree": wrong_ep}):
        with pytest.raises(ValueError, match="expert_parallel_degree"):
            _source_dp(info | {"schedule": invalid}, model, train, ep, [])


def test_kimi_dist_muon_keeps_its_original_explicit_ep_header():
    from tests.test_kimi_vl_grain_recipe import RECIPE

    scope = runpy.run_path(str(RECIPE))
    model, train = scope["model"], scope["train"]
    trainer = NS(
        config=NS(parallelism=model.to_torchtitan_parallelism_config()),
        engine=NS(optim=NS(optimizers=NS(dist_muon_layout="kimi_vl"))),
    )
    loader = NS(dp_size=4, cfg=NS(moe=False))
    old = grain._dist_muon_schedule(trainer, loader, train, model_config=model)
    assert old["expert_parallel_degree"] == 2
    assert old | grain._expert_schedule(trainer, loader, model) == old
    assert "frozen_vision" not in grain._layer_schedule(build_model_spec(model, train), train)
    source = grain._source_mesh(trainer, loader)
    info = dict(dp=4, source_mesh=source, schedule=old)
    assert grain._validate_source_mesh(info) == source
    assert _source_dp(info, model, train, 4, []) == 4
    incomplete = info | {"schedule": {"kimi_vl_dist_muon": old["kimi_vl_dist_muon"]}}
    with pytest.raises(ValueError, match="inconsistent Grain FULL"):
        grain._validate_source_mesh(incomplete)
    with pytest.raises(ValueError, match="expert_parallel_degree"):
        _source_dp(incomplete, model, train, 4, [])


def test_kimi_adamw_frozen_vision_is_independent_of_image_activity():
    model, train, streams = _tutorial("cpt")
    train = train.model_copy(update={"freeze_params": ["vision_encoder"]})
    streams = [streams[0], streams[1].model_copy(update={"resolution_policy": ResolutionPolicy()})]
    validate_scheduling_combination(streams, train)
    validate_grain_decoder(model, train, world_size=4)
    spec = build_model_spec(model, train)
    with torch.device("meta"):
        decoder = spec.build()
    native = _bind_adamw(model, train, streams, spec, decoder)
    schedule = {"recipe": grain._schedule_recipe(train), **grain._layer_schedule(spec, train)}
    assert schedule["frozen_vision"] == {"backbone": "vision_encoder", "connector": "vision_encoder.projector"}
    assert not hasattr(decoder, "vision_parameter_layout")
    parameters = dict(decoder.named_parameters())
    vision = {n for n in parameters if n.startswith("vision_encoder.")}
    projector = {n for n in vision if n.startswith("vision_encoder.projector.")}
    assert projector and projector < vision
    assert {n for n, p in parameters.items() if not p.requires_grad} == vision
    for images in (True, False):
        inactive = grain._text_encoders(decoder, NS(mm=images), schedule)
        assert inactive == (set() if images else vision)
        _, owners = grain.contract(decoder, native.optimizers, 0, schedule, inactive)
        assert owners.keys() == parameters.keys() - vision
        for wrong in (vision - projector, vision | {"tok_embeddings.weight"}):
            with pytest.raises(ValueError, match="inconsistent Grain"):
                grain._check_frozen(parameters, wrong, inactive, schedule)
    controls = train.model_copy(update={"freeze_params": None, "vision_training": {"backbone": {"freeze": True}}})
    with pytest.raises(ValueError, match="vision_training"):
        validate_grain_decoder(model, controls, world_size=4)


def test_dense_ep1_keeps_its_original_schedule():
    model = make_test_model_config(name="qwen3/8B")
    trainer = NS(config=NS(parallelism=model.to_torchtitan_parallelism_config()))
    loader = NS(cfg=NS(moe=False))
    assert grain._expert_schedule(trainer, loader, model) == {}


def test_legacy_loop_and_unpaired_ep_headers_remain_distinct():
    from tests.test_preflight_mini_grain import _model

    model = _model()
    trainer = NS(config=NS(parallelism=model.to_torchtitan_parallelism_config()))
    loader = NS(cfg=NS(moe=False))
    assert grain._expert_schedule(trainer, loader, model) == {}
    assert grain._expert_schedule(trainer, loader, None) == {}
    loader.cfg.moe = True
    assert grain._expert_schedule(trainer, loader, None) == {"expert_parallel_degree": 8}


def test_k3_named_matrices_cannot_silently_use_the_v4_hybrid_adapter():
    model = make_test_model_config(name="kimi_k3/debugmodel", attn_mask_type="block_causal")
    train = make_test_train_config(
        grain_end_policy="infinite",
        global_batch_size=2,
        optimizer={"name": "DistMuon", "muon_min_ndim_size": 1},
        steps=3,
        scheduler={"warmup_steps": 0},
    )
    plan = preflight(model=model, train=train, cluster=ClusterConfig(gpus_per_node=2))
    with pytest.raises(ValueError, match="released V4 decoder"):
        plan.require_valid()


@pytest.mark.parametrize("parallel", [{"tp": 2}, {"cp": 2}, {"pp": 2, "num_pp_microbatches": 2}])
def test_kimi_grain_admission_rejects_unqualified_sharding_even_on_a_fitting_mesh(parallel):
    model, train, _ = _tutorial("pretrain")
    model = model.model_copy(update=parallel)
    report = preflight(model=model, train=train, cluster=ClusterConfig(gpus_per_node=8))
    assert report.candidates[0].mesh.dp == 4
    reason = r"TP=PP=CP=1|requires model\.tp=1 and model\.pp=1 outside dense AdamW"
    with pytest.raises(ValueError, match=reason):
        report.require_valid()
    with pytest.raises(ValueError, match=reason):
        validate_grain_decoder(model, train, world_size=8)
