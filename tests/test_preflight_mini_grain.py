"""Mini Grain admission depends on the workload in addition to mesh feasibility."""

import pytest

from tests.conftest import make_test_model_config, make_test_train_config
from titaninfra.config import ClusterConfig, preflight
from titaninfra.config._dist_muon import validate_mini_muon_shard, validate_muon_layout
from titaninfra.config._grain import validate_mini_grain


def _model(**overrides):
    return make_test_model_config(
        **(
            dict(
                name="inkling2_loop/Mini",
                attn_mask_type="block_causal",
                ac_mode="full",
                dp_replicate=2,
                dp_shard=-1,
                ep=8,
                freeze_expert_bias=True,
            )
            | overrides
        )
    )


def _train(*, optimizer=None, **overrides):
    return make_test_train_config(
        **(
            dict(
                data_loading="streaming",
                optimizer={"state_dtype": "bf16", **(optimizer or {})},
                chunked_loss=True,
                loss_num_chunks=8,
                seq_len=2048,
                global_batch_size=192,
                steps=20,
                scheduler={"warmup_steps": 5},
                seed=42,
            )
            | overrides
        )
    )


@pytest.mark.parametrize(
    "model_edit,train_edit,field",
    [
        ({}, {"optimizer": {"state_dtype": "fp32"}}, "state_dtype"),
        ({}, {"chunked_loss": False, "loss_num_chunks": 1}, "chunked_loss"),
        ({}, {"optimizer": {"layer_lr_overrides": {"arbitrary": 0.5}}}, "layer_lr_overrides"),
        ({}, {"freeze_params": ["layers.0"]}, "freeze_params"),
        ({}, {"freeze_params": []}, "freeze_params"),
        ({}, {"grain_end_policy": "cycle"}, "grain_end_policy"),
        ({"attn_mask_type": "causal"}, {}, "attn_mask_type"),
        ({"ac_mode": "none"}, {}, "ac_mode"),
        ({"compile": True}, {}, "compile"),
    ],
)
def test_mini_grain_rejects_incompatible_recipe_on_the_same_mesh(model_edit, train_edit, field):
    cluster = ClusterConfig(nodes=2, gpus_per_node=8)
    baseline = preflight(model=_model(), train=_train(), cluster=cluster).require_valid()
    model, train = _model(**model_edit), _train(**train_edit)
    with pytest.raises(ValueError, match=f"unsupported Inkling-2-Mini Grain profile.*{field}"):
        validate_mini_grain(model, train)
    report = preflight(model=model, train=train, cluster=cluster)
    assert report.candidates[0].mesh == baseline.mesh
    assert report.invalid_node_counts == (2,)
    with pytest.raises(ValueError, match=field):
        report.require_valid()


@pytest.mark.parametrize("scratch", [True, False])
def test_mini_grain_keeps_exact_scratch_and_pretrain_auto_budgets(scratch):
    from titaninfra.models.inkling2_loop.training import layer_lr_overrides

    model = _model(freeze_expert_bias=not scratch)
    train = _train(global_batch_size=-1, optimizer={"layer_lr_overrides": layer_lr_overrides("Mini")})
    cluster = ClusterConfig(nodes=2, gpus_per_node=8)
    candidate = preflight(model=model, train=train, cluster=cluster).require_valid()
    assert candidate.inputs.token_target == 16 * train.seq_len
    assert train.global_batch_size == -1


def test_mini_adamw_sft_is_not_restricted_to_the_dist_muon_shape():
    from titaninfra.models.inkling2_loop.training import layer_lr_overrides

    train = _train(
        grain_budget_policy="cumulative",
        grain_end_policy="infinite",
        freeze_params=["vision_encoder"],
        local_batch_size=2,
        seq_len=3072,
        optimizer={"layer_lr_overrides": layer_lr_overrides("Mini", freeze_router=True)},
    )
    model = _model(freeze_router=True)
    validate_mini_grain(model, train)
    with pytest.raises(ValueError, match="freeze_expert_bias"):
        validate_mini_grain(model.model_copy(update={"freeze_expert_bias": False}), train)


def _dist_muon_config(replicas, ep):
    model = _model(dp_replicate=replicas, ep=ep, freeze_router=True)
    train = _train(
        optimizer={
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
        },
        freeze_params=["vision_encoder"],
        grain_budget_policy="cumulative",
        grain_end_policy="infinite",
        deterministic_training=True,
        shuffle=False,
        num_workers=0,
        seq_len=512,
        global_batch_size=8,
    )
    return model, train


@pytest.mark.parametrize("replicas,ep", [(2, 4), (1, 8)])
def test_dist_muon_text_sft_checks_the_update_shape_before_provisioning(replicas, ep):
    model, train = _dist_muon_config(replicas, ep)
    cluster = ClusterConfig(gpus_per_node=8)
    assert preflight(model=model, train=train, cluster=cluster).require_valid().mesh.ep == ep
    invalid = train.model_copy(update={"global_batch_size": 16})
    with pytest.raises(ValueError, match="DistMuon Inkling-2-Mini Grain SFT profile.*global_batch_size"):
        preflight(model=model, train=invalid, cluster=cluster).require_valid()


@pytest.mark.parametrize("replicas,ep", [(2, 4), (1, 8)])
def test_dist_muon_sft_requires_cuda_storage_before_launch_and_during_grain_binding(replicas, ep):
    model, train = _dist_muon_config(replicas, ep)
    cluster = ClusterConfig(gpus_per_node=8)
    baseline = preflight(model=model, train=train, cluster=cluster).require_valid()
    offloaded = model.model_copy(update={"cpu_offload": True})
    with pytest.raises(ValueError, match="cpu_offload=False"):
        validate_muon_layout(train, offloaded)
    with pytest.raises(ValueError, match="cpu_offload=False"):
        preflight(model=offloaded, train=train, cluster=cluster).require_valid()
    with pytest.raises(ValueError, match="cpu_offload=False"):
        validate_mini_muon_shard(offloaded, train, baseline.mesh.dp_shard)


def test_non_grain_and_other_families_do_not_inherit_mini_rules():
    validate_mini_grain(_model(), make_test_train_config(data_loading="full_preload"))
    validate_mini_grain(make_test_model_config(name="qwen3/0.6B"), make_test_train_config(data_loading="streaming"))


@pytest.mark.parametrize("replicas,ep", [(2, 4), (1, 8)])
def test_mini_dist_muon_recovery_checks_layout_even_at_the_same_dp(replicas, ep):
    model, train = _dist_muon_config(replicas, ep)
    cluster = ClusterConfig(gpus_per_node=8)
    layouts = {4: "mini-hsdp2x4-ep4-full-matrix-v1", 8: "mini-fsdp1x8-ep8-full-matrix-v1"}
    header = {"layout": layouts[ep], "compile_ns": False}
    info = {"dp": 8, "schedule": {"mini_dist_muon": header}}
    # Original EP4 headers predate source_mesh, and neither profile relies on
    # the generic Qwen3 MoE schedule's expert_parallel_degree.
    if ep == 8:
        info["source_mesh"] = {"dp_replicate": 1, "dp_shard": 8, "ep": 8}
    options = dict(cluster=cluster, checkpoint={"info": info})
    approved = preflight(model=model, train=train, **options).require_valid()
    assert approved.mesh.dp == 8 and approved.recovery.cursor is None and approved.recovery.pending
    other_replicas, other_ep = (1, 8) if ep == 4 else (2, 4)
    other, _ = _dist_muon_config(other_replicas, other_ep)
    rejected = preflight(model=other, train=train, **options)
    assert rejected.candidates[0].mesh.dp == 8 and rejected.invalid_node_counts == (1,)
    with pytest.raises(ValueError, match="mini_dist_muon.layout"):
        rejected.require_valid()
    with pytest.raises(ValueError, match="requires Mini DistMuon"):
        preflight(model=model, train=_train(), **options).require_valid()
    for key, value in (("compile_ns", True), ("ns_backend", "torchtitan")):
        changed = dict(info, schedule={"mini_dist_muon": header | {key: value}})
        with pytest.raises(ValueError, match=f"dist_muon_{key}"):
            preflight(model=model, train=train, cluster=cluster, checkpoint={"info": changed}).require_valid()
    # Historical complete headers omit the default NS backend.
    native = train.model_copy(update={"optimizer": {"dist_muon_ns_backend": "torchtitan"}})
    complete = dict(info, schedule={"mini_dist_muon": header | {"muon": {"muon_ns_dtype": "bf16"}}})
    with pytest.raises(ValueError, match="dist_muon_ns_backend"):
        preflight(model=model, train=native, cluster=cluster, checkpoint={"info": complete}).require_valid()
    info["source_mesh"] = {"dp_replicate": other_replicas, "dp_shard": 8 // other_replicas, "ep": other_ep}
    with pytest.raises(ValueError, match="mini_dist_muon.layout"):
        preflight(model=model, train=train, **options).require_valid()


@pytest.mark.parametrize("backend", ["titaninfra", "torchtitan"])
def test_mini_dist_muon_matches_serialized_fields_and_rejects_changed_optimizer(backend):
    from titaninfra.config._dist_muon import muon_recipe
    from titaninfra.config._grain_schedule import schedule_recipe

    model, train = _dist_muon_config(1, 8)
    train = train.model_copy(update={"optimizer": {"dist_muon_ns_backend": backend}})
    mesh = {"dp_replicate": 1, "dp_shard": 8, "ep": 8}
    mini = dict(layout="mini-fsdp1x8-ep8-full-matrix-v1", compile_ns=False, muon=muon_recipe(train))
    if backend == "torchtitan":
        mini["ns_backend"] = backend

    def check(schedule, **fields):
        info = {"dp": 8, "schedule": schedule, "source_mesh": mesh} | fields
        return preflight(model=model, train=train, cluster=ClusterConfig(gpus_per_node=8), checkpoint={"info": info})

    assert check({"mini_dist_muon": mini}).require_valid().mesh.dp == 8
    for key, changed in (("muon_ns_steps", 4), ("muon_nesterov", 1)):
        edited = mini | {"muon": mini["muon"] | {key: changed}}
        with pytest.raises(ValueError, match=key):
            check({"mini_dist_muon": edited}).require_valid()
    with pytest.raises(ValueError, match="lacks Mini DistMuon"):
        check(dict(end=20, calibration=0, scheduler={}, recipe=schedule_recipe(train))).require_valid()
    incomplete = check({}).require_valid().recovery
    assert any("mini_dist_muon" in reason for reason in incomplete.pending)
    info = {"dp": 8, "schedule": {"mini_dist_muon": mini}}
    with pytest.raises(ValueError, match="source_mesh"):
        preflight(
            model=model, train=train, cluster=ClusterConfig(gpus_per_node=8), checkpoint={"info": info}
        ).require_valid()
