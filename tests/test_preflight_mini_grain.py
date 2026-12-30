"""Mini Grain admission depends on the workload in addition to mesh feasibility."""

import pytest

from tests.conftest import make_test_model_config, make_test_train_config
from titaninfra.config import ClusterConfig, DSparkConfig, preflight
from titaninfra.config._dist_muon import validate_mini_muon_shard, validate_muon_layout
from titaninfra.config._grain import validate_grain_decoder, validate_mini_grain
from titaninfra.config._inkling2 import MINI_MAX_CONTEXT
from titaninfra.config.mtp import validate_mtp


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
        ({}, {"grain_end_policy": "infinite"}, "grain_end_policy"),
        ({"attn_mask_type": "causal"}, {}, "attn_mask_type"),
        ({"ac_mode": "none"}, {}, "ac_mode"),
        ({"moe_top_k": 4}, {}, "moe_top_k"),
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
        seq_len=512,
        global_batch_size=8,
    )
    return model, train


@pytest.mark.parametrize("replicas,ep", [(2, 4), (1, 8)])
@pytest.mark.parametrize("width", [512, 1024, 2048])
def test_dist_muon_text_sft_checks_the_update_shape_before_provisioning(replicas, ep, width):
    model, train = _dist_muon_config(replicas, ep)
    train = train.model_copy(update={"seq_len": width})
    cluster = ClusterConfig(gpus_per_node=8)
    assert preflight(model=model, train=train, cluster=cluster).require_valid().mesh.ep == ep
    larger = train.model_copy(update={"global_batch_size": 16})
    assert preflight(model=model, train=larger, cluster=cluster).require_valid().inputs.token_target == 16 * width
    assert validate_grain_decoder(model, larger, world_size=8) == "mini"


def test_mini_chunks_belong_to_the_training_config_and_context_to_the_decoder():
    model, train = _dist_muon_config(1, 8)
    with pytest.raises(ValueError, match="loss_num_chunks"):
        train.model_copy(update={"loss_num_chunks": 3})
    invalid = train.model_copy(update={"seq_len": MINI_MAX_CONTEXT + 8})
    with pytest.raises(ValueError, match="seq_len"):
        preflight(model=model, train=invalid, cluster=ClusterConfig(gpus_per_node=8)).require_valid()
    with pytest.raises(ValueError, match="seq_len"):
        validate_grain_decoder(model, invalid, world_size=8)


@pytest.mark.parametrize(
    "packing,width,local,batch,chunks,ep,compile_model,compile_ns",
    [
        ("full_sample", 5120, 3, 48, 5, 4, False, True),
        ("full_sample", 16384, 1, 16, 16, 8, True, False),
        ("no_pack", 6144, 2, 32, 6, 8, False, False),
    ],
)
def test_wide_mini_dist_muon_image_admission_and_binding(
    tmp_path, monkeypatch, packing, width, local, batch, chunks, ep, compile_model, compile_ns
):
    """Exercise admission and native configuration binding without opening a distributed training world."""
    from unittest.mock import Mock

    import pyarrow as pa
    import pyarrow.parquet as pq

    from recipes.inkling2_mini import sft
    from tests.test_inkling2_dist_muon_vlm import _MINI, _image_example
    from titaninfra import OfflineTrainer
    from titaninfra.config import TrainConfig
    from titaninfra.engine import grain, pretrain
    from titaninfra.engine._pretrain_helpers import _build_optimizer_config

    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.delenv("TITANINFRA_PLAN", raising=False)
    path = tmp_path / "vision.parquet"
    pq.write_table(pa.Table.from_pylist([_image_example(i) for i in range(3)]), path)
    stream = sft.streams[0].model_copy(update={"local": str(path), "choose": 3, "pack_strategy": packing})
    model = sft.model.model_copy(update={"dp_replicate": 8 // ep, "dp_shard": ep, "ep": ep, "compile": compile_model})
    fields = sft.train.model_dump(exclude_unset=True, exclude={"steps"})
    fields.update(
        seq_len=width,
        local_batch_size=local,
        global_batch_size=batch,
        loss_num_chunks=chunks,
        grain_end_policy="strict",
        shuffle=packing == "full_sample",
        deterministic_training=False,
        optimizer=sft.train.optimizer.model_copy(update={"dist_muon_compile_ns": compile_ns}),
    )
    train = TrainConfig(**fields)
    candidate = preflight(model=model, train=train, streams=[stream], cluster=sft.cluster).require_valid()
    assert candidate.inputs.token_target == batch * width
    assert (candidate.mesh.dp, candidate.mesh.ep) == (8, ep)

    # Stop after the direct launch has checked the stream and the resolved data mesh.
    runtime = Mock(side_effect=RuntimeError("reached Grain runtime"))
    monkeypatch.setattr(pretrain, "check_grain_runtime", runtime)
    with pytest.raises(RuntimeError, match="reached Grain runtime"):
        OfflineTrainer(model, train, [stream]).run()
    if packing == "no_pack":
        partial_wave = train.model_copy(update={"global_batch_size": batch - 8})
        with pytest.raises(ValueError, match="no_pack requires global_batch_size divisible"):
            preflight(model=model, train=partial_wave, streams=[stream], cluster=sft.cluster).require_valid()
        with pytest.raises(ValueError, match="no_pack requires global_batch_size divisible"):
            OfflineTrainer(model, partial_wave, [stream]).run()
    runtime.assert_called_once()

    spec = pretrain.build_model_spec(model, train)
    loader, _ = grain.loaders([stream], train, model, spec, _MINI)
    optimizer = _build_optimizer_config(train, [], model, spec, streams=[stream], stage="sft")
    assert spec.max_context_length == width
    assert ("inkling2_block_mix" in spec.local_compile.regions) is compile_model
    assert optimizer.full_matrix_optimizer.muon_compile_ns is compile_ns
    assert loader.global_batch_size == batch and loader.num_workers is None
    assert loader.weighted and loader.shuffle is train.shuffle and loader.streams[0].pack_strategy == packing


def test_default_compile_regions_do_not_change_ns_or_allow_compiled_draft_training():
    from recipes.inkling2_mini import sft

    model = sft.model.model_copy(update={"compile": True})
    options = dict(model=model, cluster=sft.cluster, streams=sft.streams)
    assert preflight(train=sft.train, **options).require_valid().mesh.ep == 8
    assert validate_grain_decoder(model, sft.train, world_size=8, streams=sft.streams) == "mini"
    assert sft.train.optimizer.dist_muon_compile_ns is False
    compiled_ns = sft.train.model_copy(update={"optimizer": {"dist_muon_compile_ns": True}})
    with pytest.raises(ValueError, match="EP8.*eager BF16"):
        preflight(train=compiled_ns, **options).require_valid()
    with pytest.raises(ValueError, match="EP8.*eager BF16"):
        validate_grain_decoder(model, compiled_ns, world_size=8, streams=sft.streams)
    draft = DSparkConfig(raw_model_path="/models/draft")
    joint = sft.train.model_copy(update={"speculative": draft})
    with pytest.raises(ValueError, match="model.compile=False"):
        preflight(train=joint, **options).require_valid()
    with pytest.raises(ValueError, match="model.compile=False"):
        validate_mtp(model, joint, draft, streams=sft.streams)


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


def _mini_group_receipts(train, optimizers, steps):
    """Read the native first-step schedule without claiming that an update ran."""
    import math
    import re

    from torchtitan.components.optim import AdamW

    from titaninfra.config.train import resolve_lr_schedule
    from titaninfra.optimizers.resume import LRSchedulersContainer
    from titaninfra.planning.resolution import OptimizerGroupReceipt

    (loop,) = train.optimizer.layer_lr_overrides
    schedule = LRSchedulersContainer.Config(**resolve_lr_schedule(train, main_steps=steps))
    schedulers = schedule.build(optimizers=optimizers, training_steps=steps)
    for index, item in enumerate(schedulers.schedulers):
        (group,) = item.optimizer.param_groups
        # Check the actual names. In the new recipe loop Muon and ordinary AdamW have equal rates.
        (rule,) = {loop if re.match(loop, name) else None for name in group["param_names"]}
        assert group["lr"] == pytest.approx(group["initial_lr"] / 3)
        # TorchTitan's zero-based LR function reaches the peak at updates 3 and 4.
        (factor,) = item.lr_lambdas
        assert factor(2) == factor(3) == 1.0
        assert factor(steps - 1) == pytest.approx(0.1 + 0.45 * (1 + math.cos(math.pi * (steps - 4) / (steps - 3))))
        yield OptimizerGroupReceipt(
            optimizer_type="AdamW" if isinstance(item.optimizer, AdamW) else "DistMuon",
            optimizer_index=index,
            group_index=0,
            rule=rule,
            initial_lr=group["initial_lr"],
            lr=group["lr"],
            scheduler_lr=item.get_last_host_lrs()[0],
        )


@pytest.mark.parametrize(
    "quota,batch,gas,steps,muon_lr",
    [
        pytest.param({"choose": 1392}, 16, 1, 87, 5e-6, id="one-pass"),
        pytest.param({"repeat": 4.0}, 32, 2, 174, 1e-5, id="four-pass"),
    ],
)
def test_mini_image_draft_plan_matches_native_target_owners_and_clipping(
    monkeypatch,
    tmp_path,
    quota,
    batch,
    gas,
    steps,
    muon_lr,
):
    """Compare the finite SFT plan with actual Meta groups and the subsequent image GRPO plan."""
    from types import SimpleNamespace
    from unittest.mock import Mock

    import torch

    from recipes.inkling2_mini import grpo, sft
    from tests.test_inkling2_dist_muon_vlm import _MetaMuon
    from titaninfra import OfflineTrainer
    from titaninfra.config import CheckpointSchedule, TrainConfig
    from titaninfra.config._grain import validate_grain_record_batch
    from titaninfra.engine import pretrain
    from titaninfra.engine._pretrain_helpers import _build_optimizer_config
    from titaninfra.engine.pretrain import build_model_spec
    from titaninfra.engine.vision_optimizer import bind_trainable_clipping
    from titaninfra.optimizers import inkling2_dist_muon_container
    from titaninfra.planning.inputs import place_record_rows
    from titaninfra.planning.resolution import RuntimeReceipt
    from titaninfra.speculative.binding import bind_draft_optimizer

    draft = DSparkConfig(raw_model_path="/models/draft")
    fields = sft.train.model_dump(exclude_unset=True, exclude={"steps"})
    fields.update(grain_end_policy="strict", seq_len=3840, speculative=draft)
    if "repeat" in quota:
        fields.update(
            global_batch_size=batch,
            optimizer=sft.train.optimizer.model_copy(update={"muon_lr": muon_lr}),
            initial_load_model_only=True,
            last_save_model_only=True,
            last_save_in_hf=True,
            export_dtype="bfloat16",
            logging=sft.logging.model_copy(
                update={"checkpoint": CheckpointSchedule(interval=steps + 1, save_first=False, save_last=True)}
            ),
        )
    train = TrainConfig(**fields)
    stream = sft.streams[0].model_copy(update={"pack_strategy": "no_pack", **quota})
    recipe = dict(model=sft.model, train=train, streams=[stream])
    plan = preflight(**recipe, cluster=sft.cluster, analyze_shapes=True)
    candidate = plan.require_valid()
    assert "steps" not in train.model_fields_set and not train.shuffle
    assert divmod(stream.choose or 1392 * stream.repeat, train.global_batch_size) == (steps, 0)
    assert (candidate.mesh.dp, candidate.mesh.ep, candidate.mesh.dp_shard) == (8, 8, 8)
    assert candidate.inputs.token_target == batch * 3840
    assert plan.explain(**recipe).frozen_parameters.status == "pending"

    # Exercise both public entries up to the hardware and asset binding boundary.
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.delenv("TITANINFRA_PLAN", raising=False)
    launch = Mock()
    monkeypatch.setattr(pretrain, "run_train", launch)
    OfflineTrainer(**recipe).run()
    direct = launch.call_args.args[:3]
    assert "_binding" not in launch.call_args.kwargs
    path = tmp_path / "plan.json"
    path.write_text(plan.to_json())
    monkeypatch.setenv("TITANINFRA_PLAN", str(path))
    OfflineTrainer(**recipe).run()
    assert launch.call_args.args[:3] == direct == (sft.model, train, [stream])
    assert launch.call_args.kwargs["_binding"][0] == candidate
    monkeypatch.delenv("TITANINFRA_PLAN")
    validate_grain_record_batch(*direct, dp=candidate.mesh.dp)
    placement = place_record_rows(batch, dp=candidate.mesh.dp, local_batch_size=train.local_batch_size)
    assert all(len(rank) == gas and all(len(wave) == 2 for wave in rank) for rank in placement)
    private = bind_draft_optimizer(draft, train.optimizer)
    assert private == bind_draft_optimizer(draft, train.optimizer, planned=candidate.draft_optimizer)
    assert private.optimizer.muon_lr == private.optimizer.lr == draft.lr == 1e-5
    assert not private.optimizer.layer_lr_overrides

    # TorchTitan snapshots clipping inputs before the vision optimizer freezes the encoder.
    monkeypatch.setattr(inkling2_dist_muon_container, "Inkling2DistMuon", _MetaMuon)
    spec = build_model_spec(sft.model, train)
    with torch.device("meta"):
        target = spec.build()
    optim = SimpleNamespace(parameters=list(target.parameters()))
    config = _build_optimizer_config(train, [], sft.model, spec, streams=[stream], stage="sft")
    optim.optimizers = config.build(model_parts=[target])
    owners = candidate.ownership
    # The plan groups names by shape. Only the live clipping list follows model order.
    live = target._target_ownership
    assert sorted(live.trainable) == sorted(owners.trainable)
    assert sorted(live.frozen) == sorted(owners.frozen)
    assert live.matches == owners.matches
    assert not owners.draft_only and not owners.legacy_zero_lr
    with pytest.raises(ValueError, match="Gradient clipping"):
        owners.verify([target], optim.optimizers, clipping=optim.parameters)
    bind_trainable_clipping(optim, [target])
    owners.verify([target], optim.optimizers, clipping=optim.parameters)
    assert list(map(id, optim.parameters)) == [id(p) for p in target.parameters() if p.requires_grad]
    assert set(owners.frozen) == {f"vision_encoder.{name}" for name, _ in target.vision_encoder.named_parameters()}
    matrices = {name for layout in candidate.shapes.layouts if layout.muon_matrix_shape for name in layout.names}
    assert matrices == {
        name for leaf in optim.optimizers if isinstance(leaf, _MetaMuon) for name in leaf.param_groups[0]["param_names"]
    }
    receipt = RuntimeReceipt(
        rank=0,
        update_step=1,  # LR binding immediately before the first step. No actual_step_lr was observed.
        optimizer_groups=tuple(_mini_group_receipts(train, optim.optimizers, steps)),
        trainable_parameters=sum(p.numel() for p in optim.parameters),
        frozen_parameters=sum(p.numel() for p in target.vision_encoder.parameters()),
    )
    report = plan.explain(**recipe, observed=receipt)
    assert report.trainable_parameters.status == report.frozen_parameters.status == "verified"
    assert len(report.learning_rates) == 4
    assert all(
        rate.initial_lr.status == "verified" and rate.step_lr.status == "pending" for rate in report.learning_rates
    )
    assert {(r.optimizer_type, r.multiplier): r.initial_lr.resolved for r in report.learning_rates} == {
        ("DistMuon", 1.0): muon_lr,
        ("DistMuon", 0.5): muon_lr / 2,
        ("AdamW", 1.0): 5e-6,
        ("AdamW", 0.5): 2.5e-6,
    }
    assert report.draft_optimizer.independent_state.status == "pending"
    assert report.draft_optimizer.muon_lr.resolved == report.draft_optimizer.lr.resolved == draft.lr

    ids = [f"geometry3k:train:{i}" for i in range(4)]
    base = grpo.geometry3k_config(path="/training", train_ids=ids, output=str(tmp_path))
    rl = base.model_copy(update={"speculative": draft})
    policy = preflight(rl=rl, cluster=grpo.cluster, analyze_shapes=True).require_valid()
    assert policy.ownership == owners
    assert policy.draft_optimizer.name == candidate.draft_optimizer.name == "DistMuon"
    assert rl.generator.speculative is None and rl.algorithm.expert_replay.num_route_layers == 48
