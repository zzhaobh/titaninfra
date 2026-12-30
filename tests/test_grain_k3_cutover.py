"""Named MLA/KDA matrices keep their FlexShard layout across the loader cutover."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.tensor import distribute_tensor
from torchtitan.distributed.fsdp import resolve_fsdp_mesh
from torchtitan.distributed.parallelism_context import ParallelismContext

from tests.conftest import make_test_model_config, make_test_train_config
from tests.test_dist_muon_config import _legacy_k3_manifest
from tests.test_dist_muon_partition_recovery import _distribute, _gradient, _k3, _snapshot
from tests.test_dist_muon_resolution import _THRESHOLD
from titaninfra.checkpointing import grain
from titaninfra.checkpointing.execution import execution_reader
from titaninfra.config import ClusterConfig, StreamConfig, TrainConfig, preflight
from titaninfra.config._dist_muon import resolve_dist_muon, saved_matrix_layout
from titaninfra.config._grain import validate_dist_muon_stream, validate_grain_decoder
from titaninfra.config._optimizer_manifest import MLA_KDA_DIST_MUON_KEY, matrix_dist_muon_recipe
from titaninfra.config.train import resolve_lr_schedule
from titaninfra.engine._pretrain_helpers import _build_optimizer_config
from titaninfra.engine.pretrain import build_model_spec
from titaninfra.optimizers._dist_muon_state import MatrixCheckpoint
from titaninfra.optimizers.resume import LRSchedulersContainer


def _model(ep=1):
    return make_test_model_config(
        name="kimi_k3/debugmodel", dp_shard=2, ep=ep, attn_backend="varlen", attn_mask_type="block_causal"
    )


def _train(backend="titaninfra", *, loading="streaming", **opts):
    return make_test_train_config(
        data_loading=loading,
        optimizer={"name": "DistMuon", "dist_muon_ns_backend": backend, **opts},
        scheduler={"warmup_steps": 0},
        steps=4,
        global_batch_size=2,
        seq_len=128,
    )


def _text(path):
    return StreamConfig(
        local=str(path), family="kimi_k3", tokenizer_name="kimi_k3", add_bos_eos=True, pack_strategy="hard_truncate"
    )


@pytest.mark.parametrize(("ep", "backend"), [(1, "titaninfra"), (2, "torchtitan")])
def test_grain_builds_the_same_mla_kda_expert_and_adamw_groups(tmp_path, ep, backend):
    model, train = _model(ep), _train(backend)
    stream = _text(tmp_path / "text.jsonl")
    plan = preflight(model=model, train=train, cluster=ClusterConfig(gpus_per_node=2)).require_valid()
    assert (plan.inputs.kind, plan.inputs.token_target) == ("grain", 256)
    assert (plan.mesh.dp, plan.mesh.ep, plan.mesh.edp_shard) == (2, ep, 2 // ep)
    assert validate_grain_decoder(model, train, world_size=2) == "mla_kda"
    validate_dist_muon_stream(model, train, stream)
    spec = build_model_spec(model, train)
    original = _build_optimizer_config(_train(backend, loading="full_preload"), [], model, spec)
    current = _build_optimizer_config(train, [], model, spec, streams=[stream])
    assert not original.grain_mla_kda and current.grain_mla_kda
    old, old_adam = original.optimizers
    matrix, adam = current.optimizers
    assert matrix.compute_sharding_by_fqn == old.compute_sharding_by_fqn
    assert matrix.bucket_configs == old.bucket_configs and len(matrix.bucket_configs) == 17
    assert (matrix.pattern, matrix.lr, matrix.adjust_lr_fn) == (old.pattern, old.lr, old.adjust_lr_fn)
    assert (matrix.ns_backend, matrix.compile_ns, matrix.max_nccl_ctas_for_comms) == (backend, False, 8)
    assert (adam.pattern, adam.lr, adam.weight_decay) == (old_adam.pattern, old_adam.lr, old_adam.weight_decay)
    with torch.device("meta"):
        decoder = spec.build()
    claimed = set()
    names = matrix.parameter_group(decoder, claimed)["param_names"]
    assert len(names) == 228 and set(names) == claimed == matrix.compute_sharding_by_fqn.keys()
    assert sum(".routed_experts." in name for name in names) == 32
    assert any(name.endswith(".router.gate.weight") for name in names)
    assert {"layers.0.attention.q_proj.weight", "layers.3.attention.wkv_a.weight"} <= claimed


@pytest.mark.parametrize("backend", ["titaninfra", "torchtitan"])
def test_grain_named_manifest_requires_an_explicit_saved_backend(backend):
    model, train = _model(), _train(backend)
    raw = train.model_dump(mode="json", exclude_defaults=True)
    assert raw["optimizer"]["dist_muon_ns_backend"] == backend
    assert "muon_min_ndim_size" not in raw["optimizer"]
    restored = TrainConfig.from_manifest(raw)
    decision = resolve_dist_muon(restored, model, saved_matrix_layout="mla_kda")
    assert decision == resolve_dist_muon(train, model)
    recipe = matrix_dist_muon_recipe(restored, decision, model)
    assert recipe["adjust_lr_fn"] == "match_rms_adamw"
    assert "muon_min_ndim_size" not in recipe["muon"]
    assert recipe["muon"]["muon_include_router"] and not recipe["muon"]["muon_gather_mode"]
    assert saved_matrix_layout({"schedule": {"matrix_dist_muon": recipe}}) == "mla_kda"
    del raw["optimizer"]["dist_muon_ns_backend"]
    with pytest.raises(ValueError, match="named-matrix backend"):
        TrainConfig.from_manifest(raw)
    original = TrainConfig.from_manifest(_legacy_k3_manifest())
    assert not original.uses_grain and resolve_dist_muon(original, model).ns_backend == "torchtitan"
    with pytest.raises(ValueError, match="incompatible"):
        resolve_dist_muon(original, model, saved_matrix_layout="mla_kda")
    with pytest.raises(ValueError, match="full_preload"):
        TrainConfig.from_manifest(_legacy_k3_manifest() | {"data_backend": "grain"})


def test_grain_named_selection_cannot_fall_back_to_a_threshold_or_a_different_decoder(tmp_path):
    train, model = _train(), _model()
    with pytest.raises(ValueError, match="named matrices"):
        resolve_dist_muon(_train(**_THRESHOLD), model)
    with pytest.raises(ValueError, match="explicit full-matrix settings"):
        resolve_dist_muon(train, make_test_model_config(name="qwen3/debugmodel"))
    with pytest.raises(ValueError, match="incompatible"):
        resolve_dist_muon(train, model, saved_matrix_layout="qkv")
    with pytest.raises(ValueError, match="eager BF16"):
        resolve_dist_muon(_train(dist_muon_compile_ns=True), model)
    # An infinite input must not change the selected model's matrix ownership or backend.
    looping = train.model_copy(update={"grain_end_policy": "infinite"})
    assert resolve_dist_muon(looping, model) == resolve_dist_muon(train, model)
    with pytest.raises(ValueError, match="dp_shard"):
        resolve_dist_muon(train, _model(ep=2), dp_shard=3)
    for axis in ("cp", "tp", "pp"):
        with pytest.raises(ValueError):
            resolve_dist_muon(train, model.model_copy(update={axis: 2}))
    with pytest.raises(ValueError, match="block-causal"):
        validate_grain_decoder(model.model_copy(update={"attn_mask_type": "causal"}), train)
    text = _text(tmp_path / "text.jsonl")
    for change in ({"add_bos_eos": False}, {"tokenizer_name": "qwen3"}, {"choose": 1}):
        with pytest.raises(ValueError):
            validate_dist_muon_stream(model, train, text.model_copy(update=change))


def _bind(model, train, container, selection=None):
    trainer = NS(
        config=NS(parallelism=model.to_torchtitan_parallelism_config()),
        engine=NS(optim=NS(optimizers=container)),
    )
    loader = NS(dp_size=2)
    fields = grain._dist_muon_schedule(trainer, loader, train, model_config=model, selection=selection)
    return dict(
        dp=2,
        source_mesh=grain._source_mesh(trainer, loader),
        schedule=fields | {"recipe": grain._schedule_recipe(train)},
    )


@pytest.mark.parametrize("ep", [1, 2])
def test_grain_schedule_checks_the_source_mesh_and_live_owner_before_load(ep):
    model, train = _model(ep), _train()
    container = NS(dist_muon_layout="mla_kda", _checkpoint_key=MLA_KDA_DIST_MUON_KEY, _checkpoint_digest="a" * 64)
    with pytest.raises(ValueError, match="Grain matrix DistMuon requires a paired model and a matching bound layout"):
        _bind(model, train, NS(dist_muon_layout=None))
    saved = _bind(model, train, container)
    choice = NS(info=saved, optimizer_digest="a" * 64)
    assert _bind(model, train, container, choice) == saved
    with pytest.raises(ValueError, match="source_mesh"):
        _bind(_model(3 - ep), train, container, choice)
    with pytest.raises(ValueError, match="optimizer settings"):
        _bind(model, _train("torchtitan"), container, choice)
    with pytest.raises(ValueError, match="groups"):
        _bind(model, train, container, NS(info=saved, optimizer_digest="b" * 64))
    recipe = saved["schedule"]["matrix_dist_muon"]
    for edit in (
        {"adjust_lr_fn": None},
        {"compile_ns": True},
        {"muon": recipe["muon"] | {"muon_min_ndim_size": 4096}},
        {"muon": recipe["muon"] | {"muon_include_router": False}},
    ):
        bad = saved["schedule"] | {"matrix_dist_muon": recipe | edit}
        with pytest.raises(ValueError):
            grain._validate_source_mesh(saved | {"schedule": bad})


def _partition(root, train, context, mesh, restart):
    # Reuse the real split KDA and MLA attention modules and their original
    # bucket order. Gloo needs CPU NS and cannot cap NCCL communications.
    model, narrow, probes = _k3(cuda=False)
    config = _model()
    builder = _build_optimizer_config(
        train,
        [],
        config,
        build_model_spec(config, train),
        streams=[_text(root / "text.jsonl")] if train.uses_grain else None,
    )
    native, adam = builder.optimizers
    subset = narrow.optimizers[0]
    matrix = replace(
        native,
        ns_device=None,
        compute_sharding_by_fqn=subset.compute_sharding_by_fqn,
        bucket_configs=subset.bucket_configs,
    )
    builder = replace(builder, optimizers=[matrix, adam])
    _distribute(model, mesh, probes, restart)
    owner = builder.build(model_parts=[model], parallelism_context=context)
    return model, config, probes, builder, owner


def _exercise(root, backend, context, mesh, *, restart):
    train = _train(backend, implementation="for-loop", max_nccl_ctas_for_comms=0, muon_ns_steps=2)
    model, config, probes, builder, owner = _partition(root, train, context, mesh, restart)
    legacy = MatrixCheckpoint.capture(builder.optimizers, owner.optimizers, context)
    assert legacy.tag == f"dist_muon_mla_kda_{backend}_{owner._checkpoint_digest}"
    assert owner.dist_muon_execution_tag is None
    assert (legacy.marker is None) == (backend == "torchtitan")
    scheduler = LRSchedulersContainer.Config(**resolve_lr_schedule(train, main_steps=train.steps)).build(
        optimizers=owner, training_steps=train.steps
    )
    info = _bind(config, train, owner)
    checkpoint = {
        "model": model,
        "optimizer": owner,
        "lr_scheduler": scheduler,
        "grain": {"snapshot": json.dumps(info)},
    }
    path = root / backend
    if restart:
        reader = execution_reader(path, "", optimizer=owner)
        with pytest.raises(ValueError, match="cannot mix"):
            execution_reader(path, legacy.tag).read_metadata()
        with pytest.raises(ValueError, match="bound Grain matrix"):
            execution_reader(path, "").read_metadata()
        dcp.load(checkpoint, storage_reader=reader)
        assert json.loads(checkpoint["grain"]["snapshot"]) == info
    witnesses = []
    for step in (1, 2):
        if not restart or step == 2:
            owner.zero_grad(set_to_none=True)
            for name, param in model.named_parameters():
                param.grad = distribute_tensor(_gradient(name, param.shape, step), mesh, list(param.placements))
            owner.step()
            scheduler.step()
        flat = owner.state_dict()
        assert grain._flex_digest(flat, info["schedule"]) == owner._checkpoint_digest
        assert not any(k.endswith(".dist_muon_recipe_sha256") for k in flat)
        _, groups = grain.contract(model, owner.optimizers, step, info["schedule"])
        assert all(groups[name][0] == "DistMuon" for name in probes)
        trainer = NS(
            engine=NS(model_parts=[model], num_completed_steps=step, optim=NS(lr_schedulers=scheduler)),
            dataloader=NS(mm=False),
        )
        phase = grain.phase(trainer, info["schedule"])
        assert phase["lr"].keys() == groups.keys()
        assert all(phase["lr"][name] == phase["metrics"][f"lr/{kind}"] for name, (kind, _) in groups.items())
        witnesses.append((_snapshot(model, flat), phase))
        if step == 1 and not restart:
            dcp.save(checkpoint, checkpoint_id=path)
            old_flat = flat.copy()
            del old_flat[MLA_KDA_DIST_MUON_KEY]
            if legacy.marker:
                old_flat[legacy.marker] = legacy.tag
            for bad in (old_flat, flat | {MLA_KDA_DIST_MUON_KEY: "0" * 64}):
                with pytest.raises(ValueError, match="same DistMuon"):
                    owner.load_state_dict(bad)
            old = replace(builder, grain_mla_kda=False).build(model_parts=[model], parallelism_context=context)
            with pytest.raises(ValueError, match="preload"):
                old.load_state_dict(flat)
    assert witnesses[0][1]["next_lr"] == witnesses[1][1]["lr"] != witnesses[0][1]["lr"]
    return witnesses


def _legacy_bf16(root, backend, context, mesh, *, restart):
    """Check storage and reload only. Gloo does not qualify the mixed-dtype fused kernel."""
    train = _train(backend, loading="full_preload", state_dtype="bf16", max_nccl_ctas_for_comms=0, muon_ns_steps=2)
    model, config, _, builder, owner = _partition(root, train, context, mesh, restart)
    with pytest.raises(ValueError, match="FP32 master weights and state"):
        resolve_dist_muon(_train(backend, state_dtype="bf16"), config)
    assert not builder.grain_mla_kda and builder.optimizers[1].moment_dtype == "bfloat16"
    _, adam = owner.optimizers
    (group,) = adam.param_groups
    assert group["fused"] is True and group["params"]

    # TorchTitan's first pre-hook creates the real DTensor slots. Stop before
    # the fused device kernel and give the two moments distinct test payloads.
    class SlotsReady(Exception):
        pass

    def stop_before_kernel(*_):
        raise SlotsReady

    for p in group["params"]:
        p.grad = torch.zeros_like(p)
    with adam.register_step_pre_hook(stop_before_kernel), pytest.raises(SlotsReady):
        adam.step()
    adam.zero_grad(set_to_none=True)
    for p in group["params"]:
        assert p.dtype == torch.float32
        for value, field in enumerate(("exp_avg", "exp_avg_sq"), start=1):
            slot = adam.state[p][field]
            assert slot.dtype == torch.bfloat16 and slot.placements == p.placements
            slot.to_local().fill_(-1 if restart else value)
    tag = owner.dist_muon_execution_tag
    assert tag and tag.startswith(f"dist_muon_mla_kda_{backend}_")
    path = root / backend
    checkpoint = {"model": model, "optimizer": owner, "train_state": {f"titaninfra_execution_{tag}": True}}
    if restart:
        dcp.load(checkpoint, storage_reader=execution_reader(path, tag, optimizer=owner))
    else:
        dcp.save(checkpoint, checkpoint_id=path)
    flat = owner.state_dict()
    assert MLA_KDA_DIST_MUON_KEY not in flat
    for name in group["param_names"]:
        assert flat[f"state.{name}.step"].item() == 0
        for value, field in enumerate(("exp_avg", "exp_avg_sq"), start=1):
            slot = flat[f"state.{name}.{field}"]
            assert slot.dtype == torch.bfloat16 and (slot.to_local() == value).all()
    for field in ("exp_avg", "exp_avg_sq"):
        key = f"state.{group['param_names'][0]}.{field}"
        with pytest.raises(ValueError, match=f"Invalid AdamW {field}"):
            owner.load_state_dict(flat | {key: flat[key].float()})
    return _snapshot(model, flat)


def _worker(rank, root, exercise):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=(root / "init").as_uri(), rank=rank, world_size=2)
    try:
        context = ParallelismContext(
            dp_replicate=1, dp_shard=2, cp=1, tp=1, pp=1, ep=1, world_size=2, enable_sequence_parallel=False
        )
        with patch("torchtitan.distributed.parallelism_context.device_type", "cpu"):
            context.build_mesh()
            mesh, _ = resolve_fsdp_mesh(context)
        for backend in ("titaninfra", "torchtitan"):
            expected = exercise(root, backend, context, mesh, restart=False)
            assert exercise(root, backend, context, mesh, restart=True) == expected
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires two CPU Gloo ranks")
def test_named_grain_owner_restores_split_heads_moments_schedule_and_next_step(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    torch.multiprocessing.spawn(_worker, args=(tmp_path, _exercise), nprocs=2)


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires two CPU Gloo ranks")
def test_preload_bf16_auxiliary_dcp_roundtrip_and_precision_rejection(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    torch.multiprocessing.spawn(_worker, args=(tmp_path, _legacy_bf16), nprocs=2)
