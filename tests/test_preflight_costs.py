"""Offline cost accounting. Synthetic observations here are not benchmark results."""

import json
from dataclasses import FrozenInstanceError, asdict, replace
from math import prod

import pytest

from tests.conftest import make_test_model_config, make_test_train_config
from tests.rl.public_config_fixtures import _generator, _make_config, _resources, _train
from titaninfra.config import ClusterConfig, ColocatedGPUConfig, MTPConfig
from titaninfra.planning.costs import _offload_storage, estimate_costs
from titaninfra.planning.mesh import allocate, resolve_mesh
from titaninfra.planning.shapes import _VISION, ShapeReport, _trace, inspect_shapes


def _estimate(model, train, *, nodes=1, gpus=8, gb=96, rl=None, layouts=True, shapes=None, ownership=...):
    cluster = ClusterConfig(nodes=nodes, gpus_per_node=gpus, gpu_memory_gb=gb)
    allocation = allocate(cluster, rl)
    mesh = resolve_mesh(model, rl, len(allocation.trainer_device_ids))
    if shapes is None:
        shapes = inspect_shapes(model, dp_shard=mesh.dp_shard, layouts=layouts)
    return shapes, estimate_costs(
        model,
        train,
        cluster=cluster,
        mesh=mesh,
        allocation=allocation,
        shapes=shapes,
        rl=rl,
        ownership=ownership,
    )


def _phase(rank, name="training"):
    return next(p for p in rank.phases if p.phase == name)


def _mini(**overrides):
    return make_test_model_config(name="inkling2_loop/Mini", ac_mode="full", **overrides)


def _sft(*, optimizer=None, **overrides):
    return make_test_train_config(
        seq_len=512,
        freeze_params=["vision_encoder"],
        optimizer={"state_dtype": "bf16", **(optimizer or {})},
        **overrides,
    )


def test_mini_counts_master_once_and_uses_logical_visits_only_for_activations(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "7")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    model, train = _mini(ep=8), _sft()
    before = model.model_dump_json(), train.model_dump_json()
    shapes, costs = _estimate(model, train)
    assert len(costs.ranks) == 8 and not costs.capacity_violations
    assert costs.ranks[0].weight_lower_bound_bytes > costs.ranks[-1].weight_lower_bound_bytes
    for i, rank in enumerate(costs.ranks):
        local = shapes.local_parameters[i]
        active = local - shapes.local_vision_parameters[i]
        step = _phase(rank)
        assert rank.device_id == rank.trainer_rank == i
        assert rank.generator_replica is None
        assert step.weights_bytes == rank.weight_lower_bound_bytes == 4 * local
        assert step.gradients_bytes == step.optimizer_bytes == 4 * active
        assert step.activations_bytes == 48 * 512 * 2304 * 2 + 24 * 512 * 4 * 2304 * 4
        assert step.collective_buffer_bytes == 201024 * 2304 * 4
        assert _phase(rank, "optimizer").estimated_bytes == 4 * local + 8 * active
    assert json.dumps(asdict(costs), allow_nan=False) == json.dumps(asdict(_estimate(model, train)[1]))
    assert before == (model.model_dump_json(), train.model_dump_json())
    with pytest.raises(FrozenInstanceError):
        costs.ranks[0].phases[0].weights_bytes = 0


@pytest.mark.parametrize(("dtype", "element_bytes"), [("bf16", 2), ("fp32", 4)])
def test_debug_recurrence_counts_only_repeated_visits_and_always_uses_fp32_messages(dtype, element_bytes):
    model = make_test_model_config(name="inkling2_loop/debugmodel", dtype=dtype, ac_mode="full")
    train = make_test_train_config(local_batch_size=2, seq_len=128)
    _, costs = _estimate(model, train, gpus=2)
    # Four shared layers, two extra passes, and four gates per layer. The first pass has no messages.
    hidden = 16 * 2 * 128 * 64 * element_bytes
    messages = 4 * 2 * 2 * 128 * 4 * 64 * 4
    for rank in costs.ranks:
        assert _phase(rank).activations_bytes == hidden + messages
        assert _phase(rank, "optimizer").activations_bytes == 0


def test_input_offload_cutoff_and_rounding_apply_per_storage():
    mib = 1 << 20
    assert _offload_storage(mib - 1, 3) == (0, 0)
    assert _offload_storage(mib, 3) == (3 * mib, 3 * mib)
    assert _offload_storage(mib + 1, 3) == (3 * (mib + 1), 6 * mib)


@pytest.mark.parametrize(
    ("width", "offloads_hidden", "copy_mib", "pool_mib"),
    [
        (64, False, 0, 0),
        (128, False, 126, 224),
        (512, True, 612, 1088),
        (12160, True, 14535, 17408),
        (32768, True, 39168, 69632),
    ],
)
def test_mini_offload_counts_each_positional_storage_and_keeps_message_kwargs_on_device(
    width, offloads_hidden, copy_mib, pool_mib
):
    model = _mini(ep=8, ac_offload_block_input=True)
    train = make_test_train_config(seq_len=width, freeze_params=["vision_encoder"], optimizer={"state_dtype": "bf16"})
    _, costs = _estimate(model, train)
    hidden = 48 * width * 2304 * 2
    messages = 24 * width * 4 * 2304 * 4
    step = _phase(costs.ranks[0])
    assert step.host_offload_bytes == pool_mib << 20
    assert any(f"112 FP32 snapshot inputs give {copy_mib << 20} bytes" in note for note in costs.assumptions)
    assert _phase(costs.ranks[0], "optimizer").host_offload_bytes == 0
    assert step.activations_bytes == messages + (0 if offloads_hidden else hidden)


def test_missing_message_layout_keeps_activation_estimate_pending():
    _, costs = _estimate(_mini(ep=8), _sft(), layouts=False)
    assert any("message_query" in reason for reason in costs.pending)
    assert _phase(costs.ranks[0]).activations_bytes is None
    assert not costs.capacity_violations


def test_hybrid_policy_cache_remains_unknown_even_with_head_geometry():
    from tests.test_preflight_mtp import _policy

    rl = _policy("qwen3_5/0.8B", enabled=False)
    shapes, costs = _estimate(rl.model, rl.train, gpus=3, rl=rl)
    assert shapes.head_dim and shapes.num_kv_heads and shapes.effective_layers
    assert _phase(costs.ranks[2], "rollout").kv_cache_bytes is None


def test_only_resident_weight_floor_can_reject_and_gb_is_decimal():
    model, train = _mini(ep=8), _sft()
    _, small = _estimate(model, train, gb=13)
    assert small.capacity_bytes == 13_000_000_000
    assert len(small.capacity_violations) == 8
    assert "Trainer rank 0" in small.capacity_violations[0] and "model.param_dtype=fp32" in small.capacity_violations[0]
    limit = max(r.weight_lower_bound_bytes for r in small.ranks) / 1_000_000_000
    _, at_limit = _estimate(model, train, gb=limit)
    assert not at_limit.capacity_violations
    _, uncertain = _estimate(model, train, gb=14)
    assert not uncertain.capacity_violations
    assert _phase(uncertain.ranks[0]).estimated_bytes > uncertain.capacity_bytes
    assert any("exceeds nominal" in reason for reason in uncertain.pending)
    _, unknown = _estimate(model, train, gb=None)
    assert unknown.capacity_bytes is None and not unknown.capacity_violations
    assert any("gpu_memory_gb" in reason for reason in unknown.pending)


def test_fresh_freeze_storage_and_offload_are_different_from_legacy_zero_lr():
    from titaninfra.planning.ownership import resolve_ownership_metadata
    from titaninfra.planning.shapes import parameter_ownership

    model = _mini(ep=8, freeze_router=True)
    shapes, grain = _estimate(model, _sft())
    preload = _sft(data_loading="full_preload")
    _, ordinary = _estimate(model, preload)
    assert ordinary.ranks == grain.ranks and ordinary.collectives == grain.collectives
    # The historical optimizer included the vision weights, but the model
    # itself still froze the 24 router gates before binding the optimizer.
    target = parameter_ownership(model, preload.model_copy(update={"freeze_params": []}), shapes)
    old = resolve_ownership_metadata(
        dict(target.shapes), frozen=target.frozen, freeze_params=preload.freeze_params, legacy_zero_lr=True
    )
    _, restored = _estimate(model, preload, ownership=old)
    a, b = _phase(grain.ranks[0]), _phase(restored.ranks[0])
    assert a.weights_bytes == b.weights_bytes
    assert b.gradients_bytes - a.gradients_bytes == 4 * shapes.local_vision_parameters[0]
    assert b.optimizer_bytes - a.optimizer_bytes == 4 * shapes.local_vision_parameters[0]
    assert b.gradients_bytes == b.weights_bytes - 24 * 16 * 2304 * 4
    _, offloaded = _estimate(model, _sft(optimizer={"adamw_moment_cpu_offload_fraction": 1.0}))
    phase = _phase(offloaded.ranks[0])
    assert phase.optimizer_bytes == 0 and phase.host_offload_bytes == a.optimizer_bytes
    assert phase.weights_bytes == a.weights_bytes


def test_storage_dtype_is_independent_of_reduction_precision():
    train = make_test_train_config(data_loading="full_preload", optimizer={"state_dtype": "fp32"})
    model = make_test_model_config(name="qwen3/8B", param_dtype="bf16", reduce_dtype="fp32")
    shapes, costs = _estimate(model, train, gpus=2)
    phase = _phase(costs.ranks[0])
    assert phase.weights_bytes == phase.gradients_bytes == shapes.local_parameters[0] * 2
    assert phase.activations_bytes == 36 * train.seq_len * 4096 * 2
    assert phase.optimizer_bytes == 4 * shapes.local_parameters[0]
    sent = {c.operation: c.sent_bytes_per_rank for c in costs.collectives}
    assert sent == {"all_gather": shapes.global_parameters, "reduce_scatter": 2 * shapes.global_parameters}
    _, offloaded = _estimate(model.model_copy(update={"cpu_offload": True}), train, gpus=2, gb=1)
    assert not offloaded.capacity_violations and offloaded.ranks[0].weight_lower_bound_bytes == 0
    assert _phase(offloaded.ranks[0]).host_offload_bytes == 8 * shapes.local_parameters[0]


def test_cross_node_groups_exclude_ep_owned_tensors_from_dense_gather():
    shapes, costs = _estimate(_mini(ep=8, dp_replicate=2), _sft(), nodes=4)
    groups = {(c.axis, c.operation, c.ranks): c for c in costs.collectives}
    dense = groups[("dp_shard", "all_gather", tuple(range(16)))]
    experts = 24 * 128 * 3 * 1152 * 2304
    assert dense.crosses_nodes and dense.sent_bytes_per_rank == (shapes.global_parameters - experts) * 2 * 15 // 16
    edp = groups[("edp_shard", "all_gather", (0, 8))]
    assert edp.crosses_nodes and edp.sent_bytes_per_rank == experts // 8
    replica = groups[("dp_replicate", "all_reduce", (0, 16))]
    assert replica.crosses_nodes and replica.sent_bytes_per_rank == _phase(costs.ranks[0]).gradients_bytes
    routes = groups[("ep", "dispatch", tuple(range(8)))]
    assert not routes.crosses_nodes and routes.sent_bytes_per_rank == 512 * 2304 * 2 * 8 * 7 // 8
    assert _phase(costs.ranks[0]) == _phase(costs.ranks[16])


def test_shared_budget_counts_trainer_once_and_sleeps_all_colocated_replicas():
    resources = ColocatedGPUConfig(
        gpus=3,
        trainer_gpus=2,
        device_ids=("2", "0", "1"),
        shared_gpu_memory_utilization=0.4,
        dedicated_gpu_memory_utilization=0.8,
        max_concurrent_rollouts=6,
    )
    model = make_test_model_config(name="qwen3/8B")
    rl = _make_config(model=model, resources=resources, generator=_generator(max_num_seqs=2, max_model_len=2048))
    shapes, costs = _estimate(model, rl.train, gpus=3, gb=100, rl=rl)
    assert len(costs.ranks) == 3
    shared, dedicated = costs.ranks[2], costs.ranks[1]
    assert (shared.trainer_rank, shared.generator_replica) == (0, 0)
    assert shared.generator_target_bytes == 40_000_000_000
    assert dedicated.trainer_rank is None and dedicated.generator_target_bytes == 80_000_000_000
    for gpu in (shared, dedicated):
        training, rollout, publication = (_phase(gpu, p) for p in ("training", "rollout", "publication"))
        assert training.generator_weights_bytes == training.kv_cache_bytes == 0
        assert rollout.kv_cache_bytes == 2 * 2048 * 36 * 8 * 128 * 2 * 2
        assert rollout.weights_bytes == training.weights_bytes
        assert rollout.generator_weights_bytes == training.host_offload_bytes == shapes.global_parameters * 2
        assert rollout.estimated_bytes == (
            training.weights_bytes + training.optimizer_bytes + rollout.generator_weights_bytes + rollout.kv_cache_bytes
        )
        assert publication.kv_cache_bytes == 0 and publication.publication_buffer_bytes > 0
        assert publication.generator_weights_bytes == gpu.publication_payload_bytes == 2 * shapes.global_parameters
    for gpu in costs.ranks:
        assert all(p.host_offload_bytes == shapes.global_parameters * 2 for p in gpu.phases)
    assert any("after wake" in note for note in costs.assumptions)


def test_factory_sleep_host_backup_is_unknown_for_all_warm_phases(tmp_path):
    from examples.rl.inkling2_mini_grpo import build_mtp_config

    rl = build_mtp_config(
        mtp=MTPConfig(raw_model_path=str(tmp_path)), rollout_draft="factory", sleep_level=2,
    )
    shapes, costs = _estimate(rl.model, rl.train, rl=rl)
    assert shapes.global_parameters and len(costs.ranks) == 8
    for rank in costs.ranks:
        assert all(p.host_offload_bytes is None for p in rank.phases)
        assert _phase(rank, "publication").generator_weights_bytes == shapes.global_parameters * 2
    assert any("level-2" in note for note in costs.pending)


def test_disjoint_generator_keeps_cache_and_has_no_trainer_or_collective_ownership():
    model = make_test_model_config(name="qwen3/8B")
    rl = _make_config(model=model, train=_train(freeze_params=["tok_embeddings"]), resources=_resources())
    shapes, costs = _estimate(model, rl.train, gpus=3, rl=rl)
    generator = costs.ranks[2]
    assert all(2 not in c.device_ids for c in costs.collectives)
    assert _phase(generator).kv_cache_bytes == _phase(generator, "publication").kv_cache_bytes > 0
    assert all(p.weights_bytes == p.gradients_bytes == p.optimizer_bytes == 0 for p in generator.phases)
    assert all(p.host_offload_bytes == 0 for p in generator.phases)
    active = shapes.global_parameters - 151936 * 4096
    assert generator.publication_payload_bytes == active * 2
    assert sum(_phase(r).gradients_bytes for r in costs.ranks) == active * 4
    with pytest.raises(ValueError, match="phase"):
        costs.compare_peaks("step", {2: 123})


def test_unknown_trace_cannot_be_used_as_zero_parameters_or_an_exact_estimate():
    rl = _make_config()
    _, costs = _estimate(rl.model, rl.train, gpus=3, gb=1, rl=rl)
    assert costs.pending and not costs.capacity_violations
    assert _phase(costs.ranks[0]).weights_bytes is None
    assert _phase(costs.ranks[2], "rollout").kv_cache_bytes is None
    (delta,) = costs.compare_peaks("step", {0: 500})
    assert delta.estimated_bytes is delta.error_bytes is delta.relative_error is None


def test_peak_comparison_uses_measured_denominator_and_never_changes_admission():
    _, costs = _estimate(_mini(ep=8), _sft())
    expected = _phase(costs.ranks[0]).estimated_bytes
    (delta,) = costs.compare_peaks("step", {0: 2 * expected})
    assert delta.error_bytes == -expected and delta.relative_error == -0.5
    assert not costs.capacity_violations and costs.pending
    for invalid in ({}, {8: 123}, {True: 123}, {1: False}, {1: 0}):
        with pytest.raises(ValueError, match="allocated"):
            costs.compare_peaks("step", invalid)


def test_mini_frozen_backbone_keeps_merger_trainable():
    model = _mini(ep=8)
    train = make_test_train_config(vision_training={"backbone": {"freeze": True}})
    shapes, costs = _estimate(model, train)
    active = sum(_phase(r).gradients_bytes for r in costs.ranks) // 4
    assert active == shapes.global_parameters - shapes.global_vision_parameters + 4096 * (4096 + 2304)


def _dist_muon(state_dtype="fp32"):
    return _sft(
        optimizer={
            "name": "DistMuon",
            "state_dtype": state_dtype,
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
    )


def test_dist_muon_uses_one_momentum_per_candidate_and_keeps_workspace_pending():
    model = _mini(ep=8)
    train = _dist_muon("bf16")
    shapes, costs = _estimate(model, train)
    # One FP32 momentum and two BF16 moments each require four bytes per active element.
    assert sum(_phase(r).optimizer_bytes for r in costs.ranks) == 4 * (
        shapes.global_parameters - shapes.global_vision_parameters
    )
    assert any("DistMuon" in item and "workspace" in item for item in costs.pending)


@pytest.mark.parametrize(("replicas", "ep"), [(2, 4), (1, 8)])
def test_loop_storage_uses_physical_rows_even_for_uneven_owners(monkeypatch, replicas, ep):
    from titaninfra.config import _decoder

    model = _mini(ep=ep, dp_replicate=replicas, freeze_router=True)
    train = _dist_muon()
    shapes = inspect_shapes(model, dp_shard=ep)
    # Keep the adapter binding but make a literal name check insufficient.
    renamed = model.model_copy(update={"name": "inkling2_loop/alias"})
    monkeypatch.setattr(_decoder, "dist_muon_layout", lambda _: "loop")
    _, costs = _estimate(renamed, train, shapes=shapes)
    for rank in costs.ranks:
        expected = 0
        for layout in shapes.layouts:
            elements = prod(layout.local_shape(rank.trainer_rank % ep))
            for name in layout.names:
                if not name.startswith("vision_encoder.") and not name.endswith(".router.gate.weight"):
                    expected += elements * (4 if layout.muon_matrix_shape else 8)
        assert _phase(rank).optimizer_bytes == expected


def _vision_dist_muon():
    model = make_test_model_config(name="kimi_k2_7/Kimi-VL-A3B", ep=2, dp_replicate=2, attn_mask_type="block_causal")
    return model, _dist_muon()


def test_full_language_inventory_matches_the_runtime_adapter_on_meta():
    pytest.importorskip("torch")
    pytest.importorskip("torchtitan")
    from titaninfra.optimizers.kimi_vl_dist_muon import kimi_vl_parameter_inventory

    model, train = _vision_dist_muon()
    inventory = {}
    expected = 0
    for name, contract in kimi_vl_parameter_inventory().items():
        if contract.role == "vision":
            inventory[name] = (contract.shape, _VISION)
            continue
        expected += prod(contract.local_shape) * (8 if contract.role == "adamw" else 4)
        placement = "stacked" if contract.shard_dim == 1 else contract.role
        inventory[name] = (contract.shape, placement)
    shapes = _trace(ShapeReport(), inventory, 2, 2)
    _, costs = _estimate(model, train, gpus=4, shapes=shapes)
    assert [_phase(rank).optimizer_bytes for rank in costs.ranks] == [expected] * 4


def test_dist_muon_matches_named_local_state_and_counts_a_tied_storage_once():
    torch = pytest.importorskip("torch")
    model, train = _vision_dist_muon()
    # Use a storage slice with both W13 placements and a tied alias. A
    # compute layout hint alone cannot distinguish an AdamW router from W2.
    dense = "layers.0.feed_forward.w13.weight"
    expert = "layers.1.feed_forward.routed_experts.w13.weight"
    router = "layers.1.feed_forward.router.gate.weight"
    shapes = _trace(
        ShapeReport(aliases=(("lm_head.weight", "tok_embeddings.weight"),), tied_embeddings=True),
        {
            dense: ((2, 11264, 2048), "stacked"),
            expert: ((64, 2, 1408, 2048), "expert"),
            router: ((64, 2048), "dense"),
            "tok_embeddings.weight": ((128, 2048), "dense"),
            "vision_encoder.proj.weight": ((2048, 2048), "dense"),
        },
        2,
        2,
    )
    shapes = replace(
        shapes,
        layouts=tuple(
            p._replace(names=(*p.names, "lm_head.weight")) if "tok_embeddings.weight" in p.names else p
            for p in shapes.layouts
        ),
    )
    with torch.device("meta"):
        state = {
            f"state.{dense}.momentum_buffer": torch.empty((2, 5632, 2048), dtype=torch.float32),
            f"state.{expert}.momentum_buffer": torch.empty((32, 2, 1408, 2048), dtype=torch.float32),
            f"state.{router}.exp_avg": torch.empty((32, 2048), dtype=torch.float32),
            f"state.{router}.exp_avg_sq": torch.empty((32, 2048), dtype=torch.float32),
            "state.tok_embeddings.weight.exp_avg": torch.empty((64, 2048), dtype=torch.float32),
            "state.tok_embeddings.weight.exp_avg_sq": torch.empty((64, 2048), dtype=torch.float32),
        }
    _, costs = _estimate(model, train, gpus=4, shapes=shapes)
    expected = sum(slot.nbytes for slot in state.values())
    assert [_phase(rank).optimizer_bytes for rank in costs.ranks] == [expected] * 4
    assert all(_phase(rank).gradients_bytes == 4 * (shapes.local_parameters[0] - 1024 * 2048) for rank in costs.ranks)


@pytest.mark.parametrize("failure", ["missing", "owner", "placement", "unaccounted"])
def test_dist_muon_does_not_guess_unknown_owners_or_shards(failure):
    model, train = _vision_dist_muon()
    shapes = _trace(
        ShapeReport(),
        {
            "layers.0.feed_forward.w13.weight": ((2, 11264, 2048), "stacked"),
            "norm.weight": ((2048,), "dense"),
            "vision_encoder.proj.weight": ((2048, 2048), _VISION),
        },
        2,
        2,
    )
    matrix, norm, vision = shapes.layouts
    if failure == "missing":
        shapes = replace(shapes, layouts=())
    elif failure == "owner":
        unknown = norm._replace(names=("other.weight",))
        shapes = replace(shapes, layouts=(matrix, unknown, vision))
    elif failure == "placement":
        # Same number of elements but a different physical partition.
        wrong = matrix._replace(first_axis=((0, 1), (1, 2)), matrix_rows=())
        shapes = replace(shapes, layouts=(wrong, norm, vision))
    else:
        shapes = replace(shapes, layouts=(matrix, vision))
    _, costs = _estimate(model, train, gpus=4, shapes=shapes)
    assert all(_phase(rank).optimizer_bytes is None for rank in costs.ranks)
    assert any("DistMuon" in reason for reason in costs.pending)
