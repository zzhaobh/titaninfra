"""CPU planning contracts at 256 GPUs. No checkpoint shards, workers or live collectives."""

from dataclasses import asdict
from types import SimpleNamespace

import pytest

from tests.conftest import make_test_model_config, make_test_train_config
from tests.rl.public_config_fixtures import _make_config
from tests.test_preflight_mini_grain import _dist_muon_config
from tests.test_preflight_recovery import _digest, _seal, _selection
from titaninfra.config import ClusterConfig, preflight
from titaninfra.data.elastic_plan import Cursor, PackedRow, StepPlan
from titaninfra.planning.admission import admit, bind_grain_target, bind_launch, verify_grain_step


def test_256_gpu_mesh_keeps_expert_groups_inside_pipeline_and_replica(tmp_path):
    model = make_test_model_config(
        name="qwen3/30B-A3B_titaninfra", dp_replicate=2, dp_shard=-1, tp=2, pp=2, cp=2, ep=8, num_pp_microbatches=4
    )
    train = make_test_train_config(data_loading="full_preload", global_batch_size=128)
    plan = preflight(
        model=model, train=train, cluster=ClusterConfig(nodes=32, gpus_per_node=8), node_counts=(16, 28, 29, 30, 32)
    )
    assert plan.valid_node_counts == (16, 32)
    for nodes, reason in ((28, "global_batch_size=128"), (29, "WORLD_SIZE=232"), (30, "ep=8 must divide")):
        with pytest.raises(ValueError, match=reason):
            plan.require_valid(nodes)

    large = plan.require_valid()
    assert large.allocation.trainer_device_ids == tuple(range(256))
    assert large.shapes.experts_per_rank == 16
    assert (large.mesh.dp, large.mesh.dp_shard, large.mesh.edp_shard) == (32, 16, 8)
    for nodes, gas in ((16, 2), (32, 1)):
        inputs = plan.require_valid(nodes).inputs
        assert (inputs.rows_per_step, inputs.gradient_accumulation_steps) == (128, gas)
    expected = {
        "pp": (0, 128),
        "dp_replicate": (0, 64),
        "dp_shard": tuple(range(0, 64, 4)),
        "cp": (0, 2),
        "tp": (0, 1),
        "loss": tuple(range(0, 128, 2)),
        "ep": tuple(range(8)),
        "edp_shard": tuple(range(0, 64, 8)),
    }
    for axis, ranks in expected.items():
        assert large.mesh.group(axis, 0) == ranks
        groups = large.mesh.groups(axis)
        assert sorted(rank for group in groups for rank in group) == list(range(256))
        if axis in {"ep", "edp_shard"}:
            assert all(group[0] // 64 == group[-1] // 64 for group in groups)
    with pytest.raises(ValueError, match="outside"):
        large.mesh.group("ep", 256)

    path = tmp_path / "plan.json"
    path.write_text(plan.to_json())
    admit(path, nodes="32", gpus_per_node=8)
    with pytest.raises(ValueError, match="nodes=17"):
        admit(path, nodes="16:32", gpus_per_node=8)


def test_capacity_floor_and_collective_boundaries_at_32_hosts():
    model = make_test_model_config(name="qwen3/8B", dp_replicate=32, dp_shard=-1, param_dtype="fp32")
    train = make_test_train_config(data_loading="streaming", global_batch_size=256)

    def report(gb):
        cluster = ClusterConfig(nodes=32, gpus_per_node=8, gpu_memory_gb=gb)
        return preflight(model=model, train=train, cluster=cluster, analyze_shapes=True)

    candidate = report(96).require_valid()
    assert candidate.mesh.dp_shard == 8
    assert candidate.pending
    assert len(candidate.costs.ranks) == 256
    assert len(candidate.shapes.local_parameters) == 8
    for rank, cost in enumerate(candidate.costs.ranks):
        assert cost.weight_lower_bound_bytes == candidate.shapes.local_parameters[rank % 8] * 4
    gathers = [c for c in candidate.costs.collectives if c.axis == "dp_shard" and c.operation == "all_gather"]
    reduces = [c for c in candidate.costs.collectives if c.axis == "dp_replicate" and c.operation == "all_reduce"]
    assert len(gathers) == 32 and all(not c.crosses_nodes for c in gathers)
    assert len(reduces) == 8 and all(c.crosses_nodes for c in reduces)

    impossible = report(1)
    assert impossible.invalid_node_counts == (32,)
    assert impossible.candidates[0].costs.capacity_violations


def _grain_restart(**overrides):
    # One completed 192-row step and its successor. Equal work makes placement
    # deterministic by row ID, with different per-rank loss denominators.
    selected = _selection()
    planner = selected["data"]["planner"]
    planner.update(
        cursor=asdict(Cursor(step=1, offset=192, last_row_id=191)),
        key=_digest(["scale", 192]),
        target=1536,
        trained={"text": [1536, 864, 0]},
    )
    selected["info"].update(
        dp=128,
        world_size=128,
        source_mesh={"dp_replicate": 1, "dp_shard": 128, "ep": 1},
        plan=_digest(_seal(selected["data"])),
        run="private-scale-run",
    )
    selected["receipt"] = _digest("selected-seal")
    step = StepPlan(1, tuple(PackedRow(i, "text", _digest(i), 8, 1 + i % 8, 0) for i in range(192, 384)))
    train = make_test_train_config(
        data_loading="streaming", seq_len=8, steps=3, scheduler={"warmup_steps": 0}, **overrides
    )
    return step, dict(
        model=make_test_model_config(name="qwen3/8B", dp_shard=-1),
        train=train,
        checkpoint=selected,
        next_step=asdict(step),
        cluster=ClusterConfig(nodes=16, gpus_per_node=8),
        node_counts=(8, 16, 32),
    )


def test_grain_committed_budget_and_next_ledger_survive_planned_resize(tmp_path, monkeypatch):
    step, recipe = _grain_restart()
    recipe["node_counts"] = range(8, 33)
    plan = preflight(**recipe)
    assert plan.valid_node_counts == tuple(range(8, 33))
    path = tmp_path / "plan.json"
    payload = plan.to_json()
    assert "private-scale-run" not in payload
    path.write_text(payload)
    admit(path, nodes="8:32", gpus_per_node=8)
    monkeypatch.setenv("TITANINFRA_PLAN", str(path))
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    monkeypatch.delenv("TORCHELASTIC_RESTART_COUNT", raising=False)

    selected = SimpleNamespace(**recipe["checkpoint"])
    model, train = recipe["model"], recipe["train"]
    for dp, gas, dummies in ((128, 2, 64), (64, 3, 0), (256, 1, 64)):
        candidate = bind_launch(model=model, train=train, world_size=dp)
        assert candidate == plan.require_valid(dp // 8)
        recovery = candidate.recovery
        assert recovery.saved_dp == 128 and recovery.cursor == (1, 0, 192, 191)
        assert recovery.next_step_digest == step.digest and recovery.next_hash == selected.info["next"]
        assert recovery.saved_target == candidate.inputs.token_target == 1536
        assert bind_grain_target(candidate, model, train, selected) == 1536
        assert any("full DCP state" in message for message in recovery.pending)
        slots = [i for rank in recovery.row_indices for wave in rank for i in wave]
        assert slots.count(None) == dummies
        assert sorted(i for i in slots if i is not None) == list(range(192))
        assert all(
            tuple(i for wave in slots for i in wave if i is not None) == tuple(range(rank, 192, dp))
            for rank, slots in enumerate(recovery.row_indices)
        )

        rank_rows = [step.rows[rank::dp] for rank in range(dp)]
        inputs = tuple(sum(r.input_tokens for r in rows) for rows in rank_rows)
        losses = tuple(sum(r.loss_tokens for r in rows) for rows in rank_rows)
        assert (sum(inputs), sum(losses)) == (1536, 864)
        update = SimpleNamespace(step=1, plan_digest=step.digest, gas=gas, rank_inputs=inputs, rank_losses=losses)
        loader = SimpleNamespace(index=1, pending=step, info=update, dp_size=dp, m=1, size=8)
        verify_grain_step(candidate, selected, loader)
        update.rank_losses = losses[1:] + losses[:1]
        with pytest.raises(ValueError, match="loss_tokens per rank"):
            verify_grain_step(candidate, selected, loader)
        update.rank_losses = losses
        if dp != 128:
            loader.dp_size = 128
            with pytest.raises(ValueError, match="DP degree"):
                verify_grain_step(candidate, selected, loader)

    selected.info["next"] = _digest("another realized update")
    with pytest.raises(ValueError, match="next_hash"):
        bind_grain_target(candidate, model, train, selected)


def test_grain_resize_rejects_batch_drift_or_unshardable_state():
    _, recipe = _grain_restart(global_batch_size=256)
    with pytest.raises(ValueError, match="global_batch_size=256"):
        preflight(**recipe).require_valid(32)

    _, recipe = _grain_restart()
    recipe["checkpoint"]["lr_scheduler"] = {"last_epoch": 2}
    with pytest.raises(ValueError, match="last_epoch"):
        preflight(**recipe).require_valid(8)

    _, recipe = _grain_restart(optimizer={"name": "MuonAdamW", "muon_gather_mode": False})
    plan = preflight(**recipe)
    assert plan.valid_node_counts == (16,)
    for nodes in (8, 32):
        with pytest.raises(ValueError, match="muon_gather_mode=False"):
            plan.require_valid(nodes)


@pytest.mark.parametrize("replicas,ep", [(1, 8), (2, 4)])
def test_mini_dist_muon_cannot_resize_by_splitting_logical_matrices(replicas, ep):
    model, train = _dist_muon_config(replicas, ep)
    plan = preflight(model=model, train=train, cluster=ClusterConfig(nodes=1, gpus_per_node=8), node_counts=(1, 2, 32))
    assert plan.valid_node_counts == (1,)
    for nodes in (2, 32):
        with pytest.raises(ValueError, match="complete logical matrices"):
            plan.require_valid(nodes)


def test_shard_local_muon_keeps_matrix_shape_even_at_fixed_dp():
    for gather in (False, True):
        _, recipe = _grain_restart(optimizer={"name": "MuonAdamW", "muon_gather_mode": gather})
        recipe["model"] = recipe["model"].model_copy(update={"dp_replicate": 2})
        recipe["node_counts"] = (16,)
        # A 1x128 seal and a 2x64 target have identical global DP and token grids.
        plan = preflight(**recipe)
        if gather:
            assert plan.require_valid(16).mesh.dp_shard == 64
        else:
            with pytest.raises(ValueError, match="muon_gather_mode=False.*dp_shard=128"):
                plan.require_valid(16)
            del recipe["checkpoint"]["info"]["source_mesh"]
            legacy = preflight(**recipe).require_valid(16)
            assert any("shard-local" in item for item in legacy.recovery.pending)


def test_partial_mini_dist_muon_checkpoint_cannot_hide_known_topology_conflicts():
    model, train = _dist_muon_config(1, 8)

    def check(**info):
        return preflight(
            model=model, train=train, cluster=ClusterConfig(gpus_per_node=8), checkpoint={"info": info}
        ).require_valid()

    assert check(dp=8).recovery.pending
    for header in (dict(dp=16), dict(dp=8, world_size=16), dict(source_mesh=dict(dp_replicate=2, dp_shard=4, ep=4))):
        with pytest.raises(ValueError, match="mini_dist_muon.layout"):
            check(**header)


def test_generic_grain_moe_uses_ep1_only_for_complete_legacy_schedules():
    from titaninfra.config._grain_schedule import schedule_recipe

    model = make_test_model_config(
        name="qwen3/30B-A3B_titaninfra", ep=8, ep_backend="deepep", ac_mode="selective", attn_mask_type="block_causal"
    )
    train = make_test_train_config(
        global_batch_size=8,
        seq_len=2048,
        grain_end_policy="infinite",
        steps=3,
        scheduler={
            "warmup_steps": 0,
        },
    )

    def check(**info):
        return preflight(
            model=model, train=train, cluster=ClusterConfig(gpus_per_node=8), checkpoint={"info": info}
        ).require_valid()

    schedule = dict(end=3, calibration=0, scheduler={}, recipe=schedule_recipe(train))
    assert check(dp=8).recovery.pending
    assert check(dp=8, schedule={**schedule, "expert_parallel_degree": 8}).mesh.ep == 8
    with pytest.raises(ValueError, match="expert_parallel_degree"):
        check(dp=8, schedule=schedule)
    with pytest.raises(ValueError, match="expert_parallel_degree"):
        check(source_mesh=dict(dp_replicate=1, dp_shard=8, ep=1))


def test_ordinary_grain_restart_cannot_authorize_multi_host_rl():
    rl = _make_config()
    cluster = ClusterConfig(nodes=1, gpus_per_node=8)
    plan = preflight(rl=rl, cluster=cluster, node_counts=(1, 2, 32))
    assert plan.valid_node_counts == (1,)
    for nodes in (2, 32):
        with pytest.raises(ValueError, match="single-host controller"):
            plan.require_valid(nodes)
    with pytest.raises(ValueError, match="checkpoint only for Grain"):
        preflight(rl=rl, cluster=cluster, checkpoint=_selection())


@pytest.mark.parametrize("batch,rows,gas", [(-1, (248, 256), (1, 1)), (7936, (7936, 7936), (32, 31))])
def test_in_memory_admission_preserves_effective_batch_only_across_requested_sizes(tmp_path, batch, rows, gas):
    # 7936 is the smallest common batch for these two DP degrees.
    model = make_test_model_config(name="qwen3/8B", dp_shard=-1)
    train = make_test_train_config(data_loading="full_preload", global_batch_size=batch)
    cluster = ClusterConfig(nodes=32, gpus_per_node=8)
    plan = preflight(model=model, train=train, cluster=cluster, node_counts=(31, 32))
    sizes = (31, 32)
    assert tuple(plan.require_valid(n).inputs.rows_per_step for n in sizes) == rows
    assert tuple(plan.require_valid(n).inputs.gradient_accumulation_steps for n in sizes) == gas
    path = tmp_path / "plan.json"
    path.write_text(plan.to_json())
    for n in sizes:
        admit(path, nodes=str(n), gpus_per_node=8)
    if batch == -1:
        with pytest.raises(ValueError, match="global_batch_size|rows_per_step"):
            admit(path, nodes="31:32", gpus_per_node=8)
    else:
        admit(path, nodes="31:32", gpus_per_node=8)


def test_grain_rebinds_one_plan_to_realized_worker_counts_and_rejects_scheduler_drift(tmp_path, monkeypatch):
    import json

    from titaninfra.planning.admission import bind_report
    from titaninfra.planning.allocation import torchrun_cluster

    _, recipe = _grain_restart()
    model, train = recipe["model"], recipe["train"]
    selected = SimpleNamespace(**recipe["checkpoint"])
    plan = preflight(**recipe)
    serialized = plan.to_json()
    path = tmp_path / "restart.json"
    path.write_text(serialized)
    monkeypatch.setenv("TITANINFRA_PLAN", str(path))
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    # The same committed seal can be rebound on a fresh or restarted agent.
    # This does not authorize selecting a later checkpoint on a stale plan.
    for count, world in ((0, 128), (1, 64), (0, 256)):
        monkeypatch.setenv("TORCHELASTIC_RESTART_COUNT", str(count))
        monkeypatch.setenv("WORLD_SIZE", str(world))
        cluster = torchrun_cluster()
        assert (cluster.nodes, cluster.gpus_per_node) == (world // 8, 8)
        candidate, report_sha = bind_report(model=model, train=train, world_size=world)
        assert report_sha == json.loads(serialized)["sha256"]
        assert candidate == plan.require_valid(cluster.nodes)
        assert candidate.mesh.dp == world
        assert candidate.recovery.receipt == selected.receipt
        assert bind_grain_target(candidate, model, train, selected) == 1536

    alternate = train.model_copy(update={"scheduler": {"name": "linear", "warmup_steps": 0, "min_lr_ratio": 0.1}})
    with pytest.raises(ValueError, match="stale"):
        bind_report(model=model, train=alternate, world_size=256)
    monkeypatch.setenv("WORLD_SIZE", "255")
    with pytest.raises(ValueError, match="LOCAL_WORLD_SIZE"):
        torchrun_cluster()
    with pytest.raises(ValueError, match="WORLD_SIZE"):
        bind_report(model=model, train=train, world_size=255)


@pytest.mark.parametrize(
    "slot,changed",
    [(0, 2e-4), (1, "linear"), (2, 0.25), (3, 0.8), (4, 0.98), (5, 1e-7), (6, 0.04), (7, 0.75), (8, "bf16")],
)
def test_grain_resize_rejects_known_v1_schedule_drift_even_in_a_partial_header(slot, changed):
    _, recipe = _grain_restart()
    train = recipe["train"]
    # The nine positions are the legacy v1 wire contract. The complete engine
    # schedule and physical tensor state still need independent verification.
    opt, sched = train.optimizer, train.scheduler
    header = [
        opt.lr,
        sched.name,
        sched.min_lr_ratio,
        opt.beta1,
        opt.beta2,
        opt.eps,
        opt.weight_decay,
        train.max_grad_norm,
        opt.state_dtype,
    ]
    checkpoint = recipe["checkpoint"]
    checkpoint["info"]["schedule"] = {"recipe": header}
    assert preflight(**recipe).valid_node_counts == (8, 16, 32)
    assert header[slot] != changed
    header[slot] = changed
    # The source and target meshes are legal. The independently recorded
    # optimizer/scheduler identity alone prevents this restore.
    plan = preflight(**recipe)
    assert plan.valid_node_counts == ()
    for nodes in (8, 16, 32):
        with pytest.raises(ValueError, match=r"checkpoint\.info\.schedule\.recipe"):
            plan.require_valid(nodes)
