"""Inspect existing plan and worker data without starting a trainer or enabling logging."""

import json
from contextlib import closing
from dataclasses import FrozenInstanceError, replace
from types import SimpleNamespace

import pytest

from tests.conftest import make_test_model_config, make_test_train_config
from tests.rl.public_config_fixtures import _make_config
from tests.test_preflight_mini_grain import _dist_muon_config
from tests.test_preflight_recovery import _digest, _selection
from titaninfra.config import (
    AsyncConfig,
    ClusterConfig,
    RLConfig,
    StreamConfig,
    StreamTrainingConfig,
    TrainConfig,
    inkling2_loop_settings,
    preflight,
)
from titaninfra.planning.admission import admit, bind_report
from titaninfra.planning.inputs import microbatch_token_capacity, plan_inputs
from titaninfra.planning.plan import digest
from titaninfra.planning.resolution import OptimizerGroupReceipt, RuntimeReceipt


def test_resize_reuses_planned_budget_and_worker_manifest_without_replanning(tmp_path, monkeypatch):
    model = make_test_model_config(name="qwen3/8B")
    train = make_test_train_config(seq_len=8, logging={"enabled": False})
    plan = preflight(model=model, train=train, cluster=ClusterConfig(nodes=1, gpus_per_node=2), node_counts=(1, 2))
    wire, summary = plan.to_json(), plan.summary()
    assert plan.recipe_sha256 == digest(
        {"model": model.model_dump(mode="json"), "train": train.model_dump(mode="json")}
    )

    def no_replan(*args, **kwargs):
        pytest.fail("Inspection must use the admitted candidate")

    monkeypatch.setattr("titaninfra.planning.plan._candidate", no_replan)
    before = plan.explain(model=model, train=train, nodes=2)
    assert before.rank is None and before.batch_unit == "input_tokens"
    assert before.rl_batch is None
    with pytest.raises(ValueError, match="effective_loss_tokens"):
        plan.explain(model=model, train=train, nodes=2, observed=RuntimeReceipt(rank=0, effective_loss_tokens=1))
    batch = before.global_batch_size
    assert (batch.requested, batch.resolved, batch.observed, batch.status) == (-1, 16, None, "pending")
    assert "elastic" in batch.source
    assert before.data_loading.requested is before.num_workers.requested is None
    assert (before.dp_shard.requested, before.dp_shard.resolved) == (-1, 4)
    with pytest.raises(FrozenInstanceError):
        batch.resolved = 32

    # A historical manifest alone carries no observation of actual pool sizes.
    grain = {"target": 16, "physical": {"dp": 4, "num_workers": 1}}
    actual = RuntimeReceipt(
        rank=0,
        world_size=4,
        dp=grain["physical"]["dp"],
        data_loading="streaming",
        num_workers=grain["physical"]["num_workers"],
        token_target=grain["target"],
    )
    after = plan.explain(model=model, train=train, nodes=2, observed=actual)
    assert after.global_batch_size.status == after.data_loading.status == "verified"
    assert after.num_workers == before.num_workers and after.num_workers.status == "pending"
    assert after.num_workers.resolved is after.num_workers.observed is None
    assert after.dp.status == "verified" and after.ep.status == after.dp_shard.status == "pending"
    assert (plan.to_json(), plan.summary()) == (wire, summary)
    assert not train.logging.enabled
    path = tmp_path / "plan.json"
    path.write_text(wire)
    admit(path, nodes="1:2", gpus_per_node=2)
    with pytest.raises(ValueError, match="world_size"):
        plan.explain(model=model, train=train, nodes=1, observed=actual)
    for field, wrong in dict(
        dp=2,
        dp_replicate=2,
        dp_shard=2,
        ep=True,
        data_loading="full_preload",
        num_workers=True,
        recipe_sha256="0" * 64,
        rank=4,
    ).items():
        with pytest.raises(ValueError, match=field):
            plan.explain(model=model, train=train, nodes=2, observed=replace(actual, **{field: wrong}))


@pytest.mark.parametrize("legacy_limit,host_bytes", [(None, 1 << 40), (0, 1 << 40), (1, 1 << 40), (8, 0)])
def test_grain_worker_allocation_is_local_and_does_not_change_the_plan(legacy_limit, host_bytes, monkeypatch):
    from tests.data.test_worker_scheduling import _cfg, _patch_workers, _stream
    from titaninfra.data.grain_workers import Workers

    model = make_test_model_config(name="qwen3/8B")
    train = make_test_train_config(seq_len=8)
    plan = preflight(model=model, train=train, cluster=ClusterConfig(gpus_per_node=2))
    wire = plan.to_json()
    original = train.model_dump(mode="json")
    assert plan.recipe_sha256 == digest({"model": model.model_dump(mode="json"), "train": original})
    assert "num_workers" not in original
    restored = TrainConfig.from_manifest(original)
    pending = plan.explain(model=model, train=restored)
    assert pending.num_workers.requested is pending.num_workers.resolved is None
    assert pending.num_workers.status == "pending"
    assert not pending.grain_pools
    legacy = RuntimeReceipt(rank=0, num_workers=legacy_limit)
    assert plan.explain(model=model, train=train, observed=legacy).num_workers == pending.num_workers
    _patch_workers(monkeypatch)
    streams = {
        "text": _stream(SimpleNamespace(resolution_policy=None)),
        "mm": _stream(SimpleNamespace(resolution_policy=object())),
    }
    cfg = _cfg(num_workers=None)
    snapshots = []
    for rank in (0, 1):
        with closing(Workers(streams, cfg, list(range(8)), producer=rank == 0, host_bytes=host_bytes)) as workers:
            snapshots.append(workers.stats()["pools"])
    for rank, snapshot in enumerate(snapshots):
        receipt = replace(legacy, rank=rank, grain_pools=snapshots)
        observed = plan.explain(model=model, train=train, observed=receipt)
        assert observed.num_workers.requested is None and observed.num_workers.status == "verified"
        expected = max(pool["workers"] for pool in snapshot.values())
        assert observed.num_workers.resolved == observed.num_workers.observed == expected
        assert len(observed.grain_pools) == 2
        for pool in observed.grain_pools:
            actual = snapshot[pool.name]
            assert (pool.workers, pool.cpus, pool.reason) == (
                actual["workers"], tuple(actual["cpus"]), actual["reason"],
            )
        if rank or not host_bytes:
            assert expected == 0
            assert {pool.reason for pool in observed.grain_pools} == {"non_producer" if rank else "memory_limit"}
        else:
            assert expected > 0
    with pytest.raises(ValueError, match="grain_pools"):
        plan.explain(model=model, train=train, observed=RuntimeReceipt(rank=0, grain_pools=snapshots[:1]))
    assert plan.to_json() == wire and plan.explain(model=model, train=train) == pending


@pytest.mark.parametrize("change", [
    {"workers": True}, {"workers": 3}, {"workers": -1}, {"cpus": [False]}, {"cpus": [1, 1]}, {"reason": ""},
])
def test_grain_pool_receipt_must_report_valid_placement_and_counts(change):
    model = make_test_model_config(name="qwen3/8B")
    train = make_test_train_config(seq_len=8)
    plan = preflight(model=model, train=train, cluster=ClusterConfig(gpus_per_node=1))
    pools = {
        "tokenize": dict(workers=1, cpus=[0, 1], reason="text"),
        "multimodal": dict(workers=0, cpus=[], reason="inactive"),
    }
    observed = RuntimeReceipt(rank=0, grain_pools=[pools])
    assert plan.explain(model=model, train=train, observed=observed).num_workers.observed == 1
    pools["tokenize"].update(change)
    with pytest.raises(ValueError, match="grain_pools"):
        plan.explain(model=model, train=train, observed=observed)


@pytest.fixture
def grain_inspection():
    recipe = dict(
        model=make_test_model_config(name="qwen3/0.6B", attn_mask_type="block_causal"),
        train=make_test_train_config(
            seq_len=128, steps=20, scheduler={"warmup_steps": 0},
            grain_budget_policy="cumulative", grain_end_policy="infinite",
        ),
        streams=[
            StreamConfig(
                local=f"{sid}.jsonl", stream_id=sid, data_type="messages", proportion=0.5,
                family="qwen3", tokenizer_name="qwen3",
            )
            for sid in ("math", "code")
        ],
    )
    return preflight(cluster=ClusterConfig(gpus_per_node=1), **recipe), recipe


@pytest.mark.parametrize("budget,reason", [(1, "whole rows"), (2, "complete group of 2 rows")])
def test_grain_explains_infinite_rounding_without_opening_streams(grain_inspection, budget, reason):
    _, recipe = grain_inspection
    train = recipe["train"].model_copy(update={"local_batch_size": 1, "global_batch_size": budget})
    request = dict(recipe, train=train)
    plan = preflight(cluster=ClusterConfig(gpus_per_node=2), **request)
    budget_info = plan.explain(**request).global_batch_size
    assert reason in budget_info.source
    assert budget_info.resolved == budget * train.seq_len
    assert budget_info.observed is None


def test_grain_finite_groups_wait_for_measured_quota(grain_inspection):
    _, recipe = grain_inspection
    train = make_test_train_config(
        seq_len=128, local_batch_size=1, global_batch_size=2, scheduler={"warmup_steps": 0},
        grain_budget_policy="cumulative", grain_end_policy="strict",
    )
    streams = [s.model_copy(update={"proportion": None, "choose": 12}) for s in recipe["streams"]]
    request = dict(recipe, train=train, streams=streams)
    plan = preflight(cluster=ClusterConfig(gpus_per_node=2), **request)
    budget = plan.explain(**request).global_batch_size
    assert "pending measured packed rows" in budget.source
    assert budget.resolved == 256 and budget.observed is None


def test_grain_cache_separates_binding_disk_reads_and_resident_delivery(grain_inspection):
    plan, recipe = grain_inspection
    before = plan.to_json(), plan.summary(), plan.recipe_sha256
    pending = plan.explain(**recipe).grain_cache
    assert [s.stream_id for s in pending] == ["math", "code"]
    assert all(s.materialization is None and s.row_hits is None and s.delivery == "pending" for s in pending)

    cache = {"math": dict(
        materialization="preload", materialization_reason="prepared_epoch", prepared_rows=3,
        prepared_bytes=8192, row_hits=0, row_deliveries=0, offline_records=6, offline_rows=3,
    )}
    receipt = RuntimeReceipt(rank=0, grain_cache=cache)
    bound, missing = plan.explain(**recipe, observed=receipt).grain_cache
    assert bound.materialization == "preload" and bound.delivery == "pending"
    assert (bound.prepared_rows, bound.prepared_bytes, bound.offline_records, bound.offline_rows) == (3, 8192, 6, 3)
    assert missing == pending[1]

    cache["math"].update(row_hits=7, row_deliveries=7)
    cache["code"] = dict(
        materialization="streaming", materialization_reason="insufficient_headroom",
        prepared_rows=0, prepared_bytes=0, hits=10, misses=2, row_hits=0, row_deliveries=4,
        offline_records=12, offline_rows=4, offline_media_checks=0,
    )
    hot, cold = plan.explain(**recipe, observed=receipt).grain_cache
    assert hot.delivery == "preload" and hot.row_hits == hot.row_deliveries == 7
    assert cold.delivery == "streaming" and cold.materialization_reason == "insufficient_headroom"
    assert (cold.hits, cold.misses, cold.offline_rows, cold.offline_media_checks) == (10, 2, 4, 0)
    assert bound.row_hits == 0

    # Losing the pool does not erase earlier deliveries in this rank's snapshot.
    cache["math"].update(
        materialization="streaming", materialization_reason="budget_pressure",
        prepared_rows=0, prepared_bytes=0, row_evictions=3, row_deliveries=9,
    )
    mixed, _ = plan.explain(**recipe, observed=receipt).grain_cache
    assert mixed.materialization == "streaming" and mixed.delivery == "mixed"
    assert (mixed.row_hits, mixed.row_deliveries, mixed.row_evictions) == (7, 9, 3)
    assert (plan.to_json(), plan.summary(), plan.recipe_sha256) == before


def test_grain_cache_legacy_or_partial_counts_do_not_imply_delivery(grain_inspection):
    plan, recipe = grain_inspection
    receipt = RuntimeReceipt(rank=0, grain_cache={
        "math": {"coverage": "full", "hits": 30, "row_deliveries": 3},
        "code": {"offline_records": 9, "offline_media_checks": 7, "row_hits": 1},
    })
    records, partial = plan.explain(**recipe, observed=receipt).grain_cache
    assert records.row_hits is None and partial.row_deliveries is None
    assert records.delivery == partial.delivery == "pending"
    assert records.materialization is partial.materialization is None
    # A plan with no source metadata can still explain IDs from the bound reader.
    trace = plan.explain(model=recipe["model"], train=recipe["train"], observed=receipt)
    assert trace.grain_cache == (records, partial)


@pytest.mark.parametrize("cache", [
    [], {"math": []}, {"other": {}}, {"": {}},
    {"math": {"materialization": "full_preload"}}, {"math": {"materialization_reason": 1}},
    {"math": {"materialization": "streaming", "prepared_rows": 1}},
    {"math": {"materialization": "preload", "prepared_bytes": 0}},
    {"math": {"prepared_rows": 0, "prepared_bytes": 42}},
    {"math": {"row_hits": 3, "row_deliveries": 2}},
    {"math": {"offline_rows": -1}}, {"math": {"hits": True}},
])
def test_grain_cache_rejects_inconsistent_worker_observations(grain_inspection, cache):
    plan, recipe = grain_inspection
    with pytest.raises(ValueError, match="grain_cache"):
        plan.explain(**recipe, observed=RuntimeReceipt(rank=0, grain_cache=cache))


def test_restart_preserves_checkpoint_target_and_binds_the_first_update():
    model = make_test_model_config(name="qwen3/8B")
    train = make_test_train_config(seq_len=8, steps=3, scheduler={"warmup_steps": 0})
    cluster = ClusterConfig(gpus_per_node=4)
    checkpoint = _selection() | {"receipt": _digest("seal")}
    plan = preflight(model=model, train=train, cluster=cluster, checkpoint=checkpoint)
    actual = RuntimeReceipt(rank=1, dp=4, token_target=16, checkpoint_receipt=checkpoint["receipt"], update_step=2)
    trace = plan.explain(model=model, train=train, observed=actual)
    assert trace.global_batch_size.resolved == 16
    assert "saved" in trace.global_batch_size.source and trace.global_batch_size.status == "verified"
    for wrong, message in [
        (dict(token_target=32), "global_batch_size"),
        (dict(update_step=1), "update_step"),
        (dict(checkpoint_receipt=_digest("stale")), "checkpoint_receipt"),
    ]:
        with pytest.raises(ValueError, match=message):
            plan.explain(model=model, train=train, observed=replace(actual, **wrong))

    unknown = preflight(model=model, train=train, cluster=cluster, checkpoint={})
    batch = unknown.explain(
        model=model, train=train, observed=RuntimeReceipt(rank=0, token_target=16)
    ).global_batch_size
    assert batch.resolved is None and batch.observed == 16 and batch.status == "pending"


@pytest.mark.parametrize(
    "rows,saved,tokens,source",
    [
        (-1, None, 32 * 128, "trainer DP * train.local_batch_size * train.seq_len * model.num_pp_microbatches"),
        (48, None, 48 * 128, "train.global_batch_size * train.seq_len"),
        (-1, 1024, 1024, "saved Grain token target"),
    ],
    ids=["automatic", "explicit", "saved"],
)
def test_grain_token_target_includes_pipeline_microbatches(rows, saved, tokens, source):
    model = make_test_model_config(name="qwen3/8B", pp=2, num_pp_microbatches=4)
    train = make_test_train_config(seq_len=128, local_batch_size=2, global_batch_size=rows)
    plan = preflight(model=model, train=train, cluster=ClusterConfig(gpus_per_node=8), saved_target=saved)
    actual = RuntimeReceipt(rank=0, token_target=tokens)
    report = plan.explain(model=model, train=train, observed=actual)
    assert report.batch_unit == "input_tokens"
    batch = report.global_batch_size
    assert (batch.requested, batch.resolved, batch.status, batch.source) == (rows, tokens, "verified", source)
    assert report.num_workers.status == "pending"
    with pytest.raises(ValueError, match="input_tokens"):
        plan.explain(model=model, train=train, observed=RuntimeReceipt(rank=0, rows_per_step=32))


def test_preload_rows_include_pipeline_microbatches():
    model = make_test_model_config(name="qwen3/8B", pp=2, num_pp_microbatches=4)
    train = make_test_train_config(data_loading="full_preload", local_batch_size=2)
    plan = preflight(model=model, train=train, cluster=ClusterConfig(gpus_per_node=8))
    actual = RuntimeReceipt(rank=0, rows_per_step=32, num_workers=0)
    report = plan.explain(model=model, train=train, observed=actual)
    assert report.batch_unit == "rows"
    assert (report.global_batch_size.requested, report.global_batch_size.resolved) == (-1, 32)
    assert report.data_loading.requested == report.data_loading.resolved == "full_preload"
    assert report.num_workers.resolved == 0 and not report.grain_pools
    assert report.num_workers.requested is report.num_workers.observed is None
    assert report.grain_cache == ()
    with pytest.raises(ValueError, match="grain_cache"):
        plan.explain(model=model, train=train, observed=replace(actual, grain_cache={}))
    with pytest.raises(ValueError, match="grain_pools"):
        plan.explain(model=model, train=train, observed=replace(actual, grain_pools=[]))
    with pytest.raises(ValueError, match="rows"):
        plan.explain(model=model, train=train, observed=replace(actual, token_target=32))


@pytest.mark.parametrize(
    "mode,cap", [("fixed_draw", 2), ("bounded_refill", 3), ("eligible_groups", None)]
)
def test_rl_batch_explains_sampling_capacity_update_and_runtime_tokens(mode, cap):
    rl = _make_config().model_copy(update={"train": {"global_batch_size": -1, "local_batch_size": 3}})
    if mode == "bounded_refill":
        rl = rl.model_copy(update={"algorithm": {"max_candidate_groups": cap}})
    if mode == "eligible_groups":
        rl = rl.model_copy(update={
            "schedule": AsyncConfig(group_mode=True, stale_policy="drop"),
            "algorithm": {"off_policy_correction": "ppo_clip"},
        })
    cluster = ClusterConfig(gpus_per_node=3)
    plan = preflight(rl=rl, cluster=cluster)
    report = plan.explain(rl=rl)
    assert report.grain_cache == ()
    with pytest.raises(ValueError, match="grain_cache"):
        plan.explain(rl=rl, observed=RuntimeReceipt(rank=0, grain_cache={}))
    assert report.global_batch_size.requested is None
    batch = report.rl_batch
    assert (batch.prompt_groups, batch.group_size, batch.rollout_slots) == (2, 2, 4)
    assert (batch.local_batch_size, batch.tokens_per_microbatch_per_dp_rank) == (3, 6144)
    assert (batch.update_target, batch.max_candidate_groups, batch.optimizer_steps) == (mode, cap, 2)
    assert batch.effective_loss_tokens is None
    receipt = RuntimeReceipt(rank=0, update_step=1, rollout_slots=4, effective_loss_tokens=117)
    assert plan.explain(rl=rl, observed=receipt).rl_batch == replace(batch, effective_loss_tokens=117)
    for invalid in (-1, True, 1.5):
        with pytest.raises(ValueError, match="effective_loss_tokens"):
            plan.explain(rl=rl, observed=replace(receipt, effective_loss_tokens=invalid))
    changes = {"resources": {"max_concurrent_rollouts": 4}}
    if mode == "eligible_groups":
        changes["schedule"] = {"window_size": 3, "max_lookahead_groups": 0}
    if mode != "bounded_refill":
        changes["stream_training"] = StreamTrainingConfig(groups_per_batch=2)
    tuned = rl.model_copy(update=changes)
    assert preflight(rl=tuned, cluster=cluster).explain(rl=tuned).rl_batch == batch


@pytest.mark.parametrize("request_value", [None, -1, 4])
def test_rl_slots_trace_request_to_admitted_value_and_observation(request_value):
    data = _make_config().model_dump()
    if request_value is None:
        data["train"].pop("global_batch_size")
    else:
        data["train"]["global_batch_size"] = request_value
    rl = RLConfig.model_validate(data)
    plan = preflight(rl=rl, cluster=ClusterConfig(gpus_per_node=3))
    inputs = plan.require_valid().inputs
    trace = plan.explain(rl=rl)
    budget = trace.global_batch_size
    assert budget.requested == (4 if request_value == 4 else None)
    assert budget.resolved == inputs.rollout_slots == rl.train.global_batch_size == 4
    assert budget.observed is None and budget.status == "pending"
    assert ("train.global_batch_size" in budget.source) is (request_value == 4)
    assert "num_prompts_per_step" in budget.source and "group_size" in budget.source
    assert inputs.update_target == trace.rl_batch.update_target == "fixed_draw"
    assert inputs.tokens_per_microbatch_per_dp_rank == microbatch_token_capacity(rl.train)

    # An empty draw does not prove the controller used the planned number of slots.
    empty = RuntimeReceipt(rank=0, effective_loss_tokens=0)
    draw = plan.explain(rl=rl, observed=empty)
    assert draw.rl_batch.effective_loss_tokens == 0 and draw.global_batch_size.status == "pending"
    observed = plan.explain(rl=rl, observed=replace(empty, rollout_slots=4)).global_batch_size
    assert observed == replace(budget, observed=4) and observed.status == "verified"
    with pytest.raises(ValueError, match="global_batch_size.*observed=5"):
        plan.explain(rl=rl, observed=replace(empty, rollout_slots=5))


def test_rl_batch_rejects_explicit_conflict_and_stale_mutation_before_planning():
    rl = _make_config()
    with pytest.raises(ValueError, match="global_batch_size must equal"):
        rl.model_copy(update={"algorithm": {"group_size": 4}})
    reset = rl.model_copy(update={"train": {"global_batch_size": -1}, "algorithm": {"group_size": 4}})
    plan = plan_inputs(reset.model, reset.train, dp=2, rl=reset)
    assert plan.rollout_slots == plan.max_candidate_requests == 8
    assert rl.train.global_batch_size == 4
    object.__setattr__(reset.train, "global_batch_size", 4)
    with pytest.raises(ValueError, match="global_batch_size=8"):
        plan_inputs(reset.model, reset.train, dp=2, rl=reset)


def test_rl_rebind_preserves_the_v2_batch_record_and_rejects_changed_slots(tmp_path, monkeypatch):
    rl = _make_config().model_copy(update={"algorithm": {"max_candidate_groups": 3}})
    plan = preflight(rl=rl, cluster=ClusterConfig(gpus_per_node=3))
    wire = json.loads(plan.to_json())
    assert wire["version"] == 2 and wire["recipe_sha256"] == digest(rl.model_dump(mode="json"))
    inputs = wire["candidates"][0]["inputs"]
    assert set(inputs) == {
        "kind",
        "tokens_per_microbatch_per_dp_rank",
        "pending",
        "rows_per_accumulation_group",
        "rows_per_step",
        "gradient_accumulation_steps",
        "microbatches_per_step",
        "prompt_groups",
        "group_size",
        "rollout_slots",
        "nonempty_update_groups",
        "token_target",
        "budget_policy",
        "target_source",
        "rollout_capacity",
        "max_candidate_groups",
        "max_candidate_requests",
    }
    assert inputs["rollout_slots"] == 4 and inputs["max_candidate_requests"] == 6
    path = tmp_path / "plan.json"
    path.write_text(plan.to_json())
    monkeypatch.setenv("TITANINFRA_PLAN", str(path))
    monkeypatch.setenv("NPROC_PER_NODE", "3")
    rebound, sha = bind_report(rl=rl)
    assert sha == wire["sha256"] and rebound.inputs == plan.require_valid().inputs
    assert rebound.inputs.update_target == "bounded_refill"
    assert json.loads(plan.to_json()) == wire

    inputs["rollout_slots"] = inputs["max_candidate_requests"]
    wire.pop("sha256")
    path.write_text(json.dumps({**wire, "sha256": digest(wire)}))
    with pytest.raises(ValueError, match="Worker inputs"):
        bind_report(rl=rl)


def test_rollout_slots_and_trainer_ranks_are_independent_of_generator_capacity():
    rl = _make_config().model_copy(update={"model": {"ep": 2}})
    plan = preflight(rl=rl, cluster=ClusterConfig(gpus_per_node=8), node_counts=[1, 2])
    actual = RuntimeReceipt(rank=1, world_size=2, dp=2, ep=2, rollout_slots=4, num_workers=0)
    report = plan.explain(rl=rl, observed=actual)
    assert report.batch_unit == "rollout_slots" and report.global_batch_size.status == "verified"
    assert report.data_loading.requested is None and report.data_loading.resolved == "rollout"
    assert report.dp.resolved == rl.resources.trainer_gpus == 2 and report.ep.status == "verified"
    assert report.num_workers.resolved == 0 and not report.grain_pools
    assert report.num_workers.status == "pending"
    with pytest.raises(ValueError, match="nodes=2"):
        plan.explain(rl=rl, nodes=2)
    with pytest.raises(ValueError, match="ep"):
        plan.explain(rl=rl, observed=replace(actual, ep=1))


def test_group_rates_distinguish_initial_pre_step_and_actual_update():
    model, _ = _dist_muon_config(1, 8)
    rules = inkling2_loop_settings("Mini").layer_lr_overrides
    train = make_test_train_config(
        data_loading="full_preload",
        optimizer={"name": "MuonAdamW", "muon_lr": 1e-4, "lr": 1e-6, "layer_lr_overrides": rules},
    )
    cluster = ClusterConfig(gpus_per_node=8)
    # This audit is from a legacy MuonAdamW run. Its groups cannot be relabelled as DistMuon.
    grain = train.model_copy(update={"data_loading": "streaming"})
    with pytest.raises(ValueError, match="AdamW.*DistMuon"):
        preflight(model=model, train=grain, cluster=cluster).require_valid()
    plan = preflight(model=model, train=train, cluster=cluster)

    # Columns projected from rank 0 of a loop-step audit. The matched rule
    # comes from parameter ownership. schedule_ratio was computed from lr.
    rank = dict(
        rank=0,
        starting_version=1,
        resulting_version=2,
        optimizer_groups=[
            dict(
                optimizer_index=0,
                group_index=1,
                optimizer_type="Muon",
                initial_lr=5e-5,
                lr=2.7500000000000004e-5,
                actual_step_lr=2.7500000000000004e-5,
                schedule_ratio=0.55,
            ),
            dict(
                optimizer_index=1,
                group_index=0,
                optimizer_type="AdamW",
                initial_lr=1e-6,
                lr=5.5e-7,
                actual_step_lr=5.5e-7,
                schedule_ratio=0.55,
            ),
        ],
    )
    groups = tuple(
        OptimizerGroupReceipt(
            optimizer_type=row["optimizer_type"],
            optimizer_index=row["optimizer_index"],
            group_index=row["group_index"],
            rule=rule,
            initial_lr=row["initial_lr"],
            lr=row["lr"],
            actual_step_lr=row["actual_step_lr"],
        )
        for row, rule in zip(rank["optimizer_groups"], (next(iter(rules)), None), strict=True)
    )
    actual = RuntimeReceipt(rank=rank["rank"], update_step=rank["resulting_version"], optimizer_groups=groups)
    report = plan.explain(model=model, train=train, observed=actual)
    bound = {rate.optimizer_type: rate for rate in report.learning_rates if rate.receipt}
    assert (report.rank, report.update_step) == (0, 2)
    assert bound["Muon"].initial_lr.requested == 1e-4 and bound["Muon"].initial_lr.resolved == 5e-5
    assert bound["AdamW"].initial_lr.resolved == 1e-6
    assert bound["AdamW"].initial_lr.source == "train.optimizer.lr"
    assert (
        bound["Muon"].initial_lr.source
        == f"train.optimizer.muon_lr * train.optimizer.layer_lr_overrides[{next(iter(rules))!r}]"
    )
    assert all(rate.initial_lr.status == "verified" and rate.step_lr.status == "pending" for rate in bound.values())
    assert bound["Muon"].step_lr.observed == groups[0].actual_step_lr
    assert all(rate.initial_lr.status == "pending" for rate in report.learning_rates if not rate.receipt)

    # Only an independent scheduler reading for the same group and update
    # can verify the observed rate. Exercise that path with a test value.
    muon = replace(groups[0], scheduler_lr=5e-5 * 0.55)
    verified = plan.explain(model=model, train=train, observed=replace(actual, optimizer_groups=(muon,)))
    assert next(rate for rate in verified.learning_rates if rate.receipt).step_lr.status == "verified"
    for wrong, message in [
        (dict(update_step=None), "update_step"),
        (dict(optimizer_groups=(muon, muon)), "duplicate"),
        (dict(optimizer_groups=(replace(muon, initial_lr=1e-4),)), "initial_lr"),
        (dict(optimizer_groups=(replace(muon, actual_step_lr=1e-4),)), "actual_step_lr"),
        (dict(optimizer_groups=(replace(muon, scheduler_lr=1e-4),)), "scheduler"),
        (dict(optimizer_groups=(replace(muon, rule="missing"),)), "rule"),
    ]:
        with pytest.raises(ValueError, match=message):
            plan.explain(model=model, train=train, observed=replace(actual, **wrong))


def test_dist_muon_uses_its_own_group_and_rejects_a_muon_receipt():
    model, train = _dist_muon_config(2, 4)
    plan = preflight(model=model, train=train, cluster=ClusterConfig(gpus_per_node=8))
    group = OptimizerGroupReceipt(optimizer_index=0, group_index=0, optimizer_type="Inkling2DistMuon", initial_lr=5e-6)
    actual = RuntimeReceipt(rank=0, update_step=1, optimizer_groups=(group,), dp_replicate=2, dp_shard=4, ep=4)
    report = plan.explain(model=model, train=train, observed=actual)
    assert report.dp.resolved == 8 and report.ep.resolved == 4
    assert report.global_batch_size.resolved == 8 * 512
    assert report.num_workers.requested is None and report.num_workers.status == "pending"
    assert next(rate for rate in report.learning_rates if rate.receipt).initial_lr.status == "verified"
    assert report.dist_muon.layout == "loop"
    assert report.dist_muon.ns_backend == "titaninfra"
    assert report.dist_muon.compile_ns is False
    assert next(rate for rate in report.learning_rates if rate.receipt).optimizer_type == "DistMuon"
    with pytest.raises(ValueError, match="optimizer type"):
        plan.explain(
            model=model,
            train=train,
            observed=replace(actual, optimizer_groups=(replace(group, optimizer_type="Muon"),)),
        )


def test_dist_muon_rate_receipts_bind_the_effective_layout_even_when_compile_is_omitted():
    model, train = _dist_muon_config(2, 4)
    raw = train.model_dump()
    raw["optimizer"].pop("dist_muon_compile_ns", None)
    train = type(train).model_validate(raw)
    plan = preflight(model=model, train=train, cluster=ClusterConfig(gpus_per_node=8))
    group = OptimizerGroupReceipt(
        optimizer_index=0, group_index=0, optimizer_type="DistMuon", initial_lr=5e-6,
        dist_muon_layout="loop", ns_backend="titaninfra", compile_ns=False, ns_dtype="bf16",
    )

    def explain(**updates):
        actual = RuntimeReceipt(rank=0, update_step=1, optimizer_groups=(replace(group, **updates),))
        return plan.explain(model=model, train=train, observed=actual)

    for name in ("DistMuon", "Inkling2DistMuon", "_ForeachInkling2DistMuon"):
        report = explain(optimizer_type=name)
        assert next(rate for rate in report.learning_rates if rate.receipt).optimizer_type == "DistMuon"
        assert "dist_muon_compile_ns" not in report.compilation.compile_cache.eligible_regions
    for field, value in (
        ("optimizer_type", "KimiVLDistMuon"),
        ("dist_muon_layout", "mla_kda"),
        ("ns_backend", "torchtitan"),
        ("compile_ns", True),
        ("ns_dtype", "fp32"),
    ):
        with pytest.raises(ValueError, match=field):
            explain(**{field: value})


def test_k3_one_matrix_rate_does_not_suppress_loop_layer_multipliers():
    from titaninfra.config._dist_muon import resolve_dist_muon
    from titaninfra.planning.resolution import _rates

    rule = r"layers\.6\."
    loop, sft = _dist_muon_config(2, 4)
    sft = sft.model_copy(update={"optimizer": {"layer_lr_overrides": {rule: 0.5}}})
    k3 = make_test_model_config(name="kimi_k3/debugmodel")
    preload = make_test_train_config(
        data_loading="full_preload",
        optimizer={"name": "DistMuon", "dist_muon_compile_ns": False, "layer_lr_overrides": {rule: 0.5}},
    )
    grain = preload.model_copy(update={"data_loading": "streaming"})
    with pytest.raises(ValueError, match="MLA/KDA.*without custom groups"):
        preflight(model=k3, train=grain, cluster=ClusterConfig(gpus_per_node=8)).require_valid()
    for model, train, expected in ((loop, sft, {"DistMuon", "AdamW"}), (k3, preload, {"AdamW"})):
        choice = resolve_dist_muon(train, model)
        rates = _rates(train, (), value_head_multiplier=None, dist_muon=choice)
        assert {rate.optimizer_type for rate in rates if rate.rule == rule} == expected
        assert all(rate.multiplier == 0.5 for rate in rates if rate.rule == rule)


def test_reordered_layer_rules_are_a_different_recipe():
    model = make_test_model_config(name="qwen3/8B")
    rules = {r"layers\.0\.": 0.5, "attention": 0.2}
    train = make_test_train_config(optimizer={"layer_lr_overrides": rules})
    plan = preflight(model=model, train=train, cluster=ClusterConfig(gpus_per_node=2))
    assert plan.require_valid().inputs.kind == "grain"
    rates = plan.explain(model=model, train=train).learning_rates
    assert [(rate.rule, rate.initial_lr.resolved) for rate in rates if rate.rule is not None] == [
        (rule, train.optimizer.lr * scale) for rule, scale in rules.items()
    ]
    reordered = train.model_copy(
        update={
            "optimizer": train.optimizer.model_copy(update={"layer_lr_overrides": dict(reversed(list(rules.items())))})
        }
    )
    with pytest.raises(ValueError, match="Recipe differs"):
        plan.explain(model=model, train=reordered)


def test_old_preflight_plan_is_rejected_before_launch_even_with_a_valid_checksum(tmp_path):
    model = make_test_model_config(name="qwen3/8B")
    plan = preflight(model=model, train=make_test_train_config(), cluster=ClusterConfig(gpus_per_node=2))
    old = json.loads(plan.to_json())
    old.pop("sha256")
    old["version"] = 1
    path = tmp_path / "prior.json"
    path.write_text(json.dumps({**old, "sha256": digest(old)}))
    with pytest.raises(ValueError, match="version.*Regenerate"):
        admit(path, nodes="1", gpus_per_node=2)


def test_screened_image_budget_limits_draws_not_committed_updates(tmp_path):
    from recipes.inkling2_mini.grpo import geometry3k_config

    recipe = geometry3k_config(
        path="/training", train_ids=[f"geometry3k:train:{i}" for i in range(8)], output=str(tmp_path)
    )
    plan = preflight(rl=recipe, cluster=ClusterConfig(gpus_per_node=8))
    assert plan.require_valid().inputs.draw_limit == 2
    assert "draw_limit" not in json.loads(plan.to_json())["candidates"][0]["inputs"]
    batch = plan.explain(rl=recipe).rl_batch
    assert batch.draw_limit == 2 and batch.optimizer_steps is None
    assert batch.rollout_slots == 16
