"""Inspect existing plan and worker data without starting a trainer or enabling logging."""

import json
from dataclasses import FrozenInstanceError, replace

import pytest

from tests.conftest import make_test_model_config, make_test_train_config
from tests.rl.public_config_fixtures import _make_config
from tests.test_preflight_mini_grain import _dist_muon_config
from tests.test_preflight_recovery import _digest, _selection
from titaninfra.config import AsyncConfig, ClusterConfig, StreamTrainingConfig, inkling2_loop_settings, preflight
from titaninfra.planning.admission import admit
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

    # Project the loader's output.state["grain"] from engine.grain.manifest.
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
    assert after.global_batch_size.status == after.num_workers.status == after.data_loading.status == "verified"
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
        num_workers=0,
        recipe_sha256="0" * 64,
        rank=4,
    ).items():
        with pytest.raises(ValueError, match=field):
            plan.explain(model=model, train=train, nodes=2, observed=replace(actual, **{field: wrong}))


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


def test_preload_rows_include_pipeline_microbatches():
    model = make_test_model_config(name="qwen3/8B", pp=2, num_pp_microbatches=4)
    train = make_test_train_config(data_loading="full_preload", local_batch_size=2)
    plan = preflight(model=model, train=train, cluster=ClusterConfig(gpus_per_node=8))
    actual = RuntimeReceipt(rank=0, rows_per_step=32, num_workers=0)
    report = plan.explain(model=model, train=train, observed=actual)
    assert report.batch_unit == "rows"
    assert (report.global_batch_size.requested, report.global_batch_size.resolved) == (-1, 32)
    assert report.data_loading.requested == report.data_loading.resolved == "full_preload"
    assert report.num_workers.requested is None and report.num_workers.status == "verified"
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


def test_rollout_slots_and_trainer_ranks_are_independent_of_generator_capacity():
    rl = _make_config().model_copy(update={"model": {"ep": 2}})
    plan = preflight(rl=rl, cluster=ClusterConfig(gpus_per_node=8), node_counts=[1, 2])
    actual = RuntimeReceipt(rank=1, world_size=2, dp=2, ep=2, rollout_slots=4, num_workers=0)
    report = plan.explain(rl=rl, observed=actual)
    assert report.batch_unit == "rollout_slots" and report.global_batch_size.status == "verified"
    assert report.data_loading.requested is None and report.data_loading.resolved == "rollout"
    assert report.dp.resolved == rl.resources.trainer_gpus == 2 and report.ep.status == "verified"
    assert report.num_workers.status == "verified"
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
    plan = preflight(model=model, train=train, cluster=ClusterConfig(gpus_per_node=8))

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
    assert report.num_workers.requested == 0
    assert next(rate for rate in report.learning_rates if rate.receipt).initial_lr.status == "verified"
    with pytest.raises(ValueError, match="optimizer type"):
        plan.explain(
            model=model,
            train=train,
            observed=replace(actual, optimizer_groups=(replace(group, optimizer_type="Muon"),)),
        )


def test_reordered_layer_rules_are_a_different_recipe():
    model = make_test_model_config(name="qwen3/8B")
    rules = {r"layers\.0\.": 0.5, "attention": 0.2}
    train = make_test_train_config(data_loading="full_preload", optimizer={"layer_lr_overrides": rules})
    plan = preflight(model=model, train=train, cluster=ClusterConfig(gpus_per_node=2))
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
