"""Offline checks using Grain v3 loader state and StepPlan fields, without loading DCP shards."""

import json
from copy import deepcopy
from dataclasses import FrozenInstanceError, asdict
from hashlib import sha256
from types import MappingProxyType

import pytest

from tests.conftest import make_test_model_config, make_test_train_config
from titaninfra.data.elastic_plan import Cursor, PackedRow, StepPlan, place_rows
from titaninfra.planning.recovery import plan_recovery


def _encoded(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _digest(data):
    return sha256(_encoded(data)).hexdigest()


def _seal(data):
    for obj in (data["planner"], data):
        obj["checksum"] = _digest({k: v for k, v in obj.items() if k != "checksum"})
    return data


def _data(*, mode="strict", policy="exact", step=1, steps=3):
    # The loader's _encode() snapshots planner progress independently of the trainer DP.
    cursor = asdict(Cursor(step=step, offset=2 * step, last_row_id=2 * step - 1))
    anchor = None
    if step:
        previous = {"cursor": asdict(Cursor(step=step - 1, offset=2 * step - 2, last_row_id=2 * step - 3))}
        digest = _digest(["step", step - 1])
        anchor = dict(previous=previous, step_digest=digest, binding=_digest((previous, digest)))
    planner = dict(
        cursor=cursor,
        key=_digest(["grain-v2", mode, steps]),
        target=16,
        trained={"text": [16 * step, 16 * step, 0]},
        anchor=anchor,
    )
    data = dict(version=3, size=8, steps=steps, mode=mode, planner=planner, terminal=None)
    if policy != "exact":
        data["budget_policy"] = policy
    return _seal(data)


def _selection():
    data = _data()
    info = dict(
        step=1,
        calibration=0,
        end=3,
        dp=2,
        source_mesh={"dp_shard": 2, "dp_replicate": 1, "ep": 1},
        plan=_digest(data),
        next=_digest(["realized", 1]),
    )
    return {"data": data, "info": info}


def _next():
    return StepPlan(
        1,
        (
            PackedRow(2, "text", _digest(2), 8, 8, 0),
            PackedRow(3, "text", _digest(3), 5, 5, 0, visual_patches=80),
            PackedRow(4, "text", _digest(4), 3, 3, 0, segment_squares=9),
        ),
    )


def _plan(checkpoint, *, dp=4, next_step=None, **options):
    model = make_test_model_config(name="qwen3/8B")
    train = make_test_train_config(**{"seq_len": 8, **options})
    return plan_recovery(model, train, dp=dp, checkpoint=checkpoint, next_step=next_step)


def test_resize_changes_only_grid_and_preserves_original_snapshot():
    selection = _selection()
    step = _next()
    supplied = asdict(step)
    before = deepcopy((selection, supplied))
    plans = [_plan(MappingProxyType(selection), dp=dp, next_step=supplied) for dp in (2, 4)]
    for dp, plan in zip((2, 4), plans, strict=True):
        assert (plan.saved_dp, plan.saved_target, plan.step, plan.cursor) == (2, 16, 1, (1, 0, 2, 1))
        assert plan.plan_key == selection["data"]["planner"]["key"]
        assert plan.row_indices == place_rows(step, dp=dp)
        assert any("replay" in message for message in plan.pending)
        assert json.loads(json.dumps(asdict(plan)))["saved_target"] == 16
    assert plans[0].row_indices != plans[1].row_indices
    assert (selection, supplied) == before
    with pytest.raises(FrozenInstanceError):
        plans[0].saved_target = 32


def test_grain_header_binds_constant_schedule_and_deterministic_seed():
    selected = _selection()
    settings = dict(
        scheduler={"name": "constant", "warmup_ratio": 0.5},
        deterministic_training=True,
        seed=0,
    )
    scheduler = dict(warmup_steps=1, decay_type="cosine", decay_ratio=None, min_lr_factor=1.0, total_steps=None)
    schedule = dict(
        end=3,
        calibration=0,
        recipe=[1e-4, "constant", 0.1, 0.9, 0.95, 1e-8, 0.1, 1.0, "fp32"],
        scheduler=scheduler,
        deterministic_training={"seed": 0},
    )
    selected["info"]["schedule"] = schedule
    before = deepcopy(selected)
    assert _plan(selected, **settings).step == 1
    assert selected == before
    for field, changed in dict(warmup_steps=2, min_lr_factor=0.1, total_steps=4, decay_type="constant").items():
        selected["info"]["schedule"] = schedule | {"scheduler": scheduler | {field: changed}}
        with pytest.raises(ValueError, match=f"schedule.scheduler.{field}"):
            _plan(selected, **settings)
    changes = dict(end=4, calibration=1, deterministic_training={"seed": False}, grain_trim_alignment=128)
    for field, changed in changes.items():
        selected["info"]["schedule"] = schedule | {field: changed}
        with pytest.raises(ValueError, match=f"schedule.{field}"):
            _plan(selected, **settings)
    selected["info"]["schedule"] = {key: value for key, value in schedule.items() if key != "deterministic_training"}
    with pytest.raises(ValueError, match="deterministic_training"):
        _plan(selected, **settings)


def test_grain_partial_schedule_defers_only_unknown_warmup_and_checks_known_inputs():
    opts = dict(scheduler={"warmup_ratio": 0.25})
    info = {"schedule": {"scheduler": {"warmup_steps": 2, "decay_type": "cosine"}}}
    plan = _plan({"info": info}, **opts)
    assert any("warmup ratio" in reason for reason in plan.pending)
    info["schedule"]["scheduler"]["decay_type"] = "linear"
    with pytest.raises(ValueError, match="scheduler.decay_type"):
        _plan({"info": info}, **opts)
    info["schedule"]["scheduler"] = {"warmup_steps": 1}
    with pytest.raises(ValueError, match="warmup_steps"):
        _plan({"info": info}, steps=8, **opts)


@pytest.mark.parametrize("section,field", [("info", "step"), ("train_state", "step"), ("lr_scheduler", "last_epoch")])
def test_explicit_horizon_rejects_late_steps_even_without_a_schedule(section, field):
    with pytest.raises(ValueError, match="exceeds the training horizon"):
        _plan({section: {field: 4}}, steps=3)


def test_grain_pending_horizon_never_hides_an_invalid_step_or_reordered_rates():
    with pytest.raises(ValueError, match="train.steps"):
        _plan({"info": {"end": 9}}, steps=3)
    for invalid in (-1, True, "3"):
        schedule = {"scheduler": {"warmup_steps": invalid}}
        with pytest.raises(ValueError, match="scheduler.warmup_steps"):
            _plan({"info": {"schedule": schedule}}, scheduler={"warmup_ratio": 0.5})
    rates = {"layers.6": 0.5, "layers": 0.25}
    rules = [[key, value] for key, value in rates.items()]
    checkpoint = {"info": {"schedule": {"layer_lr_overrides": rules}}}
    assert _plan(checkpoint, optimizer={"layer_lr_overrides": rates}).pending
    rules.reverse()
    with pytest.raises(ValueError, match="layer_lr_overrides"):
        _plan(checkpoint, optimizer={"layer_lr_overrides": rates})


def test_grain_header_keeps_trim_and_chunk_policy_on_resize():
    train = make_test_train_config(seq_len=512, chunked_loss=True, loss_num_chunks=4, grain_trim_alignment=128)
    model = make_test_model_config(name="qwen3/8B")
    schedule = {
        "grain_trim_alignment": 128,
        "recipe": [1e-4, "cosine", 0.1, 0.9, 0.95, 1e-8, 0.1, 1.0, "fp32", {"loss_num_chunks": 4}],
    }
    inputs = dict(dp=8, checkpoint={"info": {"schedule": schedule}})
    assert plan_recovery(model, train, **inputs).pending
    with pytest.raises(ValueError, match="grain_trim_alignment"):
        plan_recovery(model, train.model_copy(update={"grain_trim_alignment": 256}), **inputs)
    with pytest.raises(ValueError, match="schedule.recipe"):
        plan_recovery(model, train.model_copy(update={"loss_num_chunks": 2}), **inputs)


def test_dcp_loader_bytes_reconcile_training_and_scheduler_steps_without_unpickling():
    selection = _selection()
    state = {
        "dataloader": {"data_plan": _encoded(selection["data"])},
        "train_state": {"step": 1},
        "lr_scheduler": {"last_epoch": 1},
        "grain": {"snapshot": b"opaque binary state"},
    }
    plan = _plan(state)
    assert (plan.step, plan.saved_target, plan.saved_dp, plan.row_indices) == (1, 16, None, None)
    assert any("next_step" in check for check in plan.pending)
    state["lr_scheduler"]["last_epoch"] = 2
    with pytest.raises(ValueError, match="last_epoch"):
        _plan(state)


@pytest.mark.parametrize("checkpoint", [None, {}, {"info": {"step": 1}}, {"planner": {"target": 16}}])
def test_incomplete_metadata_leaves_cursor_and_placement_pending(checkpoint):
    result = _plan(checkpoint)
    assert result.cursor is result.row_indices is None
    assert any("cursor" in item for item in result.pending)


def test_logical_budget_and_optimizer_constrain_resize():
    selection = _selection()
    assert _plan(selection, global_batch_size=2).saved_target == 16
    with pytest.raises(ValueError, match="global_batch_size=-1"):
        _plan(selection, global_batch_size=4)
    with pytest.raises(ValueError, match="muon_gather_mode=False.*dp=2"):
        _plan(selection, optimizer={"name": "MuonAdamW"})
    assert _plan(selection, dp=2, optimizer={"name": "MuonAdamW"}).saved_dp == 2
    with pytest.raises(ValueError, match="train.seq_len"):
        _plan(selection, seq_len=16)
    with pytest.raises(ValueError, match="train.steps"):
        _plan(selection, steps=10)
    with pytest.raises(ValueError, match="train.grain_budget_policy"):
        _plan(selection, grain_budget_policy="cumulative")


@pytest.mark.parametrize("fault", ["checksum", "plan", "step", "source_mesh", "world_size", "anchor", "trained"])
def test_conflicts_are_rejected_even_if_inner_state_is_resealed(fault):
    selection = _selection()
    info, data = selection["info"], selection["data"]
    if fault == "checksum":
        data["planner"]["target"] += 1
    elif fault == "plan":
        info["plan"] = _digest("another checkpoint")
    elif fault == "step":
        info["step"] += 1
    elif fault == "source_mesh":
        info["source_mesh"]["dp_shard"] = 4
    elif fault == "world_size":
        info["world_size"] = 3
    else:
        if fault == "anchor":
            data["planner"]["anchor"]["step_digest"] = _digest("another transition")
        else:
            data["planner"]["trained"]["text"] = [15, 15, 0]
        info["plan"] = _digest(_seal(data))
    with pytest.raises(ValueError, match="checkpoint"):
        _plan(selection)


@pytest.mark.parametrize("field", ["step", "digest", "global_loss_tokens", "row_id", "stream_id", "input_tokens"])
def test_stale_next_step_is_rejected(field):
    step = asdict(_next())
    if field in step:
        step[field] = 9
    else:
        step["rows"][0][field] = "other" if field == "stream_id" else 9
    with pytest.raises(ValueError, match="next_step"):
        _plan(_selection(), next_step=step)


def test_cumulative_prefix_uses_whole_row_tolerance_and_terminal_seal():
    data = _data(mode="infinite", policy="cumulative")
    args = dict(grain_end_policy="infinite", grain_budget_policy="cumulative")
    data["planner"]["trained"]["text"] = [12, 12, 1]
    assert _plan(_seal(data), **args).saved_target == 16
    data["planner"]["trained"]["text"] = [20, 20, 1]
    with pytest.raises(ValueError, match="logical budget"):
        _plan(_seal(data), **args)

    end = _data(step=3)
    info = {"step": 3, "next": _digest(["end", 3, None])}
    assert _plan({"data": end, "info": info}).step == 3
    with pytest.raises(ValueError, match="exceeds the saved horizon"):
        _plan(end, next_step=asdict(_next()))
    info["next"] = _digest("stale")
    with pytest.raises(ValueError, match="terminal audit"):
        _plan({"data": end, "info": info})


def test_two_phase_recovery_selects_the_active_cursor():
    args = dict(grain_budget_policy="cumulative", moe_bias_schedule={"calibration_steps": 2})
    prefix = _data(mode="infinite", policy="cumulative", step=1, steps=2)
    main = _data(policy="cumulative", step=0)
    checkpoint = {"calibration": prefix, "main": main}
    plan = _plan(checkpoint, **args)
    assert (plan.step, plan.cursor) == (1, (1, 0, 2, 1))
    checkpoint["main"] = _data(policy="cumulative", step=1)
    with pytest.raises(ValueError, match="phase cursors"):
        _plan(checkpoint, **args)
    checkpoint["calibration"] = _data(mode="infinite", policy="cumulative", step=2, steps=2)
    plan = _plan(checkpoint, **args)
    assert (plan.step, plan.cursor) == (3, (1, 0, 2, 1))


def test_partial_step_preserves_known_progress_and_still_rejects_conflicts():
    checkpoint = {"data": {"planner": {"cursor": {"step": 2}}}, "info": {"step": 2}}
    plan = _plan(checkpoint)
    assert plan.step == 2 and plan.cursor is plan.row_indices is None
    checkpoint["info"]["step"] = 1
    with pytest.raises(ValueError, match="checkpoint.info.step"):
        _plan(checkpoint)
    selection = _selection()
    selection["data"] = MappingProxyType(selection["data"])
    plan = _plan(selection, next_step={"step": 1})
    assert plan.row_indices is None
    assert any("next_step.rows" in item for item in plan.pending)


def test_cursor_and_epoch_must_reconcile_even_with_valid_checksums():
    data = _data()
    data["planner"]["state"] = {"epoch": 1}
    with pytest.raises(ValueError, match="cursor.epoch"):
        _plan(_seal(data))
    data["planner"]["state"]["epoch"] = 0
    data["planner"]["cursor"].update(offset=1, last_row_id=0)
    with pytest.raises(ValueError, match="last_row_id"):
        _plan(_seal(data))


def test_finite_cumulative_uses_the_saved_total_instead_of_an_exact_step_target():
    data = _data(policy="cumulative")
    data["finite_budget"] = [42, 8]
    data["planner"]["trained"]["text"] = [14, 12, 2]
    assert _plan(_seal(data), grain_budget_policy="cumulative").saved_target == 16
    data["planner"]["trained"]["text"] = [10, 10, 2]
    assert _plan(_seal(data), grain_budget_policy="cumulative").saved_target == 16
    data["planner"]["trained"]["text"] = [9, 9, 2]
    with pytest.raises(ValueError, match="logical budget"):
        _plan(_seal(data), grain_budget_policy="cumulative")


@pytest.mark.parametrize("raw", [b"{", b"{}", b"[]"])
def test_broken_dcp_loader_bytes_are_never_treated_as_missing_metadata(raw):
    with pytest.raises(ValueError, match="data_plan"):
        _plan({"data_plan": raw})


def test_cycle_resume_checks_whole_text_rows_before_resize():
    data = _data(mode="cycle")
    opts = dict(grain_end_policy="cycle", steps=3)
    good = StepPlan(1, tuple(PackedRow(i, "text", _digest(i), 8, 8, 0) for i in (2, 3)))
    for dp in (1, 4):
        assert _plan(data, dp=dp, next_step=asdict(good), **opts).row_indices == place_rows(good, dp=dp)
    # Both plans have 16 input tokens and freshly computed digests. Only the first has two full rows.
    with pytest.raises(ValueError, match="next_step.rows.*cycle text"):
        _plan(data, next_step=asdict(_next()), **opts)
    for losses, trajectories, patches in ((7, 0, 0), (8, 1, 0), (8, 0, 1)):
        row = PackedRow(3, "text", _digest(3), 8, losses, trajectories, visual_patches=patches)
        bad = StepPlan(1, (good.rows[0], row))
        with pytest.raises(ValueError, match="next_step.rows.*cycle text"):
            _plan(data, next_step=asdict(bad), **opts)
    # A missing cursor defers placement but cannot hide a known target conflict.
    partial = {"planner": {"target": 16}}
    assert _plan(partial, next_step=asdict(good), **opts).row_indices is None
    with pytest.raises(ValueError, match="global_input_tokens.*logical budget"):
        _plan(partial, next_step=asdict(StepPlan(1, good.rows[:1])), **opts)
    data["planner"]["trained"] = {"text": [7, 7, 0], "other": [9, 9, 0]}
    with pytest.raises(ValueError, match="planner.trained.*cycle text"):
        _plan(_seal(data), **opts)


def test_finite_resume_checks_horizon_and_longest_row_even_when_total_tokens_fit():
    data = _data(policy="cumulative")
    data["finite_budget"] = [42, 7]
    data["planner"]["trained"]["text"] = [14, 12, 2]
    good = StepPlan(1, tuple(PackedRow(i, "text", _digest(i), 7, 6, 1) for i in (2, 3)))
    opts = dict(grain_budget_policy="cumulative")
    assert _plan(_seal(data), next_step=asdict(good), **opts).row_indices == place_rows(good, dp=4)
    with pytest.raises(ValueError, match="next_step.rows.*longest row"):
        _plan(data, next_step=asdict(_next()), **opts)
    data["steps"] = 4
    data["planner"]["trained"]["text"] = [11, 10, 2]
    with pytest.raises(ValueError, match="finite_budget.*horizon"):
        _plan(_seal(data), **opts)
