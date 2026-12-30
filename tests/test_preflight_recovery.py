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


def _plan(checkpoint, *, dp=4, next_step=None, streams=None, **options):
    model = make_test_model_config(name="qwen3/8B")
    train = make_test_train_config(**{"seq_len": 8, **options})
    return plan_recovery(model, train, dp=dp, checkpoint=checkpoint, next_step=next_step, streams=streams)


@pytest.mark.parametrize("matrix_adapter", [None, "loop"])
def test_grain_ep_header_follows_the_loader_independently_of_dist_muon(monkeypatch, matrix_adapter):
    from tests.test_preflight_mini_grain import _model, _train
    from titaninfra.config import _decoder
    from titaninfra.planning.recovery import _source_dp

    # Neither removing the Loop matrix adapter nor adding it to a generic
    # expert model changes the AdamW loader's historical EP field.
    monkeypatch.setattr(_decoder, "dist_muon_layout", lambda _: matrix_adapter)
    header = {"end": 20, "calibration": 0, "scheduler": {}, "recipe": []}
    info = {"dp": 8, "schedule": header, "source_mesh": {"dp_replicate": 1, "dp_shard": 8, "ep": 8}}
    assert _source_dp(info, _model(), _train(), 16, []) == 8

    generic = make_test_model_config(
        name="qwen3/30B-A3B_titaninfra", ep=8, ep_backend="deepep", ac_mode="selective", attn_mask_type="block_causal"
    )
    train = make_test_train_config(
        global_batch_size=8, seq_len=2048, grain_end_policy="infinite", steps=20, scheduler={"warmup_steps": 0}
    )
    with pytest.raises(ValueError, match="expert_parallel_degree"):
        _source_dp(info, generic, train, 8, [])
    declared = info | {"schedule": header | {"expert_parallel_degree": 8}}
    assert _source_dp(declared, generic, train, 8, []) == 8


def test_loop_recovery_resolves_omitted_options_against_the_saved_eager_recipe():
    from tests.test_preflight_mini_grain import _dist_muon_config
    from titaninfra.config._dist_muon import muon_recipe
    from titaninfra.planning.recovery import _source_dp

    model, explicit = _dist_muon_config(2, 4)
    raw = explicit.model_dump()
    for key in ("dist_muon_compile_ns", "muon_include_router", "muon_gather_mode"):
        raw["optimizer"].pop(key, None)
    train = type(explicit).model_validate(raw)
    header = {"layout": "mini-hsdp2x4-ep4-full-matrix-v1", "compile_ns": False, "muon": muon_recipe(explicit)}
    info = {"dp": 8, "schedule": {"mini_dist_muon": header}}
    pending = []
    assert _source_dp(info, model, train, 8, pending) == 8
    assert not pending
    for field, value in (("compile_ns", True), ("ns_backend", "torchtitan")):
        with pytest.raises(ValueError, match=field):
            _source_dp({"dp": 8, "schedule": {"mini_dist_muon": header | {field: value}}}, model, train, 8, [])
    partial = {
        "mini_dist_muon": {"layout": header["layout"]}, "end": 20, "calibration": 0, "scheduler": {}, "recipe": [],
    }
    with pytest.raises(ValueError, match="incomplete"):
        _source_dp({"dp": 8, "schedule": partial}, model, train, 8, [])


def test_grain_builtin_mtp_objective_is_part_of_the_resume_recipe():
    from titaninfra.config import MTPConfig
    from titaninfra.config._grain_schedule import schedule_recipe
    from titaninfra.planning.recovery import _check_schedule

    base = make_test_train_config()
    train = make_test_train_config(mtp=MTPConfig(mtp_scale=0.25))
    recipe = schedule_recipe(train)
    assert recipe == [*schedule_recipe(base), {"builtin_mtp_scale": 0.25}]
    _check_schedule({"recipe": recipe}, train, 3, 0, [])
    for other in (base, make_test_train_config(mtp=MTPConfig(mtp_scale=0.125))):
        with pytest.raises(ValueError, match="schedule.recipe"):
            _check_schedule({"recipe": recipe}, other, 3, 0, [])
        with pytest.raises(ValueError, match="schedule.recipe"):
            _check_schedule({"recipe": schedule_recipe(other)}, train, 3, 0, [])


def test_pipeline_replay_reserves_whole_groups_and_binds_the_saved_schedule():
    from titaninfra.planning.recovery import _place, _source_dp

    model = make_test_model_config(name="qwen3/8B", pp=2, num_pp_microbatches=4, pipeline_parallel_schedule="GPipe")
    train = make_test_train_config(seq_len=8)
    saved = _selection()
    stages = [[["layers.0.weight"]], [["layers.1.weight"]]]
    layout = dict(
        tp=1, pp=2, cp=1, num_pp_microbatches=4, pipeline_parallel_schedule="GPipe",
        enable_sequence_parallel=model.enable_sequence_parallel, stages=stages,
    )
    info = saved["info"] | {"world_size": 4, "schedule": {"model_parallel": layout}}
    pending = []
    assert _source_dp(info, model, train, 2, pending) == 2
    assert any("stage" in item for item in pending)
    cursor = Cursor(**saved["data"]["planner"]["cursor"])
    grid, digest = _place(asdict(_next()), saved["data"], cursor, 16, 16, train, 2, [], pipeline_microbatches=4)
    assert grid == place_rows(_next(), dp=2, pipeline_microbatches=4)
    assert digest == _next().digest and all(len(rank) == 4 for rank in grid)
    for drift in (
        {"tp": True}, {"cp": 2}, {"pp": 1}, {"num_pp_microbatches": 1},
        {"pipeline_parallel_schedule": "1F1B"}, {"enable_sequence_parallel": not model.enable_sequence_parallel},
        {"stages": stages[:1]}, {"stages": [[[]], [[]]]}, {"stages": [stages[0], stages[0]]},
        {"stages": [stages[0], [*stages[1], ["norm.weight"]]]},
    ):
        with pytest.raises(ValueError, match="model_parallel"):
            _source_dp(info | {"schedule": {"model_parallel": layout | drift}}, model, train, 2, [])
    with pytest.raises(ValueError, match="world_size"):
        _source_dp(info | {"world_size": 8}, model, train, 2, [])
    with pytest.raises(ValueError, match="model_parallel"):
        _source_dp(info, make_test_model_config(name="qwen3/8B"), train, 2, [])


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


def _paired_record_snapshot():
    data = _data(policy="cumulative")

    def point(step):
        used = step * 4
        return dict(
            cursor=asdict(Cursor(step=step, offset=used, last_row_id=used - 1)),
            trained={"chat": [4 * used, 2 * used, used]}, state={"positions": {"chat": [used, 0]}},
            started={"chat": used}, prefix={"chat": 0},
        )

    anchor = data["planner"]["anchor"]
    anchor["previous"] = point(0)
    anchor["binding"] = _digest((anchor["previous"], anchor["step_digest"]))
    data["planner"].update(point(1), target=32)
    data.update(
        record_batch_size=4, weighted=True, streams=["chat"], finite_budget=[48, 8], visual=[None, 1, False],
        occurrences={"chat": dict(admitted=12, trained=4, pending=8, calibration=0, dropped=0, partial_tokens=0)},
    )
    model = make_test_model_config(name="qwen3/debugmodel", attn_mask_type="block_causal")
    train = make_test_train_config(
        seq_len=8, local_batch_size=2, global_batch_size=4, grain_budget_policy="cumulative", shuffle=False,
    )
    rows = tuple(PackedRow(i, "chat", _digest(i), 4, 2, 1, 16, 0) for i in range(4, 8))
    return model, train, {"data": _seal(data), "info": {"dp": 2, "record_layout": "pairs-v1"}}, asdict(StepPlan(1, rows))


def test_paired_record_resize_validates_both_meshes_without_reinterpreting_legacy_rows():
    model, train, checkpoint, step = _paired_record_snapshot()
    resized = plan_recovery(model, train, checkpoint=checkpoint, next_step=step, dp=1)
    assert resized.saved_dp == 2 and resized.row_indices == (((0, 1), (2, 3)),)
    with pytest.raises(ValueError, match="divisible"):
        plan_recovery(model, train, checkpoint=checkpoint, next_step=step, dp=4)

    # Four single-record ranks were valid before pairing, but cannot be the source of two-record pairs.
    checkpoint["info"]["dp"] = 4
    with pytest.raises(ValueError, match="checkpoint.info.dp"):
        plan_recovery(model, train, checkpoint=checkpoint, dp=1)
    del checkpoint["info"]["record_layout"]
    assert plan_recovery(model, train, checkpoint=checkpoint, next_step=step, dp=1).cursor == resized.cursor


@pytest.mark.parametrize("field", ["visual_patches", "segment_squares"])
def test_paired_record_costs_are_checked_separately_from_the_logical_digest(field):
    model, train, checkpoint, step = _paired_record_snapshot()
    # Equal lengths make the grid depend on the work estimates. The logical digest omits both estimates.
    step["rows"][-1][field] = 500
    with pytest.raises(ValueError, match="next_step.rows"):
        plan_recovery(model, train, checkpoint=checkpoint, next_step=step, dp=1)


def test_paired_record_visual_bound_uses_the_saved_spatial_merge():
    model, train, checkpoint, step = _paired_record_snapshot()
    checkpoint["data"]["visual"] = [{"image_id": 3}, 2, False]
    _seal(checkpoint["data"])
    step["rows"][-1]["visual_patches"] = 16
    assert plan_recovery(model, train, checkpoint=checkpoint, next_step=step, dp=1).row_indices == (((0, 3), (1, 2)),)
    # Both grid dimensions must be divisible by the saved spatial merge.
    for invalid in (1, 13, 17, 20):
        step["rows"][-1]["visual_patches"] = invalid
        with pytest.raises(ValueError, match="next_step.rows"):
            plan_recovery(model, train, checkpoint=checkpoint, next_step=step, dp=1)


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


def _group_data(tokens=10):
    data = _data(mode="infinite", policy="cumulative")
    planner = data["planner"]
    planner["group_layout"] = [2, 1, 1]
    planner["trained"]["text"] = [tokens, tokens, 0]
    if tokens > 16:
        planner["cursor"].update(offset=4, last_row_id=3)
    anchor = planner["anchor"]
    anchor["previous"]["trained"] = {"text": [0, 0, 0]}
    anchor["binding"] = _digest((anchor["previous"], anchor["step_digest"]))
    return _seal(data)


@pytest.mark.parametrize("tokens", [8, 10, 23])
@pytest.mark.parametrize("dp", [1, 2, 3])
def test_infinite_groups_keep_saved_rounding_on_resize(tokens, dp):
    # The old two-row group drives selection even on a smaller or larger mesh.
    data = _group_data(tokens)
    first = data["planner"]["cursor"]["last_row_id"] + 1
    width = 8 if tokens <= 16 else 5
    next_step = StepPlan(1, tuple(PackedRow(i, "text", _digest(i), width, width, 0) for i in range(first, first + 2)))
    args = dict(grain_end_policy="infinite", grain_budget_policy="cumulative", dp=dp)
    plan = _plan({"data": data, "info": {"dp": 2}}, next_step=asdict(next_step), **args)
    assert plan.saved_dp == 2 and plan.saved_target == 16 and plan.next_step_digest == next_step.digest
    assert plan.row_indices == place_rows(next_step, dp=dp)
    assert sum(slot is None for rank in plan.row_indices for wave in rank for slot in wave) == int(dp == 3)
    # Without the saved marker, even a larger live mesh keeps the half-row bound.
    del data["planner"]["group_layout"]
    with pytest.raises(ValueError, match="logical budget"):
        _plan(_seal(data), **args)


def test_infinite_groups_reject_incomplete_prefix_and_drifted_ledger():
    args = dict(grain_end_policy="infinite", grain_budget_policy="cumulative")
    for tokens in (7, 24):
        with pytest.raises(ValueError, match="logical budget"):
            _plan(_group_data(tokens), **args)
    for layout in ([], [1, 1, 1], [True, 2, 1], [3, 1, 1], [1, 1, 2]):
        data = _group_data()
        data["planner"]["group_layout"] = layout
        with pytest.raises(ValueError, match="group_layout"):
            _plan(_seal(data), **args)
    data = _group_data()
    data["planner"]["cursor"].update(offset=3, last_row_id=2)
    with pytest.raises(ValueError, match="group_layout"):
        _plan(_seal(data), **args)
    data = _group_data()
    anchor = data["planner"]["anchor"]
    anchor["previous"]["trained"]["text"] = [1, 1, 0]
    anchor["binding"] = _digest((anchor["previous"], anchor["step_digest"]))
    with pytest.raises(ValueError, match="last_row_id"):
        _plan(_seal(data), **args)
    # Three rows meet the token bound but could not be a prefix of the original groups.
    with pytest.raises(ValueError, match="next_step.rows"):
        _plan(_group_data(), next_step=asdict(_next()), **args)


@pytest.mark.parametrize("committed,lengths", [(16, (7, 6, 2, 6)), (16, (7, 6, 2, 4)), (10, (5, 6, 8, 4))])
def test_preflight_rejects_non_nearest_complete_groups_inside_capacity_bound(committed, lengths):
    # The first two prefixes overshoot when a shorter one is nearer or tied.
    # In the third, the previous update should have taken this first group.
    rows = tuple(PackedRow(i, "text", _digest(i), n, n, 0) for i, n in enumerate(lengths, 2))
    with pytest.raises(ValueError, match="nearest complete group"):
        _plan(
            _group_data(committed), next_step=asdict(StepPlan(1, rows)),
            grain_end_policy="infinite", grain_budget_policy="cumulative",
        )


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


def _finite_group_data(step, *, progress_by_step=((0, 0), (2, 9), (6, 34), (7, 42))):
    # Seven full_sample rows, nominal target 16, automatic horizon 3.
    # The nearest prefixes to 14, 28, 42 are [5,4] | [5,5,8,7] | [8].
    def progress(k):
        rows, tokens = progress_by_step[k]
        return dict(cursor=asdict(Cursor(k, 0, rows, rows - 1)), trained={"text": [tokens, tokens - rows, rows]})

    data = _data(policy="cumulative", step=step)
    data.update(finite_budget=[42, 8], weighted=True)
    planner = data["planner"]
    planner.update(progress(step), group_layout=[2, 1, 1], finite_rows=progress_by_step[-1][0])
    if step:
        anchor = planner["anchor"]
        anchor["previous"].update(progress(step - 1))
        anchor["binding"] = _digest((anchor["previous"], anchor["step_digest"]))
    return _seal(data)


def _full_sample_step(step, start, lengths):
    rows = tuple(PackedRow(i, "text", _digest(i), n, n - 1, 1) for i, n in enumerate(lengths, start))
    return StepPlan(step, rows)


@pytest.mark.parametrize("dp", [1, 2, 3])
def test_finite_groups_keep_saved_rounding_and_partial_tail_on_resize(dp):
    for step, start, lengths in ((0, 0, (5, 4)), (1, 2, (5, 5, 8, 7)), (2, 6, (8,))):
        checkpoint = {"data": _finite_group_data(step), "info": {"dp": 2, "auto": True}}
        next_step = _full_sample_step(step, start, lengths)
        plan = _plan(checkpoint, dp=dp, next_step=asdict(next_step), grain_budget_policy="cumulative")
        assert plan.saved_target == 16 and plan.cursor == (step, 0, start, start - 1)
        assert plan.next_step_digest == next_step.digest
        assert plan.row_indices == place_rows(next_step, dp=dp)
    plan = _plan(_finite_group_data(3), dp=dp, grain_budget_policy="cumulative")
    assert plan.cursor == (3, 0, 7, 6) and plan.row_indices is None


def test_finite_groups_reserve_rows_even_when_early_exhaustion_would_take_complete_groups():
    # [5,4] | [5,5,8,7] | [4,4] has no partial group. The last group must still survive step 2.
    progress = ((0, 0), (2, 9), (6, 34), (8, 42))
    data = _finite_group_data(1, progress_by_step=progress)
    early = _full_sample_step(1, 2, (5, 5, 8, 7, 4, 4))
    with pytest.raises(ValueError, match="logical budget"):
        _plan(data, next_step=asdict(early), grain_budget_policy="cumulative")
    data = _finite_group_data(2, progress_by_step=progress)
    tail = _full_sample_step(2, 6, (4, 4))
    plan = _plan(data, next_step=asdict(tail), grain_budget_policy="cumulative")
    assert plan.next_step_digest == tail.digest


@pytest.mark.parametrize(
    "step,start,lengths",
    [
        (0, 0, (5, 4, 5, 5)),  # 19 ties with 9 at the first boundary. Prefer the shorter prefix.
        (1, 2, (5, 6, 8)),  # Exactly 28 cumulative tokens, but an incomplete group.
        (2, 6, (4, 4)),  # Correct total but one extra row.
        (2, 6, (7,)),  # Correct row count but a missing token.
    ],
)
def test_finite_groups_reject_wrong_prefix_or_tail(step, start, lengths):
    proposed = _full_sample_step(step, start, lengths)
    with pytest.raises(ValueError, match="group|finite_rows|logical budget"):
        _plan(_finite_group_data(step), next_step=asdict(proposed), grain_budget_policy="cumulative")


def test_finite_groups_recheck_resealed_geometry_and_terminal_count():
    for key in ("group_layout", "finite_rows"):
        data = _finite_group_data(1)
        del data["planner"][key]
        with pytest.raises(ValueError, match="group_layout|finite_rows"):
            _plan(_seal(data), grain_budget_policy="cumulative")
    for count in (True, 4, 8):
        data = _finite_group_data(3)
        data["planner"]["finite_rows"] = count
        with pytest.raises(ValueError, match="group_layout|finite_rows|logical budget"):
            _plan(_seal(data), grain_budget_policy="cumulative")
    data = _finite_group_data(0)
    data["planner"]["group_layout"] = [1, 1, 1]
    with pytest.raises(ValueError, match="group_layout"):
        _plan(_seal(data), grain_budget_policy="cumulative")
    data = _finite_group_data(0)
    data.update(steps=1, finite_budget=[16, 8])
    data["planner"]["finite_rows"] = 3
    with pytest.raises(ValueError, match="group_layout"):
        _plan(_seal(data), grain_budget_policy="cumulative")
    with pytest.raises(ValueError, match="group_layout.*policy"):
        _plan(_finite_group_data(1), grain_budget_policy="cumulative", steps=3)
    with pytest.raises(ValueError, match="group_layout.*policy"):
        _plan({"data": _finite_group_data(1), "info": {"auto": False}}, grain_budget_policy="cumulative")


def test_finite_groups_do_not_reinterpret_a_legacy_row_cursor():
    data = _data(policy="cumulative")
    data.update(finite_budget=[42, 8], weighted=True)
    data["planner"]["cursor"].update(offset=3, last_row_id=2)
    data["planner"]["trained"]["text"] = [14, 11, 3]
    proposed = _full_sample_step(1, 3, (5, 4, 5))
    plan = _plan(_seal(data), dp=2, next_step=asdict(proposed), grain_budget_policy="cumulative")
    assert plan.row_indices == place_rows(proposed, dp=2)


@pytest.mark.parametrize("raw", [b"{", b"{}", b"[]"])
def test_broken_dcp_loader_bytes_are_never_treated_as_missing_metadata(raw):
    with pytest.raises(ValueError, match="data_plan"):
        _plan({"data_plan": raw})


def test_retired_end_policy_cannot_be_overridden_on_resume():
    with pytest.raises(ValueError, match="grain_end_policy"):
        make_test_train_config(steps=3, grain_end_policy="cycle")
    for checkpoint in (
        {"data_plan": _encoded(_data(mode="cycle"))},
        {"train": {"grain_end_policy": "cycle"}, "data": _data(mode="infinite")},
    ):
        with pytest.raises(ValueError, match="cycle"):
            _plan(checkpoint, grain_end_policy="infinite", steps=3)


@pytest.mark.parametrize("sources", [1, 2])
def test_infinite_resume_checks_whole_text_rows_before_resize(tmp_path, sources):
    from tests.test_grain_plan import plan, stream

    streams = [
        stream(tmp_path, ["abcde"], sid, pack_strategy="hard_truncate", proportion=1 / sources)
        for sid in ("text", "other")[:sources]
    ]
    planner = plan(streams, 8, 16, mode="infinite", steps=3)
    planner.ack(planner.advance())
    data = _data(mode="infinite")
    data.update(planner=json.loads(_encoded(planner.snapshot())), streams=[s.identity for s in streams])
    if planner.mix_unit != "row":
        data["mix_unit"] = planner.mix_unit
    _seal(data)
    opts = dict(grain_end_policy="infinite", steps=3, streams=[s.config for s in streams])
    # Historical infinite could emit a partial row at global EOF. Binding the
    # same source now must not impose the new per-pass layout on its old key.
    legacy = _data(mode="infinite")
    partial_rows = StepPlan(
        1, tuple(PackedRow(i, "text", _digest(i), n, n, 0) for i, n in enumerate((8, 5, 3), start=2))
    )
    assert _plan(legacy, next_step=asdict(partial_rows), **opts).row_indices == place_rows(partial_rows, dp=4)
    good = StepPlan(1, tuple(PackedRow(i, "text", _digest(i), 8, 8, 0) for i in (2, 3)))
    for dp in (1, 4):
        assert _plan(data, dp=dp, next_step=asdict(good), **opts).row_indices == place_rows(good, dp=dp)
    # Both plans have 16 input tokens and freshly computed digests. Only the first has two full rows.
    with pytest.raises(ValueError, match="next_step.rows.*whole text rows"):
        _plan(data, next_step=asdict(_next()), **opts)
    for losses, trajectories, patches in ((7, 0, 0), (8, 1, 0), (8, 0, 1)):
        row = PackedRow(3, "text", _digest(3), 8, losses, trajectories, visual_patches=patches)
        bad = StepPlan(1, (good.rows[0], row))
        with pytest.raises(ValueError, match="next_step.rows.*whole text rows"):
            _plan(data, next_step=asdict(bad), **opts)
    # A missing cursor defers placement but cannot hide a known target conflict.
    partial = {"planner": {"target": 16}}
    assert _plan(partial, next_step=asdict(good), **opts).row_indices is None
    with pytest.raises(ValueError, match="global_input_tokens.*logical budget"):
        _plan(partial, next_step=asdict(StepPlan(1, good.rows[:1])), **opts)
    if sources == 1:
        data["planner"]["trained"]["text"] = [16, 15, 0]
    else:
        data["planner"]["trained"] = {"text": [7, 7, 0], "other": [9, 9, 0]}
        data["planner"]["state"]["consumed"] = {"text": 7, "other": 9}
    with pytest.raises(ValueError, match="planner.trained.*whole text rows"):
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


def _matrix_train():
    from tests.test_dist_muon_resolution import _THRESHOLD

    return make_test_train_config(
        data_loading="streaming",
        optimizer={"name": "DistMuon", "implementation": "for-loop", **_THRESHOLD},
        steps=3,
        seq_len=896,
        global_batch_size=2,
        shuffle=False,
        scheduler={"warmup_steps": 0},
    )


@pytest.mark.parametrize("options", [{}, {"exclude_unset": True}, {"exclude_defaults": True}])
def test_matrix_manifest_is_unambiguous_without_a_compile_flag(options):
    from titaninfra.config import TrainConfig
    from titaninfra.config._dist_muon import resolve_dist_muon
    from titaninfra.config._optimizer_manifest import matrix_dist_muon_recipe

    train = _matrix_train()
    model = make_test_model_config(name="qwen3/0.6B")
    saved = train.model_dump(mode="json", **options)
    original = deepcopy(saved)
    restored = TrainConfig.from_manifest(saved)
    resolved = resolve_dist_muon(restored, model, dp_shard=1)
    assert saved == original
    # The manifest alone has no FULL checkpoint header. It must resolve the
    # same fresh default regardless of how optimizer defaults were serialized.
    assert restored.optimizer.name == "DistMuon" and resolved.layout == "qkv"
    recipe = matrix_dist_muon_recipe(restored, resolved)
    assert recipe["compile_ns"] is False and recipe["ns_backend"] == "titaninfra"
    assert recipe["muon"]["muon_include_router"] is False
    assert recipe["muon"]["muon_gather_mode"] is True
    assert recipe == matrix_dist_muon_recipe(train, resolve_dist_muon(train, model, dp_shard=1))

    # Do not repair a damaged matrix record using the historical named-matrix defaults.
    del saved["optimizer"]["dist_muon_ns_backend"]
    with pytest.raises(ValueError, match="ambiguous"):
        TrainConfig.from_manifest(saved)
    saved["optimizer"].update(dist_muon_compile_ns=False, muon_include_router=False, muon_gather_mode=True)
    with pytest.raises(ValueError, match="freeze_params"):
        TrainConfig.from_manifest(saved)


def test_per_head_selection_uses_global_fused_weight_and_requires_compatible_owner(monkeypatch):
    from titaninfra.config import _decoder
    from titaninfra.config._dist_muon import resolve_dist_muon, saved_matrix_layout

    train = _matrix_train()
    model = make_test_model_config(name="qwen3/0.6B")
    # One [64, 64] physical parameter reaches the global threshold. Neither
    # the Q slice nor either KV slice alone contains 4096 elements.
    shape = _decoder.DecoderShape(1, 64, 4, 2, 8, ffn=128)
    monkeypatch.setattr(_decoder, "matrix_decoder_shape", lambda _: shape)
    assert _decoder.dist_muon_layout(model) == "matrix"
    assert resolve_dist_muon(train, model).layout == "qkv"
    assert resolve_dist_muon(train, model, saved_matrix_layout="matrix").layout == "matrix"
    assert resolve_dist_muon(train, model, saved_matrix_layout="qkv").layout == "qkv"
    for owner in ("v4_hybrid", "loop", "unknown"):
        with pytest.raises(ValueError, match="matrix_dist_muon.layout"):
            resolve_dist_muon(train, model, saved_matrix_layout=owner)
    shape = shape._replace(dim=63)
    assert resolve_dist_muon(train, model).layout == "matrix"
    with pytest.raises(ValueError, match="matrix_dist_muon.layout"):
        resolve_dist_muon(train, model, saved_matrix_layout="qkv")

    for info in (None, {}, {"schedule": {}}, {"layout": "matrix"}):
        assert saved_matrix_layout(info) is None
    for invalid in (None, {}, [], {"layout": None}, {"layout": ["matrix"]}, {"layout": "loop"}):
        with pytest.raises(ValueError, match="matrix_dist_muon.layout"):
            saved_matrix_layout({"schedule": {"matrix_dist_muon": invalid}})


@pytest.mark.parametrize("layout", ["matrix", "qkv"])
@pytest.mark.parametrize(
    ("name", "dp", "ep"),
    [("qwen3/0.6B", 1, 1), ("qwen3/30B-A3B_titaninfra", 2, 2), ("gpt_oss/20b_titaninfra", 2, 1)],
)
def test_matrix_recovery_checks_layout_before_rebinding_the_live_groups(name, dp, ep, layout):
    from titaninfra.config._dist_muon import resolve_dist_muon
    from titaninfra.config._grain_schedule import schedule_recipe
    from titaninfra.config._optimizer_manifest import matrix_dist_muon_recipe
    from titaninfra.config.train import resolve_lr_schedule
    from titaninfra.planning.recovery import _check_schedule, _source_dp

    model = make_test_model_config(name=name, ep=ep, ep_backend="standard")
    train = _matrix_train()
    mesh = {"dp_shard": dp, "dp_replicate": 1, "ep": ep}
    header = matrix_dist_muon_recipe(train, resolve_dist_muon(train, model, dp_shard=dp, saved_matrix_layout=layout))
    assert header["layout"] == layout
    schedule = dict(
        end=3,
        calibration=0,
        recipe=schedule_recipe(train),
        scheduler=resolve_lr_schedule(train, main_steps=3),
        matrix_dist_muon=header,
    )
    if ep > 1:
        schedule["expert_parallel_degree"] = ep
    info = {"dp": dp, "source_mesh": mesh, "schedule": schedule}
    pending = []
    assert _source_dp(info, model, train, dp, pending) == dp
    assert any("group digest" in reason for reason in pending)
    _check_schedule(schedule, train, 3, 0, pending)
    for changed in (
        {"compile_ns": 0},
        {"ns_backend": "torchtitan"},
        {"layout": "loop"},
        {"layout": "v4_hybrid"},
        {"implementation": "foreach"},
        {"muon": header["muon"] | {"muon_lr": 0.1}},
    ):
        wrong = schedule | {"matrix_dist_muon": header | changed}
        with pytest.raises(ValueError, match="matrix_dist_muon"):
            _source_dp(info | {"schedule": wrong}, model, train, dp, [])
    with pytest.raises(ValueError, match="scheduler.warmup_steps"):
        _check_schedule(schedule | {"scheduler": {"warmup_steps": 2}}, train, 3, 0, [])
    for bad in (
        {"dp": dp, "schedule": schedule},
        info | {"source_mesh": mesh | {"dp_replicate": 2}},
        info | {"schedule": schedule | {"mini_dist_muon": header}},
        info | {"schedule": {k: v for k, v in schedule.items() if k != "matrix_dist_muon"}},
    ):
        with pytest.raises(ValueError, match="source_mesh|matrix_dist_muon"):
            _source_dp(bad, model, train, dp, [])
    for name in ("AdamW", "MuonAdamW"):
        other = make_test_train_config(data_loading="streaming", optimizer={"name": name})
        with pytest.raises(ValueError, match="weights only"):
            _source_dp(info, model, other, dp, [])


@pytest.mark.parametrize("layout", ["matrix", "qkv"])
def test_matrix_grain_full_replays_the_next_native_update_and_rejects_a_changed_owner(tmp_path, layout):
    """Use real Grain data, native CPU optimizer leaves, scheduler and DCP transactions."""
    from contextlib import ExitStack
    from dataclasses import replace
    from types import SimpleNamespace as NS
    from unittest.mock import patch

    import torch

    from tests.test_grain_loader import config
    from tests.test_grain_plan import stream
    from tests.test_grain_resume import setup
    from tests.test_grain_unified_layout_checkpoint import _Engine
    from titaninfra.checkpointing import grain
    from titaninfra.checkpointing.execution import bind_execution, execution_reader
    from titaninfra.checkpointing.manager import TitanInfraCheckpointManager
    from titaninfra.config._dist_muon import resolve_dist_muon, saved_matrix_layout
    from titaninfra.config._optimizer_manifest import MATRIX_DIST_MUON_KEYS
    from titaninfra.config.train import resolve_lr_schedule
    from titaninfra.engine._pretrain_helpers import _build_optimizer_config
    from titaninfra.engine.grain import update
    from titaninfra.optimizers.resume import LRSchedulersContainer
    from titaninfra.planning.recovery import RecoveryPlan
    from titaninfra.utils.optim_load_compat import install_preserve_state_dtype_on_load_compat

    install_preserve_state_dtype_on_load_compat()
    model_config = make_test_model_config(name="qwen3/0.6B")
    train = _matrix_train()
    source = stream(tmp_path, [letter * 897 for letter in "abcdefg"], pack_strategy="no_pack").config
    data = config(source, global_batch_size=2, steps=3)
    mesh = NS(data_parallel_replicate_degree=1, data_parallel_shard_degree=1, expert_parallel_degree=1)

    class Projection(torch.nn.Module):
        n_heads, n_kv_heads, head_dim = 4, 2, 8

        def __init__(self):
            super().__init__()
            self.wqkv = torch.nn.Linear(96, 64)

        def forward(self, inputs):
            return self.wqkv(inputs)

    def run(stack, attempt):
        choice = grain.select(train, setup(tmp_path))
        loader = data.build(
            dp_world_size=1,
            dp_rank=0,
            tokenizer=None,
            vision_processor=None,
            max_context_length=896,
            num_tokens_per_microbatch=896,
        )
        stack.callback(loader.close)
        spec = NS(build=Projection)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(attempt)
            model = spec.build()
        saved = saved_matrix_layout(choice.info)
        assert saved == (layout if attempt == 2 else None)
        if layout == "matrix" and attempt == 1:
            # Produce a real v1 fixture using the former selection rule. The
            # second process restores from DCP without any patched decisions.
            saved = "matrix"
            prior = resolve_dist_muon(train, model_config, saved_matrix_layout=saved)
            stack.enter_context(patch.object(grain, "resolve_dist_muon", return_value=prior))
        opt = _build_optimizer_config(
            train,
            [],
            model_config,
            model_spec=spec,
            saved_matrix_layout=saved,
        ).build(model_parts=[model])
        assert opt.dist_muon_layout == layout and opt._checkpoint_key == MATRIX_DIST_MUON_KEYS[layout]
        schedule = LRSchedulersContainer.Config(**resolve_lr_schedule(train, main_steps=3))
        lr = schedule.build(optimizers=opt, training_steps=3)
        engine = _Engine(model_parts=[model], optim=NS(optimizers=opt, lr_schedulers=lr), num_completed_steps=0)
        engine.checkpointer = TitanInfraCheckpointManager.Config(
            folder=str(tmp_path / "checkpoints"),
            interval=1,
            keep_latest_k=0,
            last_save_model_only=False,
            last_save_in_hf=False,
        ).build(
            model_parts=[model],
            optimizers=opt,
            lr_schedulers=lr,
            ema=None,
            sd_adapter=None,
            extra_states={"train_state": engine, "dataloader": loader},
        )
        stack.callback(engine.checkpointer.close)
        assert bind_execution(engine, model_config) == ""
        trainer = NS(
            engine=engine,
            dataloader=loader,
            grain_key=json.loads(loader.state_dict()["data_plan"])["planner"]["key"],
            config=NS(training=NS(steps=3), parallelism=mesh, optim=NS(lr_scheduler=schedule)),
            output=NS(identity=NS(run_id="test", attempt=attempt)),
            events=stack.enter_context((tmp_path / f"events-{attempt}").open("w")),
        )

        def advance(t, it, plan, metrics):
            opt.zero_grad()
            supervised = 0
            for _ in range(plan.gas):
                batch = next(it)
                valid = batch.labels >= 0
                inputs = torch.nn.functional.one_hot(batch.input[valid].long() % 96, 96).float()
                targets = batch.labels[valid].long() % 64
                supervised += targets.numel()
                loss = torch.nn.functional.cross_entropy(model(inputs), targets, reduction="sum")
                (loss / plan.global_loss_tokens).backward()
            assert supervised == plan.global_loss_tokens > 0
            opt.step()
            lr.step()
            engine.num_completed_steps += 1

        if attempt == 2:
            assert choice.optimizer_digest == opt._checkpoint_digest
            recovery = plan_recovery(model_config, train, dp=1, checkpoint={"data": choice.data, "info": choice.info})
            assert recovery.matrix_layout == layout
            assert RecoveryPlan.from_report(asdict(recovery)) == recovery
            initial = deepcopy(model.state_dict())
            with pytest.raises(ValueError, match="bound Grain matrix optimizer"):
                execution_reader(choice.path, "", optimizer=NS()).read_metadata()
            wrong = replace(choice, optimizer_digest="0" * 64)
            with pytest.raises(ValueError, match="checkpoint groups"):
                grain._dist_muon_schedule(trainer, loader, train, model_config=model_config, selection=wrong)
            header = choice.info["schedule"]
            opposite = "qkv" if layout == "matrix" else "matrix"
            for change in ({"ns_backend": "torchtitan"}, {"compile_ns": 0}, {"layout": "loop"}, {"layout": opposite}):
                wrong_schedule = header | {"matrix_dist_muon": header["matrix_dist_muon"] | change}
                wrong = replace(choice, info=choice.info | {"schedule": wrong_schedule})
                with pytest.raises(
                    ValueError, match="saved source_mesh|matrix_dist_muon.layout|inconsistent Grain FULL"
                ):
                    grain._dist_muon_schedule(trainer, loader, train, model_config=model_config, selection=wrong)
            other = train.model_copy(update={"optimizer": make_test_train_config().optimizer})
            with pytest.raises(ValueError, match="weights only"):
                grain.Transaction(trainer, choice, other, model_config=model_config)
            torch.testing.assert_close(model.state_dict(), initial, rtol=0, atol=0)
            assert engine.num_completed_steps == 0
        trainer.transaction = tx = grain.Transaction(trainer, choice, train, model_config=model_config)
        tx.validate(tx.load(engine.checkpointer.load))
        if attempt == 1:
            update(trainer, advance, iter(loader))
            assert tx.save(1)
        expected = grain.peek(trainer)
        assert engine.num_completed_steps == 1
        update(trainer, advance, iter(loader))
        state = {k: v for k, v in opt.state_dict().items() if k.startswith("state.")}
        assert "state.wqkv.weight.momentum_buffer" in state
        assert "state.wqkv.bias.exp_avg" in state and "state.wqkv.bias.exp_avg_sq" in state
        return expected, grain.phase(trainer, tx.schedule), deepcopy(model.state_dict()), deepcopy(state)

    with ExitStack() as first:
        uninterrupted = run(first, 1)
    with ExitStack() as second:
        resumed = run(second, 2)
    assert resumed[:2] == uninterrupted[:2]
    torch.testing.assert_close(resumed[2:], uninterrupted[2:], rtol=0, atol=0)


def test_matrix_owner_in_dcp_metadata_is_distinct_from_untagged_legacy_dist_muon():
    """Both formats have native, momentum-only leaves but only one has a Grain receipt."""
    import torch.distributed.checkpoint as dcp

    from titaninfra.checkpointing.execution import check_execution
    from titaninfra.config._optimizer_manifest import MATRIX_DIST_MUON_KEY

    payload = dcp.BytesStorageMetadata()
    leaves = {
        "optimizer.param_groups.0.weight.ns_coefficients": payload,
        "optimizer.state.0.weight.momentum_buffer": object(),
    }
    reference = "dist_muon_mla_kda_torchtitan_" + "a" * 64
    enhanced = "dist_muon_mla_kda_titaninfra_" + "b" * 64
    marker = f"optimizer.{MATRIX_DIST_MUON_KEY}"
    grain = {"grain.snapshot": payload, marker: payload, **leaves}
    assert check_execution(grain, "") == MATRIX_DIST_MUON_KEY
    check_execution(leaves, reference)
    for tag in ("", enhanced):
        with pytest.raises(ValueError, match="legacy TorchTitan DistMuon"):
            check_execution(leaves, tag)
    for tag in (reference, enhanced):
        with pytest.raises(ValueError, match="Checkpoint model execution"):
            check_execution(grain, tag)
        with pytest.raises(ValueError, match="Checkpoint model execution"):
            check_execution(grain | {"train_state.titaninfra_execution_" + tag: payload}, tag)
    for invalid in (
        leaves | {"grain.snapshot": payload},
        leaves | {marker: payload},
        leaves | {"grain.snapshot": payload, "optimizer.titaninfra.dist_muon.matrix.v2": payload},
        grain | {"grain.snapshot": object()},
        grain | {marker: object()},
        grain | {"optimizer.titaninfra.dist_muon.v4_hybrid.v1": payload},
        grain | {"optimizer.inkling2_dist_muon_container_recipe_sha256": payload},
        grain | {"optimizer.param_groups.0.weight.dist_muon_recipe_sha256": payload},
    ):
        for tag in ("", reference):
            with pytest.raises(ValueError, match="Checkpoint model execution"):
                check_execution(invalid, tag)


@pytest.mark.parametrize("layout", ["matrix", "qkv", "v4_hybrid"])
def test_grain_matrix_checked_reader_requires_exact_destination(tmp_path, monkeypatch, layout):
    from types import SimpleNamespace

    import torch.distributed.checkpoint as dcp

    from titaninfra.checkpointing.execution import execution_reader
    from titaninfra.config._optimizer_manifest import MATRIX_DIST_MUON_KEYS

    key = MATRIX_DIST_MUON_KEYS[layout]
    other = "qkv" if layout == "matrix" else "matrix"
    payload = dcp.BytesStorageMetadata()
    keys = {"grain.snapshot": payload, f"optimizer.{key}": payload}
    meta = SimpleNamespace(state_dict_metadata=keys)
    monkeypatch.setattr(dcp.FileSystemReader, "read_metadata", lambda self: meta)

    def read(owner):
        return execution_reader(tmp_path, "", optimizer=owner).read_metadata()

    exact = SimpleNamespace(dist_muon_layout=layout, _checkpoint_key=key)
    assert read(exact) is meta
    for wrong in (
        None,
        SimpleNamespace(dist_muon_layout=other, _checkpoint_key=MATRIX_DIST_MUON_KEYS[other]),
        SimpleNamespace(dist_muon_layout=other, _checkpoint_key=key),
        SimpleNamespace(dist_muon_layout=layout, _checkpoint_key=MATRIX_DIST_MUON_KEYS[other]),
    ):
        with pytest.raises(ValueError, match="bound Grain matrix optimizer"):
            read(wrong)
    del keys[f"optimizer.{key}"]
    assert read(None) is meta
    with pytest.raises(ValueError, match="bound Grain matrix optimizer"):
        read(exact)
