"""Bounded GRPO draws carry raw input progress through synchronous checkpoints."""

from copy import deepcopy
from pathlib import Path

import pytest

from tests.rl.test_trainer_service import (
    _algorithm,
    _barrier_state,
    _bound_publication,
    _config,
    _initialize,
    _make_service,
    _read_sidecar,
    _run,
    _sidecar_path,
    _train,
    _write_sidecar,
)
from titaninfra.rl.services.trainer import TrainerStateError, _candidate_sampling, _check_candidate_binding


def _recipe(root, *, limit=4, save=True, interval=1):
    return _config(
        algorithm=_algorithm(max_candidate_groups=limit),
        train=_train(
            steps=4, ckpt_interval=interval, ckpt_subdir=str(root / "rl-ckpt"), logging={"save_weights": save}
        ),
    )


def _advance(previous, consumed, accepted=0):
    version = previous["policy_version"] + int(accepted > 0)
    payload = _barrier_state(version, previous["data_cursor"] + consumed, previous["step_serial"] + 1)
    payload["totals"] = {
        "accepted": previous["totals"]["accepted"] + accepted,
        "excluded": previous["totals"]["excluded"] + 2 * consumed - accepted,
        "pending": 0,
    }
    if accepted:
        for key, publication in _bound_publication().items():
            payload[key] = dict(publication, policy_version=version, weight_version=str(version))
    return payload


def _commit(job, consumed, accepted=0):
    previous = _run(job.service.resume_state())
    payload = _advance(previous, consumed, accepted)
    job.engine.num_completed_steps = job.service._version = payload["policy_version"]
    saved = _run(job.service.save_checkpoint(payload, optimizer_updated=bool(accepted)))
    assert "candidate_sampling" not in payload
    return saved


def _restart(monkeypatch, root, recipe, mirror):
    return _initialize(
        _make_service(
            monkeypatch, root, config=recipe, num_completed_steps=mirror["policy_version"], restored_resume=mirror
        )
    )


def test_restarted_next_update_matches_continuous_after_empty_draw(monkeypatch, tmp_path):
    job = _initialize(_make_service(monkeypatch, tmp_path, config=_recipe(tmp_path)))
    assert _commit(job, 3, 2)
    assert _commit(job, 4)
    mirror, = job.engine.saved_resume_values
    sidecar = _read_sidecar(job.ckpt_root, 1)
    assert mirror["candidate_sampling"] == sidecar["candidate_sampling"] == {
        "num_prompts_per_step": 2, "max_candidate_groups": 4, "group_size": 2, "rollout_workers": 1,
        "rollout_seed": 42, "generator_seed": 42,
    }
    assert mirror["data_cursor"] == 3 and sidecar["data_cursor"] == 7
    branch = tmp_path / "branch"
    _write_sidecar(str(branch / "rl-ckpt"), 1, sidecar)
    restarted = _restart(monkeypatch, branch, _recipe(branch), mirror)
    returned = _run(restarted.service.resume_state())
    assert returned == {**sidecar, "consecutive_empty": 1}
    assert "consecutive_empty" not in restarted.service._resume_state.value
    returned["candidate_sampling"]["generator_seed"] = 0
    returned["totals"]["accepted"] = 0
    assert _run(restarted.service.resume_state()) == {**sidecar, "consecutive_empty": 1}
    assert _commit(job, 2, 4)
    assert _commit(restarted, 2, 4)
    final = _read_sidecar(job.ckpt_root, 2)
    assert final == _read_sidecar(restarted.ckpt_root, 2)
    assert "consecutive_empty" not in _run(restarted.service.resume_state())
    assert "consecutive_empty" not in restarted.engine.saved_resume_values[-1]
    assert (final["data_cursor"], final["step_serial"]) == (9, 3)
    assert final["totals"] == {"accepted": 6, "excluded": 12, "pending": 0}


@pytest.mark.parametrize("save", [False, True])
def test_logical_commits_between_periodic_saves_and_short_final_refill(monkeypatch, tmp_path, save):
    recipe = _recipe(tmp_path, save=save, interval=2)
    job = _initialize(_make_service(monkeypatch, tmp_path, config=recipe))
    # Four updates with three intervening empty draws, then a full and a partial empty refill.
    for consumed, accepted, durable in (
        (4, 0, False), (3, 2, False), (4, 0, False), (2, 4, True),
        (4, 0, True), (3, 2, False), (4, 4, True), (4, 0, True), (3, 0, True),
    ):
        assert _commit(job, consumed, accepted) is (save and durable)
    current = _run(job.service.resume_state())
    assert (current["data_cursor"], current["step_serial"], current["policy_version"]) == (31, 9, 4)
    assert current["totals"] == {"accepted": 12, "excluded": 50, "pending": 0}
    if save:
        first, second = job.engine.saved_resume_values
        assert [(r["policy_version"], r["data_cursor"], r["step_serial"]) for r in (first, second)] == [
            (2, 13, 4), (4, 24, 7)
        ]
        restart = _restart(monkeypatch, tmp_path, recipe, second)
        assert _run(restart.service.resume_state()) == {**_read_sidecar(job.ckpt_root, 4), "consecutive_empty": 2}
    else:
        assert not job.engine.saved_resume_values
        assert not Path(job.ckpt_root).exists()


@pytest.mark.parametrize("save", [False, True])
@pytest.mark.parametrize("fault", ["short", "over", "serial", "admission", "cursor", "excluded", "pending", "marker"])
def test_invalid_logical_barrier_rejected_before_mutation(monkeypatch, tmp_path, save, fault):
    job = _initialize(_make_service(monkeypatch, tmp_path, config=_recipe(tmp_path, save=save)))
    _commit(job, 3, 2)
    previous = _run(job.service.resume_state())
    path = _sidecar_path(job.ckpt_root, 1)
    before = path.read_bytes() if save else None
    state = _advance(previous, {"short": 1, "over": 5}.get(fault, 3))
    if fault == "serial":
        state["step_serial"] += 1
    elif fault == "admission":
        state["totals"]["accepted"] += 2
        state["totals"]["excluded"] -= 2
    elif fault == "cursor":
        state["data_cursor"] += 1
    elif fault in ("excluded", "pending"):
        state["totals"][fault] += 1
    elif fault == "marker":
        state["candidate_sampling"] = None
    with pytest.raises(TrainerStateError, match="candidate_sampling|synchronous checkpoint"):
        _run(job.service.save_checkpoint(state, optimizer_updated=False))
    assert _run(job.service.resume_state()) == job.service._resume_state.value == previous
    assert (path.read_bytes() if path.exists() else None) == before


@pytest.mark.parametrize("changed", ["sidecar", "mirror", "both"])
@pytest.mark.parametrize(
    "fault",
    ["missing", "bool", "target", "group_size", "rollout_seed", "generator_seed", "rollout_workers",
     "cursor", "total", "prompt_filter"],
)
def test_candidate_restore_rejects_corruption_even_on_both_copies(monkeypatch, tmp_path, changed, fault):
    config = _recipe(tmp_path)
    job = _initialize(_make_service(monkeypatch, tmp_path, config=config))
    assert _commit(job, 3, 2)
    mirror = deepcopy(job.engine.saved_resume_values[0])
    sidecar = _read_sidecar(job.ckpt_root, 1)
    for name, state in (("sidecar", sidecar), ("mirror", mirror)):
        if changed not in (name, "both"):
            continue
        marker = state["candidate_sampling"]
        if fault == "missing":
            del state["candidate_sampling"]
        elif fault == "bool":
            marker["rollout_workers"] = True
        elif fault == "target":
            marker["num_prompts_per_step"] += 1
        elif fault == "cursor":
            state["data_cursor"] += 1
        elif fault == "total":
            state["totals"]["excluded"] += 1
        elif fault == "prompt_filter":
            state["prompt_filter"] = None
        else:
            marker[fault] += 1
    _write_sidecar(job.ckpt_root, 1, sidecar)
    with pytest.raises(TrainerStateError, match="candidate_sampling|prompt_filter"):
        _restart(monkeypatch, tmp_path, config, mirror)


@pytest.mark.parametrize(("old", "new"), [(4, 3), (4, None), (None, 4)])
def test_checkpoint_cannot_switch_candidate_mode_or_budget(monkeypatch, tmp_path, old, new):
    job = _initialize(_make_service(monkeypatch, tmp_path, config=_recipe(tmp_path, limit=old)))
    assert _commit(job, 2, 4)
    mirror, = job.engine.saved_resume_values
    assert ("candidate_sampling" in mirror) is (old is not None)
    with pytest.raises(TrainerStateError, match="candidate_sampling"):
        _restart(monkeypatch, tmp_path, _recipe(tmp_path, limit=new), mirror)


def test_nullable_generator_seed_is_distinct_from_zero(tmp_path):
    # RLConfig normally supplies the resolved rollout seed. Check the
    # optional generator wire field independently at the storage boundary.
    marker = _candidate_sampling(_recipe(tmp_path))
    marker["generator_seed"] = None
    _check_candidate_binding(marker, {"candidate_sampling": dict(marker)})
    for seed in (0, False, 42):
        with pytest.raises(TrainerStateError, match="candidate_sampling"):
            _check_candidate_binding(marker, {"candidate_sampling": dict(marker, generator_seed=seed)})


@pytest.mark.parametrize("save", [False, True])
def test_empty_version_zero_has_bound_memory_state_and_no_checkpoint(monkeypatch, tmp_path, save):
    job = _initialize(_make_service(monkeypatch, tmp_path, config=_recipe(tmp_path, save=save)))
    assert not _commit(job, 3)
    state = _run(job.service.resume_state())
    assert state == job.service._resume_state.value
    assert state["candidate_sampling"]["generator_seed"] == state["candidate_sampling"]["rollout_seed"] == 42
    assert (state["policy_version"], state["step_serial"], state["data_cursor"]) == (0, 1, 3)
    assert state["totals"] == {"accepted": 0, "excluded": 6, "pending": 0}
    assert not Path(job.ckpt_root).exists()
    assert not job.engine.saved_resume_values


@pytest.mark.parametrize("bound", [False, True])
@pytest.mark.parametrize("fault", [None, "cursor", "rollback", "partial_first", "publication", "serial"])
def test_actual_empty_draw_span_after_physical_update(monkeypatch, tmp_path, bound, fault):
    recipe = _recipe(tmp_path)
    job = _initialize(_make_service(monkeypatch, tmp_path, config=recipe))
    assert _commit(job, 3, 2)
    assert _commit(job, 4)
    assert _commit(job, 3)
    mirror = deepcopy(job.engine.saved_resume_values[0])
    sidecar = _read_sidecar(job.ckpt_root, 1)
    if bound:
        mirror["task_pair_digest"] = sidecar["task_pair_digest"] = "a" * 64
    if fault == "cursor":
        sidecar["data_cursor"] -= 1
    elif fault == "rollback":
        sidecar["totals"].update(accepted=4, excluded=16)
    elif fault == "partial_first":
        # Five raw groups cannot cover a full four-group empty draw
        # followed by another complete initial two-group draw.
        sidecar["data_cursor"] -= 2
        sidecar["totals"]["excluded"] -= 4
    elif fault == "publication":
        sidecar.update(weight_receipt=None, weight_verification=None)
    elif fault == "serial":
        sidecar["step_serial"] -= 1
    _write_sidecar(job.ckpt_root, 1, sidecar)
    resumed = _make_service(monkeypatch, tmp_path, config=recipe, num_completed_steps=1, restored_resume=mirror)
    if bound:
        resumed.service._task_pair_digest = "a" * 64
    if fault:
        with pytest.raises(TrainerStateError, match="candidate_sampling|synchronous checkpoint|publication"):
            _initialize(resumed)
    else:
        assert _run(_initialize(resumed).service.resume_state()) == {**sidecar, "consecutive_empty": 2}


@pytest.mark.parametrize("limit", [None, 4])
@pytest.mark.parametrize("fault", [None, "mirror", "sidecar"])
def test_empty_retry_count_comes_from_physical_step_not_a_persisted_counter(monkeypatch, tmp_path, limit, fault):
    recipe = _recipe(tmp_path, limit=limit)
    width = recipe.algorithm.num_prompts_per_step
    job = _initialize(_make_service(monkeypatch, tmp_path, config=recipe))
    assert not _commit(job, limit or width)
    assert _commit(job, 3 if limit else width, 2)
    mirror = deepcopy(job.engine.saved_resume_values[0])
    assert mirror["step_serial"] == 2 and mirror["policy_version"] == 1
    if fault:
        if fault == "mirror":
            mirror["consecutive_empty"] = 7
        else:
            _write_sidecar(job.ckpt_root, 1, dict(mirror, consecutive_empty=7))
        with pytest.raises(TrainerStateError, match="consecutive_empty"):
            _restart(monkeypatch, tmp_path, recipe, mirror)
    else:
        restart = _restart(monkeypatch, tmp_path, recipe, mirror)
        runtime = _run(restart.service.resume_state())
        if limit is None:
            assert runtime == _read_sidecar(job.ckpt_root, 1)
        else:
            assert runtime["consecutive_empty"] == 0
        refresh = dict(_advance(runtime, limit or width), consecutive_empty=123)
        assert _run(restart.service.save_checkpoint(refresh, optimizer_updated=False))
        assert "consecutive_empty" not in _read_sidecar(job.ckpt_root, 1)
        assert "consecutive_empty" not in restart.service._resume_state.value
        again = _restart(monkeypatch, tmp_path, recipe, mirror)
        assert _run(again.service.resume_state())["consecutive_empty"] == 1
