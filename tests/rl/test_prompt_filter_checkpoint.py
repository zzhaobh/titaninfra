"""Checkpoint contracts for the synchronous prompt-filter sample binding."""

from copy import deepcopy

import pytest

from tests.rl.test_trainer_service import (
    _admitted_groups,
    _barrier_state,
    _config,
    _empty_barrier_after,
    _initialize,
    _make_service,
    _read_sidecar,
    _run,
    _train,
    _write_sidecar,
)
from titaninfra.rl.services.trainer import TrainerStateError


def _binding():
    return {
        "schema_version": 1,
        "config_sha256": "a" * 64,
        "candidates_sha256": "b" * 64,
        "report_sha256": "c" * 64,
        "selected_ids": ["first", "second", "third", "fourth"],
    }


def _filtered_config(tmp_path, mode="on"):
    settings = {"train": _train(ckpt_subdir=str(tmp_path / "rl-ckpt"))}
    if mode == "on":
        ordinary = _config(**settings)
        settings.update(
            environment=ordinary.environment.model_copy(update={"dataset_mode": "stream"}),
            prompt_filter={
                "enabled": True,
                "sample_count": ordinary.train.steps * ordinary.algorithm.num_prompts_per_step,
            },
        )
    elif mode == "explicit-off":
        settings["prompt_filter"] = {"enabled": False}
    return _config(**settings)


def test_filter_binding_in_dcp_and_sidecar_survives_empty_cursor_refresh(monkeypatch, tmp_path):
    config = _filtered_config(tmp_path)
    fakes = _initialize(_make_service(monkeypatch, tmp_path, config=config))
    assert "prompt_filter" not in _run(fakes.service.resume_state())  # Fresh v0 is unbound.
    _run(fakes.service.train(_admitted_groups(fakes), expected_version=0))
    binding = _binding()
    record = {**_barrier_state(1, 2, 1), "prompt_filter": deepcopy(binding)}
    _run(fakes.service.save_checkpoint(record))
    record["prompt_filter"]["selected_ids"].reverse()

    mirror = fakes.engine.saved_resume_values[-1]
    assert mirror["prompt_filter"] == _read_sidecar(fakes.ckpt_root, 1)["prompt_filter"] == binding
    # The next vacuous step can advance the sidecar cursor to the pool end.
    empty = {**_empty_barrier_after(_barrier_state(1, 2, 1), config.algorithm), "prompt_filter": deepcopy(binding)}
    _run(fakes.service.save_checkpoint(empty, optimizer_updated=False))
    sidecar = _read_sidecar(fakes.ckpt_root, 1)
    assert len(fakes.engine.saved_resume_values) == 1
    assert mirror["data_cursor"] == 2
    assert sidecar["data_cursor"] == 4
    assert mirror["prompt_filter"] == sidecar["prompt_filter"] == binding

    resumed = _initialize(
        _make_service(monkeypatch, tmp_path, config=config, num_completed_steps=1, restored_resume=mirror)
    ).service
    state = _run(resumed.resume_state())
    assert state["data_cursor"] == 4
    assert state["prompt_filter"] == binding
    state["prompt_filter"]["selected_ids"].reverse()
    assert _run(resumed.resume_state())["prompt_filter"] == binding


@pytest.mark.parametrize("mode", ["absent", "explicit-off"])
def test_filter_disabled_preserves_legacy_format_and_rejects_binding(monkeypatch, tmp_path, mode):
    config = _filtered_config(tmp_path, mode)
    fakes = _initialize(_make_service(monkeypatch, tmp_path, config=config))
    _run(fakes.service.train(_admitted_groups(fakes), expected_version=0))
    state = _barrier_state(1, 2, 1)
    with pytest.raises(TrainerStateError, match="requires an enabled"):
        _run(fakes.service.save_checkpoint({**state, "prompt_filter": _binding()}))
    assert not fakes.engine.saved_resume_values
    _run(fakes.service.save_checkpoint(state))
    assert "prompt_filter" not in _read_sidecar(fakes.ckpt_root, 1)
    assert "prompt_filter" not in fakes.engine.saved_resume_values[-1]


def test_filter_binding_required_on_first_v0_save_and_sticky_afterward(monkeypatch, tmp_path):
    config = _filtered_config(tmp_path)
    fakes = _initialize(_make_service(monkeypatch, tmp_path, config=config))
    state = _empty_barrier_after(_run(fakes.service.resume_state()), config.algorithm)
    with pytest.raises(TrainerStateError, match="requires a checkpoint prompt_filter binding"):
        _run(fakes.service.save_checkpoint(state, optimizer_updated=False))
    assert not _run(fakes.service.save_checkpoint({**state, "prompt_filter": _binding()}, optimizer_updated=False))
    changed = _binding()
    changed["selected_ids"].reverse()
    with pytest.raises(TrainerStateError, match="changed after the initial save"):
        _run(fakes.service.save_checkpoint({**state, "prompt_filter": changed}, optimizer_updated=False))
    assert _run(fakes.service.resume_state())["prompt_filter"] == _binding()


@pytest.mark.parametrize(
    ("mode", "artifact", "fault", "message"),
    [
        ("on", "sidecar", "missing", "requires a checkpoint"),
        ("on", "dcp", "missing", "requires a checkpoint"),
        ("on", "dcp", "order", "bindings disagree"),
        ("on", "sidecar", "digests", "digests"),
        ("on", "dcp", "unknown", "binding fields"),
        ("on", "dcp", "duplicate", "distinct sample IDs"),
        ("on", "sidecar", "cursor", "data cursor"),
        ("on", "dcp", "cursor", "data cursor"),
        ("absent", "sidecar", "present", "requires an enabled"),
        ("explicit-off", "dcp", "present", "requires an enabled"),
    ],
)
def test_filter_resume_rejects_invalid_sidecar_or_dcp_binding(monkeypatch, tmp_path, mode, artifact, fault, message):
    records = {key: _barrier_state(1, 2, 1) for key in ("sidecar", "dcp")}
    if mode == "on":
        for state in records.values():
            state["prompt_filter"] = _binding()
    damaged = records[artifact]
    if fault == "missing":
        damaged.pop("prompt_filter")
    elif fault == "order":
        damaged["prompt_filter"]["selected_ids"].reverse()
    elif fault == "digests":
        damaged["prompt_filter"]["report_sha256"] = "not-a-digest"
    elif fault == "unknown":
        damaged["prompt_filter"]["extra"] = True
    elif fault == "duplicate":
        damaged["prompt_filter"]["selected_ids"] = ["first", "first"]
    elif fault == "cursor":
        damaged["data_cursor"] = 5
    elif fault == "present":
        damaged["prompt_filter"] = _binding()
    _write_sidecar(str(tmp_path / "rl-ckpt"), 1, records["sidecar"])
    fakes = _make_service(
        monkeypatch,
        tmp_path,
        config=_filtered_config(tmp_path, mode),
        num_completed_steps=1,
        restored_resume=records["dcp"],
    )
    with pytest.raises(TrainerStateError, match=message):
        _initialize(fakes)
