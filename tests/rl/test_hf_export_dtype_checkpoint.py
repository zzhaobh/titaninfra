"""Checkpoint-level publication precision binding without task-pair identity."""

import pytest

from tests.rl.test_renderer_effort_checkpoint import _make_mini_service, _renderer_record
from tests.rl.test_renderer_effort_checkpoint import _recipe as _mini_recipe
from tests.rl.test_trainer_service import (
    _admitted_groups,
    _barrier_state,
    _empty_barrier_after,
    _initialize,
    _read_sidecar,
    _run,
    _write_sidecar,
)
from titaninfra.rl.services.trainer import TrainerStateError

_KEY = "match_inkling2_hf_export_dtypes"


def _recipe(tmp_path, enabled):
    config = _mini_recipe(tmp_path, effort=0.0)
    return config.model_copy(update={"weights": config.weights.model_copy(update={_KEY: enabled})})


def _mini_checkpoint():
    # Both artifacts must bind the same renderer even when the export mode differs.
    return {**_barrier_state(1, 2, 1), "renderer_effort": _renderer_record(0.0)}


@pytest.mark.parametrize("enabled", [False, True])
def test_export_dtype_checkpoint_save_refresh_and_resume(monkeypatch, tmp_path, enabled):
    config = _recipe(tmp_path, enabled)
    fakes = _initialize(_make_mini_service(monkeypatch, tmp_path, config=config))
    _run(fakes.service.train(_admitted_groups(fakes), expected_version=0))
    assert _run(fakes.service.save_checkpoint(_barrier_state(1, 2, 1)))
    mirror = fakes.engine.saved_resume_values[-1]
    expected = _mini_checkpoint()
    if enabled:
        expected[_KEY] = True
    assert mirror == _read_sidecar(fakes.ckpt_root, 1) == expected

    assert _run(
        fakes.service.save_checkpoint(
            _empty_barrier_after(_barrier_state(1, 2, 1), config.algorithm), optimizer_updated=False
        )
    )
    assert len(fakes.engine.saved_resume_values) == 1
    restarted = _initialize(
        _make_mini_service(monkeypatch, tmp_path, config=config, num_completed_steps=1, restored_resume=mirror)
    )
    updated = _empty_barrier_after(expected, config.algorithm)
    assert _read_sidecar(fakes.ckpt_root, 1) == updated
    assert _run(restarted.service.resume_state()) == {**updated, "consecutive_empty": 1}


@pytest.mark.parametrize(
    ("enabled", "sidecar_mode", "mirror_mode", "source"),
    [
        (True, {}, {}, "committed checkpoint sidecar"),
        (False, {_KEY: True}, {_KEY: True}, "committed checkpoint sidecar"),
        (False, {_KEY: False}, {}, "committed checkpoint sidecar"),
        (True, {_KEY: True}, {}, "restored DCP mirror"),
        (True, {_KEY: True}, {_KEY: 1}, "restored DCP mirror"),
    ],
)
def test_resume_refuses_export_dtype_mismatch(monkeypatch, tmp_path, enabled, sidecar_mode, mirror_mode, source):
    barrier = _mini_checkpoint()
    _write_sidecar(str(tmp_path / "rl-ckpt"), 1, {**barrier, **sidecar_mode})
    fakes = _make_mini_service(
        monkeypatch,
        tmp_path,
        config=_recipe(tmp_path, enabled),
        num_completed_steps=1,
        restored_resume={**barrier, **mirror_mode},
    )
    with pytest.raises(TrainerStateError, match=f"{_KEY} differs from {source}"):
        _initialize(fakes)


@pytest.mark.parametrize("optimizer_updated", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
def test_same_step_cannot_rewrite_export_dtype_identity(monkeypatch, tmp_path, optimizer_updated, enabled):
    config = _recipe(tmp_path, enabled)
    fakes = _initialize(_make_mini_service(monkeypatch, tmp_path, config=config))
    _run(fakes.service.train(_admitted_groups(fakes), expected_version=0))
    barrier = _barrier_state(1, 2, 1)
    assert _run(fakes.service.save_checkpoint(barrier))
    bad = _mini_checkpoint()
    if not enabled:
        bad[_KEY] = True
    _write_sidecar(fakes.ckpt_root, 1, bad)
    with pytest.raises(TrainerStateError, match=f"{_KEY} differs from existing checkpoint sidecar"):
        _run(
            fakes.service.save_checkpoint(
                _empty_barrier_after(barrier, config.algorithm), optimizer_updated=optimizer_updated
            )
        )
    assert len(fakes.engine.saved_resume_values) == 1
    assert _read_sidecar(fakes.ckpt_root, 1) == bad
