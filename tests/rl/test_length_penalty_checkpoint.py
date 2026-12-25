"""The training reward shaping configuration is part of the RL barrier identity."""

import pytest

from tests.rl.test_trainer_service import (
    _admitted_groups,
    _algorithm,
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
from titaninfra.config import LengthPenaltyConfig
from titaninfra.rl.services.trainer import TrainerStateError

_POLICY = LengthPenaltyConfig(max_penalty=0.15)


def _recipe(tmp_path, penalty):
    return _config(
        train=_train(ckpt_subdir=str(tmp_path / "rl-ckpt")),
        algorithm=_algorithm(length_penalty=penalty),
    )


@pytest.mark.parametrize("penalty", [None, _POLICY])
def test_length_penalty_checkpoint_save_refresh_and_resume(monkeypatch, tmp_path, penalty):
    config = _recipe(tmp_path, penalty)
    fakes = _initialize(_make_service(monkeypatch, tmp_path, config=config))
    _run(fakes.service.train(_admitted_groups(fakes), expected_version=0))
    initial = _barrier_state(1, 2, 1)
    updated = _empty_barrier_after(initial, config.algorithm)
    if penalty is not None:
        settings = penalty.model_dump(mode="json")
        initial["length_penalty"] = settings
        updated["length_penalty"] = settings
    assert _run(fakes.service.save_checkpoint(_barrier_state(1, 2, 1)))
    mirror = fakes.engine.saved_resume_values[-1]
    assert mirror == _read_sidecar(fakes.ckpt_root, 1) == initial
    assert _run(
        fakes.service.save_checkpoint(
            _empty_barrier_after(_barrier_state(1, 2, 1), config.algorithm), optimizer_updated=False
        )
    )
    assert len(fakes.engine.saved_resume_values) == 1
    assert _read_sidecar(fakes.ckpt_root, 1) == updated
    restarted = _initialize(
        _make_service(monkeypatch, tmp_path, config=config, num_completed_steps=1, restored_resume=mirror)
    )
    observed = _run(restarted.service.resume_state())
    runtime_state = {**updated, "consecutive_empty": 1}
    assert observed == runtime_state
    if penalty is not None:
        observed["length_penalty"]["free_tokens"] = 999
        assert _run(restarted.service.resume_state()) == runtime_state


@pytest.mark.parametrize("penalty", [None, _POLICY])
def test_first_checkpoint_needs_no_previous_joint_state(monkeypatch, tmp_path, penalty):
    config = _recipe(tmp_path, penalty)
    fakes = _initialize(_make_service(monkeypatch, tmp_path, config=config))
    _run(fakes.service.train(_admitted_groups(fakes), expected_version=0))
    # The interruption and lineage harnesses enter their first barrier with
    # an initialized trainer seam that has no previous committed joint state.
    fakes.service._joint_state = None
    state = _barrier_state(1, 2, 1)
    assert _run(fakes.service.save_checkpoint(state))
    if penalty is not None:
        state["length_penalty"] = penalty.model_dump(mode="json")
    assert fakes.engine.saved_resume_values[-1] == _read_sidecar(fakes.ckpt_root, 1) == state


@pytest.mark.parametrize(
    ("cause", "reported"),
    [
        ("enabled_against_old", "committed checkpoint sidecar"),
        ("disabled_against_enabled", "committed checkpoint sidecar"),
        ("different_config", "committed checkpoint sidecar"),
        ("sidecar_changed", "committed checkpoint sidecar"),
        ("missing_mirror", "restored DCP mirror"),
        ("mirror_changed", "restored DCP mirror"),
    ],
)
def test_resume_refuses_reward_identity_mismatch(monkeypatch, tmp_path, cause, reported):
    sidecar = _barrier_state(1, 2, 1)
    mirror = _barrier_state(1, 2, 1)
    live = _POLICY
    if cause != "enabled_against_old":
        sidecar["length_penalty"] = _POLICY.model_dump(mode="json")
        if cause != "missing_mirror":
            mirror["length_penalty"] = _POLICY.model_dump(mode="json")
    if cause == "disabled_against_enabled":
        live = None
    elif cause == "different_config":
        live = LengthPenaltyConfig(max_penalty=0.2)
    elif cause == "sidecar_changed":
        sidecar["length_penalty"]["min_delta_tokens"] = True
    elif cause == "mirror_changed":
        mirror["length_penalty"].pop("ramp_tokens")
    config = _recipe(tmp_path, live)
    _write_sidecar(str(tmp_path / "rl-ckpt"), 1, sidecar)
    fakes = _make_service(monkeypatch, tmp_path, config=config, num_completed_steps=1, restored_resume=mirror)
    with pytest.raises(TrainerStateError, match=f"length_penalty differs from {reported}"):
        _initialize(fakes)


@pytest.mark.parametrize("optimizer_updated", [False, True])
def test_existing_sidecar_identity_is_checked_before_a_rewrite(monkeypatch, tmp_path, optimizer_updated):
    config = _recipe(tmp_path, _POLICY)
    fakes = _initialize(_make_service(monkeypatch, tmp_path, config=config))
    _run(fakes.service.train(_admitted_groups(fakes), expected_version=0))
    state = _barrier_state(1, 2, 1)
    _run(fakes.service.save_checkpoint(state))
    bad = {**state, "length_penalty": LengthPenaltyConfig(max_penalty=0.3).model_dump(mode="json")}
    _write_sidecar(fakes.ckpt_root, 1, bad)
    with pytest.raises(TrainerStateError, match="existing checkpoint sidecar"):
        _run(
            fakes.service.save_checkpoint(
                _empty_barrier_after(state, config.algorithm), optimizer_updated=optimizer_updated
            )
        )
    assert len(fakes.engine.saved_resume_values) == 1
    assert _read_sidecar(fakes.ckpt_root, 1) == bad
    assert _run(fakes.service.resume_state())["step_serial"] == 1


def test_controller_cannot_supply_a_conflicting_reward_identity(monkeypatch, tmp_path):
    config = _recipe(tmp_path, _POLICY)
    fakes = _initialize(_make_service(monkeypatch, tmp_path, config=config))
    _run(fakes.service.train(_admitted_groups(fakes), expected_version=0))
    payload = {**_barrier_state(1, 2, 1), "length_penalty": None}
    with pytest.raises(TrainerStateError, match="requested checkpoint state"):
        _run(fakes.service.save_checkpoint(payload))
    assert not fakes.engine.saved_resume_values
