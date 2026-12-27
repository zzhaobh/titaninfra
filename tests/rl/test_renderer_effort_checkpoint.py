"""Check persisted Inkling rendering effort at the RL service barrier."""

import pytest

from examples.rl.inkling2_mini_grpo import build_config
from tests.rl.test_trainer_service import (
    _admitted_groups,
    _barrier_state,
    _config,
    _empty_barrier_after,
    _initialize,
    _make_service,
    _read_sidecar,
    _run,
    _write_sidecar,
)
from titaninfra.rl.services.trainer import TrainerStateError, _checkpoint_renderer_effort
from titaninfra.rl.trainer import RLTrainer, _resolve_run_effort

_KEY = "renderer_effort"


def _renderer_record(effort):
    return {"family": "inkling2_loop", "effort": effort}


def _bare_recipe(tmp_path):
    base = build_config(tmp_path)
    data = base.model_dump()
    del data["rollout"]["effort"]
    return type(base).model_validate(data)


def test_bare_mini_resolves_minimum_before_logging_without_mutating_archive(monkeypatch, tmp_path):
    config = _bare_recipe(tmp_path)
    archived = config.model_dump()
    monkeypatch.setattr(RLTrainer, "_run_with_output", lambda runner: runner._config)
    # Inspect the invocation before logging. Never reserve or probe the host's GPUs.
    def unexpected_runtime(*_):
        pytest.fail("renderer resolution must precede runtime creation")

    resolved = RLTrainer(config, runtime_factory=unexpected_runtime).run()
    assert resolved.rollout.effort == resolved.renderer.reasoning_effort == 0.0
    assert resolved.model_dump() == build_config(tmp_path).model_dump()
    assert config.model_dump() == archived
    assert config.renderer.reasoning_effort is config.rollout.effort is None


@pytest.mark.parametrize("source", ["auto", "root", "step"])
@pytest.mark.parametrize("saved", [None, 0.9, 0.0])
def test_bare_mini_preserves_checkpoint_effort_identity(tmp_path, source, saved):
    config = _bare_recipe(tmp_path)
    root = tmp_path / "checkpoints"
    state = {} if saved is None else {_KEY: _renderer_record(saved)}
    path = _write_sidecar(str(root), 1, state)
    if source != "auto":
        if source == "step":
            _write_sidecar(str(root), 2, {} if saved == 0.0 else {_KEY: _renderer_record(0.0)})
        train = config.train.model_copy(update={"resume_from": str(path.parent if source == "step" else root)})
        config = config.model_copy(update={"train": train})
    resolved = _resolve_run_effort(config)
    if saved == 0.0:
        assert resolved.renderer.reasoning_effort == resolved.rollout.effort == 0.0
    else:
        assert resolved.model_dump() == config.model_dump()
        assert _checkpoint_renderer_effort(resolved) == _renderer_record(0.9)


def test_launch_effort_respects_explicit_intent_and_other_families(tmp_path):
    for config in (
        build_config(tmp_path, reasoning_effort="medium"),
        build_config(tmp_path, legacy_reasoning_effort=True),
        _config(),
    ):
        assert _resolve_run_effort(config) is config


def _recipe(tmp_path, effort):
    recipe = build_config(
        tmp_path,
        gpus=4,
        reasoning_effort=None if effort == 0.1 else effort,
        legacy_reasoning_effort=effort == 0.1,
    )
    return recipe.model_copy(
        update={"train": recipe.train.model_copy(update={"ckpt_subdir": str(tmp_path / "rl-ckpt")})}
    )


def _make_mini_service(monkeypatch, tmp_path, **kwargs):
    return _make_service(
        monkeypatch,
        tmp_path,
        named_parameters={
            "vision_encoder.patch_embed.weight": True,
            "vision_encoder.merger.weight": True,
            "layers.0.attention.wq.weight": True,
        },
        **kwargs,
    )


@pytest.mark.parametrize(("effort", "expected"), [(0.0, 0.0), ("none", 0.0), ("minimal", 0.1), ("high", 0.9)])
def test_binding_uses_normalized_renderer_effort(effort, expected):
    recipe = build_config(reasoning_effort=effort)
    assert _checkpoint_renderer_effort(recipe) == _renderer_record(expected)


def test_first_save_and_empty_refresh_bind_zero_on_both_artifacts(monkeypatch, tmp_path):
    config = _recipe(tmp_path, 0.0)
    fakes = _initialize(_make_mini_service(monkeypatch, tmp_path, config=config))
    _run(fakes.service.train(_admitted_groups(fakes), expected_version=0))
    fakes.service._joint_state = None
    assert _run(fakes.service.save_checkpoint(_barrier_state(1, 2, 1)))
    mirror = fakes.engine.saved_resume_values[-1]
    assert mirror[_KEY] == _read_sidecar(fakes.ckpt_root, 1)[_KEY] == _renderer_record(0.0)
    assert _run(
        fakes.service.save_checkpoint(
            _empty_barrier_after(_barrier_state(1, 2, 1), config.algorithm), optimizer_updated=False
        )
    )
    assert len(fakes.engine.saved_resume_values) == 1
    restarted = _initialize(
        _make_mini_service(monkeypatch, tmp_path, config=config, num_completed_steps=1, restored_resume=mirror)
    )
    checked = _run(restarted.service.resume_state())
    checked[_KEY]["effort"] = 0.99
    assert _run(restarted.service.resume_state())[_KEY] == _renderer_record(0.0)


@pytest.mark.parametrize(
    ("requested", "sidecar_effort", "mirror_effort", "source"),
    [
        (0.1, 0.0, 0.0, "sidecar"),
        (0.0, 0.1, 0.1, "sidecar"),
        (0.0, 0.0, 0.1, "mirror"),
        (0.0, None, None, "sidecar"),
        (0.1, 0.1, None, "only one"),
        (0.1, None, 0.1, "only one"),
        (0.0, False, False, "sidecar"),
    ],
)
def test_resume_rejects_changed_or_one_sided_identity(
    monkeypatch, tmp_path, requested, sidecar_effort, mirror_effort, source
):
    sidecar, mirror = _barrier_state(1, 2, 1), _barrier_state(1, 2, 1)
    if sidecar_effort is not None:
        sidecar[_KEY] = _renderer_record(sidecar_effort)
    if mirror_effort is not None:
        mirror[_KEY] = _renderer_record(mirror_effort)
    _write_sidecar(str(tmp_path / "rl-ckpt"), 1, sidecar)
    config = _recipe(tmp_path, requested)
    with pytest.raises(TrainerStateError, match=rf"renderer_effort.*{source}"):
        _initialize(
            _make_mini_service(monkeypatch, tmp_path, config=config, num_completed_steps=1, restored_resume=mirror)
        )


def test_unsaved_policy_keeps_effort_across_consecutive_empty_draws(monkeypatch, tmp_path):
    config = _recipe(tmp_path, 0.0)
    train = config.train.model_copy(update={"ckpt_interval": 10, "enable_first_step_checkpoint": False})
    config = config.model_copy(update={"train": train})
    fakes = _initialize(_make_mini_service(monkeypatch, tmp_path, config=config))
    service = fakes.service
    _run(service.train(_admitted_groups(fakes), expected_version=0))
    state = _barrier_state(1, 2, 1)
    assert _run(service.save_checkpoint(state)) is False
    for _ in range(2):
        state = _empty_barrier_after(state, config.algorithm)
        assert _run(service.save_checkpoint(state, optimizer_updated=False)) is False

    current = _run(service.resume_state())
    assert current[_KEY] == _renderer_record(0.0)
    assert (current["policy_version"], current["step_serial"], current["data_cursor"]) == (1, 3, 6)
    assert not (tmp_path / "rl-ckpt" / "step-1").exists()
    _run(service.train(_admitted_groups(fakes), expected_version=1))
    assert _run(service.save_checkpoint(_barrier_state(2, 8, 4), force=True))
    (mirror,) = fakes.engine.saved_resume_values
    assert mirror[_KEY] == _read_sidecar(fakes.ckpt_root, 2)[_KEY] == _renderer_record(0.0)


def test_legacy_empty_refresh_preserves_omission_until_next_real_save(monkeypatch, tmp_path):
    config = _recipe(tmp_path, 0.1)
    legacy = _barrier_state(1, 2, 1)
    _write_sidecar(str(tmp_path / "rl-ckpt"), 1, legacy)
    fakes = _initialize(
        _make_mini_service(monkeypatch, tmp_path, config=config, num_completed_steps=1, restored_resume=legacy)
    )
    assert _run(
        fakes.service.save_checkpoint(
            _empty_barrier_after(_barrier_state(1, 2, 1), config.algorithm), optimizer_updated=False
        )
    )
    assert _KEY not in _read_sidecar(fakes.ckpt_root, 1)
    assert not fakes.engine.saved_resume_values
    _run(fakes.service.train(_admitted_groups(fakes), expected_version=1))
    assert _run(fakes.service.save_checkpoint(_barrier_state(2, 6, 3)))
    assert (
        fakes.engine.saved_resume_values[-1][_KEY] == _read_sidecar(fakes.ckpt_root, 2)[_KEY] == _renderer_record(0.1)
    )


def test_non_inkling_has_no_renderer_effort_binding():
    assert _checkpoint_renderer_effort(_config()) is None


def test_explicit_step_rejects_incompatible_sidecar_before_engine_load(monkeypatch, tmp_path):
    state = _barrier_state(1, 2, 1)
    state[_KEY] = _renderer_record(0.1)
    _write_sidecar(str(tmp_path / "rl-ckpt"), 1, state)
    fakes = _make_mini_service(monkeypatch, tmp_path, config=_recipe(tmp_path, 0.0))
    fakes.service._checkpoint_step = 1
    with pytest.raises(TrainerStateError, match="renderer_effort.*existing checkpoint sidecar"):
        _initialize(fakes)
    assert not fakes.engine.calls
