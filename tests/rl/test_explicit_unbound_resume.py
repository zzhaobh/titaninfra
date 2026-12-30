"""Restore the requested ordinary RL checkpoint and its logging identity."""

import json
from types import SimpleNamespace

import pytest

from titaninfra.rl.lineage import restore_logging_lineage
from titaninfra.utils.resume import resolve_checkpoint_config


def _checkpoint(root, version):
    step = root / f"step-{version}"
    step.mkdir(parents=True)
    (step / ".metadata").touch()
    (step / "__0_0.distcp").write_text(f"weights-{version}", encoding="utf-8")
    (step / "rl_state.json").write_text(
        json.dumps({"logging_lineage": {"run_id": f"run-{version}", "attempt": 1, "wandb_run_id": f"wandb-{version}"}}),
        encoding="utf-8",
    )
    return step


def _setup(source, output, *, save_weights=True, stage="rl"):
    return resolve_checkpoint_config(
        resume_from=str(source),
        ckpt_subdir=output.name,
        dump_folder=str(output.parent),
        hf_ckpt_path=None,
        task_name=None,
        save_weights=save_weights,
        stage=stage,
    )


@pytest.mark.parametrize(("request_root", "version"), [(False, 1), (True, 2)])
def test_fork_selects_matching_policy_and_run_identity(tmp_path, request_root, version):
    root = tmp_path / "source"
    older = _checkpoint(root, 1)
    newer = _checkpoint(root, 2)
    request = root if request_root else older
    output = tmp_path / "output"
    train = SimpleNamespace(
        resume_from=str(request),
        logging=SimpleNamespace(run_id=None),
        wandb_run_id=None,
    )
    restore_logging_lineage(train)
    setup = _setup(request, output)

    assert [path.name for path in output.iterdir()] == [f"step-{version}"]
    assert (output / f"step-{version}" / "__0_0.distcp").read_text() == f"weights-{version}"
    assert (root / newer.name).is_dir()
    assert train.logging.run_id == f"run-{version}"
    assert train.wandb_run_id == f"wandb-{version}"
    assert setup.load_step == (-1 if request_root else version)


def test_read_only_explicit_step_selects_old_checkpoint_in_source(tmp_path):
    root = tmp_path / "source"
    older = _checkpoint(root, 1)
    _checkpoint(root, 2)
    output = tmp_path / "output"
    setup = _setup(older, output, save_weights=False)

    assert setup.ckpt_subdir == str(root)
    assert setup.load_step == 1
    assert not output.exists()


def test_explicit_checkpoint_cannot_rewind_writable_source(tmp_path):
    older = _checkpoint(tmp_path, 1)
    newer = _checkpoint(tmp_path, 2)

    with pytest.raises(ValueError, match="fresh checkpoint root"):
        _setup(older, tmp_path)

    assert _setup(newer, tmp_path).load_step == 2


def test_explicit_checkpoint_cannot_use_an_existing_branch(tmp_path):
    requested = _checkpoint(tmp_path / "source", 1)
    branch = tmp_path / "branch"
    target = _checkpoint(branch, 2)

    with pytest.raises(ValueError, match="already contains a checkpoint history"):
        _setup(requested, branch)

    assert list(branch.iterdir()) == [target]


@pytest.mark.parametrize("missing", [True, False])
def test_explicit_missing_or_incomplete_checkpoint_cannot_fall_back(tmp_path, missing):
    root = tmp_path / "source"
    _checkpoint(root, 2)
    older = root / "step-1"
    if not missing:
        older.mkdir()

    with pytest.raises(ValueError, match="step-1"):
        _setup(older, tmp_path / "output")

    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("stage", ["pretrain", "sft"])
def test_pretrain_and_sft_keep_selecting_latest_from_explicit_step_parent(tmp_path, stage):
    root = tmp_path / "source"
    older = _checkpoint(root, 1)
    _checkpoint(root, 2)
    output = tmp_path / "output"

    _setup(older, output, stage=stage)

    assert [path.name for path in output.iterdir()] == ["step-2"]


@pytest.mark.parametrize("via_link", [False, True])
def test_fork_rejects_output_nested_inside_input_before_creating_scratch(tmp_path, via_link):
    step = _checkpoint(tmp_path / "source", 1)
    root = step
    if via_link:
        root = tmp_path / "alias"
        root.symlink_to(step, target_is_directory=True)
    with pytest.raises(ValueError, match="inside the requested checkpoint"):
        _setup(step, root / "branch" / "checkpoints")
    assert not (step / "branch").exists()


@pytest.mark.parametrize("version", [0, 1])
@pytest.mark.parametrize("writable", [False, True])
def test_coordinator_prepares_once_and_workers_keep_selected_step(tmp_path, monkeypatch, version, writable):
    from titaninfra.rl.runtime.monarch import TrainerServiceFactory
    from titaninfra.rl.services import trainer
    from titaninfra.utils.resume import prepare_explicit_rl_resume

    source = tmp_path / "source"
    step = _checkpoint(source, version)
    _checkpoint(source, 2)
    target = tmp_path / "branch"
    chosen = prepare_explicit_rl_resume(step, target, save_weights=writable)
    train = SimpleNamespace(
        resume_from=str(step), ckpt_subdir=target.name, dump_folder=str(tmp_path),
        logging=SimpleNamespace(save_weights=writable),
    )
    config = SimpleNamespace(train=train)
    factory = TrainerServiceFactory(config, str(tmp_path), checkpoint_step=chosen)
    monkeypatch.setattr("titaninfra.rl.runtime.monarch._generator_configs", lambda config: [])
    monkeypatch.setattr(trainer, "RLTrainerService", lambda *args, **kwargs: kwargs["checkpoint_step"])
    for _ in range(4):
        assert factory.build() == version
        assert trainer._checkpoint_root(config) == (target if writable else source)
        assert trainer._engine_load_step(chosen, train.resume_from, -1) == version
    assert trainer._engine_load_step(None, train.resume_from, version) == version
    assert trainer._engine_load_step(0, None, -1) == -1
    assert target.exists() == writable
