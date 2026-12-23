"""Regression coverage for explicitly selecting a committed bound checkpoint."""

import json
from types import SimpleNamespace

import pytest

from titaninfra.rl.checkpoint_integrity import CheckpointIntegrityError, build_checkpoint_integrity
from titaninfra.rl.runtime.monarch import _bound_checkpoint_step

_DIGEST = "a" * 64


def _commit(root, step):
    path = root / f"step-{step}"
    path.mkdir(parents=True)
    (path / ".metadata").write_bytes(b"metadata")
    (path / "__0_0.distcp").write_bytes(f"weights-{step}".encode())
    (path / "rl_state.json").write_text(
        json.dumps(
            dict(
                schema_version=1,
                state="committed",
                policy_version=step,
                task_pair_digest=_DIGEST,
                checkpoint_integrity=build_checkpoint_integrity(path),
                logging_lineage=dict(run_id=f"step-{step}", attempt=1, wandb_run_id=None),
            )
        ),
        encoding="utf-8",
    )
    return path


def _config(destination, source, *, exclude=()):
    return SimpleNamespace(
        resources=SimpleNamespace(checkpoint_hash_workers=4),
        train=SimpleNamespace(
            dump_folder=str(destination.parent),
            ckpt_subdir=destination.name,
            resume_from=str(source),
            exclude_from_loading=list(exclude),
            logging=SimpleNamespace(run_id=None),
            wandb_run_id=None,
        )
    )


@pytest.mark.parametrize("later_commit", [True, False])
def test_explicit_step_is_selected_and_copied_to_fresh_root(tmp_path, later_commit):
    source = tmp_path / "source"
    requested = _commit(source, 2)
    if later_commit:
        _commit(source, 10)
    else:
        (source / "step-10").mkdir()
    target = tmp_path / "destination"

    assert _bound_checkpoint_step(_config(target, requested), _DIGEST) == 2
    assert [path.name for path in target.iterdir()] == ["step-2"]
    assert (target / "step-2" / "__0_0.distcp").read_bytes() == b"weights-2"


def test_explicit_missing_step_cannot_fall_back_to_latest(tmp_path):
    source = tmp_path / "source"
    _commit(source, 10)

    with pytest.raises(CheckpointIntegrityError, match="step-2"):
        _bound_checkpoint_step(_config(tmp_path / "destination", source / "step-2"), _DIGEST)


def test_explicit_damaged_step_cannot_fall_back_to_latest(tmp_path):
    source = tmp_path / "source"
    requested = _commit(source, 2)
    _commit(source, 10)
    (requested / "__0_0.distcp").write_bytes(b"damaged-2")

    with pytest.raises(CheckpointIntegrityError, match="step-2.*checksum"):
        _bound_checkpoint_step(_config(tmp_path / "destination", requested), _DIGEST)


def test_explicit_step_cannot_overwrite_another_checkpoint_root(tmp_path):
    requested = _commit(tmp_path / "source", 2)
    target = tmp_path / "destination"
    existing = _commit(target, 10)

    with pytest.raises(CheckpointIntegrityError, match="destination"):
        _bound_checkpoint_step(_config(target, requested), _DIGEST)

    assert [path.name for path in target.iterdir()] == [existing.name]
    assert (existing / "__0_0.distcp").read_bytes() == b"weights-10"


def test_explicit_step_cannot_rewind_in_place(tmp_path):
    requested = _commit(tmp_path, 2)
    _commit(tmp_path, 10)

    with pytest.raises(CheckpointIntegrityError, match="fresh"):
        _bound_checkpoint_step(_config(tmp_path, requested), _DIGEST)


def test_explicit_newest_checkpoint_can_resume_in_place(tmp_path):
    _commit(tmp_path, 2)
    newest = _commit(tmp_path, 10)

    assert _bound_checkpoint_step(_config(tmp_path, newest), _DIGEST) == 10


def test_root_resume_cannot_skip_incomplete_highest_step(tmp_path):
    source = tmp_path / "source"
    _commit(source, 2)
    (source / "step-10").mkdir()

    with pytest.raises(CheckpointIntegrityError, match="step-10"):
        _bound_checkpoint_step(_config(tmp_path / "destination", source), _DIGEST)


def test_bound_resume_rejects_excluded_checkpoint_state(tmp_path):
    requested = _commit(tmp_path, 2)

    with pytest.raises(CheckpointIntegrityError, match="exclude_from_loading"):
        _bound_checkpoint_step(_config(tmp_path, requested, exclude=("optimizer",)), _DIGEST)


def test_explicit_step_restores_its_own_logging_lineage(tmp_path):
    from titaninfra.rl.lineage import restore_logging_lineage

    requested = _commit(tmp_path, 2)
    _commit(tmp_path, 10)
    train = _config(tmp_path / "destination", requested).train

    restore_logging_lineage(train, bound=True)
    assert train.logging.run_id == "step-2"
