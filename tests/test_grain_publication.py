"""Check the final Grain commit independently of payload size and process-group setup."""

import json
from pathlib import Path

import pytest

from titaninfra.checkpointing import grain


def _write(step: Path, name: str) -> None:
    (step / ".metadata").write_text(name)
    (step / "READY").write_text(json.dumps({"writer": name}))


def test_competitor_cannot_replace_a_directory_during_the_commit(tmp_path, monkeypatch):
    target = tmp_path / "step-1"
    sync = grain.sync
    attempts = []

    def overlap(path):
        if path == tmp_path and (target / ".pending").exists() and not attempts:
            attempts.append(path)
            # A second attempt can finish its DCP while the first is committing.
            # It must not move the first attempt's pending directory.
            with pytest.raises(BlockingIOError):
                grain.publish(target, lambda stage: _write(stage, "second"))
        sync(path)

    monkeypatch.setattr(grain, "sync", overlap)
    grain.publish(target, lambda stage: _write(stage, "first"))
    assert attempts == [tmp_path]
    assert grain.latest(tmp_path) == target
    assert (target / ".metadata").read_text() == "first"


def test_a_staged_higher_step_cannot_skip_a_new_parent(tmp_path):
    def slower(stage):
        _write(stage, "stale")
        # Shards must be written outside the short finalization lock.
        grain.publish(tmp_path / "step-2", lambda path: _write(path, "other"))

    with pytest.raises(ValueError, match="parent"):
        grain.publish(tmp_path / "step-3", slower)
    assert grain.latest(tmp_path) == tmp_path / "step-2"
    assert not (tmp_path / "step-3").exists()


def test_rollback_never_unlinks_another_writers_marker(tmp_path, monkeypatch):
    target = tmp_path / "step-1"
    rename = Path.rename

    def ambiguous_rename(path, destination):
        if path == target / ".pending":
            # A filesystem error alone cannot establish ownership of the visible marker.
            destination.write_text("foreign")
            raise OSError("ambiguous commit")
        return rename(path, destination)

    monkeypatch.setattr(Path, "rename", ambiguous_rename)
    with pytest.raises(OSError, match="ambiguous commit"):
        grain.publish(target, lambda stage: _write(stage, "first"))
    assert (target / ".metadata").read_text() == "foreign"


def test_replaced_parent_seal_and_stale_migration_are_rejected(tmp_path):
    path = tmp_path / "step-1"
    grain.publish(path, lambda stage: _write(stage, "first"))
    parent = grain._CommitParent(path, grain.digest({"writer": "first"}))
    (path / "READY").write_text(json.dumps({"writer": "other"}))
    with pytest.raises(ValueError, match="parent receipt"):
        grain.publish(tmp_path / "step-2", lambda stage: _write(stage, "second"), parent=parent)
    with pytest.raises(ValueError, match="parent changed"):
        grain.publish(tmp_path / "step-3", lambda stage: _write(stage, "copy"), parent=grain._CommitParent(None))
    assert grain.latest(tmp_path) == path


def test_publication_lock_cannot_redirect_to_another_file(tmp_path):
    other = tmp_path / "other"
    other.write_text("unchanged")
    (tmp_path / ".grain-commit.lock").symlink_to(other)
    with pytest.raises(OSError):
        grain.publish(tmp_path / "step-1", lambda stage: _write(stage, "first"))
    assert grain.latest(tmp_path) is None
    assert other.read_text() == "unchanged"


def test_new_generation_fences_inflight_commit_even_if_parent_is_unchanged(tmp_path):
    first = grain.WriterGeneration("1" * 64, "2" * 64, 0, "3" * 64)
    second = grain.WriterGeneration(first.owner, "4" * 64, 1, first.plan_sha256)
    target = tmp_path / "step-1"
    grain.Selection(writer=first).claim(tmp_path)

    def overlap(stage):
        _write(stage, "first")
        grain.Selection(writer=second).claim(tmp_path)

    with pytest.raises(ValueError, match="unadmitted Grain writer"):
        grain.publish(target, overlap, writer=first)
    with pytest.raises(ValueError, match="unadmitted Grain writer"):
        grain.publish(target, lambda stage: _write(stage, "legacy"))
    assert grain.latest(tmp_path) is None
    grain.publish(target, lambda stage: _write(stage, "second"), writer=second)
    assert (target / ".metadata").read_text() == "second"
