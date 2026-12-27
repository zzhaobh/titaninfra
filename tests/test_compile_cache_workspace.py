"""Ownership and restart boundaries for the node-local build workspace."""

import subprocess
import sys
from pathlib import Path

import pytest

from titaninfra.compile_cache.workspace import acquire_workspace

KEY = "ab" * 32


def test_success_reuses_exact_native_path_and_private_runs_preserve_it(tmp_path: Path) -> None:
    root = tmp_path / "cache"
    with acquire_workspace(root, key=KEY, persistent=True) as first:
        assert not first.reused and first.reason == "fresh"
        assert first.path.parent == root / KEY
        for directory in (root, root / KEY, first.path):
            assert directory.stat().st_mode & 0o777 == 0o700
        (first.path / "runtime").mkdir()
    with acquire_workspace(root, key=KEY, persistent=False) as cold:
        assert cold.reason == "private" and not cold.reused
        assert cold.path != first.path and cold.path.is_dir()
    with acquire_workspace(root, key=KEY, persistent=False) as other:
        assert other.path not in (cold.path, first.path)
    with acquire_workspace(root, key=KEY, persistent=True) as warm:
        assert warm.path == first.path and warm.reused and warm.reason == "reused"
        assert (warm.path / "runtime").is_dir()


def test_exception_during_reuse_preserves_but_never_reopens_failed_build(tmp_path: Path) -> None:
    with acquire_workspace(tmp_path, key=KEY, persistent=True) as first:
        pass
    with pytest.raises(RuntimeError, match="interrupted"):
        with acquire_workspace(tmp_path, key=KEY, persistent=True) as failed:
            assert failed.path == first.path
            (failed.path / "partial").touch()
            raise RuntimeError("interrupted")
    with acquire_workspace(tmp_path, key=KEY, persistent=True) as retry:
        assert not retry.reused and retry.path != first.path
        assert (failed.path / "partial").exists()
    with acquire_workspace(tmp_path, key=KEY, persistent=True) as warm:
        assert warm.reused and warm.path == retry.path


_CHILD = """
import os, sys
from pathlib import Path
from titaninfra.compile_cache.workspace import acquire_workspace
assert "torch" not in sys.modules
with acquire_workspace(Path(sys.argv[1]), key=sys.argv[2], persistent=True) as ws:
    print(ws.reason, ws.path, flush=True)
    if sys.argv[3] == "crash":
        os._exit(13)
"""


def _child(root: Path, *, crash: bool) -> tuple[str, Path]:
    result = subprocess.run(
        [sys.executable, "-c", _CHILD, str(root), KEY, "crash" if crash else "finish"],
        text=True,
        capture_output=True,
        timeout=10,
    )
    assert result.returncode == (13 if crash else 0), result.stderr
    reason, path = result.stdout.strip().split(" ", 1)
    return reason, Path(path)


def test_concurrent_process_does_not_wait_or_publish(tmp_path: Path) -> None:
    with acquire_workspace(tmp_path, key=KEY, persistent=True) as owner:
        reason, private = _child(tmp_path, crash=False)
        assert reason == "busy" and private.is_dir() and private != owner.path
    assert _child(tmp_path, crash=False) == ("reused", owner.path)


def test_process_exit_releases_lock_and_invalidates_old_success(tmp_path: Path) -> None:
    with acquire_workspace(tmp_path, key=KEY, persistent=True) as owner:
        pass
    assert _child(tmp_path, crash=True) == ("reused", owner.path)
    with acquire_workspace(tmp_path, key=KEY, persistent=True) as retry:
        assert retry.reason == "fresh" and retry.path != owner.path


@pytest.mark.parametrize("key", ["../outside", "0" * 63, KEY.upper(), "z" * 64, KEY + "\n"])
def test_reject_invalid_key_before_creating_root(tmp_path: Path, key: str) -> None:
    root = tmp_path / "cache"
    with pytest.raises(ValueError), acquire_workspace(root, key=key, persistent=True):
        pytest.fail("unsafe key admitted")
    assert not root.exists()


def test_reject_relative_and_traversing_roots(tmp_path: Path) -> None:
    for root in (Path("relative"), tmp_path / "foo" / ".." / "bar"):
        with pytest.raises(ValueError), acquire_workspace(root, key=KEY, persistent=True):
            pytest.fail("unsafe root admitted")


@pytest.mark.parametrize("level", ["ancestor", "root", "key", "workspace", "ready"])
def test_refuse_symlinks(tmp_path: Path, level: str) -> None:
    root = tmp_path / "parent" / "cache"
    with acquire_workspace(root, key=KEY, persistent=True) as ws:
        pass
    victim = {
        "ancestor": root.parent,
        "root": root,
        "key": root / KEY,
        "workspace": ws.path,
        "ready": root / KEY / "ready",
    }[level]
    target = victim.rename(tmp_path / "target")
    victim.symlink_to(target)
    with pytest.raises(ValueError), acquire_workspace(root, key=KEY, persistent=True):
        pytest.fail("symlink admitted")
    assert target.exists()


@pytest.mark.parametrize("level", ["root", "key", "workspace"])
def test_refuse_untrusted_directory_permissions(tmp_path: Path, level: str) -> None:
    root = tmp_path / "cache"
    with acquire_workspace(root, key=KEY, persistent=True) as ws:
        pass
    victim = {"root": root, "key": root / KEY, "workspace": ws.path}[level]
    victim.chmod(0o777)
    with pytest.raises(ValueError), acquire_workspace(root, key=KEY, persistent=True):
        pytest.fail("untrusted directory admitted")


@pytest.mark.parametrize("replacement", ["file", "dangling_link"])
def test_existing_non_directory_is_not_an_evicted_build(tmp_path: Path, replacement: str) -> None:
    with acquire_workspace(tmp_path, key=KEY, persistent=True) as ws:
        pass
    marker = tmp_path / KEY / "ready"
    ws.path.rmdir()
    if replacement == "file":
        ws.path.touch(mode=0o600)
    else:
        ws.path.symlink_to(tmp_path / "missing")
    with pytest.raises(ValueError), acquire_workspace(tmp_path, key=KEY, persistent=True):
        pytest.fail("invalid workspace treated as a cache miss")
    assert marker.read_text() == ws.path.name
    assert ws.path.is_symlink() if replacement == "dangling_link" else ws.path.is_file()


def test_ready_cannot_redirect_to_another_directory(tmp_path: Path) -> None:
    with acquire_workspace(tmp_path, key=KEY, persistent=True):
        pass
    (tmp_path / KEY / "ready").write_text("../outside")
    with pytest.raises(ValueError), acquire_workspace(tmp_path, key=KEY, persistent=True):
        pytest.fail("traversal admitted")


def test_foreign_owner_is_rejected_even_with_private_permissions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("os.geteuid", lambda: tmp_path.stat().st_uid + 1)
    with pytest.raises(ValueError), acquire_workspace(tmp_path, key=KEY, persistent=False):
        pytest.fail("foreign cache admitted")


def test_ready_hard_link_cannot_consume_another_keys_success(tmp_path: Path) -> None:
    other_key = "cd" * 32
    with acquire_workspace(tmp_path, key=KEY, persistent=True):
        pass
    with acquire_workspace(tmp_path, key=other_key, persistent=False):
        pass
    original = tmp_path / KEY / "ready"
    (tmp_path / other_key / "ready").hardlink_to(original)
    with pytest.raises(ValueError), acquire_workspace(tmp_path, key=KEY, persistent=True):
        pytest.fail("hard-linked success marker admitted")
    assert original.exists()


@pytest.mark.parametrize("size", [0, 1, 5, 6, 7, 37])
def test_truncated_ready_publishes_only_after_success(tmp_path: Path, size: int) -> None:
    with acquire_workspace(tmp_path, key=KEY, persistent=True) as prior:
        pass
    marker = tmp_path / KEY / "ready"
    prefix = marker.read_bytes()[:size]
    marker.write_bytes(prefix)
    with pytest.raises(RuntimeError, match="interrupted"):
        with acquire_workspace(tmp_path, key=KEY, persistent=True) as failed:
            assert failed.reason == "truncated" and not failed.reused
            assert failed.path != prior.path
            raise RuntimeError("interrupted")
    assert marker.read_bytes() == prefix

    with acquire_workspace(tmp_path, key=KEY, persistent=True) as current:
        assert current.reason == "truncated" and current.path not in (prior.path, failed.path)
        with acquire_workspace(tmp_path, key=KEY, persistent=True) as busy:
            assert busy.reason == "busy" and busy.path != current.path
        assert marker.read_bytes() == prefix
    assert prior.path.is_dir() and marker.read_text() == current.path.name
    with acquire_workspace(tmp_path, key=KEY, persistent=True) as reused:
        assert reused.reused and reused.path == current.path


@pytest.mark.parametrize("content", [b"B", b"built", b"build-0A", b"build-00/", b"build-\n", b"build-" + b"a" * 33])
def test_other_invalid_markers_still_fail_closed(tmp_path: Path, content: bytes) -> None:
    with acquire_workspace(tmp_path, key=KEY, persistent=True):
        pass
    marker = tmp_path / KEY / "ready"
    marker.write_bytes(content)
    with (
        pytest.raises(ValueError, match="Invalid cache workspace marker"),
        acquire_workspace(tmp_path, key=KEY, persistent=True),
    ):
        pytest.fail("malformed marker admitted")
    assert marker.read_bytes() == content


@pytest.mark.parametrize("unsafe", ["symlink", "hardlink", "public"])
def test_empty_ready_must_still_be_private(tmp_path: Path, unsafe: str) -> None:
    with acquire_workspace(tmp_path, key=KEY, persistent=True):
        pass
    marker = tmp_path / KEY / "ready"
    marker.write_bytes(b"")
    if unsafe == "symlink":
        target = marker.rename(tmp_path / "target")
        marker.symlink_to(target)
    elif unsafe == "hardlink":
        (tmp_path / "other").hardlink_to(marker)
    else:
        marker.chmod(0o644)
    with pytest.raises(ValueError, match="private"), acquire_workspace(tmp_path, key=KEY, persistent=True):
        pytest.fail("unsafe marker treated as a cache miss")
