"""Cheap local compiler-cache change detection, separate from shared seed verification."""

import os
import re
import time
from pathlib import Path

import pytest

from titaninfra.compile_cache.integrity import snapshot_local_cache


def test_snapshot_is_stable_and_never_opens_artifact_bytes(tmp_path: Path) -> None:
    data = tmp_path / "heavy.so"
    with data.open("wb") as stream:
        stream.truncate(1 << 31)
    data.chmod(0)
    digest = snapshot_local_cache(tmp_path)
    assert re.fullmatch("[a-f0-9]{64}", digest)
    assert snapshot_local_cache(tmp_path) == digest


@pytest.mark.parametrize("mutation", ["delete", "add", "rename", "replace", "truncate", "rewrite", "chmod", "mkdir"])
def test_detect_local_changes(tmp_path: Path, mutation: str) -> None:
    cache = tmp_path / "triton"
    cache.mkdir()
    artifact = cache / "kernel.cubin"
    artifact.write_bytes(b"abcd")
    original = artifact.stat()
    before = snapshot_local_cache(tmp_path)
    if mutation == "delete":
        artifact.unlink()
    elif mutation == "add":
        (cache / "extra").touch()
    elif mutation == "rename":
        artifact.rename(cache / "new")
    elif mutation == "replace":
        replacement = cache / "new"
        replacement.write_bytes(b"abcd")
        replacement.replace(artifact)
    elif mutation == "truncate":
        artifact.write_bytes(b"")
    elif mutation == "rewrite":
        # Let the next Linux filesystem timestamp tick distinguish this in-place write.
        time.sleep(0.02)
        artifact.write_bytes(b"dcba")
        os.utime(artifact, ns=(original.st_atime_ns, original.st_mtime_ns))
    elif mutation == "chmod":
        artifact.chmod(0o700)
    else:
        (cache / "empty").mkdir()
    assert snapshot_local_cache(tmp_path) != before


def test_access_time_is_not_a_change(tmp_path: Path) -> None:
    artifact = tmp_path / "kernel"
    artifact.write_bytes(b"contents")
    before = snapshot_local_cache(tmp_path)
    assert artifact.read_bytes() == b"contents"
    assert snapshot_local_cache(tmp_path) == before


_GENERATED = "flashinfer/.cache/flashinfer/0.7.6.post1/90a/generated/flashinfer/trtllm"


@pytest.mark.parametrize("folder,kind", [("batched_gemm", "bmm"), ("gemm", "gemm")])
def test_generated_include_links_are_recorded_without_traversal(tmp_path: Path, folder: str, kind: str) -> None:
    root = tmp_path / "runtime"
    root.mkdir(mode=0o700)
    link = root / _GENERATED / folder / f"trtllmGen_{kind}_export"
    link.parent.mkdir(parents=True)
    external = tmp_path / "cubins" / "include" / link.name
    external.mkdir(parents=True)
    link.symlink_to(external)
    before = snapshot_local_cache(root)
    # Neither the new header nor an invalid link in the external subtree is visited.
    (external / "header.h").touch()
    (external / "cycle").symlink_to(root)
    assert snapshot_local_cache(root) == before
    link.unlink()
    link.symlink_to(tmp_path / "another" / "include" / link.name)
    assert snapshot_local_cache(root) != before


@pytest.mark.parametrize("kind", ["file", "directory", "dangling", "misplaced", "wrong_target", "hardlink", "fifo"])
def test_unexpected_entries_are_rejected(tmp_path: Path, kind: str) -> None:
    root = tmp_path / "runtime"
    root.mkdir(mode=0o700)
    outside = tmp_path / "outside"
    outside.touch()
    path = root / "payload"
    if kind == "file":
        path.symlink_to(outside)
    elif kind == "directory":
        path.symlink_to(tmp_path)
    elif kind == "dangling":
        path.symlink_to("missing")
    elif kind == "misplaced":
        name = "trtllmGen_bmm_export"
        (root / name).symlink_to(tmp_path / "include" / name)
    elif kind == "wrong_target":
        link = root / _GENERATED / "batched_gemm" / "trtllmGen_bmm_export"
        link.parent.mkdir(parents=True)
        link.symlink_to(outside)
    elif kind == "hardlink":
        path.hardlink_to(outside)
    else:
        os.mkfifo(path)
    with pytest.raises(ValueError):
        snapshot_local_cache(root)


def test_require_absolute_private_root_without_symlink_or_traversal(tmp_path: Path) -> None:
    root = tmp_path / "runtime"
    root.mkdir(mode=0o700)
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path)
    for invalid in (Path("relative"), alias / "runtime", root / ".." / "runtime"):
        with pytest.raises(ValueError):
            snapshot_local_cache(invalid)
    root.chmod(0o755)
    with pytest.raises(ValueError):
        snapshot_local_cache(root)


def test_reject_untrusted_child_and_foreign_ownership(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    child = tmp_path / "file"
    child.touch()
    child.chmod(0o666)
    with pytest.raises(ValueError):
        snapshot_local_cache(tmp_path)
    child.chmod(0o600)
    monkeypatch.setattr(os, "geteuid", lambda: tmp_path.stat().st_uid + 1)
    with pytest.raises(ValueError):
        snapshot_local_cache(tmp_path)
