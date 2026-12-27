"""Cache preparation stays private across user file masks and rejects cyclic links."""

import subprocess
import sys
from pathlib import Path

import pytest

from titaninfra.compile_cache import launch
from titaninfra.compile_cache.artifacts import prepare_runtime_cache, seal_runtime_cache
from titaninfra.compile_cache.workspace import acquire_workspace
from titaninfra.config import CompileCacheConfig

_IDENTITY = dict.fromkeys(("torch", "triton", "flashinfer", "vllm", "cuda", "driver", "gpu", "build"), "test")
_IDENTITY["arch"] = "9.0"


def _run_private_cache(root: Path, expected_source: str) -> None:
    launch.workload_compatibility = lambda profile: _IDENTITY
    policy = CompileCacheConfig(directory=str(root / "node"))
    with launch.cache_session(policy, {}) as session:
        assert session.source == expected_source
    assert session.reusable
    if session.source == "fresh":
        source = root / "source"
        kernel = source / "inductor" / "ab" / ("a" * 64 + ".best_config")
        kernel.parent.mkdir(parents=True)
        kernel.write_text('{"configs_hash":"test"}')
        manifest = root / "manifest.json"
        digest = seal_runtime_cache(source, manifest, compatibility=_IDENTITY)
        prepare_runtime_cache(root / "warm", mode="warm", compatibility=_IDENTITY, seed=manifest, seed_sha256=digest)
    for runtime in (session.runtime, root / "warm"):
        for entry in runtime.rglob("*"):
            assert entry.stat().st_mode & 0o777 == (0o700 if entry.is_dir() else 0o600), entry


def test_private_runtime_across_processes_with_group_writable_umask(tmp_path: Path):
    script = """
import sys
from pathlib import Path
from tests.test_compile_cache_private_path import _run_private_cache
_run_private_cache(Path(sys.argv[1]), sys.argv[2])
"""
    for source in ("fresh", "local"):
        subprocess.run(
            [sys.executable, "-B", "-c", script, str(tmp_path.resolve()), source],
            cwd=Path(__file__).resolve().parents[1],
            check=True,
            umask=0o002,
            timeout=20,
        )


def _prepare_in_subprocess(root: Path) -> None:
    from tests.rl.public_config_fixtures import _make_config
    from titaninfra.compile_cache import flashinfer

    # Keep the real subprocess boundary and its inherited file mask. Only replace
    # device qualification and the CUDA compiler with a plain Python writer.
    run = subprocess.run
    writer = """
import os
from pathlib import Path
directory = Path(os.environ["FLASHINFER_CACHE_DIR"]) / "cached_ops"
directory.mkdir()
(directory / "module.so").write_bytes(b"cpu stub")
"""

    def build(command, **options):
        assert command[3] == "titaninfra.compile_cache.flashinfer"
        return run([sys.executable, "-IB", "-c", writer], **options)

    launch.workload_compatibility = lambda profile: _IDENTITY
    flashinfer.prewarm_environment = lambda runtime: {"CUDA_VISIBLE_DEVICES": ""}
    launch.subprocess.run = build
    prepared = launch.prepare_rl_cache(_make_config(), policy=CompileCacheConfig(directory=str(root / "node")))
    assert prepared is not None and prepared.source == "fresh"
    caller = root / "caller"
    caller.write_text(str(prepared.runtime))
    assert caller.stat().st_mode & 0o777 == 0o664


def test_preparation_is_private_without_changing_caller_umask(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    script = """
import sys
from pathlib import Path
from tests.test_compile_cache_private_path import _prepare_in_subprocess
_prepare_in_subprocess(Path(sys.argv[1]))
"""
    subprocess.run(
        [sys.executable, "-B", "-c", script, str(root)],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
        umask=0o002,
        timeout=20,
    )
    monkeypatch.setattr(launch, "workload_compatibility", lambda profile: _IDENTITY)
    with launch.cache_session(CompileCacheConfig(directory=str(root / "node")), {}) as resumed:
        assert resumed.source == "local" and resumed.runtime == Path((root / "caller").read_text())
        module = resumed.runtime / "flashinfer/.cache/flashinfer/cached_ops/module.so"
        assert module.read_bytes() == b"cpu stub"
        assert module.parent.stat().st_mode & 0o777 == 0o700
        assert module.stat().st_mode & 0o777 == 0o600


def test_group_writable_backend_output_is_not_published(tmp_path, monkeypatch):
    monkeypatch.setattr(launch, "workload_compatibility", lambda profile: _IDENTITY)
    policy = CompileCacheConfig(directory=str(tmp_path.resolve() / "node"))
    with launch.cache_session(policy, {}) as first:
        module = first.runtime / "flashinfer/.cache/flashinfer/module.so"
        module.write_bytes(b"cpu stub")
        module.chmod(0o664)
    assert not first.reusable and not (first.runtime.parent.parent / "ready").exists()
    with launch.cache_session(policy, {}) as resumed:
        assert resumed.source == "fresh" and resumed.runtime != first.runtime


def test_cyclic_seed_falls_back_only_in_auto(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = tmp_path.resolve()
    shared = root / "shared"
    shared.mkdir()
    manifest = shared / "manifest.json"
    manifest.symlink_to(manifest.name)
    options = dict(directory=str(root / "node"), shared_directory=str(shared), seed_sha256="0" * 64)
    monkeypatch.setattr(launch, "workload_compatibility", lambda profile: _IDENTITY)
    with launch.cache_session(CompileCacheConfig(mode="auto", **options), {}) as session:
        assert session.source == "fresh" and "seed rejected" in session.reason
    with pytest.raises(ValueError, match="symlink"):
        with launch.cache_session(CompileCacheConfig(mode="warm", **options), {}):
            pytest.fail("accepted cyclic seed")
    assert manifest.is_symlink()


def test_cyclic_workspace_path_is_rejected(tmp_path: Path):
    root = tmp_path.resolve() / "node"
    root.symlink_to(root.name)
    with pytest.raises(ValueError, match="symlink"):
        with acquire_workspace(root, key="a" * 64, persistent=True):
            pytest.fail("accepted cyclic workspace")
    assert root.is_symlink()
