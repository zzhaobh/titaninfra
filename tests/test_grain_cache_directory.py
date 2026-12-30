from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace


def test_shared_cache_uses_private_layers_across_launches(tmp_path, monkeypatch):
    from titaninfra.data.grain_cache import cache_directory

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    with ThreadPoolExecutor(max_workers=8) as workers:
        results = list(workers.map(lambda _: cache_directory("index-v1", []), range(16)))
    root = results[0]
    assert root is not None and root.is_dir() and root.is_relative_to(tmp_path)
    assert set(results) == {root}
    assert root.stat().st_mode & 0o777 == root.parent.stat().st_mode & 0o777 == 0o700
    assert cache_directory("admission-v1", []) != root
    root.chmod(0o755)
    assert cache_directory("index-v1", []) is None
    assert root.stat().st_mode & 0o777 == 0o755


def test_shared_cache_skips_overlapping_and_symlinked_paths(tmp_path, monkeypatch):
    from titaninfra.data.grain_cache import cache_directory

    base = tmp_path / "raw"
    monkeypatch.setenv("XDG_CACHE_HOME", str(base / "inside"))
    assert cache_directory("index-v1", [SimpleNamespace(local=str(base), remote=None, split=None)]) is None
    assert not base.exists()
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    layer = cache_directory("index-v1", [])
    destination = tmp_path / "victim"
    destination.mkdir()
    layer.rmdir()
    layer.symlink_to(destination, target_is_directory=True)
    assert cache_directory("index-v1", []) is None
    assert not list(destination.iterdir())


def test_bad_cache_home_never_blocks_training(tmp_path, monkeypatch):
    from titaninfra.data.grain_cache import cache_directory

    path = tmp_path / "not-a-directory"
    path.write_bytes(b"payload")
    monkeypatch.setenv("XDG_CACHE_HOME", str(path))
    assert cache_directory("admission-v1", []) is None
    assert path.read_bytes() == b"payload"
