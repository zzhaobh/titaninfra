"""Round-trip compiler settings through trusted manifests without invoking accelerator probes."""

import json

import pytest

from titaninfra.compile_cache import artifacts

_PROFILE = dict(revision="source", operators="matmul", shapes="128", parallelism="tp1", compiler="native")
_HOST = dict(
    torch="2.16.0",
    triton="3.9.0",
    flashinfer="unavailable",
    vllm="unavailable",
    cuda="13.2",
    driver="570",
    gpu="Test GPU",
    arch="9.0",
)
_SEEDS = (None, "", "0", "random")


def _compatibility(monkeypatch, seed):
    for option in artifacts.COMPILER_CACHE_OPTIONS:
        monkeypatch.delenv(option, raising=False)
    if seed is not None:
        monkeypatch.setenv("PYTHONHASHSEED", seed)
    return artifacts.workload_compatibility(_PROFILE, probe=lambda **kwargs: _HOST | kwargs)


@pytest.mark.parametrize("producer", _SEEDS)
def test_hash_seed_preserves_exact_identity_in_cold_seal_and_warm(tmp_path, monkeypatch, producer):
    root = tmp_path.resolve()
    identity = _compatibility(monkeypatch, producer)
    assert identity["PYTHONHASHSEED"] == ("<unset>" if producer is None else producer)
    source = root / "producer"
    artifacts.prepare_runtime_cache(source, mode="cold", compatibility=identity)
    choice = source / "inductor" / "ab" / ("1" * 64 + ".best_config")
    choice.parent.mkdir()
    choice.write_text('{"configs_hash":"example"}')
    manifest = root / "seed.json"
    digest = artifacts.seal_runtime_cache(source, manifest, compatibility=identity)
    for path in (source / "cache_receipt.json", manifest):
        assert json.loads(path.read_bytes())["compatibility"] == identity
    for index, seed in enumerate(_SEEDS):
        target = root / f"consumer-{index}"
        options = dict(mode="warm", seed=manifest, seed_sha256=digest, compatibility=_compatibility(monkeypatch, seed))
        if producer == seed:
            artifacts.prepare_runtime_cache(target, **options)
            assert json.loads((target / "cache_receipt.json").read_bytes())["compatibility"] == identity
        else:
            with pytest.raises(ValueError, match="seed compatibility mismatch"):
                artifacts.prepare_runtime_cache(target, **options)
            assert not target.exists()


@pytest.mark.parametrize(
    "key,value",
    [
        ("PYTHONHASHSEED", " "),
        ("PYTHONHASHSEED", None),
        ("PYTHONHASHSEED", 0),
        ("build", ""),
        ("gpu", ""),
        ("TORCHINDUCTOR_FX_GRAPH_CACHE", ""),
        ("optional_field", ""),
    ],
)
def test_only_exact_empty_pythonhashseed_is_exempt(tmp_path, key, value):
    identity = dict(_HOST, build="source", PYTHONHASHSEED="0")
    identity[key] = value
    with pytest.raises(ValueError, match="nonempty"):
        artifacts.prepare_runtime_cache(tmp_path.resolve() / "invalid", mode="cold", compatibility=identity)


def test_legacy_identity_does_not_gain_a_hash_seed(tmp_path):
    identity = dict(_HOST, build="source")
    root = tmp_path.resolve() / "legacy"
    artifacts.prepare_runtime_cache(root, mode="cold", compatibility=identity)
    assert json.loads((root / "cache_receipt.json").read_bytes())["compatibility"] == identity


def test_workspace_rolls_over_when_torchtitan_changes_without_an_override(tmp_path, monkeypatch):
    from titaninfra.compile_cache.launch import cache_session
    from titaninfra.config import CompileCacheConfig

    installed = {"torchtitan": "0.5.0+first"}

    def package_version(package):
        if package in ("flashinfer-python", "vllm"):
            raise artifacts.PackageNotFoundError(package)
        return installed.get(package, "2.16.0")

    monkeypatch.setattr(artifacts, "version", package_version)
    monkeypatch.setattr(artifacts.subprocess, "check_output", lambda *a, **kw: "Test GPU, 9.0, 570\n")
    policy = CompileCacheConfig(directory=str(tmp_path.resolve() / "workspace"))
    with cache_session(policy, _PROFILE) as first:
        assert first.source == "fresh"
    with cache_session(policy, _PROFILE) as restart:
        assert restart.source == "local" and restart.runtime == first.runtime
    installed["torchtitan"] = "0.5.0+second"
    with cache_session(policy, _PROFILE) as changed:
        assert changed.source == "fresh" and changed.runtime != first.runtime
        receipt = json.loads((changed.runtime / "cache_receipt.json").read_bytes())
        assert receipt["compatibility"]["torchtitan"] == "0.5.0+second"
    installed["torchtitan"] = "0.5.0+first"
    with cache_session(policy, _PROFILE) as rollback:
        assert rollback.source == "local" and rollback.runtime == first.runtime
