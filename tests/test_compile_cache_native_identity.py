"""CPU checks for FlashInfer's build inputs and trusted manifest compatibility."""

import json
import re
from importlib.metadata import PackageNotFoundError

import pytest

from titaninfra.compile_cache import artifacts
from titaninfra.compile_cache.flashinfer import QUALIFIED_GPU

_PROFILE = dict(revision="src", operators="moe", shapes="128", parallelism="tp1", compiler="jit")
_HARDWARE = dict(
    torch="2.16",
    triton="3.9",
    flashinfer="0.7.6.post1",
    vllm="0.35",
    cuda="13.2",
    driver="580",
    gpu=QUALIFIED_GPU,
    arch="9.0",
)
_DIGEST = "flashinfer_native_sha256"


def _identity():
    return artifacts.workload_compatibility(_PROFILE, probe=lambda **kw: {**_HARDWARE, **kw})


@pytest.fixture(autouse=True)
def packages(monkeypatch):
    installed = {"apache-tvm-ffi": "0.1.12", "flashinfer-cubin": "0.7.6.post1"}

    def version(name):
        if name not in installed:
            raise PackageNotFoundError(name)
        return installed[name]

    def requirements(name):
        return [f"flashinfer_jit_cache_sm90a=={version(name)}"]

    monkeypatch.setattr(artifacts, "version", version)
    monkeypatch.setattr(artifacts, "requires", requirements)
    return installed


@pytest.mark.parametrize(
    "key",
    [
        "CC",
        "CXX",
        "CUDA_HOME",
        "FLASHINFER_NVCC",
        "FLASHINFER_CXX_LAUNCHER",
        "FLASHINFER_NVCC_LAUNCHER",
        "FLASHINFER_EXTRA_CFLAGS",
        "FLASHINFER_EXTRA_CUDAFLAGS",
        "FLASHINFER_EXTRA_LDFLAGS",
        "NVCC_PREPEND_FLAGS",
        "NVCC_APPEND_FLAGS",
        "NVCC_CCBIN",
        "FLASHINFER_CUDA_ARCH_LIST",
        "FLASHINFER_CUBIN_DIR",
        "FLASHINFER_DISABLE_VERSION_CHECK",
        "FLASHINFER_CUBIN_CHECKSUM_DISABLED",
        "FLASHINFER_DISABLE_JIT",
        "FLASHINFER_JIT_LINEINFO",
        "FLASHINFER_NVCC_THREADS",
    ],
)
def test_native_inputs_only_change_the_digest(key, monkeypatch):
    monkeypatch.delenv(key, raising=False)
    before = _identity()
    monkeypatch.setenv(key, "4" if key == "FLASHINFER_NVCC_THREADS" else "1")
    after = _identity()
    assert before.keys() == after.keys()
    assert {k for k in before if before[k] != after[k]} == {_DIGEST}
    assert re.fullmatch("[0-9a-f]{64}", after[_DIGEST])


@pytest.mark.parametrize("pin", ["0.7.6.post1", "0.7.8"])
def test_offline_child_checks_native_inputs_after_hiding_devices(tmp_path, monkeypatch, packages, pin):
    from titaninfra.compile_cache.flashinfer import _prewarm_environment

    path = tmp_path.resolve() / "cache"
    monkeypatch.delenv("FLASHINFER_CUDA_ARCH_LIST", raising=False)
    monkeypatch.setitem(_HARDWARE, "flashinfer", pin)
    packages["flashinfer-cubin"] = pin
    original = _identity()
    artifacts.prepare_runtime_cache(path, mode="cold", compatibility=original)
    for key, value in _prewarm_environment(path, lambda _: pin).items():
        monkeypatch.setenv(key, value)
    assert _identity() == original
    _prewarm_environment(path, lambda _: pin)
    monkeypatch.setenv("FLASHINFER_EXTRA_CFLAGS", "-DCHANGED")
    with pytest.raises(ValueError, match="native"):
        _prewarm_environment(path, lambda _: pin)


def test_build_defaults_and_debug_precedence(monkeypatch):
    monkeypatch.delenv("FLASHINFER_JIT_DEBUG", raising=False)
    monkeypatch.setenv("FLASHINFER_JIT_VERBOSE", "0")
    monkeypatch.delenv("FLASHINFER_NVCC_THREADS", raising=False)
    monkeypatch.delenv("CUDA_HOME", raising=False)
    monkeypatch.delenv("CUDA_PATH", raising=False)
    monkeypatch.setattr(artifacts.shutil, "which", lambda name: "/cuda/bin/nvcc")
    release = _identity()
    monkeypatch.setenv("FLASHINFER_JIT_VERBOSE", "1")
    assert _identity() != release
    monkeypatch.setenv("FLASHINFER_JIT_DEBUG", "0")
    monkeypatch.setenv("CUDA_PATH", "/cuda")
    monkeypatch.setenv("FLASHINFER_NVCC_THREADS", "invalid")
    assert _identity() == release
    monkeypatch.setenv("CUDA_PATH", "/other")
    assert _identity() != release
    monkeypatch.setenv("CUDA_HOME", "/cuda")
    for key in (
        "FLASHINFER_JIT_BUILD_LOG",
        "FLASHINFER_LOGGING_LEVEL",
        "FLASHINFER_WORKSPACE_BASE",
        "FLASHINFER_CACHE_DIR",
        "MAX_JOBS",
        "FLASHINFER_JIT_PREBUILD_MAX_JOBS",
        "UNRELATED_SECRET",
    ):
        monkeypatch.setenv(key, "changed")
    assert _identity() == release


def test_optional_packages_and_cuda_specific_aot_providers(packages):
    base = _identity()
    packages["apache-tvm-ffi"] = "0.1.13"
    assert _identity() != base
    packages["apache-tvm-ffi"] = "0.1.12"
    packages.pop("flashinfer-cubin")
    assert _identity() != base
    packages["flashinfer-cubin"] = "0.7.6.post1"
    packages["flashinfer-jit-cache"] = "0.7.6.post1+cu132"
    shim = _identity()
    assert shim != base
    packages["flashinfer-jit-cache-sm90a"] = "0.7.6.post1+cu132"
    provider = _identity()
    assert provider != shim
    packages["flashinfer-jit-cache-sm90a"] = "0.7.6.post1+cu130"
    assert _identity() != provider


def test_no_serving_install_does_not_probe_build_tools(monkeypatch):
    monkeypatch.setitem(_HARDWARE, "flashinfer", "unavailable")
    monkeypatch.setattr(artifacts, "version", lambda name: pytest.fail("unexpected version query"))
    assert _DIGEST not in _identity()


@pytest.mark.parametrize("legacy", [True, False])
def test_manifest_requires_exact_identity_without_disclosing_flags(tmp_path, monkeypatch, legacy):
    root = tmp_path.resolve()
    source = root / "source"
    manifest = root / "manifest.json"
    monkeypatch.setenv("FLASHINFER_EXTRA_CUDAFLAGS", "-DKEY=private_value")
    initial = _identity()
    if legacy:
        initial.pop(_DIGEST)
    artifacts.prepare_runtime_cache(source, mode="cold", compatibility=initial)
    tuning = source / "inductor/ab" / ("a" * 64 + ".best_config")
    tuning.parent.mkdir()
    tuning.write_text('{"configs_hash":"ok"}')
    digest = artifacts.seal_runtime_cache(source, manifest, compatibility=initial)
    for path in (manifest, source / "cache_receipt.json"):
        assert "private_value" not in path.read_text()
        assert json.loads(path.read_text())["compatibility"] == initial
    warm = dict(mode="warm", seed=manifest, seed_sha256=digest)
    artifacts.prepare_runtime_cache(root / "matched", compatibility=initial, **warm)
    if not legacy:
        monkeypatch.setenv("FLASHINFER_EXTRA_CUDAFLAGS", "-DKEY=changed")
    with pytest.raises(ValueError, match="seed compatibility mismatch"):
        artifacts.prepare_runtime_cache(root / "mismatched", compatibility=_identity(), **warm)
    assert not (root / "mismatched").exists()
