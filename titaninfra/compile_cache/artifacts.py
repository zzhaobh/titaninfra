"""Prepare per-experiment caches before importing Torch or launching workers.

Seal only a *trusted, stopped* job. A pinned digest checks identity, not trust:
Inductor graphs contain pickles and Triton kernels contain GPU instructions.
Never accept a manifest digest supplied by an untrusted producer. This module
neither imports nor deserializes the cached programs. FlashInfer's Ninja
artifacts are path-dependent and must be built natively in the final workspace.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
from collections import Counter
from collections.abc import Callable, Mapping
from importlib.metadata import PackageNotFoundError, requires, version
from pathlib import Path
from typing import Literal

from titaninfra.compile_cache.selector import is_selector, validate_selector_payload

# Torch and vLLM may override compilation and cache behavior independently.
COMPILER_CACHE_OPTIONS = (
    "PYTHONHASHSEED",
    "TORCH_COMPILE_ON_ONE_RANK",
    "TORCHINDUCTOR_FX_GRAPH_CACHE",
    "TORCHINDUCTOR_AUTOGRAD_CACHE",
    "VLLM_COMPILE_ON_ONE_RANK",
    "TORCH_DISTRIBUTED_COMPILE_ON_ONE_RANK",
    "TORCHINDUCTOR_FORCE_DISABLE_CACHES",
    "TORCH_COMPILE_FORCE_DISABLE_CACHES",
    "VLLM_DISABLE_COMPILE_CACHE",
    "USE_PYTORCH_KERNEL_CACHE",
    "CUDA_CACHE_DISABLE",
    "TORCHINDUCTOR_BUNDLE_TRITON_INTO_FX_GRAPH_CACHE",
)

_FLASH = "flashinfer/.cache/flashinfer"
_AUTOTUNE = f"{_FLASH}/autotune"
_ENV = {
    "TORCHINDUCTOR_CACHE_DIR": "inductor",
    "TRITON_CACHE_DIR": "triton",
    "FLASHINFER_WORKSPACE_BASE": "flashinfer",
    "FLASHINFER_CACHE_DIR": _FLASH,
    "FLASHINFER_AUTOTUNE_CACHE_DIR": _AUTOTUNE,
    "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR": _AUTOTUNE,
    "VLLM_CACHE_ROOT": "vllm",
    "CUDA_CACHE_PATH": "cuda",
    "PYTORCH_KERNEL_CACHE_PATH": "torch-kernels",
    "TORCH_EXTENSIONS_DIR": "extensions",
    "NUMBA_CACHE_DIR": "numba",
    "XDG_CACHE_HOME": "xdg",
}
COMPILER_CACHE_PATHS = tuple(_ENV)
_REQUIRED = {"torch", "triton", "flashinfer", "vllm", "cuda", "driver", "gpu", "arch", "build"}
_SCHEMA = "titaninfra-runtime-cache-v1"
QUALIFIED_FLASHINFER_RELEASES = ("0.7.6.post1", "0.7.8")


def _identity(values: Mapping[str, str]) -> dict[str, str]:
    if not _REQUIRED.issubset(values) or not all(
        isinstance(key, str)
        and isinstance(value, str)
        # Python accepts an explicitly empty seed. Preserve it separately from "<unset>".
        and (value.strip() or (key == "PYTHONHASHSEED" and value == ""))
        for key, value in values.items()
    ):
        raise ValueError(f"cache compatibility requires nonempty values for {sorted(_REQUIRED)}")
    if not re.fullmatch(r"\d+\.\d+", values["arch"]):
        raise ValueError("arch must be the NVIDIA compute capability, e.g. 9.0")
    return dict(values)


def runtime_cache_compatibility(*, build: str) -> dict[str, str]:
    """Probe one homogeneous NVIDIA host without importing GPU libraries.

    Include immutable worker code, compiler options and workload identity in build.
    """
    return _probe_runtime_cache_compatibility(
        build=build, package_version=version, check_output=subprocess.check_output
    )


def _probe_runtime_cache_compatibility(
    *, build: str, package_version: Callable[[str], str], check_output: Callable[..., str]
) -> dict[str, str]:
    devices = check_output(
        ["nvidia-smi", "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader"],
        text=True,
        timeout=15,
    )
    rows = {tuple(item.strip() for item in line.split(",")) for line in devices.splitlines() if line.strip()}
    if len(rows) != 1:
        raise ValueError("expected a nonempty, homogeneous GPU inventory")
    gpu, arch, driver = rows.pop()

    def optional_version(package: str) -> str:
        # Standalone build hosts and ordinary trainers can have different extras.
        try:
            return package_version(package)
        except PackageNotFoundError:
            return "unavailable"

    return _identity(
        {
            "torch": package_version("torch"),
            "torchtitan": optional_version("torchtitan"),
            "triton": package_version("triton"),
            "flashinfer": optional_version("flashinfer-python"),
            "vllm": optional_version("vllm"),
            "cuda": package_version("nvidia-cuda-runtime"),
            "driver": driver,
            "gpu": gpu,
            "arch": arch,
            "build": build,
            "python": sys.implementation.cache_tag,
            "machine": platform.machine(),
        }
    )


def _flashinfer_packages() -> dict[str, str]:
    """Read only distribution metadata. The CUDA shim pins its SM provider dependencies."""
    names = ["apache-tvm-ffi", "flashinfer-cubin", "flashinfer-jit-cache"]
    try:
        requirements = requires("flashinfer-jit-cache") or ()
    except PackageNotFoundError:
        requirements = ()
    for requirement in requirements:
        # FlashInfer 0.7.6.post1 __main__._read_jit_cache_provider_tags.
        name = re.sub(r"[-_.]+", "-", requirement.partition("==")[0].strip().lower())
        if re.fullmatch(r"flashinfer-jit-cache-sm[0-9]{2,3}[af]?", name):
            names.append(name)
    packages = {}
    for package in names:
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            continue
    return packages


def _flashinfer_native_sha256(identity: Mapping[str, str]) -> str:
    """Hash Linux Ninja inputs without recording compiler commands or private flags.

    Mirror the qualified FlashInfer jit/cpp_ext.py and jit/core.py. MAX_JOBS
    controls Ninja scheduling, whereas NVCC_THREADS is part of its command.
    """
    env = os.environ
    arch = env.get("FLASHINFER_CUDA_ARCH_LIST")
    if (
        identity.get("flashinfer") in QUALIFIED_FLASHINFER_RELEASES
        and identity.get("arch") == "9.0"
        and arch in (None, "9.0", "9.0a")
    ):
        # On a homogeneous SM90 host these releases select 90a, including
        # when the offline builder must spell out the target with GPUs hidden.
        arch = "9.0a"
    cuda = env.get("CUDA_HOME") or env.get("CUDA_PATH")
    if cuda is None:
        nvcc = shutil.which("nvcc")
        cuda = str(Path(nvcc).parent.parent) if nvcc else "/usr/local/cuda"
    try:
        threads = max(1, int(env.get("FLASHINFER_NVCC_THREADS", "1")))
    except ValueError:
        threads = 1
    inputs = {
        "packages": _flashinfer_packages(),
        "cuda_home": cuda,
        "arch": arch,
        "cc": env.get("CC"),
        "cxx": env.get("CXX", "c++"),
        "nvcc": env.get("FLASHINFER_NVCC", "$cuda_home/bin/nvcc"),
        "threads": threads,
        "debug": env.get("FLASHINFER_JIT_DEBUG", env.get("FLASHINFER_JIT_VERBOSE")) == "1",
        "lineinfo": env.get("FLASHINFER_JIT_LINEINFO") == "1",
        "jit_disabled": bool(env.get("FLASHINFER_DISABLE_JIT")),
        "version_check_disabled": bool(env.get("FLASHINFER_DISABLE_VERSION_CHECK")),
        "checksum_disabled": bool(env.get("FLASHINFER_CUBIN_CHECKSUM_DISABLED")),
    }
    for key in (
        "FLASHINFER_CUBIN_DIR",
        "FLASHINFER_CXX_LAUNCHER",
        "FLASHINFER_NVCC_LAUNCHER",
        "FLASHINFER_EXTRA_CFLAGS",
        "FLASHINFER_EXTRA_CUDAFLAGS",
        "FLASHINFER_EXTRA_LDFLAGS",
        "NVCC_PREPEND_FLAGS",
        "NVCC_APPEND_FLAGS",
        "NVCC_CCBIN",
    ):
        inputs[key] = env.get(key, "")
    return _sha(_encode(inputs))


def workload_compatibility(
    profile: Mapping[str, str],
    *,
    probe: Callable[..., dict[str, str]] = runtime_cache_compatibility,
) -> dict[str, str]:
    """Combine the entire workload profile, host inventory and effective compiler settings."""
    if not isinstance(profile, Mapping):
        raise ValueError("expected a workload profile object")
    for key in ("revision", "operators", "shapes", "parallelism", "compiler"):
        if not isinstance(profile.get(key), str) or not profile[key].strip():
            raise ValueError(f"missing workload profile field: {key}")
    # Preserve the original launcher encoding, including optional profile fields.
    encoded = json.dumps(dict(profile), sort_keys=True, allow_nan=False).encode()
    identity = dict(probe(build=_sha(encoded)))
    if identity.get("flashinfer", "unavailable") != "unavailable":
        identity["flashinfer_native_sha256"] = _flashinfer_native_sha256(identity)
    for key in COMPILER_CACHE_OPTIONS:
        identity[key] = os.environ.get(key, "<unset>")
    return identity


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _absolute(path: Path) -> Path:
    absolute = path.absolute()
    try:
        resolved = absolute.resolve()
    except RuntimeError as error:
        # Python 3.12 raises RuntimeError on a symlink loop during non-strict resolution.
        raise ValueError(f"cache path contains a symlink loop: {absolute}") from error
    if absolute != resolved or absolute.is_symlink():
        raise ValueError(f"cache path contains a symlink or traversal: {absolute}")
    return absolute


def runtime_cache_environment(destination: Path) -> dict[str, str]:
    """Return the expected private cache paths without creating or mutating them."""
    root = _absolute(destination)
    return {name: str(_absolute(root / path)) for name, path in _ENV.items()}


def _read(path: Path) -> bytes:
    with open(path, "rb", opener=lambda name, flags: os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK)) as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_mode & 0o111:
            raise ValueError(f"expected a single-link, non-executable cache file: {path}")
        return stream.read()


def _write(path: Path, data: bytes) -> None:
    with open(path, "xb", opener=lambda name, flags: os.open(name, flags | os.O_NOFOLLOW, 0o600)) as stream:
        stream.write(data)


def _encode(payload: dict) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _kind(path: str) -> str | None:
    if is_selector(path):
        return "inductor_selector"
    if re.fullmatch(r"inductor/[a-z0-9]{2}/[a-f0-9]{64}\.best_config", path):
        return "inductor_tuning"
    if re.fullmatch(r"inductor/fxgraph/[a-z2-7]{2}/f[a-z2-7]{51}/[a-z2-7]{51}", path):
        return "inductor_fxgraph"
    if re.fullmatch(r"triton/[A-Z2-7]{52}/[\w.-]+\.(json|cubin|ptx|llir|ttir|ttgir|source)", path):
        return "triton"
    if re.fullmatch(rf"{re.escape(_AUTOTUNE)}/v2/[a-f0-9]{{16}}/(manifest|entries/[a-f0-9]{{24}})\.json", path):
        return "flashinfer_autotune"
    return None


def _raise_error(exc: OSError) -> None:
    raise exc


def _portable_files(source: Path, skipped: Counter[str]) -> list[str]:
    files = []
    # Generated JIT source trees may intentionally link to installed headers.
    # Never traverse that tree or transplant its absolute Ninja paths.
    if any(_absolute(source / _FLASH).glob("*/*/cached_ops")):
        skipped["flashinfer_native_jit"] = 1
    for directory in ("inductor", "triton", _AUTOTUNE):
        root = _absolute(source / directory)
        if not root.exists():
            continue
        for base, dirs, names in root.walk(on_error=_raise_error):
            for name in dirs + names:
                path = base / name
                if path.is_symlink():
                    raise ValueError(f"cache symlink: {path}")
            for name in names:
                path = (base / name).relative_to(source).as_posix()
                if _kind(path):
                    files.append(path)
                else:
                    skipped["unsupported"] += 1
    return sorted(files)


def _validate_artifact(
    source: Path,
    relative: str,
    data: bytes,
    compatibility: Mapping[str, str],
    files: set[str],
    target: Path,
) -> bytes:
    """Validate native identities and relocate only Triton's documented child map."""
    try:
        path = Path(relative)
        kind = _kind(relative)
        if kind is None:
            raise ValueError(f"unsupported cache path: {relative}")
        if kind == "inductor_selector":
            if (
                compatibility.get("TORCH_COMPILE_ON_ONE_RANK") != "1"
                or compatibility["torch"].split("+", 1)[0] != "2.16.0"
            ):
                raise ValueError("unqualified selector cache environment")
            return validate_selector_payload(relative, data, compatibility)
        if kind == "inductor_fxgraph":
            if b"CompiledFxGraph" not in data or os.fsencode(source) in data:
                raise ValueError(f"invalid or nonportable FX graph: {relative}")
        elif kind == "inductor_tuning":
            if not json.loads(data).get("configs_hash"):
                raise ValueError(f"missing Inductor configs_hash: {relative}")
        elif kind == "flashinfer_autotune":
            row = json.loads(data)
            if path.name == "manifest.json":
                if (
                    row.get("cache_schema") != "v2"
                    or row.get("flashinfer_version") != compatibility["flashinfer"]
                    or row.get("gpu") != compatibility["gpu"]
                    or row.get("cuda_version") != ".".join(compatibility["cuda"].split(".")[:2])
                    or _sha(_encode(row))[:16] != path.parent.name
                ):
                    raise ValueError(f"invalid FlashInfer environment: {relative}")
            elif (
                (path.parent.parent / "manifest.json").as_posix() not in files
                or _sha(row["key"].encode())[:24] != path.stem
                or "tactic" not in row
            ):
                raise ValueError(f"invalid FlashInfer entry: {relative}")
        elif path.name.startswith("__grp__") and path.suffix == ".json":
            children = json.loads(data)["child_paths"]
            metadata = path.name.removeprefix("__grp__")
            if metadata not in children or Path(metadata).with_suffix(".cubin").name not in children:
                raise ValueError(f"incomplete Triton group: {relative}")
            relocated = {}
            for name, child in children.items():
                key = path.parent / name
                if Path(name).name != name or key.as_posix() not in files or str(source / key) != child:
                    raise ValueError(f"invalid Triton child: {child}")
                relocated[name] = str(target / key)
            return _encode({"child_paths": relocated})
        elif path.suffix == ".json":
            meta = json.loads(data)
            cache_key = base64.b32encode(bytes.fromhex(meta["hash"])).decode().rstrip("=")
            if (
                cache_key != path.parent.name
                or meta["triton_version"] != compatibility["triton"]
                or meta["target"]["backend"] != "cuda"
                or str(meta["target"]["arch"]) != compatibility["arch"].replace(".", "")
                or (path.parent / f"__grp__{path.name}").as_posix() not in files
            ):
                raise ValueError(f"invalid Triton metadata: {relative}")
        elif path.suffix == ".cubin" and (
            not data.startswith(b"\x7fELF")
            or data[18:20] != b"\xbe\x00"
            or (path.parent / f"__grp__{path.stem}.json").as_posix() not in files
        ):
            raise ValueError(f"invalid CUDA binary: {relative}")
        return data
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"malformed cache artifact: {relative}") from exc


def seal_runtime_cache(source: Path, manifest: Path, *, compatibility: Mapping[str, str]) -> str:
    """Seal a completed job's portable artifacts without modifying the source."""
    source, manifest = _absolute(source), _absolute(manifest)
    identity = _identity(compatibility)
    if not source.is_dir() or manifest.is_relative_to(source):
        raise ValueError("use an existing source and an external manifest")
    receipt = source / "cache_receipt.json"
    if receipt.exists():
        prior = json.loads(_read(_absolute(receipt)))
        if (
            not isinstance(prior, dict)
            or prior.get("environment") != runtime_cache_environment(source)
            or prior.get("compatibility") != identity
        ):
            raise ValueError("cache receipt does not match source or compatibility")
    skipped: Counter[str] = Counter()
    candidates = _portable_files(source, skipped)
    files = set(candidates)
    hashes = {}
    for relative in candidates:
        data = _read(source / relative)
        if _kind(relative) == "inductor_fxgraph" and os.fsencode(source) in data:
            skipped["absolute_fxgraph"] += 1
            continue
        try:
            _validate_artifact(source, relative, data, identity, files, source)
        except ValueError:
            # Native selectors can mix operations. Seal only complete supported
            # tables. Import still rejects every invalid file named in a seed.
            if not is_selector(relative):
                raise
            skipped["unsupported_selector"] += 1
            continue
        hashes[relative] = _sha(data)
    if not hashes:
        raise ValueError("no portable cache artifacts to seal")
    contents = _encode(dict(schema=_SCHEMA, source=str(source), compatibility=identity, files=hashes, skipped=skipped))
    _write(manifest, contents)
    return _sha(contents)


def prepare_runtime_cache(
    destination: Path,
    *,
    mode: Literal["cold", "warm"],
    compatibility: Mapping[str, str],
    seed: Path | None = None,
    seed_sha256: str | None = None,
) -> dict[str, str]:
    """Reserve a new private workspace and return child environment overrides.

    On failure do not launch from a partial directory. Successful preparation
    ends with cache_receipt.json. A warm receipt reports staging, not cache hits.
    """
    identity = _identity(compatibility)
    destination = _absolute(destination)
    hashes: dict[str, str] = {}
    skipped = {}
    source = None
    if mode == "warm":
        if seed is None or not seed_sha256:
            raise ValueError("warm mode requires a trusted seed manifest and pinned SHA256")
        contents = _read(_absolute(seed))
        if _sha(contents) != seed_sha256:
            raise ValueError("seed manifest digest mismatch")
        record = json.loads(contents)
        if not isinstance(record, dict) or record.get("schema") != _SCHEMA or record.get("compatibility") != identity:
            raise ValueError("seed compatibility mismatch")
        if not isinstance(record.get("source"), str) or not Path(record["source"]).is_absolute():
            raise ValueError("invalid cache source")
        source = _absolute(Path(record["source"]))
        if destination.is_relative_to(source) or source.is_relative_to(destination):
            raise ValueError("cache trees must be disjoint")
        hashes, skipped = record.get("files"), record.get("skipped")
        if (
            not isinstance(hashes, dict)
            or not isinstance(skipped, dict)
            or not hashes
            or not all(_kind(name) for name in hashes)
        ):
            raise ValueError("empty or unsupported cache manifest")
    elif mode != "cold" or seed is not None or seed_sha256 is not None:
        raise ValueError("cold mode takes no seed, warm mode requires a seed")
    destination.mkdir(mode=0o700, parents=True, exist_ok=False)
    created = {destination}

    def private_directory(directory: Path) -> None:
        # mkdir(parents=True) ignores the requested mode for intermediate directories.
        if directory in created:
            return
        private_directory(directory.parent)
        directory.mkdir(mode=0o700)
        created.add(directory)

    environment = runtime_cache_environment(destination)
    for path in set(environment.values()):
        private_directory(Path(path))
    by_cache: Counter[str] = Counter()
    size = 0
    files = set(hashes)
    for relative, expected in hashes.items():
        kind = _kind(relative)
        if source is None or kind is None:
            raise ValueError(f"invalid cache source or file: {relative}")
        data = _read(_absolute(source / relative))
        if _sha(data) != expected:
            raise ValueError(f"seed file digest mismatch: {relative}")
        payload = _validate_artifact(source, relative, data, identity, files, destination)
        path = destination / relative
        private_directory(path.parent)
        _write(path, payload)
        size += len(payload)
        by_cache[kind] += 1
    receipt = dict(
        schema=_SCHEMA,
        mode=mode,
        compatibility=identity,
        environment=environment,
        seed_sha256=seed_sha256,
        seed=str(seed.absolute()) if seed else None,
        files=len(hashes),
        bytes=size,
        by_cache=by_cache,
        skipped=skipped,
    )
    _write(destination / "cache_receipt.json", _encode(receipt))
    return environment
