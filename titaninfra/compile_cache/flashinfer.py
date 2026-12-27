"""Prebuild FlashInfer utilities and optionally sampling in a trusted, private runtime.

Run before launching workers, after prepare_runtime_cache. Ninja records
absolute paths, so use the final workspace. The second process verifies
native reuse. Neither process runs model kernels or performs GPU autotuning.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING

from titaninfra.compile_cache.artifacts import (
    QUALIFIED_FLASHINFER_RELEASES,
    _flashinfer_native_sha256,
    runtime_cache_environment,
)

if TYPE_CHECKING:
    from flashinfer.jit.core import JitSpecNvcc

QUALIFIED_GPU = "H20"


def prewarm_environment(runtime: Path) -> dict[str, str]:
    """Bind only validated cache paths before importing Torch or FlashInfer."""
    return _prewarm_environment(runtime, version)


def _prewarm_environment(runtime: Path, package_version: Callable[[str], str]) -> dict[str, str]:
    receipt = json.loads((runtime / "cache_receipt.json").read_bytes())
    environment = runtime_cache_environment(runtime)
    if receipt["environment"] != environment or any(Path(p).resolve() != Path(p) for p in environment.values()):
        raise ValueError("cache workspace differs from the prepared runtime")
    identity = receipt["compatibility"]
    model = identity["gpu"].removeprefix("NVIDIA ").split("-", 1)[0]
    pin = identity["flashinfer"]
    if identity["arch"] != "9.0" or model != QUALIFIED_GPU or pin not in QUALIFIED_FLASHINFER_RELEASES:
        raise ValueError("unsupported GPU or FlashInfer version for offline preparation")
    if "flashinfer_native_sha256" in identity and identity["flashinfer_native_sha256"] != _flashinfer_native_sha256(
        identity
    ):
        raise ValueError("FlashInfer native settings differ from the prepared runtime")
    for package in ("flashinfer-python", "flashinfer-cubin"):
        if package_version(package) != pin:
            raise ValueError(f"expected {package}=={pin}")
    if os.getenv("FLASHINFER_CUBIN_DIR") or os.getenv("FLASHINFER_CUBIN_CHECKSUM_DISABLED"):
        raise ValueError("prewarm requires the installed FlashInfer cubins with checksum validation")
    if (
        os.getenv("FLASHINFER_CUDA_ARCH_LIST") not in (None, "9.0", "9.0a")
        or os.getenv("FLASHINFER_NVCC_THREADS", "1") != "1"
        or os.getenv("FLASHINFER_JIT_VERBOSE") == "1"
        or os.getenv("FLASHINFER_DISABLE_JIT")
        or os.getenv("FLASHINFER_DISABLE_VERSION_CHECK")
    ):
        raise ValueError("prewarm requires the qualified SM90a JIT settings and version checks")
    return {
        **environment,
        "CUDA_VISIBLE_DEVICES": "",
        "FLASHINFER_CUDA_ARCH_LIST": "9.0a",
        "FLASHINFER_NO_DOWNLOAD": "1",
        "FLASHINFER_JIT_VERBOSE": "0",
        "FLASHINFER_NVCC_THREADS": "1",
        "MAX_JOBS": "4",
        "OMP_NUM_THREADS": "1",
    }


def _snapshot(spec: JitSpecNvcc) -> dict[str, tuple[int, str]]:
    files = [spec.jit_library_path, spec.build_dir / ".ninja_log", *spec.get_object_paths()]
    return {p.name: (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest()) for p in files}


def _require_no_build(directory: Path) -> None:
    result = subprocess.check_output(
        ["ninja", "-C", str(directory), "-n", "-d", "explain"],
        text=True,
        stderr=subprocess.STDOUT,
        timeout=30,
    )
    if result.splitlines()[-1:] != ["ninja: no work to do."]:
        raise RuntimeError(f"Ninja scheduled a rebuild in {directory}: {result[:1000]}")


def _workspace(runtime: Path) -> Path:
    """Resolve the same release-specific directory used by FlashInfer after qualification."""
    pin = json.loads((runtime / "cache_receipt.json").read_bytes())["compatibility"]["flashinfer"]
    if pin not in QUALIFIED_FLASHINFER_RELEASES:
        raise ValueError("No qualified workspace for the recorded FlashInfer release")
    return Path(runtime_cache_environment(runtime)["FLASHINFER_CACHE_DIR"]) / pin / "90a"


def utilities_ready(runtime: Path, *, include_sampling: bool) -> bool:
    """Check an already validated local workspace without importing a GPU backend."""
    root = _workspace(runtime) / "cached_ops"
    names = ("trtllm_utils", "moe_utils", "sampling") if include_sampling else ("trtllm_utils", "moe_utils")
    for name in names:
        directory = root / name
        if not (directory / f"{name}.so").is_file():
            return False
        try:
            _require_no_build(directory)
        except (OSError, RuntimeError, subprocess.SubprocessError):
            # Let the qualified builder repair stale or incomplete outputs.
            return False
    return True


def _load_module(spec: JitSpecNvcc, workspace: Path, *, verify_only: bool) -> dict:
    if spec.is_aot or spec.build_dir.resolve() != workspace / "cached_ops" / spec.name:
        raise ValueError(f"{spec.name} must use the prepared JIT workspace")
    existed = spec.jit_library_path.is_file()
    if verify_only:
        before = _snapshot(spec)
        # Regenerate with this process's flags before asking Ninja about freshness.
        spec.write_ninja()
        _require_no_build(spec.build_dir)
    started = time.perf_counter()
    module = spec.build_and_load()
    elapsed = time.perf_counter() - started
    if module is None:
        raise RuntimeError(f"{spec.name} did not load")
    _require_no_build(spec.build_dir)
    after = _snapshot(spec)
    if verify_only and before != after:
        raise RuntimeError(f"{spec.name} native outputs changed during reuse")
    return {
        "name": spec.name,
        "library": str(spec.jit_library_path),
        "library_sha256": after[spec.jit_library_path.name][1],
        "ninja_log_sha256": after[".ninja_log"][1],
        "objects": len(spec.get_object_paths()),
        "library_existed": existed,
        "build_and_load_seconds": elapsed,
    }


def _run(runtime: Path, *, verify_only: bool, include_sampling: bool = False) -> dict:
    if "torch" in sys.modules or "flashinfer" in sys.modules:
        raise RuntimeError("start the prewarm CLI in a fresh Python process")
    overrides = prewarm_environment(runtime)
    os.environ.update(overrides)
    import torch

    if torch.cuda.device_count() != 0:
        raise RuntimeError("FlashInfer offline compilation requires zero visible GPUs")
    from flashinfer.jit import env
    from flashinfer.jit.moe_utils import gen_moe_utils_module
    from flashinfer.jit.tllm_utils import gen_trtllm_utils_module

    workspace = _workspace(runtime)
    if env.FLASHINFER_WORKSPACE_DIR != workspace:
        raise ValueError("the installed FlashInfer selected an unexpected workspace")
    factories = [gen_trtllm_utils_module, gen_moe_utils_module]
    if include_sampling:
        from flashinfer.jit.sampling import gen_sampling_module

        factories.append(gen_sampling_module)
    modules = [_load_module(factory(), workspace, verify_only=verify_only) for factory in factories]
    return {"pid": os.getpid(), "workspace": str(workspace), "modules": modules}


def main() -> None:
    _main(_run)


def _main(run: Callable[..., dict]) -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("--verify-only", action="store_true", help="Require the selected modules to be up to date.")
    parser.add_argument("--include-sampling", action="store_true", help="Also prepare the FlashInfer sampling module.")
    args = parser.parse_args()
    runtime = args.runtime.absolute()
    start = time.perf_counter()
    options = {"include_sampling": True} if args.include_sampling else {}
    if args.verify_only:
        print(json.dumps(run(runtime, verify_only=True, **options)))
        return
    prepared = run(runtime, verify_only=False, **options)
    checked = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                "-B",
                "-m",
                "titaninfra.compile_cache.flashinfer",
                str(runtime),
                "--verify-only",
                *(["--include-sampling"] if args.include_sampling else []),
            ],
            text=True,
        )
    )
    if prepared["workspace"] != checked["workspace"] or prepared["pid"] == checked["pid"]:
        raise RuntimeError("native reuse requires a second process in the same workspace")
    for first, second in zip(prepared["modules"], checked["modules"], strict=True):
        if any(first[key] != second[key] for key in ("library", "library_sha256", "ninja_log_sha256")):
            raise RuntimeError("native module changed between processes")
    print(json.dumps({"prepare": prepared, "reuse": checked, "elapsed_seconds": time.perf_counter() - start}))


if __name__ == "__main__":
    main()
