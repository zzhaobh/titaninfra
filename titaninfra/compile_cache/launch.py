"""Choose a private compiler workspace once at launch. Keep native guard checks intact."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import subprocess
from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from threading import RLock
from time import monotonic
from typing import TYPE_CHECKING
from uuid import uuid4

from .artifacts import (
    COMPILER_CACHE_OPTIONS,
    COMPILER_CACHE_PATHS,
    _read,
    _write,
    prepare_runtime_cache,
    runtime_cache_environment,
    workload_compatibility,
)
from .integrity import snapshot_local_cache
from .observations import LAUNCH_ID_ENV
from .storage import default_storage
from .workspace import Workspace, acquire_workspace

if TYPE_CHECKING:
    from titaninfra.config import CompileCacheConfig, ModelConfig, RLConfig, TrainConfig

_LOG = logging.getLogger(__name__)
_PROCESS_LOCK = RLock()
_OFF = {
    "TORCHINDUCTOR_FORCE_DISABLE_CACHES": "1",
    "TORCH_COMPILE_FORCE_DISABLE_CACHES": "1",
    "VLLM_DISABLE_COMPILE_CACHE": "1",
    "CUDA_CACHE_DISABLE": "1",
    "USE_PYTORCH_KERNEL_CACHE": "0",
}


@dataclass(slots=True)
class CacheSession:
    """Staging provenance. Only backend telemetry can establish actual cache hits."""

    runtime: Path
    source: str
    reason: str | None = None
    reusable: bool = True
    preparation_report: Path | None = None


def _root(policy: CompileCacheConfig) -> Path:
    if policy.directory:
        return Path(policy.directory)
    # A scheduler can provide persistent local storage. Avoid a shared home directory.
    base = os.environ.get("LOCAL_CACHE_ROOT") or default_storage()
    return Path(base) / f"titaninfra-compiler-{os.geteuid()}"


def _local(workspace: Workspace, identity: Mapping[str, str]) -> CacheSession:
    saved = json.loads(_read(workspace.path / "completed.json"))
    name = saved.get("runtime") if isinstance(saved, dict) else None
    if not isinstance(name, str) or not name.startswith("runtime-") or Path(name).name != name:
        raise ValueError("invalid workspace record")
    runtime = workspace.path / name
    if snapshot_local_cache(runtime, verify_contents=True) != saved.get("snapshot"):
        raise ValueError("local cache changed since shutdown")
    data = json.loads(_read(runtime / "cache_receipt.json"))
    if (
        not isinstance(data, dict)
        or data.get("compatibility") != identity
        or data.get("environment") != runtime_cache_environment(runtime)
    ):
        raise ValueError("local cache identity changed")
    return CacheSession(runtime, "local")


def _stage(workspace: Workspace, policy: CompileCacheConfig, identity: Mapping[str, str]) -> CacheSession:
    reason = {
        "busy": "owner busy",
        "evicted": "local build directory missing",
        "truncated": "local ready marker truncated",
    }.get(workspace.reason)
    if workspace.reused:
        try:
            return _local(workspace, identity)
        except (ValueError, OSError) as error:
            reason = f"local cache rejected: {error}"
    if policy.shared_directory:
        seeded = workspace.path / f"runtime-{uuid4().hex}"
        try:
            prepare_runtime_cache(
                seeded,
                mode="warm",
                compatibility=identity,
                seed=Path(policy.shared_directory) / "manifest.json",
                seed_sha256=policy.seed_sha256,
            )
        except (ValueError, OSError) as error:
            if policy.mode == "warm":
                raise
            rejection = f"seed rejected: {error}"
            reason = f"{reason}. {rejection}" if reason else rejection
        else:
            return CacheSession(seeded, "seed", reason)
    # Keep an incomplete copy out of every backend search path.
    runtime = workspace.path / f"runtime-{uuid4().hex}"
    prepare_runtime_cache(runtime, mode="cold", compatibility=identity)
    return CacheSession(runtime, "fresh", reason)


class _ConcurrentLaunchError(RuntimeError):
    """Another thread owns the process environment."""


@contextmanager
def _process_lease() -> Iterator[None]:
    # File leases protect paths across processes. Even disjoint paths share
    # os.environ inside a process. Nested scopes on the same thread restore it in order.
    if not _PROCESS_LOCK.acquire(blocking=False):
        raise _ConcurrentLaunchError("Use separate processes for concurrent compiler cache launches")
    try:
        yield
    finally:
        _PROCESS_LOCK.release()


@contextmanager
def _environment(overrides: Mapping[str, str]) -> Iterator[None]:
    # TorchTitan sets PYTHONHASHSEED for later child processes. Keep that
    # value through teardown, then restore the caller's next launch options.
    previous = {key: os.environ.get(key) for key in (*overrides, "PYTHONHASHSEED")}
    try:
        os.environ.update(overrides)
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@contextmanager
def cache_session(
    policy: CompileCacheConfig, profile: Mapping[str, str], *, slot: str = "controller"
) -> Iterator[CacheSession]:
    """Hold the lease through worker teardown. A failed body never publishes a success marker."""
    with _process_lease():
        yield from _cache_session(policy, profile, slot)


def _cache_session(policy: CompileCacheConfig, profile: Mapping[str, str], slot: str) -> Iterator[CacheSession]:
    started = monotonic()
    identity = workload_compatibility(profile)
    key = hashlib.sha256(json.dumps([slot, identity], sort_keys=True).encode()).hexdigest()
    root = _root(policy)
    if policy.shared_directory:
        shared = Path(policy.shared_directory)
        if root.is_relative_to(shared) or shared.is_relative_to(root):
            raise ValueError("shared and local compiler cache directories must be disjoint")
    with acquire_workspace(root, key=key, persistent=policy.mode == "auto") as workspace:
        session = _stage(workspace, policy, identity)
        session.reusable = policy.mode == "auto" and workspace.reason != "busy"
        overrides = runtime_cache_environment(session.runtime)
        # XDG also controls unrelated datasets and tokenizers. Managed launches
        # have dedicated backend paths and must not move an existing HF cache.
        overrides.pop("XDG_CACHE_HOME")
        overrides["TITANINFRA_COMPILE_CACHE_MODE"] = policy.mode
        launch_id = uuid4().hex
        overrides[LAUNCH_ID_ENV] = launch_id
        if policy.mode == "off":
            overrides.update(_OFF)
        report = {
            "mode": policy.mode,
            "source": session.source,
            "reason": session.reason,
            "slot": slot,
            "environment": overrides,
            # Snapshot launch settings only. Do not re-export inherited values or infer backend behavior.
            "effective_options": {key: overrides.get(key, os.getenv(key)) for key in COMPILER_CACHE_OPTIONS},
            "preparation_seconds": monotonic() - started,
            "limitations": ["private native scratch may be written"] if policy.mode == "off" else [],
        }
        record = workspace.path / f"launch-{launch_id}.json"
        _write(record, json.dumps(report, sort_keys=True).encode())
        _LOG.info("Compiler cache mode=%s source=%s receipt=%s", policy.mode, session.source, record)
        with _environment(overrides):
            yield session
        workspace.reusable = session.reusable
        if workspace.reusable:
            try:
                start = monotonic()
                snapshot = snapshot_local_cache(session.runtime, verify_contents=True)
                seal_seconds = monotonic() - start
                # The workspace publishes its ready marker only after this write succeeds.
                pending = workspace.path / f"pending-{uuid4().hex}"
                completion = {"runtime": session.runtime.name, "snapshot": snapshot, "seal_seconds": seal_seconds}
                _write(pending, json.dumps(completion).encode())
                pending.replace(workspace.path / "completed.json")
            except (ValueError, OSError) as error:
                session.reusable = workspace.reusable = False
                _LOG.warning("Compiler cache cannot be reused safely: %s", error)
    # The last atomic rename can fail after the training transaction commits.
    session.reusable = workspace.reusable


def _external_cache() -> bool:
    base = os.environ.get("LOCAL_CACHE_ROOT")
    for key, name in (("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TRITON_CACHE_DIR", "triton")):
        if key in os.environ and (not base or Path(os.environ[key]) != Path(base) / name):
            return True
    defaults = {"XDG_CACHE_HOME", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"}
    return any(key in os.environ for key in COMPILER_CACHE_PATHS if key not in defaults)


@contextmanager
def training_cache(
    model: ModelConfig, train: TrainConfig, *, rl: RLConfig | None = None
) -> Iterator[CacheSession | None]:
    """Bind ordinary worker paths or the environment inherited by a controller's GPU workers."""
    with _process_lease():
        yield from _training_cache(model, train, rl)


def _training_cache(model: ModelConfig, train: TrainConfig, rl: RLConfig | None) -> Iterator[CacheSession | None]:
    from titaninfra.config import CompileCacheConfig
    from titaninfra.utils.distributed import worker_world_size

    policy = CompileCacheConfig.from_env()
    if "TITANINFRA_COMPILE_CACHE" not in os.environ and _external_cache():
        yield None
        return
    if policy.mode == "auto" and (os.environ.get("CUDA_VISIBLE_DEVICES") == "" or not shutil.which("nvidia-smi")):
        yield None
        return

    from .profile import recipe_profile

    with ExitStack() as stack:
        try:
            size = rl.resources.trainer_gpus if rl else worker_world_size() or 1
            profile = recipe_profile(model, train, rl=rl, world_size=size, role="rl" if rl else "trainer")
            slot = "controller" if rl else f"rank-{os.environ.get('LOCAL_RANK', '0')}"
            session = stack.enter_context(cache_session(policy, profile, slot=slot))
        except (OSError, ValueError, PackageNotFoundError, subprocess.SubprocessError) as error:
            if policy.mode != "auto":
                raise
            _LOG.warning("Compiler cache unavailable, keeping backend defaults: %s", error)
            session = None
        yield session


def prepare_rl_cache(
    rl: RLConfig, *, policy: CompileCacheConfig | None = None, include_sampling: bool = False
) -> CacheSession | None:
    """Run on the deployment host before allocating GPUs, with the same environment as the controller.

    Build the worker's FlashInfer utilities without loading weights or
    using a visible GPU. Request sampling only for an observed FlashInfer
    sampler. Workers can still compile missing modules.
    """
    import sys

    from titaninfra.config import CompileCacheConfig, _decoder
    from titaninfra.config._kernels import validate_rl_kernel_overrides

    from .flashinfer import prewarm_environment, utilities_ready
    from .profile import recipe_profile

    if policy is None:
        if "TITANINFRA_COMPILE_CACHE" not in os.environ and _external_cache():
            return None
        policy = CompileCacheConfig.from_env()
    if policy.mode != "auto":
        return None
    try:
        # This builder covers trtllm_utils and moe_utils. Qualify another worker
        # after it loads both prepared libraries and a fresh process reuses them.
        if _decoder.rl_worker(rl.model).vllm_moe_jit != "flashinfer_trtllm":
            _LOG.info("Skipping offline FlashInfer preparation without a verified MoE utility pair")
            return None
        # A nested edit after validation must not start an unsupported build.
        validate_rl_kernel_overrides(rl)
        profile = recipe_profile(rl.model, rl.train, rl=rl, world_size=rl.resources.trainer_gpus, role="rl")
        with cache_session(policy, profile) as session:
            if not session.reusable:
                return None
            try:
                overrides = prewarm_environment(session.runtime)
            except (ValueError, PackageNotFoundError) as error:
                # Qualification is read-only. Keep an existing training cache
                # even if offline compilation is unsupported on this host.
                session.reusable = session.source == "local"
                _LOG.warning("Skipping offline FlashInfer preparation: %s", error)
                return None
            if session.source != "local" or not utilities_ready(session.runtime, include_sampling=include_sampling):
                command = [sys.executable, "-B", "-m", "titaninfra.compile_cache.flashinfer", str(session.runtime)]
                if include_sampling:
                    command.append("--include-sampling")
                report = session.runtime.parent / f"prewarm-{uuid4().hex}.json"
                try:
                    with open(report, "xb", opener=lambda path, flags: os.open(path, flags, 0o600)) as output:
                        # Only the builder and its children need a private creation mask.
                        subprocess.run(command, env={**os.environ, **overrides}, stdout=output, check=True, umask=0o077)
                except (OSError, subprocess.SubprocessError) as error:
                    if session.source != "local":
                        raise
                    # Missing build tools can fail before the first write.
                    # Never republish a partially rebuilt native workspace.
                    prior = json.loads(_read(session.runtime.parent / "completed.json"))
                    session.reusable = (
                        isinstance(prior, dict)
                        and prior.get("runtime") == session.runtime.name
                        and prior.get("snapshot") == snapshot_local_cache(session.runtime, verify_contents=True)
                    )
                    _LOG.warning("Skipping offline FlashInfer preparation: %s", error)
                    return None
                session.preparation_report = report
        return session if session.reusable else None
    except (OSError, ValueError, PackageNotFoundError, subprocess.SubprocessError, _ConcurrentLaunchError) as error:
        _LOG.warning("Skipping offline FlashInfer preparation: %s", error)
        return None
