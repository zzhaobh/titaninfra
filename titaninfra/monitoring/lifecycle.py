import dataclasses
import hashlib
import json
import math
import os
import threading
import time
import uuid
from datetime import timedelta
from pathlib import Path
from typing import Any

from titaninfra.monitoring.config import LoggingConfig
from titaninfra.monitoring.run import RunPaths, claim_run_paths, resolve_run_paths


@dataclasses.dataclass(frozen=True)
class RunIdentity:
    task: str
    run_id: str
    attempt: int
    paths: RunPaths
    config_digest: str
    rendezvous_id: str | None = None
    restart_count: int = 0

    def to_json(self) -> str:
        payload = dataclasses.asdict(self)
        payload["paths"] = {key: str(value) for key, value in payload["paths"].items()}
        return json.dumps(payload, sort_keys=True)

    @classmethod
    def from_json(cls, value: str) -> "RunIdentity":
        payload = json.loads(value)
        paths = RunPaths(**{key: Path(path) for key, path in payload.pop("paths").items()})
        identity = cls(paths=paths, **payload)
        checked = resolve_run_paths(
            LoggingConfig(task=identity.task, run_id=identity.run_id, attempt=identity.attempt,
                          log_root=str(paths.attempt_root.parent.parent.parent)),
            dump_folder="", inferred_task=identity.task, run_id=identity.run_id, attempt=identity.attempt,
        )
        if paths != checked:
            raise ValueError("launcher identity paths must be absolute and consistent")
        if not isinstance(identity.config_digest, str) or len(identity.config_digest) != 64:
            raise ValueError("invalid identity configuration digest")
        if type(identity.restart_count) is not int or identity.restart_count < 0:
            raise ValueError("invalid identity restart count")
        return identity


_ORDINALS: dict[tuple[str, str, int], int] = {}
_ORDINAL_LOCK = threading.Lock()


def _configuration(
    train_config: Any, inferred_task: str, *, launcher_root: Path | None = None,
) -> tuple[LoggingConfig, str, str]:
    config = train_config.logging
    configured = Path(config.log_root if config.log_root is not None else Path(train_config.dump_folder) / "logs")
    root = str(launcher_root if launcher_root is not None and not configured.is_absolute() else configured.absolute())
    payload = train_config.model_dump(mode="json") if hasattr(train_config, "model_dump") else {
        "logging": config.model_dump(), "dump_folder": train_config.dump_folder,
    }
    payload = {**payload, "logging": {**config.model_dump(), "log_root": root},
               "configured_log_root": config.log_root, "inferred_task": inferred_task}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return config, root, digest


def _claim(config: LoggingConfig, root: str, task: str, digest: str, lineage: str | None,
           restart: int) -> RunIdentity:
    run_id = config.run_id or uuid.uuid4().hex
    attempt = config.attempt or 1
    while True:
        paths = resolve_run_paths(
            config.model_copy(update={"log_root": root, "attempt": attempt}),
            dump_folder="", inferred_task=task, run_id=run_id, attempt=attempt,
        )
        try:
            claim_run_paths(paths)
        except FileExistsError:
            if config.attempt is not None:
                raise
            attempt += 1
        else:
            return RunIdentity(config.task or task, run_id, attempt, paths, digest, lineage, restart)


def _validate_claimed_path(path: Path) -> None:
    fd = os.open(path.anchor, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in path.parts[1:]:
            try:
                child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            except OSError as error:
                if os.stat(part, dir_fd=fd, follow_symlinks=False).st_mode & 0o170000 == 0o120000:
                    raise ValueError("symlink in claimed identity path") from error
                raise
            os.close(fd)
            fd = child
    finally:
        os.close(fd)


def resolve_lifecycle(train_config: Any, *, inferred_task: str, timeout_seconds: float = 180.0) -> RunIdentity:
    if isinstance(timeout_seconds, bool) or not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("bootstrap timeout must be finite and positive")
    launcher = os.environ.get("TITANINFRA_RUN_IDENTITY")
    identity = RunIdentity.from_json(launcher) if launcher is not None else None
    config, root, digest = _configuration(
        train_config, inferred_task,
        launcher_root=identity.paths.attempt_root.parent.parent.parent if identity is not None else None,
    )
    if identity is not None:
        expected = resolve_run_paths(config.model_copy(update={"log_root": root}), dump_folder="",
                                     inferred_task=inferred_task, run_id=identity.run_id, attempt=identity.attempt)
        if identity.config_digest != digest or expected != identity.paths:
            raise ValueError("launcher identity conflicts with configuration")
        if "TORCHELASTIC_RUN_ID" in os.environ or "TORCHELASTIC_RESTART_COUNT" in os.environ:
            lineage = os.environ.get("TORCHELASTIC_RUN_ID")
            restart = int(os.environ.get("TORCHELASTIC_RESTART_COUNT", "0"))
            if identity.rendezvous_id != lineage or identity.restart_count != restart:
                raise ValueError(
                    "launcher identity elastic lineage/restart mismatch; allocate a new attempt for this epoch"
                )
        _validate_claimed_path(identity.paths.attempt_root)
        return identity

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    restart = int(os.environ.get("TORCHELASTIC_RESTART_COUNT", "0"))
    lineage = os.environ.get("TORCHELASTIC_RUN_ID")
    if world < 1 or not 0 <= rank < world or restart < 0:
        raise ValueError("invalid bootstrap rank/world/restart")
    if world == 1:
        return _claim(config, root, inferred_task, digest, lineage, restart)
    if os.environ.get("TORCHELASTIC_USE_AGENT_STORE") != "True":
        raise RuntimeError("shared run identity requires launcher identity or an existing agent-owned Store")
    host, port = os.environ.get("MASTER_ADDR"), os.environ.get("MASTER_PORT")
    if not host or not port:
        raise RuntimeError("agent-owned Store requires MASTER_ADDR and MASTER_PORT")

    import torch.distributed as dist

    role = os.environ.get("ROLE_NAME", "default")
    ordinal_key = (lineage or "", role, restart)
    with _ORDINAL_LOCK:
        ordinal = _ORDINALS.get(ordinal_key, 0)
        _ORDINALS[ordinal_key] = ordinal + 1
    namespace = hashlib.sha256(json.dumps(["titaninfra-run-v1", lineage, role, restart, ordinal]).encode()).hexdigest()
    deadline = time.monotonic() + timeout_seconds
    store = None
    client = None
    try:
        client = dist.TCPStore(host_name=host, port=int(port), is_master=False,
                               timeout=timedelta(seconds=timeout_seconds))
        store = dist.PrefixStore(f"titaninfra/run/v1/{namespace}/", client)

        def get(key: str) -> str:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("bootstrap deadline exhausted")
            store.set_timeout(timedelta(seconds=remaining))
            return store.get(key).decode()

        store.set(f"request/{rank}", json.dumps({"digest": digest, "world": world}))
        if rank == 0:
            try:
                for index in range(world):
                    request = json.loads(get(f"request/{index}"))
                    if request != {"digest": digest, "world": world}:
                        raise ValueError("bootstrap configuration mismatch")
                lineage_namespace = hashlib.sha256(
                    json.dumps(["titaninfra-run-lineage-v1", lineage, role, ordinal]).encode()
                ).hexdigest()
                lineage_store = dist.PrefixStore(f"titaninfra/run-lineage/v1/{lineage_namespace}/", client)
                lineage_store.set_timeout(timedelta(seconds=max(0.001, deadline - time.monotonic())))
                lineage_config = config
                if restart > 0 and lineage_store.check(["identity"]):
                    previous = RunIdentity.from_json(lineage_store.get("identity").decode())
                    if previous.config_digest != digest:
                        raise ValueError("restart configuration differs from stored run lineage")
                    if config.run_id is not None and config.run_id != previous.run_id:
                        raise ValueError("restart run_id conflicts with stored run lineage")
                    lineage_config = config.model_copy(update={"run_id": previous.run_id})
                identity = _claim(lineage_config, root, inferred_task, digest, lineage, restart)
                lineage_store.set("identity", identity.to_json())
                store.set("identity", identity.to_json())
                for index in range(world):
                    if index == 0:
                        store.set("ack/0", digest)
                    if get(f"ack/{index}") != digest:
                        raise ValueError("bootstrap configuration acknowledgement mismatch")
                store.set("ready", json.dumps({"ok": True}))
            except BaseException as error:
                failure = json.dumps({"ok": False, "error": f"{type(error).__name__}: {error}"})
                store.set("identity", failure)
                store.set("ready", failure)
                raise
        else:
            payload = get("identity")
            data = json.loads(payload)
            if data.get("ok") is False:
                raise RuntimeError(data["error"])
            identity = RunIdentity.from_json(payload)
            if identity.config_digest != digest:
                raise ValueError("bootstrap configuration mismatch")
            store.set(f"ack/{rank}", digest)
        ready = json.loads(get("ready"))
        if not ready["ok"]:
            raise RuntimeError(ready["error"])
        return identity
    except Exception as error:
        raise RuntimeError(f"run identity bootstrap failed: {type(error).__name__}: {error}") from error
    finally:
        store = None
        client = None
