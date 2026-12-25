import dataclasses
import hashlib
import json
import math
import os
import re
import threading
import time
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from titaninfra.config import LoggingConfig
from titaninfra.config.monitoring import validate_run_id
from titaninfra.monitoring.run import RunPaths, claim_run_paths, resolve_run_paths

_MEMBER_PREFIX = "titaninfra-membership-v1:"


def _validate_plan_digest(value: str | None) -> None:
    if value is not None and (not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value)):
        raise ValueError("plan_sha256 must be a lowercase SHA-256 digest")


@dataclasses.dataclass(frozen=True)
class RunIdentity:
    task: str
    run_id: str
    attempt: int
    paths: RunPaths
    config_digest: str
    rendezvous_id: str | None = None
    restart_count: int = 0
    plan_sha256: str | None = None
    membership_slot: int | None = None

    def to_json(self) -> str:
        payload = dataclasses.asdict(self)
        if self.membership_slot is None:
            payload.pop("membership_slot")
        if self.plan_sha256 is None:
            payload.pop("plan_sha256")
        payload["paths"] = {key: str(value) for key, value in payload["paths"].items() if value is not None}
        return json.dumps(payload, sort_keys=True)

    @classmethod
    def from_json(cls, value: str) -> "RunIdentity":
        payload = json.loads(value)
        raw = payload.pop("paths")
        project = raw.pop("project", None)
        paths = RunPaths(project=project, **{key: Path(path) for key, path in raw.items()})
        identity = cls(paths=paths, **payload)
        _validate_plan_digest(identity.plan_sha256)
        checked = resolve_run_paths(
            LoggingConfig(task=identity.task, run_id=identity.run_id, attempt=identity.attempt,
                          log_root=str(paths.log_root), project=paths.project),
            dump_folder="", inferred_task=identity.task, run_id=identity.run_id, attempt=identity.attempt,
        )
        if paths != checked:
            raise ValueError("launcher identity paths must be absolute and consistent")
        if not isinstance(identity.config_digest, str) or len(identity.config_digest) != 64:
            raise ValueError("invalid identity configuration digest")
        if type(identity.restart_count) is not int or identity.restart_count < 0:
            raise ValueError("invalid identity restart count")
        slot = identity.membership_slot
        bound = isinstance(identity.rendezvous_id, str) and identity.rendezvous_id.startswith(_MEMBER_PREFIX)
        if bound != (slot is not None) or (slot is not None and (type(slot) is not int or slot < 0)):
            raise ValueError("invalid identity membership slot")
        return identity


_ORDINALS: dict[tuple[str, str, int], int] = {}
_ORDINAL_LOCK = threading.Lock()


def _slot_lineage(lineage: str | None, slot: int | None) -> str | None:
    if slot is None:
        return lineage
    return _MEMBER_PREFIX + hashlib.sha256(json.dumps([lineage, slot]).encode()).hexdigest()


def _next_slot(lineage: str | None, role: str, restart: int, *, expected: int | None = None) -> int:
    key = (lineage or "", role, restart)
    with _ORDINAL_LOCK:
        slot = _ORDINALS.get(key, 0)
        if expected is not None and expected != slot:
            raise ValueError("launcher identity membership slot mismatch")
        _ORDINALS[key] = slot + 1
        return slot


def resolved_layer_lr_digest(
    payload: dict, config_sha256: str, *, expected_rules: dict[str, float] | None = None
) -> str | None:
    """Bind first-match rule order to the unchanged, key-sorted configuration digest."""
    train = payload.get("train", payload)
    if not isinstance(train, dict):
        raise ValueError("expected a training configuration object")
    if "optimizer" in train and "layer_lr_overrides" in train:
        raise ValueError("mixed flat and nested layer_lr_overrides")
    owner = train.get("optimizer", train)
    if not isinstance(owner, dict):
        raise ValueError("expected an optimizer configuration object")
    rules = owner.get("layer_lr_overrides")
    if rules is None:
        rules = {}
    if not isinstance(rules, dict):
        raise ValueError("expected a layer_lr_overrides mapping")
    if expected_rules is not None and list(rules.items()) != list(expected_rules.items()):
        raise ValueError("resolved layer_lr_overrides differ from training rule order")
    if len(rules) < 2:
        return None
    # Keep unrelated JSON object order immaterial. Only this list is ordered.
    evidence = json.dumps([config_sha256, list(rules.items())], allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(evidence.encode()).hexdigest()


def _configuration(
    train_config: Any, inferred_task: str, *, launcher_root: Path | None = None,
) -> tuple[LoggingConfig, str, str]:
    config = train_config.logging
    configured = Path(config.log_root if config.log_root is not None else Path(train_config.dump_folder) / "logs")
    root = str(launcher_root if launcher_root is not None and not configured.is_absolute() else configured.absolute())
    payload = train_config.model_dump(mode="json") if hasattr(train_config, "model_dump") else {
        "dump_folder": train_config.dump_folder,
    }
    # TrainConfig resolves checkpoint defaults and records inherited probe intervals.
    # Dumping the child alone would hash different inputs after a full recipe reload.
    policy = payload.get("logging") or config.model_dump()
    payload = {**payload, "logging": {**policy, "log_root": root},
               "configured_log_root": config.log_root, "inferred_task": inferred_task}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()
    # The launcher, all ranks and a restarting agent must agree on first-match
    # optimizer rules. Keep the existing identity when order cannot matter.
    return config, root, resolved_layer_lr_digest(payload, digest) or digest


def _resume_config(config: LoggingConfig, train: Any, task: str) -> LoggingConfig:
    if (config.archive_project is None or config.run_id is not None or task == "rl"
            or not getattr(train, "uses_grain", False) or not getattr(train, "resume_from", None)):
        return config

    from titaninfra.checkpointing.grain import latest

    # Follow the same parent selection as Grain. Read only the first event on
    # the owner. The checkpoint loader verifies the receipt and every event.
    source = Path(train.resume_from).resolve()
    parent = source.parent if source.name.startswith(("step-", "step_")) else source
    checkpoint = latest(parent)
    if checkpoint is None or checkpoint.name == "step-0" or not (checkpoint / "READY").is_file():
        return config
    with (checkpoint / "steps.jsonl").open("rb") as events:
        run_id = validate_run_id(json.loads(events.readline())["run_id"])
    return config.model_copy(update={"run_id": run_id})


def _claim(config: LoggingConfig, root: str, task: str, digest: str, lineage: str | None,
           restart: int, train: Any, plan_sha256: str | None, *, owner: str | None = None,
           role: str = "default", membership_slot: int | None = None) -> RunIdentity:
    config = _resume_config(config, train, task)
    if owner is not None and config.run_id is None:
        # Rank zero and the agent store can both change when a job resizes.
        # Preserve the same logical run across generations, including singleton rounds.
        key = json.dumps(["titaninfra-run-owner-v1", owner, role, membership_slot])
        run_id = hashlib.sha256(key.encode()).hexdigest()
        config = config.model_copy(update={"run_id": run_id})
    fresh = config.archive_project is not None and config.run_id is None
    if fresh:
        stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        base = f"{config.experiment_name or config.task or task}_{stamp}"
        run_id = base
    else:
        run_id = config.run_id or uuid.uuid4().hex
    attempt = config.attempt or 1
    while True:
        paths = resolve_run_paths(
            config.model_copy(update={"log_root": root, "attempt": attempt}),
            dump_folder="", inferred_task=task, run_id=run_id, attempt=attempt,
        )
        try:
            if fresh:
                claim_run_paths(paths, require_new_run=True)
            else:
                claim_run_paths(paths)
        except FileExistsError:
            if fresh:
                run_id = f"{base}_{uuid.uuid4().hex}"
                continue
            if config.attempt is not None:
                raise
            attempt += 1
        else:
            return RunIdentity(
                config.task or task, run_id, attempt, paths, digest, lineage, restart, plan_sha256, membership_slot
            )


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


def resolve_lifecycle(
    train_config: Any, *, inferred_task: str, timeout_seconds: float = 180.0, plan_sha256: str | None = None,
) -> RunIdentity:
    _validate_plan_digest(plan_sha256)
    if isinstance(timeout_seconds, bool) or not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("bootstrap timeout must be finite and positive")
    membership = None
    if inferred_task != "rl":
        from titaninfra.planning.elastic_agent import worker_membership

        # Use the report already verified by this worker. The plan file may have changed.
        membership = worker_membership(plan_sha256)
    role = os.environ.get("ROLE_NAME", "default")
    lineage = os.environ.get("TORCHELASTIC_RUN_ID")
    owner = None
    if membership is None:
        restart = int(os.environ.get("TORCHELASTIC_RESTART_COUNT", "0"))
        if restart < 0:
            raise ValueError("invalid bootstrap rank/world/restart")
    else:
        owner = membership.owner
        restart = membership.generation
        # The local agent retry count can differ between members of the same epoch.
        scope = json.dumps([lineage, role, owner, membership.epoch, restart])
        lineage = _MEMBER_PREFIX + hashlib.sha256(scope.encode()).hexdigest()
    launcher = os.environ.get("TITANINFRA_RUN_IDENTITY")
    identity = RunIdentity.from_json(launcher) if launcher is not None else None
    config, root, digest = _configuration(
        train_config, inferred_task,
        launcher_root=identity.paths.log_root if identity is not None else None,
    )
    if identity is not None:
        expected = resolve_run_paths(config.model_copy(update={"log_root": root}), dump_folder="",
                                     inferred_task=inferred_task, run_id=identity.run_id, attempt=identity.attempt)
        if identity.config_digest != digest or expected != identity.paths or identity.plan_sha256 != plan_sha256:
            raise ValueError("launcher identity conflicts with configuration")
        if (membership is None) != (identity.membership_slot is None):
            raise ValueError("launcher identity membership mismatch")
        if membership is not None or lineage is not None or "TORCHELASTIC_RESTART_COUNT" in os.environ:
            expected_lineage = _slot_lineage(lineage, identity.membership_slot)
            if identity.rendezvous_id != expected_lineage or identity.restart_count != restart:
                raise ValueError(
                    "launcher identity elastic lineage/restart mismatch; allocate a new attempt for this epoch"
                )
        _validate_claimed_path(identity.paths.attempt_root)
        if membership is not None:
            _next_slot(lineage, role, restart, expected=identity.membership_slot)
        return identity

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world < 1 or not 0 <= rank < world:
        raise ValueError("invalid bootstrap rank/world/restart")
    slot = _next_slot(lineage, role, restart) if membership is not None else None
    lineage = _slot_lineage(lineage, slot)
    if world == 1:
        return _claim(config, root, inferred_task, digest, lineage, restart, train_config, plan_sha256,
                      owner=owner, role=role, membership_slot=slot)
    if os.environ.get("TORCHELASTIC_USE_AGENT_STORE") != "True":
        raise RuntimeError("shared run identity requires launcher identity or an existing agent-owned Store")
    host, port = os.environ.get("MASTER_ADDR"), os.environ.get("MASTER_PORT")
    if not host or not port:
        raise RuntimeError("agent-owned Store requires MASTER_ADDR and MASTER_PORT")

    import torch.distributed as dist

    ordinal = slot if slot is not None else _next_slot(lineage, role, restart)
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

        # Check the whole admission, including missing plans and divergent future sizes.
        # Keep this per-attempt agreement separate from the stable lineage configuration.
        expected_request = {"digest": digest, "world": world}
        if plan_sha256 is not None:
            expected_request["plan_sha256"] = plan_sha256
        store.set(f"request/{rank}", json.dumps(expected_request))
        if rank == 0:
            try:
                for index in range(world):
                    request = json.loads(get(f"request/{index}"))
                    if request != expected_request:
                        raise ValueError("bootstrap configuration mismatch")
                lineage_key = ["titaninfra-run-lineage-v1", lineage, role, ordinal]
                if owner is not None:
                    lineage_key = ["titaninfra-member-lineage-v1", owner, role, ordinal]
                lineage_namespace = hashlib.sha256(json.dumps(lineage_key).encode()).hexdigest()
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
                identity = _claim(
                    lineage_config, root, inferred_task, digest, lineage, restart, train_config, plan_sha256,
                    owner=owner, role=role, membership_slot=slot,
                )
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
            if identity.config_digest != digest or identity.plan_sha256 != plan_sha256:
                raise ValueError("bootstrap configuration mismatch")
            if identity.membership_slot != slot or (
                slot is not None and (identity.rendezvous_id != lineage or identity.restart_count != restart)
            ):
                raise ValueError("bootstrap membership mismatch")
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
