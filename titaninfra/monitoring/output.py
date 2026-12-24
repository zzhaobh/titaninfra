import hashlib
import importlib.metadata
import json
import logging
import os
import platform
import socket
import subprocess
import traceback
from contextlib import ExitStack
from pathlib import Path

from titaninfra.config.schedule import resolve_schedule
from titaninfra.monitoring.lifecycle import resolve_lifecycle
from titaninfra.monitoring.logging import LocalLoggingSink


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


class RunOutput:
    def __init__(self, train, payload_factory, *, inferred_task, role, hf_ckpt_path=None, rank=None, metrics_rank=0,
                 plan_sha256=None):
        self.schedule = resolve_schedule(train, rl=inferred_task == "rl")
        self.identity = resolve_lifecycle(train, inferred_task=inferred_task, plan_sha256=plan_sha256)
        self.paths = self.identity.paths
        self.rank = int(os.environ.get("RANK", "0")) if rank is None else rank
        self.role = role
        self.resource = None
        self.monitor = None
        self.monitor_config = self.schedule.diagnostics.resources
        self.metrics_rank = metrics_rank
        self.metrics_sink = None
        self.native_console = None
        self.stack = ExitStack()
        coverage = ("rank0 Python logging only; not stdout/stderr or multi-node aggregation" if role == "trainer"
                    else "driver Python logging only; not actor output or stdout/stderr capture")
        self.state = {"task": self.identity.task, "run_id": self.identity.run_id, "attempt": self.identity.attempt,
                      "bootstrap_config_sha256": self.identity.config_digest,
                      "rank": self.rank, "role": role, "status": "starting",
                      "resume": {"resume_from": train.resume_from, "hf_ckpt_path": hf_ckpt_path},
                      "checkpoint": {"dump_folder": train.dump_folder, "ckpt_subdir": train.ckpt_subdir},
                      "wandb": {"configured_run_id": train.wandb_run_id,
                                "owner_records": f"workers/*/{role}/*/run.json"},
                      "console_coverage": coverage}
        if self.identity.membership_slot is not None:
            self.state["elastic_membership"] = {
                "slot": self.identity.membership_slot,
                "generation": self.identity.restart_count,
                "scope": self.identity.rendezvous_id,
            }
        # Keep the effective monitoring policy separate from the requested
        # recipe and the RL rollout schedule, both of which participate in replay.
        self.state["logging_schedule"] = self.schedule.model_dump(mode="json")
        self.state["metrics_rank"] = metrics_rank
        if metrics_rank:
            self.state["console_coverage"] = f"metrics rank {metrics_rank} Python logging only"
        if self.paths.project is not None:
            self.state.update(
                project=self.paths.project,
                experiment_name=train.logging.experiment_name or self.identity.task,
                paths={
                    "log_root": str(self.paths.log_root),
                    "trackio_dir": str(self.paths.trackio_dir),
                    **{key: str(path) for key, path in vars(self.paths).items() if isinstance(path, Path)},
                },
            )
        worker = self.paths.workers / socket.gethostname() / role / f"{self.rank}-{os.getpid()}"
        self.worker_state = worker / "run.json"
        try:
            worker.mkdir(parents=True, exist_ok=False)
            self.persist()
            if role == 'driver':
                from titaninfra.monitoring.console import NativeConsoleCapture

                directory = self.paths.attempt_root / 'console' / socket.gethostname() / role / worker.name
                directory.mkdir(parents=True, exist_ok=False)
                self.native_console = NativeConsoleCapture(directory)
                for name in ('stdout', 'stderr'):
                    (worker / f'native.{name}').symlink_to(directory / f'native.{name}')
                self.state['console_coverage'] = ('driver Python logging plus fd 1/2; '
                                                  'actors own separate console fragments')
            previous = []
            for path in self.paths.attempt_root.parent.iterdir():
                prefix, separator, number = path.name.partition("-")
                if (prefix == "attempt" and separator and number.isdecimal()
                        and int(number) < self.identity.attempt and path.is_dir() and not path.is_symlink()):
                    previous.append((int(number), str(path)))
            self.resume_folders = tuple(path for _, path in sorted(previous, reverse=True))
            payload = payload_factory()
            digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
            self.state.update(resolved_config_sha256=digest, software=self._versions(), code=self._code())
            order_digest = resolved_layer_lr_digest(
                payload, digest, expected_rules=train.optimizer.layer_lr_overrides or {}
            )
            if order_digest is not None:
                self.state["resolved_layer_lr_sha256"] = order_digest
            self.persist()
            handler = logging.FileHandler(worker.with_suffix(".log"), encoding="utf-8")
            handler.setFormatter(logging.Formatter("%(message)s"))
            root = logging.getLogger()
            root.addHandler(handler)
            self.stack.callback(handler.close)
            self.stack.callback(root.removeHandler, handler)
            if self.rank == 0:
                self.paths.resolved_config.write_text(json.dumps({**payload, "sha256": digest}, indent=2) + "\n")
            # RL requires step and evaluation journals even without scalar exports.
            if self.rank == metrics_rank and (inferred_task == "rl" or self.schedule.has_metrics):
                self.metrics_sink = self.stack.enter_context(LocalLoggingSink(self.paths, logger=root))
            from titaninfra.monitoring.adapters import open_structured_logging

            self.stack.enter_context(open_structured_logging(self.identity, role=role, rank=self.rank))
            config = self.monitor_config
            if config.enabled:
                from titaninfra.monitoring.resources import ResourceJournal

                checkpoint_path = Path(train.dump_folder) / train.ckpt_subdir if inferred_task == "rl" else None
                self.monitor = ResourceJournal(self.paths.attempt_root, role=role, rank=self.rank,
                                               identity=self.identity, interval=config.interval_seconds,
                                               capacity=config.queue_capacity, checkpoint_path=checkpoint_path)
                self.stack.callback(self.monitor.close)
                self.monitor.activate()
        except BaseException as error:
            self._record_failure(error)
            try:
                self.close()
            except BaseException:
                pass
            raise

    def _close_native_console(self):
        if self.native_console is not None:
            self.state['native_console'] = self.native_console.close()
            self.persist()

    def close(self):
        primary = None
        try:
            self.stack.close()
        except BaseException as error:
            primary = error
        try:
            self._close_native_console()
        except BaseException as error:
            if primary is None:
                primary = error
        if primary is not None:
            raise primary

    @staticmethod
    def _versions():
        versions = {"python": platform.python_version()}
        for package in ("torch", "torchtitan", "titaninfra", "wandb", "tensorboard"):
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                versions[package] = "unavailable"
        return versions

    @staticmethod
    def _code():
        try:
            commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[2],
                                    capture_output=True, text=True, timeout=3, check=True).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            commit = "unavailable"
        return {"commit": commit}

    def persist(self):
        text = json.dumps(self.state, indent=2) + "\n"
        if self.rank == 0:
            self.paths.run_manifest.write_text(text)
        self.worker_state.write_text(text)

    def failure(self, error):
        self.paths.failures.mkdir(exist_ok=True)
        trace = "".join(traceback.format_exception(type(error), error, error.__traceback__))
        payload = {"error_type": type(error).__name__, "error": str(error), "traceback": trace}
        (self.paths.failures / f"{self.role}-{self.rank}-{os.getpid()}.json").write_text(json.dumps(payload) + "\n")

    def _record_failure(self, error):
        self.state["status"] = "cancelled" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "failed"
        try:
            self.failure(error)
        except BaseException:
            pass
        try:
            self.persist()
        except BaseException:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        primary = exc
        if exc is not None:
            self._record_failure(exc)
            if self.monitor is not None:
                try:
                    self.monitor.failure(exc)
                except BaseException:
                    pass
        try:
            if self.resource is not None:
                self.resource.close()
        except BaseException as error:
            if primary is None:
                primary = error
            else:
                try:
                    self.state["cleanup_error"] = str(error)
                except BaseException:
                    pass
        if primary is not None:
            self._record_failure(primary)
        else:
            self.state["status"] = "completed"
            try:
                self.persist()
            except BaseException as error:
                primary = error
                self._record_failure(primary)
        try:
            self.close()
        except BaseException as error:
            if primary is None:
                primary = error
                self._record_failure(primary)
        if exc is None and primary is not None:
            raise primary
        return False
