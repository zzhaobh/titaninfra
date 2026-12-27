import asyncio
import copy
import json
import logging
import os
import socket
import traceback

from titaninfra.monitoring.compiler import CompilerReceipt
from titaninfra.monitoring.lifecycle import RunIdentity, _validate_claimed_path


class _BareWorkerFormatter(logging.Formatter):
    def format(self, record):
        formatted = copy.copy(record)
        message = formatted.getMessage()
        prefix = getattr(formatted, "actor_prefix", None)
        while prefix and message.startswith(prefix):
            message = message[len(prefix):]
        formatted.msg, formatted.args = message, ()
        if formatted.exc_info:
            formatted.exc_text = None
        return super().format(formatted)


class WorkerLoggingOutput:
    def __init__(
        self, identity: RunIdentity, *, role: str, rank: int, replica_index=None, monitor_config=None, enabled=True
    ):
        _validate_claimed_path(identity.paths.attempt_root)
        self.identity = identity
        self.closed = False
        self._detached = False
        self._structured_closed = False
        self._file_closed = False
        self._console_closed = False
        self._failures = []
        self._primary_failure = None
        self.structured = None
        self.targets = []
        self.levels = []
        self.console = None
        self.monitor = None
        self.native_console = None
        from titaninfra.config import ResourceMonitorConfig

        self.monitor_config = monitor_config or ResourceMonitorConfig()
        label = role if replica_index is None else f"{role}-{replica_index}"
        self.directory = identity.paths.workers / socket.gethostname() / label / f"{rank}-{os.getpid()}"
        self.directory.mkdir(parents=True, exist_ok=False)
        self.state = {"run_id": identity.run_id, "attempt": identity.attempt, "task": identity.task,
                      "role": role, "rank": rank, "pid": os.getpid(), "host": socket.gethostname(),
                      "replica_index": replica_index, "status": "starting", "config_digest": identity.config_digest,
                      "console_coverage": "worker Python logging; native vLLM/EngineCore fds not captured"}
        self._compiler_receipt = CompilerReceipt(self.state)
        self.handler = None
        try:
            # Keep ownership, failures, placement and checkpoint receipts in
            # the attempt directory even when no log sinks are opened.
            if not enabled:
                self.state.update(status="ready", console_coverage="disabled")
                self.persist()
                return

            from titaninfra.monitoring.adapters import open_structured_logging
            from titaninfra.monitoring.console import NativeConsoleCapture

            self.handler = logging.FileHandler(self.directory.with_suffix(".log"), encoding="utf-8")
            self.handler.setFormatter(_BareWorkerFormatter())
            self.persist()

            console_directory = (identity.paths.attempt_root / 'console' / socket.gethostname()
                                 / label / self.directory.name)
            console_directory.mkdir(parents=True, exist_ok=False)
            self.native_console = NativeConsoleCapture(console_directory)
            for name in ('stdout', 'stderr'):
                (self.directory / f'native.{name}').symlink_to(console_directory / f'native.{name}')
            self.state['console_coverage'] = 'worker Python logging plus fd 1/2 and inherited server children'
            root = logging.getLogger()
            if not root.handlers:
                self.console = logging.StreamHandler()
                self.console.setFormatter(_BareWorkerFormatter())
                root.addHandler(self.console)
            root.addHandler(self.handler)
            self.targets.append(root)
            for name in ("titaninfra.rl.services.environment", "titaninfra.rl.services.generator_pool",
                         "titaninfra.rl.services.rollout_router", "titaninfra.rl.services.trainer",
                         "titaninfra.rl.services.generator", "titaninfra.rl.services.rollout"):
                logger = logging.getLogger(name)
                self.levels.append((logger, logger.level))
                logger.setLevel(logging.INFO)
                if not logger.propagate:
                    logger.addHandler(self.handler)
                    self.targets.append(logger)
            self.structured = open_structured_logging(identity, role=label, rank=rank)
            if self.monitor_config.enabled:
                from titaninfra.monitoring.resources import ResourceJournal

                self.monitor = ResourceJournal(identity.paths.attempt_root, role=role, rank=rank,
                                               replica=replica_index, identity=identity,
                                               interval=self.monitor_config.interval_seconds,
                                               capacity=self.monitor_config.queue_capacity)
                self.monitor.activate()
            self.state["status"] = "ready"
            self.persist()
        except BaseException as error:
            self.failure(error)
            try:
                self.close()
            except BaseException:
                pass
            raise

    def persist(self):
        (self.directory / "run.json").write_text(json.dumps(self.state, indent=2) + "\n")

    def server_ownership(self, *, pid, pgid, owned, version=None):
        self.state["server"] = {"pid": pid, "pgid": pgid, "owned": owned}
        if owned and pid is not None:
            if version is not None:
                self.state["server"]["version"] = version
            import psutil

            try:
                self.state["server_process"] = {"pid": pid, "started_at": psutil.Process(pid).create_time()}
            except psutil.Error as error:
                self.state["server_process"] = {"pid": pid, "available": False, "reason": str(error)}
        self.persist()

    def configure_serving(self, readiness_url):
        if self.monitor is None:
            return
        if not self.monitor_config.vllm_scrape:
            self.monitor.safe_emit({"event": "serving", "serving": {
                "available": False, "status": "unavailable", "reason": "vLLM scrape disabled"}})
            return
        from urllib.parse import urlsplit, urlunsplit

        from titaninfra.monitoring.resources import VLLMMetrics

        server = self.state.get("server", {})
        process = self.state.get("server_process", {})
        if not readiness_url or not server.get("owned") or "started_at" not in process or not server.get("version"):
            self.monitor.safe_emit({"event": "serving", "serving": {
                "available": False, "status": "unavailable", "reason": "owned engine identity unavailable"}})
            return
        parts = urlsplit(readiness_url)
        url = urlunsplit((parts.scheme, parts.netloc, "/metrics", "", ""))
        engine = f"{self.state['host']}:{server['pid']}:{process['started_at']}:{url}"
        self.monitor.serving = VLLMMetrics(
            url, engine_id=engine, replica=self.state["replica_index"], version=server["version"],
            timeout=self.monitor_config.scrape_timeout_seconds, max_bytes=self.monitor_config.scrape_max_bytes,
        )

    def failure(self, error):
        if not any(error is previous for previous in self._failures):
            payload = {"error": str(error), "error_type": type(error).__name__,
                       "traceback": "".join(traceback.format_exception(type(error), error, error.__traceback__))}
            self._failures.append(error)
            if self._primary_failure is None:
                self._primary_failure = payload
                cancelled = isinstance(error, (KeyboardInterrupt, SystemExit, asyncio.CancelledError))
                self.state["status"] = "cancelled" if cancelled else "failed"
                self.state["primary_failure"] = payload
            else:
                self.state.setdefault("secondary_failures", []).append(payload)
        try:
            self.persist()
        except BaseException:
            pass
        try:
            self._persist_failure()
        except BaseException:
            pass
        if self.monitor is not None:
            try:
                self.monitor.failure(error)
            except BaseException:
                pass

    def _persist_failure(self):
        if self._primary_failure is not None:
            folder = self.identity.paths.failures
            folder.mkdir(exist_ok=True)
            payload = {**self.state, **self._primary_failure}
            (folder / f"{self.directory.parent.name}-{self.directory.name}.json").write_text(json.dumps(payload) + "\n")

    @property
    def resources_closed(self):
        return (self._structured_closed and self._file_closed and self._console_closed
                and (self.native_console is None or self.native_console.closed))

    def observe_checkpoint(self, event):
        from titaninfra.monitoring.evidence import CheckpointEvidence

        if not hasattr(self, 'checkpoint_evidence'):
            self.checkpoint_evidence = CheckpointEvidence(self)
        self.checkpoint_evidence(event)

    def close(self):
        if hasattr(self, 'checkpoint_evidence'):
            self.checkpoint_evidence.deactivate()
        if self.closed:
            return
        self._compiler_receipt.finish()
        first_error = None
        if self.monitor is not None:
            try:
                # An optional journal can fail without changing the service's
                # outcome. Retry a failed handle once and retain both errors.
                sampler = getattr(self.monitor, "sampler", None)
                if sampler is None:
                    # A close-only monitor has no journal to retain failures.
                    self.monitor.close()
                else:
                    for _ in range(2):
                        try:
                            self.monitor.close()
                        except Exception as error:
                            sampler.record_error(error)
                        if self.monitor.closed:
                            break
                    self.state["resource_health"] = sampler.health()
            except BaseException as error:
                self.failure(error)
                first_error = error
        if not self._detached:
            for target in self.targets:
                target.removeHandler(self.handler)
            for logger, level in self.levels:
                logger.setLevel(level)
            if self.console is not None:
                logging.getLogger().removeHandler(self.console)
            self._detached = True
        for resource, flag in ((self.structured, "_structured_closed"),
                               (self.handler, "_file_closed"), (self.console, "_console_closed")):
            if getattr(self, flag):
                continue
            try:
                if resource is not None:
                    resource.close()
                setattr(self, flag, True)
            except BaseException as error:
                self.failure(error)
                if first_error is None:
                    first_error = error
        if self.native_console is not None:
            try:
                self.state['native_console'] = self.native_console.close()
            except BaseException as error:
                self.failure(error)
                if first_error is None:
                    first_error = error
        if first_error is not None:
            raise first_error
        if self.state["status"] == "ready":
            self.state["status"] = "closed"
        try:
            self.persist()
            self._persist_failure()
        except BaseException as error:
            self.failure(error)
            raise
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, kind, error, tb):
        if error is not None:
            self.failure(error)
        try:
            self.close()
        except BaseException:
            if error is None:
                raise
        return False
