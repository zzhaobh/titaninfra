"""Single-consumer, local Trackio sink for the existing bounded scalar queue."""

import json
import os
import socket
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

from titaninfra.config.monitoring import validate_run_id

_SDK_VERSION = "0.47.1"
_AXES = ("trainer/step", "rl/step_serial", "eval/policy_version", "system/sample_time")


def _worker_env(directory: Path) -> dict[str, str]:
    # Trackio resolves paths at import. Never inherit cloud destinations, auth or CUDA visibility.
    keys = ("PATH", "PYTHONPATH", "LD_LIBRARY_PATH", "LANG", "TMPDIR")
    return {
        **{key: os.environ[key] for key in keys if key in os.environ},
        "TRACKIO_DIR": str(directory),
        "TRACKIO_STORAGE_MODE": "jsonl",
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "HF_HUB_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "DO_NOT_TRACK": "1",
    }


def _local_only(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto", "socket.bind", "sqlite3.connect"}:
        raise PermissionError(f"Local Trackio fragment writer blocked {event}")


def _serve(fd: int):
    with socket.socket(fileno=fd) as channel, channel.makefile("rb") as requests:
        try:
            sys.addaudithook(_local_only)
            if version("trackio") != _SDK_VERSION:
                raise RuntimeError(f"Install trackio=={_SDK_VERSION} for native JSONL fragments")
            from trackio import fragments, utils

            if utils.get_storage_mode() != "jsonl" or utils.TRACKIO_DIR != Path(os.environ["TRACKIO_DIR"]):
                raise RuntimeError("Trackio ignored local JSONL settings")
            # Use the SDK's own atomic writer directly. Run.log adds another queue,
            # probes existing runs and downgrades fragment I/O failures to warnings.
            writer = fragments.FragmentWriter()
            project, name, config = json.loads(requests.readline())
            for index, request in enumerate(requests):
                record = fragments.metric_record(
                    {
                        "project": project,
                        "run": name,
                        "run_id": name,
                        "config": config if index == 0 else None,
                        "metrics": json.loads(request),
                        # The sequence orders heterogeneous events. Actual axes stay in metrics.
                        "step": index,
                        "timestamp": datetime.now(UTC).isoformat(),
                        "log_id": uuid4().hex,
                    }
                )
                writer.write_local([record])
                channel.sendall(b"ok\n")
        except Exception as exc:
            channel.sendall(f"{type(exc).__name__}: {str(exc)[:512]}\n".encode())
            raise


class TrackioLogger:
    """Start the optional SDK on first use in the queue consumer. ACK one fragment at a time."""

    def __init__(
        self,
        *,
        directory: Path,
        project: str,
        run_id: str,
        attempt: int,
        config: dict,
        task: str | None = None,
        timeout_seconds: float = 7.0,
    ):
        self._directory = Path(directory).absolute()
        # Trackio has no task directory. Keep independently claimed runs in
        # different tasks distinct even when the run ID and attempt coincide.
        if task is not None and task not in {"pretrain", "sft", "cpt", "rl"}:
            raise ValueError("invalid Trackio task")
        suffix = f"-{task}" if task is not None else ""
        name = f"{validate_run_id(run_id)}{suffix}-attempt-{attempt:04d}"
        self._header = json.dumps([validate_run_id(project), name, config], allow_nan=False).encode() + b"\n"
        self._timeout = timeout_seconds
        self._process = None
        self._closed = False

    def bind_trainer_performance(self, receipt, *, preflight=None):
        """Attach the verified worker settings to the first SDK record."""
        if self._process is not None or self._closed:
            raise RuntimeError("Trackio configuration is already sealed")
        project, name, config = json.loads(self._header)
        if "trainer_performance" in config:
            raise RuntimeError("trainer configuration was already bound")
        config["trainer_performance"] = receipt
        if preflight is not None:
            config["preflight"] = preflight
        self._header = json.dumps([project, name, config], allow_nan=False).encode() + b"\n"

    def _start(self):
        local, peer = socket.socketpair()
        try:
            with peer:
                local.settimeout(self._timeout)
                self._process = subprocess.Popen(
                    [
                        sys.executable,
                        "-c",
                        "import sys; from titaninfra.monitoring.trackio import _serve; _serve(int(sys.argv[1]))",
                        str(peer.fileno()),
                    ],
                    pass_fds=(peer.fileno(),),
                    env=_worker_env(self._directory),
                    stdin=subprocess.DEVNULL,
                )
        except BaseException:
            local.close()
            raise
        self._channel = local
        self._responses = local.makefile("rb")
        local.sendall(self._header)

    def log(self, metrics, step):
        if self._closed:
            raise RuntimeError("Trackio writer is closed")
        if not any(axis in metrics and metrics[axis] == step for axis in _AXES):
            raise ValueError("Projected metrics must include their explicit axis value")
        payload = json.dumps(metrics, allow_nan=False, separators=(",", ":")).encode() + b"\n"
        try:
            if self._process is None:
                self._start()
            self._channel.sendall(payload)
            reply = self._responses.readline(4096)
            if reply != b"ok\n":
                raise RuntimeError(reply.decode(errors="replace").strip() or "Trackio writer exited before ACK")
        except BaseException:
            self._stop(abort=True)
            raise

    def _stop(self, *, abort: bool):
        if self._closed:
            return
        self._closed = True
        process = self._process
        if process is None:
            return
        self._responses.close()
        self._channel.close()
        if abort:
            process.kill()
            process.wait(timeout=0.5)
            return
        try:
            status = process.wait(timeout=self._timeout)
        except subprocess.TimeoutExpired as exc:
            process.kill()
            process.wait(timeout=0.5)
            raise TimeoutError("Trackio writer stalled during shutdown") from exc
        if status:
            raise RuntimeError(f"Trackio writer exited with status {status}")

    def close(self):
        self._stop(abort=False)
