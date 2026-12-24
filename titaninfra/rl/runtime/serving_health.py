"""Independent, observation-only actor and local server heartbeats."""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

logger = logging.getLogger(__name__)


class ReplicaProgress:
    """One bounded metrics reader per replica for direct boundary probes."""

    def __init__(self, base_url: str, *, max_bytes: int):
        parts = urlsplit(base_url)
        self.url = urlunsplit((parts.scheme, parts.netloc, "/metrics", "", ""))
        self.max_bytes = max_bytes
        self.sampler = None

    async def observe(self, replica: int, actor: dict, response: Any, timeout: float) -> dict:
        from titaninfra.monitoring.resources import VLLMMetrics

        try:
            pid = actor.get("server_pid")
            if type(pid) is not int or pid <= 0 or actor.get("server_exit") is not None:
                raise ValueError("missing owned server")
            if isinstance(response, BaseException) or response.status != 200:
                raise ValueError("missing version response")
            version = json.loads(response.body)["version"]
            if not isinstance(version, str) or not version:
                raise ValueError("missing vLLM version")
            key = f"{actor['actor_pid']}:{pid}:{version}:{self.url}"
            if self.sampler is None or self.sampler.engine_id != key:
                self.sampler = VLLMMetrics(
                    self.url, engine_id=key, replica=replica, version=version, timeout=timeout, max_bytes=self.max_bytes
                )
            sample = await asyncio.to_thread(self.sampler.scrape)
        except Exception as error:
            if self.sampler is None:
                return {
                    "available": False, "status": "unavailable", "generation_progress": "unknown",
                    "reason": type(error).__name__,
                }
            sample = self.sampler.unavailable(type(error).__name__)
        # Preserve freshness and the scalar counters. Raw Prometheus label
        # series can dominate a long, multi-replica health journal.
        return {k: v for k, v in sample.items() if k != "series"}


async def probe_replica(
    index: int, actor: Any, http: Any, *, timeout: float, progress: ReplicaProgress | None = None
) -> dict:
    """Never enqueue a generation request or turn missing telemetry into a model failure."""

    async def rpc_probe():
        async with asyncio.timeout(timeout):
            reply = await actor.flatten("rank").slice(rank=0).health.call_one()
            # Validate inside the individual probe. Only the owned process
            # identity belongs in the journal, even if an actor adds fields.
            if not isinstance(reply, dict) or not {"actor_pid", "server_pid", "server_exit"} <= reply.keys():
                raise ValueError("incomplete actor health response")
            actor_pid, pid, exit_code = reply["actor_pid"], reply["server_pid"], reply["server_exit"]
            if type(actor_pid) is not int or not 0 < actor_pid <= sys.maxsize:
                raise ValueError("invalid actor PID")
            if pid is not None and (type(pid) is not int or not 0 < pid <= sys.maxsize):
                raise ValueError("invalid server PID")
            if exit_code is not None and (pid is None or type(exit_code) is not int or abs(exit_code) > sys.maxsize):
                raise ValueError("invalid server exit status")
            return {"actor_pid": actor_pid, "server_pid": pid, "server_exit": exit_code}

    async def http_probe():
        async with asyncio.timeout(timeout):
            # /weight_info can queue behind a synchronous model checksum in the engine.
            # /version responds in the HTTP process independently of model execution.
            response = await http.request("GET", "/version")
            status = getattr(response, "status", None)
            if not isinstance(status, int) or not 100 <= status < 600:
                raise ValueError("invalid HTTP health status")
            return int(status), response

    rpc, result = await asyncio.gather(rpc_probe(), http_probe(), return_exceptions=True)
    if isinstance(result, BaseException):
        response = result
        http_health = {"available": False, "error": type(result).__name__}
    else:
        status, response = result
        http_health = {"available": 200 <= status < 300, "status": status}
    observation = {
        "observed_at": time.time(),
        "replica": index,
        "actor": (
            {"available": False, "error": type(rpc).__name__}
            if isinstance(rpc, BaseException)
            else {"available": True, **rpc}
        ),
        "http": http_health,
    }
    if progress is not None:
        observation["serving"] = await progress.observe(index, observation["actor"], response, timeout)
        observation["monotonic_ns"] = time.monotonic_ns()
    return observation


async def watch_replicas(
    replicas: list[tuple[Any, Any]], path: Path, *, interval: float, timeout: float,
    progress: list[ReplicaProgress] | None = None,
) -> None:
    """Write one bounded sample per replica and interval under the driver's attempt root."""

    def append(rows):
        with path.open("a", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, allow_nan=False) + "\n")

    try:
        while True:
            operation = "replica_probe"
            samples = await asyncio.gather(
                *(
                    probe_replica(i, actor, http, timeout=timeout, progress=progress[i] if progress else None)
                    for i, (actor, http) in enumerate(replicas)
                )
            )
            operation = "journal_append"
            await asyncio.to_thread(append, samples)
            await asyncio.sleep(interval)
    except Exception as error:
        logger.warning("Stopping generator health monitoring after an observation failure", exc_info=True)
        outcome_path = path.with_name(f"{path.stem}_failure.json")
        outcome = {
            "observed_at": time.time(),
            "scope": "monitoring",
            "status": "failed",
            "operation": operation,
            "error": type(error).__name__,
            "errno": getattr(error, "errno", None),
        }
        try:
            await asyncio.to_thread(outcome_path.write_text, json.dumps(outcome) + "\n", encoding="utf-8")
        except OSError:
            logger.warning("Could not persist the generator health monitoring failure", exc_info=True)
