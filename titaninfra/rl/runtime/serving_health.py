"""Independent, observation-only actor and local server heartbeats."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

logger = logging.getLogger(__name__)


class ScreeningProgress:
    """One bounded metrics reader per frozen replica, with no training worker journal."""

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
        # series can dominate a long, multi-replica screening journal.
        return {k: v for k, v in sample.items() if k != "series"}


async def probe_replica(
    index: int, actor: Any, http: Any, *, timeout: float, progress: ScreeningProgress | None = None
) -> dict:
    """Never enqueue a generation request or turn missing telemetry into a model failure."""

    async def rpc_probe():
        async with asyncio.timeout(timeout):
            return await actor.flatten("rank").slice(rank=0).health.call_one()

    async def http_probe():
        async with asyncio.timeout(timeout):
            # /weight_info can queue behind a synchronous model checksum in the engine.
            # /version responds in the HTTP process independently of model execution.
            return await http.request("GET", "/version")

    rpc, response = await asyncio.gather(rpc_probe(), http_probe(), return_exceptions=True)
    status = response if isinstance(response, BaseException) else response.status
    observation = {
        "observed_at": time.time(),
        "replica": index,
        "actor": (
            {"available": False, "error": type(rpc).__name__}
            if isinstance(rpc, BaseException)
            else {"available": True, **rpc}
        ),
        "http": (
            {"available": False, "error": type(status).__name__}
            if isinstance(status, BaseException)
            else {"available": 200 <= status < 300, "status": status}
        ),
    }
    if progress is not None:
        observation["serving"] = await progress.observe(index, observation["actor"], response, timeout)
        observation["monotonic_ns"] = time.monotonic_ns()
    return observation


async def watch_replicas(
    replicas: list[tuple[Any, Any]], path: Path, *, interval: float, timeout: float,
    progress: list[ScreeningProgress] | None = None,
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
