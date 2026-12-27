"""Agree on dense vLLM transfer channels before any receiver enters NCCL."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import socket
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ChannelPlan:
    replica: str
    port: int
    workers: int
    trainers: tuple[int, ...]

    @property
    def rank_offset(self) -> int:
        return len(self.trainers)

    @property
    def world_size(self) -> int:
        return self.rank_offset + self.workers

    def worker_rank(self, *, dp_index: int, model_world_size: int, rank: int) -> int:
        """Match vLLM nccl_common._worker_group_rank for one inference replica."""
        if (
            dp_index < 0
            or not 0 <= rank < model_world_size
            or self.workers % model_world_size
            or dp_index >= self.workers // model_world_size
        ):
            raise ValueError("Invalid inference worker coordinates")
        return self.rank_offset + dp_index * model_world_size + rank

    def check_workers(self, rows: list[dict], *, initialized: bool) -> None:
        """Validate an unordered collective_rpc reply, including full rank coverage."""
        if len(rows) != self.workers:
            raise ValueError(f"{self.replica}: expected {self.workers} workers, got {len(rows)}")
        seen = set()
        for row in rows:
            if (
                not all(isinstance(row.get(k), str) and row[k].strip() for k in ("host", "device", "gpu_uuid"))
                or type(row.get("pid")) is not int
                or row["pid"] <= 0
                or not all(type(row.get(k)) is int for k in ("dp_index", "model_world_size", "rank"))
                or row["model_world_size"] != rows[0]["model_world_size"]
            ):
                raise ValueError(f"{self.replica}: invalid worker metadata {row}")
            rank = self.worker_rank(
                dp_index=row["dp_index"], model_world_size=row["model_world_size"], rank=row["rank"]
            )
            expected = (rank, self.world_size, self.rank_offset) if initialized else (None, None, None)
            actual = tuple(row.get(k) for k in ("channel_rank", "world_size", "rank_offset"))
            if rank in seen or actual != expected or (initialized and any(type(n) is not int for n in actual)):
                raise ValueError(f"{self.replica}: unexpected worker channel {row}, expected {expected}")
            seen.add(rank)
        logger.info("Dense weight replica=%s initialized=%s workers=%s", self.replica, initialized, rows)

    def check_engine(self, engine: Any, rank: int) -> None:
        group = engine.model_update_group
        if engine.rank != rank or engine.is_sender != (rank == 0):
            raise ValueError("Unexpected global trainer sender rank")
        if rank in self.trainers:
            if group is None or group.rank != self.trainers.index(rank) or group.world_size != self.world_size:
                raise ValueError(f"{self.replica}: unexpected trainer communicator")
            logger.info(
                "Dense weight replica=%s trainer=%d channel_rank=%d device=%s",
                self.replica,
                rank,
                group.rank,
                group.device,
            )
        elif group is not None:
            raise ValueError("Non-sender unexpectedly owns a trainer communicator")


async def read_channel_workers(
    plans: Sequence[ChannelPlan],
    clients: Sequence[Any],
    *,
    disjoint: bool,
    previous: tuple[dict, ...] = (),
) -> tuple[dict, ...]:
    """Read one inventory per channel in parallel, then validate in channel order."""
    channels = tuple(zip(plans, clients, strict=True))
    # There is one read per configured channel. Wait for all of them before
    # reporting failure so none can race the next phase or teardown.
    reads = [asyncio.create_task(client.weight_channel()) for _, client in channels]
    try:
        replies = await asyncio.gather(*reads, return_exceptions=True)
    except asyncio.CancelledError:
        for read in reads:
            read.cancel()
        await asyncio.gather(*reads, return_exceptions=True)
        raise
    workers = []
    devices = set()
    for index, ((plan, _), rows) in enumerate(zip(channels, replies, strict=True)):
        if isinstance(rows, BaseException):
            raise RuntimeError(f"Failed to read weight channel replica {index} ({plan.replica})") from rows
        plan.check_workers(rows, initialized=bool(previous))
        for row in sorted(rows, key=lambda r: (r["dp_index"], r["rank"])):
            uuid = row["gpu_uuid"]
            if disjoint and uuid in devices:
                raise ValueError(f"duplicate generator GPU UUID {uuid!r} at replica {index}")
            devices.add(uuid)
            workers.append(dict(row, replica_index=index, replica=plan.replica))
    if previous:
        keys = ("replica_index", "replica", "host", "device", "gpu_uuid", "pid", "dp_index", "model_world_size", "rank")
        for before, after in zip(previous, workers, strict=True):
            if any(before[k] != after[k] for k in keys):
                raise ValueError(f"Generator worker identity changed: {before} -> {after}")
    return tuple(workers)


@dataclass(frozen=True)
class _Agreement:
    rank: int
    host: str
    device: str
    replicas: tuple[str, ...]
    base_port: int
    workers: int
    digest: str
    error: str | None


def _gather(local: Any) -> list[Any]:
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return [local]
    # PyTorch stages object collectives on the current CUDA device for NCCL.
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, local)
    return gathered


def _write_plan(path: Path, payload: str, rows: list[_Agreement], plans: tuple[ChannelPlan, ...], version: int) -> None:
    temporary = None
    try:
        if path.exists():
            return
        wire, components = json.loads(payload)
        counts = {
            "wire_tensors": len(wire),
            "components": len(components),
            "input_tensors": sum(len(inputs) for _, inputs, _ in components),
            "full_tensor_calls": sum(entry[-1] for _, inputs, _ in components for entry in inputs),
        }
        receipt = {
            "policy_version": version,
            "wire_metadata": wire,
            "collective_plan": components,
            "planned_counts": counts,
            "trainers": [
                {"rank": row.rank, "host": row.host, "device": row.device, "digest": row.digest} for row in rows
            ],
            "channels": [asdict(plan) for plan in plans],
        }
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(receipt, handle, separators=(",", ":"))
            handle.write("\n")
        temporary.replace(path)
    except Exception:
        # Diagnostic failures cannot let rank zero skip the next collective.
        logger.warning("Unable to write weight transfer plan evidence at %s", path, exc_info=True)
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                logger.warning("Unable to remove temporary weight transfer plan evidence %s", temporary)


def transfer_plan_payload(metadata, collective_plan) -> str:
    """Canonical ordered sender metadata for preflight and independent readback."""
    wire = [(m.name, str(m.dtype), tuple(m.shape), m.owners) for m in metadata]
    return json.dumps((wire, collective_plan), separators=(",", ":"))


def preflight_channels(
    source: Any,
    *,
    rank: int,
    replicas: tuple[str, ...],
    base_port: int,
    workers: int,
    build_error: Exception | None = None,
    evidence_path: Path | None = None,
    policy_version: int = 0,
) -> tuple[ChannelPlan, ...]:
    """Compare bounded summaries of the ordered HF stream and input collectives."""
    size = dist.get_world_size() if dist.is_initialized() else 1
    error = None
    digest = ""
    try:
        if build_error is not None:
            raise build_error
        if rank != (dist.get_rank() if dist.is_initialized() else 0):
            raise ValueError("Trainer rank differs from the process group global rank")
        if not replicas or len(set(replicas)) != len(replicas):
            raise ValueError("Expected distinct inference replica URLs")
        if workers < 1 or not 1 <= base_port <= 65536 - len(replicas):
            raise ValueError("Invalid inference worker count or rendezvous port range")
        metadata = source.metadata
        if not metadata or len(set(m.name for m in metadata)) != len(metadata):
            raise ValueError("Expected nonempty, distinct transfer tensor names")
        for m in metadata:
            if m.owners is not None and (not m.owners or m.owners[0] != 0 or any(not 0 <= r < size for r in m.owners)):
                raise ValueError(f"Unsupported owners for {m.name}: {m.owners}")
        payload = transfer_plan_payload(metadata, source.collective_plan)
        digest = hashlib.sha256(payload.encode()).hexdigest()
    except Exception as exc:
        # Peers must still leave the same collective if a local adapter fails.
        error = f"{type(exc).__name__}: {exc}"[:1024]

    device = f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu"
    rows = _gather(_Agreement(rank, socket.gethostname(), device, replicas, base_port, workers, digest, error))
    for index, row in enumerate(rows):
        if row.error:
            raise ValueError(f"Weight preflight failed on global rank {index}: {row.error}")
        if row.rank != index:
            raise ValueError(f"Unexpected trainer global rank {row.rank} at index {index}")
        if (row.replicas, row.base_port, row.workers, row.digest) != (replicas, base_port, workers, digest):
            raise ValueError(f"Trainer weight plans disagree: {rows}")
    # The supported source restricts every first owner to zero. vLLM adds
    # global rank zero to the set of distinct first owners for control RPCs.
    trainers = tuple(sorted({0, *(m.owners[0] for m in metadata if m.owners)}))
    plans = tuple(ChannelPlan(url, base_port + i, workers, trainers) for i, url in enumerate(replicas))
    logger.info("Dense weight preflight trainers=%s channels=%s", rows, plans)
    if rank == 0 and evidence_path is not None:
        _write_plan(evidence_path, payload, rows, plans, policy_version)
    return plans


@contextmanager
def channel_agreement(stage: str):
    """Propagate local initialization and receiver errors to non-senders too."""
    if not dist.is_initialized() or dist.get_world_size() == 1:
        yield
        return
    error = None
    try:
        yield
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"[:1024]
    for rank, detail in enumerate(_gather(error)):
        if detail:
            raise RuntimeError(f"Weight {stage} failed on global rank {rank}: {detail}")
