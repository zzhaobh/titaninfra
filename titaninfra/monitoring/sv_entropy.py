"""
SVEntropyPlugin — Singular value entropy monitoring for Muon-trained weights.

Periodically samples 2D weight matrices managed by Muon and computes their
singular value entropy on CPU. Reports to WandB as sv_entropy/* metrics.

Entropy H(σ) = -Σ p_i log(p_i) / log(min(m,n)) where p_i = σ_i / Σσ_j.
- H ≈ 1.0: singular values are uniform (near-orthogonal, Muon's goal)
- H ≈ 0.0: rank-1 collapse (training instability signal)

Design constraints:
- CPU-only: .detach().cpu() then torch.linalg.svdvals (no GPU compute)
- Low-frequency: every sv_entropy_interval steps (default 100)
- Capped: at most sv_entropy_max_layers sampled per collection

Reference: Su Jianlin blog (kexue.fm/archives/10592).
"""

import hashlib
import logging
import math
import re
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass, replace
from queue import Empty, Queue
from threading import Thread

import torch
import torch.distributed as dist
import torch.nn as nn

logger = logging.getLogger(__name__)

_MUON_EXCLUDE_PATTERNS = ("tok_embeddings", "embed_tokens", "output", "lm_head", "gate")


def _compute_sv_entropy(weight_cpu: torch.Tensor) -> float:
    """Compute normalized singular value entropy on a CPU tensor."""
    sv = torch.linalg.svdvals(weight_cpu.float())
    sv = sv[sv > 1e-12]
    if len(sv) == 0:
        return 0.0

    p = sv / sv.sum()
    log_p = torch.log(p)
    entropy = -(p * log_p).sum().item()

    m, n = weight_cpu.shape
    max_entropy = math.log(min(m, n))
    if max_entropy < 1e-12:
        return 0.0

    return entropy / max_entropy


@dataclass(frozen=True)
class SVEntropyResult:
    attempt: int
    step: int
    scalars: dict[str, float]
    lag: int = 0
    error: str | None = None


def _evaluate(attempt, step, matrices, result):
    try:
        scalars = {}
        for kind, group in matrices:
            scalars.update(SVEntropyPlugin._collect_group(group, kind))
        output = SVEntropyResult(attempt, step, scalars)
    except Exception as exc:
        # A traceback would retain all of the snapshot tensors.
        output = SVEntropyResult(attempt, step, {}, error=f"{type(exc).__name__}: {exc}")
    matrices.clear()
    result.set_result(output)


def _consume(jobs):
    # Never hand the worker a trainer, live parameter, or distributed tensor.
    while True:
        job = jobs.get()
        if job is None:
            return
        _evaluate(*job)
        del job


def _world_sharded(param: nn.Parameter, world: int) -> bool:
    """Prove one gather covers WORLD. Replicas and partial/subgroup meshes stay independent."""
    from torch.distributed.tensor import DTensor, Shard

    if not isinstance(param, DTensor):
        return False
    mesh = param.device_mesh
    if mesh.size() != world:
        return False
    # FSDP can retain singleton DP/TP axes in the metadata of a full-world shard.
    for axis, placement in enumerate(param.placements):
        if mesh.size(axis) == world and type(placement) is Shard:
            continue
        if mesh.size(axis) != 1 or not placement.is_replicate():
            return False
    return mesh.mesh.reshape(-1).tolist() == list(range(world))


class SVEntropyPlugin:
    """MetricsPlugin for singular value entropy monitoring.

    Implements the collect(step, trainer) -> dict protocol used by
    inject_metrics_plugins().
    """

    def __init__(
        self,
        model_parts: list[nn.Module],
        interval: int = 100,
        max_layers: int = 4,
        min_ndim_size: int = 4096,
        *,
        offset: int = 0,
        asynchronous: bool = False,
        max_pending: int = 1,
        max_snapshot_bytes: int = 256 << 20,
        on_busy: str = "skip",
    ):
        if interval < 1 or not 0 <= offset < interval or max_layers < 1:
            raise ValueError("Invalid SV entropy schedule")
        if max_pending < 1 or max_snapshot_bytes < 1 or on_busy != "skip":
            raise ValueError("Invalid SV entropy queue policy")
        candidates: list[tuple[str, nn.Parameter]] = []
        router_candidates: list[tuple[str, nn.Parameter]] = []
        for model in model_parts:
            for name, param in model.named_parameters():
                if not param.requires_grad:
                    continue
                if param.ndim != 2 or param.numel() < min_ndim_size:
                    continue
                # Track router/gate matrices separately because their orthogonality
                # can provide an early expert-imbalance signal.
                if "gate" in name:
                    router_candidates.append((name, param))
                    continue
                if any(pat in name for pat in _MUON_EXCLUDE_PATTERNS):
                    continue
                candidates.append((name, param))

        self._params = self._subsample(candidates, max_layers)
        self._router_params = self._subsample(router_candidates, max_layers)

        self._interval = interval
        self._offset = offset
        self._asynchronous = asynchronous
        self._max_pending = max_pending
        self._max_bytes = max_snapshot_bytes
        self._groups = (("layer", self._params), ("router_layer", self._router_params))
        tensors = [
            (
                kind,
                n,
                tuple(p.shape),
                str(p.dtype),
                str(getattr(p, "placements", ())),
                getattr(getattr(p, "device_mesh", None), "shape", ()),
                p.numel() * p.element_size(),
            )
            for kind, group in self._groups
            for n, p in group
        ]
        self._snapshot_bytes = sum(row[-1] for row in tensors)
        self._signature = int.from_bytes(hashlib.blake2b(repr(tensors).encode(), digest_size=7).digest(), "big")
        self._consumer = None
        self._gather_only = False
        self._pending = deque()
        self._worker = None
        self._jobs = Queue(maxsize=max_pending + 1) if asynchronous else None
        self._closed = False
        self._stats = dict(
            submitted=0,
            gather_only=0,
            completed=0,
            failed=0,
            skipped_busy=0,
            skipped_bytes=0,
            skipped_save=0,
            timed_out=0,
            peak_snapshot_bytes=0,
        )

        if self._params:
            names = [n for n, _ in self._params]
            logger.info(f"SVEntropyPlugin: monitoring {len(self._params)} layers: {names}")
        if self._router_params:
            rnames = [n for n, _ in self._router_params]
            logger.info(f"SVEntropyPlugin: monitoring {len(self._router_params)} router layers: {rnames}")

    @staticmethod
    def _subsample(candidates: list[tuple[str, nn.Parameter]], max_layers: int) -> list[tuple[str, nn.Parameter]]:
        """Evenly subsample at most ``max_layers`` entries from candidates."""
        if len(candidates) > max_layers:
            step_size = len(candidates) / max_layers
            indices = [int(i * step_size) for i in range(max_layers)]
            return [candidates[i] for i in indices]
        return candidates

    @property
    def stats(self) -> dict[str, int]:
        return {**self._stats, "pending": len(self._pending)}

    def due(self, step: int) -> bool:
        return step > 0 and step % self._interval == self._offset

    def bind_consumer(self, has_output: bool) -> None:
        """Opt in only if the entire sample, including every gate, is globally shared."""
        self._consumer = None
        if type(has_output) is bool and dist.is_initialized() and dist.get_world_size() > 1 and self._snapshot_bytes:
            world = dist.get_world_size()
            if all(_world_sharded(p, world) for _, group in self._groups for _, p in group):
                self._consumer = has_output

    def _admit(self, attempt: int, step: int, saving: bool) -> bool:
        # One training-thread producer owns reservations until poll consumes the result.
        size = (len(self._pending) + 1) * self._snapshot_bytes
        reason = 3 if saving else 2 if len(self._pending) >= self._max_pending else 1 if size > self._max_bytes else 0
        self._gather_only = False
        if dist.is_initialized() and dist.get_world_size() > 1:
            # All ranks call sample, including those with no local candidates. Check
            # order and source before the first DTensor gather, even on a busy rank.
            device = torch.device("cuda", torch.cuda.current_device()) if dist.get_backend() == "nccl" else "cpu"
            sig = self._signature
            # Fold eligibility and the extrema of all writer ranks into the same
            # MAX vote. Missing, ambiguous or unbound writers retain local results.
            writer = dist.get_rank() if self._consumer is True else -1
            inverse = -writer if writer >= 0 else -dist.get_world_size()
            vote = torch.tensor(
                [sig, -sig, attempt, -attempt, step, -step, reason, int(self._consumer is None), writer, inverse],
                device=device,
                dtype=torch.int64,
            )
            dist.all_reduce(vote, op=dist.ReduceOp.MAX)
            high, low, a, b, u, v, reason, unbound, last, neg_first = vote.tolist()
            self._gather_only = not unbound and last >= 0 and last == -neg_first and self._consumer is False
            if high != -low or a != -b or u != -v:
                raise RuntimeError("SV entropy requires identical ordered samples, attempt and update on all ranks")
        if reason:
            self._stats[("", "skipped_bytes", "skipped_busy", "skipped_save")[reason]] += 1
            return False
        return bool(self._snapshot_bytes)

    def sample(self, step: int, *, attempt: int, saving: bool = False) -> bool:
        """After a successful update, reserve before copying. Poll on the same thread."""
        if self._closed:
            raise RuntimeError("SV entropy sampler is closed")
        if not self.due(step) or not self._admit(attempt, step, saving):
            return False
        if self._gather_only:
            # Preserve collective order and lifetime on the training stream, but
            # avoid host copies, queue reservations and SVD on non-writer ranks.
            for _, group in self._groups:
                for _, param in group:
                    param.detach().full_tensor()
            self._stats["gather_only"] += 1
            return True
        result = Future()
        self._pending.append((attempt, step, result))
        self._stats["submitted"] += 1
        self._stats["peak_snapshot_bytes"] = max(
            self._stats["peak_snapshot_bytes"], len(self._pending) * self._snapshot_bytes
        )
        try:
            matrices = [
                (kind, [(name, _materialize_full_cpu(p, copy=True)) for name, p in group])
                for kind, group in self._groups
            ]
            if self._asynchronous:
                if self._worker is None:
                    worker = Thread(target=_consume, args=(self._jobs,), name="sv-entropy", daemon=True)
                    worker.start()
                    self._worker = worker
                self._jobs.put_nowait((attempt, step, matrices, result))
            else:
                _evaluate(attempt, step, matrices, result)
        except Exception as exc:
            result.set_result(SVEntropyResult(attempt, step, {}, error=f"{type(exc).__name__}: {exc}"))
            # A collective failure cannot safely be handled as a local optional skip.
            if dist.is_initialized() and dist.get_world_size() > 1:
                raise
        return True

    def poll(self, step: int) -> list[SVEntropyResult]:
        ready = []
        while self._pending and self._pending[0][2].done():
            _, source, future = self._pending.popleft()
            result = future.result()
            self._stats["failed" if result.error else "completed"] += 1
            ready.append(replace(result, lag=step - source))
        return ready

    def close(self, step: int, *, timeout_seconds: float = 5.0) -> list[SVEntropyResult]:
        """Bound shutdown. A running CPU SVD cannot be interrupted, so account for it once."""
        if self._closed:
            return []
        self._closed = True
        if self._worker is not None:
            self._jobs.put_nowait(None)
            self._worker.join(timeout_seconds)
            if self._worker.is_alive():
                # Drop queued snapshots immediately and leave only a stop signal.
                try:
                    while True:
                        self._jobs.get_nowait()
                except Empty:
                    self._jobs.put_nowait(None)
        results = self.poll(step)
        while self._pending:
            attempt, source, _ = self._pending.popleft()
            self._stats["timed_out"] += 1
            results.append(SVEntropyResult(attempt, source, {}, lag=step - source, error="SV entropy close timed out"))
        return results

    def collect(self, step: int, trainer) -> dict:
        """Legacy scalar callback, intentionally synchronous and independent of sample()."""
        if step % self._interval != self._offset:
            return {}
        entropies = {}
        for kind, group in self._groups:
            matrices = ((name, _materialize_full_cpu(p)) for name, p in group)
            if group:
                entropies.update(self._collect_group(matrices, kind))
        return entropies

    @staticmethod
    def _collect_group(
        params,
        label_kind: str,
    ) -> dict:
        """Compute SV-entropy for one param group + its mean/min/max aggregates.

        ``label_kind`` distinguishes attention layers (``layer``) from router
        layers (``router_layer``) so the two never collide in WandB. Router
        aggregate keys are suffixed (``router_mean`` etc.) to keep the original
        ``sv_entropy/mean`` semantics for attention untouched.
        """
        if not params:
            return {}

        out = {}
        for i, (name, param) in enumerate(params):
            h = _compute_sv_entropy(param)
            # Use the real layer number from the parameter name rather than the
            # sampling index, which can point to a different transformer layer.
            m = re.search(r"\.?layers\.(\d+)\.", name)
            layer_label = m.group(1) if m else str(i)
            out[f"sv_entropy/{label_kind}_{layer_label}"] = h

        values = list(out.values())
        agg = "" if label_kind == "layer" else "router_"
        out[f"sv_entropy/{agg}mean"] = sum(values) / len(values)
        out[f"sv_entropy/{agg}min"] = min(values)
        out[f"sv_entropy/{agg}max"] = max(values)
        return out


def _materialize_full_cpu(param: torch.Tensor, *, copy: bool = False) -> torch.Tensor:
    """Move param to CPU as a full local tensor.

    In FSDP2 setups, ``param`` is a ``DTensor`` whose local shard contains
    only 1/N of the full weight. Naive ``.cpu()`` returns a CPU-side DTensor
    wrapper that ``torch.linalg.svdvals`` cannot dispatch on, raising
    ``"No backend type associated with device type cpu"``.

    For DTensor inputs, ``full_tensor()`` performs an all-gather across the
    sharding mesh to reconstruct the complete parameter, then ``.cpu()``
    transfers to host. Peak GPU transient is the full param size (bf16 ≈ 8MB
    for a 2048×2048 weight) — negligible vs. total model footprint, and
    released as soon as ``.cpu()`` returns.

    A queued CPU snapshot must own storage even when the source already lives
    on CPU. Device copies finish on the producer before the next update.
    """
    detached = param.detach()
    try:
        from torch.distributed.tensor import DTensor
    except ImportError:
        DTensor = None  # type: ignore[assignment]

    if DTensor is not None and isinstance(detached, DTensor):
        detached = detached.full_tensor()
    return detached.to(device="cpu", copy=True, memory_format=torch.contiguous_format) if copy else detached.cpu()
