"""Single-update, bounded CPU lookahead for flat Grain message batches."""

import logging
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict, dataclass
from time import perf_counter

from titaninfra.data.grain_loader import GrainLoader, Update, _batch_id
from titaninfra.data.grain_packing import digest
from titaninfra.data.grain_trim import trim_microbatch_groups
from titaninfra.data.grain_workers import Group, run_local


def _report_secondary(primary, error):
    if hasattr(primary, "add_note"):
        primary.add_note(f"Grain cleanup failed: {error!r}")
    else:
        logging.getLogger(__name__).exception("Grain cleanup failed")


@dataclass(frozen=True)
class PreparedStep:
    update: Update
    full: tuple
    trimmed: tuple
    tensor_bytes: int
    produce_seconds: float
    ready_at: float


class GrainStepPipeline:
    """Own a private producer. Only a successful consumer commit publishes its cursor.

    All ranks call acquire, commit, restore and close in order. The producer
    has its own Gloo group. Draining an abandoned update lets peers finish
    the same collectives even when a worker has not started locally.
    """

    def __init__(self, loader: GrainLoader, *, prefetch: bool, max_batch_bytes: int, alignment: int):
        def validate():
            cfg = loader.cfg
            if (
                loader.closed
                or loader.info is not None
                or loader.mm
                or not loader.weighted
                or loader.m != 1
                or loader.cp_group is not None
                or loader.causal_rows
                or cfg.validation
                or cfg.calibration
                or cfg.pp != 1
                or cfg.spatial_merge_size != 1
                or any(s.data_type != "messages" for s in cfg.streams)
                or (cfg.block_metrics is not None and cfg.block_metrics.enabled)
            ):
                raise ValueError("requires an idle flat weighted message loader")
            if (
                type(prefetch) is not bool
                or type(max_batch_bytes) is not int
                or max_batch_bytes <= 0
                or type(alignment) is not int
                or alignment < 1
            ):
                raise ValueError("invalid prefetch limits")
            return prefetch, max_batch_bytes, alignment, loader.index, loader.main_steps

        loader.group.agree(validate)
        self._control = Group()
        if loader.group.size > 1:
            self._control.control = loader.group.control
            self._control.host_only = True
            loader.group.control = loader.group.host_group(range(loader.group.size))
        self._loader = loader
        self._alignment = alignment
        self._budget = max_batch_bytes
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="grain-step") if prefetch else None
        self._gate = self._future = self._active = None
        self._closed = False
        self._committed = loader.state_dict()["data_plan"]
        self._index = loader.index
        self.peak_entries = self.peak_bytes = 0
        self.ready_wait_seconds = 0.0
        self.producer_gate_count = self.producer_gate_wait_count = 0
        self.producer_gate_wait_seconds = 0.0

    def _produce_after_gate(self, gate: Future):
        # The only producer admission wait is between starting this task
        # and opening its gate. A full slot prevents another submission.
        # Exclude executor scheduling, wake-up latency and ready residence.
        started = perf_counter()
        opened = gate.result()
        if opened is None:
            return None
        self.producer_gate_count += 1
        if opened > started:
            self.producer_gate_wait_count += 1
            self.producer_gate_wait_seconds += opened - started
        return self._produce(True)

    def _reserve(self, gas, *, background):
        # Full-width storage survives trimming via views. Per token there
        # are three int64 fields, one bool and one float32. Each wave owns
        # two int64 counts. Raw reads and decode scratch have separate limits.
        self._reserved = gas * (self._loader.size * (3 * 8 + 1 + 4) + 2 * 8)
        if self._reserved > self._budget:
            raise ValueError("CPU update exceeds prefetch tensor budget")
        # Count accepted reservations even if local materialization or a peer later fails.
        if background:
            self.peak_bytes = max(self.peak_bytes, self._reserved)

    def _produce(self, background=False):
        begin = perf_counter()
        loader = self._loader
        update = loader.prepare_step(reserve_batch=lambda gas: self._reserve(gas, background=background))
        if update is None:
            raise ValueError("input ended before the scheduled horizon")
        # A suspended draw retains its final full-width wave. Keep the
        # iterator local so the consumer can release the whole update at commit.
        with closing(iter(loader)) as batches:
            full = tuple(next(batches) for _ in range(update.gas))
        trimmed, trimmed_seals = [], []

        def trim():
            groups, _ = trim_microbatch_groups(
                [[b] for b in full], loader=loader, update=update, alignment=self._alignment
            )
            trimmed.extend(b for (b,) in groups)
            trimmed_seals.extend(map(_batch_id, trimmed))

        run_local(loader.group, trim)
        seals = tuple(loader.seals), tuple(trimmed_seals), digest(asdict(update))
        loader.commit(update.step)
        ready = perf_counter()
        step = PreparedStep(update, full, tuple(trimmed), self._reserved, ready - begin, ready)
        return step, seals, loader.state_dict()["data_plan"]

    def _action(self, name, check=None):
        if self._closed:
            raise ValueError("closed input pipeline")

        def validate():
            if check is not None:
                check()
            return name, self._index, self._active is not None

        try:
            self._control.agree(validate)
        except BaseException:
            self._shutdown()
            raise

    def acquire(self):
        # Submit inside the existing control agreement. A single rejected
        # submission must stop peers before any producer collective starts.
        def schedule():
            nonlocal queued
            if self._pool is not None and self._active is None and self._index + 1 < self._loader.main_steps:
                self._gate = gate = Future()
                queued = self._pool.submit(self._produce_after_gate, gate)

        queued = None
        self._action("acquire", schedule)
        if self._active is not None:
            raise ValueError("commit required")
        if self._index == self._loader.main_steps:
            return None
        try:
            if self._future is None:
                result = self._produce()
            else:
                requested = perf_counter()
                result = self._take_future()
                self.ready_wait_seconds += max(0, requested - result[0].ready_at)
        except BaseException:
            self._shutdown()
            raise
        step, _, _ = self._active = result
        if queued is not None:
            self.peak_entries = 1
            self._future = queued
            self._gate.set_result(perf_counter())
            self._gate = None
        return step

    def commit(self, step: PreparedStep):
        def check():
            if self._active is None or step is not self._active[0] or step.update.step != self._index:
                raise ValueError("stale or missing CPU update")
            # The private commit precedes delivery. Update.per_stream remains
            # mutable, so validate the consumer's metadata as well as tensors.
            full, trimmed, update = self._active[1]
            if digest(asdict(step.update)) != update:
                raise ValueError("consumer update drift")
            if tuple(map(_batch_id, step.full)) != full or tuple(map(_batch_id, step.trimmed)) != trimmed:
                raise ValueError("consumer batch drift")

        self._action("commit", check)
        self._committed = self._active[2]
        self._index += 1
        self._active = None

    def state_dict(self):
        return {"data_plan": self._committed}

    def _take_future(self):
        future, self._future = self._future, None
        return future.result()

    def load_state_dict(self, state):
        self._action("restore")
        try:
            if self._future is not None:
                self._take_future()
            self._active = None
            self._loader.load_state_dict(state)
        except BaseException:
            self._shutdown()
            raise
        self._committed = self._loader.state_dict()["data_plan"]
        self._index = self._loader.index

    def _shutdown(self):
        self._closed = True
        if self._gate is not None:
            self._gate.set_result(None)
            self._gate = None
        # closing(pipe) calls close even while a consumer exception is
        # unwinding. Report secondary failures without masking that error.
        primary = error = sys.exc_info()[1]
        cleanup = []
        if self._pool is not None:
            cleanup.append(self._pool.shutdown)
        if self._future is not None:
            cleanup.append(self._future.result)
        cleanup.append(self._loader.close)
        self._active = self._future = None
        for release in cleanup:
            try:
                release()
            except BaseException as exc:
                if error is None:
                    error = exc
                elif error is not exc:
                    _report_secondary(error, exc)
        if primary is None and error is not None:
            raise error

    def close(self):
        if not self._closed:
            primary = sys.exc_info()[1]
            try:
                self._action("close")
            except BaseException as exc:
                if primary is None:
                    raise
                _report_secondary(primary, exc)
                return
            self._shutdown()
