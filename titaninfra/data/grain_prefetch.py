"""Single-update, bounded CPU lookahead for flat Grain message batches."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from time import perf_counter

from titaninfra.data.grain_loader import GrainLoader, Update, _batch_id
from titaninfra.data.grain_trim import trim_microbatch_groups
from titaninfra.data.grain_workers import Group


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
        self._future = self._active = None
        self._closed = False
        self._committed = loader.state_dict()["data_plan"]
        self._index = loader.index
        self._batches = iter(loader)
        self.peak_entries = self.peak_bytes = 0
        self.ready_wait_seconds = 0.0

    def _reserve(self, gas):
        # Full-width storage survives trimming via views. Per token there
        # are three int64 fields, one bool and one float32. Each wave owns
        # two int64 counts. Raw reads and decode scratch have separate limits.
        self._reserved = gas * (self._loader.size * (3 * 8 + 1 + 4) + 2 * 8)
        if self._reserved > self._budget:
            raise ValueError("CPU update exceeds prefetch tensor budget")

    def _produce(self, background=False):
        begin = perf_counter()
        loader = self._loader
        update = loader.prepare_step(reserve_batch=self._reserve)
        if update is None:
            raise ValueError("input ended before the scheduled horizon")
        if background:
            self.peak_bytes = max(self.peak_bytes, self._reserved)
        full = tuple(next(self._batches) for _ in range(update.gas))
        trimmed, trimmed_seals = [], []

        def trim():
            groups, _ = trim_microbatch_groups(
                [[b] for b in full], loader=loader, update=update, alignment=self._alignment
            )
            trimmed.extend(b for (b,) in groups)
            trimmed_seals.extend(map(_batch_id, trimmed))

        loader.group.collect(trim)
        seals = tuple(loader.seals), tuple(trimmed_seals)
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
        self._action("acquire")
        if self._active is not None:
            raise ValueError("commit required")
        if self._index == self._loader.main_steps:
            return None
        try:
            if self._future is None:
                result = self._produce()
            else:
                requested = perf_counter()
                result = self._future.result()
                self._future = None
                self.ready_wait_seconds += max(0, requested - result[0].ready_at)
        except BaseException:
            self._shutdown()
            raise
        step, _, _ = self._active = result
        if self._pool is not None and self._index + 1 < self._loader.main_steps:
            self.peak_entries = 1
            self._future = self._pool.submit(self._produce, True)
        return step

    def commit(self, step: PreparedStep):
        def check():
            if self._active is None or step is not self._active[0] or step.update.step != self._index:
                raise ValueError("stale or missing CPU update")
            if (tuple(map(_batch_id, step.full)), tuple(map(_batch_id, step.trimmed))) != self._active[1]:
                raise ValueError("consumer batch drift")

        self._action("commit", check)
        self._committed = self._active[2]
        self._index += 1
        self._active = None

    def state_dict(self):
        return {"data_plan": self._committed}

    def load_state_dict(self, state):
        self._action("restore")
        try:
            if self._future is not None:
                self._future.result()
                self._future = None
            self._active = None
            self._loader.load_state_dict(state)
        except BaseException:
            self._shutdown()
            raise
        self._committed = self._loader.state_dict()["data_plan"]
        self._index = self._loader.index
        self._batches = iter(self._loader)

    def _shutdown(self):
        self._closed = True
        if self._pool is not None:
            self._pool.shutdown(wait=True)
        self._active = self._future = None
        self._loader.close()

    def close(self):
        if not self._closed:
            self._action("close")
            self._shutdown()
