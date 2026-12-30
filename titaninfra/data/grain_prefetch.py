"""Single-update, bounded CPU lookahead for Grain training batches."""

import json
import logging
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from functools import partial
from time import perf_counter

import torch

from titaninfra.data.budget import TOKEN_BYTES
from titaninfra.data.elastic_plan import StepPlan
from titaninfra.data.grain_documents import image_family
from titaninfra.data.grain_loader import GrainLoader, Update, _batch_id, _update_fields
from titaninfra.data.grain_packing import RowRef, digest
from titaninfra.data.grain_trim import trim_microbatch_groups
from titaninfra.data.grain_workers import Group, run_local

_GRID_BYTES = 3 * 8  # One int64 (time, height, width) triple per image.


def _wave_bytes(loader: GrainLoader) -> tuple[int, int, int]:
    """Device tokens, CPU batch fields and optional mRoPE storage for one wave."""
    slots = loader.m * loader.size
    sidecars = int(loader.cfg.num_mtp_layers > 0) + (4 if loader.cfg.stream_loss_ids else 0)
    # The CPU keeps input, positions, labels, padding, optional weights and two counts.
    fields = slots * (3 * 8 + 1 + 4 * int(loader.weighted) + sidecars) + 2 * 8
    return slots * (TOKEN_BYTES + sidecars), fields, slots * 3 * 8 if loader.visual[2] else 0


def _report_secondary(primary, error):
    if hasattr(primary, "add_note"):
        primary.add_note(f"Grain cleanup failed: {error!r}")
    else:
        logging.getLogger(__name__).exception("Grain cleanup failed")


@dataclass(frozen=True)
class PreparedStep:
    """Own this update's batches and immutable journal inputs. Only rank zero records refs."""

    update: Update
    full: tuple
    trimmed: tuple
    tensor_bytes: int
    produce_seconds: float
    ready_at: float
    plan: StepPlan
    refs: tuple[RowRef, ...]
    record_placement: tuple[tuple[tuple[int, ...], ...], ...] | None = None


class GrainStepPipeline:
    """Own a private producer. Only a successful consumer commit publishes its cursor.

    All ranks call acquire, commit, restore and normal close in order.
    Use the pipeline itself as a context manager for rank-local cleanup.
    The producer has its own Gloo group. Draining an abandoned update lets
    peers finish the same collectives even when a worker has not started locally.

    With alignment=None the consumer uses full and trimmed stays empty.
    Use the consumer group and committed state here. The private loader
    can already be materializing the next update.

    max_batch_bytes bounds one local update. Async callers reserve two
    such slots in the host budget and release each step after commit.
    """

    @staticmethod
    def host_batch_limit(loader: GrainLoader) -> int:
        """Bound all steps allowed by the device guard without assuming a fixed GAS."""
        device, fields, rope = _wave_bytes(loader)
        # Even one grid triple per patch adds at most 24 bytes per 14x14 RGB
        # float patch. The token-side expansion is larger for every layout.
        return loader.cfg.device_memory_budget * (fields + rope) // device

    @staticmethod
    def supports(loader: GrainLoader, alignment: int | None) -> bool:
        cfg = loader.cfg
        # Only the detached draft's document mask has a verified replay
        # contract. Ordinary image training needs no draft mask.
        draft = (
            loader.mm and cfg.num_mtp_layers == 1 and loader.weighted and alignment is None
            and cfg.spatial_merge_size == 1 and not loader.visual[2]
            and all(
                s.data_type == "messages" and s.resolution_policy is not None
                and s.pack_strategy.value == "full_sample" and image_family(s) == "inkling2_loop"
                for s in cfg.streams
            )
        )
        return not (
            loader.closed
            or loader.poison
            or loader.info is not None
            or loader.pending is not None
            or (cfg.num_mtp_layers and not draft)
            or (loader.mm and (alignment is not None or not any(s.resolution_policy for s in cfg.streams)))
            or loader.cp_group is not None
            or loader.delivery is not None
            or loader.causal_rows
            or cfg.validation
            or cfg.calibration
            or cfg.pp != 1
            or cfg.varlen
            or cfg.preload_v2
            or cfg.packed_trace is not None
            or any(s.data_type not in ("text", "messages") for s in cfg.streams)
            or (cfg.block_metrics is not None and cfg.block_metrics.enabled)
            or (alignment is not None and (
                not loader.weighted or loader.m != 1 or cfg.spatial_merge_size != 1
                or any(s.data_type != "messages" for s in cfg.streams)
            ))
        )

    def __init__(self, loader: GrainLoader, *, prefetch: bool, max_batch_bytes: int, alignment: int | None):
        def validate():
            if not self.supports(loader, alignment):
                raise ValueError(
                    "Grain lookahead requires idle flat DP training with untrimmed image batches. "
                    "Trimming requires an idle flat weighted message loader with one row per microbatch."
                )
            if (
                type(prefetch) is not bool
                or type(max_batch_bytes) is not int
                or max_batch_bytes <= 0
                or (alignment is not None and (type(alignment) is not int or alignment < 1))
            ):
                raise ValueError("invalid prefetch limits")
            return (
                prefetch, max_batch_bytes, alignment, loader.index, loader.main_steps,
                loader.visual, loader.weighted, loader.cfg.num_mtp_layers, loader.mm,
                loader.record_batch_size, loader.balanced_records,
            )

        self._media, self._record_batch_size, self._balanced_records = loader.group.agree(validate)[-3:]
        self._control = Group()
        if loader.group.size > 1:
            self._control.control = loader.group.control
            self._control.host_only = True
            loader.group.control = loader.group.host_group(range(loader.group.size))
        self._loader = loader
        self.cfg, self.remote = loader.cfg, loader.remote
        self.dp_rank, self.dp_size = loader.dp_rank, loader.dp_size
        self.m, self.size, self.weighted, self.mm = loader.m, loader.size, loader.weighted, loader.mm
        self.drawn = self._generation = 0
        self._alignment = alignment
        self._budget = max_batch_bytes
        self._pool = (
            ThreadPoolExecutor(1, thread_name_prefix="grain-step", initializer=loader.bind_prefetch_thread)
            if prefetch else None
        )
        self._gate = self._future = self._active = None
        self._closed = False
        self._committed = loader.state_dict()["data_plan"]
        self._index = loader.index
        self.peak_entries = self.peak_bytes = 0
        self.peak_resident_bytes = self._current_bytes = 0
        self.ready_wait_seconds = 0.0
        self.producer_gate_count = self.producer_gate_wait_count = 0
        self.producer_gate_wait_seconds = 0.0

    @property
    def group(self) -> Group:
        """Consumer collectives must stay separate from the speculative producer."""
        return self._control

    @property
    def index(self) -> int:
        """Number of updates acknowledged by the consumer."""
        return self._index

    @property
    def main_steps(self):
        return self._loader.main_steps

    @property
    def target(self):
        return self._loader.target

    @property
    def record_batch_size(self) -> int | None:
        """Use the producer's ordering rule when checking the admitted DP grid."""
        return self._record_batch_size

    @property
    def balanced_records(self) -> bool:
        return self._balanced_records

    @property
    def supports_record_layout(self) -> bool:
        """Only compact pairs whose isolation was bound before producer startup."""
        return self._balanced_records

    @property
    def record_placement(self):
        """Only the active step owns the mapping. The producer may already be ahead."""
        return self._active[0].record_placement if self._active is not None else None

    @property
    def auto(self):
        return self._loader.auto

    @property
    def worker_stats(self):
        return self._loader.worker_stats

    @property
    def mix_unit(self):
        return self._loader.mix_unit

    @property
    def planner(self):
        # Exposure uses the planner's stream definitions alongside the
        # consumer's committed snapshot. Step references live on PreparedStep.
        return self._loader.planner

    @property
    def info(self):
        return self._active[0].update if self._active is not None else None

    @property
    def pending(self):
        return self._active[0].plan if self._active is not None else None

    @property
    def batches(self):
        return self._active[0].full if self._active is not None else ()

    @property
    def prepared_refs(self):
        return self._active[0].refs if self._active is not None else ()

    @property
    def terminal_audit(self):
        return json.loads(self._committed)["terminal"]

    @property
    def committed_input_tokens(self):
        return sum(v[0] for v in json.loads(self._committed)["planner"]["trained"].values())

    def committed_stream_epochs(self):
        return self._loader._stream_epochs(json.loads(self._committed)["occurrences"])

    def prepare_step(self) -> Update | None:
        """Checkpoint peek and the next training draw share one acquired update."""
        if self._active is None:
            self.acquire()
        return self.info

    def __iter__(self):
        return self._iterate(self._generation)

    def _iterate(self, generation):
        def stale():
            raise ValueError("stale iterator")

        while True:
            if generation != self._generation:
                # Join the same control vote as a peer entering acquire or
                # draw. A local raise here would strand that peer.
                self._action("draw", stale)
            if self.prepare_step() is None:
                return

            def check():
                if self.drawn >= len(self.batches):
                    raise ValueError("commit required")
                if _batch_id(self.batches[self.drawn]) != self._active[1][0][self.drawn]:
                    raise ValueError("prepared batch drift")

            self._action(("draw", self.drawn), check)
            self.drawn += 1
            yield self.batches[self.drawn - 1]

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

    def _reserve(self, gas, occupied_patches, visual_patches, *, background):
        # Trimming uses views of all full-width rows. Each token owns three
        # int64 fields, one bool and optional float32 weights and int32 stream
        # IDs. Each microbatch owns two int64 counts. Read scratch is separate.
        loader = self._loader
        _, fields, self._rope_bytes = _wave_bytes(loader)
        # A packed row carries its patch count before materialization. Each
        # grid has at least one patch. Reserve the worst case before decode
        # and account for the actual grid after ordered collation.
        if not self._media and (occupied_patches or visual_patches):
            raise ValueError("unexpected visual patches in flat Grain lookahead")
        self._patches = visual_patches
        self._pixel_bytes = occupied_patches
        self._reserved = gas * fields + occupied_patches + visual_patches * _GRID_BYTES
        # One image activates three int64 positions for the entire wave.
        # The planner gives a step total. Image-free waves release their
        # portion after collation.
        self._reserved += min(gas, visual_patches) * self._rope_bytes
        if self._reserved > self._budget:
            raise ValueError("CPU update exceeds prefetch tensor budget")
        # Count accepted reservations even if local materialization or a peer later fails.
        if background:
            self.peak_bytes = max(self.peak_bytes, self._reserved)
        current = self._current_bytes if background else 0
        self.peak_resident_bytes = max(self.peak_resident_bytes, current + self._reserved)

    def _media_bytes(self, full):
        """Reconcile the local reservation with sealed CPU tensors, including image-free waves."""
        patches = images = pixel_bytes = rope_bytes = 0
        for batch in full:
            kw = batch.model_kwargs
            if self.cfg.num_mtp_layers:
                mask = kw["loss_kwargs"].get("mtp_target_mask")
                if (
                    not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool
                    or mask.shape != batch.labels.shape or mask.untyped_storage().nbytes() != mask.numel()
                    or (mask & batch.padding_mask).any()
                ):
                    raise ValueError("invalid Grain draft target mask")
            pixels, grid = kw.get("pixel_values"), kw.get("grid_thw")
            rope = kw.get("mrope_positions")
            if self._rope_bytes and pixels is not None:
                if (
                    not isinstance(rope, torch.Tensor) or rope.dtype != torch.long
                    or rope.shape != (batch.labels.numel(), 3)
                    or rope.untyped_storage().nbytes() != self._rope_bytes
                ):
                    raise ValueError("invalid Grain visual positions")
                rope_bytes += self._rope_bytes
            elif rope is not None:
                raise ValueError("unexpected Grain visual positions")
            if pixels is None and grid is None:
                continue
            if (
                pixels is None or grid is None or pixels.dtype not in (torch.float32, torch.uint8)
                or grid.dtype != torch.long
                or pixels.untyped_storage().nbytes() != pixels.numel() * pixels.element_size()
                or grid.ndim != 2 or grid.shape[1] != 3 or not 0 < len(grid) <= len(pixels)
                or grid.untyped_storage().nbytes() != len(grid) * _GRID_BYTES
            ):
                raise ValueError("invalid Grain visual tensors")
            patches += len(pixels)
            images += len(grid)
            pixel_bytes += pixels.untyped_storage().nbytes()
        # Packed uint8 patches can include two temporal copies. Compare
        # physical storage with the shared upper bound before releasing slack.
        if patches != self._patches or pixel_bytes > self._pixel_bytes:
            raise ValueError("Grain visual tensor budget drift")
        unused = (patches - images) * _GRID_BYTES + self._pixel_bytes - pixel_bytes
        return self._reserved - unused - min(len(full), patches) * self._rope_bytes + rope_bytes

    def _produce(self, background=False):
        begin = perf_counter()
        loader = self._loader
        update = loader.prepare_step(reserve_batch=partial(self._reserve, background=background))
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

        if self._alignment is not None:
            run_local(loader.group, trim)
        # A rank-local validation failure must reach every producer before
        # any of them advances its private cursor.
        tensor_bytes = run_local(loader.group, self._media_bytes, full) if self._media else self._reserved
        seals = tuple(loader.seals), tuple(trimmed_seals), loader._prepared
        # The private commit clears these immutable references. Journal the
        # consumer's own update even when the producer is already a step ahead.
        plan = loader.pending
        placement = loader.record_placement
        refs = loader.planner.refs if loader.group.rank == 0 else ()
        loader.commit(update.step)
        ready = perf_counter()
        step = PreparedStep(update, full, tuple(trimmed), tensor_bytes, ready - begin, ready, plan, refs, placement)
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
            self._current_bytes = step.tensor_bytes
            self._gate.set_result(perf_counter())
            self._gate = None
        return step

    def _matches_prepared_ledger(self) -> bool:
        """Check the active draw's stream counts and placement against its own seal."""
        if self._active is None:
            return False
        active, (_, _, seal), _ = self._active
        return active.update.step == self._index and digest(
            _update_fields(active.update, active.plan, active.record_placement)
        ) == seal

    def commit(self, step: PreparedStep | int):
        def check():
            if self._active is None:
                raise ValueError("stale or missing CPU update")
            active = self._active[0]
            if type(step) is int:
                if self.drawn != active.update.gas or step != self._index:
                    raise ValueError("invalid commit")
            elif step is not active:
                raise ValueError("stale or missing CPU update")
            full, trimmed, _ = self._active[1]
            if not self._matches_prepared_ledger():
                raise ValueError("consumer update drift")
            if tuple(map(_batch_id, active.full)) != full or tuple(map(_batch_id, active.trimmed)) != trimmed:
                raise ValueError("consumer batch drift")

        self._action("commit", check)
        self._committed = self._active[2]
        self._index += 1
        self.drawn = 0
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
            self._generation += 1
            self.drawn = 0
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

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        # A peer may be unwinding a model failure even on a clean local
        # exit. ExitStack.close() also passes a null exception triple.
        if not self._closed:
            self._shutdown()

    def close(self):
        """Check normal close across ranks and drain locally on failure."""
        if not self._closed:
            # Trainer.close runs before the output stack unwinds. After a
            # model failure peers can still be in forward/backward and
            # cannot join another consumer collective.
            if sys.exc_info()[1] is None:
                self._action("close")
            self._shutdown()
