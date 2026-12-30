"""Bounded rank-local CPU work and ordered DP probe rendezvous."""

import inspect
import json
import logging
import multiprocessing
import os
import sys
import threading
import time
import weakref
from collections import Counter, OrderedDict, deque
from concurrent.futures import FIRST_COMPLETED, CancelledError, Future, ProcessPoolExecutor, wait
from dataclasses import dataclass, field, replace
from functools import partial
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING

import msgspec
import numpy as np
import pyarrow as pa
import torch
import torch.distributed as dist

from titaninfra.config.data import is_finite_record_stream, supports_prepack
from titaninfra.data.budget import (
    BYTES_PER_PIXEL,
    image_charge_from_patches,
    image_charge_from_tokens,
    resolve_pipe_budgets,
)
from titaninfra.data.cpu_affinity import (
    WORKER_PROCESS_BYTES,
    RankCpuBudget,
    RankCpuPlan,
    allocate_workers,
    bind_current_thread,
    bind_process_threads,
    is_multimodal_stream,
    slice_for_worker,
    split_worker_cpus,
)
from titaninfra.data.cpu_affinity import affinity as affinity
from titaninfra.data.cpu_affinity import partition as partition
from titaninfra.data.error_wire import pack_error
from titaninfra.data.grain_documents import (
    THINKING_2506,
    DocumentRejected,
    ImageTask,
    Occurrence,
    Outcome,
    SplitImageResult,
    SplitInterleavedImage,
    SplitInterleavedText,
    SplitTextResult,
    _business_id,
    _digest,
    _validate_projection,
    _validate_window_args,
    decode_image_task,
    image_dimensions,
    image_family,
    join_image_parts,
    message_image_sources,
    process_window,
    split_finish_window,
    split_image_parts,
    split_interleaved_finish,
    split_interleaved_text_row,
    split_text_row,
    unsupported_media_reason,
)
from titaninfra.data.grain_index import IndexSession
from titaninfra.data.grain_packing import Probe, Stream, digest, document_requests
from titaninfra.data.grain_preparation import requires_live_processing
from titaninfra.data.grain_sources import MAX_WINDOW, IndexedSource, RawRow
from titaninfra.data.multimodal.image_processor import estimate_image_tokens, uses_kimi_grid
from titaninfra.data.schema import InvalidSampleError

if TYPE_CHECKING:
    from titaninfra.data.grain_materialization import PreparedRows, TextEpoch
    from titaninfra.data.grain_prepared_store import Store

_PROBE_PIECE_ROWS = 4
_INLINE_TEXT_BYTES = 8 << 20
_PIPE_ROW_BYTES = 64 << 10
_ENTRY_BYTES = 768
_RESIDENCY_KEYS = ("capacity_bytes", "resident_bytes", "hits", "misses", "evictions", "records", "oversized")
_PREPARED_KEYS = ("prepared_rows", "prepared_bytes", "row_hits", "row_deliveries", "row_evictions")
_OFFLINE_KEYS = ("offline_records", "offline_rows", "offline_media_checks")
_LIMIT, _USED, _HITS, _MISSES, _EVICTED, _COUNT, _OVERSIZED = range(len(_RESIDENCY_KEYS))
# A rank can have several active readers (training, calibration, evaluation).
# Weak references keep this accounting independent of their cleanup order.
_active_readers = weakref.WeakSet()
_budget_lock = threading.Lock()


def _cgroup_headroom(group: Path, free: int, usage: int, *, v1: bool) -> int:
    """Count only clean, inactive file cache towards the reader's quarter share."""
    if free <= 0:
        return 0
    keys = (
        ("total_inactive_file", "total_cache", "total_shmem", "total_dirty", "total_writeback")
        if v1 else ("inactive_file", "file", "shmem", "file_dirty", "file_writeback")
    )
    try:
        stats = dict(line.split() for line in (group / "memory.stat").read_text().splitlines())
        inactive, files, shared, dirty, writing = (int(stats[k]) for k in keys)
    except (KeyError, OSError, ValueError):
        return free
    if min(inactive, files, shared, dirty, writing) < 0:
        return free
    # Inactive LRU and file counters overlap. Never treat the tmpfs dataset
    # as reclaimable or rely on reclaim to fund the full reader allocation.
    clean = min(inactive, files - shared, usage) - dirty - writing
    return free + min(3 * free, max(0, clean))


def _available_host_bytes(root=Path("/sys/fs/cgroup"), membership=Path("/proc/self/cgroup")) -> int:
    """A container can exhaust its own budget before host memory runs out."""
    import psutil

    try:
        available = int(psutil.virtual_memory().available)
        if not membership.is_file():
            return available
        for line in membership.read_text().splitlines():
            _, controllers, path = line.split(":", 2)
            if not controllers:
                mount, limit, used = root, "memory.max", "memory.current"
            elif "memory" in controllers.split(","):
                mount, limit, used = root / "memory", "memory.limit_in_bytes", "memory.usage_in_bytes"
            else:
                continue
            # Both a job cgroup and a parent slice can have tighter limits.
            # If the mount is already namespaced only the root may be visible.
            group = mount / path.lstrip("/")
            if ".." in group.parts:
                return 0
            while True:
                if (group / limit).is_file():
                    maximum = (group / limit).read_text().strip()
                    if maximum != "max":
                        usage = int((group / used).read_text())
                        if usage < 0:
                            return 0
                        free = int(maximum) - usage
                        if free < available:
                            available = min(available, _cgroup_headroom(group, free, usage, v1=bool(controllers)))
                if group == mount:
                    break
                group = group.parent
        return max(0, available)
    except (OSError, ValueError, psutil.Error):
        return 0


def _host_partition():
    try:
        distributed = dist.is_initialized()
        ranks = int(os.environ.get("LOCAL_WORLD_SIZE", dist.get_world_size() if distributed else 1))
        rank = int(os.environ.get("LOCAL_RANK", dist.get_rank() if distributed else 0))
    except ValueError:
        return 0, 0
    return (rank, ranks) if 0 <= rank < ranks else (0, 0)


def _record_capacity(available, ranks, reserved, readers):
    """Per-reader share of 25 percent of this rank's spare host memory."""
    return max(0, available // ranks - reserved) // (4 * readers) if ranks and readers else 0


def _payload_bytes(documents, width):
    return documents * 256 + width * 64


def _rebalance():
    """Called under the rank-local lock. No collectives or allocator reservations."""
    readers = tuple(_active_readers)
    consumers = [r for r in readers if r._residency]
    if not consumers:
        return
    reserved = sum(r._inflight_bytes for r in readers)
    available = _available_host_bytes()
    for reader in consumers:
        capacity = _record_capacity(available, reader._ranks, reserved, len(consumers))
        # Token and decode workers own disjoint streams. Split the same
        # allowance across actual process/stream pairs, not across two pools.
        slots = sum(map(len, reader._residency.values()))
        allowance = capacity // slots
        limit = allowance if allowance > _ENTRY_BYTES else 0
        for cpu, assignments in reader._residency.items():
            reduced = False
            for _, _, counters in assignments.values():
                reduced |= limit < counters[_LIMIT]
                counters[_LIMIT] = limit
            if reduced:
                reader._trim_pending[cpu][0] = 1


def processor_key(processor):
    from tokenizers import Tokenizer

    backend = getattr(processor, "backend_tokenizer", None)
    from transformers import PreTrainedTokenizerFast

    from titaninfra.data.auto_fallback_tokenizer import AutoFallbackTokenizer, _HFAutoTokenizerAdapter

    if type(processor) is AutoFallbackTokenizer and type(processor.tokenizer) is _HFAutoTokenizerAdapter:
        state = (
            processor_key(processor.tokenizer._tokenizer),
            processor.bos_id,
            processor.eos_id,
            processor.default_add_bos,
            processor.default_add_eos,
            inspect.getsource(_HFAutoTokenizerAdapter),
        )
    elif type(processor).__name__ == "TikTokenTokenizer" and hasattr(processor, "model"):
        state = (
            processor.get_vocab(),
            processor.model._pat_str,
            processor.special_tokens,
            processor.chat_template,
            processor.special_tokens_map,
            processor.split_special_tokens,
            version("tiktoken"),
        )
    elif type(processor) is PreTrainedTokenizerFast:
        state = (
            backend.to_str(),
            processor.chat_template,
            processor.special_tokens_map,
            processor.padding_side,
            processor.truncation_side,
            processor.model_max_length,
            processor.clean_up_tokenization_spaces,
            processor.split_special_tokens,
        )
        # A template-free tokenizer may still select a message renderer.
        # Keep the original tuple (and every existing cursor) when omitted.
        if "message_recipe" in processor.init_kwargs:
            state += (("message_recipe", processor.init_kwargs["message_recipe"]),)
    else:
        if isinstance(processor, PreTrainedTokenizerFast) or any(
            "__slots__" in c.__dict__ for c in type(processor).__mro__[:-1]
        ):
            raise ValueError("unsupported processor class")
        state = {k: v.to_str() if isinstance(v, Tokenizer) else v for k, v in vars(processor).items()}
    cls = type(processor)
    return digest((cls.__qualname__, inspect.getsource(cls), state, version("tokenizers"), version("transformers")))


class BundleSource(IndexedSource):
    """Use verified logical coordinates while retaining the physical reader's drift checks."""

    def __init__(self, records):
        self.records = records
        self._media = None
        self._length = len(records)
        self._digest = records.source_id

    def _verify_snapshot(self):
        self.records._verify()
        self.records._source._verify_snapshot()

    def take(self, indices, *, max_bytes=None):
        limits = {} if max_bytes is None else {"max_bytes": max_bytes}
        rows = self.records.take(indices, **limits)
        return [RawRow(r.source_id, r.ordinal, r.payload, frozenset(r.payload)) for r in rows]


def _open_stream(c, *, index: IndexSession | None = None):
    from titaninfra.data.grain_records import bundle_root, logical_digest, open_raw_source, read_bundle

    if c.remote is not None:
        return IndexedSource.from_stream(c)
    root = bundle_root(c.local)
    if root is not None:
        records = read_bundle(root, stream_id=c.resolve_stream_id(), split=c.split, index=index)
        if records.split != c.split or (
            records._assets is not None and (c.resolution_policy is None or c.data_type != "text")
        ):
            raise ValueError("bundle split or media mismatch")
        source = BundleSource(records)
    elif c.resolution_policy is not None:
        return IndexedSource.from_stream(c, index=index)
    else:
        return open_raw_source(c, index=index)
    source.logical = logical_digest(records, index=index)
    return source


def streams(cfg, *, index: IndexSession | None = None):
    result = {}
    for c, factory, files in zip(cfg.streams, cfg.processors, cfg.asset_files, strict=True):
        if not files:
            raise ValueError("missing processor assets")

        def fingerprint(paths):
            return digest([sha256(Path(p).read_bytes()).hexdigest() for p in paths])

        assets = fingerprint(files)
        processor = factory()
        if fingerprint(files) != assets:
            raise ValueError("processor assets changed")
        key = processor_key(processor)
        # The first open checks factory stability. Subsequent opens compare
        # the actual reader (including its processor key and current assets)
        # against the original stream identity below.
        if not cfg.pinned and key != processor_key(factory()):
            raise ValueError("unstable processor")
        a = Stream(c, _open_stream(c, index=index), processor, digest((assets, key)))
        if (
            _is_interleaved(c)
            and getattr(cfg, "mode", None) == "infinite"
            and cfg.budget_policy == "cumulative"
            and not cfg.validation
        ):
            # A pinned historical stream continues to exclude oversized records.
            if len(cfg.pinned) <= len(result) or a.identity != cfg.pinned[len(result)]:
                a = replace(a, continuous_interleaved=True)
        if a.sid in result:
            raise ValueError("duplicate stream")
        result[a.sid] = a
    if not result:
        raise ValueError("no streams")
    if cfg.pinned and tuple(a.identity for a in result.values()) != cfg.pinned:
        raise ValueError("source or processor identity drift")
    if cfg.pinned_logical and tuple(getattr(a.source, "logical", None) for a in result.values()) != cfg.pinned_logical:
        raise ValueError("pinned logical source drift")
    return result


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AdmissionVerdict:
    """Outcome of admitting one row against the window budget.

    Admission is a decision, not an exception. It answers exactly one
    question -- does the byte and pixel budget still have room -- because
    that is the only failure a window cannot recover from. Whether the row's
    content is readable belongs to the document layer, which already turns
    such problems into a per-sample reason.
    """

    admitted: bool
    reason: str | None = None
    fatal: bool = False

    @classmethod
    def ok(cls) -> "AdmissionVerdict":
        return cls(admitted=True)

    @classmethod
    def skip(cls, reason: str) -> "AdmissionVerdict":
        """A sample-level rejection: skip this row and keep going."""
        return cls(admitted=False, reason=reason)

    @classmethod
    def abort(cls, reason: str) -> "AdmissionVerdict":
        """A window-level failure: the budget cannot admit more."""
        return cls(admitted=False, reason=reason, fatal=True)


@dataclass
class Admission:
    remaining: int
    pixels: int
    bytes_charged: int = 0
    pixels_charged: int = 0
    rejections: Counter = field(default_factory=Counter)
    # Per-row medium indices survive projections that recreate bytes from base64.
    image_costs: dict[int, int] | None = None

    def _reject(self, reason):
        """Abort the window: the budget itself cannot admit the sample."""
        self.rejections[reason] += 1
        raise ValueError(reason)

    def stats(self):
        return {
            "remaining_bytes": self.remaining,
            "remaining_pixels": self.pixels,
            "bytes_charged": self.bytes_charged,
            "pixels_charged": self.pixels_charged,
            "rejections": dict(self.rejections),
        }

    def charge(self, value):
        if isinstance(value, dict):
            for k, v in value.items():
                self.charge(k)
                self.charge(v)
        elif isinstance(value, (list, tuple)):
            for v in value:
                self.charge(v)
        elif isinstance(value, bytes):
            cost = len(value)
            self.bytes_charged += cost
            self.remaining -= cost
        elif isinstance(value, str):
            cost = len(value) * 4
            self.bytes_charged += cost
            self.remaining -= cost
        else:
            self.bytes_charged += 8
            self.remaining -= 8
        if self.remaining < 0 or self.pixels < 0:
            self._reject("raw bytes or pixels budget")

    def admit(self, data, config) -> AdmissionVerdict:
        """Decide whether one row fits the budget and this family.

        The verdict separates the two failure kinds that used to share one
        ``ValueError``: a budget that cannot take more is fatal for the
        window, while a medium this family cannot read only rejects the row.
        """
        try:
            self.charge(data)
        except ValueError as exc:
            return AdmissionVerdict.abort(str(exc))
        return self._admit_media(data, config)

    def check(self, data, config) -> AdmissionVerdict:
        """Admit one row and raise when the window cannot take it.

        Kept for callers that treat a budget overflow as fatal. The internal
        paths use :meth:`admit` so a sample-level rejection stays data.
        """
        verdict = self.admit(data, config)
        if not verdict.admitted and verdict.fatal:
            raise ValueError(verdict.reason)
        return verdict

    def _admit_media(self, data, config) -> AdmissionVerdict:
        policy = config.resolution_policy
        reason = unsupported_media_reason(data, config)
        if reason is not None:
            self.rejections[reason] += 1
            return AdmissionVerdict.skip(reason)
        if policy is None:
            return AdmissionVerdict.ok()
        family = image_family(config) if config.data_type == "messages" else None
        if family == "qwen3_5":
            try:
                images = message_image_sources(data, config, seq_len=None)
            except InvalidSampleError:
                # Preserve the document reader's rejection reason on both paths.
                return AdmissionVerdict.ok()
        elif config.data_type == "messages":
            messages = data.get(config.messages_key)
            if isinstance(messages, str):
                try:
                    messages = json.loads(messages)
                except json.JSONDecodeError:
                    return AdmissionVerdict.ok()
            if family == "inkling2_loop" and isinstance(messages, list):
                from titaninfra.data.multimodal.image_processor import sft_images_of
                from titaninfra.data.sft.message_converter import to_ir_messages

                normalized = to_ir_messages(messages, family="inkling2_loop")
                images = sft_images_of({"messages": normalized}, strict=True)
            elif family == "kimi_vl":
                from titaninfra.data.grain_documents import kimi_chat_images

                try:
                    images = kimi_chat_images(messages, thinking=config.family == THINKING_2506)
                except InvalidSampleError:
                    return AdmissionVerdict.ok()
            else:
                return AdmissionVerdict.ok()
        elif "text_segments" in data:
            images = data.get("images")
            if not isinstance(images, list):
                return AdmissionVerdict.ok()
        else:
            media = data.get("media")
            if not isinstance(media, list):
                return AdmissionVerdict.ok()
            images = [m.get("media_bytes") for m in media if isinstance(m, dict)]
        # Both message and interleaved decoders open the full source before resizing.
        return self._charge_images(images, config, charge_source=True)

    def _charge_image_work(self, media_bytes: int, media_pixels: int) -> AdmissionVerdict:
        self.pixels_charged += media_pixels
        self.bytes_charged += media_bytes
        self.pixels -= media_pixels
        self.remaining -= media_bytes
        if self.remaining < 0 or self.pixels < 0:
            self.rejections["raw or resized media budget"] += 1
            return AdmissionVerdict.abort("raw or resized media budget")
        return AdmissionVerdict.ok()

    def _charge_images(self, images, config, *, charge_source=False) -> AdmissionVerdict:
        budget = getattr(config, "image_budget", None)
        decoded_images = 0
        policy = config.resolution_policy
        family = image_family(config)
        for index, raw in enumerate(images):
            if isinstance(raw, str):
                # An encoded medium has no dimensions to charge against; the
                # document layer rejects the sample with a per-sample reason.
                return AdmissionVerdict.ok()
            try:
                w, h = image_dimensions(raw)
            except DocumentRejected:
                continue
            if family != "inkling2_loop" and max(w, h) > 200 * min(w, h):
                continue
            if budget is not None:
                # Resizing must first decode the full source. Charge it even
                # when the final grid will be much smaller.
                decoded_images += 1
                verdict = self._charge_image_work(w * h * BYTES_PER_PIXEL, w * h)
            else:
                try:
                    tokens = estimate_image_tokens(
                        w, h, family=family, min_pixels=policy.min_pixels, max_pixels=policy.max_pixels
                    )
                except InvalidSampleError:
                    # The document decoder rejects this row before opening the pixel buffer.
                    continue
                media_bytes, pixels = image_charge_from_tokens(tokens, family)
                # These processors decode the source before resizing. Count the
                # larger extent once, including padding in the resulting grid.
                if w * h > pixels and (charge_source or uses_kimi_grid(family, policy.min_pixels, policy.max_pixels)):
                    pixels = w * h
                    media_bytes = pixels * BYTES_PER_PIXEL
                if self.image_costs is not None:
                    self.image_costs[index] = pixels
                verdict = self._charge_image_work(media_bytes, pixels)
            if not verdict.admitted:
                return verdict
        if budget is not None:
            # Row admission has no text tokens yet. Charge an upper bound on
            # all transformed grids, including potential upsampling.
            tokens = min(budget.max_tokens_total, decoded_images * budget.max_tokens_per_image)
            return self._charge_image_work(*image_charge_from_tokens(tokens, family))
        return AdmissionVerdict.ok()


@dataclass(frozen=True)
class BoundedStream(Stream):
    budget: Admission = None

    def _read(self, req, seq_len):
        return super()._read(req, seq_len, admit=self.budget)


TASK_TOKENIZE = "tokenize"
TASK_DECODE = "decode"
TASK_MULTIMODAL_LEGACY = "multimodal_legacy"

_SPLIT_FAMILIES = frozenset({"qwen3_5", "inkling2_loop"})


def _is_split_stream(config) -> bool:
    """Return whether a multimodal row decomposes into typed tasks.

    Native qwen3_5 and inkling2_loop message streams are split at row level:
    text validation/template rendering/segment tokenization and the final
    assembly run as tokenization tasks on the tokenization pool, while image
    extraction and preprocessing run as decode tasks on the multimodal decode
    pool. The two results merge in sample order before either full_sample
    packing or one-record-per-row delivery. The planner checks the global
    batch and stream constraints for finite no_pack training.

    Budgeted message rows remain whole on the multimodal pool so image
    resizing can use the actual tokenized text, wrappers, and history.

    Structured interleaved rows (``data_type='text'`` + ``resolution_policy``)
    split as well: their text segments, media bytes and insertion points live
    in separate fields, so the text side never depends on the decoded images.

    The scheduler does not route by stream id: every task carries a task kind
    and ``Workers._pool_for(kind)`` maps kinds to CPU domains.

    ``kimi_vl`` ``_kimi_chat`` keeps the legacy whole-job task on the
    multimodal pool: it renders the chat wire by padding media markers from
    decoded grids and then re-tokenizes the wire to validate boundaries.
    """
    if getattr(config, "resolution_policy", None) is None or getattr(config, "image_budget", None) is not None:
        return False
    data_type = getattr(config, "data_type", None)
    if data_type == "text":
        # Structured interleaved rows: the media and the insertion points are
        # stored apart from the text segments.
        return True
    if data_type != "messages":
        return False
    family = getattr(config, "family", None) or getattr(config, "tokenizer_name", None)
    if family not in _SPLIT_FAMILIES:
        return False
    strategy = getattr(config, "pack_strategy", None)
    rule = getattr(strategy, "value", strategy)
    return rule == "full_sample" or (rule == "no_pack" and is_finite_record_stream(config))


def _stream_task_kinds(config) -> tuple[str, ...]:
    """Return the CPU task kinds produced by a stream's rows."""
    if getattr(config, "resolution_policy", None) is None:
        return (TASK_TOKENIZE,)
    if _is_split_stream(config):
        return (TASK_TOKENIZE, TASK_DECODE)
    return (TASK_MULTIMODAL_LEGACY,)


def _split_job_parts(job):
    sid, req, size, pad, *flags, limits = job
    if pad is None:
        groups = (tuple(req),)
    else:
        if len({s.occurrence for s in req.spans}) != len(req.spans):
            raise ValueError("duplicate span")
        groups = document_requests(req.spans)
    return sid, req, size, pad, flags, limits, groups


def admit_window(source, config, rows, budget, *, image_costs=None) -> tuple[dict, int]:
    """Charge one window against the budget and report a fatal overflow.

    Both the serial path and the split path go through this function, so the
    two can never disagree about how much a window costs. Returns
    ``(rows, fatal_count)``; a fatal count means the budget cannot admit
    more and the caller must stop the window.
    """
    reasons: dict[int, str] = {}
    fatal = 0
    for row in rows:
        if image_costs is not None:
            budget.image_costs = image_costs[row.index] = {}
        verdict = budget.admit(row.data, config)
        if verdict.admitted:
            continue
        if verdict.fatal:
            fatal += 1
        else:
            reasons[row.index] = verdict.reason or "rejected"
    return reasons, fatal


def _prepare_split_windows(original, groups, limits, seq_len, *, image_costs=None):
    """Read each window once and charge its budget once, for both stages.

    The text and image stages used to read the same rows separately, which
    doubled the source I/O and let the byte and pixel budget be charged
    twice. Reading once here keeps the in-flight budget at the configured
    value and lets both stages share the same rows.

    A sample-level admission problem (for example an encoded medium this
    family cannot decode) must reject only that sample: the serial path turns
    it into a per-sample reason and keeps training. The rejected rows stay in
    the window so both stages keep the same row order, and the rejection
    reason travels with the row.
    """
    check = getattr(original, "check_config", None)
    if check is not None:
        check()
    budget = Admission(*limits)
    windows = []
    for occs in groups:
        indices = tuple(x.index for x in occs)
        rows = original.source.windows((indices,), max_bytes=budget.remaining)[0]
        rejected, fatal = admit_window(original.source, original.config, rows, budget, image_costs=image_costs)
        if fatal:
            raise ValueError("raw bytes or pixels budget")
        if not occs:
            windows.append((occs, rows, 0, 0, rejected))
            continue
        epoch = occs[0].epoch
        start = occs[0].ordinal
        _validate_window_args(original.config, seq_len, epoch, start)
        for row in rows:
            _validate_projection(row, original.config)
        windows.append((occs, rows, epoch, start, rejected))
    return windows


def _is_interleaved(config) -> bool:
    """Return whether a row carries the structured interleaved layout."""
    return getattr(config, "data_type", None) == "text" and (
        getattr(config, "resolution_policy", None) is not None
    )


def _split_text_run(local, job, windows):
    """Tokenize the text side of every window the parent already read."""
    if local is None:
        _trim_windows(_worker_windows, _worker_trim)
    sid, req, size, pad, flags, limits, groups = _split_job_parts(job)
    original = (local or _local)[sid]
    results = []
    for _occs, rows, epoch, start, rejected in windows:
        stream_id = original.config.resolve_stream_id()
        group_results = []
        for pos, row in enumerate(rows):
            occurrence = Occurrence(row.digest, stream_id, epoch, start + pos, row.index)
            reason = rejected.get(row.index)
            if reason is not None:
                error = pack_error(DocumentRejected(reason))
                business_id = _business_id(row.data)
                group_results.append(
                    SplitInterleavedText(occurrence, business_id, error=error)
                    if _is_interleaved(original.config)
                    else SplitTextResult(occurrence, business_id, pre_error=error)
                )
                continue
            if _is_interleaved(original.config):
                group_results.append(
                    split_interleaved_text_row(row, occurrence, original.config)
                )
            else:
                group_results.append(
                    split_text_row(row, occurrence, original.config, original.tokenizer, size)
                )
        results.append(group_results)
    return results


def _split_image_run(local, task: ImageTask):
    """Use the executing worker's verified configuration, including for a borrowed image."""
    stream = (local or _local)[task.occurrence.stream_id]
    return decode_image_task(task, stream.config)


class _SplitImages:
    """An admitted window owns the row order and the outputs of its image tasks."""

    def __init__(self, stream, job, windows, cache=None, *, image_costs=None):
        size, pad = job[2:4]
        self.cache = cache
        self.groups = []
        self.rows = []
        self.tasks = deque()
        for _occs, rows, epoch, start, rejected in windows:
            group = []
            self.groups.append(group)
            for pos, row in enumerate(rows):
                occurrence = Occurrence(row.digest, stream.config.resolve_stream_id(), epoch, start + pos, row.index)
                reason = rejected.get(row.index)
                if reason is not None:
                    result_type = SplitInterleavedImage if _is_interleaved(stream.config) else SplitImageResult
                    group.append(result_type(occurrence, error=pack_error(DocumentRejected(reason))))
                    continue
                key = None
                if cache is not None:
                    key, hit = cache.image_request(stream, row, occurrence, size, probe=pad is None)
                    if hit is not None:
                        group.append(hit)
                        continue
                parts = split_image_parts(row, occurrence, stream.config, size)
                results = []
                self.rows.append((group, pos, key, parts, results))
                self.tasks.extend((task, results) for task in parts.tasks())
                group.append(None)
        self.remaining = len(self.tasks)
        # Keep the first medium on the critical path. Stable dispatch of
        # the rest uses only sizes already charged during admission.
        self.costs = image_costs or {}
        if len(self.tasks) > 2 and all(self._pixels(task) for task, _ in self.tasks):
            first = self.tasks.popleft()
            self.tasks = deque(sorted(self.tasks, key=lambda pair: -self._pixels(pair[0])))
            self.tasks.appendleft(first)

    def _pixels(self, task: ImageTask) -> int:
        # One split job is local to one stream and its immutable snapshot.
        return self.costs.get(task.occurrence.index, {}).get(task.index, 0)

    def next_pixels(self) -> int:
        return self._pixels(self.tasks[0][0])

    def result(self):
        for group, pos, key, parts, results in self.rows:
            group[pos] = join_image_parts(parts, results)
            if key is not None:
                self.cache.remember_image(key, group[pos])
        return self.groups


def _split_finish_interleaved_run(
    original, job, req, groups, size, pad, flags, limits, text_results, image_results
):
    """Merge the two sides of structured interleaved rows, row by row."""
    outcome_groups = []
    for (occs, text_group, image_group) in zip(groups, text_results, image_results, strict=True):
        if len(text_group) != len(occs) or len(image_group) != len(occs):
            raise ValueError("native occurrence drift")
        outcomes = []
        for occurrence, text_result, image_result in zip(occs, text_group, image_group, strict=True):
            outcomes.append(
                split_interleaved_finish(
                    original.config,
                    original.tokenizer,
                    occurrence,
                    text_result.business_id,
                    text_result,
                    image_result,
                    seq_len=size,
                    continuous_interleaved=original.continuous_interleaved,
                )
            )
        outcome_groups.append(outcomes)

    read_index = 0

    def read(req_arg, seq_len):
        nonlocal read_index
        expected = tuple(req_arg)
        if read_index >= len(groups) or tuple(groups[read_index]) != expected:
            raise ValueError("native occurrence drift")
        outcomes = outcome_groups[read_index]
        read_index += 1
        if tuple(x.occurrence for x in outcomes) != expected:
            raise ValueError("native occurrence drift")
        return outcomes

    a = BoundedStream(
        original.config,
        original.source,
        original.tokenizer,
        original.assets,
        original.mix_weight,
        Admission(*limits),
        continuous_interleaved=original.continuous_interleaved,
    )
    if pad is None:
        return a.probe(req, size, repeats=flags[0], read=read) if flags else a.probe(req, size, read=read)
    return a.materialize(
        req,
        size,
        pad_id=pad,
        sealed=True,
        blocks=bool(flags and flags[0]),
        read=read,
    )


def _split_finish_run(local, job, text_results, image_results):
    if local is None:
        _trim_windows(_worker_windows, _worker_trim)
    sid, req, size, pad, flags, limits, groups = _split_job_parts(job)
    original = (local or _local)[sid]
    original.check_config()
    if _is_interleaved(original.config):
        return _split_finish_interleaved_run(
            original, job, req, groups, size, pad, flags, limits, text_results, image_results
        )
    block_codes = None
    if pad is not None and bool(flags and flags[0]) and original.config.data_type == "messages":
        from titaninfra.data.block_metrics import capture_segments

        with capture_segments() as captured:
            outcome_groups = split_finish_window(
                original.config, original.tokenizer, groups, text_results, image_results, size
            )
        block_codes = captured
    else:
        outcome_groups = split_finish_window(
            original.config, original.tokenizer, groups, text_results, image_results, size
        )
    read_index = 0

    def read(req_arg, seq_len):
        nonlocal read_index
        expected = tuple(req_arg)
        if read_index >= len(groups) or tuple(groups[read_index]) != expected:
            raise ValueError("native occurrence drift")
        outcomes = outcome_groups[read_index]
        read_index += 1
        if tuple(x.occurrence for x in outcomes) != expected:
            raise ValueError("native occurrence drift")
        return outcomes

    a = BoundedStream(
        original.config,
        original.source,
        original.tokenizer,
        original.assets,
        original.mix_weight,
        Admission(*limits),
    )
    if pad is None:
        return a.probe(req, size, repeats=flags[0], read=read) if flags else a.probe(req, size, read=read)
    return a.materialize(
        req,
        size,
        pad_id=pad,
        sealed=True,
        blocks=bool(flags and flags[0]),
        read=read,
        block_codes=block_codes,
    )


class _SplitPending:
    """Concurrent tokenization and image work followed by the ordered join."""

    __slots__ = ("job", "text", "image", "finish")

    def __init__(self, job, text, image):
        self.job = job
        self.text = text
        self.image = image
        self.finish = None


def _worker_binding(cpus, slot=None):
    """Return the CPU bundle for the current pool worker.

    ``slot`` is an optional ``(lock, counter, count)`` shared state created by
    the parent pool; each initializer call claims the next worker index.
    """
    if slot is None:
        return tuple(cpus)
    lock, counter, count = slot
    if type(count) is not int or count < 1:
        raise ValueError("worker count must be a positive integer")
    with lock:
        index = int(counter.value)
        counter.value = (index + 1) % count
    return slice_for_worker(cpus, index, count)


@dataclass(frozen=True, slots=True)
class _LoadedProcessor:
    """Direct loaders can supply local factories that cannot cross a spawn boundary."""

    tokenizer: object

    def __call__(self):
        return self.tokenizer


_worker_windows = {}
_worker_trim = None


def _init(
    local, cpus, keys, pinned_cfg=None, slot=None, residency=None, trim_pending=None, offline=None,
    launcher_cpus=(), training_cpus=(), coverage=None,
):
    global _local, _worker_windows, _worker_trim
    # Spawn can import Torch, Arrow and native tokenizers before _init.
    # Constrain the main thread before any lazy pools inherit its mask.
    bound = _worker_binding(cpus, slot)
    if launcher_cpus:
        bind_current_thread(bound, launcher_cpus=launcher_cpus, inherited_cpus=training_cpus)
    else:
        bind_current_thread(bound)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    for key in ("RAYON_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OPJ_NUM_THREADS"):
        os.environ[key] = "1"
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    if pinned_cfg is not None:
        index = IndexSession(pinned_cfg.index_directory, refs=pinned_cfg.index_refs)
        local = streams(pinned_cfg, index=index)
    elif keys != [processor_key(a.tokenizer) for a in local.values()]:
        raise ValueError("worker processor drift")
    _local = local
    _worker_windows = _windows(local, (residency or {}).get(bound[0], {}), (offline or {}).get(bound[0], {}))
    _worker_trim = trim_pending.get(bound[0]) if trim_pending else None
    if launcher_cpus:
        # Only a dedicated spawn child owns all the TIDs in this process.
        verified, observed = bind_process_threads(
            bound, launcher_cpus=launcher_cpus, inherited_cpus=training_cpus,
        )
        if coverage is not None:
            with coverage.get_lock():
                coverage[0] += 1
                coverage[1] += verified
                coverage[2] += observed
        if not observed or verified < observed:
            logger.warning(
                "Grain worker pid=%s partial CPU binding cpus=%s verified=%d observed=%d",
                os.getpid(), bound, verified, observed,
            )


def _vocabulary_extent(encoder):
    # A token's matching rules can change without changing its ID or the
    # vocabulary size. Snapshot only the additions, never the base vocabulary.
    return encoder.get_vocab_size(with_added_tokens=False), {
        i: (t.content, t.single_word, t.lstrip, t.rstrip, t.normalized, t.special)
        for i, t in encoder.get_added_tokens_decoder().items()
    }


def _text_binding(stream: Stream) -> tuple | None:
    """Only the native deterministic text encoder on a local JSONL snapshot."""
    from tokenizers import Tokenizer

    if type(stream) is not Stream:
        return None
    tokenizer = stream.tokenizer
    encoder = getattr(tokenizer, "encoder", None)
    if (
        type(encoder) is not Tokenizer
        or stream.config.data_type != "text"
        or stream.config.resolution_policy is not None
        or stream.rule != "no_pack"
        or type(stream.source) is not IndexedSource
        or stream.source._json is None
        or getattr(encoder.model, "dropout", None)
    ):
        return None
    return (
        encoder,
        _vocabulary_extent(encoder),
        getattr(tokenizer, "bos", None),
        getattr(tokenizer, "eos", None),
        encoder.truncation,
        encoder.padding,
    )


def _record_encoder(stream):
    """Reuse plain local documents only with a known deterministic tokenizer."""
    from tokenizers import Tokenizer
    from tokenizers.models import BPE, WordLevel

    processor = stream.tokenizer
    if "encode" in getattr(processor, "__dict__", {}):
        return None
    if stream.config.data_type == "messages":
        from transformers import PreTrainedTokenizerFast

        if type(processor) is not PreTrainedTokenizerFast:
            return None
        encoder = processor.backend_tokenizer
    else:
        encoder = getattr(processor, "encoder", None)
        # A user wrapper can augment text before a deterministic Rust encode.
        # A subclass overriding encode must make its own guarantee.
        if type(encoder) is not Tokenizer or vars(type(processor)).get("_grain_deterministic") is not True:
            return None
    model = encoder.model
    return encoder if type(model) in (BPE, WordLevel) and getattr(model, "dropout", None) is None else None


def _streaming_reason(stream):
    c = stream.config
    if c.resolution_policy is not None or c.validate_template_alignment:
        return "requires_live_processing"
    if c.remote is not None or type(stream.source) not in (IndexedSource, BundleSource):
        return "unsupported_reader"
    if _record_encoder(stream) is None:
        return "unsupported_encoder"
    if c.choose is not None or (c.repeat is not None and c.repeat <= 1):
        return "single_pass"
    return None


def _record_binding(stream, size):
    """Retain the verified asset stamp and also check live rendering options."""
    hf = stream.tokenizer
    backend = _record_encoder(stream)
    if backend is None:
        # Media-only audits still run the actual processor and check the
        # rendered tokens, source images and grids on every read.
        if stream.config.resolution_policy is not None:
            return (stream.assets, id(stream.source), id(hf), size)
        return None
    model = backend.model
    if stream.config.data_type == "messages":
        options = (
            hf.split_special_tokens,
            hf.chat_template,
            hf.special_tokens_map,
            hf.init_kwargs.get("message_recipe"),
        )
    else:
        options = (getattr(hf, "bos", None), getattr(hf, "eos", None))
    return digest(
        (
            stream.assets,
            stream._bound_config,
            id(stream.source),
            stream.source.digest,
            size,
            id(backend),
            _vocabulary_extent(backend),
            backend.truncation,
            backend.padding,
            backend.encode_special_tokens,
            options,
            [
                getattr(model, name, None)
                for name in (
                    "continuing_subword_prefix",
                    "end_of_word_suffix",
                    "unk_token",
                    "fuse_unk",
                    "byte_fallback",
                    "ignore_merges",
                )
            ],
            [
                sha256(obj.__getstate__()).hexdigest() if obj is not None else None
                for obj in (backend.pre_tokenizer, backend.normalizer, backend.post_processor)
            ],
        )
    )


def _windows(local, assignments, offline):
    windows = {sid: _TextWindow(0, *spec) for sid, spec in assignments.items()}
    for sid, (pad, counters, pin) in offline.items():
        # Even a single pass with no residency allowance can read the store.
        window = windows.setdefault(sid, _TextWindow(0))
        window.offline_pad = pad
        window.offline_counts = counters
        window.offline_probe = pin is None
        if pin is not None:
            # Reuse the rank's manifest lookup (including a miss). The live
            # tokenizer and source binding belong to the actual reader.
            size, store = pin
            window.bind(local[sid], size, resident=False, discovered=store)
    return windows


def _trim_windows(windows, pending):
    """Apply a lower allowance to every stream on this process's next job."""
    if pending is not None and pending[0]:
        # Clear before trimming so a further reduction can schedule another pass.
        pending[0] = 0
        for window in windows.values():
            if window.counters is not None:
                window.trim()


class _CannotPrepare(Exception):
    """The optional full pass cannot safely replace ordinary bounded reads."""


def _prepare_document(window, stream, limit, pending, rows, config, tokenizer, **kwargs):
    (row,) = rows
    if requires_live_processing(row, config):
        raise _CannotPrepare("requires_live_processing")
    if window.store is not None:
        return window.reuse(stream, limit, pending, rows, config, tokenizer, **kwargs)
    # A finite quota may have encoded this document during admission.
    # Reuse existing entries only, leaving misses to the prepared pool.
    if (row.digest, row.index) in window.rows:
        return window.records(rows, config, tokenizer, **kwargs)
    return process_window(rows, config, tokenizer, **kwargs)


@dataclass(frozen=True, slots=True)
class _DecodedPatches:
    charge: int
    images: list[tuple[torch.Tensor, torch.Tensor]]


@dataclass
class _TextWindow:
    """One worker's share for a stream, or a transient no_pack handoff."""

    remaining: int
    slot: int = 0
    slots: int = 1
    counters: list[int] | None = None
    stream: Stream | None = None
    binding: tuple | str | None = None
    size: int = 0
    rows: OrderedDict = field(default_factory=OrderedDict)
    bounded: BoundedStream | None = field(init=False, default=None)
    prepared: "PreparedRows | None" = None
    text_epoch: "TextEpoch | None" = None
    prepared_pad: int | None = None
    per_document: int = 0
    delivery_bytes: int = 0
    row_hits: int = 0
    row_evictions: int = 0
    row_reason: str = "not_prepared"
    offline_pad: int | None = None
    offline_counts: list[int] | None = None
    offline_probe: bool = False
    store: "Store | None" = None

    def __post_init__(self):
        if self.stream is None:
            return
        # Bind once per window. The read callbacks below always use the
        # original stream's configuration guard and a fresh job budget.
        s = self.stream
        self.bounded = BoundedStream(s.config, s.source, s.tokenizer, s.assets, s.mix_weight)

    def probe(self, limits: tuple[int, int], req: tuple[Occurrence, ...], seq_len: int) -> list[Outcome]:
        assert self.stream is not None
        outcomes = self.stream._read(req, seq_len, admit=Admission(*limits))
        for item in outcomes:
            if item.reason or not isinstance(item.document, list) or len(self.rows) >= MAX_WINDOW:
                continue
            # Text encoders emit pairs of the same token ID. Bound the
            # resident pairs, metadata and even unusually large business IDs.
            charge = 1024 + sys.getsizeof(item.business_id) + 128 * len(item.document)
            if charge <= self.remaining and all(
                type(pair[0]) is int and 0 <= pair[0] < 2**32 for pair in item.document
            ):
                self.rows[item.occurrence] = item, limits[0]
                self.remaining -= charge
        return outcomes

    def deliver(self, limits: tuple[int, int], req: tuple[Occurrence, ...], seq_len: int):
        assert self.stream is not None
        saved = self.rows.pop(req[0], None)
        # A single record fit both source and decoded byte limits in the
        # larger probe group. A tighter budget needs native admission again.
        if saved is None or limits[0] < saved[1] or _text_binding(self.stream) != self.binding:
            return self.stream._read(req, seq_len, admit=Admission(*limits))
        self.stream.check_config()
        self.stream.source._verify_snapshot()
        return (saved[0],)

    def trim(self, incoming=0):
        """Drop LRU entries to keep the next insertion within this worker's share."""
        counts = self.counters
        assert counts is not None
        if self.prepared is not None and self.prepared.size_bytes > counts[_LIMIT]:
            self.drop_prepared("budget_pressure")
        if self.text_epoch is not None and self.text_epoch.size_bytes + counts[_USED] + incoming > counts[_LIMIT]:
            self.drop_prepared("budget_pressure")
        while self.rows and counts[_USED] + incoming > counts[_LIMIT]:
            _, payload = self.rows.popitem(last=False)
            counts[_USED] -= payload.charge if isinstance(payload, _DecodedPatches) else _ENTRY_BYTES + len(payload)
            counts[_EVICTED] += 1
        counts[_COUNT] = len(self.rows)

    def image_request(self, stream, row, occurrence, size, *, probe):
        """Hand off deterministic patches once, only to the same producer.

        A source digest names the snapshot, not the bytes returned by this
        read. Recheck the live row after admission. Leave text, supervision,
        template checks and the final document digest to the normal join.
        """
        counts = self.counters
        assert counts is not None
        key = None
        if counts[_LIMIT] and (probe or self.rows):
            try:
                content = sha256(msgspec.msgpack.encode(row.data)).digest()
            except (TypeError, ValueError, OverflowError):
                pass  # Unrepresentable metadata still goes to the native decoder.
            else:
                key = (stream._bound_config, occurrence, size, row.source_format, content)
        cached = self.rows.pop(key, None)
        if cached is not None:
            counts[_USED] -= cached.charge
            counts[_COUNT] = len(self.rows)
            if not probe:
                counts[_HITS] += 1
                return None, SplitImageResult(occurrence, decoded=cached.images)
        counts[_MISSES] += 1
        return key if probe else None, None

    def remember_image(self, key, result):
        counts = self.counters
        assert counts is not None
        if result.decoded:
            previous = self.rows.pop(key, None)
            if previous is not None:
                counts[_USED] -= previous.charge
                counts[_COUNT] = len(self.rows)
            charge = _ENTRY_BYTES + sum(_ENTRY_BYTES + p.nbytes + g.nbytes for p, g in result.decoded)
            if charge > counts[_LIMIT]:
                counts[_OVERSIZED] += 1
            else:
                self.trim(charge)
                # Queue storage is shared with the join process. Retain only
                # private tensors, never an IPC handle or the raw PNG.
                images = [(p.clone(), g.clone()) for p, g in result.decoded]
                self.rows[key] = _DecodedPatches(charge, images)
                counts[_USED] += charge
                counts[_COUNT] = len(self.rows)

    def drop_prepared(self, reason):
        self.text_epoch = None
        self.delivery_bytes = 0
        if self.prepared is not None:
            self.row_evictions += len(self.prepared)
            self.prepared = None
        self.row_reason = reason

    def clear_records(self):
        counts = self.counters
        assert counts is not None
        counts[_EVICTED] += len(self.rows)
        self.rows.clear()
        counts[_COUNT] = counts[_USED] = 0

    def bind(self, stream, size, *, resident, discovered=None):
        """Discover once, then verify the active rendering at each use."""
        if stream.continuous_interleaved:
            # Existing prepared media metadata describes one whole document.
            # Its overlength exclusions cannot be reused for split documents.
            return None
        if self.offline_probe:
            from titaninfra.data.grain_prepare import discover_prepared

            discovered = discover_prepared(stream, size, self.offline_pad)
            self.offline_probe = False
        if not resident and self.store is None and discovered is None:
            return None

        binding = _record_binding(stream, size)
        if binding != self.binding:
            self.store = None
            if self.prepared is not None or (self.text_epoch is not None and self.binding is not None):
                self.drop_prepared("processor_changed")
            if self.counters is not None:
                self.clear_records()
            self.binding = binding
        if binding is not None and discovered is not None:
            self.store = discovered
        return binding if resident or self.store is not None else None

    def reuse(self, stream, limit, pending, rows, config, tokenizer, **kwargs):
        """Called by Stream._read only after its live projection and admission checks."""
        from titaninfra.data.grain_preparation import reuse_records
        from titaninfra.data.grain_prepared_store import WindowTooLarge

        assert self.store is not None and self.offline_counts is not None
        try:
            records = self.store.take([row.index for row in rows], max_bytes=limit)
        except WindowTooLarge:
            return process_window(rows, config, tokenizer, **kwargs)
        outcomes = reuse_records(stream, records, rows, config, tokenizer, **kwargs)
        # Live rows run process_window in reuse_records. Metadata checks
        # against their actual inputs and grids are not tokenizer hits.
        self.offline_counts[0] += sum(not record["live"] for record in records)
        self.offline_counts[2] += sum(record["media"] is not None for record in records)
        if pending is not None:
            pending.update((row.index, record) for row, record in zip(rows, records, strict=True))
        return outcomes

    def fetch_offline(self, stream, size, pending, ref):
        from titaninfra.data.grain_materialization import fetch_prepacked

        records = [pending.pop(span.occurrence.index, None) for span in ref.spans]
        if any(record is None for record in records):
            return None
        result = fetch_prepacked(stream, ref, size, self.offline_pad, records)
        if result is not None:
            self.offline_counts[1] += 1
        return result

    def _observe_text(self, stream, req, size, pad, read):
        """Use only already requested, admitted documents from a repeated delivery."""
        outcomes = []

        def observe(group, width):
            docs = read(group, width)
            outcomes.extend(docs)
            return docs

        row = stream.materialize(req, size, pad_id=pad, sealed=True, read=observe)
        # An ordinary record cache insertion can evict an in-progress pass.
        pending = self.text_epoch
        if pending is not None:
            room = self.counters[_LIMIT] - self.counters[_USED]
            pool = pending.add(stream, req, size, row, outcomes, available=room, encoded=self.rows)
            if pending.reason:
                self.drop_prepared(pending.reason)
            elif pool is not None:
                self.clear_records()
                self.text_epoch = None
                self.prepared = pool
                self.row_reason = "prepared_epoch"
        return row

    def lookup(self, stream, req, size, pad, limits):
        """Return a verified row or the read callback for the same native job."""
        # A captured text row passed admission with this exact span count
        # and job pre-charge. A tighter byte budget requires a live read.
        if pad is not None and self.delivery_bytes and (
            pad != self.prepared_pad or limits[0] + _payload_bytes(len(req.spans), size) < self.delivery_bytes
        ):
            self.drop_prepared("delivery_budget_or_padding_changed")
        if self.prepared is not None and pad is not None:
            if pad != self.prepared_pad or self.per_document * len(req.spans) > limits[0]:
                self.drop_prepared("delivery_budget_or_padding_changed")
            else:
                result = self.prepared.fetch(req)
                if result is not None:
                    self.row_hits += 1
                    return result, None
                self.drop_prepared("layout_miss")

        groups = ()
        pending = None
        if self.prepared is not None:
            process = self.prepared.process
        elif self.store is not None:
            if pad is not None and pad == self.offline_pad and self.store.layout is not None:
                groups = document_requests(req.spans)
                pending = {}
            process = partial(self.reuse, stream, limits[0] // max(1, len(groups)), pending)
        else:
            process = self.records
        read = partial(stream._read, admit=Admission(*limits), process=process)
        if not groups:
            if self.text_epoch is not None and pad is not None and req.spans[0].occurrence.epoch > 0:
                return self._observe_text(stream, req, size, pad, read), None
            return None, read

        # Retain the live admission results for this row only. A different
        # packed layout must not re-read or re-charge the same documents.
        admitted = {group: read(group, size) for group in groups}
        result = self.fetch_offline(stream, size, pending, req)

        def consume(group, _width):
            return admitted.pop(group)

        return result, consume

    def records(self, rows, config, tokenizer, *, seq_len, epoch, start_ordinal):
        """Use only immutable token tuples. Never reuse an occurrence, digest or packed row."""
        counts = self.counters
        assert counts is not None
        _validate_window_args(config, seq_len, epoch, start_ordinal)
        for row in rows:
            _validate_projection(row, config)
        sid = config.resolve_stream_id()
        out = []
        for ordinal, row in enumerate(rows, start_ordinal):
            # A record has just one possible owner per host. Non-owners still
            # execute native encoding, with no affinity changes or cross-rank IPC.
            owned = row.index % self.slots == self.slot and not requires_live_processing(row, config)
            key = (row.digest, row.index)
            if owned and key in self.rows:
                self.rows.move_to_end(key)
                payload = self.rows[key]
                document = msgspec.msgpack.decode(payload, type=list[tuple])
                occ = Occurrence(row.digest, sid, epoch, ordinal, row.index)
                name = _business_id(row.data)
                out.append(Outcome(occ, name, None, _digest(occ, name, None, document), document))
                counts[_HITS] += 1
                continue
            counts[_MISSES] += 1
            (item,) = process_window([row], config, tokenizer, seq_len=seq_len, epoch=epoch, start_ordinal=ordinal)
            out.append(item)
            if not owned or item.reason or not isinstance(item.document, list):
                continue
            # Keep the mask and fractional loss weights bit-for-bit. Account
            # for the key, ordered mapping and Python object headers as well.
            if _ENTRY_BYTES + len(item.document) * 3 > counts[_LIMIT]:
                counts[_OVERSIZED] += 1
                continue
            payload = msgspec.msgpack.encode(item.document)
            charge = _ENTRY_BYTES + len(payload)
            if charge > counts[_LIMIT]:
                counts[_OVERSIZED] += 1
                continue
            self.trim(charge)
            self.rows[key] = payload
            counts[_USED] += charge
            counts[_COUNT] = len(self.rows)
        return out


def _reuse_now(stream, req, pad):
    # Avoid populating long-lived windows for one-pass, step-budgeted text.
    # A second observed epoch is enough evidence to start retaining it.
    cfg = stream.config
    if cfg.data_type == "text" and cfg.repeat is None:
        first = req[0] if pad is None else req.spans[0].occurrence
        return first.epoch > 0
    return True


def _job_window(windows, pending, stream, job):
    """Apply the same budget, live-rendering and binding checks on every producer."""
    _trim_windows(windows, pending)
    sid, req, size, pad, *flags, _ = job
    window = windows.get(sid)
    # Block IDs must be captured live, even if a compatible row is available.
    if window is None or (pad is not None and flags and flags[0]):
        return None
    resident = window.counters is not None and window.counters[_LIMIT] > 0 and _reuse_now(stream, req, pad)
    return window if window.bind(stream, size, resident=resident) is not None else None


def _run(local, job, window: _TextWindow | None = None):
    sid, req, size, pad, *flags, limits = job
    stream = (local or _local)[sid]
    if local is None:
        window = _job_window(_worker_windows, _worker_trim, stream, job)
    elif window is not None and window.stream is not None:
        # One ordered call can mix several streams. A repeat probe or a
        # multi-document delivery cannot consume a no_pack handoff.
        if window.stream is not stream or window.size != size or (flags if pad is None else len(req.spans) != 1):
            window = None

    row = None
    if window is None:
        read = partial(stream._read, admit=Admission(*limits))
    elif window.stream is not None:
        # A transient no_pack handoff keeps the original stream's checks and
        # admits the probe and its single delivery under separate job budgets.
        stream = window.bounded
        assert stream is not None
        read = partial(window.probe if pad is None else window.deliver, limits)
    else:
        row, read = window.lookup(stream, req, size, pad, limits)

    if pad is None:
        return stream.probe(req, size, repeats=flags[0], read=read) if flags else stream.probe(req, size, read=read)
    blocks = bool(flags and flags[0])
    if row is None:
        row = stream.materialize(req, size, pad_id=pad, sealed=True, blocks=blocks, read=read)
    if local is None and not blocks and stream.config.resolution_policy is None:
        # Send short CPU rows in the existing result message. Each Tensor
        # would otherwise require a separate shared-storage handle.
        output, labels, seal = row
        if (
            output.keys() <= {"input", "positions", "padding_mask", "loss_weights"}
            and labels.nbytes + sum(t.nbytes for t in output.values()) <= _PIPE_ROW_BYTES
        ):
            return {k: t.numpy() for k, t in output.items()}, labels.numpy(), seal
    return row


def _restore_tensor(array: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(array if array.flags.writeable else array.copy())


_TASK_KINDS = (TASK_TOKENIZE, TASK_DECODE, TASK_MULTIMODAL_LEGACY)


def _pool_key_for(kind):
    if kind == TASK_TOKENIZE:
        return "tokenize"
    if kind in (TASK_DECODE, TASK_MULTIMODAL_LEGACY):
        return "multimodal"
    raise ValueError(f"unknown CPU task kind: {kind!r}")


def _rejection_reason(exc):
    message = str(exc).strip()
    if isinstance(exc, ValueError) and message:
        return message
    return type(exc).__name__ if not message else f"{type(exc).__name__}: {message}"


def _blank_task_stats():
    return {
        "submitted": 0,
        "completed": 0,
        "failed": 0,
        "cancelled": 0,
        "in_flight": 0,
        "peak_in_flight": 0,
        "total_seconds": 0.0,
        "max_seconds": 0.0,
        "rejections": {},
    }


class _TrackedFuture:
    __slots__ = ("_future", "_finish")

    def __init__(self, future, workers, kind, stage, started):
        self._future = future
        lock = threading.Lock()
        finished = False

        # A pending Future retains its callbacks even after completion. Capture
        # only the accounting state: a bound method would keep the Future and
        # its IPC tensors alive until cyclic GC, which training disables.
        def finish(exc=None, *, cancelled=False):
            nonlocal finished
            with lock:
                if finished:
                    return
                finished = True
            workers._record_finish(kind, stage, started, exc, cancelled=cancelled)

        def on_done(done):
            cancelled = done.cancelled()
            error = None if cancelled else done.exception()
            if cancelled or isinstance(error, CancelledError):
                finish(cancelled=True)
            else:
                finish(error)

        self._finish = finish
        if hasattr(future, "add_done_callback"):
            future.add_done_callback(on_done)

    def result(self):
        try:
            value = self._future.result()
        except CancelledError:
            self._finish(cancelled=True)
            raise
        except BaseException as exc:
            self._finish(exc)
            raise
        self._finish()
        return value

    def cancel(self):
        cancelled = bool(self._future.cancel())
        if cancelled:
            self._finish(cancelled=True)
        elif not hasattr(self._future, "add_done_callback"):
            try:
                self._future.result()
            except CancelledError:
                self._finish(cancelled=True)
            except BaseException as exc:
                self._finish(exc)
            else:
                self._finish()
        return cancelled

    def add_done_callback(self, fn):
        return self._future.add_done_callback(fn)


class Workers:
    def __init__(
        self, local, cfg, cpus, *, producer=True, seq_len=None, host_partition=None, host_bytes=None, topology=None,
        host_step_bytes=0, budget: RankCpuBudget | None = None, launcher_cpus=(),
    ):
        self.launcher_cpus = tuple(launcher_cpus) or tuple(affinity()[1])
        isolated = budget is not None and budget.reason is None
        self.training_cpus = budget.training_cpus if budget is not None and isolated else ()
        requested = cfg.num_workers
        self.local = local
        self.shared_decode = None
        self._inline_text: _TextWindow | None = None
        self.depth = cfg.prefetch
        self.multimodal = frozenset(sid for sid, stream in local.items() if is_multimodal_stream(stream.config))
        # The pipe budget bounds one window, not the whole pipeline. The
        # number of windows in flight is already bounded by the prefetch
        # depth, so dividing the budget by the depth again only lowered the
        # fuse without lowering any real memory use. Zero means "derive the
        # budget from the data".
        self.max_bytes, self.max_pixels = resolve_pipe_budgets(
            cfg.max_bytes, cfg.max_pixels, multimodal=bool(self.multimodal)
        )
        stream_kinds = {sid: _stream_task_kinds(stream.config) for sid, stream in local.items()}
        self.split_candidates = frozenset(sid for sid, kinds in stream_kinds.items() if TASK_DECODE in kinds)
        all_kinds = {kind for kinds in stream_kinds.values() for kind in kinds}
        has_decode = TASK_DECODE in all_kinds or TASK_MULTIMODAL_LEGACY in all_kinds
        has_text_stream = any(kinds == (TASK_TOKENIZE,) for kinds in stream_kinds.values())
        has_tokenize = TASK_TOKENIZE in all_kinds
        # A single image job can run whole on a single core. Mixed text
        # and image streams cannot share the same core between two pools.
        mixed_inline = has_text_stream and has_decode and len(cpus) < 2
        if has_tokenize and has_decode and len(cpus) < 2:
            has_tokenize = False
        reserve = max(1, min(requested, len(cpus) // 2)) if type(requested) is int else 1
        # Estimate automatic demand on the original physical core domain.
        training_cores = budget.training_cores if budget and requested is None else 0
        tokenize_cpus, decode_cpus = split_worker_cpus(
            cpus,
            has_text=has_tokenize,
            has_multimodal=has_decode,
            multimodal_ratio=cfg.multimodal_worker_cpu_ratio,
            min_per_class=reserve,
            reserved=training_cores,
        )
        normal_cpus, multimodal_cpus = tokenize_cpus, decode_cpus
        self.cpus = tuple(cpus)
        self.normal_cpus = normal_cpus
        self.multimodal_cpus = multimodal_cpus
        self.plan = RankCpuPlan(self.cpus, normal_cpus, multimodal_cpus)
        rank, self._ranks = _host_partition() if host_partition is None else host_partition
        self._step_bytes = getattr(cfg, "device_memory_budget", 0)
        buffers = 2 * self._step_bytes + _INLINE_TEXT_BYTES
        allowance = 0
        if producer and not mixed_inline and requested != 0 and self._ranks:
            # Sharing a CPU domain never grants each pool its own host
            # allowance. Pipe limits are fuses, not resident storage.
            with _budget_lock:
                reserved = sum(r._worker_bytes for r in _active_readers)
            available = _available_host_bytes() if host_bytes is None else host_bytes
            spare = max(0, available // self._ranks - buffers)
            allowance = max(0, spare // 4 - reserved)
        # Leave room for both CPU batches before filling spare cores. If the
        # minimum pools no longer fit, keep the synchronous allocation intact.
        # Only reserve_step_buffers charges these bytes after the rank vote.
        pool_budget = allowance
        if requested is None and (not has_decode or self.split_candidates):
            extra = 2 * max(0, host_step_bytes - self._step_bytes)
            if allowance - extra >= (1 + int(has_decode)) * WORKER_PROCESS_BYTES:
                pool_budget -= extra
        normal_workers, multimodal_workers, allocation = allocate_workers(
            self.plan, num_workers=requested, prefetch=self.depth, available_bytes=pool_budget, isolated=isolated,
        )
        if not producer:
            allocation = "non_producer"
        elif mixed_inline and requested != 0:
            allocation = "cpu_limit"
        allow_offline = (
            not getattr(cfg, "preload_v2", False)
            and getattr(cfg, "packed_trace", None) is None
            and not getattr(getattr(cfg, "block_metrics", None), "enabled", False)
        )
        reasons = {sid: _streaming_reason(a) for sid, a in local.items() if producer and type(a) is Stream}
        offline_text = {sid for sid, reason in reasons.items() if reason in (None, "single_pass")}
        pins = {}
        if (
            requested is None and normal_workers and allow_offline and seq_len is not None
            and not cfg.shuffle and len(offline_text) == len(local)
            and all(supports_prepack(a.config) for a in local.values())
        ):
            from titaninfra.data.grain_prepare import discover_prepared

            # Only inspect published manifests. The live planner still owns
            # the spans and the reader checks each row before reusing it.
            pins = {sid: (seq_len, discover_prepared(a, seq_len, cfg.pad_id)) for sid, a in local.items()}
            if all(store is not None and store.layout is not None for _, store in pins.values()):
                normal_workers = 0
                allocation = "published_rows"
        self._prepare_epochs = allow_offline and allocation != "published_rows"
        self._worker_bytes = (normal_workers + multimodal_workers) * WORKER_PROCESS_BYTES
        # Two device-sized buffers were already charged. Only the extra CPU
        # fields of the current and next update need spare process capacity.
        self.max_step_bytes = self._step_bytes + max(0, allowance - self._worker_bytes) // 2
        self.worker_counts = {"tokenize": normal_workers, "multimodal": multimodal_workers}
        self.pool_cpus = {"tokenize": normal_cpus, "multimodal": multimodal_cpus}
        self._slots = []
        self._stats_lock = threading.Lock()
        self._stats = {
            "tasks": {kind: _blank_task_stats() for kind in _TASK_KINDS},
            "stages": {},
            "pools": {},
            "rejections": {},
            "budget": {
                "max_bytes_per_job": self.max_bytes,
                "max_pixels_per_job": self.max_pixels,
                "bytes_charged": 0,
                "pixels_charged": 0,
                "jobs_admitted": 0,
                "jobs_rejected": 0,
            },
            "prefetch": {"depth": self.depth, "pending": 0, "peak_pending": 0},
            "wait": {"calls": 0, "total_seconds": 0.0},
        }
        for name, workers, pool_cpus in (
            ("tokenize", normal_workers, normal_cpus),
            ("multimodal", multimodal_workers, multimodal_cpus),
        ):
            active = has_decode if name == "multimodal" else has_tokenize or mixed_inline
            trimmed = bool(producer and active and requested is not None and workers < requested)
            self._stats["pools"][name] = {
                "requested_workers": requested,
                "workers": workers,
                "reason": allocation if active or not producer else "inactive",
                "trimmed": trimmed,
                "cores": len(pool_cpus),
                "cpus": list(pool_cpus),
                "in_flight": 0,
                "peak_in_flight": 0,
            }
            if topology is not None:
                self._stats["pools"][name].update(
                    quota=topology.quota, numa_node=topology.numa_node,
                    physical_cores=bool(topology.physical_cores),
                    gpu_proximity=bool(pool_cpus and set(pool_cpus).issubset(topology.preferred_cpus)),
                )
            if trimmed:
                logger.warning(
                    "trimming %s worker pool from %d to %d processes (%s)",
                    name,
                    requested,
                    workers,
                    allocation,
                )

        context = multiprocessing.get_context("spawn")
        self._residency = {}
        offline = {}
        self._counters = {}
        self._offline_counts = {}
        self._row_deliveries = Counter()
        self._closed_cache = None
        self._reasons = {}
        workers = max(1, normal_workers)
        decoded = self.max_pixels * BYTES_PER_PIXEL if self.multimodal else 0
        self._inflight_bytes = (self.max_bytes + decoded) * max(self.depth, workers, multimodal_workers)
        self._inflight_bytes += buffers + self._worker_bytes
        for sid, stream in local.items():
            if type(stream) is not Stream:
                continue
            if not producer:
                self._reasons[sid] = "non_producer"
                continue
            reason = reasons[sid]
            audit_media = (
                not (normal_workers or multimodal_workers)
                and stream.config.resolution_policy is not None
                and stream.config.remote is None
                and type(stream.source) in (IndexedSource, BundleSource)
            )
            if allow_offline and (sid in offline_text or audit_media):
                self._offline_counts[sid] = []
                for i in range(workers):
                    cpu = slice_for_worker(normal_cpus, i, workers)[0] if normal_workers else None
                    n = len(_OFFLINE_KEYS)
                    counts = context.RawArray("q", n) if normal_workers else [0] * n
                    self._offline_counts[sid].append(counts)
                    offline.setdefault(cpu, {})[sid] = getattr(cfg, "pad_id", 0), counts, pins.get(sid)
            handoff = (
                normal_workers and multimodal_workers and sid in self.split_candidates
                and stream.config.data_type == "messages" and stream.config.remote is None
                and type(stream.source) in (IndexedSource, BundleSource)
            )
            if (reason and not handoff) or not self._ranks:
                self._reasons[sid] = reason or "unknown_host_partition"
                continue
            # The producer owns image handoffs even when a peer decodes.
            # Debit a single slot in the same rank-wide residency budget.
            readers = 1 if handoff else workers
            slots = self._ranks * readers
            self._counters[sid] = []
            for i in range(readers):
                # Each process owns its entries. Only observations and the
                # current allowance cross the spawn boundary.
                cpu = slice_for_worker(normal_cpus, i, readers)[0] if normal_workers and not handoff else None
                size = len(_RESIDENCY_KEYS)
                counters = context.RawArray("q", size) if cpu is not None else [0] * size
                # Keep the rank in the low-order residue even if the actual
                # number of workers varies by rank after CPU-domain trimming.
                self._residency.setdefault(cpu, {})[sid] = rank + i * self._ranks, slots, counters
                self._counters[sid].append(counters)
        self._inline_records = _windows(local, self._residency.get(None, {}), offline.get(None, {}))
        self._trim_pending = {cpu: context.RawArray("b", 1) if normal_workers else [0] for cpu in self._residency}

        # A pinned worker reopens the same verified reader it will actually use.
        # Never serialize JSONL offsets (or a second tokenizer) alongside the pins.
        pinned_cfg = cfg if cfg.pinned else None
        if pinned_cfg is None and getattr(cfg, "index_refs", ()) and (normal_workers or multimodal_workers):
            pinned_cfg = replace(
                cfg,
                processors=[_LoadedProcessor(a.tokenizer) for a in local.values()],
                pinned=tuple(a.identity for a in local.values()),
                pinned_logical=tuple(getattr(a.source, "logical", None) for a in local.values()),
            )

        # Only an unpinned, serialized processor needs an extra cross-process
        # fingerprint. Inline execution reuses the already verified object.
        keys = None
        if pinned_cfg is None and (normal_workers or multimodal_workers):
            keys = [processor_key(a.tokenizer) for a in local.values()]

        self._pool_bindings = {}

        def make_pool(worker_cpus, workers):
            slot = (context.Lock(), context.Value("i", 0), workers)
            self._slots.append(slot)
            # Lazy workers report the verified TIDs once. No per-task probes
            # or rank collectives are needed for a monitoring snapshot.
            name = "tokenize" if worker_cpus is normal_cpus else "multimodal"
            coverage = context.Array("i", 3)
            self._pool_bindings[name] = coverage
            return ProcessPoolExecutor(
                workers,
                mp_context=context,
                initializer=_init,
                initargs=(
                    local if pinned_cfg is None else None,
                    worker_cpus,
                    keys,
                    pinned_cfg,
                    slot,
                    self._residency,
                    self._trim_pending,
                    offline if worker_cpus is normal_cpus else None,
                    self.launcher_cpus,
                    self.training_cpus,
                    coverage,
                ),
            )

        self.pool = None
        self.multimodal_pool = None
        try:
            if normal_workers:
                self.pool = make_pool(normal_cpus, normal_workers)
            if multimodal_workers:
                self.multimodal_pool = make_pool(multimodal_cpus, multimodal_workers)
        except BaseException:
            for pool in (self.pool, self.multimodal_pool):
                if pool is not None:
                    pool.shutdown(cancel_futures=True)
            raise
        if self.pool is None and self.multimodal_pool is not None:
            self.pool = self.multimodal_pool
        self.split_enabled = (
            self.pool is not None and self.multimodal_pool is not None and self.pool is not self.multimodal_pool
        )
        self.split_streams = self.split_candidates if self.split_enabled else frozenset()
        self._last_budget_check = time.monotonic()
        with _budget_lock:
            _active_readers.add(self)
            _rebalance()

    def reserve_step_buffers(self, size: int) -> None:
        """Charge both CPU slots once, after all producers agree to look ahead."""
        if size > self.max_step_bytes:
            raise ValueError("insufficient host memory for Grain lookahead")
        with _budget_lock:
            extra = 2 * max(0, size - self._step_bytes)
            self._step_bytes = max(self._step_bytes, size)
            self._worker_bytes += extra
            self._inflight_bytes += extra
            _rebalance()

    def _refresh_budget(self, *, force=False):
        if self._residency and (force or time.monotonic() - self._last_budget_check >= 1):
            self._last_budget_check = time.monotonic()
            with _budget_lock:
                _rebalance()

    def prepare_rows(self, cfg, seq_len, *, target):
        """Bind complete natural-order epochs only on the local inline producer."""
        from titaninfra.planning.inputs import InputPlan

        if not self._inline_records or self.pool is not None:
            return
        self._refresh_budget(force=True)
        _trim_windows(self._inline_records, self._trim_pending.get(None))
        for sid, window in self._inline_records.items():
            stream = self.local[sid]
            if (
                self._ranks != 1
                or window.counters is None
                or cfg.validation
                or not self._prepare_epochs
                or not len(stream.source)
            ):
                window.drop_prepared("published_rows" if window.store is not None else "unsupported_delivery")
                continue
            estimate = InputPlan.prepared_row_bytes(
                stream.config,
                source_records=len(stream.source),
                seq_len=seq_len,
                steps=cfg.steps,
                target=target,
                mode=cfg.mode,
                budget_policy=cfg.budget_policy,
                shuffle=cfg.shuffle,
                streams=cfg.streams,
            )
            if estimate is None:
                window.drop_prepared("streaming_schedule")
                continue
            if stream.config.data_type == "text":
                # No up-front scan. The planner's own repeated deliveries
                # supply the real cuts, document spans and admission proof.
                from titaninfra.data.grain_materialization import TextEpoch

                if window.prepared is not None and window.prepared_pad == cfg.pad_id:
                    continue
                window.drop_prepared("awaiting_text_reuse")
                window.text_epoch = TextEpoch(estimate)
                window.prepared_pad = cfg.pad_id
                window.delivery_bytes = self.max_bytes
                continue
            try:
                self._prepare_stream(stream, window, seq_len, cfg.pad_id, estimate)
            except _CannotPrepare as exc:
                window.drop_prepared(str(exc))

    def _prepare_stream(self, stream, window, size, pad, estimate):
        from titaninfra.data.grain_materialization import build_rows

        stream.check_config()
        stream.source._verify_snapshot()
        binding = window.bind(stream, size, resident=True)
        if binding is None:
            raise _CannotPrepare("unsupported_encoder")

        # Each message contributes at least two tokens. Bound both the raw
        # projection and its decoded charge so even a multi-window delivery
        # fits the original per-row budget after the normal job pre-charge.
        docs = 1 if stream.rule == "no_pack" else min(len(stream.source), (size + 1) // 2)
        per_document = (self.max_bytes - _payload_bytes(docs, size)) // docs
        if per_document <= 0:
            raise _CannotPrepare("worker_budget")
        if window.prepared is not None:
            if window.prepared_pad == pad and window.per_document <= per_document:
                return
            window.drop_prepared("delivery_budget_or_padding_changed")
        if estimate > window.counters[_LIMIT]:
            raise _CannotPrepare("insufficient_headroom")
        window.trim(estimate)
        pending = None
        fetch = None
        if window.store is not None and window.store.layout is not None and window.offline_pad == pad:
            pending = {}
            fetch = partial(window.fetch_offline, stream, size, pending)
        process = partial(_prepare_document, window, stream, per_document, pending)

        def read(req, seq_len):
            self._refresh_budget()
            if window.counters[_LIMIT] - window.counters[_USED] < estimate:
                raise _CannotPrepare("budget_pressure")
            try:
                return stream._read(req, seq_len, admit=Admission(per_document, self.max_pixels), process=process)
            except ValueError as exc:
                # The conservative per-document limit may be smaller than
                # the real row allowance. Only streaming can decide that case.
                if docs > 1 and str(exc).endswith(
                    (
                        "raw JSONL bytes budget",
                        "raw projected bytes budget",
                        "raw Parquet group budget",
                        "raw bytes or pixels budget",
                    )
                ):
                    raise _CannotPrepare("worker_budget") from exc
                raise

        pool = build_rows(stream, size, pad, read=read, budget=estimate, fetch=fetch)
        if pool is None:
            raise _CannotPrepare("incomplete_or_oversized")
        stream.check_config()
        stream.source._verify_snapshot()
        if _record_binding(stream, size) != binding:
            raise _CannotPrepare("processor_changed")
        if pool.size_bytes > window.counters[_LIMIT] - window.counters[_USED]:
            raise _CannotPrepare("budget_pressure")
        # Subsequent probes use the prepared documents, not a second token copy.
        window.clear_records()
        window.prepared = pool
        window.prepared_pad = pad
        window.per_document = per_document
        window.row_reason = "prepared_epoch"

    def _record_stats(self, sid, stream):
        if self._closed_cache is not None:
            return self._closed_cache[sid].copy()
        groups = self._counters.get(sid, ())
        snapshot = {key: sum(row[i] for row in groups) for i, key in enumerate(_RESIDENCY_KEYS)}
        offline = self._offline_counts.get(sid, ())
        snapshot.update({key: sum(row[i] for row in offline) for i, key in enumerate(_OFFLINE_KEYS)})
        # A worker that has not run since a rebalance can still hold its old
        # entries. Measure the excess per worker, even if another slot is empty.
        window = self._inline_records.get(sid)
        pool = window.prepared if window is not None else None
        prepared = pool.size_bytes if pool is not None else 0
        pending = window.text_epoch.size_bytes if window is not None and window.text_epoch is not None else 0
        snapshot["resident_bytes"] += pending
        snapshot["pending_eviction_bytes"] = sum(
            max(0, row[_USED] + prepared + pending - row[_LIMIT]) for row in groups
        )
        count = len(stream.source)
        retained = snapshot["records"]
        coverage = "none" if not retained else "full" if retained == count else "partial"
        if snapshot["pending_eviction_bytes"]:
            reason = "pending_eviction"
        elif pool is not None:
            reason = "prepared_rows"
        elif not snapshot["capacity_bytes"]:
            reason = self._reasons.get(sid, "no_headroom")
        elif coverage == "full":
            # Cumulative evictions can predate a full refill.
            reason = "full_coverage"
        elif snapshot["oversized"] or snapshot["evictions"]:
            reason = "entry_too_large" if snapshot["oversized"] else "evicted"
        else:
            reason = "partial_coverage" if retained else "no_reuse_yet"
        return dict(
            coverage=coverage,
            reason=reason,
            source_records=count,
            materialization="preload" if pool is not None else "streaming",
            materialization_reason=window.row_reason if window is not None else self._reasons.get(sid, "worker_pool"),
            prepared_rows=len(pool) if pool is not None else 0,
            prepared_bytes=prepared,
            row_hits=window.row_hits if window is not None else 0,
            row_deliveries=self._row_deliveries[sid],
            row_evictions=window.row_evictions if window is not None else 0,
            **snapshot,
        )

    def _bounded(self, jobs):
        for job in jobs:
            sid, req, size, pad = job[:4]
            length = len(req) if pad is None else len(req.spans)
            if pad is None and len(job) > 4:
                length = sum(map(len, job[4]))
            patches = 0 if pad is None else req.row.visual_patches
            # The pre-charge and the real admission call share the same
            # budget.py charge so one image costs the same on both sides.
            if patches:
                family = image_family(self.local[sid].config)
                media_bytes, pixel_charge = image_charge_from_patches(patches, family)
            else:
                media_bytes = pixel_charge = 0
            bytes_charge = _payload_bytes(length, size) + media_bytes
            if bytes_charge > self.max_bytes or pixel_charge > self.max_pixels:
                with self._stats_lock:
                    self._stats["budget"]["jobs_rejected"] += 1
                    rejections = self._stats["rejections"]
                    rejections["worker payload budget"] = rejections.get("worker payload budget", 0) + 1
                raise ValueError("worker payload budget")
            with self._stats_lock:
                budget = self._stats["budget"]
                budget["jobs_admitted"] += 1
                budget["bytes_charged"] += bytes_charge
                budget["pixels_charged"] += pixel_charge
            yield (*job, (self.max_bytes - bytes_charge, self.max_pixels - pixel_charge))

    def _record_submit(self, kind, stage):
        with self._stats_lock:
            buckets = (self._stats["tasks"][kind], self._stage_stats(stage))
            for bucket in buckets:
                bucket["submitted"] += 1
                bucket["in_flight"] += 1
                if bucket["in_flight"] > bucket["peak_in_flight"]:
                    bucket["peak_in_flight"] = bucket["in_flight"]
            pool = self._stats["pools"][_pool_key_for(kind)]
            pool["in_flight"] += 1
            if pool["in_flight"] > pool["peak_in_flight"]:
                pool["peak_in_flight"] = pool["in_flight"]

    def _record_finish(self, kind, stage, started, exc=None, *, cancelled=False):
        elapsed = max(0.0, time.perf_counter() - started)
        reason = None if exc is None else _rejection_reason(exc)
        with self._stats_lock:
            for bucket in (self._stats["tasks"][kind], self._stage_stats(stage)):
                bucket["in_flight"] = max(0, bucket["in_flight"] - 1)
                if cancelled:
                    bucket["cancelled"] += 1
                    continue
                if exc is not None:
                    bucket["failed"] += 1
                    bucket["rejections"][reason] = bucket["rejections"].get(reason, 0) + 1
                else:
                    bucket["completed"] += 1
                bucket["total_seconds"] += elapsed
                if elapsed > bucket["max_seconds"]:
                    bucket["max_seconds"] = elapsed
            if exc is not None and not cancelled:
                rejections = self._stats["rejections"]
                rejections[reason] = rejections.get(reason, 0) + 1
            pool = self._stats["pools"][_pool_key_for(kind)]
            pool["in_flight"] = max(0, pool["in_flight"] - 1)

    def _stage_stats(self, stage):
        stages = self._stats["stages"]
        if stage not in stages:
            stages[stage] = _blank_task_stats()
        return stages[stage]

    def _record_pending(self, delta):
        with self._stats_lock:
            prefetch = self._stats["prefetch"]
            prefetch["pending"] = max(0, prefetch["pending"] + delta)
            if prefetch["pending"] > prefetch["peak_pending"]:
                prefetch["peak_pending"] = prefetch["pending"]

    def _record_wait(self, started):
        elapsed = max(0.0, time.perf_counter() - started)
        with self._stats_lock:
            wait = self._stats["wait"]
            wait["calls"] += 1
            wait["total_seconds"] += elapsed

    @staticmethod
    def _snapshot_bucket(bucket):
        finished = bucket["completed"] + bucket["failed"]
        return {
            "submitted": bucket["submitted"],
            "completed": bucket["completed"],
            "failed": bucket["failed"],
            "cancelled": bucket["cancelled"],
            "in_flight": bucket["in_flight"],
            "peak_in_flight": bucket["peak_in_flight"],
            "total_seconds": bucket["total_seconds"],
            "mean_seconds": bucket["total_seconds"] / finished if finished else 0.0,
            "max_seconds": bucket["max_seconds"],
            "rejections": dict(bucket["rejections"]),
        }

    def stats(self):
        """Return a snapshot of task timings, in-flight peaks, rejections and budget."""
        with self._stats_lock:
            tasks = {kind: self._snapshot_bucket(value) for kind, value in self._stats["tasks"].items()}
            stages = {name: self._snapshot_bucket(value) for name, value in self._stats["stages"].items()}
            pools = {name: dict(value, cpus=list(value["cpus"])) for name, value in self._stats["pools"].items()}
            for name, coverage in self._pool_bindings.items():
                started, verified, observed = coverage[:]
                pools[name].update(started_workers=started, verified_threads=verified, observed_threads=observed)
            rejections = dict(self._stats["rejections"])
            budget = dict(self._stats["budget"])
            cache = {
                sid: self._record_stats(sid, stream) for sid, stream in self.local.items() if type(stream) is Stream
            }
            for key in (*_RESIDENCY_KEYS, "pending_eviction_bytes", *_PREPARED_KEYS, *_OFFLINE_KEYS):
                budget["cache_" + key] = sum(snapshot[key] for snapshot in cache.values())
            prefetch = dict(self._stats["prefetch"])
            wait = dict(self._stats["wait"])
        wait["mean_seconds"] = wait["total_seconds"] / wait["calls"] if wait["calls"] else 0.0
        finished = sum(bucket["completed"] + bucket["failed"] for bucket in tasks.values())
        failed = sum(bucket["failed"] for bucket in tasks.values())
        stats = {
            "pools": pools,
            "tasks": tasks,
            "stages": stages,
            "rejections": rejections,
            "rejection_rate": failed / finished if finished else 0.0,
            "budget": budget,
            "cache": cache,
            "prefetch": prefetch,
            "wait": wait,
        }
        if self.shared_decode is not None:
            stats["shared_decode"] = self.shared_decode.stats()
        return stats

    def _pool_for(self, kind):
        """Return the worker pool bound to a CPU task kind, never a stream id."""
        if kind == TASK_TOKENIZE:
            return self.pool
        if kind in (TASK_DECODE, TASK_MULTIMODAL_LEGACY):
            return self.multimodal_pool
        raise ValueError(f"unknown CPU task kind: {kind!r}")

    def _submit(self, kind, fn, *args):
        pool = self._pool_for(kind)
        if pool is None:
            raise ValueError(f"missing worker pool for {kind} task")
        stage = getattr(fn, "__name__", str(fn))
        started = time.perf_counter()
        self._record_submit(kind, stage)
        try:
            future = pool.submit(fn, *args)
        except BaseException as exc:
            self._record_finish(kind, stage, started, exc)
            raise
        return _TrackedFuture(future, self, kind, stage, started)

    def submit_local(self, task: ImageTask) -> Future:
        """Queue one image on the same pool for local work or an idle peer."""
        return self._submit(TASK_DECODE, _split_image_run, None, task)._future

    def _submit_pending(self, job):
        """Decompose a stream job into typed CPU tasks and submit them by kind."""
        stream = self.local[job[0]]
        if job[0] in self.split_streams:
            # The parent reads the window once and charges the budget once;
            # both stages share those rows.
            sid, req, size, pad, flags, limits, groups = _split_job_parts(job)
            image_costs = {}
            windows = _prepare_split_windows(stream, groups, limits, size, image_costs=image_costs)
            text = self._submit(TASK_TOKENIZE, _split_text_run, None, job, windows)
            try:
                _trim_windows(self._inline_records, self._trim_pending.get(None))
                images = _SplitImages(stream, job, windows, self._inline_records.get(sid), image_costs=image_costs)
                return _SplitPending(job, text, images)
            except BaseException:
                text.cancel()
                raise
        kind = TASK_MULTIMODAL_LEGACY if job[0] in self.multimodal else TASK_TOKENIZE
        return self._submit(kind, _run, None, job)

    def _resolve_pending(self, item):
        if isinstance(item, _SplitPending):
            return item.finish.result()
        return item.result()

    @staticmethod
    def _cancel_pending(item):
        if isinstance(item, _SplitPending):
            item.text.cancel()
            if item.finish is not None:
                item.finish.cancel()
        else:
            item.cancel()

    def ordered(self, jobs):
        self._refresh_budget()
        jobs = self._bounded(jobs)
        if self.pool is None and self.multimodal_pool is None:
            probing = False
            for job in jobs:
                stream = self.local[job[0]]
                kind = TASK_MULTIMODAL_LEGACY if job[0] in self.multimodal else TASK_TOKENIZE
                started = time.perf_counter()
                self._record_submit(kind, "_run")
                try:
                    window = _job_window(self._inline_records, self._trim_pending.get(None), stream, job)
                    if job[3] is None and not probing:
                        # One bounded handoff for ordinary no_pack text. Never
                        # throw out another stream's reusable entries for it.
                        probing = True
                        self._inline_text = None
                        if window is None and kind == TASK_TOKENIZE and (binding := _text_binding(stream)) is not None:
                            self._inline_text = _TextWindow(
                                min(self.max_bytes, _INLINE_TEXT_BYTES), stream=stream, binding=binding, size=job[2]
                            )
                    window = window or self._inline_text
                    result = _run(self.local, job, window) if window is not None else _run(self.local, job)
                except BaseException as exc:
                    self._record_finish(kind, "_run", started, exc)
                    raise
                self._record_finish(kind, "_run", started)
                if job[3] is not None:
                    self._row_deliveries[job[0]] += 1
                yield result
            return
        pending = deque()
        ready = deque()
        active = {}
        capacity = self.worker_counts["multimodal"]
        submit = self.submit_local
        if self.shared_decode is not None and self.shared_decode.capacity:
            capacity = self.shared_decode.capacity
            submit = self.shared_decode.submit

        def refill():
            # Window prefetch controls retained rows. Available decode
            # slots independently bound image tasks across all windows.
            while ready and len(active) < capacity:
                images = ready[0]
                # Protect the oldest delivery. Spare slots can start larger
                # ready work from any stream in the same bounded window.
                oldest = pending[0][0]
                if len(ready) > 1 and not (isinstance(oldest, _SplitPending) and oldest.image is images):
                    if all(window.next_pixels() for window in ready):
                        images = max(ready, key=_SplitImages.next_pixels)
                task, results = images.tasks.popleft()
                active[submit(task)] = images, results
                if not images.tasks:
                    ready.remove(images)

        def refill_until(target: _TrackedFuture | None = None):
            # When the next delivery blocks on the text pool, keep servicing
            # decode completions. Exit as soon as that delivery can advance.
            while active:
                if target is not None and not ready:
                    break
                if target is not None and target._future.done():
                    # The row can already be delivered. Reclaim finished
                    # images without installing more waiters or blocking it.
                    completed = [future for future in active if future.done()]
                else:
                    waiting = active if target is None else (*active, target._future)
                    completed, _ = wait(waiting, return_when=FIRST_COMPLETED)
                for future in completed:
                    if future in active:
                        images, results = active.pop(future)
                        results.append(future.result())
                        images.remaining -= 1
                refill()
                if target is None or target._future.done():
                    break

        def resolve_oldest():
            item, sid = pending[0]
            started = time.perf_counter()
            try:
                if isinstance(item, _SplitPending):
                    while item.image.remaining:
                        refill_until()
                    refill_until(item.text)
                    item.finish = self._submit(
                        TASK_TOKENIZE, _split_finish_run, None, item.job, item.text.result(), item.image.result()
                    )
                    refill_until(item.finish)
                else:
                    refill_until(item)
                result = self._resolve_pending(item)
                if sid is not None and isinstance(result[1], np.ndarray):
                    output, labels, seal = result
                    result = {k: _restore_tensor(v) for k, v in output.items()}, _restore_tensor(labels), seal
            finally:
                self._record_wait(started)
            pending.popleft()
            self._record_pending(-1)
            if sid is not None:
                self._row_deliveries[sid] += 1
            return result

        try:
            for job in jobs:
                item = self._submit_pending(job)
                pending.append((item, job[0] if job[3] is not None else None))
                self._record_pending(1)
                if isinstance(item, _SplitPending) and item.image.tasks:
                    ready.append(item.image)
                    refill()
                if len(pending) == self.depth:
                    yield resolve_oldest()
            while pending:
                yield resolve_oldest()
        finally:
            self._record_pending(-len(pending))
            for future in active:
                future.cancel()
            for item, _ in pending:
                self._cancel_pending(item)

    def close(self):
        if self._closed_cache is not None:
            return
        self._inline_text = None
        if self.shared_decode is not None:
            self.shared_decode.close()
        pools = []
        for pool in (self.pool, self.multimodal_pool):
            if pool is not None and all(pool is not seen for seen in pools):
                pools.append(pool)
        for pool in pools:
            pool.shutdown(cancel_futures=True)
        # Retain only scalar delivery evidence. Capacity and residency are
        # live gauges and must reflect the release of the windows below.
        cache = self.stats()["cache"]
        for row in cache.values():
            row.update(capacity_bytes=0, resident_bytes=0, records=0, pending_eviction_bytes=0, coverage="none")
        self._closed_cache = cache
        self._inline_records.clear()
        with _budget_lock:
            _active_readers.discard(self)
            for group in self._counters.values():
                for counters in group:
                    counters[_LIMIT] = counters[_USED] = counters[_COUNT] = 0
            _rebalance()


@dataclass(frozen=True)
class RemoteStream(Stream):
    group: object = None

    def probe(self, req, seq_len, *, repeats=None):
        return self.group.probe(self.sid, req, seq_len, repeats)


_NCCL_TYPES = tuple(
    t for t in (getattr(dist, "ProcessGroupNCCL", None), getattr(dist, "ProcessGroupNCCL2", None)) if t is not None
)


def require_cpu_gloo(group):
    cpu = torch.device("cpu")
    if (
        group is None
        or cpu not in group._device_types
        or not isinstance(group._get_backend(cpu), dist.ProcessGroupGloo)
    ):
        raise ValueError("CP delivery requires a CPU Gloo backend")


def run_local(group, fn, *args, **kwargs):
    """Keep results on their rank and propagate the first rank's exception."""
    if not getattr(group, "host_only", False):
        # Callers without a dedicated CPU control channel keep their original
        # collective. Never pass a model tensor to an object collective.
        result = []
        group.agree(lambda: result.append(fn(*args, **kwargs)))
        return result[0]
    if group.size == 1:
        return fn(*args, **kwargs)

    # Grain creates full-world Gloo control groups in global rank order.
    # The prefetch thread has its own channel. CP delivery groups are subsets
    # and must never participate in this vote.
    try:
        value = fn(*args, **kwargs)
        error = None
    except Exception as exc:
        error = f"rank {group.rank}: {type(exc).__name__}: {exc}"
    first = torch.tensor(group.rank if error else group.size, dtype=torch.int32, device="cpu")
    dist.all_reduce(first, op=dist.ReduceOp.MIN, group=group.control)
    source = first.item()
    if source != group.size:
        detail = [error if source == group.rank else None]
        dist.broadcast_object_list(detail, src=source, group=group.control, device=torch.device("cpu"))
        raise ValueError(detail[0])
    return value


class Group:
    def __init__(self):
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.size = dist.get_world_size() if dist.is_initialized() else 1
        self.probes = 0
        self.host_only = False
        self.control = None
        self._owned = []

    @staticmethod
    def _needs_host(group):
        devices = group._device_types
        if torch.device("cpu") in devices:
            require_cpu_gloo(group)
            return len(devices) > 1 and dist.get_backend(group) != "gloo"
        if (
            torch.device("cuda") in devices
            and dist.is_nccl_available()
            and isinstance(group._get_backend(torch.device("cuda")), _NCCL_TYPES)
        ):
            return True
        raise ValueError("CP requires an existing CPU Gloo or CUDA NCCL backend")

    def host_group(self, ranks):
        if not dist.is_gloo_available():
            raise ValueError("CP host delivery requires Gloo support")
        group = dist.new_group(ranks=list(ranks), backend="gloo")
        if self.rank in ranks:
            self._owned.append(group)
        return group

    def close(self):
        while self._owned:
            dist.destroy_process_group(self._owned.pop())

    def broadcast(self, value=None):
        box = [value]
        if self.size > 1:
            dist.broadcast_object_list(
                box, src=0, group=self.control, device=torch.device("cpu") if self.host_only else None
            )
        return box[0]

    def collect(self, fn):
        if self.size == 1:
            return [fn()]
        try:
            packet = (None, fn())
        except Exception as exc:
            packet = (f"rank {self.rank}: {type(exc).__name__}: {exc}", None)
        packets = [None] * self.size
        dist.all_gather_object(packets, packet, group=self.control)
        for error, _ in packets:
            if error:
                raise ValueError(error)
        return [v for _, v in packets]

    def agree(self, fn):
        values = self.collect(fn)
        if any(v != values[0] for v in values):
            raise ValueError("DP disagreement")
        return values[0]

    def leader(self, fn):
        if self.size == 1:
            return fn()
        if self.rank == 0:
            try:
                result = fn()
            except Exception as exc:
                self.broadcast(("error", f"{type(exc).__name__}: {exc}"))
                raise
            self.broadcast(("result", result))
            return result
        while True:
            kind, payload = self.broadcast()
            if kind == "result":
                return payload
            if kind == "error":
                raise ValueError(payload)
            try:
                self._pieces(*payload)
            except ValueError:
                # Leader observes the same collective error and terminates the command.
                continue

    def _pieces(self, sid, req, size, repeats=None):
        def local():
            owner = (self.rank - req[0].ordinal - req[0].epoch) % self.size
            start = len(req) * owner // self.size
            end = len(req) * (owner + 1) // self.size
            self.probes += end - start
            width = _PROBE_PIECE_ROWS
            offsets = range(start, end, width)
            jobs = ((sid, req[i : min(i + width, end)], size, None) for i in offsets)
            if repeats is not None:
                jobs = ((*job, repeats[i : min(i + width, end)]) for i, job in zip(offsets, jobs, strict=True))
            return tuple(d for chunk in self.workers.ordered(jobs) for d in chunk)

        return self.collect(local)

    def probe(self, sid, req, size, repeats=None):
        self.broadcast(("probe", (sid, req, size, repeats)))
        pieces = self._pieces(sid, req, size, repeats)
        offset = (req[0].ordinal + req[0].epoch) % self.size
        docs = tuple(d for chunk in pieces[offset:] + pieces[:offset] for d in chunk)
        expected = req if repeats is None else (x for group in repeats for x in group)
        for x, d in zip(expected, docs, strict=True):
            if (
                type(d) is not Probe
                or x != d.occurrence
                or len(d.digest) != 64
                or not 0 <= d.first <= d.labels <= d.length
                or d.patches < 0
                or bool(d.reason) == bool(d.length)
                or not d.valid_cuts(
                    continuous_interleaved=self.workers.local[sid].continuous_interleaved, seq_len=size
                )
            ):
                raise ValueError("invalid native descriptor")
        return docs
