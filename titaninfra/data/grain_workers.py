"""Bounded rank-local CPU work and ordered DP probe rendezvous."""

import inspect
import json
import logging
import multiprocessing
import os
import threading
import time
from collections import Counter, deque
from concurrent.futures import CancelledError, ProcessPoolExecutor
from dataclasses import dataclass, field
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import pyarrow as pa
import torch
import torch.distributed as dist

from titaninfra.data.budget import (
    BYTES_PER_PIXEL,
    image_charge_from_patches,
    image_charge_from_tokens,
    resolve_pipe_budgets,
)
from titaninfra.data.cpu_affinity import (
    RankCpuPlan,
    bind_current_thread,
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
    Occurrence,
    SplitImageResult,
    SplitTextResult,
    _business_id,
    _validate_projection,
    _validate_window_args,
    image_dimensions,
    image_family,
    split_finish_window,
    split_image_row,
    split_interleaved_finish,
    split_interleaved_image_row,
    split_interleaved_text_row,
    split_text_row,
    unsupported_media_reason,
)
from titaninfra.data.grain_packing import Probe, Stream, digest, document_requests
from titaninfra.data.grain_sources import IndexedSource, RawRow
from titaninfra.data.multimodal.image_processor import estimate_image_tokens

_PROBE_PIECE_ROWS = 4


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


def _open_stream(c):
    from titaninfra.data.grain_records import Records, read
    from titaninfra.data.grain_records import inspect as inspect_records

    if c.remote is not None:
        return IndexedSource.from_stream(c)
    if (Path(c.local) / "manifest.json").is_file():
        records = read(c.local, stream_id=c.resolve_stream_id(), split=c.split)
        if records.split != c.split or (
            records._assets is not None and (c.resolution_policy is None or c.data_type != "text")
        ):
            raise ValueError("bundle split or media mismatch")
        source = BundleSource(records)
    elif c.resolution_policy is not None:
        return IndexedSource.from_stream(c)
    else:
        source = IndexedSource.from_stream(c)
        fmt = "jsonl" if source._json is not None else "lance" if source._version is not None else "parquet"
        records = Records(source, fmt, c.split, c.resolve_stream_id())
    source.logical = inspect_records(records).digest
    return source


def streams(cfg):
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
        if key != processor_key(factory()):
            raise ValueError("unstable processor")
        a = Stream(c, _open_stream(c), processor, digest((assets, key)))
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
        if config.data_type == "messages":
            messages = data.get(config.messages_key)
            if isinstance(messages, str):
                try:
                    messages = json.loads(messages)
                except json.JSONDecodeError:
                    return AdmissionVerdict.ok()
            if policy is not None and image_family(config) == "inkling2_loop" and isinstance(messages, list):
                from titaninfra.data.multimodal.image_processor import sft_images_of
                from titaninfra.data.sft.message_converter import to_ir_messages

                normalized = to_ir_messages(messages, family="inkling2_loop")
                return self._charge_images(sft_images_of({"messages": normalized}, strict=True), config)
            if policy is not None and image_family(config) == "kimi_vl":
                from titaninfra.data.grain_documents import kimi_chat_images
                from titaninfra.data.schema import InvalidSampleError

                try:
                    images = kimi_chat_images(messages, thinking=config.family == THINKING_2506)
                except InvalidSampleError:
                    return AdmissionVerdict.ok()
                return self._charge_images(images, config)
            return AdmissionVerdict.ok()
        if policy is None:
            return AdmissionVerdict.ok()
        if "text_segments" in data:
            images = data.get("images")
        else:
            media = data.get("media")
            images = [m.get("media_bytes") for m in media if isinstance(m, dict)] if isinstance(media, list) else None
        if not isinstance(images, list):
            return AdmissionVerdict.ok()
        return self._charge_images(images, config)

    def _charge_image_work(self, media_bytes: int, media_pixels: int) -> AdmissionVerdict:
        self.pixels_charged += media_pixels
        self.bytes_charged += media_bytes
        self.pixels -= media_pixels
        self.remaining -= media_bytes
        if self.remaining < 0 or self.pixels < 0:
            self.rejections["raw or resized media budget"] += 1
            return AdmissionVerdict.abort("raw or resized media budget")
        return AdmissionVerdict.ok()

    def _charge_images(self, images, config) -> AdmissionVerdict:
        budget = getattr(config, "image_budget", None)
        decoded_images = 0
        policy = config.resolution_policy
        family = image_family(config)
        for raw in images:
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
                tokens = estimate_image_tokens(
                    w, h, family=family, min_pixels=policy.min_pixels, max_pixels=policy.max_pixels
                )
                verdict = self._charge_image_work(*image_charge_from_tokens(tokens, family))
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
    pool. The two results merge in sample order.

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
    if getattr(strategy, "value", strategy) != "full_sample":
        return False
    return True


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


def admit_window(source, config, rows, budget) -> tuple[dict, int]:
    """Charge one window against the budget and report a fatal overflow.

    Both the serial path and the split path go through this function, so the
    two can never disagree about how much a window costs. Returns
    ``(rows, fatal_count)``; a fatal count means the budget cannot admit
    more and the caller must stop the window.
    """
    reasons: dict[int, str] = {}
    fatal = 0
    for row in rows:
        verdict = budget.admit(row.data, config)
        if verdict.admitted:
            continue
        if verdict.fatal:
            fatal += 1
        else:
            reasons[row.index] = verdict.reason or "rejected"
    return reasons, fatal


def _prepare_split_windows(original, groups, limits, seq_len):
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
        rejected, fatal = admit_window(original.source, original.config, rows, budget)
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
                group_results.append(
                    SplitTextResult(
                        occurrence, _business_id(row.data), pre_error=pack_error(DocumentRejected(reason))
                    )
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


def _split_image_run(local, job, windows):
    """Decode the images of every window the parent already read."""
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
                group_results.append(
                    SplitImageResult(occurrence, error=pack_error(DocumentRejected(reason)))
                )
                continue
            if _is_interleaved(original.config):
                group_results.append(
                    split_interleaved_image_row(row, occurrence, original.config)
                )
            else:
                group_results.append(split_image_row(row, occurrence, original.config, size))
        results.append(group_results)
    return results


def _split_finish_interleaved_run(
    original, job, req, groups, size, pad, flags, limits, text_results, image_results
):
    """Merge the two sides of structured interleaved rows, row by row."""
    outcome_groups = []
    for (occs, text_group, image_group) in zip(groups, text_results, image_results, strict=True):
        if len(text_group) != len(occs) or len(image_group) != len(occs):
            raise ValueError("native occurrence drift")
        outcomes = []
        for text_result, image_result in zip(text_group, image_group, strict=True):
            outcomes.append(
                split_interleaved_finish(
                    original.config,
                    original.tokenizer,
                    text_result.occurrence,
                    text_result.business_id,
                    text_result,
                    image_result,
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
    """Two concurrent preparation futures plus the later join future."""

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


def _init(local, cpus, keys, pinned_cfg=None, slot=None):
    global _local
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    bind_current_thread(_worker_binding(cpus, slot))
    os.environ["RAYON_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if pinned_cfg is not None:
        streams(pinned_cfg)
    if keys != [processor_key(a.tokenizer) for a in local.values()]:
        raise ValueError("worker processor drift")
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    _local = local


def _run(local, job):
    sid, req, size, pad, *flags, limits = job
    original = (local or _local)[sid]
    a = BoundedStream(
        original.config, original.source, original.tokenizer, original.assets, original.mix_weight, Admission(*limits)
    )
    if pad is None:
        return a.probe(req, size, repeats=flags[0]) if flags else a.probe(req, size)
    return a.materialize(req, size, pad_id=pad, sealed=True, blocks=bool(flags and flags[0]))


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
    __slots__ = ("_future", "_workers", "_kind", "_stage", "_started", "_finished", "_lock")

    def __init__(self, future, workers, kind, stage, started):
        self._future = future
        self._workers = workers
        self._kind = kind
        self._stage = stage
        self._started = started
        self._finished = False
        self._lock = threading.Lock()
        if hasattr(future, "add_done_callback"):
            future.add_done_callback(self._on_done)

    def _finish(self, exc=None, *, cancelled=False):
        with self._lock:
            if self._finished:
                return
            self._finished = True
        self._workers._record_finish(self._kind, self._stage, self._started, exc, cancelled=cancelled)

    def _on_done(self, future):
        try:
            future.result()
        except CancelledError:
            self._finish(cancelled=True)
        except BaseException as exc:
            self._finish(exc)
        else:
            self._finish()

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
    def __init__(self, local, cfg, cpus):
        if type(cfg.num_workers) is not int or cfg.num_workers < 0:
            raise ValueError("invalid worker count")
        if cfg.num_workers > len(cpus):
            raise ValueError("num_workers exceeds rank CPU domain")
        self.local = local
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
        self.split_candidates = frozenset(
            sid for sid, stream in local.items() if _is_split_stream(stream.config)
        )
        stream_kinds = {sid: _stream_task_kinds(stream.config) for sid, stream in local.items()}
        all_kinds = {kind for kinds in stream_kinds.values() for kind in kinds}
        has_decode = TASK_DECODE in all_kinds or TASK_MULTIMODAL_LEGACY in all_kinds
        has_text_stream = any(kinds == (TASK_TOKENIZE,) for kinds in stream_kinds.values())
        has_tokenize = TASK_TOKENIZE in all_kinds
        if has_tokenize and has_decode and not has_text_stream and len(cpus) < 2:
            has_tokenize = False
        reserve = max(1, min(cfg.num_workers, len(cpus) // 2)) if len(cpus) >= 2 else 1
        tokenize_cpus, decode_cpus = split_worker_cpus(
            cpus,
            has_text=has_tokenize,
            has_multimodal=has_decode,
            multimodal_ratio=cfg.multimodal_worker_cpu_ratio,
            min_per_class=reserve,
        )
        normal_cpus, multimodal_cpus = tokenize_cpus, decode_cpus
        self.cpus = tuple(cpus)
        self.normal_cpus = normal_cpus
        self.multimodal_cpus = multimodal_cpus
        self.plan = RankCpuPlan(self.cpus, normal_cpus, multimodal_cpus)
        keys = [processor_key(a.tokenizer) for a in local.values()]
        normal_workers = min(cfg.num_workers, len(normal_cpus)) if cfg.num_workers and normal_cpus else 0
        multimodal_workers = (
            min(cfg.num_workers, len(multimodal_cpus)) if cfg.num_workers and multimodal_cpus else 0
        )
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
            self._stats["pools"][name] = {
                "requested_workers": cfg.num_workers,
                "workers": workers,
                "trimmed": bool(workers and workers < cfg.num_workers),
                "cores": len(pool_cpus),
                "cpus": list(pool_cpus),
                "in_flight": 0,
                "peak_in_flight": 0,
            }
            if workers and workers < cfg.num_workers:
                logger.warning(
                    "trimming %s worker pool from %d to %d processes to match %d bound CPU cores",
                    name,
                    cfg.num_workers,
                    workers,
                    len(pool_cpus),
                )

        context = multiprocessing.get_context("spawn")

        def make_pool(worker_cpus, workers):
            slot = (context.Lock(), context.Value("i", 0), workers)
            self._slots.append(slot)
            return ProcessPoolExecutor(
                workers,
                mp_context=context,
                initializer=_init,
                initargs=(
                    local,
                    worker_cpus,
                    keys,
                    cfg if cfg.pinned else None,
                    slot,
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
            bytes_charge = length * 256 + size * 64 + media_bytes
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
            pools = {
                name: {
                    "requested_workers": value["requested_workers"],
                    "workers": value["workers"],
                    "trimmed": value["trimmed"],
                    "cores": value["cores"],
                    "cpus": list(value["cpus"]),
                    "in_flight": value["in_flight"],
                    "peak_in_flight": value["peak_in_flight"],
                }
                for name, value in self._stats["pools"].items()
            }
            rejections = dict(self._stats["rejections"])
            budget = dict(self._stats["budget"])
            prefetch = dict(self._stats["prefetch"])
            wait = dict(self._stats["wait"])
        wait["mean_seconds"] = wait["total_seconds"] / wait["calls"] if wait["calls"] else 0.0
        finished = sum(bucket["completed"] + bucket["failed"] for bucket in tasks.values())
        failed = sum(bucket["failed"] for bucket in tasks.values())
        return {
            "pools": pools,
            "tasks": tasks,
            "stages": stages,
            "rejections": rejections,
            "rejection_rate": failed / finished if finished else 0.0,
            "budget": budget,
            "prefetch": prefetch,
            "wait": wait,
        }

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

    def _submit_pending(self, job):
        """Decompose a stream job into typed CPU tasks and submit them by kind."""
        stream = self.local[job[0]]
        kinds = _stream_task_kinds(stream.config)
        if self.split_enabled and TASK_DECODE in kinds:
            # The parent reads the window once and charges the budget once;
            # both stages share those rows.
            sid, req, size, pad, flags, limits, groups = _split_job_parts(job)
            windows = _prepare_split_windows(stream, groups, limits, size)
            return _SplitPending(
                job,
                self._submit(TASK_TOKENIZE, _split_text_run, None, job, windows),
                self._submit(TASK_DECODE, _split_image_run, None, job, windows),
            )
        kind = TASK_TOKENIZE if kinds == (TASK_TOKENIZE,) else TASK_MULTIMODAL_LEGACY
        return self._submit(kind, _run, None, job)

    def _resolve_pending(self, item):
        if isinstance(item, _SplitPending):
            if item.finish is None:
                text_exc = image_exc = None
                text_result = image_result = None
                try:
                    text_result = item.text.result()
                except BaseException as exc:
                    text_exc = exc
                try:
                    image_result = item.image.result()
                except BaseException as exc:
                    image_exc = exc
                if text_exc is not None or image_exc is not None:
                    if text_exc is not None:
                        raise text_exc
                    raise image_exc
                item.finish = self._submit(
                    TASK_TOKENIZE, _split_finish_run, None, item.job, text_result, image_result
                )
            return item.finish.result()
        return item.result()

    @staticmethod
    def _cancel_pending(item):
        if isinstance(item, _SplitPending):
            item.text.cancel()
            item.image.cancel()
            if item.finish is not None:
                item.finish.cancel()
        else:
            item.cancel()

    def ordered(self, jobs):
        jobs = self._bounded(jobs)
        if self.pool is None and self.multimodal_pool is None:
            for job in jobs:
                config = self.local[job[0]].config
                kinds = _stream_task_kinds(config)
                kind = TASK_TOKENIZE if kinds == (TASK_TOKENIZE,) else TASK_MULTIMODAL_LEGACY
                started = time.perf_counter()
                self._record_submit(kind, "_run")
                try:
                    result = _run(self.local, job)
                except BaseException as exc:
                    self._record_finish(kind, "_run", started, exc)
                    raise
                self._record_finish(kind, "_run", started)
                yield result
            return
        pending = deque()
        try:
            for job in jobs:
                pending.append(self._submit_pending(job))
                self._record_pending(1)
                if len(pending) == self.depth:
                    item = pending.popleft()
                    self._record_pending(-1)
                    started = time.perf_counter()
                    try:
                        result = self._resolve_pending(item)
                    finally:
                        self._record_wait(started)
                    yield result
            while pending:
                item = pending.popleft()
                self._record_pending(-1)
                started = time.perf_counter()
                try:
                    result = self._resolve_pending(item)
                finally:
                    self._record_wait(started)
                yield result
        finally:
            self._record_pending(-len(pending))
            for item in pending:
                self._cancel_pending(item)

    def close(self):
        pools = []
        for pool in (self.pool, self.multimodal_pool):
            if pool is not None and all(pool is not seen for seen in pools):
                pools.append(pool)
        for pool in pools:
            pool.shutdown(cancel_futures=True)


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
                or tuple(sorted(set(d.cuts))) != d.cuts
                or any(not 0 < c <= d.length for c in d.cuts)
            ):
                raise ValueError("invalid native descriptor")
        return docs
