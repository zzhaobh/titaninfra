"""Bounded rank-local CPU work and ordered DP probe rendezvous."""

import inspect
import json
import multiprocessing
import os
import socket
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import pyarrow as pa
import torch
import torch.distributed as dist

from titaninfra.data.grain_documents import THINKING_2506, DocumentRejected, image_dimensions, image_family
from titaninfra.data.grain_packing import Probe, Stream, digest
from titaninfra.data.grain_sources import IndexedSource, RawRow
from titaninfra.data.multimodal.image_processor import estimate_image_tokens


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


def partition(domains, rank):
    cpus = domains[rank]
    peers = [i for i, v in enumerate(domains) if v == cpus]
    if any(set(v).intersection(cpus) and v != cpus for v in domains):
        raise ValueError("overlapping CPU domains")
    i = peers.index(rank)
    return cpus[len(cpus) * i // len(peers) : len(cpus) * (i + 1) // len(peers)]


def affinity():
    return socket.gethostname(), sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else list(
        range(os.cpu_count() or 1)
    )


@dataclass
class Admission:
    remaining: int
    pixels: int

    def charge(self, value):
        if isinstance(value, dict):
            for k, v in value.items():
                self.charge(k)
                self.charge(v)
        elif isinstance(value, (list, tuple)):
            for v in value:
                self.charge(v)
        elif isinstance(value, bytes):
            self.remaining -= len(value)
        elif isinstance(value, str):
            self.remaining -= len(value) * 4
        else:
            self.remaining -= 8
        if self.remaining < 0 or self.pixels < 0:
            raise ValueError("raw bytes or pixels budget")

    def check(self, data, config):
        self.charge(data)
        policy = config.resolution_policy
        if config.data_type == "messages":
            messages = data.get(config.messages_key)
            if isinstance(messages, str):
                try:
                    messages = json.loads(messages)
                except json.JSONDecodeError:
                    return
            if policy is not None and image_family(config) == "inkling2_loop" and isinstance(messages, list):
                from titaninfra.data.multimodal.image_processor import sft_images_of
                from titaninfra.data.sft.message_converter import to_ir_messages

                normalized = to_ir_messages(messages, family="inkling2_loop")
                self._charge_images(sft_images_of({"messages": normalized}, strict=True), config)
                return
            if policy is not None and image_family(config) == "kimi_vl":
                from titaninfra.data.grain_documents import kimi_chat_images
                from titaninfra.data.schema import InvalidSampleError

                try:
                    images = kimi_chat_images(messages, thinking=config.family == THINKING_2506)
                except InvalidSampleError:
                    return
                self._charge_images(images, config)
                return
            if isinstance(messages, list):
                for message in messages:
                    if not isinstance(message, dict):
                        continue
                    for key in ("blocks", "content"):
                        parts = message.get(key)
                        if isinstance(parts, list) and any(
                            isinstance(part, dict)
                            and (
                                part.get("type") in ("image", "image_url", "input_image", "video", "media")
                                or any(
                                    part.get(k) is not None
                                    for k in ("image", "image_url", "media_bytes", "image_base64")
                                )
                            )
                            for part in parts
                        ):
                            raise ValueError("unsupported encoded message media")
            return
        if policy is None:
            return
        if "text_segments" in data:
            images = data.get("images")
        else:
            media = data.get("media")
            images = [m.get("media_bytes") for m in media if isinstance(m, dict)] if isinstance(media, list) else None
        if not isinstance(images, list):
            return
        self._charge_images(images, config)

    def _charge_images(self, images, config):
        policy = config.resolution_policy
        family = image_family(config)
        for raw in images:
            if isinstance(raw, str):
                raise ValueError("unsupported encoded media")
            try:
                w, h = image_dimensions(raw)
            except DocumentRejected:
                continue
            if family != "inkling2_loop" and max(w, h) > 200 * min(w, h):
                continue
            tokens = estimate_image_tokens(
                w, h, family=family, min_pixels=policy.min_pixels, max_pixels=policy.max_pixels
            )
            resized = tokens * (1600 if family == "inkling2_loop" else 1024)
            self.pixels -= w * h + resized
            self.remaining -= 4 * w * h + 32 * resized
            if self.remaining < 0 or self.pixels < 0:
                raise ValueError("raw or resized media budget")


@dataclass(frozen=True)
class BoundedStream(Stream):
    budget: Admission = None

    def _read(self, req, seq_len):
        return super()._read(req, seq_len, admit=self.budget)


def _init(local, cpus, keys, pinned_cfg=None):
    global _local
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, cpus)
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


class Workers:
    def __init__(self, local, cfg, cpus):
        self.local = local
        self.depth = cfg.prefetch
        self.max_bytes = cfg.max_bytes // (2 * self.depth)
        self.max_pixels = cfg.max_pixels // (2 * self.depth)
        self.pool = (
            ProcessPoolExecutor(
                cfg.num_workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_init,
                initargs=(
                    local,
                    cpus,
                    [processor_key(a.tokenizer) for a in local.values()],
                    cfg if cfg.pinned else None,
                ),
            )
            if cfg.num_workers
            else None
        )

    def _bounded(self, jobs):
        for job in jobs:
            sid, req, size, pad = job[:4]
            length = len(req) if pad is None else len(req.spans)
            if pad is None and len(job) > 4:
                length = sum(map(len, job[4]))
            patches = 0 if pad is None else req.row.visual_patches
            if length * 256 + size * 64 + patches * 8192 > self.max_bytes or patches * 512 > self.max_pixels:
                raise ValueError("worker payload budget")
            yield (*job, (self.max_bytes - length * 256 - size * 64 - patches * 8192, self.max_pixels - patches * 512))

    def ordered(self, jobs):
        jobs = self._bounded(jobs)
        if self.pool is None:
            for job in jobs:
                yield _run(self.local, job)
            return
        pending = deque()
        try:
            for job in jobs:
                pending.append(self.pool.submit(_run, None, job))
                if len(pending) == self.depth:
                    yield pending.popleft().result()
            while pending:
                yield pending.popleft().result()
        finally:
            for future in pending:
                future.cancel()

    def close(self):
        if self.pool:
            self.pool.shutdown(cancel_futures=True)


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
            jobs = ((sid, req[i : min(i + 4, end)], size, None) for i in range(start, end, 4))
            if repeats is not None:
                jobs = ((*job, repeats[i : min(i + 4, end)]) for i, job in zip(range(start, end, 4), jobs, strict=True))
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
