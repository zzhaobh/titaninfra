from __future__ import annotations

import asyncio
import contextvars
import fcntl
import functools
import importlib
import inspect
import json
import logging
import math
import os
import queue
import re
import socket
import sys
import threading
import time
import traceback
import urllib.request
import uuid
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

import psutil

from titaninfra._vllm_version import is_supported_vllm_build


@dataclass(frozen=True)
class ProcessIdentity:
    host: str
    pid: int
    started_at: float

    @classmethod
    def local(cls):
        return cls(socket.gethostname(), os.getpid(), psutil.Process().create_time())


def unavailable(reason):
    return {"available": False, "reason": str(reason)}


def device_snapshot():
    nvml = None
    initialized = False
    try:
        nvml = importlib.import_module("pynvml")
        nvml.nvmlInit()
        initialized = True
        devices = []
        for index in range(nvml.nvmlDeviceGetCount()):
            handle = nvml.nvmlDeviceGetHandleByIndex(index)
            identity = nvml.nvmlDeviceGetUUID(handle)
            if isinstance(identity, bytes):
                identity = identity.decode()
            device = {"gpu_uuid": str(identity), "host": socket.gethostname(), "device_index": index}
            try:
                memory = nvml.nvmlDeviceGetMemoryInfo(handle)
                device.update(available=True, used_bytes=memory.used, free_bytes=memory.free,
                              total_bytes=memory.total)
                device["utilization_percent"] = nvml.nvmlDeviceGetUtilizationRates(handle).gpu
            except Exception as error:
                device.update(unavailable(error))
            devices.append(device)
        return {"available": True, "devices": devices}
    except Exception as error:
        return unavailable(error)
    finally:
        if initialized:
            try:
                nvml.nvmlShutdown()
            except Exception:
                pass


def deduplicate_devices(samples):
    result, seen = [], set()
    for sample in samples:
        key = sample.get("host"), sample.get("gpu_uuid")
        if key[0] and key[1] and key not in seen:
            seen.add(key)
            result.append(sample)
    return result


def host_snapshot(identity=None, *, collect_device=True):
    identity = identity or ProcessIdentity.local()
    result = {"process": asdict(identity), "sample_time": time.time()}
    try:
        process = psutil.Process(identity.pid)
        if process.create_time() != identity.started_at:
            result["cpu"] = unavailable("PID reused: process start time changed")
        else:
            result["cpu"] = {"available": True, "rss_bytes": process.memory_info().rss,
                             "available_bytes": psutil.virtual_memory().available,
                             "cpu_percent": psutil.cpu_percent(interval=None)}
    except (psutil.Error, OSError) as error:
        result["cpu"] = unavailable(error)
    result["device"] = device_snapshot() if collect_device else unavailable("sampled by host owner")
    return result


def _filesystem_snapshot(path):
    """Read capacity for the exact path, without substituting a parent mount."""
    try:
        stats = os.statvfs(path)
        block_size = stats.f_frsize or stats.f_bsize
        total = stats.f_blocks * block_size
        available = stats.f_bavail * block_size
        if block_size <= 0 or not 0 <= available <= total:
            raise ValueError("invalid filesystem capacity")
    except (AttributeError, OSError, ValueError) as error:
        return {"path": str(path), **unavailable(error)}
    return {"path": str(path), "available": True, "available_bytes": available, "total_bytes": total}


def allocator_snapshot(role, *, cuda=None):
    if role != "trainer":
        return unavailable("not a local CUDA training worker")
    if cuda is None:
        torch = sys.modules.get("torch")
        cuda = getattr(torch, "cuda", None)
    if cuda is None or not cuda.is_initialized():
        return unavailable("CUDA not initialized")
    try:
        device = cuda.current_device()
        props = cuda.get_device_properties(device)
        gpu_uuid = getattr(props, "uuid", None)
        stats = cuda.memory_stats(device)
        result = {"available": True, "logical_device": device,
                  "gpu_uuid": str(gpu_uuid) if gpu_uuid is not None else None,
                  "mapping_reason": None if gpu_uuid is not None else "CUDA API has no physical UUID",
                  "peak_scope": "process lifetime; peaks are not reset", "missing_fields": []}
        fields = {"allocated_bytes": "allocated_bytes.all.current",
                  "reserved_bytes": "reserved_bytes.all.current",
                  "peak_allocated_bytes": "allocated_bytes.all.peak",
                  "peak_reserved_bytes": "reserved_bytes.all.peak",
                  "allocation_retries": "num_alloc_retries", "ooms": "num_ooms"}
        for key, source in fields.items():
            if source in stats:
                result[key] = stats[source]
            else:
                result["missing_fields"].append(key)
        return result
    except Exception as error:
        return unavailable(error)


class HostSampler:
    def __init__(self, collect, *, interval=5.0, capacity=32, consume=None):
        if interval <= 0 or not math.isfinite(interval) or capacity < 1:
            raise ValueError("sampler interval and capacity must be positive and bounded")
        self.collect, self.consume = collect, consume
        self.interval = interval
        self.queue = queue.Queue(maxsize=capacity)
        self.stop = threading.Event()
        self.thread = None
        self.dropped = 0
        self.error_count = 0
        self.first_error = None
        self.latest_error = None
        self.health_lock = threading.Lock()

    def health(self):
        with self.health_lock:
            return {"available": self.error_count == 0 and self.dropped == 0,
                    "dropped_samples": self.dropped, "error_count": self.error_count,
                    "first_error": self.first_error, "latest_error": self.latest_error}

    def record_error(self, error, *, dropped=0):
        detail = {"error_type": type(error).__name__, "reason": str(error)[:2048], "sample_time": time.time()}
        with self.health_lock:
            self.error_count += 1
            self.dropped += dropped
            first = self.first_error is None
            if first:
                self.first_error = detail
            self.latest_error = detail
        if first:
            self.warn_unhealthy()

    def warn_unhealthy(self):
        try:
            logging.getLogger(__name__).warning("resource sampler unhealthy: %s", self.health())
        except BaseException:
            pass

    def start(self):
        if self.thread is None:
            self.thread = threading.Thread(target=self._run, name="resource-host-sampler", daemon=True)
            self.thread.start()

    def _run(self):
        while not self.stop.is_set():
            try:
                sample = self.collect()
            except Exception as error:
                self.record_error(error)
                sample = unavailable(error)
            if self.stop.is_set():
                return
            try:
                self.queue.put_nowait(sample)
            except queue.Full as error:
                self.record_error(error, dropped=1)
            if self.consume is not None:
                samples = self.drain()
                try:
                    self.consume(samples)
                except Exception as error:
                    self.record_error(error, dropped=len(samples))
            self.stop.wait(self.interval)

    def drain(self):
        values = []
        while True:
            try:
                values.append(self.queue.get_nowait())
            except queue.Empty:
                return values

    def close(self, timeout=1.0):
        self.stop.set()
        if self.thread is not None and self.thread is not threading.current_thread():
            self.thread.join(timeout=max(0, timeout))


_VLLM_FIELDS = frozenset({
    "kv_cache_usage_perc", "num_requests_running", "num_requests_waiting", "num_preemptions_total",
    "prompt_tokens_total", "generation_tokens_total", "time_to_first_token_seconds_sum",
    "time_to_first_token_seconds_count", "e2e_request_latency_seconds_sum",
    "e2e_request_latency_seconds_count", "inter_token_latency_seconds_sum", "inter_token_latency_seconds_count",
    "request_time_per_output_token_seconds_sum", "request_time_per_output_token_seconds_count",
    "request_queue_time_seconds_sum", "request_queue_time_seconds_count",
})
# Speculation is optional. Preserve labelled positions even on a partial
# scrape, never merging proposals or accepted drafts into generation TPS.
_VLLM_DRAFT_TOTALS = frozenset({
    "spec_decode_num_drafts_total", "spec_decode_num_draft_tokens_total",
    "spec_decode_num_verified_tokens_total", "spec_decode_num_accepted_tokens_total",
})
_VLLM_SCALARS = _VLLM_FIELDS | _VLLM_DRAFT_TOTALS
_VLLM_RECOGNIZED = _VLLM_SCALARS | {
    "spec_decode_num_verified_tokens_per_pos_total", "spec_decode_num_accepted_tokens_per_pos_total",
}
_BUSY_PROGRESS_FIELDS = ("generation_tokens_total", "num_requests_running", "num_requests_waiting")
_BUSY_WITHOUT_GENERATION = "busy_without_generation_progress_seconds"
_METRIC_LINE = re.compile(r'^vllm:([a-zA-Z0-9_]+)(\{[^\n]*\})?\s+([^\s]+)(?:\s+\d+)?$')


class VLLMMetrics:
    def __init__(self, url, *, engine_id, replica, version, timeout=0.5, max_bytes=262144):
        if not 0 < timeout <= 5 or not 1 <= max_bytes <= 1048576:
            raise ValueError("vLLM scrape must have bounded timeout and response size")
        self.url, self.engine_id, self.replica, self.version = url, engine_id, replica, version
        # Match the image build check while retaining the full build ID in evidence.
        self._supported_build = is_supported_vllm_build(version)
        self.timeout, self.max_bytes = timeout, max_bytes
        self.last = None
        self.counters = {}
        self._busy_generation_window = None
        self.request_thread = None
        self.request_lock = threading.Lock()

    def unavailable(self, reason, *, now=None):
        now = time.time() if now is None else now
        self._busy_generation_window = None
        result = {**(self.last or {}), **unavailable(reason), "observed_at": now,
                  "status": "stale" if self.last else "unavailable", "engine_id": self.engine_id,
                  "replica": self.replica, "version": self.version, "generation_progress": "unknown",
                  _BUSY_WITHOUT_GENERATION: None}
        if self.last is None:
            result["sample_time"] = None
        return result

    def _busy_generation_duration(self, metrics, labels, when):
        # Two busy observations bound each counted interval. This is aggregate
        # serving activity and does not identify an individual stalled request.
        previous = self._busy_generation_window
        self._busy_generation_window = None
        if (
            not self.engine_id
            or not math.isfinite(when)
            or any(name not in metrics or metrics[name] < 0 or not metrics[name].is_integer()
                   for name in _BUSY_PROGRESS_FIELDS)
            or len({labels[name] for name in _BUSY_PROGRESS_FIELDS}) != 1
        ):
            return None
        generation, running, waiting = (metrics[name] for name in _BUSY_PROGRESS_FIELDS)
        if not (running or waiting):
            return None
        identity = self.engine_id, self.replica, self.version, labels["generation_tokens_total"]
        comparable = previous is not None and previous[0] == identity
        if comparable and when <= previous[2]:
            return None
        started = when
        duration = None
        if comparable and generation >= previous[1]:
            if generation == previous[1]:
                started = previous[3]
            duration = when - started
        self._busy_generation_window = (identity, generation, when, started)
        return duration

    def parse(self, body, *, now=None, monotonic_now=None):
        now = time.time() if now is None else now
        monotonic_now = time.monotonic() if monotonic_now is None else monotonic_now
        if not self._supported_build:
            return self.unavailable(f"unsupported vLLM version: {self.version}", now=now)
        metrics, series = {}, []
        for line in body.splitlines():
            match = _METRIC_LINE.match(line)
            if match is None or match[1] not in _VLLM_RECOGNIZED:
                continue
            try:
                value = float(match[3])
            except ValueError:
                continue
            if math.isfinite(value):
                series.append({"field": match[1], "labels": match[2], "value": value})
        if not series:
            return self.unavailable("no recognized finite vLLM metric samples", now=now)
        # Multiple engines/label sets are not implicitly summed or arbitrarily selected.
        labels = {}
        for field in _VLLM_SCALARS:
            samples = [item for item in series if item["field"] == field]
            if len(samples) == 1:
                metrics[field] = samples[0]["value"]
                labels[field] = samples[0]["labels"]
        for field in ("prompt_tokens", "generation_tokens"):
            counter = field + "_total"
            previous = self.counters.pop(counter, None)
            if counter in metrics:
                value = metrics[counter]
                if (previous is not None and labels[counter] == previous[2]
                        and now > previous[0] and value >= previous[1]):
                    metrics[field + "_per_second"] = (value - previous[1]) / (now - previous[0])
                self.counters[counter] = (now, value, labels[counter])
        # Replica counters cannot prove that any particular request has stalled.
        rate = metrics.get("generation_tokens_per_second")
        progress = "unknown" if rate is None else ("advancing" if rate > 0 else "unchanged")
        self.last = {"available": True, "status": "fresh", "sample_time": now, "observed_at": now,
                     "generation_progress": progress,
                     _BUSY_WITHOUT_GENERATION: self._busy_generation_duration(metrics, labels, monotonic_now),
                     "engine_id": self.engine_id, "replica": self.replica, "version": self.version,
                     "metrics": metrics, "series": series, "missing_fields": sorted(_VLLM_FIELDS - metrics.keys())}
        return self.last

    def scrape(self):
        if not self._supported_build:
            return self.unavailable(f"unsupported vLLM version: {self.version}")
        if not self.request_lock.acquire(blocking=False):
            return self.unavailable("scrape already in flight")
        try:
            if self.request_thread is not None and self.request_thread.is_alive():
                return self.unavailable("previous request still pending after deadline")
            replies = queue.Queue(maxsize=1)
            url = self.url
            deadline = time.monotonic() + self.timeout

            def fetch():
                try:
                    request = urllib.request.Request(url, headers={"Accept": "text/plain"})
                    with urllib.request.urlopen(request, timeout=self.timeout) as response:
                        body = bytearray()
                        while True:
                            if time.monotonic() >= deadline:
                                raise TimeoutError("scrape deadline exceeded")
                            chunk = response.read1(min(16384, self.max_bytes + 1 - len(body)))
                            if not chunk:
                                break
                            body.extend(chunk)
                            if len(body) > self.max_bytes:
                                raise ValueError("response exceeds size limit")
                    replies.put_nowait((bytes(body).decode("utf-8"), None))
                except Exception as error:
                    replies.put_nowait((None, str(error)))

            self.request_thread = threading.Thread(target=fetch, name="vllm-metrics-read", daemon=True)
            self.request_thread.start()
            try:
                body, error = replies.get(timeout=self.timeout)
            except queue.Empty:
                return self.unavailable("scrape deadline exceeded")
            return self.unavailable(error) if error is not None else self.parse(body)
        finally:
            self.request_lock.release()


_current = contextvars.ContextVar("resource_observation", default=None)
_process_journals = []


@contextmanager
def observation_context(journal, **fields):
    previous = _current.get()
    merged = dict(previous[1]) if previous is not None else {}
    token = _current.set((journal, {**merged, **fields}))
    try:
        yield
    finally:
        _current.reset(token)


def current_observation():
    return _current.get() or ((_process_journals[-1], {}) if _process_journals else (None, {}))


def phase(name, **fields):
    journal, context = current_observation()
    return journal.phase(name, **{**context, **fields}) if journal is not None else nullcontext()


def observe_event(**fields):
    journal, context = current_observation()
    if journal is not None:
        journal.safe_emit({**context, **fields})


def observed(name):
    def decorate(function):
        signature = inspect.signature(function)

        @functools.wraps(function)
        async def call(*args, **kwargs):
            journal, context = current_observation()
            if journal is None:
                return await function(*args, **kwargs)
            arguments = signature.bind(*args, **kwargs).arguments
            fields = {key: arguments[key] for key in ("policy_version", "expected_version", "group_id")
                      if key in arguments}
            session = arguments.get("session_id", arguments.get("request_id_prefix"))
            if session is not None:
                fields["session"] = session
            with observation_context(journal, **{**context, **fields}), phase(name):
                result = await function(*args, **kwargs)
                status = getattr(result, "status", None)
                if status is not None:
                    observe_event(event="outcome", phase=name, status=getattr(status, "value", str(status)))
                elif hasattr(result, "type_name") and hasattr(result, "kind"):
                    observe_event(event="outcome", phase=name, status="error", error_type=result.type_name)
                return result
        return call
    return decorate


MAX_RESOURCE_EVENT_BYTES = 16 * 1024 * 1024


def _role_key(role, rank, replica):
    if replica is None:
        return f"{role}/rank_{rank}"
    if type(replica) is not int or not 0 <= replica < 1024:
        raise ValueError("replica must be an integer in [0, 1024)")
    return f"{role}/replica_{replica}/rank_{rank}"


class ResourceJournal:
    def __init__(
        self, root, *, role, rank, interval=5.0, capacity=32, identity=None, replica=None, checkpoint_path=None,
    ):
        _role_key(role, rank, replica)
        self.root, self.role, self.rank = Path(root).absolute(), role, rank
        self.checkpoint_path = Path(checkpoint_path).absolute() if checkpoint_path is not None else None
        self.process = ProcessIdentity.local()
        self.identity = identity
        self.replica = replica
        self.closed = False
        self.last = None
        self.serving = None
        self.lock = threading.RLock()
        self.stream = None
        self.pending = []
        self.pending_bytes = 0
        self.write_error = None
        self.last_flush = time.monotonic()
        directory = self.root / "resources" / self.process.host
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / f"{role}-{rank}-{self.process.pid}-{self.process.started_at}.jsonl"
        self.host_lock = (directory / ".host-sampler.lock").open("a")
        self.host_owner = False
        self.sampler = HostSampler(self._collect, interval=interval, capacity=capacity, consume=self._consume)

    def _collect(self):
        if not self.host_owner:
            try:
                fcntl.flock(self.host_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.host_owner = True
            except BlockingIOError:
                pass
        sample = host_snapshot(self.process, collect_device=self.host_owner)
        paths = {"run_logs": self.root} if self.host_owner else {}
        checkpoint = self.checkpoint_path
        if checkpoint is not None and (self.host_owner or self.role == "driver"):
            paths["checkpoint"] = checkpoint
        if paths:
            sample["filesystems"] = {label: _filesystem_snapshot(path) for label, path in paths.items()}
        return sample

    def activate(self):
        self.emit({"snapshot": host_snapshot(self.process, collect_device=False), "reason": "startup CPU baseline"})
        self.flush()
        _process_journals.append(self)
        self.sampler.start()

    def emit(self, event):
        if self.closed:
            return
        payload = {"event": "resource", "system/sample_time": time.time(),
                   **asdict(self.process), "role": self.role, "rank": self.rank, "replica": self.replica}
        if self.identity is not None:
            payload.update(run_id=self.identity.run_id, attempt=self.identity.attempt,
                           task=self.identity.task, config_digest=self.identity.config_digest)
        payload.update(event)
        encoded = (json.dumps(payload, allow_nan=False) + "\n").encode("utf-8")
        if len(encoded) > MAX_RESOURCE_EVENT_BYTES:
            raise ValueError(f"resource event size limit exceeded: {len(encoded)} > {MAX_RESOURCE_EVENT_BYTES}")
        with self.lock:
            if self.closed:
                return
            if self.write_error is not None:
                raise OSError("resource journal unavailable after write failure") from self.write_error
            if self.pending_bytes + len(encoded) > 65536:
                try:
                    self.flush()
                except Exception as error:
                    raise OSError("new resource event rejected after batch failure") from error
            if self.stream is None:
                self.stream = self.path.open("ab", buffering=0)
            self.pending.append(encoded)
            self.pending_bytes += len(encoded)
            if (self.pending_events >= 64 or self.pending_bytes >= 65536
                    or event.get("event") in {"training_memory", "training_memory_unavailable"}
                    or time.monotonic() - self.last_flush >= self.sampler.interval):
                self.flush()

    @property
    def pending_events(self):
        return len(self.pending)

    def flush(self):
        with self.lock:
            if not self.pending:
                return
            count = self.pending_events
            data = b"".join(self.pending)
            self.pending.clear()
            self.pending_bytes = 0
            written_bytes = 0
            try:
                view = memoryview(data)
                while view:
                    written = self.stream.write(view)
                    if written is None or written <= 0 or written > len(view):
                        raise OSError("resource journal short write made no progress")
                    written_bytes += written
                    view = view[written:]
                self.last_flush = time.monotonic()
            except Exception as error:
                self.write_error = error
                self.sampler.record_error(error, dropped=count - data[:written_bytes].count(b"\n"))
                raise

    def safe_emit(self, event):
        try:
            self.emit(event)
        except Exception as error:
            if error is not self.write_error:
                self.sampler.record_error(error, dropped=1)

    def _consume(self, samples):
        for sample in samples:
            self.last = sample
            self.safe_emit({"snapshot": sample})
        if self.serving is not None:
            self.safe_emit({"event": "serving", "serving": self.serving.scrape()})
        try:
            self.flush()
        except Exception:
            pass

    def snapshot(self, *, reason):
        return {"reason": reason, "sample_time": time.time(),
                "host": self.last or unavailable("host sampler has not produced a sample"),
                "allocator": allocator_snapshot(self.role)}

    def failure(self, error):
        folder = self.root / "failures" / "resources"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"resource-{self.role}-{self.rank}-{self.process.pid}-{uuid.uuid4().hex}.json"
        payload = {**asdict(self.process), "role": self.role, "rank": self.rank,
                   "error_type": type(error).__name__, "error": str(error),
                   "traceback": "".join(traceback.format_exception(type(error), error, error.__traceback__))}
        attachment = folder / "snapshots" / path.name
        payload["snapshot_attachment"] = str(attachment.relative_to(folder))
        path.write_text(json.dumps(payload) + "\n")
        try:
            snapshot = self.snapshot(reason="failure boundary")
        except BaseException as secondary:
            snapshot = unavailable(secondary)
        attachment.parent.mkdir(exist_ok=True)
        attachment.write_text(json.dumps({"primary_file": path.name, "resource_snapshot": snapshot}) + "\n")

    @contextmanager
    def phase(self, name, **fields):
        span = uuid.uuid4().hex
        started = time.monotonic()
        self.safe_emit({"event": "phase", "phase": name, "span": span, "stage": "started",
                        "unsynchronized": True, **fields})
        try:
            self.safe_emit({"event": "resource", "phase": name, "span": span, "boundary": "start",
                            "snapshot": self.snapshot(reason="phase boundary"), **fields})
        except BaseException:
            pass
        try:
            yield
        except BaseException as error:
            try:
                self.failure(error)
            except BaseException:
                pass
            self.safe_emit({"event": "phase", "phase": name, "span": span, "stage": "failed",
                            "elapsed_seconds": time.monotonic() - started, "unsynchronized": True,
                            "status": "cancelled" if isinstance(error, asyncio.CancelledError) else "error",
                            "error_type": type(error).__name__, **fields})
            raise
        else:
            self.safe_emit({"event": "phase", "phase": name, "span": span, "stage": "returned",
                            "elapsed_seconds": time.monotonic() - started, "unsynchronized": True,
                            "status": "ok", **fields})
        finally:
            try:
                self.safe_emit({"event": "resource", "phase": name, "span": span, "boundary": "end",
                                "snapshot": self.snapshot(reason="phase boundary"), **fields})
                if sys.exc_info()[0] is not None:
                    self.flush()
            except BaseException:
                pass

    def close(self):
        if self.closed:
            return
        self.sampler.close()
        with self.lock:
            try:
                self.flush()
            except Exception:
                pass
            self.safe_emit({"event": "resource_health", "health": self.sampler.health()})
            try:
                self.flush()
            except Exception:
                pass
            close_failed = False
            try:
                if self.stream is not None:
                    self.stream.close()
            except Exception as error:
                close_failed = True
                self.sampler.record_error(error)
            if not self.sampler.health()["available"]:
                self.sampler.warn_unhealthy()
            self.closed = not close_failed
            self.host_lock.close()
            if self in _process_journals:
                _process_journals.remove(self)


class ResourceEventReader:
    def __init__(self, directory, *, max_files=1024, max_events=2048):
        self.directory = Path(directory)
        self.offsets = {}
        self.max_files, self.max_events = max_files, max_events
        self.devices = {}
        self.engines = {}
        self.hosts = {}
        self.streams = {}
        self.next_discovery = 0.0
        self.closed = False

    def read(self, *, force=False):
        if self.closed:
            raise ValueError("resource reader is closed")
        now = time.monotonic()
        if force or now >= self.next_discovery:
            paths = []
            for path in self.directory.glob("*/*.jsonl"):
                paths.append(path)
                if len(paths) > self.max_files or len(set(paths) | self.streams.keys()) > self.max_files:
                    raise ValueError(f"resource journal file limit exceeded: > {self.max_files}")
            for path in sorted(paths):
                if path not in self.streams:
                    self.streams[path] = path.open("rb")
            self.next_discovery = now + 1.0
        events = []
        batch_bytes = 0
        for path, stream in sorted(self.streams.items()):
            while len(events) < self.max_events:
                start = stream.tell()
                line = stream.readline(MAX_RESOURCE_EVENT_BYTES + 1)
                if len(line) > MAX_RESOURCE_EVENT_BYTES:
                    stream.seek(start)
                    raise ValueError(f"resource event size limit exceeded in {path} at byte {start}")
                if not line or not line.endswith(b"\n"):
                    stream.seek(start)
                    break
                if events and batch_bytes + len(line) > 1048576:
                    stream.seek(start)
                    break
                event = json.loads(line)
                event["scalars"] = self.scalars(event)
                events.append(event)
                batch_bytes += len(line)
                if batch_bytes >= 1048576:
                    break
            self.offsets[path] = stream.tell()
            if len(events) >= self.max_events or batch_bytes >= 1048576:
                break
        return events

    def close(self):
        first_error = None
        for path, stream in list(self.streams.items()):
            try:
                stream.close()
                del self.streams[path]
            except BaseException as error:
                if first_error is None:
                    first_error = error
        self.closed = not self.streams
        if first_error is not None:
            raise first_error

    def scalars(self, event):
        role = event["role"]
        rank = event["rank"]
        role_key = _role_key(role, rank, event.get("replica"))
        prefix = f"resources/{role_key}"
        result = {}
        snapshot = event.get("snapshot", {})
        host = {} if "allocator" in snapshot else snapshot
        cpu = host.get("cpu", {})
        if cpu.get("available"):
            for key in ("rss_bytes", "available_bytes", "cpu_percent"):
                if key in cpu:
                    result[f"{prefix}/{key}"] = cpu[key]
        for scope in ("run_logs", "checkpoint"):
            filesystem = host.get("filesystems", {}).get(scope, {})
            if filesystem.get("available") is True:
                host_index = self.hosts.setdefault(event["host"], len(self.hosts))
                for key in ("available_bytes", "total_bytes"):
                    if type(value := filesystem.get(key)) is int and value >= 0:
                        result[f"resources/host_{host_index}/filesystem/{scope}/{key}"] = value
        allocator = snapshot.get("allocator", {})
        for key in ("allocated_bytes", "reserved_bytes", "peak_allocated_bytes", "peak_reserved_bytes",
                    "allocation_retries", "ooms"):
            if key in allocator:
                result[f"{prefix}/{key}"] = allocator[key]
        timestamp = event["system/sample_time"]
        bucket = int(timestamp / 5)
        self.devices = {key: seen for key, seen in self.devices.items() if seen >= bucket - 1}
        self.engines = {key: seen for key, seen in self.engines.items() if seen >= bucket - 1}
        for device in deduplicate_devices(host.get("device", {}).get("devices", [])):
            identity = device["host"], device["gpu_uuid"]
            if self.devices.get(identity) == bucket:
                continue
            self.devices[identity] = bucket
            # UUID stays local; this is one per-device observation, never a cross-role sum.
            for key in ("used_bytes", "free_bytes", "total_bytes", "utilization_percent"):
                if key in device:
                    host_index = self.hosts.setdefault(device["host"], len(self.hosts))
                    device_index = device.get("device_index")
                    if device_index is not None:
                        result[f"resources/host_{host_index}/device_{device_index}/{key}"] = device[key]
        serving = event.get("serving", {})
        if serving.get("available") and serving.get("status") == "fresh":
            identity = serving["engine_id"]
            if self.engines.get(identity) != bucket:
                self.engines[identity] = bucket
                for key, value in serving.get("metrics", {}).items():
                    result[f"serving/replica_{serving['replica']}/{key}"] = value
                duration = serving.get(_BUSY_WITHOUT_GENERATION)
                if type(duration) in (int, float) and math.isfinite(duration) and duration >= 0:
                    result[f"serving/replica_{serving['replica']}/{_BUSY_WITHOUT_GENERATION}"] = duration
        if event.get("stage") in {"returned", "failed"} and "elapsed_seconds" in event:
            name = event["phase"].replace(".", "_")
            result[f"timing/{role_key}/{name}_seconds"] = event["elapsed_seconds"]
            if event["phase"].startswith("env."):
                result[f"env/{role_key}/elapsed_seconds"] = event["elapsed_seconds"]
            if event.get("tool_calls") is not None:
                result[f"tool/{role_key}/calls"] = event["tool_calls"]
                result[f"tool/{role_key}/elapsed_seconds"] = event["elapsed_seconds"]
        if event.get("timeout_count") is not None:
            kind = "budget_timeouts" if event.get("timeout_scope") == "message_rollout_budget" else "operation_timeouts"
            result[f"env/{role_key}/{kind}"] = event["timeout_count"]
        return result
