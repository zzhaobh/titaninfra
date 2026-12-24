"""One ordered consumer per slow scalar sink. The driver owns the journal."""

import json
import math
from collections import deque
from threading import TIMEOUT_MAX, Condition, Thread
from time import monotonic

from titaninfra.config import MetricQueueConfig


class QueuedLogger:
    def __init__(self, sink, config: MetricQueueConfig, *, flush_interval_seconds: float | None = None):
        if flush_interval_seconds is not None and (
            type(flush_interval_seconds) not in (int, float)
            or not math.isfinite(flush_interval_seconds)
            or flush_interval_seconds <= 0
        ):
            raise ValueError("flush_interval_seconds must be finite and positive")
        self._flush_interval = flush_interval_seconds
        self._sink = sink
        self._config = config
        self._condition = Condition()
        self._queue = deque()
        self._bytes = 0
        self._closing = False
        self._error = None
        self._unconfirmed = 0
        self._worker = Thread(target=self._run, name=f"rl-{type(sink).__name__}", daemon=True)
        self._started = False

    def bind_trainer_performance(self, receipt, *, preflight=None):
        """Finish SDK configuration before the scalar consumer can own the sink."""
        with self._condition:
            if self._started or self._closing:
                raise RuntimeError("bind trainer configuration before queuing the first metric")
            bind = getattr(self._sink, "bind_trainer_performance", None)
            if bind is not None:
                if preflight is None:
                    bind(receipt)
                else:
                    bind(receipt, preflight=preflight)

    def log(self, metrics, step):
        # Only projected CPU scalars enter this queue. Preserve the step type
        # (resource timestamps can be fractional) and own the encoded bytes.
        payload = json.dumps((metrics, step), allow_nan=False, separators=(",", ":")).encode()
        cfg = self._config
        with self._condition:
            if self._closing:
                raise RuntimeError("metric queue is closed")
            if not self._started:
                self._worker.start()
                self._started = True
            if len(payload) > cfg.max_bytes and self._error is None:
                self._error = ValueError("scalar payload exceeds metric_queue.max_bytes")

            def ready():
                return (
                    self._closing
                    or self._error is not None
                    or (len(self._queue) < cfg.max_items and self._bytes + len(payload) <= cfg.max_bytes)
                )

            if not self._condition.wait_for(ready, timeout=cfg.timeout_seconds):
                self._error = TimeoutError("metric queue admission timed out")
            if self._closing:
                raise RuntimeError("metric queue is closed")
            if self._error is not None:
                self._unconfirmed += 1
                return
            self._queue.append(payload)
            self._bytes += len(payload)
            self._condition.notify_all()

    def _flush_callback(self):
        if self._flush_interval is None:
            return None
        flush = getattr(self._sink, "flush", None)
        if not callable(flush):
            # TorchTitan TensorBoardLogger exposes FileWriter directly.
            flush = getattr(getattr(self._sink, "writer", None), "flush", None)
        return flush if callable(flush) else None

    def _run(self):
        unflushed = 0
        deadline = None
        try:
            flush = self._flush_callback()
            while True:
                with self._condition:
                    # A clean sink sleeps indefinitely. New submissions never extend
                    # a dirty sink's deadline, even with a continuous backlog.
                    timeout = None if deadline is None else min(TIMEOUT_MAX, max(0.0, deadline - monotonic()))
                    self._condition.wait_for(lambda: self._closing or self._queue, timeout)
                    if not self._queue and self._closing and deadline is None:
                        return
                    if deadline is not None and (monotonic() >= deadline or (self._closing and not self._queue)):
                        payload = None
                    elif self._queue:
                        payload = self._queue[0]
                    else:
                        continue
                if payload is None:
                    flush()
                    deadline = None
                    unflushed = 0
                    continue
                metrics, step = json.loads(payload)
                if flush is not None and deadline is None:
                    deadline = monotonic() + self._flush_interval
                self._sink.log(metrics, step)
                if flush is not None:
                    unflushed += 1
                with self._condition:
                    self._bytes -= len(self._queue.popleft())
                    self._condition.notify_all()
        except BaseException as error:
            with self._condition:
                if self._error is None:
                    self._error = error
                self._unconfirmed += len(self._queue) + unflushed
                self._queue.clear()
                self._bytes = 0
                self._condition.notify_all()
        finally:
            try:
                self._sink.close()
            except BaseException as error:
                with self._condition:
                    if self._error is None:
                        self._error = error

    def close(self):
        with self._condition:
            self._closing = True
            if not self._started:
                self._worker.start()
                self._started = True
            self._condition.notify_all()
        self._worker.join(self._config.timeout_seconds)
        name = type(self._sink).__name__
        if self._worker.is_alive():
            raise TimeoutError(f"{name} did not finish within the metric queue shutdown budget")
        if self._error is not None:
            raise RuntimeError(f"{name} failed with {self._unconfirmed} unconfirmed scalar batches") from self._error
