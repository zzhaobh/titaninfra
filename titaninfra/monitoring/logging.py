import json
import logging
import math
import os
import threading
import traceback
import warnings
from collections.abc import Mapping
from contextlib import ExitStack
from pathlib import Path

from titaninfra.monitoring.run import RunPaths


def _json_safe(value):
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        return {"nonfinite": "nan" if math.isnan(value) else "+inf" if value > 0 else "-inf"}
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("JSON event keys must be strings")
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    raise TypeError(f"unsupported JSON event value: {type(value).__name__}")


class _TextHandler(logging.StreamHandler):
    def emit(self, record):
        with self.lock:
            if not self._closed:
                super().emit(record)

    def close(self):
        with self.lock:
            super().close()

    def handleError(self, record):
        raise


class LocalLoggingSink:
    def __init__(self, paths: RunPaths, *, logger: logging.Logger | None = None,
                 text: bool = True, metrics: bool = True):
        if type(text) is not bool or type(metrics) is not bool:
            raise TypeError("sink switches must be booleans")
        self._stack = ExitStack()
        self._logger = logger
        self._handler = None
        self._metrics = None
        self._closed = False
        self._mutex = threading.RLock()
        self._directory = None
        try:
            if text or metrics:
                root = paths.attempt_root
                if not root.is_absolute() or ".." in root.parts:
                    raise ValueError("attempt_root must be absolute and normalized")
                directory = os.open(root.anchor, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    for part in root.parts[1:]:
                        child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
                        os.close(directory)
                        directory = child
                except BaseException:
                    os.close(directory)
                    raise
                self._directory = directory
                self._stack.callback(os.close, directory)
                lock = ".local-logging.lock"
                fd = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                             0o600, dir_fd=directory)
                os.close(fd)
                self._stack.callback(os.unlink, lock, dir_fd=directory)
            if text:
                stream = self._open(paths.console)
                self._handler = _TextHandler(stream)
                self._handler.setFormatter(logging.Formatter("%(message)s"))
                self._stack.callback(self._handler.close)
            if metrics:
                self._metrics = self._open(paths.metrics)
            self.attach()
        except BaseException:
            self._stack.close()
            raise

    def _open(self, path: Path):
        fd = os.open(path.name, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW,
                     0o600, dir_fd=self._directory)
        return self._stack.enter_context(os.fdopen(fd, "a", encoding="utf-8"))

    def attach(self):
        with self._mutex:
            if self._closed:
                raise ValueError("sink is closed")
            if self._logger is not None and self._handler is not None:
                self._logger.addHandler(self._handler)

    def emit(self, event: Mapping):
        with self._mutex:
            if self._closed:
                raise ValueError("sink is closed")
            if self._metrics is not None:
                self.emit_many((event,))

    def emit_many(self, events):
        with self._mutex:
            if self._closed:
                raise ValueError("sink is closed")
            if self._metrics is None:
                return
            pending, size = [], 0
            for event in events:
                if not isinstance(event, Mapping):
                    raise TypeError("event must be a mapping")
                line = json.dumps(_json_safe(event), ensure_ascii=False, allow_nan=False) + "\n"
                encoded_size = len(line.encode("utf-8"))
                if pending and size + encoded_size > 1048576:
                    self._metrics.write("".join(pending))
                    self._metrics.flush()
                    pending, size = [], 0
                pending.append(line)
                size += encoded_size
                if len(pending) >= 128 or size >= 1048576:
                    self._metrics.write("".join(pending))
                    self._metrics.flush()
                    pending, size = [], 0
            if pending:
                self._metrics.write("".join(pending))
                self._metrics.flush()

    def close(self):
        with self._mutex:
            if self._closed:
                return
            self._closed = True
            if self._logger is not None and self._handler is not None:
                self._logger.removeHandler(self._handler)
            self._stack.close()

    def __enter__(self):
        if self._closed:
            raise ValueError("sink is closed")
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc is None:
            self.close()
            return False
        try:
            self.emit({"event": "failure", "error_type": exc_type.__name__, "error": str(exc),
                       "traceback": "".join(traceback.format_exception(exc_type, exc, tb))})
        except BaseException as error:
            self._report_failure(error)
        finally:
            try:
                self.close()
            except BaseException as error:
                self._report_failure(error)
        return False

    @staticmethod
    def _report_failure(error):
        try:
            warnings.warn(f"local logging failure: {error}", RuntimeWarning, stacklevel=3)
        except BaseException:
            pass
