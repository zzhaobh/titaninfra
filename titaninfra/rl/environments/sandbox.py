"""Per-call POSIX resource isolation. Tools retain host filesystem and network access."""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import pickle
import resource
import signal
import socket
import sys
import threading
import time
from collections.abc import Callable, Mapping
from contextlib import suppress
from importlib import import_module
from multiprocessing.connection import Connection
from typing import Any

from titaninfra.rl.environments.message import ToolCallError

__all__ = ["SandboxExecutionError", "SubprocessToolSandbox"]

_Tool = Callable[[Mapping[str, Any]], str]


class SandboxExecutionError(RuntimeError):
    """Infrastructure failure, never a model rejection."""


def _encode(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def _request(arguments: Mapping[str, Any]) -> bytes:
    def validate(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if not isinstance(key, str):
                    raise TypeError("expected string key")
                validate(item)
        elif isinstance(value, list):
            for item in value:
                validate(item)
        elif value is not None and not isinstance(value, (str, int, float, bool)):
            raise TypeError("expected JSON value")

    try:
        if not isinstance(arguments, Mapping):
            raise TypeError("expected mapping")
        data = dict(arguments)
        validate(data)
        return _encode(data)
    except Exception as exc:
        raise SandboxExecutionError("protocol_error: invalid arguments") from exc


def _limit(kind: int, value: int) -> None:
    _, hard = resource.getrlimit(kind)
    if hard != resource.RLIM_INFINITY:
        value = min(value, hard)
    resource.setrlimit(kind, (value, value))


def _invoke(tool: _Tool, arguments: dict, bound: int) -> bytes:
    try:
        result = tool(arguments)
    except ToolCallError as exc:
        return _encode(["reject", str(exc)])
    except MemoryError:
        raise
    except BaseException as exc:
        return _encode(["tool_error", type(exc).__name__])
    if not isinstance(result, str) or len(result) > bound or len(result.encode()) > bound:
        return b'["protocol_error","expected bounded string"]'
    return _encode(["ok", result])


def _worker(pipe: Connection, peer: Connection, tool: _Tool | str, limits: tuple[int, int, int, int]) -> None:
    peer.close()
    memory, cpu, processes, output = limits
    with pipe, socket.socket(fileno=os.dup(pipe.fileno())) as channel:
        try:
            os.setsid()
            _limit(resource.RLIMIT_CPU, cpu)
            _limit(resource.RLIMIT_FSIZE, output)
            if sys.platform == "linux":
                _limit(resource.RLIMIT_NPROC, processes)
                _limit(resource.RLIMIT_AS, memory)
            if isinstance(tool, str):
                module, name = tool.split(":")
                tool = getattr(import_module(module), name)
            with channel.makefile("rb") as stream:
                arguments = json.loads(stream.read().decode())
            response = _invoke(tool, arguments, output)
        except MemoryError:
            response = b'["resource_limit","memory"]'
        except (UnicodeError, json.JSONDecodeError):
            response = b'["protocol_error","invalid JSON or UTF-8"]'
        except BaseException as exc:
            response = _encode(["tool_error", type(exc).__name__])
        channel.sendall(response)
        channel.shutdown(socket.SHUT_WR)
    # Bypass inherited thread finalizers and tool-installed exit handlers.
    os._exit(0)


def _decode(raw: bytes, bound: int) -> str:
    try:
        reply = json.loads(raw.decode())
        if not isinstance(reply, list) or len(reply) != 2 or not all(isinstance(v, str) for v in reply):
            raise ValueError("bad envelope")
        kind, text = reply
        length = len(text.encode())
    except (ValueError, RecursionError) as exc:
        raise SandboxExecutionError("protocol_error: invalid response") from exc
    if kind == "ok" and length <= bound:
        return text
    if kind == "reject":
        raise ToolCallError(text)
    if kind in ("resource_limit", "tool_error", "protocol_error"):
        raise SandboxExecutionError(f"{kind}: {text}")
    raise SandboxExecutionError("protocol_error: unexpected response")


def _remaining(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise SandboxExecutionError("timeout: tool deadline exceeded")
    return min(remaining, 86400.0)


def _exchange(channel: socket.socket, request: bytes, deadline: float, bound: int) -> bytes:
    # POSIX duplex Pipe uses a socketpair. Half-close frames each JSON document
    # without a blocking recv_bytes after a partial length-prefixed write.
    channel.settimeout(_remaining(deadline))
    channel.sendall(request)
    channel.shutdown(socket.SHUT_WR)
    response = bytearray()
    while True:
        channel.settimeout(_remaining(deadline))
        chunk = channel.recv(65536)
        if not chunk:
            return bytes(response)
        response.extend(chunk)
        if len(response) > 6 * bound + 65536:
            raise SandboxExecutionError("protocol_error: oversized frame")


def _stop(process):
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    if process.exitcode is None:
        process.kill()
    process.join()


class SubprocessToolSandbox:
    """One worker per call. Linux NPROC counts tasks for the real UID."""

    def __init__(
        self,
        tool_fn: _Tool | str,
        timeout_seconds: float = 10.0,
        max_memory_bytes: int = 512 << 20,
        max_cpu_seconds: int = 5,
        max_processes: int = 32,
        max_output_bytes: int = 65536,
    ):
        if isinstance(tool_fn, str):
            parts = tool_fn.split(":")
            if len(parts) != 2 or not all(x.isidentifier() for x in [*parts[0].split("."), parts[1]]):
                raise ValueError("tool_fn must be module:attr")
        elif callable(tool_fn):
            try:
                pickle.dumps(tool_fn)
            except Exception as exc:
                raise TypeError("tool_fn must be picklable") from exc
        else:
            raise TypeError("tool_fn must be callable or module:attr")
        if (
            type(timeout_seconds) not in (int, float)
            or not 0 < timeout_seconds <= sys.float_info.max
            or not math.isfinite(timeout_seconds)
        ):
            raise ValueError("timeout_seconds must be finite and positive")
        for key, value in [
            ("max_memory_bytes", max_memory_bytes),
            ("max_cpu_seconds", max_cpu_seconds),
            ("max_processes", max_processes),
            ("max_output_bytes", max_output_bytes),
        ]:
            if type(value) is not int or value <= 0:
                raise ValueError(f"{key} must be a positive integer")
        self._tool = tool_fn
        self._timeout = timeout_seconds
        self._limits = (max_memory_bytes, max_cpu_seconds, max_processes, max_output_bytes)
        self._lock = threading.Lock()
        self._closed = False
        self._active = {}

    def __call__(self, arguments: Mapping[str, Any]) -> str:
        with self._lock:
            if self._closed:
                raise RuntimeError("sandbox is closed")
        request = _request(arguments)
        context = mp.get_context("fork" if sys.platform == "linux" else "spawn")
        parent, child = context.Pipe()
        with parent, child, socket.socket(fileno=os.dup(parent.fileno())) as channel:
            process = context.Process(target=_worker, args=(child, parent, self._tool, self._limits))
            with self._lock:
                if self._closed:
                    raise RuntimeError("sandbox is closed")
                deadline = time.monotonic() + self._timeout
                try:
                    process.start()
                except Exception as exc:
                    raise SandboxExecutionError("tool_error: worker startup failed") from exc
                self._active[process] = channel
            try:
                child.close()
                try:
                    response = _exchange(channel, request, deadline, self._limits[-1])
                except TimeoutError as exc:
                    raise SandboxExecutionError("timeout: tool deadline exceeded") from exc
                except OSError:
                    response = b""
                while True:
                    with self._lock:
                        if self._closed:
                            raise SandboxExecutionError("tool_error: cancelled")
                        code = process.exitcode
                    if code is not None:
                        break
                    time.sleep(min(0.002, _remaining(deadline)))
                if code < 0:
                    raise SandboxExecutionError(f"resource_limit: worker signal {-code}")
                if code:
                    raise SandboxExecutionError(f"tool_error: worker exit {code}")
                return _decode(response, self._limits[-1])
            finally:
                with self._lock:
                    if self._active.pop(process, None) is not None:
                        _stop(process)
                    process.close()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            for process, channel in self._active.items():
                with suppress(OSError):
                    channel.shutdown(socket.SHUT_RDWR)
                _stop(process)
            self._active.clear()

    def __enter__(self) -> SubprocessToolSandbox:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
