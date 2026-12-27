"""Minimal async JSON-over-HTTP transport built on the stdlib ``http.client``.

The transport interface is a single ``request`` coroutine so tests can inject
a fake and production code can swap the implementation without touching the
clients. Blocking socket work runs off the event loop.
"""

from __future__ import annotations

import asyncio
import http.client
import json
import socket
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass
from typing import Any, Protocol

from .errors import (
    VLLMAPIError,
    VLLMHTTPError,
    VLLMResponseError,
    VLLMTransportError,
    error_message_from_payload,
)


@dataclass(frozen=True)
class HttpResponse:
    status: int
    headers: Mapping[str, str]
    body: bytes


class Transport(Protocol):
    async def request(
        self,
        method: str,
        path: str,
        *,
        json_body: Mapping[str, Any] | None = None,
        query: Mapping[str, str] | None = None,
    ) -> HttpResponse: ...


class UrllibTransport:
    """Use the event loop's executor unless a replica supplies a generation budget."""

    def __init__(self, base_url: str, timeout_seconds: float | None, *, max_workers: int | None = None):
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout_seconds
        self._active_sockets: dict[object, http.client.HTTPConnection] = {}
        self._response_sockets: dict[object, socket.socket] = {}
        self._socket_lock = threading.Lock()
        self._executor = (
            ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="vllm-generate")
            if max_workers is not None
            else None
        )
        self._closed = False

    def close(self) -> None:
        """Stop queued submissions and interrupt pending reads without joining on the event loop."""
        with self._socket_lock:
            if self._closed:
                return
            self._closed = True
            active = tuple(self._active_sockets)
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
        for token in active:
            self.close_request(token)

    async def request(
        self,
        method: str,
        path: str,
        *,
        json_body: Mapping[str, Any] | None = None,
        query: Mapping[str, str] | None = None,
    ) -> HttpResponse:
        token = threading.Event()
        task = asyncio.get_running_loop().run_in_executor(
            self._executor, copy_context().run, self._request, method, path, json_body, query, token
        )
        try:
            return await task
        except asyncio.CancelledError:
            token.set()
            self.close_request(token)
            raise

    def close_request(self, token: object) -> None:
        with self._socket_lock:
            active = self._active_sockets.get(token)
            response_socket = self._response_sockets.get(token)
        if active is None:
            return
        try:
            sock = response_socket if response_socket is not None else active.sock
            if sock is not None:
                sock.shutdown(socket.SHUT_RDWR)
        except (OSError, http.client.HTTPException):
            pass
        finally:
            try:
                active.close()
            except (OSError, http.client.HTTPException):
                pass

    def _request(
        self,
        method: str,
        path: str,
        json_body: Mapping[str, Any] | None,
        query: Mapping[str, str] | None,
        token: threading.Event,
    ) -> HttpResponse:
        url = f"{self._base_url}{path}"
        if query:
            url = f"{url}?{urllib.parse.urlencode(query)}"
        data: bytes | None = None
        headers = {"Accept": "application/json"}
        if json_body is not None:
            data = json.dumps(json_body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        connection = http.client.HTTPConnection if url.startswith("http://") else http.client.HTTPSConnection
        request_host = urllib.parse.urlsplit(url)
        active = connection(request_host.hostname, request_host.port, timeout=self._timeout)
        with self._socket_lock:
            if self._closed or token.is_set():
                raise VLLMTransportError("HTTP request closed")
            self._active_sockets[token] = active
        try:
            target = urllib.parse.urlunsplit(("", "", request_host.path or "/", request_host.query, ""))
            # Closing a socket while connect() is blocked cannot reach the
            # future socket. Recheck before POST and never implicitly reconnect.
            active.auto_open = 0
            active.connect()
            with self._socket_lock:
                if self._closed or token.is_set():
                    raise VLLMTransportError("HTTP request closed")
            active.request(method, target, body=data, headers=headers)
            # getresponse() can clear active.sock for Connection: close while the
            # response still owns the socket and can block on its body.
            with self._socket_lock:
                response_socket = active.sock
                if response_socket is not None:
                    self._response_sockets[token] = response_socket
            with active.getresponse() as response:
                return HttpResponse(status=response.status, headers=dict(response.headers), body=response.read())
        except urllib.error.HTTPError as exc:
            # A completed HTTP error response is not a transport failure; the
            # clients turn it into a VLLMHTTPError with the parsed payload.
            return HttpResponse(
                status=exc.code,
                headers=dict(exc.headers or {}),
                body=exc.read() or b"",
            )
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
            raise VLLMTransportError(f"{method} {url} failed: {exc}") from exc
        finally:
            with self._socket_lock:
                self._active_sockets.pop(token, None)
                self._response_sockets.pop(token, None)
            active.close()


def decode_json(response: HttpResponse) -> Any:
    """Decode a response body as JSON; an empty body decodes to ``{}``."""
    if not response.body:
        return {}
    try:
        return json.loads(response.body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise VLLMResponseError(
            f"response body is not valid JSON: {exc}"
        ) from exc


def raise_for_status(response: HttpResponse) -> None:
    """Raise ``VLLMHTTPError`` for any non-2xx response."""
    if 200 <= response.status < 300:
        return
    message = None
    try:
        payload = json.loads(response.body) if response.body else None
    except ValueError:
        payload = None
    message = error_message_from_payload(payload)
    if message is None and response.body:
        message = response.body[:200].decode("utf-8", errors="replace")
    raise VLLMHTTPError(
        f"vLLM HTTP {response.status}: {message or 'request failed'}",
        status_code=response.status,
        body=response.body,
    )


def raise_for_api_error(payload: Any) -> None:
    """Raise ``VLLMAPIError`` when a 2xx payload still carries an error."""
    if isinstance(payload, dict) and "error" in payload:
        message = error_message_from_payload(payload) or "unexpected API error payload"
        raise VLLMAPIError(message, payload=payload)
