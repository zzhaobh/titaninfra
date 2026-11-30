"""Minimal async JSON-over-HTTP transport built on the stdlib ``urllib``.

The transport interface is a single ``request`` coroutine so tests can inject
a fake and production code can swap the implementation without touching the
clients. Blocking socket work runs in ``asyncio.to_thread``.
"""

from __future__ import annotations

import asyncio
import json
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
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
    """Default ``Transport``; one instance per client is sufficient."""

    def __init__(self, base_url: str, timeout_seconds: float):
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout_seconds

    async def request(
        self,
        method: str,
        path: str,
        *,
        json_body: Mapping[str, Any] | None = None,
        query: Mapping[str, str] | None = None,
    ) -> HttpResponse:
        return await asyncio.to_thread(self._request, method, path, json_body, query)

    def _request(
        self,
        method: str,
        path: str,
        json_body: Mapping[str, Any] | None,
        query: Mapping[str, str] | None,
    ) -> HttpResponse:
        url = f"{self._base_url}{path}"
        if query:
            url = f"{url}?{urllib.parse.urlencode(query)}"
        data: bytes | None = None
        headers = {"Accept": "application/json"}
        if json_body is not None:
            data = json.dumps(json_body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:
                return HttpResponse(
                    status=response.status,
                    headers=dict(response.headers),
                    body=response.read(),
                )
        except urllib.error.HTTPError as exc:
            # A completed HTTP error response is not a transport failure; the
            # clients turn it into a VLLMHTTPError with the parsed payload.
            return HttpResponse(
                status=exc.code,
                headers=dict(exc.headers or {}),
                body=exc.read() or b"",
            )
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise VLLMTransportError(f"{method} {url} failed: {exc}") from exc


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
