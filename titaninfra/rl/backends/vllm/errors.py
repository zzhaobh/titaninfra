"""Exception hierarchy for the narrow native-vLLM HTTP clients."""

from __future__ import annotations

import json
from typing import Any


class VLLMBackendError(Exception):
    """Base class for all native-vLLM backend failures."""


class VLLMTransportError(VLLMBackendError):
    """Connection failure or timeout before an HTTP response was received."""


class VLLMHTTPError(VLLMBackendError):
    """The server returned a non-2xx response."""

    def __init__(self, message: str, *, status_code: int, body: bytes | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.body = body

    def __reduce__(self):
        return _restore_http_error, (self.args[0], self.status_code, self.body)


def _restore_http_error(message, status_code, body):
    return VLLMHTTPError(message, status_code=status_code, body=body)


class VLLMAPIError(VLLMBackendError):
    """A 2xx response carried an API error payload."""

    def __init__(self, message: str, *, payload: Any = None):
        super().__init__(message)
        self.payload = payload


class VLLMResponseError(VLLMBackendError):
    """The response body violated the expected wire schema.

    Raised instead of guessing when a field the domain ``Completion`` needs
    is missing or malformed.
    """


class VLLMUnsupportedSchemaError(VLLMResponseError):
    """The wire schema cannot produce a field the domain Completion requires."""


class VLLMVersionMismatchError(VLLMBackendError):
    """Sampled tokens were not produced by the expected weight version."""

    def __init__(self, message: str, *, expected: str | None, actual: str | None):
        super().__init__(message)
        self.expected = expected
        self.actual = actual


def error_message_from_payload(payload: Any) -> str | None:
    """Extract a human-readable message from a vLLM/FastAPI error payload.

    Handles the RL dev router's ``{"error": "..."}``, the generate server's
    ``{"error": {"message": ..., "code": ..., "type": ...}}`` and FastAPI's
    ``{"detail": ...}`` validation-error shapes.
    """
    if not isinstance(payload, dict):
        return None
    error = payload.get("error")
    if isinstance(error, str):
        return error
    if isinstance(error, dict) and isinstance(error.get("message"), str):
        return error["message"]
    detail = payload.get("detail")
    if isinstance(detail, str):
        return detail
    if isinstance(detail, list):
        parts = []
        for item in detail:
            if isinstance(item, dict):
                loc = item.get("loc")
                where = ""
                if isinstance(loc, (list, tuple)):
                    where = ".".join(str(part) for part in loc)
                msg = item.get("msg")
                if where and isinstance(msg, str):
                    parts.append(f"{where}: {msg}")
                elif isinstance(msg, str):
                    parts.append(msg)
        if parts:
            return "; ".join(parts)
        try:
            return json.dumps(detail)
        except (TypeError, ValueError):
            return None
    return None
