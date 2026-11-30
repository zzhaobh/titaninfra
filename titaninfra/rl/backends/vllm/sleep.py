"""Narrow async client for the native vLLM 0.33.1 sleep/wake_up HTTP API.

Verified against the pinned 0.33.1.dev0+g4ba787ec9.d20261108 GPU dev-router
build:

* ``POST /sleep?level=1|2&mode=wait|abort|keep`` -> ``{"status": "sleeping", "level": N}``
* ``POST /wake_up?tags=...&tags=...``           -> ``{"status": "awake"|"sleeping", "tags": [...]}``
* ``GET  /is_sleeping``                         -> ``{"is_sleeping": bool}``

``wake_up`` sends every tag as a repeated ``tags`` query pair; the shared
``UrllibTransport`` expands a sequence of pairs with ``urlencode``, which a
plain ``Mapping`` cannot express (repeated keys). Level 1 backs up weights on
host memory; level 2 discards weights instead. Both discard the KV cache.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

from .config import VLLMConfig
from .errors import VLLMResponseError
from .http import Transport, UrllibTransport, decode_json, raise_for_api_error, raise_for_status

SleepLevel = Literal[1, 2]
SleepMode = Literal["wait", "abort", "keep"]

_SLEEP_MODES = ("wait", "abort", "keep")
_WAKE_UP_STATUSES = ("awake", "sleeping")


class VLLMSleepClient:
    """Thin, strict HTTP client for the engine sleep/wake_up control endpoints."""

    def __init__(self, config: VLLMConfig, transport: Transport | None = None):
        self._config = config
        self._transport = (
            transport
            if transport is not None
            else UrllibTransport(config.base_url, config.request_timeout_seconds)
        )

    async def sleep(self, level: SleepLevel = 1, mode: SleepMode = "wait") -> None:
        """Put the engine to sleep at ``level`` (1 = offload weights, 2 = free GPU memory).

        The default is the safe level 1: level 2 discards the weights/KV and
        therefore always requires a full-weight restore, so callers opt in
        explicitly. ``mode`` controls in-flight requests: ``wait`` drains them,
        ``abort`` cancels them, ``keep`` preserves them for a later wakeup. The
        server must echo ``{"status": "sleeping", "level": N}`` with the
        requested level.
        """
        if isinstance(level, bool) or not isinstance(level, int) or level not in (1, 2):
            raise ValueError(f"level must be 1 or 2, got {level!r}")
        if mode not in _SLEEP_MODES:
            raise ValueError(f"mode must be one of 'wait', 'abort', 'keep', got {mode!r}")
        payload = await self._post("/sleep", None, query={"level": str(level), "mode": mode})
        raise_for_api_error(payload)
        status = payload.get("status") if isinstance(payload, dict) else None
        if status != "sleeping":
            raise VLLMResponseError(
                f"sleep response must carry status 'sleeping', got {status!r}"
            )
        echoed_level = payload.get("level")
        if isinstance(echoed_level, bool) or not isinstance(echoed_level, int):
            raise VLLMResponseError(
                f"sleep response must carry an integer 'level', got {echoed_level!r}"
            )
        if echoed_level != level:
            raise VLLMResponseError(
                f"sleep response level {echoed_level} does not match requested level {level}"
            )

    async def wake_up(self, tags: Sequence[str] | None = None) -> bool:
        """Wake the engine; returns ``True`` only when the server reports ``awake``.

        ``None`` wakes everything and sends no ``tags`` param; an explicit
        empty sequence is rejected (pass ``None`` instead). Each tag travels
        as a repeated ``tags`` query pair. When explicit tags were requested
        the response ``tags`` list must echo them exactly.
        """
        query: Sequence[tuple[str, str]] | None = None
        requested: tuple[str, ...] | None = None
        if tags is not None:
            if isinstance(tags, (str, bytes)) or not isinstance(tags, Sequence):
                raise ValueError(
                    f"tags must be a sequence of non-empty strings, got {tags!r}"
                )
            tag_list = list(tags)
            if not tag_list:
                raise ValueError("tags must not be empty; pass None to wake everything")
            for tag in tag_list:
                if not isinstance(tag, str) or not tag:
                    raise ValueError(f"tags must contain non-empty strings only, got {tag!r}")
            query = [("tags", tag) for tag in tag_list]
            requested = tuple(tag_list)
        payload = await self._post("/wake_up", None, query=query)
        raise_for_api_error(payload)
        status = payload.get("status") if isinstance(payload, dict) else None
        if status not in _WAKE_UP_STATUSES:
            raise VLLMResponseError(
                f"wake_up response must carry status 'awake' or 'sleeping', got {status!r}"
            )
        echoed_tags = payload.get("tags") if isinstance(payload, dict) else None
        if requested is not None:
            if not isinstance(echoed_tags, list) or not all(
                isinstance(tag, str) for tag in echoed_tags
            ):
                raise VLLMResponseError(
                    f"wake_up response must carry a 'tags' string list echoing "
                    f"{list(requested)!r}, got {echoed_tags!r}"
                )
            if set(echoed_tags) != set(requested):
                raise VLLMResponseError(
                    f"wake_up response tags {echoed_tags!r} do not match "
                    f"requested tags {list(requested)!r}"
                )
        elif echoed_tags is not None and (
            not isinstance(echoed_tags, list)
            or not all(isinstance(tag, str) for tag in echoed_tags)
        ):
            raise VLLMResponseError(
                f"wake_up response 'tags' must be a string list or null, got {echoed_tags!r}"
            )
        return status == "awake"

    async def is_sleeping(self) -> bool:
        """Return the server's reported sleep state."""
        payload = await self._get("/is_sleeping")
        raise_for_api_error(payload)
        value = payload.get("is_sleeping") if isinstance(payload, dict) else None
        if type(value) is not bool:
            raise VLLMResponseError(
                f"is_sleeping response must carry a boolean 'is_sleeping', got {value!r}"
            )
        return value

    async def _post(
        self,
        path: str,
        json_body: Mapping[str, Any] | None,
        *,
        query: Mapping[str, str] | Sequence[tuple[str, str]] | None = None,
    ) -> Any:
        response = await self._transport.request(
            "POST", path, json_body=json_body, query=query
        )
        raise_for_status(response)
        return decode_json(response)

    async def _get(self, path: str) -> Any:
        response = await self._transport.request("GET", path)
        raise_for_status(response)
        return decode_json(response)
