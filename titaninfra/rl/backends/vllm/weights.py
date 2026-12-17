"""Narrow async client for the native vLLM 0.33.1 dev-mode weight-update API.

Verified against vLLM 0.33.1 ``vllm/entrypoints/rl/online/api_router.py``:

* ``POST /init_weight_transfer_engine``  body ``{"init_info": {...}}``
* ``POST /start_weight_update``          body ``{}``
* ``POST /update_weights``               body ``{"update_info": ...}``
* ``POST /finish_weight_update``         body ``{"weight_version": str|None}``
* ``GET  /weight_info``                  -> ``{"weight_version": str}``
* ``POST /weight_checker``               body ``{"action": "checksum"|"compare"|"reset", ...}``
* ``POST /pause?mode=...&clear_cache=...`` / ``POST /resume``

Only weight *metadata* (names, dtypes, shapes, ownership) travels as HTTP
JSON. Tensor payloads move over the NCCL/IPC transfer engine initialized by
``init_transfer_engine`` — ``update_weights`` therefore refuses any payload
that is not JSON-serializable instead of attempting to serialize tensors.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from .config import VLLMConfig
from .errors import VLLMResponseError
from .http import Transport, UrllibTransport, decode_json, raise_for_api_error, raise_for_status

PauseMode = Literal["abort", "wait", "keep"]


class VLLMWeightClient:
    """Thin, strict HTTP client for the weight-update control endpoints."""

    def __init__(self, config: VLLMConfig, transport: Transport | None = None):
        self._supports_tensor_names = False
        self._config = config
        self._transport = (
            transport
            if transport is not None
            else UrllibTransport(config.base_url, config.request_timeout_seconds)
        )

    async def init_transfer_engine(self, init_info: Mapping[str, Any]) -> None:
        """Initialize the server's weight transfer engine (NCCL/IPC backends)."""
        if not isinstance(init_info, Mapping):
            raise ValueError("init_info must be a mapping of engine metadata")
        payload = await self._post(
            "/init_weight_transfer_engine", {"init_info": dict(init_info)}
        )
        raise_for_api_error(payload)

    async def start_update(self) -> None:
        """Begin a weight update round on the server."""
        payload = await self._post("/start_weight_update", None)
        raise_for_api_error(payload)

    async def update_weights(
        self, update_info: Mapping[str, Any] | Sequence[Mapping[str, Any]]
    ) -> None:
        """Send weight metadata for one update chunk.

        ``update_info`` is the server's ``WeightTransferUpdatePayload``
        (``dict[str, Any] | list[dict[str, Any]]``): metadata only. Tensor
        data flows over the transfer engine, never through this JSON body.
        """
        try:
            json.dumps(update_info)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "update_info must be JSON-serializable weight metadata; "
                "tensors travel over the transfer engine, not HTTP JSON "
                f"({exc})"
            ) from exc
        payload = await self._post("/update_weights", {"update_info": update_info})
        raise_for_api_error(payload)

    async def finish_update(self, weight_version: str | None = None) -> None:
        """Finish the weight update round and optionally label the new weights."""
        if weight_version is not None and not isinstance(weight_version, str):
            raise ValueError("weight_version must be a string or None")
        payload = await self._post(
            "/finish_weight_update", {"weight_version": weight_version}
        )
        raise_for_api_error(payload)

    async def current_version(self) -> str:
        """Return the server's current weight version label."""
        payload = await self._get("/weight_info")
        raise_for_api_error(payload)
        version = payload.get("weight_version") if isinstance(payload, dict) else None
        if not isinstance(version, str):
            raise VLLMResponseError(
                f"weight_info response must carry a string 'weight_version', "
                f"got {version!r}"
            )
        return version

    async def pause(self, mode: PauseMode = "abort", clear_cache: bool = True) -> None:
        """Pause generation; in-flight requests abort/wait/keep per ``mode``."""
        if mode not in ("abort", "wait", "keep"):
            raise ValueError(f"mode must be one of 'abort', 'wait', 'keep', got {mode!r}")
        payload = await self._post(
            "/pause",
            None,
            query={"mode": mode, "clear_cache": "true" if clear_cache else "false"},
        )
        raise_for_api_error(payload)

    async def resume(self) -> None:
        """Resume generation after a pause."""
        payload = await self._post("/resume", None)
        raise_for_api_error(payload)

    async def checksum(self, *, tensor_names: Sequence[str] | None = None) -> dict[str, str]:
        """Require explicit capability advertisement on the born checksum response."""
        body: dict[str, Any] = {"action": "checksum"}
        if tensor_names is not None:
            if not self._supports_tensor_names:
                raise NotImplementedError(
                    "sampled verification requires /weight_checker supports_tensor_names=true; "
                    "stock vLLM 0.33.1 only supports full checksums"
                )
            body["tensor_names"] = list(tensor_names)
        payload = await self._post("/weight_checker", body)
        raise_for_api_error(payload)
        checksums = payload.get("checksums") if isinstance(payload, dict) else None
        if (
            not isinstance(checksums, dict)
            or not all(isinstance(k, str) and isinstance(v, str) for k, v in checksums.items())
        ):
            raise VLLMResponseError(
                f"checksum response must carry a string->string 'checksums' "
                f"map, got {checksums!r}"
            )
        if tensor_names is None:
            self._supports_tensor_names = payload.get("supports_tensor_names") is True
        elif set(checksums) != set(tensor_names):
            raise VLLMResponseError("checksum response did not match requested tensor_names")
        return dict(checksums)

    async def compare(self, baseline: Mapping[str, str]) -> list[str]:
        """Compare current weights against ``baseline``; returns mismatching names."""
        if not isinstance(baseline, Mapping) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in baseline.items()
        ):
            raise ValueError("baseline must map weight names to checksum strings")
        payload = await self._post(
            "/weight_checker", {"action": "compare", "baseline": dict(baseline)}
        )
        raise_for_api_error(payload)
        mismatches = payload.get("mismatches") if isinstance(payload, dict) else None
        if not isinstance(mismatches, list) or not all(
            isinstance(item, str) for item in mismatches
        ):
            raise VLLMResponseError(
                f"compare response must carry a 'mismatches' string list, "
                f"got {mismatches!r}"
            )
        return list(mismatches)

    async def reset_weights(self) -> None:
        """Reset weights to their pre-update values via the checker action."""
        payload = await self._post("/weight_checker", {"action": "reset"})
        raise_for_api_error(payload)

    async def _post(
        self,
        path: str,
        json_body: Mapping[str, Any] | None,
        *,
        query: Mapping[str, str] | None = None,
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
