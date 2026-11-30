"""Immutable routed-experts wire artifact and its strict decoder.

vLLM's ``--enable-return-routed-experts`` returns one base64-encoded ``.npy``
payload per choice on ``/inference/v1/generate``: shape
``(prompt_tokens + sampled_tokens - 1, num_hidden_layers, top_k)`` (every
hidden layer counts, dense ones included), dtype ``uint8`` for at most 256
experts else ``uint16``, holding logical global expert IDs. Row ``i`` belongs
to input position ``i`` of ``prompt_token_ids + output_token_ids``; the last
sampled token has no row.

Decoding is strict end to end: validated base64, ``np.load`` with
``allow_pickle=False``, only ``uint8``/``uint16`` rank-3 arrays of exactly the
configured layer/top-k shape and row count, with every ID inside
``[0, num_experts)``. Anything else raises
:class:`~titaninfra.rl.backends.vllm.errors.VLLMResponseError` — malformed
routing is never replaced with zeros and never silently treated as native
routing. The stored ``data`` is a fresh C-contiguous ``.npy`` serialization
owned by the immutable record, so later mutation of the decoded array can
never corrupt the captured artifact.
"""

from __future__ import annotations

import base64
import binascii
import io
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from titaninfra.rl.backends.vllm.errors import VLLMResponseError

if TYPE_CHECKING:
    from titaninfra.rl.expert_replay import ExpertReplayConfig

__all__ = [
    "RoutedExpertsArtifact",
    "decode_routed_experts",
]

_ALLOWED_DTYPES = ("uint8", "uint16")


@dataclass(frozen=True, slots=True)
class RoutedExpertsArtifact:
    """Immutable captured MoE routing rows for one completion.

    ``data`` is the record-owned ``.npy`` serialization bytes; ``shape`` and
    ``dtype`` are the validated metadata carried alongside so consumers never
    re-parse the header. The record is frozen: captured routing can never be
    mutated in place. ``to_numpy()`` decodes a fresh, read-only array per
    call.
    """

    data: bytes
    shape: tuple[int, int, int]
    dtype: Literal["uint8", "uint16"]

    def __post_init__(self) -> None:
        if isinstance(self.data, (bytearray, memoryview)):
            object.__setattr__(self, "data", bytes(self.data))
        if not isinstance(self.data, bytes) or not self.data:
            raise ValueError(f"data must be non-empty bytes, got {self.data!r}")
        shape = tuple(self.shape)
        if (
            len(shape) != 3
            or any(isinstance(entry, bool) or not isinstance(entry, int) or entry < 1 for entry in shape)
        ):
            raise ValueError(f"shape must be a tuple of three positive ints, got {self.shape!r}")
        object.__setattr__(self, "shape", shape)
        if self.dtype not in _ALLOWED_DTYPES:
            raise ValueError(
                f"dtype must be one of {_ALLOWED_DTYPES}, got {self.dtype!r}"
            )

    def to_numpy(self) -> np.ndarray:
        """Decode the immutable payload to a fresh read-only array."""
        array = np.load(io.BytesIO(self.data), allow_pickle=False)
        array.setflags(write=False)
        return array


def decode_routed_experts(
    value: str, *, rows: int, spec: ExpertReplayConfig
) -> RoutedExpertsArtifact:
    """Strictly decode one base64 ``.npy`` routed-experts payload.

    ``rows`` is the exact row count the wire contract requires
    (``prompt_tokens + sampled_tokens - 1``); ``spec`` pins the expected
    ``(rows, num_hidden_layers, top_k)`` shape and the ``[0, num_experts)``
    ID range. Every violation raises :class:`VLLMResponseError`.
    """
    if not isinstance(value, str) or not value:
        raise VLLMResponseError(
            f"routed_experts must be a non-empty base64 string, got {value!r}"
        )
    try:
        raw = base64.b64decode(value.encode("ascii"), validate=True)
    except (UnicodeEncodeError, binascii.Error) as exc:
        raise VLLMResponseError(
            f"routed_experts is not valid base64: {exc}"
        ) from exc
    if not raw:
        raise VLLMResponseError("routed_experts decoded to empty bytes")
    try:
        array = np.load(io.BytesIO(raw), allow_pickle=False)
    except Exception as exc:
        raise VLLMResponseError(
            f"routed_experts is not a loadable .npy payload: {exc}"
        ) from exc
    if not isinstance(array, np.ndarray):
        raise VLLMResponseError(
            f"routed_experts must decode to a numpy array, got {type(array).__name__}"
        )
    dtype_name = array.dtype.name
    if dtype_name not in _ALLOWED_DTYPES:
        raise VLLMResponseError(
            f"routed_experts dtype must be one of {_ALLOWED_DTYPES}, "
            f"got {array.dtype!r}"
        )
    if array.ndim != 3:
        raise VLLMResponseError(
            f"routed_experts must be a rank-3 (rows, layers, top_k) array, "
            f"got rank {array.ndim} with shape {tuple(array.shape)!r}"
        )
    if isinstance(rows, bool) or not isinstance(rows, int) or rows < 0:
        raise VLLMResponseError(f"rows must be a non-negative integer, got {rows!r}")
    expected_shape = (rows, spec.num_hidden_layers, spec.top_k)
    if tuple(array.shape) != expected_shape:
        raise VLLMResponseError(
            f"routed_experts shape must be {expected_shape} "
            f"(rows, num_hidden_layers, top_k), got {tuple(array.shape)!r}"
        )
    if array.size and int(array.max()) >= spec.num_experts:
        raise VLLMResponseError(
            f"routed_experts contains expert IDs outside [0, {spec.num_experts})"
        )
    contiguous = np.ascontiguousarray(array)
    buffer = io.BytesIO()
    np.save(buffer, contiguous)
    return RoutedExpertsArtifact(
        data=buffer.getvalue(),
        shape=tuple(int(entry) for entry in contiguous.shape),
        dtype=dtype_name,  # type: ignore[arg-type]
    )
