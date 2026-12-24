"""Strict routed-experts artifact and typed config tests (R3 plan Task 1).

vLLM's ``--enable-return-routed-experts`` returns the routing rows of every
sampled request as a base64-encoded ``.npy`` payload per choice on
``/inference/v1/generate`` (shape ``(prompt + sampled - 1, layers, top_k)``).
These tests pin the immutable :class:`RoutedExpertsArtifact` storage, the
strict :func:`decode_routed_experts` validation and the
:class:`ExpertReplayConfig` defaults: every malformed schema branch fails
loudly with :class:`VLLMResponseError` and is never replaced with zeros.
"""

import base64
import dataclasses
import io
import pickle

import numpy as np
import pytest
from pydantic import ValidationError

from titaninfra.config import ExpertReplayConfig
from titaninfra.rl.backends.vllm.errors import VLLMResponseError
from titaninfra.rl.expert_replay import RoutedExpertsArtifact, decode_routed_experts


def _encode(array: np.ndarray) -> str:
    buffer = io.BytesIO()
    np.save(buffer, array)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _ids(shape: tuple[int, int, int], dtype, value: int = 0) -> np.ndarray:
    return np.full(shape, value, dtype=dtype)


def test_decode_round_trips_real_numpy_payload():
    # NOTE: a raw np.arange(2*27*6, dtype=np.uint8) wraps past 255 and would
    # plant IDs outside [0, num_experts); the fixture keeps the brief's arange
    # flavor but folds IDs into range so the payload is a valid capture.
    expected = np.arange(2 * 27 * 6, dtype=np.uint8).reshape(2, 27, 6) % 64
    buffer = io.BytesIO()
    np.save(buffer, expected)
    wire = buffer.getvalue()
    encoded = base64.b64encode(wire).decode("ascii")

    artifact = decode_routed_experts(encoded, rows=2, spec=ExpertReplayConfig(enabled=True))

    assert artifact.shape == (2, 27, 6)
    assert artifact.dtype == "uint8"
    assert artifact.data == wire  # exact bytes: an independent .npy serialization
    assert np.array_equal(artifact.to_numpy(), expected)


def test_decode_round_trips_uint16_payload():
    expected = (np.arange(2 * 27 * 6, dtype=np.uint16).reshape(2, 27, 6)) % 64
    artifact = decode_routed_experts(_encode(expected), rows=2, spec=ExpertReplayConfig(enabled=True))

    assert artifact.dtype == "uint16"
    assert artifact.shape == (2, 27, 6)
    assert np.array_equal(artifact.to_numpy(), expected)


def test_to_numpy_decodes_fresh_and_returns_read_only_array():
    source = np.arange(2 * 27 * 6, dtype=np.uint8).reshape(2, 27, 6) % 64
    artifact = decode_routed_experts(_encode(source), rows=2, spec=ExpertReplayConfig(enabled=True))

    first = artifact.to_numpy()
    second = artifact.to_numpy()

    assert first is not second
    assert not first.flags.writeable
    with pytest.raises(ValueError):
        first[0, 0, 0] = 1
    assert np.array_equal(artifact.to_numpy(), source)


def test_decode_re_serializes_fortran_order_payload_as_c_contiguous():
    # np.save preserves Fortran order on the wire; the immutable storage must
    # normalize to a C-contiguous copy.
    f_order = np.asfortranarray(np.arange(2 * 27 * 6, dtype=np.uint8).reshape(2, 27, 6) % 64)

    artifact = decode_routed_experts(_encode(f_order), rows=2, spec=ExpertReplayConfig(enabled=True))

    restored = artifact.to_numpy()
    assert restored.flags.c_contiguous
    assert artifact.shape == (2, 27, 6)
    assert np.array_equal(restored, f_order)


@pytest.mark.parametrize("value", ["!!!", "a", "Zm9v\nYmFy", "", "AA==AA==", 123])
def test_decode_rejects_invalid_base64(value):
    with pytest.raises(VLLMResponseError, match="base64"):
        decode_routed_experts(value, rows=2, spec=ExpertReplayConfig(enabled=True))


def test_decode_rejects_pickle_payload():
    payload = base64.b64encode(
        pickle.dumps(np.zeros((2, 27, 6), dtype=np.uint8))
    ).decode("ascii")
    with pytest.raises(VLLMResponseError):
        decode_routed_experts(payload, rows=2, spec=ExpertReplayConfig(enabled=True))


def test_decode_rejects_object_arrays():
    buffer = io.BytesIO()
    np.save(buffer, np.array([[["x"]]], dtype=object), allow_pickle=True)
    payload = base64.b64encode(buffer.getvalue()).decode("ascii")
    with pytest.raises(VLLMResponseError):
        decode_routed_experts(payload, rows=1, spec=ExpertReplayConfig(enabled=True))


@pytest.mark.parametrize("dtype", ["uint32", "int32", "int64", "float32", "bool"])
def test_decode_rejects_unsupported_dtypes(dtype):
    array = np.zeros((2, 27, 6), dtype=dtype)
    with pytest.raises(VLLMResponseError, match="dtype"):
        decode_routed_experts(_encode(array), rows=2, spec=ExpertReplayConfig(enabled=True))


@pytest.mark.parametrize("shape", [(2, 27), (2, 27, 6, 1), (6,)])
def test_decode_rejects_wrong_rank(shape):
    array = np.zeros(shape, dtype=np.uint8)
    with pytest.raises(VLLMResponseError, match="rank"):
        decode_routed_experts(_encode(array), rows=2, spec=ExpertReplayConfig(enabled=True))


def test_decode_rejects_wrong_layer_and_top_k_counts():
    with pytest.raises(VLLMResponseError, match=r"\(2, 27, 6\)"):
        decode_routed_experts(_encode(_ids((2, 26, 6), np.uint8)), rows=2, spec=ExpertReplayConfig(enabled=True))
    with pytest.raises(VLLMResponseError, match=r"\(2, 27, 6\)"):
        decode_routed_experts(_encode(_ids((2, 27, 5), np.uint8)), rows=2, spec=ExpertReplayConfig(enabled=True))


def test_decode_honors_custom_layer_and_top_k_spec():
    spec = ExpertReplayConfig(enabled=True, num_hidden_layers=3, top_k=2, num_experts=8)
    array = _ids((4, 3, 2), np.uint8, value=7)

    artifact = decode_routed_experts(_encode(array), rows=4, spec=spec)

    assert artifact.shape == (4, 3, 2)
    assert np.array_equal(artifact.to_numpy(), array)


@pytest.mark.parametrize("rows", [1, 3, 0, -1, True, "2"])
def test_decode_rejects_wrong_row_count(rows):
    payload = _encode(_ids((2, 27, 6), np.uint8))
    with pytest.raises(VLLMResponseError, match="rows"):
        decode_routed_experts(payload, rows=rows, spec=ExpertReplayConfig(enabled=True))


@pytest.mark.parametrize("bad_id", [64, 255])
def test_decode_rejects_expert_ids_outside_configured_range(bad_id):
    array = _ids((2, 27, 6), np.uint8)
    array[1, 26, 5] = bad_id
    with pytest.raises(VLLMResponseError, match=r"\[0, 64\)"):
        decode_routed_experts(_encode(array), rows=2, spec=ExpertReplayConfig(enabled=True))


def test_decode_rejects_out_of_range_uint16_ids():
    array = _ids((2, 27, 6), np.uint16)
    array[0, 0, 0] = 64
    with pytest.raises(VLLMResponseError, match=r"\[0, 64\)"):
        decode_routed_experts(_encode(array), rows=2, spec=ExpertReplayConfig(enabled=True))


def test_decode_accepts_boundary_and_all_zero_ids():
    boundary = _ids((2, 27, 6), np.uint8, value=63)
    artifact = decode_routed_experts(_encode(boundary), rows=2, spec=ExpertReplayConfig(enabled=True))
    assert np.array_equal(artifact.to_numpy(), boundary)

    zeros = _ids((2, 27, 6), np.uint16)
    artifact = decode_routed_experts(_encode(zeros), rows=2, spec=ExpertReplayConfig(enabled=True))
    assert np.array_equal(artifact.to_numpy(), zeros)


def test_artifact_record_is_frozen_with_exact_metadata():
    artifact = decode_routed_experts(_encode(_ids((2, 27, 6), np.uint8)), rows=2, spec=ExpertReplayConfig(enabled=True))

    assert isinstance(artifact, RoutedExpertsArtifact)
    assert artifact.shape == (2, 27, 6)
    assert artifact.dtype == "uint8"
    with pytest.raises(dataclasses.FrozenInstanceError):
        artifact.shape = (1, 1, 1)  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        artifact.data = b"other"  # type: ignore[misc]


def test_artifact_constructor_validates_metadata():
    with pytest.raises(ValueError):
        RoutedExpertsArtifact(data=b"", shape=(2, 27, 6), dtype="uint8")
    with pytest.raises(ValueError):
        RoutedExpertsArtifact(data=b"payload", shape=(2, 27), dtype="uint8")
    with pytest.raises(ValueError):
        RoutedExpertsArtifact(data=b"payload", shape=(2, 27, 0), dtype="uint8")
    with pytest.raises(ValueError):
        RoutedExpertsArtifact(data=b"payload", shape=(2, 27, 6), dtype="int32")  # type: ignore[arg-type]


def test_artifact_coerces_bytearray_to_immutable_bytes():
    artifact = RoutedExpertsArtifact(data=bytearray(b"payload"), shape=(1, 1, 1), dtype="uint8")
    assert type(artifact.data) is bytes
    assert artifact.data == b"payload"


def test_expert_replay_config_defaults_to_disabled():
    spec = ExpertReplayConfig()
    assert spec.enabled is False
    assert spec.num_hidden_layers == 27
    assert spec.top_k == 6
    assert spec.num_experts == 64
    assert spec.record_artifacts is False


def test_expert_replay_config_fields_are_strict():
    with pytest.raises(ValidationError):
        ExpertReplayConfig(enabled=1)
    with pytest.raises(ValidationError):
        ExpertReplayConfig(record_artifacts="yes")
    for field in ("num_hidden_layers", "top_k", "num_experts"):
        for bad in (0, -1, True, 1.5, "27"):
            with pytest.raises(ValidationError):
                ExpertReplayConfig(**{field: bad})
    with pytest.raises(ValidationError):
        ExpertReplayConfig(unexpected_field=True)


def test_expert_replay_config_is_frozen():
    spec = ExpertReplayConfig(enabled=True)
    with pytest.raises(ValidationError):
        spec.enabled = False
