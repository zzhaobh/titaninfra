"""Schema, compatibility and validation for vLLM rollout tuning."""

import json

import pytest
from pydantic import ValidationError

from titaninfra.config import VLLMConfig
from titaninfra.config.vllm import DEFAULT_SERVER_MAX_MODEL_LEN

_URL = "http://localhost:18091"


def test_vllm_tuning_schema_explains_defaults_units_and_dependencies():
    fields = VLLMConfig.model_json_schema()["properties"]
    assert fields["max_tokens"]["default"] == 256
    assert fields["max_tokens"]["minimum"] == 1
    assert "generated-token" in fields["max_tokens"]["description"]
    assert str(DEFAULT_SERVER_MAX_MODEL_LEN) in fields["max_model_len"]["description"]
    assert fields["gpu_memory_utilization"]["exclusiveMinimum"] == 0
    assert fields["gpu_memory_utilization"]["exclusiveMaximum"] == 1
    assert fields["sleep_level"]["enum"] == [1, 2]
    assert "enable_sleep_mode=true" in fields["sleep_mode_offload_cudagraph"]["description"]
    assert "enforce_eager=false" in fields["sleep_mode_offload_cudagraph"]["description"]
    for name in ("max_model_len", "max_num_seqs", "max_num_batched_tokens"):
        assert fields[name]["default"] is None
        assert fields[name]["anyOf"][0] == {"minimum": 1, "type": "integer"}
    for name in ("async_scheduling", "enable_prefix_caching", "enforce_eager", "sleep_preserve_parameter_names"):
        assert fields[name]["description"]


def test_vllm_tuning_legacy_payload_and_large_explicit_values():
    legacy = VLLMConfig.model_validate_json(json.dumps({"base_url": _URL, "sleep_level": 2}))
    assert (legacy.max_model_len, legacy.max_num_seqs, legacy.max_num_batched_tokens) == (None, None, None)
    assert legacy.sleep_level == 2
    assert legacy.max_tokens == 256 and legacy.gpu_memory_utilization == 0.85

    explicit = VLLMConfig(
        base_url=_URL,
        max_tokens=200_000,
        max_model_len=1_048_576,
        max_num_seqs=320,
        max_num_batched_tokens=131_072,
        gpu_memory_utilization=0.999,
        enable_sleep_mode=True,
        sleep_preserve_parameter_names=["visual.*"],
        sleep_mode_offload_cudagraph=True,
        enforce_eager=False,
        async_scheduling=True,
        enable_prefix_caching=True,
    )
    assert VLLMConfig.model_validate_json(explicit.model_dump_json()) == explicit


@pytest.mark.parametrize("name", ["max_tokens", "max_model_len", "max_num_seqs", "max_num_batched_tokens"])
@pytest.mark.parametrize("value", [True, 1.0, "1", 0, -1])
def test_vllm_tuning_token_and_sequence_counts_are_positive_integers(name, value):
    with pytest.raises(ValidationError, match=name):
        VLLMConfig(base_url=_URL, **{name: value})
    assert getattr(VLLMConfig(base_url=_URL, **{name: 1}), name) == 1


@pytest.mark.parametrize(
    ("enable_sleep_mode", "enforce_eager", "dependency"),
    [(False, False, "enable_sleep_mode=True"), (True, True, "enforce_eager=False")],
)
def test_vllm_tuning_graph_offload_requires_sleep_and_graphs(enable_sleep_mode, enforce_eager, dependency):
    with pytest.raises(ValidationError, match=dependency):
        VLLMConfig(
            base_url=_URL,
            enable_sleep_mode=enable_sleep_mode,
            enforce_eager=enforce_eager,
            sleep_mode_offload_cudagraph=True,
        )
