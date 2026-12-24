import asyncio
import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from tests.rl.public_config_fixtures import _make_config
from titaninfra.config import RLConfig, VLLMWeightConfig
from titaninfra.rl.backends.vllm.digest_extension import (
    FULL_CHECKSUM_BUFFER_ENV,
    FULL_CHECKSUM_MODE_ENV,
    FULL_CHECKSUM_REPLICA_ENV,
    full_digest_middleware,
)
from titaninfra.rl.runtime.monarch import _default_generator_server_spec

_MODULE = "titaninfra.rl.backends.vllm.digest_extension"


def test_stock_defaults_keep_legacy_weight_serialization_and_server_command():
    config = _make_config()
    assert config.weights.model_dump() == {
        "backend": "nccl",
        "verification_mode": "full",
        "full_verify_interval": 20,
        "sparse_cpu_offload": True,
        "transfer_dtype": "bfloat16",
        "nccl_base_port": 29500,
    }
    assert VLLMWeightConfig(full_checksum_mode="stock").model_dump() == config.weights.model_dump()
    assert VLLMWeightConfig(match_inkling2_hf_export_dtypes=False).model_dump() == config.weights.model_dump()
    command, _, env = _default_generator_server_spec(config, "/local/hf")
    assert "--middleware" not in command
    assert FULL_CHECKSUM_MODE_ENV not in dict(env)
    assert FULL_CHECKSUM_BUFFER_ENV not in dict(env)


@pytest.mark.parametrize("value", [1, 0, "true", None])
def test_inkling_export_precision_is_a_strict_boolean(value):
    with pytest.raises(ValidationError, match="match_inkling2_hf_export_dtypes"):
        VLLMWeightConfig(match_inkling2_hf_export_dtypes=value)


def test_inkling_export_precision_rejects_sparse_and_other_model_families():
    with pytest.raises(ValidationError, match="dense NCCL"):
        VLLMWeightConfig(backend="sparse_nccl", match_inkling2_hf_export_dtypes=True)
    with pytest.raises(ValidationError, match="requires inkling2_loop/Mini"):
        _make_config(weights=VLLMWeightConfig(match_inkling2_hf_export_dtypes=True))


@pytest.mark.parametrize(
    ("mode", "buffer", "expected_mib"),
    [("profile", None, 16), ("pinned", None, 16), ("pinned", 1, 1), ("pinned", 64, 64)],
)
def test_full_checksum_launch(mode, buffer, expected_mib):
    data = _make_config().model_dump()
    data["weights"].update(full_checksum_mode=mode, full_checksum_buffer_mib=buffer)
    config = RLConfig.model_validate(data)
    assert config.weights.model_dump()["full_checksum_mode"] == mode
    command, _, env = _default_generator_server_spec(config, "/local/hf")
    assert command[-4:] == (
        "--worker-extension-cls",
        f"{_MODULE}.DigestWorker",
        "--middleware",
        f"{_MODULE}.full_digest_middleware",
    )
    assert dict(env)[FULL_CHECKSUM_MODE_ENV] == mode
    assert dict(env)[FULL_CHECKSUM_BUFFER_ENV] == str(expected_mib)
    assert dict(env)[FULL_CHECKSUM_REPLICA_ENV] == "0"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"full_checksum_mode": "fast"},
        {"full_checksum_mode": "profile", "verification_mode": "sampled"},
        {"full_checksum_mode": "pinned", "verification_mode": "sampled"},
        {"full_checksum_mode": "stock", "full_checksum_buffer_mib": 16},
        {"full_checksum_mode": "profile", "full_checksum_buffer_mib": 16},
        *({"full_checksum_mode": "pinned", "full_checksum_buffer_mib": value} for value in [0, 65, True, "16", 16.0]),
    ],
)
def test_invalid_full_checksum_settings(kwargs):
    with pytest.raises(ValidationError):
        VLLMWeightConfig(**kwargs)


def test_sampled_server_keeps_existing_middleware():
    config = _make_config(weights=VLLMWeightConfig(verification_mode="sampled"))
    command, _, env = _default_generator_server_spec(config, "/local/hf")
    assert command[-2:] == ("--middleware", f"{_MODULE}.digest_middleware")
    assert FULL_CHECKSUM_MODE_ENV not in dict(env)


def _request(body, rpc):
    async def payload():
        return body

    return SimpleNamespace(
        method="POST",
        url=SimpleNamespace(path="/weight_checker"),
        json=payload,
        app=SimpleNamespace(state=SimpleNamespace(engine_client=SimpleNamespace(collective_rpc=rpc))),
    )


def test_full_middleware_keeps_all_worker_keys_and_stock_response_format():
    async def rpc(method, *, args):
        assert method == "titaninfra_full_checksum"
        assert len(args) == 1 and len(args[0]) == 32
        return [
            {"tp0:weight": "1" * 64, "tp0:bias": "2" * 64},
            {"tp1:weight": "3" * 64},
        ]

    async def passthrough(_request):
        pytest.fail("full checksum unexpectedly delegated")

    response = asyncio.run(full_digest_middleware(_request({"action": "checksum"}, rpc), passthrough))
    assert json.loads(response.body) == {
        "checksums": {
            "tp0:weight": "1" * 64,
            "tp0:bias": "2" * 64,
            "tp1:weight": "3" * 64,
        }
    }


@pytest.mark.parametrize(
    "body",
    [
        {"action": "compare"},
        {"action": "reset"},
        {"action": "checksum", "tensor_names": ["a"]},
    ],
)
def test_full_middleware_delegates_other_actions_and_named_checksums(body):
    async def rpc(*_args, **_kwargs):
        pytest.fail("unexpected full-checksum RPC")

    async def passthrough(request):
        return await request.json()

    assert asyncio.run(full_digest_middleware(_request(body, rpc), passthrough)) == body


@pytest.mark.parametrize("shards", [[], [{}], [{"a": "1" * 64}, {"a": "2" * 64}]])
def test_full_middleware_rejects_incomplete_or_duplicate_worker_results(shards):
    async def rpc(*_args, **_kwargs):
        return shards

    with pytest.raises(RuntimeError, match="full vLLM"):
        asyncio.run(full_digest_middleware(_request({"action": "checksum"}, rpc), None))


def test_worker_uses_locally_configured_buffer_and_emits_correlated_timing(monkeypatch, caplog):
    from titaninfra.rl.backends.vllm import full_checksum as implementation
    from titaninfra.rl.backends.vllm.digest_extension import DigestWorker

    model = object()
    worker = DigestWorker()
    worker.model_runner = SimpleNamespace(get_model=lambda: model)
    worker._weight_checksum_prefix = lambda: "tp0:"
    monkeypatch.setenv(FULL_CHECKSUM_MODE_ENV, "pinned")
    monkeypatch.setenv(FULL_CHECKSUM_BUFFER_ENV, "8")
    monkeypatch.setenv(FULL_CHECKSUM_REPLICA_ENV, "3")

    def calculate(value, *, prefix, mode, buffer_bytes):
        assert value is model
        assert (prefix, mode, buffer_bytes) == ("tp0:", "pinned", 8 << 20)
        return {"tp0:weight": "a" * 64}, {
            "mode": mode,
            "tensor_bytes": 10,
            "wall_seconds": 0.5,
        }

    monkeypatch.setattr(implementation, "full_checksum", calculate)
    with caplog.at_level("INFO", logger="vllm.titaninfra.digest"):
        assert worker.titaninfra_full_checksum("request") == {"tp0:weight": "a" * 64}
    record = json.loads(caplog.messages[-1].split(" ", 1)[1])
    assert record["request_id"] == "request"
    assert record["replica"] == "3"
    assert record["worker_prefix"] == "tp0:"
    assert record["wall_seconds"] == 0.5
