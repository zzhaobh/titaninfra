"""Verification policy, scoped evidence and failure gates."""

import asyncio
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from titaninfra.rl.backends.vllm.config import VLLMConfig
from titaninfra.rl.backends.vllm.weights import VLLMWeightClient
from titaninfra.rl.config import VLLMWeightConfig
from titaninfra.rl.services.generator import GeneratorService, _sample_names
from titaninfra.rl.services.generator_pool import GeneratorPool

CONFIG = VLLMConfig(base_url="http://127.0.0.1:18090")
NAMES = tuple(f"tensor{i}" for i in range(64))


def test_defaults_and_interval():
    assert VLLMWeightConfig().verification_mode == "full"
    assert VLLMWeightConfig().full_verify_interval == 20
    with pytest.raises(ValidationError):
        VLLMWeightConfig(full_verify_interval=0)


def test_rotation():
    assert _sample_names(NAMES, 1) == _sample_names(reversed(NAMES), 1)
    assert set(_sample_names(NAMES, 1)) != set(_sample_names(NAMES, 2))


def service(mode="sampled"):
    client = AsyncMock()
    client.current_version.return_value = "default"
    client.checksum.side_effect = lambda tensor_names=NAMES: dict.fromkeys(tensor_names, client.current_version.return_value)
    generator = GeneratorService(CONFIG, detokenize=str, weight_client=client, generate_client=object(),
                                 weights=VLLMWeightConfig(verification_mode=mode, full_verify_interval=3), final_version=5)
    asyncio.run(generator.start())
    client.checksum.assert_awaited_once_with()
    return generator, client


def publish(generator, client, version, restore=False):
    client.current_version.return_value = str(version)
    asyncio.run(generator.pause())
    method = generator.restore if restore else generator.verify_and_resume
    return asyncio.run(method(version, SimpleNamespace(policy_version=version, weight_version=str(version))))


@pytest.mark.parametrize("mode", ["full", "sampled"])
def test_schedule_and_scope(mode):
    generator, client = service(mode)
    for v in range(1, 6):
        evidence = publish(generator, client, v)
        metrics = evidence.verification_metrics()
        sampled = mode == "sampled" and v in (1, 2, 4)
        assert metrics["weights/verification_mode"] == ("sampled" if sampled else "full")
        assert metrics["weights/verified_tensor_count"] == len(evidence.changed_keys) == (16 if sampled else 64)
        assert metrics["weights/total_tensor_count"] == 64
        assert metrics["weights/last_full_verified_version"] == (v // 3 * 3 if sampled else v)


def test_restore_full():
    generator, client = service()
    assert publish(generator, client, 4, restore=True).checksum_count == 64
    assert client.checksum.await_args.kwargs == {}


def test_replica_mismatch():
    evidence = publish(*service(), 1)
    bad = replace(evidence, sampled_digests=(("wrong", "digest"),))
    with pytest.raises(RuntimeError, match="mismatch"):
        GeneratorPool._aggregate(None, [evidence, bad])


def test_rpc_failure():
    generator, client = service()
    client.checksum.side_effect = TimeoutError("checksum")
    with pytest.raises(TimeoutError):
        publish(generator, client, 1)
    client.resume.assert_not_awaited()


def test_stock_server_refused_before_sample_rpc():
    client = VLLMWeightClient(CONFIG)
    client._post = AsyncMock(return_value={"checksums": {"a": "digest"}})
    asyncio.run(client.checksum())
    with pytest.raises(NotImplementedError, match="supports_tensor_names"):
        asyncio.run(client.checksum(tensor_names=["a"]))
    # The weight endpoints use their own transport so the full-model
    # checksum can outlast the generation request timeout.
    client._post.assert_awaited_once_with(
        "/weight_checker",
        {"action": "checksum"},
        transport=client._weight_transport,
    )
