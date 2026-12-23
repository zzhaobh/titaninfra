"""Contract tests for the vLLM weight-management request timeout."""

from __future__ import annotations

import pytest

from titaninfra.rl.backends.vllm.config import VLLMConfig
from titaninfra.rl.backends.vllm.http import Transport
from titaninfra.rl.backends.vllm.weights import VLLMWeightClient


class _RecordingTransport(Transport):
    """Transport that records the timeout it was built with."""

    def __init__(self, base_url: str, timeout_seconds: float):
        self.base_url = base_url
        self.timeout_seconds = timeout_seconds
        self.requests: list[tuple[str, str]] = []

    async def request(self, method, path, *, json_body=None, query=None):
        self.requests.append((method, path))
        return {"checksums": {}}


def test_weight_client_uses_a_longer_budget_for_weight_endpoints():
    config = VLLMConfig(
        base_url="http://127.0.0.1:18400",
        request_timeout_seconds=30.0,
        weight_request_timeout_seconds=1800.0,
    )
    client = VLLMWeightClient(config)
    assert client._transport._timeout == 30.0
    assert client._weight_transport._timeout == 1800.0


def test_weight_request_timeout_defaults_to_the_generation_timeout():
    config = VLLMConfig(base_url="http://127.0.0.1:18400", request_timeout_seconds=45.0)
    client = VLLMWeightClient(config)
    assert client._weight_transport._timeout == 45.0


def test_an_injected_transport_serves_both_callers():
    config = VLLMConfig(base_url="http://127.0.0.1:18400")
    transport = _RecordingTransport(config.base_url, 30.0)
    client = VLLMWeightClient(config, transport=transport)
    assert client._weight_transport is transport


def test_weight_request_timeout_must_be_positive():
    with pytest.raises(ValueError):
        VLLMConfig(
            base_url="http://127.0.0.1:18400",
            weight_request_timeout_seconds=0.0,
        )
