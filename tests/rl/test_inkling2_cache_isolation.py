import asyncio
import base64
import io
import json

import numpy as np
import pytest
from pydantic import ValidationError

from examples.rl.inkling2_mini_grpo import build_config
from examples.rl.kimi_math import make_kimi_math_config
from titaninfra.rl import RLConfig
from titaninfra.rl.backends.vllm.client import VLLMGenerateClient
from titaninfra.rl.backends.vllm.config import VLLMConfig
from titaninfra.rl.backends.vllm.errors import VLLMResponseError
from titaninfra.rl.backends.vllm.http import HttpResponse
from titaninfra.rl.expert_replay import ExpertReplayConfig
from titaninfra.rl.runtime import monarch

_FIELD = "inkling2_r3_cache_isolation"
_R3 = ExpertReplayConfig(enabled=True, num_hidden_layers=1, top_k=1, num_experts=2)


class Transport:
    def __init__(self, **fields):
        self.fields = fields
        self.payloads = []
        routes = io.BytesIO()
        np.save(routes, np.zeros((1, 1, 1), dtype=np.uint8), allow_pickle=False)
        self.routes = base64.b64encode(routes.getvalue()).decode("ascii")

    async def request(self, method, path, *, json_body):
        assert (method, path) == ("POST", "/inference/v1/generate")
        self.payloads.append(json_body)
        response = {
            "request_id": json_body["request_id"],
            "choices": [
                {
                    "token_ids": [2],
                    "finish_reason": "length",
                    "logprobs": {"content": [{"token_id": 2, "logprob": -0.5}]},
                    "routed_experts": self.routes,
                }
            ],
            **self.fields,
        }
        return HttpResponse(200, {}, json.dumps(response).encode())


def _client(transport, **config):
    return VLLMGenerateClient(
        VLLMConfig(base_url="http://127.0.0.1:8000", **config),
        transport,
        detokenize=lambda _: "reply",
        expert_replay=_R3,
    )


def test_mini_isolates_by_default_and_preserves_historical_cache_wire(tmp_path):
    recipe = build_config(tmp_path, saturated=True)
    payload = recipe.model_dump()
    assert payload["generator"][_FIELD] is True
    payload["generator"][_FIELD] = False
    historical = RLConfig.model_validate(payload)
    assert _FIELD not in historical.model_dump()["generator"]
    assert RLConfig.model_validate_json(historical.model_dump_json()).model_dump_json() == historical.model_dump_json()

    transport = Transport(usage={"prompt_tokens_details": {"cached_tokens": 0}})
    client = _client(transport)
    completion = asyncio.run(client.generate("one", [1]))
    assert "cache_salt" not in transport.payloads[0]
    assert completion.cache_salt is completion.cached_tokens is None

    base = _client(transport, cache_salt="configured")
    completion = asyncio.run(base.generate("two", [1]))
    assert transport.payloads[1]["cache_salt"] == "configured"
    assert completion.cache_salt is completion.cached_tokens is None


def test_isolation_uses_fresh_salts_on_retries_and_preserves_explicit_salt():
    transport = Transport(usage={"prompt_tokens_details": {"cached_tokens": 0}})
    client = _client(transport, enable_prefix_caching=True, inkling2_r3_cache_isolation=True)

    async def run():
        generated = [await client.generate(request, [1]) for request in ("one", "two", "one")]
        transport.fields["usage"]["prompt_tokens_details"]["cached_tokens"] = 1
        explicit = await client.generate("bridge", [1], cache_salt="tree-namespace")
        return generated, explicit

    generated, explicit = asyncio.run(run())
    salts = [payload["cache_salt"] for payload in transport.payloads]
    assert len(set(salts[:3])) == 3
    assert all(salt.startswith("inkling2-r3:") for salt in salts[:3])
    assert [item.cache_salt for item in generated] == salts[:3]
    assert all(item.cached_tokens == 0 for item in generated)
    assert salts[-1] == explicit.cache_salt == "tree-namespace"
    assert explicit.cached_tokens == 1


@pytest.mark.parametrize("receipt", [None, False, 0.0, "0", 1, -1])
def test_isolation_rejects_missing_or_nonzero_native_receipt(receipt):
    # A legacy top-level fallback cannot attest the native opt-in response.
    transport = Transport(
        num_cached_tokens=0,
        usage={"prompt_tokens_details": {"cached_tokens": receipt}} if receipt is not None else {},
    )
    client = _client(transport, enable_prefix_caching=True, inkling2_r3_cache_isolation=True)
    with pytest.raises(VLLMResponseError, match="expected native cached_tokens=0"):
        asyncio.run(client.generate("one", [1]))


@pytest.mark.parametrize(
    "extra",
    [{"enable_prefix_caching": False}, {"cache_salt": "shared"}, {_FIELD: "true"}],
)
def test_generator_validation_rejects_incompatible_settings(extra):
    options = {"enable_prefix_caching": True, _FIELD: True, **extra}
    with pytest.raises(ValidationError, match=_FIELD):
        VLLMConfig(base_url="http://127.0.0.1:8000", **options)


@pytest.mark.parametrize("invalid", ["kimi", "no_r3", "multi_turn"])
def test_root_validation_rejects_incompatible_recipe(tmp_path, invalid):
    recipe = (
        make_kimi_math_config(dump_folder=str(tmp_path / "dump"), ckpt_subdir="ckpt")
        if invalid == "kimi"
        else build_config(tmp_path, saturated=True)
    )
    payload = recipe.model_dump()
    payload["generator"].update(enable_prefix_caching=True, inkling2_r3_cache_isolation=True)
    if invalid == "no_r3":
        payload["algorithm"]["expert_replay"]["enabled"] = False
    elif invalid == "multi_turn":
        payload["environment"]["max_turns"] = 2
    with pytest.raises(ValidationError, match=_FIELD):
        RLConfig.model_validate(payload)


def test_public_config_adds_only_native_prompt_details_launch_flag(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "hf_quant_config.json").write_text("{}")
    monkeypatch.setenv("TITANINFRA_INKLING2_RAW", str(raw))
    monkeypatch.setattr(monarch, "_inkling2_plugin_pythonpath", lambda: "/plugin")
    opted_in = build_config(tmp_path, saturated=True)
    config = opted_in.model_dump()
    config["generator"][_FIELD] = False
    stock = RLConfig.model_validate(config)

    assert opted_in.model_dump()["generator"][_FIELD] is True
    base, base_port, base_env = monarch._default_generator_server_spec(stock, str(raw))
    changed, port, env = monarch._default_generator_server_spec(opted_in, str(raw))
    details = "--enable-prompt-tokens-details"
    assert changed.count("--enable-return-routed-experts") == changed.count("--enable-prefix-caching") == 1
    assert details not in base and changed.count(details) == 1
    assert tuple(arg for arg in changed if arg != details) == base
    assert (port, env) == (base_port, base_env)
