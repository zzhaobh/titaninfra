"""Wire tests for the narrow native-vLLM 0.35.0 token-in/token-out HTTP backend.

All server interaction in these tests hits a real local ``http.server`` over a
real socket; no vLLM code is imported. The response fixtures mirror the remote
``GenerateTokensResponse`` schema verified against vLLM 0.33.1
(``vllm/entrypoints/scale_out/token_in_token_out/protocol.py``).
"""

import asyncio
import base64
import hashlib
import io
import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest
from pydantic import ValidationError

from tests.rl.vllm_response_support import _config, _FakeTransport, _tokens_response
from titaninfra.config import ExpertReplayConfig, VLLMConfig
from titaninfra.rl.backends.vllm.client import VLLMGenerateClient
from titaninfra.rl.backends.vllm.errors import (
    VLLMBackendError,
    VLLMHTTPError,
    VLLMResponseError,
    VLLMTransportError,
    VLLMUnsupportedSchemaError,
    VLLMVersionMismatchError,
)


def _routed_experts_payload(rows=4, dtype=np.uint8, layers=27, top_k=6, value=3):
    array = np.full((rows, layers, top_k), value, dtype=dtype)
    buffer = io.BytesIO()
    np.save(buffer, array)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


class _RecordingHandler(BaseHTTPRequestHandler):
    """Serves canned responses and records the last request for assertions."""

    canned_status = 200
    canned_body = None  # dict | None
    delay_seconds = 0.0

    def _handle(self):
        type(self).last_request = {
            "method": self.command,
            "path": self.path,
            "headers": dict(self.headers),
            "body": self.rfile.read(int(self.headers.get("Content-Length", 0) or 0)),
        }
        if type(self).delay_seconds:
            import time

            time.sleep(type(self).delay_seconds)
        body = type(self).canned_body
        payload = b"" if body is None else json.dumps(body).encode("utf-8")
        self.send_response(type(self).canned_status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        try:
            self.wfile.write(payload)
        except BrokenPipeError:
            pass  # Expected when the client exercises its timeout path.

    do_POST = _handle
    do_GET = _handle

    def log_message(self, *args):  # keep pytest output clean
        pass


@pytest.fixture()
def server():
    handler = type(
        "Handler",
        (_RecordingHandler,),
        {"canned_status": 200, "canned_body": None, "delay_seconds": 0.0, "last_request": None},
    )
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", handler
    httpd.shutdown()
    httpd.server_close()
    thread.join(timeout=5)


def _client(server, *, detokenize=lambda token_ids: "42", parse_completion=None, expert_replay=None, **config_overrides):
    base_url, _ = server
    kwargs = {"detokenize": detokenize}
    if parse_completion is not None:
        kwargs["parse_completion"] = parse_completion
    if expert_replay is not None:
        kwargs["expert_replay"] = expert_replay
    return VLLMGenerateClient(_config(base_url=base_url, **config_overrides), **kwargs)


def _run(coro):
    return asyncio.run(coro)


# ---------------------------------------------------------------------------
# VLLMConfig validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "params",
    [
        {},
        {"regex": "x", "choice": ["x"]},
        {"json_schema": ""},
        {"regex": ""},
        {"grammar": ""},
        {"choice": []},
        {"choice": ["x", ""]},
        {"choice": [1]},
        {"json_schema": {"const": object()}},
        {"json_schema": {"enum": [float("nan")]}},
        {"json_schema": {"maximum": float("inf")}},
        {"regex": "x", "disable_any_whitespace": 1},
        {"regex": "x", "disable_additional_properties": "true"},
        {"regex": "x", "whitespace_pattern": "x"},
        {"regex": "x", "structural_tag": "x"},
        {"regex": "x", "json_object": True},
    ],
)
def test_config_rejects_invalid_structured_outputs(params):
    with pytest.raises(ValidationError, match="structured_outputs"):
        _config(structured_outputs=params)


@pytest.mark.parametrize(
    "params, expected, kind",
    [
        (
            {"json_schema": {"type": "object"}, "disable_additional_properties": True},
            {"json": {"type": "object"}, "disable_additional_properties": True},
            "json",
        ),
        (
            {"json_schema": "{}", "disable_any_whitespace": True},
            {"json": "{}", "disable_any_whitespace": True},
            "json",
        ),
        ({"regex": "[0-9]+"}, {"regex": "[0-9]+"}, "regex"),
        ({"choice": ("a", "b")}, {"choice": ["a", "b"]}, "choice"),
        ({"grammar": 'root ::= "x"'}, {"grammar": 'root ::= "x"'}, "grammar"),
    ],
)
def test_generate_structured_outputs_wire_and_audit(server, caplog, params, expected, kind):
    _, handler = server
    handler.canned_body = _tokens_response()
    client = _client(server, structured_outputs=params)
    with caplog.at_level(logging.DEBUG, logger=VLLMGenerateClient.__module__):
        _run(client.generate("req-1", [5]))
    payload = json.loads(handler.last_request["body"])
    assert payload["sampling_params"]["structured_outputs"] == expected
    assert "structured_outputs" not in payload
    (record,) = [r for r in caplog.records if hasattr(r, "constraint_type")]
    assert record.request_id == "req-1"
    assert record.constraint_type == kind
    assert record.constraint_sha256 == hashlib.sha256(json.dumps(expected).encode()).hexdigest()[:12]


def test_generate_default_payload_bytes_without_structured_outputs(server):
    _, handler = server
    handler.canned_body = _tokens_response()
    _run(_client(server).generate("req-1", [5]))
    assert handler.last_request["body"] == (
        b'{"request_id": "req-1", "token_ids": [5], "sampling_params": {"temperature": 0.5, '
        b'"top_p": 1.0, "top_k": 0, "max_tokens": 256, "logprobs": 1, "detokenize": false}, '
        b'"output_mode": "tokens", "return_token_ids": true, "stream": false}'
    )


def test_config_normalizes_trailing_slash():
    assert _config(base_url="http://127.0.0.1:8000/").base_url == "http://127.0.0.1:8000"


@pytest.mark.parametrize(
    "base_url",
    [
        "",
        "localhost:8000",
        "ftp://127.0.0.1:8000",
        "http://",
        "http:///path",
        "http://user@:8000",
    ],
)
def test_config_rejects_malformed_base_url(base_url):
    with pytest.raises(ValidationError):
        _config(base_url=base_url)


def test_config_rejects_nonpositive_timeout():
    with pytest.raises(ValidationError):
        _config(request_timeout_seconds=0.0)
    with pytest.raises(ValidationError):
        _config(request_timeout_seconds=-1.0)


def test_config_rejects_nonpositive_token_budget():
    with pytest.raises(ValidationError):
        _config(max_tokens=0)
    with pytest.raises(ValidationError):
        _config(max_tokens=-3)


def test_config_rejects_negative_temperature():
    with pytest.raises(ValidationError):
        _config(temperature=-0.5)


def test_config_rejects_nonfinite_temperature():
    with pytest.raises(ValidationError):
        _config(temperature=float("inf"))


def test_config_rejects_zero_temperature_for_training_logprobs():
    with pytest.raises(ValidationError, match="temperature"):
        _config(temperature=0.0)


@pytest.mark.parametrize("top_p", [0.0, -0.1, 1.5, float("nan")])
def test_config_rejects_invalid_top_p(top_p):
    with pytest.raises(ValidationError):
        _config(top_p=top_p)


def test_config_rejects_negative_top_k():
    with pytest.raises(ValidationError):
        _config(top_k=-1)


def test_config_rejects_negative_policy_version():
    with pytest.raises(ValidationError):
        _config(policy_version=-1)


def test_config_rejects_empty_cache_salt():
    with pytest.raises(ValidationError):
        _config(cache_salt="")


def test_config_rejects_overlong_cache_salt():
    with pytest.raises(ValidationError):
        _config(cache_salt="x" * 1025)


def test_config_accepts_max_length_cache_salt():
    assert len(_config(cache_salt="x" * 1024).cache_salt) == 1024


def test_config_rejects_empty_expected_weight_version():
    with pytest.raises(ValidationError):
        _config(expected_weight_version="")


def test_config_defaults_to_empty_stop_token_ids():
    assert _config().stop_token_ids == ()


def test_config_accepts_stop_token_ids():
    assert _config(stop_token_ids=(163585, 163586)).stop_token_ids == (163585, 163586)


def test_config_coerces_stop_token_ids_list_to_tuple():
    assert _config(stop_token_ids=[163586]).stop_token_ids == (163586,)


@pytest.mark.parametrize("bad_ids", [(-1,), (1.5,), ("163586",), (True,)])
def test_config_rejects_invalid_stop_token_ids(bad_ids):
    with pytest.raises(ValidationError, match="stop_token_ids"):
        _config(stop_token_ids=bad_ids)


def test_config_rejects_extra_fields():
    with pytest.raises(ValidationError):
        _config(some_unknown_field=True)


def test_config_is_frozen():
    with pytest.raises(ValidationError):
        _config().base_url = "http://127.0.0.1:1"


def test_config_exposes_no_vllm_types():
    cfg = _config(cache_salt="s3", expected_weight_version="w9")
    assert type(cfg.cache_salt) is str
    assert type(cfg.expected_weight_version) is str
    assert type(cfg.policy_version) is int


# ---------------------------------------------------------------------------
# max_model_len: optional strict server context length
# ---------------------------------------------------------------------------
#
# ``max_model_len`` is the vLLM server-side context window the recipe targets
# (prompt + response budget); ``None`` (the default) keeps the legacy behavior
# where the client does not pin a server context length at all. The value is a
# strict positive integer so a misspelled or lax-coerced budget fails loud.


def test_config_defaults_max_model_len_to_none():
    assert _config().max_model_len is None


def test_config_accepts_max_model_len():
    assert _config(max_model_len=4096).max_model_len == 4096


@pytest.mark.parametrize("bad_len", [0, -1])
def test_config_rejects_nonpositive_max_model_len(bad_len):
    with pytest.raises(ValidationError):
        _config(max_model_len=bad_len)


@pytest.mark.parametrize("bad_len", [True, False, 1.5, "4096", 4096.0])
def test_config_rejects_non_strict_max_model_len(bad_len):
    with pytest.raises(ValidationError):
        _config(max_model_len=bad_len)


def test_config_max_model_len_json_round_trip():
    cfg = _config(max_model_len=4096)
    restored = VLLMConfig.model_validate_json(cfg.model_dump_json())
    assert restored.max_model_len == 4096
    assert restored == cfg


def test_config_accepts_legacy_dump_without_max_model_len():
    # Old persisted dumps predate the field; they must keep validating and
    # resolve to the legacy default (no pinned server context length).
    legacy_dump = _config(max_model_len=4096).model_dump()
    legacy_dump.pop("max_model_len")
    cfg = VLLMConfig.model_validate(legacy_dump)
    assert cfg.max_model_len is None
    assert cfg == _config()


def test_config_rejects_unknown_field_alongside_max_model_len():
    with pytest.raises(ValidationError):
        VLLMConfig.model_validate_json(
            '{"base_url": "http://127.0.0.1:23931", '
            '"max_model_len": 4096, "max_model_length": 4096}'
        )


# ---------------------------------------------------------------------------
# Happy-path wire behavior
# ---------------------------------------------------------------------------


def test_generate_sends_exact_generate_request_shape(server):
    base_url, handler = server
    handler.canned_body = _tokens_response(token_ids=(11, 12), logprobs=(-0.1, -0.2))
    client = _client(
        server,
        temperature=0.7,
        top_p=0.9,
        top_k=20,
        max_tokens=64,
        policy_version=3,
        cache_salt="salt-1",
    )

    completion = _run(client.generate("req-1", (5, 6, 7)))

    recorded = handler.last_request
    assert recorded["method"] == "POST"
    assert recorded["path"] == "/inference/v1/generate"
    assert recorded["headers"].get("Content-Type") == "application/json"
    payload = json.loads(recorded["body"])
    assert payload["request_id"] == "req-1"
    assert payload["token_ids"] == [5, 6, 7]
    assert payload["output_mode"] == "tokens"
    assert payload["cache_salt"] == "salt-1"
    sampling = payload["sampling_params"]
    assert sampling["temperature"] == 0.7
    assert sampling["top_p"] == 0.9
    assert sampling["top_k"] == 20
    assert sampling["max_tokens"] == 64
    assert sampling["logprobs"] == 1
    assert sampling["detokenize"] is False
    assert "stop_token_ids" not in sampling
    assert payload["return_token_ids"] is True
    assert payload["stream"] is False

    assert completion.token_ids == (11, 12)
    assert completion.behavior_logprobs == (-0.1, -0.2)
    assert completion.finish_reason == "stop"
    assert completion.policy_version == 3
    assert completion.request_id == "req-1"
    assert completion.message == {"role": "assistant", "content": "42"}
    assert completion.routed_experts is None


# ---------------------------------------------------------------------------
# Expert replay (R3): routed_experts response parsing
# ---------------------------------------------------------------------------


def test_generate_with_expert_replay_attaches_decoded_artifact(server):
    base_url, handler = server
    body = _tokens_response(token_ids=(11, 12), request_id="req-replay")
    # prompt (3 tokens) + sampled (2 tokens) - 1 = 4 routing rows.
    body["choices"][0]["routed_experts"] = _routed_experts_payload(rows=4, value=7)
    handler.canned_body = body
    client = _client(server, expert_replay=ExpertReplayConfig(enabled=True))

    completion = _run(client.generate("req-replay", [1, 2, 3]))

    artifact = completion.routed_experts
    assert artifact is not None
    assert artifact.shape == (4, 27, 6)
    assert artifact.dtype == "uint8"
    assert np.array_equal(artifact.to_numpy(), np.full((4, 27, 6), 7, dtype=np.uint8))


def test_generate_with_expert_replay_rejects_missing_field(server):
    base_url, handler = server
    handler.canned_body = _tokens_response(request_id="req-replay")
    client = _client(server, expert_replay=ExpertReplayConfig(enabled=True))

    with pytest.raises(VLLMResponseError, match="routed_experts"):
        _run(client.generate("req-replay", [1, 2, 3]))


def test_generate_with_expert_replay_rejects_malformed_artifact(server):
    base_url, handler = server
    body = _tokens_response(token_ids=(11, 12), request_id="req-replay")
    body["choices"][0]["routed_experts"] = "!!!not-base64!!!"
    handler.canned_body = body
    client = _client(server, expert_replay=ExpertReplayConfig(enabled=True))

    with pytest.raises(VLLMResponseError):
        _run(client.generate("req-replay", [1, 2, 3]))


def test_generate_with_expert_replay_rejects_wrong_row_count(server):
    base_url, handler = server
    body = _tokens_response(token_ids=(11, 12), request_id="req-replay")
    body["choices"][0]["routed_experts"] = _routed_experts_payload(rows=3)
    handler.canned_body = body
    client = _client(server, expert_replay=ExpertReplayConfig(enabled=True))

    with pytest.raises(VLLMResponseError, match="rows"):
        _run(client.generate("req-replay", [1, 2, 3]))


def test_generate_without_expert_replay_ignores_malformed_field(server):
    base_url, handler = server
    body = _tokens_response(token_ids=(11, 12), request_id="req-plain")
    body["choices"][0]["routed_experts"] = "!!!garbage!!!"
    handler.canned_body = body
    client = _client(server)

    completion = _run(client.generate("req-plain", [1, 2, 3]))

    assert completion.routed_experts is None


def test_generate_with_disabled_expert_replay_spec_ignores_malformed_field(server):
    base_url, handler = server
    body = _tokens_response(token_ids=(11, 12), request_id="req-off")
    body["choices"][0]["routed_experts"] = "!!!garbage!!!"
    handler.canned_body = body
    client = _client(server, expert_replay=ExpertReplayConfig(enabled=False))

    completion = _run(client.generate("req-off", [1, 2, 3]))

    assert completion.routed_experts is None


def test_generate_omits_null_cache_salt_from_wire(server):
    base_url, handler = server
    handler.canned_body = _tokens_response()
    client = _client(server)
    _run(client.generate("req-1", (5,)))
    payload = json.loads(handler.last_request["body"])
    assert "cache_salt" not in payload


def test_generate_uses_default_max_tokens(server):
    base_url, handler = server
    handler.canned_body = _tokens_response()
    client = _client(server, max_tokens=128)
    _run(client.generate("req-1", (5,)))
    payload = json.loads(handler.last_request["body"])
    assert payload["sampling_params"]["max_tokens"] == 128


def test_generate_per_call_max_tokens_overrides_default(server):
    base_url, handler = server
    handler.canned_body = _tokens_response()
    client = _client(server, max_tokens=128)
    _run(client.generate("req-1", (5,), max_tokens=1))
    payload = json.loads(handler.last_request["body"])
    assert payload["sampling_params"]["max_tokens"] == 1


@pytest.mark.parametrize("bad_max_tokens", [True, False, 1.5, "3", 0, -1])
def test_generate_rejects_invalid_per_call_max_tokens(server, bad_max_tokens):
    base_url, handler = server
    client = _client(server)
    with pytest.raises(ValueError, match="max_tokens"):
        _run(client.generate("req-1", (5,), max_tokens=bad_max_tokens))
    assert handler.last_request is None


def test_generate_sends_configured_stop_token_ids(server):
    base_url, handler = server
    handler.canned_body = _tokens_response()
    client = _client(server, stop_token_ids=(163586,))
    _run(client.generate("req-1", (5,)))
    payload = json.loads(handler.last_request["body"])
    assert payload["sampling_params"]["stop_token_ids"] == [163586]


def test_generate_omits_stop_token_ids_when_unconfigured(server):
    base_url, handler = server
    handler.canned_body = _tokens_response()
    _run(_client(server).generate("req-1", (5,)))
    payload = json.loads(handler.last_request["body"])
    assert "stop_token_ids" not in payload["sampling_params"]


def test_generate_sends_multiple_stop_token_ids(server):
    base_url, handler = server
    handler.canned_body = _tokens_response()
    client = _client(server, stop_token_ids=(163585, 163586))
    _run(client.generate("req-1", (5,)))
    payload = json.loads(handler.last_request["body"])
    assert payload["sampling_params"]["stop_token_ids"] == [163585, 163586]


def test_generate_derives_stable_distinct_seeds_from_request_ids(server):
    base_url, handler = server
    handler.canned_body = _tokens_response()
    client = _client(server, seed=0)

    handler.canned_body = _tokens_response(request_id="group-1-sibling-0")
    _run(client.generate("group-1-sibling-0", (5,)))
    first = json.loads(handler.last_request["body"])["sampling_params"]["seed"]
    handler.canned_body = _tokens_response(request_id="group-1-sibling-1")
    _run(client.generate("group-1-sibling-1", (5,)))
    second = json.loads(handler.last_request["body"])["sampling_params"]["seed"]
    handler.canned_body = _tokens_response(request_id="group-1-sibling-0")
    _run(client.generate("group-1-sibling-0", (5,)))
    replay = json.loads(handler.last_request["body"])["sampling_params"]["seed"]

    assert first == replay
    assert first != second
    assert 0 <= first < 2**31 and 0 <= second < 2**31


def test_generate_omits_seed_when_unconfigured(server):
    base_url, handler = server
    handler.canned_body = _tokens_response()
    _run(_client(server).generate("req-1", (5,)))
    payload = json.loads(handler.last_request["body"])
    assert "seed" not in payload["sampling_params"]


def test_generate_accepts_exact_request_id_echo(server):
    base_url, handler = server
    handler.canned_body = _tokens_response(request_id="req-abc")
    completion = _run(_client(server).generate("req-abc", (5,)))
    assert completion.request_id == "req-abc"


def test_generate_accepts_prefixed_request_id_echo(server):
    # The scale-out serving layer prefixes internal request ids with
    # "generate-tokens-" (observed on the real server); the Completion
    # keeps the caller-supplied id.
    base_url, handler = server
    handler.canned_body = _tokens_response(request_id="generate-tokens-req-abc")
    completion = _run(_client(server).generate("req-abc", (5,)))
    assert completion.request_id == "req-abc"
    assert completion.token_ids == (11, 12)


def test_generate_rejects_unrelated_request_id_echo(server):
    base_url, handler = server
    handler.canned_body = _tokens_response(request_id="generate-tokens-someone-else")
    with pytest.raises(VLLMResponseError, match="request_id"):
        _run(_client(server).generate("req-abc", (5,)))


def test_generate_finish_reason_length_passthrough(server):
    base_url, handler = server
    handler.canned_body = _tokens_response(finish_reason="length")
    completion = _run(_client(server).generate("req-1", (5,)))
    assert completion.finish_reason == "length"


def test_generate_rejects_missing_finish_reason(server):
    base_url, handler = server
    handler.canned_body = _tokens_response(finish_reason=None)
    with pytest.raises(VLLMResponseError, match="finish_reason"):
        _run(_client(server).generate("req-1", (5,)))


def test_generate_rejects_empty_token_ids_before_sending(server):
    base_url, handler = server
    client = _client(server)
    with pytest.raises(ValueError, match="token_ids"):
        _run(client.generate("req-1", ()))
    with pytest.raises(ValueError, match="token_ids"):
        _run(client.generate("req-1", (1, -2)))
    assert handler.last_request is None


def test_generate_rejects_empty_request_id(server):
    with pytest.raises(ValueError, match="request_id"):
        _run(_client(server).generate("", (1,)))


def test_generate_requires_detokenizer_for_message(server):
    base_url, handler = server
    handler.canned_body = _tokens_response()
    client = VLLMGenerateClient(_config(base_url=base_url), detokenize=None)
    with pytest.raises(VLLMUnsupportedSchemaError, match="message"):
        _run(client.generate("req-1", (5,)))


def test_generate_detokenizer_receives_sampled_token_ids(server):
    base_url, handler = server
    handler.canned_body = _tokens_response(token_ids=(11, 12, 13), logprobs=(-0.1, -0.2, -0.3))
    seen = []

    def detokenize(token_ids):
        seen.append(tuple(token_ids))
        return "decoded"

    completion = _run(_client(server, detokenize=detokenize).generate("req-1", (5,)))
    assert seen == [(11, 12, 13)]
    assert completion.message == {"role": "assistant", "content": "decoded"}


# ---------------------------------------------------------------------------
# Token-first parse_completion (renderer-owned assistant message)
# ---------------------------------------------------------------------------
#
# ``KimiVLRenderer.parse_completion(token_ids, finish_reason)`` returns the
# structured ``ParsedCompletion`` (content, stop_token_id, finish_reason,
# diagnostics); the client adapts it through the precise
# ``ParsedCompletionProtocol`` into the Phase-1 assistant message projection
# (``Completion.message`` carries only role/content — the parse evidence and
# the wire stop token id travel on the record separately). The client must
# prefer the parser over the legacy detokenizer, must not re-tokenize
# anything itself, and the original sampled token ids (including a retained
# stop token) reach the parser unchanged.


def _recording_parser(calls, content="parsed"):
    def parse_completion(token_ids, finish_reason):
        calls.append((tuple(token_ids), finish_reason))
        return {"role": "assistant", "content": content}

    return parse_completion


def test_generate_prefers_parse_completion_over_detokenize(server):
    base_url, handler = server
    handler.canned_body = _tokens_response(token_ids=(11, 12, 13), logprobs=(-0.1, -0.2, -0.3))
    detokenize_calls = []
    parser_calls = []
    client = _client(
        server,
        detokenize=lambda token_ids: detokenize_calls.append(tuple(token_ids)) or "decoded",
        parse_completion=_recording_parser(parser_calls),
    )

    completion = _run(client.generate("req-1", (5,)))

    assert parser_calls == [((11, 12, 13), "stop")]
    assert detokenize_calls == []
    assert completion.message == {"role": "assistant", "content": "parsed"}
    assert completion.token_ids == (11, 12, 13)
    assert completion.behavior_logprobs == (-0.1, -0.2, -0.3)


def test_generate_parse_completion_receives_original_ids_including_stop_token(server):
    base_url, handler = server
    handler.canned_body = _tokens_response(
        token_ids=(11, 163586), logprobs=(-0.1, -0.2), stop_reason=163586
    )
    parser_calls = []
    client = _client(
        server,
        stop_token_ids=(163586,),
        detokenize=None,
        parse_completion=_recording_parser(parser_calls),
    )

    completion = _run(client.generate("req-1", (5,)))

    assert parser_calls == [((11, 163586), "stop")]
    assert completion.message == {"role": "assistant", "content": "parsed"}
    assert completion.token_ids == (11, 163586)


def test_generate_parse_completion_without_detokenize(server):
    base_url, handler = server
    handler.canned_body = _tokens_response()
    parser_calls = []
    client = VLLMGenerateClient(
        _config(base_url=base_url),
        detokenize=None,
        parse_completion=_recording_parser(parser_calls),
    )

    completion = _run(client.generate("req-1", (5,)))

    assert parser_calls == [((11, 12), "stop")]
    assert completion.message == {"role": "assistant", "content": "parsed"}


def test_generate_requires_a_message_callable(server):
    base_url, handler = server
    handler.canned_body = _tokens_response()
    client = VLLMGenerateClient(_config(base_url=base_url), detokenize=None)
    with pytest.raises(VLLMUnsupportedSchemaError, match="parse_completion"):
        _run(client.generate("req-1", (5,)))


def test_generate_per_call_parse_completion_overrides_constructor_and_detokenize(server):
    base_url, handler = server
    handler.canned_body = _tokens_response()
    constructor_calls = []
    per_call_calls = []
    client = _client(
        server,
        detokenize=lambda token_ids: "decoded",
        parse_completion=_recording_parser(constructor_calls),
    )

    completion = _run(
        client.generate("req-1", (5,), parse_completion=_recording_parser(per_call_calls))
    )

    assert constructor_calls == []
    assert per_call_calls == [((11, 12), "stop")]
    assert completion.message == {"role": "assistant", "content": "parsed"}


@pytest.mark.parametrize(
    "bad_message",
    [
        "not-a-mapping",
        {"role": "user", "content": "parsed"},
        {"role": "assistant", "content": None},
        {"role": "assistant"},
    ],
)
def test_generate_rejects_malformed_parse_completion_output(server, bad_message):
    # A contract violation by the parser is a loud backend error, never a
    # silently-trained completion.
    base_url, handler = server
    handler.canned_body = _tokens_response()
    client = _client(server, parse_completion=lambda token_ids, finish_reason: bad_message)
    with pytest.raises(VLLMResponseError, match="parse_completion"):
        _run(client.generate("req-1", (5,)))


def test_generate_accepts_stop_only_empty_assistant_mapping(server):
    base_url, handler = server
    handler.canned_body = _tokens_response(
        token_ids=(163586,),
        logprobs=(-0.2,),
        stop_reason=163586,
        request_id="req-stop-only",
    )
    client = _client(
        server,
        stop_token_ids=(163586,),
        detokenize=None,
        parse_completion=lambda token_ids, finish_reason: {
            "role": "assistant",
            "content": "",
        },
    )

    completion = _run(client.generate("req-stop-only", (5,)))

    assert completion.message == {"role": "assistant", "content": ""}
    assert completion.token_ids == (163586,)
    assert completion.stop_reason == 163586


@pytest.mark.parametrize("content", ["stripped content", ""])
def test_generate_adapts_structured_parse_completion_dataclass(server, content):
    # KimiVLRenderer.parse_completion returns the ParsedCompletion dataclass
    # (content, stop_token_id, finish_reason, diagnostics) rather than a raw
    # mapping; the client adapts its content into the Phase-1 assistant
    # message projection (role/content only) so the main-line
    # ``parse_completion=renderer.parse_completion`` wiring holds. The
    # original Completion token ids stay unchanged; the wire stop token id
    # travels on Completion.stop_reason.
    import dataclasses

    base_url, handler = server
    handler.canned_body = _tokens_response(token_ids=(11, 163586), logprobs=(-0.1, -0.2), stop_reason=163586)
    parsed = dataclasses.make_dataclass(
        "ParsedCompletion", ["content", "stop_token_id", "finish_reason", "diagnostics"]
    )(
        content=content,
        stop_token_id=163586,
        finish_reason="stop",
        diagnostics=(),
    )
    client = _client(
        server,
        stop_token_ids=(163586,),
        detokenize=None,
        parse_completion=lambda token_ids, finish_reason: parsed,
    )

    completion = _run(client.generate("req-1", (5,)))

    assert completion.message == {"role": "assistant", "content": content}
    assert completion.token_ids == (11, 163586)  # original ids unchanged
    assert completion.stop_reason == 163586  # per-request wire evidence


@pytest.mark.parametrize(
    "field_overrides",
    [
        {"content": None},
        {"stop_token_id": -1},
        {"stop_token_id": True},
        {"finish_reason": ""},
        {"diagnostics": ["not-a-tuple"]},
        {"diagnostics": ("ok", 1)},
    ],
)
def test_generate_rejects_malformed_parse_completion_dataclass(server, field_overrides):
    # The ParsedCompletionProtocol adaptation is precise about member types;
    # a structured result with a wrong-typed member is a contract error.
    import dataclasses

    base_url, handler = server
    handler.canned_body = _tokens_response()
    values = {
        "content": "ok",
        "stop_token_id": None,
        "finish_reason": "stop",
        "diagnostics": (),
    }
    values.update(field_overrides)
    parsed = dataclasses.make_dataclass(
        "ParsedCompletion", ["content", "stop_token_id", "finish_reason", "diagnostics"]
    )(**values)
    client = _client(server, detokenize=None, parse_completion=lambda token_ids, finish_reason: parsed)
    with pytest.raises(VLLMResponseError, match="parse_completion"):
        _run(client.generate("req-1", (5,)))


def test_generate_rejects_partial_parse_completion_shape(server):
    # Precision guard: an object carrying only ``content`` (or any subset of
    # the four ParsedCompletion members) is NOT the protocol — never adapt.
    import dataclasses

    base_url, handler = server
    handler.canned_body = _tokens_response()
    partial = dataclasses.make_dataclass("NotAParsedCompletion", ["content"])(content="x")
    client = _client(server, detokenize=None, parse_completion=lambda token_ids, finish_reason: partial)
    with pytest.raises(VLLMResponseError, match="parse_completion"):
        _run(client.generate("req-1", (5,)))


# ---------------------------------------------------------------------------
# HTTP / API error handling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("status", [400, 401, 404, 409, 500, 503])
def test_generate_raises_http_error_for_non_2xx(server, status):
    base_url, handler = server
    handler.canned_status = status
    handler.canned_body = {"error": {"message": "kaboom", "code": status, "type": "server"}}
    with pytest.raises(VLLMHTTPError) as exc_info:
        _run(_client(server).generate("req-1", (5,)))
    assert exc_info.value.status_code == status
    assert "kaboom" in str(exc_info.value)


def test_generate_parses_plain_string_error_payload(server):
    base_url, handler = server
    handler.canned_status = 503
    handler.canned_body = {"error": "engine overloaded"}
    with pytest.raises(VLLMHTTPError, match="engine overloaded"):
        _run(_client(server).generate("req-1", (5,)))


def test_generate_parses_fastapi_detail_error_payload(server):
    base_url, handler = server
    handler.canned_status = 422
    handler.canned_body = {"detail": [{"loc": ["body", "token_ids"], "msg": "field required"}]}
    with pytest.raises(VLLMHTTPError, match="token_ids"):
        _run(_client(server).generate("req-1", (5,)))


def test_generate_raises_api_error_for_error_payload_in_2xx(server):
    base_url, handler = server
    handler.canned_body = {"error": {"message": "unexpected", "code": 500}}
    with pytest.raises(VLLMBackendError, match="unexpected"):
        _run(_client(server).generate("req-1", (5,)))


def test_generate_raises_transport_error_on_timeout(server):
    base_url, handler = server
    handler.canned_body = _tokens_response()
    handler.delay_seconds = 1.0
    client = _client(server, request_timeout_seconds=0.05)
    with pytest.raises(VLLMTransportError):
        _run(client.generate("req-1", (5,)))


def test_transport_error_is_a_backend_error(server):
    base_url, handler = server
    handler.canned_body = _tokens_response()
    handler.delay_seconds = 1.0
    client = _client(server, request_timeout_seconds=0.05)
    with pytest.raises(VLLMBackendError):
        _run(client.generate("req-1", (5,)))


# ---------------------------------------------------------------------------
# Response schema violations (strict parse; report, don't guess)
# ---------------------------------------------------------------------------


def test_generate_rejects_mismatched_request_id_echo(server):
    base_url, handler = server
    handler.canned_body = _tokens_response(request_id="someone-else")
    with pytest.raises(VLLMResponseError, match="request_id"):
        _run(_client(server).generate("req-1", (5,)))


def test_generate_rejects_non_tokens_output_mode(server):
    base_url, handler = server
    handler.canned_body = _tokens_response(output_mode="text")
    with pytest.raises(VLLMResponseError, match="output_mode"):
        _run(_client(server).generate("req-1", (5,)))


def test_generate_rejects_multiple_choices(server):
    base_url, handler = server
    body = _tokens_response()
    body["choices"] = body["choices"] * 2
    handler.canned_body = body
    with pytest.raises(VLLMResponseError, match="choices"):
        _run(_client(server).generate("req-1", (5,)))


def test_generate_rejects_empty_token_ids_in_response(server):
    base_url, handler = server
    handler.canned_body = _tokens_response(token_ids=(), logprobs=())
    with pytest.raises(VLLMResponseError, match="token_ids"):
        _run(_client(server).generate("req-1", (5,)))


def test_generate_rejects_missing_logprobs_content(server):
    base_url, handler = server
    body = _tokens_response()
    body["choices"][0]["logprobs"] = None
    handler.canned_body = body
    with pytest.raises(VLLMResponseError, match="logprobs"):
        _run(_client(server).generate("req-1", (5,)))


def test_generate_rejects_logprobs_length_mismatch(server):
    base_url, handler = server
    handler.canned_body = _tokens_response(token_ids=(11, 12), logprobs=(-0.1,))
    with pytest.raises(VLLMResponseError, match="logprobs"):
        _run(_client(server).generate("req-1", (5,)))


def test_generate_rejects_logprob_token_id_mismatch(server):
    base_url, handler = server
    body = _tokens_response(token_ids=(11, 12), logprobs=(-0.1, -0.2))
    body["choices"][0]["logprobs"]["content"][1]["token_id"] = 999
    handler.canned_body = body
    with pytest.raises(VLLMResponseError, match="token_id"):
        _run(_client(server).generate("req-1", (5,)))


def test_generate_rejects_missing_logprob_sentinel(server):
    # vLLM clamps NaN/-inf logprobs to the -9999.0 sentinel; that value means
    # "no usable logprob" and must not silently feed training.
    base_url, handler = server
    handler.canned_body = _tokens_response(token_ids=(11,), logprobs=(-9999.0,))
    with pytest.raises(VLLMResponseError, match="logprob"):
        _run(_client(server).generate("req-1", (5,)))


def test_generate_rejects_non_json_body(server):
    base_url, handler = server

    class BrokenHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = b"not json"
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), BrokenHandler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        client = VLLMGenerateClient(_config(base_url=f"http://127.0.0.1:{httpd.server_address[1]}"), detokenize=lambda t: "x")
        with pytest.raises(VLLMResponseError, match="JSON"):
            _run(client.generate("req-1", (5,)))
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


# ---------------------------------------------------------------------------
# stop_reason strict parsing and stop-token retention
# ---------------------------------------------------------------------------
#
# vLLM 0.33.1 reports the fired stop token id in ``stop_reason`` (int for a
# token-id stop, string for a stop string, None otherwise — e.g. ``length``).
# The parsed value is recorded on every produced ``Completion.stop_reason``:
# per-request evidence on the frozen record, safe under concurrent rollouts.
# When the int stop_reason is one of this client's configured
# ``stop_token_ids``, the raw ``choice.token_ids`` must still carry that id as
# their last element: a server that truncated the stop token would hand
# training a clipped trajectory, so the response is rejected instead of being
# treated as a normal completion. Stops the server fires on its own (the
# generation-config EOS, which is not in the extra stop ids, stop strings, or
# ``length``) carry no retention requirement here.


def test_generate_accepts_retained_configured_stop_token(server):
    base_url, handler = server
    handler.canned_body = _tokens_response(
        token_ids=(11, 163586), logprobs=(-0.1, -0.2), stop_reason=163586
    )
    client = _client(server, stop_token_ids=(163586,))

    completion = _run(client.generate("req-1", (5,)))

    assert completion.token_ids == (11, 163586)
    assert completion.finish_reason == "stop"
    assert completion.stop_reason == 163586


def test_generate_rejects_truncated_configured_stop_token(server):
    # finish_reason="stop" with stop_reason=163586 but token_ids not ending in
    # 163586 means the server dropped the stop token: never a normal trajectory.
    base_url, handler = server
    handler.canned_body = _tokens_response(
        token_ids=(11, 12), logprobs=(-0.1, -0.2), stop_reason=163586
    )
    client = _client(server, stop_token_ids=(163586,))

    with pytest.raises(VLLMResponseError, match="dropped the stop token"):
        _run(client.generate("req-1", (5,)))


def test_generate_accepts_default_eos_stop_not_in_extra_stop_ids(server):
    # The server generation-config EOS (Kimi 163585) is not one of the extra
    # stop_token_ids; its stop carries no retention requirement and must not
    # be mistakenly rejected.
    base_url, handler = server
    handler.canned_body = _tokens_response(
        token_ids=(11, 12), logprobs=(-0.1, -0.2), stop_reason=163585
    )
    client = _client(server, stop_token_ids=(163586,))

    completion = _run(client.generate("req-1", (5,)))

    assert completion.token_ids == (11, 12)
    assert completion.stop_reason == 163585


def test_generate_ignores_retention_for_int_stop_reason_outside_configured_ids(server):
    base_url, handler = server
    handler.canned_body = _tokens_response(
        token_ids=(11, 12), logprobs=(-0.1, -0.2), stop_reason=11
    )
    client = _client(server, stop_token_ids=(163586,))

    completion = _run(client.generate("req-1", (5,)))

    assert completion.token_ids == (11, 12)
    assert completion.stop_reason == 11


def test_generate_parses_string_stop_reason(server):
    base_url, handler = server
    handler.canned_body = _tokens_response(
        token_ids=(11, 12), logprobs=(-0.1, -0.2), stop_reason="</s>"
    )
    client = _client(server)

    completion = _run(client.generate("req-1", (5,)))

    assert completion.token_ids == (11, 12)
    assert completion.stop_reason == "</s>"


def test_generate_records_none_stop_reason_on_completion(server):
    base_url, handler = server
    handler.canned_body = _tokens_response()
    client = _client(server)

    completion = _run(client.generate("req-1", (5,)))

    assert completion.stop_reason is None


def test_generate_skips_retention_unless_finish_reason_is_stop(server):
    base_url, handler = server
    handler.canned_body = _tokens_response(
        token_ids=(11, 12), logprobs=(-0.1, -0.2), finish_reason="length", stop_reason=163586
    )
    client = _client(server, stop_token_ids=(163586,))

    completion = _run(client.generate("req-1", (5,)))

    assert completion.finish_reason == "length"
    assert completion.stop_reason == 163586


@pytest.mark.parametrize(
    "bad_stop_reason",
    [True, False, -1, 1.5, "", [1], {"id": 1}],
)
def test_generate_rejects_malformed_stop_reason(server, bad_stop_reason):
    base_url, handler = server
    handler.canned_body = _tokens_response(stop_reason=bad_stop_reason)
    with pytest.raises(VLLMResponseError, match="stop_reason"):
        _run(_client(server).generate("req-1", (5,)))


def test_generate_logprobs_align_with_retained_stop_token(server):
    # One behavior-logprob entry per sampled token, the retained stop token
    # included, in order.
    base_url, handler = server
    handler.canned_body = _tokens_response(
        token_ids=(11, 163586), logprobs=(-0.1, -2.0), stop_reason=163586
    )
    client = _client(server, stop_token_ids=(163586,))

    completion = _run(client.generate("req-1", (5,)))

    assert completion.token_ids == (11, 163586)
    assert completion.behavior_logprobs == (-0.1, -2.0)
    assert len(completion.token_ids) == len(completion.behavior_logprobs)


def test_generate_rejects_logprobs_missing_retained_stop_token_entry(server):
    base_url, handler = server
    handler.canned_body = _tokens_response(
        token_ids=(11, 163586), logprobs=(-0.1,), stop_reason=163586
    )
    client = _client(server, stop_token_ids=(163586,))
    with pytest.raises(VLLMResponseError, match="logprobs"):
        _run(client.generate("req-1", (5,)))


def test_generate_rejects_stop_token_logprob_token_id_mismatch(server):
    base_url, handler = server
    body = _tokens_response(
        token_ids=(11, 163586), logprobs=(-0.1, -0.2), stop_reason=163586
    )
    body["choices"][0]["logprobs"]["content"][1]["token_id"] = 12
    handler.canned_body = body
    client = _client(server, stop_token_ids=(163586,))
    with pytest.raises(VLLMResponseError, match="token_id"):
        _run(client.generate("req-1", (5,)))


# ---------------------------------------------------------------------------
# Weight-version consistency
# ---------------------------------------------------------------------------


def test_generate_accepts_matching_weight_version_spans(server):
    base_url, handler = server
    handler.canned_body = _tokens_response(
        token_ids=(11, 12, 13),
        logprobs=(-0.1, -0.2, -0.3),
        weight_versions=[{"version": "w9", "start": 0, "end": 3}],
    )
    completion = _run(
        _client(server, expected_weight_version="w9").generate("req-1", (5,))
    )
    assert completion.policy_version == 0


def test_generate_rejects_mismatched_weight_version_span(server):
    base_url, handler = server
    handler.canned_body = _tokens_response(
        weight_versions=[{"version": "w8", "start": 0, "end": 2}],
    )
    with pytest.raises(VLLMVersionMismatchError, match="w8"):
        _run(_client(server, expected_weight_version="w9").generate("req-1", (5,)))


def test_generate_rejects_partial_weight_version_coverage(server):
    base_url, handler = server
    handler.canned_body = _tokens_response(
        token_ids=(11, 12),
        logprobs=(-0.1, -0.2),
        weight_versions=[{"version": "w9", "start": 0, "end": 1}],
    )
    with pytest.raises(VLLMVersionMismatchError, match="coverage"):
        _run(_client(server, expected_weight_version="w9").generate("req-1", (5,)))


def test_generate_rejects_missing_weight_version_spans_when_expected(server):
    base_url, handler = server
    handler.canned_body = _tokens_response()
    with pytest.raises(VLLMVersionMismatchError, match="weight_versions"):
        _run(_client(server, expected_weight_version="w9").generate("req-1", (5,)))


def test_generate_ignores_weight_version_spans_when_no_expectation(server):
    base_url, handler = server
    handler.canned_body = _tokens_response(
        weight_versions=[{"version": "w8", "start": 0, "end": 2}],
    )
    completion = _run(_client(server).generate("req-1", (5,)))
    assert completion.token_ids == (11, 12)


# ---------------------------------------------------------------------------
# Transport injection (no socket)
# ---------------------------------------------------------------------------


def test_generate_supports_injected_transport():
    from titaninfra.rl.backends.vllm.http import HttpResponse

    transport = _FakeTransport(
        HttpResponse(status=200, headers={}, body=json.dumps(_tokens_response(request_id="req-abc")).encode())
    )
    client = VLLMGenerateClient(_config(), transport=transport, detokenize=lambda t: "x")
    completion = _run(client.generate("req-abc", (5, 6)))
    assert completion.token_ids == (11, 12)
    sent = transport.requests[0]
    assert sent["method"] == "POST"
    assert sent["path"] == "/inference/v1/generate"
    assert sent["json_body"]["request_id"] == "req-abc"
    assert sent["json_body"]["token_ids"] == [5, 6]


def test_generate_supports_injected_transport_with_parse_completion_only():
    from titaninfra.rl.backends.vllm.http import HttpResponse

    transport = _FakeTransport(
        HttpResponse(status=200, headers={}, body=json.dumps(_tokens_response(request_id="req-abc")).encode())
    )
    parser_calls = []
    client = VLLMGenerateClient(
        _config(),
        transport=transport,
        detokenize=None,
        parse_completion=_recording_parser(parser_calls),
    )
    completion = _run(client.generate("req-abc", (5, 6)))
    assert parser_calls == [((11, 12), "stop")]
    assert completion.message == {"role": "assistant", "content": "parsed"}


def test_http_error_actor_roundtrip():
    import pickle

    from titaninfra.rl.backends.vllm.errors import VLLMHTTPError

    error = VLLMHTTPError('wake failed', status_code=503, body=b'oom\xff')
    restored = pickle.loads(pickle.dumps(error))
    assert (str(restored), restored.status_code, restored.body) == ('wake failed', 503, b'oom\xff')


@pytest.mark.parametrize(
    "bad_echo",
    [
        {"offset": True},
        {"length": 2.0},
        {"is_embed": [0, 1]},
        {"is_embed": [True, False]},
        {"is_embed": [False]},
    ],
)
def test_image_echo_requires_exact_range_and_boolean_mask(server, bad_echo):
    from titaninfra.rl.vision import RenderedImage

    _, handler = server
    image = RenderedImage("YWJj", (1, 1, 1), "hash", "inkling2_loop")
    ids = [1, 200005, 200054, 2]
    span = {"offset": 1, "length": 2, "is_embed": [False, True]}
    handler.canned_body = {
        **_tokens_response(),
        "prompt_token_ids": ids,
        "mm_placeholders": {"image": [span]},
    }
    client = _client(server, image_inputs=True, temperature=0.5, top_p=1, top_k=0, seed=7)
    completion = _run(client.generate("req-1", ids, images=(image,)))
    assert completion.token_ids == (11, 12)
    request = json.loads(handler.last_request["body"])
    assert request["token_ids"] == [1, 200005, 2]
    assert request["content_parts"] == [{"type": "image_url", "url": "data:image/png;base64,YWJj"}]
    sampling = request["sampling_params"]
    assert (sampling["temperature"], sampling["top_p"], sampling["top_k"]) == (0.5, 1, 0)
    assert type(sampling["seed"]) is int
    span.update(bad_echo)
    with pytest.raises(ValueError, match="expanded image prompt mismatch"):
        _run(client.generate("req-1", ids, images=(image,)))


@pytest.mark.parametrize("operation", ["weight_info", "sleep", "abort"])
def test_unbounded_generation_keeps_control_requests_bounded(server, operation, caplog):
    from titaninfra.rl.backends.vllm.sleep import VLLMSleepClient
    from titaninfra.rl.backends.vllm.weights import VLLMWeightClient

    url, handler = server
    config = _config(base_url=url, request_timeout_seconds=None, weight_request_timeout_seconds=0.05)
    handler.delay_seconds = 0.25
    handler.canned_body = {"weight_version": "default", "status": "sleeping", "level": 1}
    if operation == "weight_info":
        # With equal deadlines either the socket or the whole request can expire first.
        with pytest.raises((VLLMTransportError, TimeoutError)) as error:
            _run(VLLMWeightClient(config).current_version())
        if isinstance(error.value, VLLMTransportError):
            assert "timed out" in str(error.value)
        else:
            assert str(error.value) == "version read exceeded the 0.05s control budget"
    elif operation == "sleep":
        with pytest.raises(VLLMTransportError, match="timed out"):
            _run(VLLMSleepClient(config).sleep())
    else:

        async def cancel():
            client = VLLMGenerateClient(config, detokenize=lambda _: "text")
            task = asyncio.create_task(client.generate("req-1", (5,)))
            while handler.last_request is None and not task.done():
                await asyncio.sleep(0.005)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        _run(asyncio.wait_for(cancel(), timeout=2))
        assert handler.last_request["path"] == "/inference/v1/abort_requests"
        assert "failed to abort cancelled vLLM request req-1" in caplog.text


@pytest.mark.parametrize("socket_first", [True, False], ids=["socket", "control"])
def test_weight_info_enforces_each_deadline_with_unbounded_generation(server, socket_first):
    from titaninfra.rl.backends.vllm.http import UrllibTransport
    from titaninfra.rl.backends.vllm.weights import VLLMWeightClient

    url, handler = server
    handler.delay_seconds = 0.25
    handler.canned_body = {"weight_version": "default"}
    config = _config(
        base_url=url, request_timeout_seconds=None, weight_request_timeout_seconds=1 if socket_first else 0.05
    )
    client = VLLMWeightClient(config, UrllibTransport(url, 0.05 if socket_first else 1))
    if socket_first:
        with pytest.raises(VLLMTransportError, match="timed out"):
            _run(client.current_version())
    else:
        with pytest.raises(TimeoutError, match=r"version read exceeded the 0[.]05s control budget"):
            _run(client.current_version())


@pytest.mark.parametrize("sink_fails", [False, True], ids=["emitted", "write_error"])
def test_v0_training_image_records_one_validated_worker_receipt(server, monkeypatch, sink_fails):
    from titaninfra.monitoring.resources import observation_context
    from titaninfra.rl.vision import RenderedImage

    class Journal:
        role = "generator"
        closed = False

        def __init__(self):
            self.events = []
            self.attempts = 0

        def safe_emit(self, event):
            self.attempts += 1
            if sink_fails:
                raise OSError("receipt sink failed")
            self.events.append(event)

    _, handler = server
    requests = []
    post = handler.do_POST

    def count_post(self):
        requests.append(self.path)
        return post(self)

    monkeypatch.setattr(handler, "do_POST", count_post)
    journal = Journal()
    digest = hashlib.sha256(b"abc").hexdigest()
    image = RenderedImage("YWJj", (1, 4, 4), digest, "kimi_vl")
    ids = [1, 163605, 163605, 163605, 163605, 2]
    span = {"offset": 1, "length": 4}
    client = _client(
        server,
        image_inputs=True,
        seed=7,
        temperature=0.5,
        top_p=1,
        top_k=0,
        stop_token_ids=[163586],
        detokenize=lambda _: "private model text",
    )

    def generate(request_id, *, target=client, bad_range=False):
        handler.canned_body = {
            **_tokens_response(token_ids=(11, 163586), request_id=request_id, stop_reason=163586),
            "prompt_token_ids": ids,
            "mm_placeholders": {"image": [{**span, "offset": 2 if bad_range else 1, "is_embed": None}]},
            "unselected_server_field": "private model text",
        }
        return _run(target.generate(request_id, ids, images=(image,), max_tokens=24))

    generate("g1-0-0-1-turn-0")
    with observation_context(journal):
        generate("eval-0123456789abcdef01234567-turn-0")
        generate("rl-probe-v0-1")
        v1 = _client(server, image_inputs=True, policy_version=1)
        generate("g2-0-0-1-turn-0", target=v1)
        with pytest.raises(ValueError, match="expanded image prompt mismatch"):
            generate("g1-0-1-2-turn-0", bad_range=True)
        assert journal.attempts == 0
        completion = generate("g1-0-2-3-turn-0")
        generate("g1-0-3-4-turn-0")
        with pytest.raises(ValueError, match="expanded image prompt mismatch"):
            generate("g1-0-4-5-turn-0", bad_range=True)

    assert requests == ["/inference/v1/generate"] * 8
    assert completion.token_ids == (11, 163586)
    assert journal.attempts == 1
    if sink_fails:
        assert journal.events == []
    else:
        assert journal.events == [
            {
                "event": "vllm_image_protocol",
                "request_id": "g1-0-2-3-turn-0",
                "policy_version": 0,
                "sampling_seed": completion.sampling_seed,
                "sampling_params": {
                    "temperature": 0.5,
                    "top_p": 1.0,
                    "top_k": 0,
                    "max_tokens": 24,
                    "logprobs": 1,
                    "detokenize": False,
                    "stop_token_ids": [163586],
                },
                "image_sha256": [digest],
                "prompt_token_ids": ids,
                "mm_placeholders": {"image": [span]},
                "completion_token_ids": [11, 163586],
                "behavior_logprobs": [-0.1, -0.2],
                "finish_reason": "stop",
                "stop_reason": 163586,
            }
        ]


@pytest.mark.parametrize(
    ("launch", "dataset", "expected_attempts"),
    [
        (True, "titaninfra.rl.datasets.geometry3k:tasks", 4),
        (False, "titaninfra.rl.datasets.geometry3k:tasks", 1),
        (True, "titaninfra.rl.datasets.geometry3k:split_tasks", 4),
        (False, "titaninfra.rl.datasets.geometry3k:split_tasks", 1),
        (True, "titaninfra.rl.datasets.geometry3k:split_tasks_extra", 1),
        (True, "other:tasks", 1),
    ],
)
def test_geometry3k_live_receipt_budget(tmp_path, server, launch, dataset, expected_attempts):
    from types import SimpleNamespace

    from titaninfra.monitoring.resources import observation_context
    from titaninfra.rl.vision import RenderedImage

    if launch:
        (tmp_path / "launch-identity.json").write_text("{}")
    (tmp_path / "resolved_config.json").write_text(
        json.dumps(
            {
                "environment": {"dataset": dataset},
                "algorithm": {"num_prompts_per_step": 1, "group_size": 2},
                "schedule": {"max_consecutive_empty_steps": 1},
            }
        )
    )
    events = []
    journal = SimpleNamespace(root=tmp_path, role="generator", closed=False, safe_emit=events.append)
    _, handler = server
    client = _client(server, image_inputs=True, seed=7, stop_token_ids=[163586])
    image = RenderedImage("YWJj", (1, 4, 4), hashlib.sha256(b"abc").hexdigest(), "kimi_vl")
    ids = [1, 163605, 163605, 163605, 163605, 2]
    requests = ["eval-0123456789abcdef01234567-turn-0"] + [
        f"g{batch}-0-{slot}-{2 * (batch - 1) + slot + 1}-turn-0" for batch in range(1, 4) for slot in range(2)
    ]
    with observation_context(journal):
        for request_id in requests:
            handler.canned_body = {
                **_tokens_response(token_ids=(11, 163586), request_id=request_id, stop_reason=163586),
                "prompt_token_ids": ids,
                "mm_placeholders": {"image": [{"offset": 1, "length": 4}]},
            }
            _run(client.generate(request_id, ids, images=(image,)))

    assert [row["request_id"] for row in events] == requests[1 : 1 + expected_attempts]


def test_successful_generate_records_transport_wall_time_ms(server, monkeypatch):
    from titaninfra.rl.backends.vllm import client as module

    _, handler = server
    handler.canned_body = _tokens_response()
    clock = iter([1_000_000_000, 1_123_500_000])
    monkeypatch.setattr(module, "monotonic_ns", lambda: next(clock))
    completion = _run(_client(server).generate("req-1", (1, 2)))
    assert completion.wall_time_ms == 123.5
    assert completion.request_id == "req-1"
    assert completion.token_ids == (11, 12)
    assert completion.behavior_logprobs == (-0.1, -0.2)
    assert json.loads(handler.last_request["body"])["stream"] is False
