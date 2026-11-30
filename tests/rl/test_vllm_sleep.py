"""Wire tests for the narrow native-vLLM 0.33.1 sleep/wake_up HTTP client.

Endpoints and payloads mirror the RL dev router verified against the pinned
build 0.33.1.dev0+g4ba787ec9.d20261108:

* ``POST /sleep?level=1|2&mode=wait|abort|keep`` -> ``{"status": "sleeping", "level": N}``
* ``POST /wake_up?tags=...&tags=...``           -> ``{"status": "awake"|"sleeping", "tags": [...]}``
* ``GET  /is_sleeping``                         -> ``{"is_sleeping": bool}``

``wake_up`` sends every tag as a repeated ``tags`` query pair; an explicit
empty tag sequence is rejected (``None`` means "wake everything" and sends
no ``tags`` param at all).
"""

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from titaninfra.rl.backends.vllm.config import VLLMConfig
from titaninfra.rl.backends.vllm.errors import (
    VLLMBackendError,
    VLLMHTTPError,
    VLLMResponseError,
    VLLMTransportError,
)
from titaninfra.rl.backends.vllm.sleep import VLLMSleepClient


def _config(**overrides):
    kwargs = dict(base_url="http://127.0.0.1:23931")
    kwargs.update(overrides)
    return VLLMConfig(**kwargs)


class _RecordingHandler(BaseHTTPRequestHandler):
    canned_status = 200
    canned_body = None
    delay_seconds = 0.0

    def _handle(self):
        type(self).last_request = {
            "method": self.command,
            "path": self.path,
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

    def log_message(self, *args):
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


def _client(server, **config_overrides):
    base_url, _ = server
    return VLLMSleepClient(_config(base_url=base_url, **config_overrides))


def _run(coro):
    return asyncio.run(coro)


# ---------------------------------------------------------------------------
# sleep: narrow method -> exact wire call mapping
# ---------------------------------------------------------------------------


def test_sleep_posts_level_and_mode_query(server):
    base_url, handler = server
    handler.canned_body = {"status": "sleeping", "level": 1}
    _run(_client(server).sleep(level=1, mode="abort"))
    assert handler.last_request["method"] == "POST"
    assert handler.last_request["path"] == "/sleep?level=1&mode=abort"
    assert handler.last_request["body"] == b""


def test_sleep_defaults_to_level_1_wait(server):
    # Safe default: level 1 offloads weights to host memory; level 2 discards
    # them and therefore always requires a full-weight restore.
    base_url, handler = server
    handler.canned_body = {"status": "sleeping", "level": 1}
    _run(_client(server).sleep())
    assert handler.last_request["path"] == "/sleep?level=1&mode=wait"


def test_sleep_explicit_level_2_still_reaches_the_wire(server):
    # Independent callers may still opt into level 2 explicitly.
    base_url, handler = server
    handler.canned_body = {"status": "sleeping", "level": 2}
    _run(_client(server).sleep(level=2))
    assert handler.last_request["path"] == "/sleep?level=2&mode=wait"


@pytest.mark.parametrize("bad_level", [0, 3, -1, 2.0, "1", True, False, None])
def test_sleep_rejects_invalid_level(server, bad_level):
    base_url, handler = server
    handler.canned_body = {"status": "sleeping", "level": 2}
    with pytest.raises(ValueError, match="level"):
        _run(_client(server).sleep(level=bad_level))
    assert handler.last_request is None


@pytest.mark.parametrize("bad_mode", ["WAIT", "", "aborting", "wait ", None, 1])
def test_sleep_rejects_invalid_mode(server, bad_mode):
    base_url, handler = server
    handler.canned_body = {"status": "sleeping", "level": 2}
    with pytest.raises(ValueError, match="mode"):
        _run(_client(server).sleep(mode=bad_mode))
    assert handler.last_request is None


# ---------------------------------------------------------------------------
# sleep: strict response verification
# ---------------------------------------------------------------------------


def test_sleep_rejects_wrong_status(server):
    base_url, handler = server
    handler.canned_body = {"status": "sleep", "level": 2}
    with pytest.raises(VLLMResponseError, match="status"):
        _run(_client(server).sleep(level=2))


def test_sleep_rejects_level_echo_mismatch(server):
    # Asked for level 1; a server claiming level 2 slept a different engine
    # state than requested, so this is a schema violation, not a success.
    base_url, handler = server
    handler.canned_body = {"status": "sleeping", "level": 2}
    with pytest.raises(VLLMResponseError, match="level"):
        _run(_client(server).sleep(level=1))


def test_sleep_rejects_missing_level_echo(server):
    base_url, handler = server
    handler.canned_body = {"status": "sleeping"}
    with pytest.raises(VLLMResponseError, match="level"):
        _run(_client(server).sleep())


@pytest.mark.parametrize("bad_level", [True, "2", 2.0, None])
def test_sleep_rejects_non_int_level_echo(server, bad_level):
    base_url, handler = server
    handler.canned_body = {"status": "sleeping", "level": bad_level}
    with pytest.raises(VLLMResponseError, match="level"):
        _run(_client(server).sleep())


def test_sleep_rejects_empty_200_body(server):
    # A bare 200 with no payload is not a successful sleep.
    base_url, handler = server
    with pytest.raises(VLLMResponseError):
        _run(_client(server).sleep())


def test_sleep_raises_api_error_for_error_payload_in_2xx(server):
    base_url, handler = server
    handler.canned_body = {"error": "already asleep"}
    with pytest.raises(VLLMBackendError, match="already asleep"):
        _run(_client(server).sleep())


@pytest.mark.parametrize("status", [400, 404, 500, 503])
def test_sleep_raises_http_error_for_non_2xx(server, status):
    base_url, handler = server
    handler.canned_status = status
    handler.canned_body = {"error": "engine busy"}
    with pytest.raises(VLLMHTTPError) as exc_info:
        _run(_client(server).sleep())
    assert exc_info.value.status_code == status
    assert "engine busy" in str(exc_info.value)


def test_sleep_timeout_uses_config_timeout(server):
    base_url, handler = server
    handler.canned_body = {"status": "sleeping", "level": 2}
    handler.delay_seconds = 1.0
    client = _client(server, request_timeout_seconds=0.05)
    with pytest.raises(VLLMTransportError):
        _run(client.sleep())


# ---------------------------------------------------------------------------
# wake_up: narrow method -> exact wire call mapping
# ---------------------------------------------------------------------------


def test_wake_up_sends_repeated_tags_query(server):
    base_url, handler = server
    handler.canned_body = {"status": "awake", "tags": ["weights", "kv_cache"]}
    awake = _run(_client(server).wake_up(["weights", "kv_cache"]))
    assert awake is True
    assert handler.last_request["method"] == "POST"
    assert handler.last_request["path"] == "/wake_up?tags=weights&tags=kv_cache"
    assert handler.last_request["body"] == b""


def test_wake_up_single_tag(server):
    base_url, handler = server
    handler.canned_body = {"status": "awake", "tags": ["weights"]}
    awake = _run(_client(server).wake_up(["weights"]))
    assert awake is True
    assert handler.last_request["path"] == "/wake_up?tags=weights"


@pytest.mark.parametrize(
    "canned_body",
    [
        {"status": "awake"},
        {"status": "awake", "tags": None},
        {"status": "awake", "tags": ["weights", "kv_cache"]},
    ],
)
def test_wake_up_no_tags_omits_query_param(server, canned_body):
    # ``None`` means "wake everything": no ``tags`` param is sent, and the
    # server may report back null, absent, or its own tag list.
    base_url, handler = server
    handler.canned_body = canned_body
    awake = _run(_client(server).wake_up())
    assert awake is True
    assert handler.last_request["path"] == "/wake_up"


def test_wake_up_returns_false_when_still_sleeping(server):
    base_url, handler = server
    handler.canned_body = {"status": "sleeping", "tags": ["weights"]}
    awake = _run(_client(server).wake_up(["weights"]))
    assert awake is False


def test_wake_up_rejects_unknown_status(server):
    base_url, handler = server
    handler.canned_body = {"status": "waking", "tags": ["weights"]}
    with pytest.raises(VLLMResponseError, match="status"):
        _run(_client(server).wake_up(["weights"]))


# ---------------------------------------------------------------------------
# wake_up: strict argument and response verification
# ---------------------------------------------------------------------------


def test_wake_up_rejects_empty_tags(server):
    base_url, handler = server
    with pytest.raises(ValueError, match="tags"):
        _run(_client(server).wake_up([]))
    assert handler.last_request is None


def test_wake_up_rejects_bare_string_tags(server):
    # A str is a Sequence[str] by accident; it is almost certainly a caller
    # bug and must not be silently split or sent as one tag.
    base_url, handler = server
    with pytest.raises(ValueError, match="tags"):
        _run(_client(server).wake_up("weights"))
    assert handler.last_request is None


@pytest.mark.parametrize(
    "bad_tags",
    [
        [""],
        ["weights", ""],
        [None],
        [1],
        ["weights", True],
        [b"weights"],
    ],
)
def test_wake_up_rejects_malformed_tag_values(server, bad_tags):
    base_url, handler = server
    with pytest.raises(ValueError, match="tags"):
        _run(_client(server).wake_up(bad_tags))
    assert handler.last_request is None


def test_wake_up_rejects_missing_tags_echo(server):
    base_url, handler = server
    handler.canned_body = {"status": "awake"}
    with pytest.raises(VLLMResponseError, match="tags"):
        _run(_client(server).wake_up(["weights"]))


def test_wake_up_rejects_wrong_tags_echo(server):
    base_url, handler = server
    handler.canned_body = {"status": "awake", "tags": ["kv_cache"]}
    with pytest.raises(VLLMResponseError, match="tags"):
        _run(_client(server).wake_up(["weights"]))


@pytest.mark.parametrize("bad_echo", ["weights", ["weights", 1], [None]])
def test_wake_up_rejects_malformed_tags_echo(server, bad_echo):
    base_url, handler = server
    handler.canned_body = {"status": "awake", "tags": bad_echo}
    with pytest.raises(VLLMResponseError, match="tags"):
        _run(_client(server).wake_up(["weights"]))


def test_wake_up_no_tags_rejects_malformed_tags_field(server):
    # With no requested tags the echo is not content-checked, but it must
    # still be null or a list of strings — never arbitrary garbage.
    base_url, handler = server
    handler.canned_body = {"status": "awake", "tags": 7}
    with pytest.raises(VLLMResponseError, match="tags"):
        _run(_client(server).wake_up())


def test_wake_up_raises_api_error_for_error_payload_in_2xx(server):
    base_url, handler = server
    handler.canned_body = {"error": "not sleeping"}
    with pytest.raises(VLLMBackendError, match="not sleeping"):
        _run(_client(server).wake_up())


def test_wake_up_raises_http_error_for_non_2xx(server):
    base_url, handler = server
    handler.canned_status = 503
    handler.canned_body = {"error": "down"}
    with pytest.raises(VLLMHTTPError, match="down"):
        _run(_client(server).wake_up())


# ---------------------------------------------------------------------------
# is_sleeping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", [True, False])
def test_is_sleeping_reads_boolean(server, value):
    base_url, handler = server
    handler.canned_body = {"is_sleeping": value}
    assert _run(_client(server).is_sleeping()) is value
    assert handler.last_request["method"] == "GET"
    assert handler.last_request["path"] == "/is_sleeping"


def test_is_sleeping_rejects_empty_200_body(server):
    base_url, handler = server
    with pytest.raises(VLLMResponseError, match="is_sleeping"):
        _run(_client(server).is_sleeping())


@pytest.mark.parametrize("bad_value", [0, 1, "true", None])
def test_is_sleeping_rejects_non_bool(server, bad_value):
    base_url, handler = server
    handler.canned_body = {"is_sleeping": bad_value}
    with pytest.raises(VLLMResponseError, match="is_sleeping"):
        _run(_client(server).is_sleeping())


def test_is_sleeping_raises_http_error_for_non_2xx(server):
    base_url, handler = server
    handler.canned_status = 500
    handler.canned_body = {"error": "boom"}
    with pytest.raises(VLLMHTTPError, match="boom"):
        _run(_client(server).is_sleeping())


# ---------------------------------------------------------------------------
# Transport injection (no socket)
# ---------------------------------------------------------------------------


class _FakeTransport:
    def __init__(self, responses):
        self.responses = responses
        self.requests = []

    async def request(self, method, path, *, json_body=None, query=None):
        self.requests.append({"method": method, "path": path, "json_body": json_body, "query": query})
        return self.responses[path]


def _response(body):
    from titaninfra.rl.backends.vllm.http import HttpResponse

    return HttpResponse(status=200, headers={}, body=json.dumps(body).encode())


def test_sleep_client_supports_injected_transport():
    transport = _FakeTransport(
        {
            "/sleep": _response({"status": "sleeping", "level": 2}),
            "/wake_up": _response({"status": "awake", "tags": ["weights"]}),
            "/is_sleeping": _response({"is_sleeping": True}),
        }
    )
    client = VLLMSleepClient(_config(), transport=transport)

    _run(client.sleep(level=2))
    _run(client.wake_up(["weights"]))
    assert _run(client.is_sleeping()) is True

    sleep_call = transport.requests[0]
    assert sleep_call["method"] == "POST"
    assert sleep_call["path"] == "/sleep"
    assert sleep_call["json_body"] is None
    assert sleep_call["query"] == {"level": "2", "mode": "wait"}
    wake_call = transport.requests[1]
    assert wake_call["path"] == "/wake_up"
    # Repeated query params cross the transport boundary as a sequence of
    # pairs (``UrllibTransport`` expands them with ``urlencode``).
    assert wake_call["query"] == [("tags", "weights")]
    status_call = transport.requests[2]
    assert status_call["method"] == "GET"
    assert status_call["path"] == "/is_sleeping"
    assert status_call["query"] is None
