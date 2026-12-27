"""Wire tests for the narrow native-vLLM 0.35 weight-update HTTP client.

Endpoints and payloads mirror the remote dev-mode RL router verified against
vLLM 0.35 (``vllm/entrypoints/rl/online/api_router.py``). Only weight
*metadata* travels as HTTP JSON; tensors move over the NCCL/IPC transfer
engine initialized by ``/init_weight_transfer_engine``.
"""

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from titaninfra.config import VLLMConfig
from titaninfra.rl.backends.vllm.errors import (
    VLLMBackendError,
    VLLMHTTPError,
    VLLMResponseError,
)
from titaninfra.rl.backends.vllm.http import HttpResponse
from titaninfra.rl.backends.vllm.weights import VLLMWeightClient


def _config(**overrides):
    kwargs = dict(base_url="http://127.0.0.1:23931")
    kwargs.update(overrides)
    return VLLMConfig(**kwargs)


class _RecordingHandler(BaseHTTPRequestHandler):
    canned_status = 200
    canned_body = None

    def _handle(self):
        type(self).last_request = {
            "method": self.command,
            "path": self.path,
            "body": self.rfile.read(int(self.headers.get("Content-Length", 0) or 0)),
        }
        body = type(self).canned_body
        payload = b"" if body is None else json.dumps(body).encode("utf-8")
        self.send_response(type(self).canned_status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    do_POST = _handle
    do_GET = _handle

    def log_message(self, *args):
        pass


@pytest.fixture()
def server():
    handler = type("Handler", (_RecordingHandler,), {"canned_status": 200, "canned_body": None})
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", handler
    httpd.shutdown()
    httpd.server_close()
    thread.join(timeout=5)


def _client(server, **config_overrides):
    base_url, _ = server
    return VLLMWeightClient(_config(base_url=base_url, **config_overrides))


def _run(coro):
    return asyncio.run(coro)


def _last_json(handler):
    return json.loads(handler.last_request["body"])


# ---------------------------------------------------------------------------
# Narrow method -> exact wire call mapping
# ---------------------------------------------------------------------------


def test_init_transfer_engine_posts_init_info(server):
    base_url, handler = server
    handler.canned_body = {"message": "Weight transfer initialized"}
    init_info = {"kvcacheip": "192.0.2.1", "kvcacheport": 9123, "weight_sync_timeout": 30}
    _run(_client(server).init_transfer_engine(init_info))
    assert handler.last_request["method"] == "POST"
    assert handler.last_request["path"] == "/init_weight_transfer_engine"
    assert _last_json(handler) == {"init_info": init_info}


def test_start_weight_update(server):
    base_url, handler = server
    handler.canned_body = {"message": "Weight update started"}
    _run(_client(server).start_update())
    assert handler.last_request["method"] == "POST"
    assert handler.last_request["path"] == "/start_weight_update"
    assert handler.last_request["body"] == b""


def test_update_weights_posts_metadata_payload(server):
    base_url, handler = server
    handler.canned_body = {"message": "Weights updated"}
    update_info = {"names": ["model.layers.0.mlp.w1"], "dtypes": ["bfloat16"], "shapes": [[2048, 1024]]}
    _run(_client(server).update_weights(update_info))
    assert handler.last_request["path"] == "/update_weights"
    assert _last_json(handler) == {"update_info": update_info}


def test_update_weights_rejects_non_metadata_payload():
    class _FakeCudaTensor:
        """Stand-in for a torch tensor: JSON cannot represent it."""

        __cuda_array_interface__ = {"data": (0, False)}

    client = VLLMWeightClient(_config())
    with pytest.raises(ValueError, match="JSON"):
        _run(client.update_weights({"weights": _FakeCudaTensor()}))
    with pytest.raises(ValueError, match="JSON"):
        _run(client.update_weights({"weights": b"\x00\x01"}))


def test_finish_weight_update_sends_version(server):
    base_url, handler = server
    handler.canned_body = {"message": "Weight update finished"}
    _run(_client(server).finish_update("w9"))
    assert handler.last_request["path"] == "/finish_weight_update"
    assert _last_json(handler) == {"weight_version": "w9"}


def test_finish_weight_update_allows_none_version(server):
    base_url, handler = server
    handler.canned_body = {"message": "Weight update finished"}
    _run(_client(server).finish_update(None))
    assert _last_json(handler) == {"weight_version": None}


def test_current_version_reads_weight_info(server):
    base_url, handler = server
    handler.canned_body = {"weight_version": "w9"}
    assert _run(_client(server).current_version()) == "w9"
    assert handler.last_request["method"] == "GET"
    assert handler.last_request["path"] == "/weight_info"


def test_current_version_enforces_control_deadline_for_direct_callers():
    cancelled = False

    class PendingTransport:
        async def request(self, method, path, *, json_body=None, query=None):
            nonlocal cancelled
            assert (method, path) == ("GET", "/weight_info")
            try:
                await asyncio.sleep(0.5)
            except asyncio.CancelledError:
                cancelled = True
                raise
            return HttpResponse(200, {}, b'{"weight_version":"w9"}')

    client = VLLMWeightClient(
        _config(request_timeout_seconds=None, weight_request_timeout_seconds=0.05),
        PendingTransport(),
    )
    with pytest.raises(TimeoutError, match="version read exceeded the 0[.]05s control budget"):
        _run(client.current_version())
    assert cancelled


def test_pause_sends_mode_and_clear_cache_query(server):
    base_url, handler = server
    handler.canned_body = {"status": "paused"}
    _run(_client(server).pause(mode="wait", clear_cache=False))
    assert handler.last_request["method"] == "POST"
    assert handler.last_request["path"] == "/pause?mode=wait&clear_cache=false"


def test_pause_defaults(server):
    base_url, handler = server
    handler.canned_body = {"status": "paused"}
    _run(_client(server).pause())
    assert handler.last_request["path"] == "/pause?mode=abort&clear_cache=true"


def test_resume(server):
    base_url, handler = server
    handler.canned_body = {"status": "resumed"}
    _run(_client(server).resume())
    assert handler.last_request["path"] == "/resume"


def test_checksum_returns_checksum_map(server):
    base_url, handler = server
    handler.canned_body = {"checksums": {"model.layers.0.mlp.w1": "a1b2", "model.norm": "c3d4"}}
    checksums = _run(_client(server).checksum())
    assert checksums == {"model.layers.0.mlp.w1": "a1b2", "model.norm": "c3d4"}
    assert handler.last_request["path"] == "/weight_checker"
    assert _last_json(handler) == {"action": "checksum"}


def test_checksum_rejects_non_string_checksum_map(server):
    base_url, handler = server
    handler.canned_body = {"checksums": {"w1": 123}}
    with pytest.raises(VLLMResponseError, match="checksum"):
        _run(_client(server).checksum())


def test_compare_returns_mismatches(server):
    base_url, handler = server
    handler.canned_body = {"match": False, "mismatches": ["model.layers.1.mlp.w1"]}
    mismatches = _run(_client(server).compare({"model.layers.1.mlp.w1": "deadbeef"}))
    assert mismatches == ["model.layers.1.mlp.w1"]
    assert _last_json(handler) == {"action": "compare", "baseline": {"model.layers.1.mlp.w1": "deadbeef"}}


def test_compare_returns_empty_list_on_match(server):
    base_url, handler = server
    handler.canned_body = {"match": True, "mismatches": []}
    assert _run(_client(server).compare({"w1": "same"})) == []


def test_reset_weights(server):
    base_url, handler = server
    handler.canned_body = {"status": "reset"}
    _run(_client(server).reset_weights())
    assert _last_json(handler) == {"action": "reset"}


# ---------------------------------------------------------------------------
# Failure handling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("status", [400, 404, 500, 503])
def test_non_2xx_raises_http_error(server, status):
    base_url, handler = server
    handler.canned_status = status
    handler.canned_body = {"error": "engine busy"}
    with pytest.raises(VLLMHTTPError) as exc_info:
        _run(_client(server).start_update())
    assert exc_info.value.status_code == status
    assert "engine busy" in str(exc_info.value)


def test_pause_error_payload_raises_http_error(server):
    base_url, handler = server
    handler.canned_status = 400
    handler.canned_body = {"error": "already paused"}
    with pytest.raises(VLLMHTTPError, match="already paused"):
        _run(_client(server).pause())


def test_error_payload_is_a_backend_error(server):
    base_url, handler = server
    handler.canned_status = 503
    handler.canned_body = {"error": "down"}
    with pytest.raises(VLLMBackendError):
        _run(_client(server).resume())


def test_weight_info_missing_version_raises_response_error(server):
    base_url, handler = server
    handler.canned_body = {"unexpected": "shape"}
    with pytest.raises(VLLMResponseError, match="weight_version"):
        _run(_client(server).current_version())


def test_weight_info_non_string_version_raises_response_error(server):
    base_url, handler = server
    handler.canned_body = {"weight_version": 9}
    with pytest.raises(VLLMResponseError, match="weight_version"):
        _run(_client(server).current_version())


def test_checksum_missing_map_raises_response_error(server):
    base_url, handler = server
    handler.canned_body = {"message": "ok"}
    with pytest.raises(VLLMResponseError, match="checksums"):
        _run(_client(server).checksum())


def test_version_roundtrip_mismatch_is_detectable(server):
    """finish_update(w9) followed by a different current_version() is the
    server's inconsistency signal; the client must surface both values."""
    base_url, handler = server
    handler.canned_body = {"weight_version": "w8"}
    version = _run(_client(server).current_version())
    assert version != "w9"


class _FakeTransport:
    def __init__(self, response):
        self.response = response
        self.requests = []

    async def request(self, method, path, *, json_body=None, query=None):
        self.requests.append({"method": method, "path": path, "json_body": json_body, "query": query})
        return self.response


def test_weight_client_supports_injected_transport():
    from titaninfra.rl.backends.vllm.http import HttpResponse

    transport = _FakeTransport(
        HttpResponse(status=200, headers={}, body=json.dumps({"weight_version": "w1"}).encode())
    )
    client = VLLMWeightClient(_config(), transport=transport)
    assert _run(client.current_version()) == "w1"
    assert transport.requests[0]["method"] == "GET"
    assert transport.requests[0]["path"] == "/weight_info"


def test_channel_plan_worker_readback_rpc(server):
    _, handler = server
    handler.canned_body = {"results": [{"channel_rank": 1}]}
    assert _run(_client(server, request_timeout_seconds=None).weight_channel()) == [{"channel_rank": 1}]
    assert handler.last_request["path"] == "/collective_rpc"
    request = _last_json(handler)
    assert request["method"] == "titaninfra_weight_channel"
    assert 0 < request["timeout"] <= 30
    handler.canned_body = {"results": []}
    with pytest.raises(VLLMResponseError):
        _run(_client(server).weight_channel())
