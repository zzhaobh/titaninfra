"""Exercise native server readiness, build readback and fail-closed cleanup."""

import asyncio
import json
import socket
import sys

import pytest

from titaninfra.rl.runtime.actors import VLLMServerProcess, VLLMServerProcessError

_SERVER = """
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        with open(sys.argv[3], "a") as log:
            print(self.path, file=log)
        self.send_response(200 if self.path in ("/weight_info", "/version") else 404)
        self.end_headers()
        self.wfile.write(sys.argv[2].encode() if self.path == "/version" else b'{"weight_version":"default"}')

HTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
"""


@pytest.mark.parametrize(
    "installed,reported,valid",
    [
        ("0.35.0", "0.35.0", True),
        ("0.35.0+cu132.local", "0.35.0+cu132.local", True),
        ("0.35.0+titaninfra.cu132.fi078", "0.35.0+titaninfra.cu132.fi078", True),
        ("0.35.0+titaninfra.cu132.fi078", "0.35.0", False),
        ("0.33.1", "0.33.1", False),
        ("0.35.0rc1", "0.35.0rc1", False),
        ("0.35.0+", "0.35.0+", False),
        ("0.35.0", "0.33.1", False),
        ("0.35.0+cu132", "0.35.0+cu130", False),
        ("0.35.0", None, False),
    ],
)
def test_native_server_build_readback(tmp_path, monkeypatch, installed, reported, valid):
    # Supply real distribution metadata without importing CUDA or replacing a production method.
    dist = tmp_path / f"vllm-{installed}.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text(f"Name: vllm\nVersion: {installed}\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    log = tmp_path / "requests"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = (sys.executable, "-c", _SERVER, str(port), json.dumps({"version": reported}), str(log))
    server = VLLMServerProcess(command, port=port, readiness_timeout_seconds=5, readiness_interval_seconds=0.02)

    async def run():
        try:
            if valid:
                await server.start()
                await server.start()
                assert server.server_version == reported
                assert log.read_text().splitlines() == ["/weight_info", "/version"]
            else:
                with pytest.raises(VLLMServerProcessError, match="version"):
                    await server.start()
                with pytest.raises(VLLMServerProcessError, match="terminal"):
                    await server.start()
        finally:
            await server.close()

    asyncio.run(run())
