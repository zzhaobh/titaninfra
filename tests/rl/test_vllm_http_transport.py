"""Loopback coverage for HTTP request cancellation."""

from __future__ import annotations

import asyncio
import http.client
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from time import monotonic

import pytest

from titaninfra.rl.backends.vllm.http import UrllibTransport


@pytest.mark.parametrize("connection", ["close", "keep-alive"])
def test_cancelled_request_releases_response_body_reader(connection, monkeypatch):
    response_parsed = threading.Event()
    peer_disconnected = threading.Event()
    original_getresponse = http.client.HTTPConnection.getresponse

    def observe_response(client):
        response = original_getresponse(client)
        response_parsed.set()
        return response

    monkeypatch.setattr(http.client.HTTPConnection, "getresponse", observe_response)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            self.send_response(200)
            self.send_header("Connection", connection)
            self.send_header("Content-Length", "10")
            self.end_headers()
            self.wfile.write(b"{")
            self.wfile.flush()
            self.connection.settimeout(3.0)
            try:
                if self.connection.recv(1) == b"":
                    peer_disconnected.set()
            except TimeoutError:
                pass

        def log_message(self, *_args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        host, port = server.server_address
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        async def run_request():
            transport = UrllibTransport(f"http://{host}:{port}", timeout_seconds=5.0)
            request = asyncio.create_task(transport.request("GET", "/weight_info"))
            assert await asyncio.to_thread(response_parsed.wait, 2.0)
            start = monotonic()
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(request, timeout=0.15)
            return start

        try:
            start = asyncio.run(run_request())
            elapsed = monotonic() - start
            assert elapsed < 1.5
            assert peer_disconnected.wait(0.5)
        finally:
            server.shutdown()
            thread.join(timeout=2.0)


@pytest.mark.parametrize("close", [False, True])
@pytest.mark.parametrize("connection", [http.client.HTTPConnection, http.client.HTTPSConnection])
def test_cancel_or_close_during_connect_sends_no_post(monkeypatch, connection, close):
    import socket

    from titaninfra.rl.backends.vllm.errors import VLLMTransportError

    connecting, resume, done = threading.Event(), threading.Event(), threading.Event()
    client, peer = socket.socketpair()
    peer.settimeout(3)
    original = UrllibTransport._request

    def blocked_connect(conn):
        connecting.set()
        assert resume.wait(3)
        conn.sock = client

    def observe(*args):
        try:
            return original(*args)
        finally:
            done.set()

    monkeypatch.setattr(connection, "connect", blocked_connect)
    monkeypatch.setattr(UrllibTransport, "_request", observe)

    async def run():
        url = "https://example.test" if connection is http.client.HTTPSConnection else "http://example.test"
        transport = UrllibTransport(url, timeout_seconds=None, max_workers=1)
        task = asyncio.create_task(transport.request("POST", "/inference/v1/generate", json_body={}))
        try:
            assert await asyncio.to_thread(connecting.wait, 2)
            if close:
                transport.close()
            else:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            resume.set()
            if close:
                with pytest.raises(VLLMTransportError):
                    await task
            assert await asyncio.to_thread(done.wait, 2)
            assert peer.recv(1) == b""
        finally:
            resume.set()
            transport.close()

    with client, peer:
        peer.shutdown(socket.SHUT_WR)
        asyncio.run(run())
