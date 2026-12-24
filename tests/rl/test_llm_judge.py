"""Offline contract tests for the synchronous judge."""

import hashlib
import json
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from titaninfra.config import LLMJudgeConfig
from titaninfra.rl.rubrics.composed import ComposedRewardFn, ResolvedRewardTerm
from titaninfra.rl.rubrics.llm_judge import LLMJudgeError, LLMJudgeReward
from titaninfra.rl.types import Completion, RubricOutput, Sample

_SAMPLE = Sample("q", ({"role": "user", "content": "Question?"},), {"references": ["expected"]})
_COMPLETION = Completion(
    token_ids=(1,),
    behavior_logprobs=(-0.1,),
    finish_reason="stop",
    policy_version=0,
    message={"role": "assistant", "content": "candidate"},
    request_id="r",
)
_GOOD = '{"score":0.75,"reason":"partial"}'


def _body(content):
    return json.dumps({"choices": [{"message": {"content": content}}]}).encode()


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setenv("no_proxy", "*")
    state = SimpleNamespace(requests=[], statuses=[], delay=0, body=_body(_GOOD))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state.requests.append((self.path, self.headers.get("Authorization"), payload))
            status = state.statuses.pop(0) if state.statuses else 200
            if state.delay:
                time.sleep(state.delay)
            try:
                self.send_response(status)
                self.end_headers()
                self.wfile.write(state.body)
            except ConnectionError:
                pass  # Client already timed out.

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as httpd:
        state.url = f"http://127.0.0.1:{httpd.server_port}"
        thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            yield state
        finally:
            httpd.shutdown()
            thread.join()


def _judge(server, **options):
    return LLMJudgeReward(LLMJudgeConfig(server.url, "test-judge", **options))


@pytest.mark.parametrize(("suffix", "content"), [("/", "  " + _GOOD + "\n"), ("/v1/", f"```json\n{_GOOD}\n```")])
def test_score(server, suffix, content):
    server.url += suffix
    server.body = _body(content)
    result = _judge(server)(_SAMPLE, _COMPLETION)
    assert isinstance(result, RubricOutput)
    assert result.reward == 0.75
    [(path, auth, payload)] = server.requests
    assert path == "/v1/chat/completions"
    assert auth is None
    assert payload["model"] == "test-judge"
    assert payload["temperature"] == 0.0
    assert payload["max_tokens"] == 512
    assert payload["stream"] is False
    messages = payload["messages"]
    assert "JSON" in messages[0]["content"]
    for text in ("Question?", "expected", "candidate"):
        assert text in messages[1]["content"]
    info = result.breakdown
    assert info["verifier_version"] == "llm_judge/1"
    assert info["judge_model"] == "test-judge"
    assert info["reason"] == "partial"
    assert info["attempts"] == 1
    assert info["latency_seconds"] >= 0
    assert info["response_sha256"] == hashlib.sha256(content.encode()).hexdigest()
    assert (
        info["prompt_sha256"]
        == hashlib.sha256(json.dumps(messages, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    )
    json.dumps(info, allow_nan=False)


@pytest.mark.parametrize(
    "content",
    [
        "{",
        "intro\n" + _GOOD + "\nend",
        _GOOD + _GOOD,
        "```json\n" + _GOOD + "\n``` extra",
        '{"reason":"bad"}',
        '{"score":1}',
        '{"score":0,"reason":false}',
        '{"score":0,"score":1,"reason":"bad"}',
        None,
        *[
            '{"score":' + value + ',"reason":"bad"}'
            for value in ("-0.1", "1.2", "NaN", "Infinity", "1e999", "true", '"1"')
        ],
    ],
)
def test_bad_content_is_not_retried(server, content):
    server.body = _body(content)
    with pytest.raises(LLMJudgeError):
        _judge(server, max_retries=1)(_SAMPLE, _COMPLETION)
    assert len(server.requests) == 1


@pytest.mark.parametrize("body", [b"\xff", b"{}", b'{"choices":[]}'])
def test_bad_envelope(server, body):
    server.body = body
    with pytest.raises(LLMJudgeError):
        _judge(server)(_SAMPLE, _COMPLETION)


@pytest.mark.parametrize("status", [429, 500])
def test_retry(server, status):
    server.statuses = [status, 200]
    result = _judge(server, max_retries=1)(_SAMPLE, _COMPLETION)
    assert result.reward == 0.75
    assert result.breakdown["attempts"] == len(server.requests) == 2


@pytest.mark.parametrize(("status", "count"), [(400, 1), (503, 2)])
def test_http_failure(server, status, count):
    server.statuses = [status] * 3
    with pytest.raises(LLMJudgeError, match=str(status)):
        _judge(server, max_retries=1)(_SAMPLE, _COMPLETION)
    assert len(server.requests) == count


def test_timeout(server):
    server.delay = 0.3
    with pytest.raises(LLMJudgeError, match="timeout"):
        _judge(server, timeout_seconds=0.05)(_SAMPLE, _COMPLETION)


def test_runtime_auth(server, monkeypatch):
    name = "TEST_JUDGE_TOKEN"
    monkeypatch.delenv(name, raising=False)
    judge = _judge(server, api_key_env=name)
    with pytest.raises(LLMJudgeError):
        judge(_SAMPLE, _COMPLETION)
    assert not server.requests
    token = secrets.token_hex(16)
    monkeypatch.setenv(name, token)
    result = judge(_SAMPLE, _COMPLETION)
    assert server.requests[0][1] == "Bearer " + token
    assert token not in repr(result)
    for status in (401, 200):
        server.statuses = [status]
        server.body = _body(token)
        with pytest.raises(LLMJudgeError) as error:
            judge(_SAMPLE, _COMPLETION)
        assert token not in str(error.value)


def test_limits(server):
    with pytest.raises(LLMJudgeError):
        _judge(server, max_prompt_chars=5)(_SAMPLE, _COMPLETION)
    assert not server.requests
    with pytest.raises(LLMJudgeError):
        _judge(server, max_response_bytes=len(server.body) - 1, max_retries=1)(_SAMPLE, _COMPLETION)
    assert len(server.requests) == 1


@pytest.mark.parametrize(
    "options",
    [{"max_retries": n} for n in (True, -1, 4, 1.0)]
    + [{"api_key_env": "not a name"}, {"timeout_seconds": float("nan")}, {"max_tokens": 0}],
)
def test_config(options):
    with pytest.raises(ValueError):
        LLMJudgeConfig("http://127.0.0.1", "judge", **options)


def test_invalid_scheme():
    with pytest.raises(ValueError):
        LLMJudgeConfig("file:///tmp", "judge")


def test_composed(server):
    judge = _judge(server, rubric_prompt="Grade task completion.")
    composed = ComposedRewardFn(
        [ResolvedRewardTerm("judge", judge, 3), ResolvedRewardTerm("other", lambda *_: 0.25, 1)]
    )
    sample = Sample("agent", _SAMPLE.messages)
    result = composed(sample, _COMPLETION)
    assert result.reward == 0.625
    assert result.breakdown["terms"]["judge"]["breakdown"]["reason"] == "partial"
    assert "Grade task completion." in server.requests[0][2]["messages"][0]["content"]
    server.statuses = [500]
    with pytest.raises(LLMJudgeError):
        composed(sample, _COMPLETION)
