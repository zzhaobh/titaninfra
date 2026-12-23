"""Shared token response fixtures for native vLLM client tests."""

from titaninfra.rl.backends.vllm.config import VLLMConfig


def _config(**overrides):
    kwargs = dict(base_url="http://127.0.0.1:23931")
    kwargs.update(overrides)
    return VLLMConfig(**kwargs)


def _tokens_response(
    token_ids=(11, 12),
    logprobs=(-0.1, -0.2),
    finish_reason="stop",
    request_id="req-1",
    weight_versions=None,
    output_mode="tokens",
    stop_reason=None,
):
    content = [
        {
            "token_id": token_ids[i] if i < len(token_ids) else -1,
            "logprob": lp,
            "rank": 1,
            "top_logprobs": [],
        }
        for i, lp in enumerate(logprobs)
    ]
    choice = {
        "index": 0,
        "finish_reason": finish_reason,
        "stop_reason": stop_reason,
        "token_ids": list(token_ids),
        "logprobs": {"content": content},
    }
    if weight_versions is not None:
        choice["weight_versions"] = weight_versions
    body = {"request_id": request_id, "output_mode": output_mode, "choices": [choice]}
    return body


class _FakeTransport:
    def __init__(self, response):
        self.response = response
        self.requests = []

    async def request(self, method, path, *, json_body=None, query=None):
        self.requests.append({"method": method, "path": path, "json_body": json_body, "query": query})
        return self.response
