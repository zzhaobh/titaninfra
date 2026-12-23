"""Verify the binary answering the local native server's readiness probe."""

from importlib.metadata import PackageNotFoundError, version

from titaninfra._vllm_version import VLLM_RELEASE, is_supported_vllm_build

from .errors import VLLMResponseError
from .http import UrllibTransport, decode_json, raise_for_api_error, raise_for_status


async def verify_server_build(base_url: str, *, timeout_seconds: float) -> str:
    """Read the server build once and require the generator worker's exact distribution."""
    try:
        installed = version("vllm")
    except PackageNotFoundError as exc:
        raise VLLMResponseError("generator worker has no vLLM distribution metadata") from exc
    if not is_supported_vllm_build(installed):
        raise VLLMResponseError(f"expected vLLM {VLLM_RELEASE}, worker has {installed!r}")
    response = await UrllibTransport(base_url, timeout_seconds).request("GET", "/version")
    raise_for_status(response)
    payload = decode_json(response)
    raise_for_api_error(payload)
    reported = payload.get("version") if isinstance(payload, dict) else None
    if reported != installed:
        raise VLLMResponseError(f"vLLM server reported {reported!r}, worker has {installed!r}")
    return reported
