"""The native serving and monitoring adapters target the same vLLM release."""

import re

VLLM_RELEASE = "0.35.0"


def is_supported_vllm_build(version: object) -> bool:
    """Accept the exact public release and optional PEP 440 local build label."""
    if not isinstance(version, str):
        return False
    public, separator, local = version.partition("+")
    return public == VLLM_RELEASE and (
        not separator or re.fullmatch(r"[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*", local) is not None
    )
