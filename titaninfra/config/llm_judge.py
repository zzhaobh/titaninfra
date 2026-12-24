"""Configuration for an OpenAI-compatible grading endpoint."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from urllib.parse import urlsplit


@dataclass(frozen=True, slots=True)
class LLMJudgeConfig:
    """Custom rubric_prompt replaces the grading criteria; the JSON contract stays fixed."""

    base_url: str
    model: str
    api_key_env: str | None = None
    timeout_seconds: float = 15.0
    max_retries: int = 0
    max_tokens: int = 512
    max_response_bytes: int = 1 << 20
    max_prompt_chars: int = 32768
    rubric_prompt: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.base_url, str) or re.search(r"[\x00-\x20?#]", self.base_url):
            raise ValueError("invalid base_url")
        url = urlsplit(self.base_url)
        if url.scheme not in ("http", "https") or not url.hostname or url.username is not None or url.port == 0:
            raise ValueError("base_url must be an HTTP(S) root without credentials")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model must be a nonempty string")
        if self.rubric_prompt is not None and (
            not isinstance(self.rubric_prompt, str) or not self.rubric_prompt.strip()
        ):
            raise ValueError("rubric_prompt must be a nonempty string")
        if self.api_key_env is not None and (
            not isinstance(self.api_key_env, str) or not re.fullmatch("[A-Za-z_][A-Za-z0-9_]*", self.api_key_env)
        ):
            raise ValueError("api_key_env must be an environment variable name")
        if type(self.max_retries) is not int or not 0 <= self.max_retries <= 3:
            raise ValueError("max_retries must be an integer in [0, 3]")
        if (
            type(self.timeout_seconds) not in (int, float)
            or not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0
        ):
            raise ValueError("timeout_seconds must be finite and positive")
        for name in ("max_tokens", "max_response_bytes", "max_prompt_chars"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")

    @property
    def endpoint(self) -> str:
        root = self.base_url.rstrip("/")
        if not root.endswith("/v1"):
            root += "/v1"
        return root + "/chat/completions"
