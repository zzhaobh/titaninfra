from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from titaninfra.config import EvalConfig
    from titaninfra.data.sft.types import RenderedPrompt


@dataclass(frozen=True)
class Generation:
    token_ids: tuple[int, ...]
    finish_reason: str
    stop_reason: str | int | None
    raw_text: str | None = None


class GenerationBackend(Protocol):
    def generate(
        self, prompts: Sequence[RenderedPrompt], *, sampling_overrides: Mapping[str, Any] | None = None
    ) -> list[Generation]: ...


class VLLMOfflineBackend:
    def __init__(self, config: EvalConfig, model: Path, tokenizer: Path):
        from vllm import LLM, SamplingParams, __version__

        try:
            from vllm.inputs import TokensPrompt
        except ImportError:
            from vllm import TokensPrompt
        self.vllm_version = __version__
        self._tokens = TokensPrompt
        self._params = SamplingParams
        self.config = config
        options = {} if config.max_model_len is None else {"max_model_len": config.max_model_len}
        self.llm = LLM(
            model=str(model),
            tokenizer=str(tokenizer),
            tensor_parallel_size=config.tensor_parallel_size,
            gpu_memory_utilization=config.gpu_memory_utilization,
            dtype=config.dtype,
            trust_remote_code=config.trust_remote_code,
            seed=config.seed,
            **options,
        )

    def generate(
        self, prompts: Sequence[RenderedPrompt], *, sampling_overrides: Mapping[str, Any] | None = None
    ) -> list[Generation]:
        c = self.config
        overrides = dict(sampling_overrides or {})
        unknown = set(overrides) - {"temperature", "top_p", "max_tokens"}
        if unknown:
            raise ValueError(f"Unsupported sampling overrides: {sorted(unknown)}")
        params = self._params(
            n=1,
            temperature=overrides.get("temperature", c.temperature),
            top_p=overrides.get("top_p", c.top_p),
            max_tokens=overrides.get("max_tokens", c.max_new_tokens),
            seed=c.seed,
            stop_token_ids=list(prompts[0].stop_policy.stop_token_ids),
            ignore_eos=False,
        )
        requests = self.llm.generate([self._tokens(prompt_token_ids=list(p.token_ids)) for p in prompts], params)
        if len(requests) != len(prompts):
            raise RuntimeError("vLLM request count mismatch")
        results = []
        for r in requests:
            if len(r.outputs) != 1:
                raise RuntimeError("Expected exactly one completion")
            g = r.outputs[0]
            if g.finish_reason not in ("stop", "length"):
                raise RuntimeError(f"Unexpected finish reason: {g.finish_reason}")
            results.append(Generation(tuple(g.token_ids), g.finish_reason, g.stop_reason, g.text))
        return results

    def close(self) -> None:
        llm = getattr(self, "llm", None)
        if llm is None:
            return
        self.llm = None
        close = getattr(llm, "close", None)
        if callable(close):
            close()
        del llm
        import gc

        gc.collect()
        try:
            import torch
        except ImportError:
            return
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
