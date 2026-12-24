from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from html import escape
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

import titaninfra.config as _config

from . import reporting
from .offline import _build_summary, _evaluate, _parse, _validate_hf
from .scoring import validate_gold
from .tasks import DEFAULT_SCORERS, _messages, examples_from_rows, load_examples
from .vllm_backend import GenerationBackend, VLLMOfflineBackend

if TYPE_CHECKING:
    from titaninfra.data.sft.types import RenderedPrompt


@dataclass(frozen=True)
class GenerationResult:
    content: str
    raw_text: str | None
    finish_reason: str
    stop_token_id: int | None
    diagnostics: tuple[str, ...]
    prompt_token_ids: tuple[int, ...]
    completion_token_ids: tuple[int, ...]

    def _repr_markdown_(self) -> str:
        return (
            f"**finish_reason:** {escape(self.finish_reason)} · **tokens:** {len(self.prompt_token_ids)} prompt, "
            f"{len(self.completion_token_ids)} completion\n\n<pre>{escape(self.content)}</pre>\n\n"
            f"**diagnostics:** {escape('; '.join(self.diagnostics) or 'none')}"
        )


def _table(headers, rows, *, pre_column=None):
    head = "".join(f"<th>{escape(h)}</th>" for h in headers)
    body = []
    for row in rows:
        cells = []
        for i, value in enumerate(row):
            text = escape(str(value))
            if i == pre_column:
                text = f'<pre style="white-space:pre-wrap">{text}</pre>'
            cells.append(f"<td>{text}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


@dataclass(frozen=True)
class EvalResult:
    summary: dict
    samples: list[dict]
    prompt_texts: dict[str, str] = field(default_factory=dict)
    label: str | None = None

    @property
    def accuracy(self) -> float:
        return self.metrics["accuracy"]

    @property
    def counts(self) -> dict:
        return self.summary["counts"]

    @property
    def metrics(self) -> dict:
        return self.summary["metrics"]

    def to_pandas(self):
        import pandas as pd

        columns = [
            "sample_id",
            "score",
            "finish_reason",
            "truncated",
            "gold",
            "content",
            "raw_text",
            "prompt_text",
            "parse_error",
            "diagnostics",
            "prompt_tokens",
            "completion_tokens",
        ]
        rows = [dict(r, prompt_text=self.prompt_texts.get(r["sample_id"])) for r in self.samples]
        return pd.DataFrame(rows, columns=columns)

    def _view(self, predicate) -> EvalResult:
        rows = [r for r in self.samples if predicate(r)]
        texts = {r["sample_id"]: self.prompt_texts[r["sample_id"]] for r in rows if r["sample_id"] in self.prompt_texts}
        return replace(self, samples=rows, prompt_texts=texts)

    def correct(self) -> EvalResult:
        return self._view(lambda r: r["score"] >= 1)

    def wrong(self) -> EvalResult:
        return self._view(lambda r: not r["truncated"] and r["score"] < 1)

    def truncated(self) -> EvalResult:
        return self._view(lambda r: r["truncated"])

    def unparseable(self) -> EvalResult:
        return self._view(lambda r: r["parse_error"] is not None)

    def get(self, sample_id: str) -> dict:
        for r in self.samples:
            if r["sample_id"] == sample_id:
                return r
        raise KeyError(sample_id)

    def show(self, n: int = 5, *, max_chars: int = 800) -> None:
        for r in self.samples[:n]:
            sid = r["sample_id"]
            print(
                f"[{sid}] score={r['score']} finish_reason={r['finish_reason']} "
                f"completion_tokens={r['completion_tokens']}"
            )
            print("prompt:", self.prompt_texts.get(sid, "")[:max_chars])
            print("gold:", r["gold"])
            print("content:", r["content"][:max_chars])
            print("parse_error:", r["parse_error"], "diagnostics:", r["diagnostics"])

    def _repr_html_(self) -> str:
        c, t, r = self.counts, self.summary["task"], self.summary["renderer"]
        info = (
            f"accuracy {self.accuracy:.2%} · correct {c['correct']:g}/{c['total']} · truncated {c['truncated']} · "
            f"unparseable {c['unparseable']} · family {r['family']} · renderer {r['renderer_version']} · "
            f"scorer {t['scorer_version']}"
        )
        headers = ["sample_id", "score", "finish_reason", "gold", "content"]
        rows = [
            (s["sample_id"], s["score"], s["finish_reason"], s["gold"], s["content"][:300]) for s in self.samples[:10]
        ]
        view_note = f" · showing {len(self.samples)} samples" if len(self.samples) != c["total"] else ""
        return (
            f"<div><strong>{escape(self.label or t['name'])}</strong><p>{escape(info + view_note)}</p>"
            f"{_table(headers, rows, pre_column=4)}</div>"
        )

    def save(self, output_dir: str | Path) -> Path:
        path = Path(output_dir)
        reporting.publish(path, self.samples, self.summary)
        return path


@dataclass(frozen=True)
class ComparisonResult:
    table: list[list[str]]

    def to_pandas(self):
        import pandas as pd

        return pd.DataFrame(self.table[1:], columns=self.table[0])

    def show(self) -> None:
        print(self._repr_markdown_(), end="")

    def _repr_markdown_(self) -> str:
        return reporting.comparison_markdown(self.table)

    def _repr_html_(self) -> str:
        return _table(self.table[0], self.table[1:])

    def save(self, output_dir: str | Path) -> Path:
        path = Path(output_dir)
        reporting.save_comparison(self.table, path)
        return path


def compare(items: Sequence[EvalResult | str | Path], *, output_dir: str | Path | None = None) -> ComparisonResult:
    summaries = []
    for item in items:
        if isinstance(item, EvalResult):
            summaries.append(item.summary)
        else:
            path = Path(item)
            if path.is_dir():
                path = path / "summary.json"
            summaries.append(json.loads(path.read_text(encoding="utf8")))
    result = ComparisonResult(reporting.comparison_table(summaries))
    if output_dir is not None:
        result.save(output_dir)
    return result


def _offsets(size: int, batch_size: int | None):
    if batch_size is None:
        return range(1)
    try:
        from tqdm.auto import trange
    except ImportError:
        return range(0, size, batch_size)
    return trange(0, size, batch_size, desc="Batches")


class Evaluator:
    """Reuse one local HF model across interactive generations and evaluation runs."""

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        family: str,
        tokenizer: str | Path | None = None,
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.9,
        max_model_len: int | None = None,
        dtype: str = "auto",
        trust_remote_code: bool = False,
        seed: int = 0,
        max_new_tokens: int = 1024,
        backend: GenerationBackend | None = None,
        tokenizer_loader=None,
    ):
        self._backend = None
        for key in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
            os.environ.setdefault(key, "1")
        self._model = Path(checkpoint).resolve()
        _validate_hf(self._model)
        tok_path = Path(tokenizer or self._model).resolve()
        if not tok_path.is_dir():
            raise ValueError(f"Missing tokenizer: {tok_path}")
        from titaninfra.data.sft.renderer import stop_policy_for

        if tokenizer_loader is None:
            from titaninfra.data.sft_utils import load_tokenizer

            tokenizer_loader = load_tokenizer
        self.tokenizer = tokenizer_loader(str(tok_path), local_files_only=True, trust_remote_code=trust_remote_code)
        self._policy = stop_policy_for(self.tokenizer, family)
        self._config = _config.EvalConfig(
            self._model,
            Path("<memory>"),
            Path("<memory>"),
            family,
            "jsonl",
            tokenizer=tok_path,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            dtype=dtype,
            trust_remote_code=trust_remote_code,
            seed=seed,
            max_new_tokens=max_new_tokens,
        )
        self._backend = backend if backend is not None else VLLMOfflineBackend(self._config, self._model, tok_path)

    def _render(self, sample: dict, sid: str) -> RenderedPrompt:
        from titaninfra.data.sft.renderer import render_prompt

        p = render_prompt(sample, self.tokenizer, self._config.family)
        if p.stop_policy != self._policy:
            raise ValueError("Inconsistent family stop policy")
        if p.multimodal is not None:
            raise ValueError(f"{sid}: multimodal prompts are not supported in offline text eval")
        return p

    def render(self, prompt: str | Sequence[Mapping]) -> RenderedPrompt:
        if isinstance(prompt, str):
            prompt = [{"role": "user", "content": prompt}]
        messages = [dict(m) if isinstance(m, Mapping) else m for m in prompt]
        return self._render({"messages": _messages(messages)}, "prompt")

    def _check_length(self, p: RenderedPrompt, c: _config.EvalConfig, sid: str) -> None:
        n = len(p.token_ids)
        if c.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        if c.max_model_len is not None and n + c.max_new_tokens > c.max_model_len:
            raise ValueError(f"{sid}: prompt {n} + {c.max_new_tokens} exceeds {c.max_model_len}")

    def _generate(self, prompts, c: _config.EvalConfig):
        backend = self._backend
        if backend is None:
            raise RuntimeError("Evaluator is closed")
        overrides = dict(temperature=c.temperature, top_p=c.top_p, max_tokens=c.max_new_tokens)
        gens = backend.generate(prompts, sampling_overrides=overrides)
        if len(gens) != len(prompts) or any(g.finish_reason not in ("stop", "length") for g in gens):
            raise RuntimeError("Invalid generation batch")
        return gens

    def generate(
        self,
        prompt: str | Sequence[Mapping],
        *,
        max_new_tokens: int | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> GenerationResult:
        p = self.render(prompt)
        c = replace(
            self._config,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=self._config.max_new_tokens if max_new_tokens is None else max_new_tokens,
        )
        self._check_length(p, c, "prompt")
        (g,) = self._generate([p], c)
        try:
            parsed = _parse("prompt", p, g, self.tokenizer)
        except ValueError as exc:
            content, stop, diagnostics = "", None, (str(exc),)
        else:
            content, stop, diagnostics = parsed.content, parsed.stop_token_id, tuple(parsed.diagnostics)
        return GenerationResult(
            content, g.raw_text, g.finish_reason, stop, diagnostics, tuple(p.token_ids), tuple(g.token_ids)
        )

    def run(
        self,
        task: str,
        data: str | Path | Iterable[dict],
        *,
        split: str = "test",
        limit: int | None = None,
        scorer: str | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_new_tokens: int | None = None,
        batch_size: int | None = 64,
        output_dir: str | Path | None = None,
        step: int | None = None,
    ) -> EvalResult:
        start = perf_counter()
        if batch_size is not None and (type(batch_size) is not int or batch_size < 1):
            raise ValueError("batch_size must be a positive integer or None")
        if output_dir is not None:
            reporting.check_empty(Path(output_dir), self._model, self._config.tokenizer)
        if isinstance(data, (str, Path)):
            examples = load_examples(Path(data), task, split, limit)
        else:
            examples = examples_from_rows(data, task, limit=limit)
        scorer = scorer or DEFAULT_SCORERS[task]
        for x in examples:
            validate_gold(x.gold, scorer)
        c = replace(
            self._config,
            task=task,
            split=split,
            limit=limit,
            scorer=scorer,
            step=step,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=self._config.max_new_tokens if max_new_tokens is None else max_new_tokens,
        )
        prompts = []
        texts = {}
        for x in examples:
            p = self._render(x.sample_json, x.sample_id)
            self._check_length(p, c, x.sample_id)
            prompts.append(p)
            texts[x.sample_id] = self.tokenizer.decode(p.token_ids, skip_special_tokens=False)
        elapsed = 0.0
        rows = []
        for i in _offsets(len(prompts), batch_size):
            end = i + (batch_size or len(prompts))
            batch = prompts[i:end]
            t = perf_counter()
            gens = self._generate(batch, c)
            elapsed += perf_counter() - t
            rows.extend(
                _evaluate(x, p, g, self.tokenizer, scorer) for x, p, g in zip(examples[i:end], batch, gens, strict=True)
            )
        summary = _build_summary(c, self._model, examples, prompts, rows, scorer, self._backend, start, elapsed)
        result = EvalResult(summary, rows, texts)
        if output_dir is not None:
            result.save(output_dir)
        return result

    def close(self) -> None:
        backend, self._backend = self._backend, None
        close = getattr(backend, "close", None)
        if callable(close):
            close()

    def __enter__(self) -> Evaluator:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self):
        with suppress(Exception):
            self.close()
