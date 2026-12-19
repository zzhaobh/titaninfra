from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

from titaninfra import __version__

from .reporting import aggregate, check_empty, publish
from .scoring import SCORER_VERSIONS, score_answer, validate_gold
from .tasks import DEFAULT_SCORERS, PROMPT_VERSIONS, EvalExample, load_examples
from .vllm_backend import Generation, GenerationBackend, VLLMOfflineBackend

if TYPE_CHECKING:
    from titaninfra.data.sft.types import RenderedPrompt


@dataclass(frozen=True)
class EvalConfig:
    checkpoint: Path
    data: Path
    output_dir: Path
    family: str
    task: str
    checkpoint_format: str = "hf"
    model_name: str | None = None
    hf_assets: Path | None = None
    export_dir: Path | None = None
    export_dtype: str = "bfloat16"
    tokenizer: Path | None = None
    step: int | None = None
    split: str = "test"
    limit: int | None = None
    scorer: str | None = None
    temperature: float = 0.0
    top_p: float = 1.0
    max_new_tokens: int = 1024
    max_model_len: int | None = None
    seed: int = 0
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.9
    dtype: str = "auto"
    trust_remote_code: bool = False


def _validate_hf(path: Path) -> None:
    if not (path / "config.json").is_file():
        raise ValueError(f"Missing config.json in {path}")
    for index in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        p = path / index
        if p.exists():
            mapping = json.loads(p.read_text()).get("weight_map")
            if not isinstance(mapping, dict) or not mapping:
                raise ValueError(f"Invalid weight map: {p}")
            for name in set(mapping.values()):
                if Path(name).name != name or not (path / name).is_file():
                    raise ValueError(f"Missing or invalid shard: {name}")
    if not any(
        f.is_file()
        for pattern in ("*.safetensors", "pytorch_model.bin", "pytorch_model-*-of-*.bin")
        for f in path.glob(pattern)
    ):
        raise ValueError(f"Missing HF weights in {path}")


def resolve_checkpoint(config: EvalConfig) -> Path:
    c = config
    path = c.checkpoint.resolve()
    if c.checkpoint_format == "dcp":
        if not c.model_name or not c.hf_assets or not c.export_dir:
            raise ValueError("DCP requires --model-name, --hf-assets and --export-dir")
        if not (path / ".metadata").is_file() or not c.hf_assets.is_dir():
            raise ValueError("Missing DCP .metadata or HF assets")
        check_empty(c.export_dir, path, c.hf_assets, c.output_dir)
        from titaninfra import to_hf

        to_hf(
            dcp_path=str(path),
            output_path=str(c.export_dir.resolve()),
            model_name=c.model_name,
            hf_assets_path=str(c.hf_assets.resolve()),
            export_dtype=c.export_dtype,
        )
        path = c.export_dir.resolve()
    elif c.checkpoint_format != "hf":
        raise ValueError("Expected hf or dcp")
    _validate_hf(path)
    return path


def _hash(value: list) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _parse(sample_id: str, p: RenderedPrompt, g: Generation, tokenizer):
    from titaninfra.data.sft.renderer import parse_completion

    policy = p.stop_policy
    try:
        parsed = parse_completion(
            g.token_ids, finish_reason=g.finish_reason, tokenizer=tokenizer, family=p.receipt.family
        )
    except ValueError as exc:
        if (
            g.finish_reason != "length"
            and g.stop_reason is not None
            and g.stop_reason in (*policy.stop_token_ids, policy.server_eos_token_id)
            and "Missing terminal stop marker" in str(exc)
        ):
            raise RuntimeError(f"{sample_id}: check vLLM stop-token retention") from exc
        raise
    return parsed


def _evaluate(x: EvalExample, p: RenderedPrompt, g: Generation, tokenizer, scorer: str) -> dict:
    truncated = g.finish_reason == "length"
    result = dict(
        sample_id=x.sample_id,
        gold=x.gold,
        prompt_token_ids=list(p.token_ids),
        completion_token_ids=list(g.token_ids),
        raw_text=g.raw_text,
        finish_reason=g.finish_reason,
        stop_reason=g.stop_reason,
        prompt_tokens=len(p.token_ids),
        completion_tokens=len(g.token_ids),
        truncated=truncated,
        score=0.0,
        content="",
        parse_error=None,
        stop_token_id=None,
        diagnostics=[],
    )
    try:
        parsed = _parse(x.sample_id, p, g, tokenizer)
    except ValueError as exc:
        result["parse_error"] = str(exc)
        return result
    result.update(content=parsed.content, stop_token_id=parsed.stop_token_id, diagnostics=list(parsed.diagnostics))
    if not truncated:
        score = score_answer(parsed.content, x.gold, scorer)
        result["score"] = score.score
        result["diagnostics"].extend(score.diagnostics)
    return result


def run_eval(config: EvalConfig, *, backend: GenerationBackend | None = None) -> dict:
    start = perf_counter()
    c = config
    for key in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ.setdefault(key, "1")
    check_empty(c.output_dir, c.checkpoint, c.hf_assets, c.export_dir)
    examples = load_examples(c.data, c.task, c.split, c.limit)
    scorer = c.scorer or DEFAULT_SCORERS[c.task]
    for x in examples:
        validate_gold(x.gold, scorer)
    t = perf_counter()
    model = resolve_checkpoint(c)
    export = perf_counter() - t if c.checkpoint_format == "dcp" else 0.0
    tok_path = (c.tokenizer or model).resolve()
    if not tok_path.is_dir():
        raise ValueError(f"Missing tokenizer: {tok_path}")
    from titaninfra.data.sft.renderer import render_prompt, stop_policy_for
    from titaninfra.data.sft_utils import load_tokenizer

    tokenizer = load_tokenizer(str(tok_path), local_files_only=True, trust_remote_code=c.trust_remote_code)
    policy = stop_policy_for(tokenizer, c.family)
    prompts = []
    for x in examples:
        p = render_prompt(x.sample_json, tokenizer, c.family)
        if p.stop_policy != policy:
            raise ValueError("Inconsistent family stop policy")
        if p.multimodal is not None:
            raise ValueError(f"{x.sample_id}: multimodal prompts are not supported in offline text eval")
        n = len(p.token_ids)
        if c.max_model_len is not None and n + c.max_new_tokens > c.max_model_len:
            raise ValueError(f"{x.sample_id}: prompt {n} + {c.max_new_tokens} exceeds {c.max_model_len}")
        prompts.append(p)
    t = perf_counter()
    owns_backend = backend is None
    if owns_backend:
        backend = VLLMOfflineBackend(c, model, tok_path)
    load = perf_counter() - t
    try:
        t = perf_counter()
        gens = backend.generate(prompts)
        elapsed = perf_counter() - t
        if len(gens) != len(prompts) or any(g.finish_reason not in ("stop", "length") for g in gens):
            raise RuntimeError("Invalid generation batch")
        rows = [_evaluate(x, p, g, tokenizer, scorer) for x, p, g in zip(examples, prompts, gens, strict=True)]
    finally:
        if owns_backend:
            close = getattr(backend, "close", None)
            if callable(close):
                close()
    summary = _build_summary(c, model, examples, prompts, rows, scorer, backend, start, elapsed, export, load)
    publish(c.output_dir, rows, summary)
    return summary


def _build_summary(c, model, examples, prompts, rows, scorer, backend, start, elapsed, export=0.0, load=0.0) -> dict:
    counts, metrics = aggregate(rows)
    policy = prompts[0].stop_policy
    rate_elapsed = max(elapsed, 1e-9)
    r = prompts[0].receipt
    match = re.fullmatch(r"step-(\d+)", c.checkpoint.name)
    step = c.step if c.step is not None else int(match[1]) if match else None
    data_hash = _hash([dict(id=x.sample_id, sample_json=x.sample_json, gold=x.gold) for x in examples])
    prompt_hash = _hash([p.token_ids for p in prompts])
    return dict(
        schema_version=1,
        status="complete",
        checkpoint=dict(
            source=str(c.checkpoint.resolve()),
            format=c.checkpoint_format,
            step=step,
            resolved_hf_path=str(model),
            model_name=c.model_name,
        ),
        task=dict(
            name=c.task,
            split=c.split,
            prompt_version=PROMPT_VERSIONS[c.task],
            scorer=scorer,
            scorer_version=SCORER_VERSIONS[scorer],
            data_sha256=data_hash,
            limit=c.limit,
            prompt_token_ids_sha256=prompt_hash,
        ),
        renderer=dict(
            family=r.family,
            encoder=r.encoder,
            renderer_version=r.renderer,
            tokenizer_name=r.tokenizer_name,
            tokenizer_revision=r.tokenizer_revision,
            stop_token_ids=list(policy.stop_token_ids),
            server_eos_token_id=policy.server_eos_token_id,
            generation_trailer=r.generation_trailer,
        ),
        sampling=dict(
            n=1,
            temperature=c.temperature,
            top_p=c.top_p,
            seed=c.seed,
            max_new_tokens=c.max_new_tokens,
            max_model_len=c.max_model_len,
            ignore_eos=False,
        ),
        counts=counts,
        metrics=metrics,
        timing=dict(
            export_seconds=export,
            model_load_seconds=load,
            generation_seconds=elapsed,
            total_seconds=perf_counter() - start,
            samples_per_second=len(rows) / rate_elapsed,
            completion_tokens_per_second=sum(row["completion_tokens"] for row in rows) / rate_elapsed,
        ),
        runtime=dict(
            backend="vllm" if isinstance(backend, VLLMOfflineBackend) else type(backend).__name__,
            vllm_version=getattr(backend, "vllm_version", None),
            titaninfra_version=__version__,
            tensor_parallel_size=c.tensor_parallel_size,
            dtype=c.dtype,
        ),
    )
