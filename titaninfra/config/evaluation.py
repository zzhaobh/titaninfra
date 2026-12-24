"""Offline checkpoint evaluation without importing the generation backend."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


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
