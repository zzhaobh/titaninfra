from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

from .scoring import number

DEFAULT_SCORERS = {"gsm8k": "numeric", "math500": "math_verify", "jsonl": "exact"}
PROMPT_VERSIONS = {"gsm8k": "gsm8k-v2", "math500": "math500-v1", "jsonl": "jsonl-v1"}


@dataclass(frozen=True)
class EvalExample:
    sample_id: str
    sample_json: dict
    gold: str
    metadata: dict


def _rows(data: Path, split: str) -> Iterator[dict]:
    if data.is_dir():
        from datasets import DatasetDict, load_from_disk

        ds = load_from_disk(str(data))
        if isinstance(ds, DatasetDict):
            if split not in ds:
                raise ValueError(f"Missing split: {split}")
            ds = ds[split]
        yield from ds
    elif data.is_file() and data.suffix == ".jsonl":
        with data.open(encoding="utf8") as f:
            for i, line in enumerate(f, 1):
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{data}:{i}: {exc}") from exc
    else:
        raise ValueError(f"Expected a local JSONL file or saved dataset: {data}")


def _text(x: object) -> str:
    if not isinstance(x, str) or not x.strip():
        raise ValueError("Expected nonempty text")
    return x


def _messages(messages: list) -> list:
    if not isinstance(messages, list) or not messages:
        raise ValueError("Expected messages")
    for m in messages:
        if not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant"):
            raise ValueError("Expected system, user or assistant")
        if set(m) == {"role", "content"}:
            _text(m["content"])
        elif set(m) == {"role", "blocks"} and isinstance(m["blocks"], list) and m["blocks"]:
            for b in m["blocks"]:
                if not isinstance(b, dict) or b.get("type") != "text":
                    raise ValueError("Only text blocks are supported")
                _text(b.get("text"))
        else:
            raise ValueError("Expected text content or blocks")
    if messages[-1]["role"] != "user":
        raise ValueError("Last message must be user")
    return messages


def _example(row: dict, task: str, i: int) -> EvalExample:
    if not isinstance(row, dict):
        raise ValueError("Expected an object")
    gold = row["gold" if task == "jsonl" else "answer"]
    if type(gold) not in (str, int, float):
        raise ValueError("Invalid gold")
    gold = _text(str(gold))
    if task == "jsonl":
        if ("question" in row) == ("messages" in row):
            raise ValueError("Provide exactly one of question or messages")
        sample = {k: row[k] for k in ("system", "thinking_intent") if k in row}
        if "system" in sample:
            _text(sample["system"])
        if "tools" in row:
            raise ValueError("Tools are unsupported")
        messages = row["messages"] if "messages" in row else [{"role": "user", "content": row["question"]}]
        sample["messages"] = _messages(messages)
    else:
        if task == "gsm8k":
            if "####" not in gold or number(gold) is None:
                raise ValueError("Expected #### <number> in answer")
            gold = gold.rsplit("####", 1)[1].strip()
            prompt = (
                _text(row["question"])
                + '\nSolve step by step. On the last line, write your final numeric answer after "####", '
                'for example: "#### 42".'
            )
        elif task == "math500":
            prompt = _text(row["problem"]) + r" Solve step by step. Put the final answer in \boxed{}."
        else:
            raise ValueError(f"Unknown task: {task}")
        sample = {"messages": [{"role": "user", "content": prompt}]}
    sid = row.get("id", f"row-{i:06d}")
    if type(sid) not in (str, int):
        raise ValueError("Invalid sample_id")
    return EvalExample(_text(str(sid)), sample, gold, {"row": i})


def load_examples(data: Path, task: str, split: str = "test", limit: int | None = None) -> list[EvalExample]:
    return examples_from_rows(_rows(Path(data), split), task, source=str(data), limit=limit)


def examples_from_rows(
    rows: Iterable[dict], task: str, *, source: str = "<memory>", limit: int | None = None
) -> list[EvalExample]:
    if task not in DEFAULT_SCORERS:
        raise ValueError(f"Unknown task: {task}")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    examples = []
    seen = set()
    for i, row in enumerate(islice(rows, limit)):
        try:
            x = _example(row, task, i)
        except (KeyError, ValueError) as exc:
            raise ValueError(f"{source}:{i + 1}: {exc}") from exc
        if x.sample_id in seen:
            raise ValueError(f"{source}:{i + 1}: duplicate sample_id: {x.sample_id}")
        examples.append(x)
        seen.add(x.sample_id)
    if not examples:
        raise ValueError(f"Empty dataset: {source}")
    return examples
