from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from pathlib import Path


def check_empty(path: Path, *protected: Path | None) -> None:
    path = path.resolve()
    for other in protected:
        if other and (path.is_relative_to(other.resolve()) or other.resolve().is_relative_to(path)):
            raise ValueError(f"Overlapping paths: {path}, {other}")
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise ValueError(f"Expected new or empty directory: {path}")


def aggregate(rows: list[dict]) -> tuple[dict, dict]:
    total = len(rows)
    stopped = sum(r["finish_reason"] == "stop" for r in rows)
    truncated = sum(r["truncated"] for r in rows)
    if not total or stopped + truncated != total:
        raise ValueError("Invalid completion counts")
    correct = sum(r["score"] for r in rows)
    failed = sum(not r["truncated"] and r["parse_error"] is not None for r in rows)
    counts = dict(total=total, correct=correct, stopped=stopped, truncated=truncated, unparseable=failed)
    metrics = dict(
        accuracy=correct / total,
        truncated_rate=truncated / total,
        unparseable_rate=failed / total,
        accuracy_on_stopped=correct / stopped if stopped else None,
        mean_completion_tokens=sum(r["completion_tokens"] for r in rows) / total,
    )
    return counts, metrics


def publish(path: Path, rows: list[dict], summary: dict) -> None:
    check_empty(path)
    path.mkdir(parents=True, exist_ok=True)
    partial = path / "samples.jsonl.partial"
    with partial.open("x", encoding="utf8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    partial.rename(path / "samples.jsonl")
    partial = path / "summary.json.partial"
    with partial.open("x", encoding="utf8") as f:
        json.dump(summary, f, ensure_ascii=False, allow_nan=False, indent=2)
    partial.rename(path / "summary.json")


def _signature(s: dict) -> dict:
    result = {"sampling": s["sampling"]}
    for section, keys in [
        ("task", ("name", "data_sha256", "prompt_token_ids_sha256", "scorer", "scorer_version", "prompt_version")),
        ("renderer", ("family", "renderer_version", "stop_token_ids")),
    ]:
        for key in keys:
            result[f"{section}.{key}"] = s[section][key]
    return result


def compare_summaries(paths: Sequence[Path], output_dir: Path) -> None:
    if len(paths) < 2:
        raise ValueError("Provide at least two summaries")
    table = comparison_table([json.loads(p.read_text(encoding="utf8")) for p in paths], labels=paths)
    save_comparison(table, output_dir)


def comparison_table(summaries: Sequence[dict], *, labels: Sequence[Path] | None = None) -> list[list[str]]:
    if len(summaries) < 2:
        raise ValueError("Provide at least two summaries")
    diff = []
    for i, s in enumerate(summaries):
        path = labels[i] if labels else f"item {i + 1}"
        if s.get("status") != "complete":
            raise ValueError(f"Incomplete summary: {path}")
        sig = _signature(s)
        if not i:
            base = sig
        diff.extend(f"{path}: {k} ({base[k]} vs {v})" for k, v in sig.items() if base[k] != v)
    if diff:
        raise ValueError("Incompatible summaries: " + "; ".join(diff))
    summaries = sorted(summaries, key=lambda s: (s["checkpoint"]["step"] is None, s["checkpoint"]["step"]))
    table = [
        [
            "Step",
            "Total",
            "Accuracy",
            "Delta (pp)",
            "Truncated Rate",
            "Unparseable",
            "Mean Completion Tokens",
            "Tokens/s",
        ]
    ]
    prev = None
    for s in summaries:
        m = s["metrics"]
        acc = m["accuracy"]
        step = s["checkpoint"]["step"]
        table.append(
            [
                str(step) if step is not None else "",
                str(s["counts"]["total"]),
                f"{acc:.2%}",
                "" if prev is None else f"{(acc - prev) * 100:+.2f}",
                f"{m['truncated_rate']:.2%}",
                str(s["counts"]["unparseable"]),
                f"{m['mean_completion_tokens']:.2f}",
                f"{s['timing']['completion_tokens_per_second']:.2f}",
            ]
        )
        prev = acc
    return table


def comparison_markdown(table: list[list[str]]) -> str:
    rows = [table[0], ["---"] * len(table[0]), *table[1:]]
    return "".join("| " + " | ".join(row) + " |\n" for row in rows)


def save_comparison(table: list[list[str]], output_dir: Path) -> None:
    check_empty(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "comparison.csv").open("x", encoding="utf8", newline="") as f:
        csv.writer(f).writerows(table)
    with (output_dir / "comparison.md").open("x", encoding="utf8") as f:
        f.write(comparison_markdown(table))
