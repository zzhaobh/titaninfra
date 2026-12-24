"""Normalize one supported local SFT source into a new Grain RecordV1 bundle."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.data.format_examples.alpaca_converter import convert_alpaca
from scripts.data.format_examples.freetext_converter import _SPEAKER_RE, convert_freetext
from scripts.data.format_examples.openai_thinking_converter import _THINK_RE, convert_openai_thinking
from scripts.data.format_examples.qa_converter import convert_qa, convert_qa_with_system
from scripts.data.format_examples.sharegpt_converter import ROLE_MAP, convert_sharegpt, convert_sharegpt_alt
from scripts.data.normalized_records import prepare_records
from titaninfra.config import MessageMaskConfig
from titaninfra.config.message_mask import block_multiplier

ADAPTERS = {
    "alpaca": convert_alpaca,
    "qa": convert_qa,
    "qa-system": convert_qa_with_system,
    "sharegpt": convert_sharegpt,
    "sharegpt-alt": convert_sharegpt_alt,
    "freetext": convert_freetext,
    "openai-thinking": convert_openai_thinking,
}


def _turns(row: dict, kind: str) -> list[dict]:
    openai = kind == "openai-thinking"
    turns = row.get("messages" if openai else "conversations")
    if not isinstance(turns, list):
        raise ValueError("expected a conversation list")
    for i, turn in enumerate(turns):
        if not isinstance(turn, dict):
            raise ValueError(f"turn {i}: expected object")
        clean = {k: v for k, v in turn.items() if v is not None and k != "weight"}
        if not openai and set(clean) == {"from", "value"}:
            role, content = clean["from"], clean["value"]
        elif kind != "sharegpt" and set(clean) == {"role", "content"}:
            role, content = clean["role"], clean["content"]
        else:
            raise ValueError(f"turn {i}: unsupported or ambiguous fields")
        if not isinstance(role, str) or (role if openai else ROLE_MAP.get(role, role)) not in (
            "system",
            "user",
            "assistant",
        ):
            raise ValueError(f"turn {i}: unknown role")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"turn {i}: invalid content")
        if turn.get("weight") is not None:
            block_multiplier("message", turn["weight"])
        if openai and role == "assistant" and ("<think>" in content or "</think>" in content):
            match = _THINK_RE.match(content.lstrip())
            if (
                not match
                or content.count("<think>") != 1
                or content.count("</think>") != 1
                or not content.lstrip()[match.end() :].strip()
            ):
                raise ValueError(f"turn {i}: expected one leading think section and answer")
    return turns


def _normalize(row: dict, kind: str, counts: Counter) -> dict | tuple:
    if kind == "openai-thinking":
        if "source_messages" in row:
            raise ValueError("source_messages conflict")
    elif "messages" in row:
        raise ValueError("messages conflict")
    if "weight" in row:
        raise ValueError("unsupported top-level weight")
    loss = row.get("loss_config")
    if loss is not None:
        if not isinstance(loss, dict) or set(loss) - {"type_overrides"}:
            raise ValueError("unsupported loss_config")
        try:
            MessageMaskConfig(type_overrides=loss.get("type_overrides", {}))
        except ValueError:
            raise ValueError("invalid loss_config.type_overrides") from None
    turns = None
    if kind in ("openai-thinking", "sharegpt", "sharegpt-alt"):
        turns = _turns(row, kind)
    elif kind == "freetext":
        text = row.get("content")
        if not isinstance(text, str):
            raise ValueError("expected string content")
        matches = list(_SPEAKER_RE.finditer(text))
        if matches and text[: matches[0].start()].strip():
            raise ValueError("unattributed dialogue prefix")
        for i, m in enumerate(matches):
            if not text[m.end() : matches[i + 1].start() if i + 1 < len(matches) else None].strip():
                raise ValueError(f"turn {i}: empty text")
    else:
        keys = (
            ("instruction", "prompt", "input", "output")
            if kind == "alpaca"
            else ("question", "input", "prompt", "instruction", "answer", "response", "output", "solution")
        )
        if kind == "qa-system":
            keys += ("system", "context", "system_prompt")
        if any(k in row and not isinstance(row[k], str) for k in keys):
            raise ValueError("expected string fields")
    converted = ADAPTERS[kind](row)
    messages = converted.get("messages", [])
    if not messages:
        return None, "incomplete_dialogue"
    if not {"user", "assistant"} <= {m["role"] for m in messages}:
        return None, "missing_role"
    if turns is not None:
        if len(turns) != len(messages):
            raise ValueError("turn count changed")
        for old, new in zip(turns, messages, strict=True):
            if old.get("weight") is not None:
                new["weight"] = old["weight"]
    if kind == "openai-thinking":
        converted["source_messages"] = row["messages"]
        if loss is not None and "loss_config" in converted:
            converted["loss_config"] = {
                "type_overrides": converted["loss_config"]["type_overrides"] | loss.get("type_overrides", {})
            }
    counts["messages"] += len(messages)
    return row | converted


def prepare(src: Path, dst: Path, kind: str, stream_id: str = "messages") -> dict:
    if kind not in ADAPTERS:
        raise ValueError("unsupported SFT format")
    reasons = Counter()

    def normalize(row, counts):
        result = _normalize(row, kind, counts)
        if isinstance(result, tuple):
            reasons[result[1]] += 1
        return result

    report = prepare_records(src, dst, stream_id, f"sft/{kind}-v1", normalize, indexed=True)
    return dict(report, reasons=dict(reasons))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--format", choices=ADAPTERS, required=True)
    parser.add_argument("--stream-id", default="messages")
    args = parser.parse_args()
    try:
        print(json.dumps(prepare(args.input, args.output, args.format, args.stream_id)))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
