"""Normalize raw FSB v1 think JSONL into a new local Grain RecordV1 bundle."""

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.data.fsb_normalize import _FOREIGN_SPECIAL_TOKENS, THINK_PATTERN, _convert_row
from scripts.data.normalized_records import prepare_records


def normalize(record, counts):
    messages = record.get("messages") if isinstance(record, dict) else None
    if not isinstance(messages, list) or not messages:
        raise ValueError("expected nonempty messages")
    cleaned = 0
    for i, msg in enumerate(messages):
        if not isinstance(msg, dict) or set(msg) != {"role", "content"} or not isinstance(msg["content"], str):
            raise ValueError(f"messages[{i}] expected raw role and string content only")
        role, content = msg["role"], msg["content"]
        if role not in ("system", "user", "assistant"):
            raise ValueError(f"messages[{i}] unsupported role")
        if role == "assistant" and ("<think>" in content or "</think>" in content):
            match = THINK_PATTERN.match(content.lstrip())
            if not match or content.count("<think>") != 1 or content.count("</think>") != 1:
                raise ValueError(f"messages[{i}] expected one leading think section")
        cleaned += len(_FOREIGN_SPECIAL_TOKENS.findall(content))
    if messages[-1]["role"] != "assistant" or not any(m["role"] == "user" for m in messages):
        raise ValueError("expected user prompt and final assistant answer")
    converted = _convert_row(messages)
    if not converted or len(converted["messages"]) != len(messages):
        raise ValueError("empty message after normalization")
    for i, msg in enumerate(converted["messages"]):
        blocks = msg.get("blocks", [msg])
        if any(not b.get("text", b.get("content", "")).strip() for b in blocks) or (
            msg["role"] == "assistant" and blocks[-1]["type"] != "text"
        ):
            raise ValueError(f"messages[{i}] missing text after normalization")
        counts["thinking_blocks"] += blocks[0].get("type") == "thinking"
    counts["cleaned_rows"] += bool(cleaned)
    counts["foreign_tokens"] += cleaned
    counts["messages"] += len(messages)
    return record | converted


def prepare(src, dst, stream_id):
    return prepare_records(src, dst, stream_id, "fsb-v1-think/normalize-v1", normalize)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stream-id", default="fsb")
    args = parser.parse_args()
    try:
        print(json.dumps(prepare(args.input, args.output, args.stream_id)))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
