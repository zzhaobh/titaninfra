"""Prepare an UltraData math dialogue RecordV1 bundle.

Example: python scripts/ultradata/convert_math.py --input math.parquet
--output dialogue.lance --stream-id math-dialogue
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

# Detect one to four words followed by a colon and whitespace. Restrict
# whitespace to non-newline characters so matches cannot cross paragraphs.
_SPEAKER_RE = re.compile(
    r"(?:^|\n\n)"
    r"([A-Z][\w]*(?:[^\S\n]+[\w]+){0,3})"
    r":\s",
)


def _parse_turns(content: str) -> list[tuple[str, str]]:
    """Split Speaker-prefixed content into (speaker, text) turns."""
    matches = list(_SPEAKER_RE.finditer(content))
    if not matches:
        return []

    turns: list[tuple[str, str]] = []
    for i, m in enumerate(matches):
        speaker = m.group(1).strip()
        text_start = m.end()
        text_end = matches[i + 1].start() if i + 1 < len(matches) else len(content)
        text = content[text_start:text_end].strip()
        if text:
            turns.append((speaker, text))
    return turns


def _map_roles(turns: list[tuple[str, str]]) -> list[dict]:
    """Map alternating unique speakers to user/assistant and merge runs."""
    if not turns:
        return []

    role_map: dict[str, str] = {}
    roles_cycle = ["user", "assistant"]
    role_idx = 0
    for speaker, _ in turns:
        if speaker not in role_map:
            role_map[speaker] = roles_cycle[role_idx % 2]
            role_idx += 1

    messages: list[dict] = []
    for speaker, text in turns:
        role = role_map[speaker]
        if messages and messages[-1]["role"] == role:
            messages[-1]["blocks"][0]["text"] += "\n\n" + text
        else:
            messages.append(
                {
                    "role": role,
                    "blocks": [{"type": "text", "text": text}],
                }
            )
    return messages


def parse_math_dialogue(record: dict) -> dict:
    """Convert one math dialogue record, or return {} for fewer than two turns.

    The function is module-level and picklable for multiprocessing converters.
    """
    content = record.get("content", "")
    if not content:
        return {}

    content = re.sub(r"\*\*([^*]+)\*\*", r"\1", content)

    turns = _parse_turns(content)
    if len(turns) < 2:
        return {}

    messages = _map_roles(turns)
    if len(messages) < 2:
        return {}

    return {"messages": messages}


def prepare(src: Path, dst: Path, stream_id: str = "math-dialogue") -> dict:
    """Normalize in source order, reporting each excluded physical record."""
    from scripts.data.normalized_records import prepare_records

    reasons = Counter()

    def normalize(row, counts):
        if "messages" in row:
            raise ValueError("existing messages field")
        content = row.get("content")
        if not isinstance(content, str):
            raise ValueError("expected string content")
        result = parse_math_dialogue(row)
        if not result:
            reason = "empty_content" if not content.strip() else "insufficient_dialogue"
            reasons[reason] += 1
            return None, reason
        counts["messages"] += len(result["messages"])
        return row | result

    report = prepare_records(src, dst, stream_id, "ultradata/math-dialogue-v1", normalize, indexed=True)
    return dict(report, reasons=dict(reasons))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Replace positional paths with --input and --output. Output is a new bundle directory.",
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stream-id", default="math-dialogue")
    args = parser.parse_args()
    if __package__ in (None, ""):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    try:
        print(json.dumps(prepare(args.input, args.output, args.stream_id)))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
