"""Prepare held-out MATH-500 evaluation conversations as a new Grain bundle."""

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MATH500_RAW = REPO_ROOT / "tests/fixtures/datasets/math500.jsonl"
if __package__ in (None, ""):
    sys.path.insert(0, str(REPO_ROOT))


def raw_to_hf_record(raw: dict) -> dict:
    """Convert one MATH-500 record to HF content messages."""
    return {
        "messages": [
            {"role": "user", "content": raw["problem"]},
            {"role": "assistant", "content": raw["solution"]},
        ],
    }


def raw_to_titaninfra_record(raw: dict) -> dict:
    """Convert one MATH-500 record to TitanInfra rich blocks."""
    return {
        "messages": [
            {"role": "user", "blocks": [{"type": "text", "text": raw["problem"]}]},
            {"role": "assistant", "blocks": [{"type": "text", "text": raw["solution"]}]},
        ],
    }


def prepare(src, dst, stream_id="math500", *, hf=False):
    from scripts.data.normalized_records import prepare_records

    convert = raw_to_hf_record if hf else raw_to_titaninfra_record

    def normalize(raw, counts):
        if "messages" in raw:
            raise ValueError("existing messages would be overwritten")
        for key in ("problem", "solution"):
            if not isinstance(raw.get(key), str) or not raw[key].strip():
                raise ValueError(f"expected nonempty string {key}")
        counts["messages"] += 2
        return raw | convert(raw)

    mode = "hf" if hf else "blocks"
    return prepare_records(src, dst, stream_id, f"math500/{mode}-v1", normalize)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=MATH500_RAW)
    parser.add_argument("--output", type=Path, required=True, help="new .jsonl, .parquet or .lance bundle directory")
    parser.add_argument("--stream-id", default="math500")
    parser.add_argument("--hf", action="store_true", help="use HF content strings instead of text blocks")
    args = parser.parse_args()
    try:
        print(json.dumps(prepare(args.input, args.output, args.stream_id, hf=args.hf)))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
