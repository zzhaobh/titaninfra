"""Preview, write, convert, compare and prepare local Grain datasets."""

import argparse
import json
import sys
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from titaninfra.data import grain_bundle, grain_records
from titaninfra.data.grain_sources import MAX_WINDOW, _local_path


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", allow_abbrev=False, help="prepare local model inputs without training")
    prepare.add_argument("src", help="local source or RecordV1 bundle matching a recipe stream")
    prepare.add_argument("--recipe", required=True, help="local training JSON with train and streams")
    prepare.add_argument("--stream-id", help="select one stream when more than one uses this source")
    prepare.add_argument("--prepack", action="store_true", help="also prepare fixed, unshuffled text SFT rows")
    for name in ("read", "write", "convert", "inspect"):
        cmd = commands.add_parser(name, allow_abbrev=False)
        cmd.add_argument("src")
        cmd.add_argument("--src-format", "--format", choices=grain_bundle.FORMATS)
        cmd.add_argument("--split")
        cmd.add_argument("--media-root")
        cmd.add_argument("--stream-id")
        cmd.add_argument("--name", help="dataset label")
        cmd.add_argument("--tokenization", help="tokenizer name (label only)")
        cmd.add_argument(
            "--max-bytes",
            type=int,
            default=grain_records._DEFAULT_BYTES,
            help="raw read cap per record window (positive; the Grain training pipe budget is separate)",
        )
        if name == "read":
            cmd.add_argument("--preview-chars", type=int, help="limit each text value to N characters and redact media")
            cmd.add_argument("--start", type=int, default=0, help="zero-based ordinal")
            cmd.add_argument("--count", type=int, default=3, help=f"preview 1 to {MAX_WINDOW} records (default 3)")
        else:
            cmd.add_argument("--batch-size", type=int, default=32)
        if name in ("write", "convert"):
            cmd.add_argument("dst", help="new bundle directory")
            cmd.add_argument("--dst-format", choices=grain_bundle.FORMATS)
        if name == "convert":
            cmd.add_argument(
                "--check-messages", action="store_true", help="validate SFT message structure before lossless export"
            )
        if name == "inspect":
            cmd.add_argument(
                "--stats", action="store_true", help="count raw text, conversations, roles and image occurrences"
            )
            cmd.add_argument("--baseline")
            cmd.add_argument("--baseline-format", choices=grain_bundle.FORMATS)
            cmd.add_argument("--baseline-split")
            cmd.add_argument("--baseline-media-root")
            cmd.add_argument("--baseline-stream-id")
    return parser


def _prepare(args):
    from titaninfra.config import ModelConfig, StreamConfig, TrainConfig
    from titaninfra.data.grain_jsonl import decode
    from titaninfra.data.grain_processors import bind_bundle
    from titaninfra.planning.inputs import resolve_grain_training

    path = _local_path(args.recipe)
    recipe = decode(path.read_bytes(), path, 1, 0)
    if "sha256" in recipe:
        # Ordinary RunOutput fingerprints the original JSON before binding defaults.
        expected = recipe.pop("sha256")
        if sha256(json.dumps(recipe, sort_keys=True, allow_nan=False).encode()).hexdigest() != expected:
            raise ValueError("recipe sha256 mismatch")
    if recipe.keys() - {"model", "train", "streams", "hf_ckpt_path", "task_name"}:
        raise ValueError("unexpected recipe fields, expected an ordinary training recipe")
    if "train" not in recipe or not isinstance(recipe.get("streams"), list) or not recipe["streams"]:
        raise ValueError("--recipe requires train and a nonempty streams list")
    model = ModelConfig.model_validate(recipe["model"]) if "model" in recipe else None
    train = TrainConfig.model_validate(recipe["train"])
    if not train.uses_grain:
        raise ValueError("prepare requires a Grain training recipe")
    assets = train.tokenizer_path or recipe.get("hf_ckpt_path")
    if not isinstance(assets, str) or not assets.strip() or not Path(assets).is_dir():
        raise ValueError("prepare requires a local train.tokenizer_path or hf_ckpt_path directory")
    if not train.tokenizer_path:
        train = train.model_copy(update={"tokenizer_path": assets})

    streams = [StreamConfig.model_validate(item) for item in recipe["streams"]]
    train = resolve_grain_training(train, streams)
    src = _local_path(args.src).resolve(strict=True)
    matches = [s for s in streams if s.remote is None and Path(s.local).resolve() == src]
    if args.stream_id is not None:
        matches = [s for s in matches if bind_bundle(s).resolve_stream_id() == args.stream_id]
    if len(matches) != 1:
        raise ValueError("SRC must match exactly one local recipe stream. Check local and --stream-id.")

    from titaninfra.data.grain_prepare import prepare_stream

    return prepare_stream(matches[0], train, model=model, prepack=args.prepack)


def _summary(result):
    obj = asdict(result)
    if obj.get("stats") is None:
        obj.pop("stats", None)
    for key in ("name", "tokenization"):
        if obj[key] is None:
            del obj[key]
    for key in ("content_digest", "physical_digest"):
        obj.pop(key, None)
    return obj


def _check_messages(rows, limits):
    from titaninfra.data.grain_documents import _messages
    from titaninfra.data.native_documents import DocumentRejected

    for batch in rows.batches(**limits):
        for row in batch:
            try:
                # Validate the Qwen3-compatible list syntax without dispatching on the tokenizer label.
                sample = _messages(row.payload, "messages", family="qwen3")
                if not sample["messages"]:
                    raise DocumentRejected("empty messages")
            except DocumentRejected as exc:
                raise ValueError(f"{row.stream_id} ordinal {row.ordinal}: {exc}") from exc


_MEDIA = {"media", "media_bytes", "images", "image", "image_url", "image_base64", "base64", "data", "video", "audio"}


def _preview(value, limit: int, key: str = "", media: bool = False):
    if isinstance(value, bytes):
        return {"redacted": True, "bytes": len(value)}
    media = media or key.lower() in _MEDIA
    if isinstance(value, dict):
        return {k: _preview(v, limit, k, media) for k, v in value.items()}
    if isinstance(value, list):
        return [_preview(item, limit, media=media) for item in value]
    if not isinstance(value, str):
        return value
    if media or "data:image/" in value.lower():
        return {"redacted": True, "length": len(value)}
    if key in ("messages", "source_messages"):
        try:
            messages = json.loads(value, object_pairs_hook=grain_bundle._unique)
        except (ValueError, RecursionError):
            messages = None
        if not isinstance(messages, list):
            return {"redacted": True, "length": len(value), "invalid_messages": True}
        return _preview(messages, limit)
    if len(value) <= limit or (key in ("role", "type") and len(value) <= 32):
        return value
    return {"preview": value[:limit], "length": len(value), "truncated": True}


def _run(args):
    if args.command == "prepare":
        return _prepare(args), 0
    source = dict(split=args.split, stream_id=args.stream_id, media_root=args.media_root)
    tokenization = None if args.tokenization is None else {"name": args.tokenization}
    source.update(grain_bundle.labels(args.name, tokenization))
    # The CLI reads records without a training pipe budget; Records.take
    # requires a strict positive raw byte cap, so zero is not an auto value.
    if args.max_bytes <= 0:
        raise ValueError("expected positive --max-bytes")
    if args.command == "read":
        if args.start < 0 or not 1 <= args.count <= MAX_WINDOW:
            raise ValueError(f"expected nonnegative --start and --count in [1, {MAX_WINDOW}]")
        rows = grain_records.read(args.src, args.src_format, **source)
        window = range(args.start, min(len(rows), args.start + args.count))
        preview = []
        for row in rows.take(window, max_bytes=args.max_bytes):
            item = asdict(row)
            item.update(grain_bundle.labels(rows.name, rows.tokenization))
            if args.preview_chars is None:
                item["payload"] = grain_bundle._map(row.payload)
            else:
                item["digest"] = row.digest
                item["payload"] = _preview(row.payload, args.preview_chars)
            preview.append(item)
        return preview, 0

    limits = dict(batch_size=args.batch_size, max_bytes=args.max_bytes)
    if args.command == "convert" and not args.check_messages:
        manifest = grain_records.convert(args.src, args.dst, args.src_format, args.dst_format, **source, **limits)
        return _summary(manifest), 0
    rows = grain_records.read(args.src, args.src_format, **source)
    if args.command == "convert":
        _check_messages(rows, limits)
    if args.command in ("write", "convert"):
        return _summary(grain_records.write(rows, args.dst, args.dst_format, **limits)), 0

    baseline = None
    if args.baseline is not None:
        baseline = grain_records.read(
            args.baseline,
            args.baseline_format,
            split=args.baseline_split,
            stream_id=args.baseline_stream_id,
            media_root=args.baseline_media_root,
        )
    elif any(
        v is not None
        for v in (args.baseline_format, args.baseline_split, args.baseline_stream_id, args.baseline_media_root)
    ):
        raise ValueError("baseline options require --baseline")
    report = grain_records.inspect(rows, baseline=baseline, stats=args.stats, **limits)
    return _summary(report), int(report.same_identity is False or report.same_content is False)


def main() -> int:
    parser = _parser()
    args = parser.parse_args()
    if getattr(args, "preview_chars", None) is not None and args.preview_chars <= 0:
        parser.error("--preview-chars must be positive")
    try:
        result, code = _run(args)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, default=str))
        return code
    except Exception as exc:
        detail = (
            "preview failed; check source, range and byte budget" if getattr(args, "preview_chars", None) else str(exc)
        )
        print(f"{args.command}: {type(exc).__name__}: {detail}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
