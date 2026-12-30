"""Read-only document token counts before packing, shifting or padding."""

import argparse
import json
from collections import Counter
from pathlib import Path

from titaninfra.config import MessageMaskConfig, ResolutionPolicy, StreamConfig
from titaninfra.data.budget import DEFAULT_RECORD_WINDOW_BYTES
from titaninfra.data.grain_documents import process_window
from titaninfra.data.grain_records import read
from titaninfra.data.grain_sources import RawRow
from titaninfra.data.message_family import THINKING_2506, message_stream_options
from titaninfra.data.packer import MMDoc


def token_stats(
    src,
    tokenizer,
    *,
    family,
    seq_len,
    data_type="text",
    stream_id=None,
    split=None,
    batch_size=32,
    max_bytes=DEFAULT_RECORD_WINDOW_BYTES,
    image_budget_audit=None,
    **policy,
):
    """Use a native text processor or HF message tokenizer, as in GrainLoader."""
    if type(seq_len) is not int or seq_len <= 0:
        raise ValueError("expected positive --seq-len")
    records = read(src, stream_id=stream_id, split=split)
    config = StreamConfig(
        local=str(src),
        stream_id=records.stream_id,
        split=records.split,
        family=family,
        data_type=data_type,
        pack_strategy="full_sample" if data_type == "messages" else "hard_truncate",
        **policy,
    )
    if image_budget_audit is not None and config.image_budget is None:
        raise ValueError("image budget audit requires an explicit image budget")
    accepted = encoded = valid = longest = images = image_tokens = 0
    reasons = Counter()
    for batch in records.batches(batch_size, max_bytes=max_bytes):
        source_format = records.format if records._manifest is None else None
        rows = [RawRow(r.source_id, r.ordinal, r.payload, frozenset(r.payload), source_format) for r in batch]
        for outcome in process_window(
            rows,
            config,
            tokenizer,
            seq_len=seq_len,
            epoch=0,
            start_ordinal=rows[0].index,
            image_budget_audit=image_budget_audit,
        ):
            if outcome.reason:
                reasons[outcome.reason] += 1
                continue
            doc = outcome.document
            if isinstance(doc, MMDoc):
                pixels, grids = doc.images
                images += len(grids)
                # Mini uses one placeholder per validated patch (spatial merge 1).
                image_tokens += 0 if pixels is None else pixels.shape[0]
                doc = doc.tokens
            accepted += 1
            encoded += len(doc)
            valid += sum(token[1] != -100 for token in doc)
            longest = max(longest, len(doc))
    excluded = sum(reasons.values())
    return dict(
        stream_id=records.stream_id,
        count=len(records),
        accepted=accepted,
        excluded=excluded,
        pending=len(records) - accepted - excluded,
        reasons=dict(reasons),
        encoded_tokens=encoded,
        valid_labels=valid,
        max_length=longest,
        unit="document_before_shift",
        **(
            dict(images=images, image_tokens=image_tokens)
            if family == "inkling2_loop" and config.resolution_policy
            else {}
        ),
        **(
            dict(
                message_mask=config.message_mask.model_dump() if config.message_mask is not None else None,
                sft_mask_mode=config.sft_mask_mode,
                thinking_scale=config.thinking_scale,
            )
            if data_type == "messages"
            else {}
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src")
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument(
        "--family", required=True, choices=["qwen2_5", "qwen3", "kimi_vl", THINKING_2506, "inkling2_loop"]
    )
    parser.add_argument("--seq-len", required=True, type=int)
    parser.add_argument("--data-type", choices=["text", "messages"], default="text")
    parser.add_argument("--vision", action="store_true", help="use native Mini or Kimi-VL image messages")
    parser.add_argument("--image-budget", help="image budget JSON object, requires --vision")
    parser.add_argument("--image-budget-audit", type=Path, help="new JSONL of accepted image document decisions")
    parser.add_argument("--stream-id")
    parser.add_argument("--split")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-bytes", type=int, default=DEFAULT_RECORD_WINDOW_BYTES)
    parser.add_argument("--no-bos-eos", action="store_true")
    parser.add_argument("--sft-mask-mode", choices=["manual", "auto"])
    parser.add_argument("--thinking-scale", type=float)
    parser.add_argument("--trust-local-code", action="store_true", help="allow trusted local Kimi tokenizer Python")
    parser.add_argument(
        "--message-mask",
        help="MessageMaskConfig JSON object; omitted options use the stream defaults",
    )
    args = vars(parser.parse_args())
    root = args.pop("tokenizer").resolve()
    trust = args.pop("trust_local_code")
    no_markers = args.pop("no_bos_eos")
    if not root.is_dir() or args["seq_len"] <= 0:
        parser.error("expected local tokenizer directory and positive seq-len")
    messages = args["data_type"] == "messages"
    mini = args["family"] == "inkling2_loop"
    if args.pop("vision"):
        if not messages or args["family"] not in ("inkling2_loop", "kimi_vl", THINKING_2506):
            parser.error("--vision requires Mini or Kimi-VL with --data-type messages")
        args["resolution_policy"] = ResolutionPolicy(min_pixels=1) if mini else ResolutionPolicy()
        if not mini and args["sft_mask_mode"] is None:
            args["sft_mask_mode"] = "manual"
    raw_budget = args.pop("image_budget")
    audit_path = args.pop("image_budget_audit")
    if raw_budget is not None:
        if "resolution_policy" not in args:
            parser.error("--image-budget requires --vision")
        from titaninfra.config import ImageBudgetConfig, Inkling2ImageBudgetConfig

        try:
            cls = Inkling2ImageBudgetConfig if mini else ImageBudgetConfig
            args["image_budget"] = cls.model_validate_json(raw_budget)
        except ValueError as exc:
            parser.error(f"invalid --image-budget: {exc}")
    elif audit_path is not None:
        parser.error("--image-budget-audit requires --image-budget")
    raw_mask = args.pop("message_mask")
    if raw_mask is not None:
        if not messages:
            parser.error("--message-mask requires --data-type messages")
        if args["thinking_scale"] is not None or args["sft_mask_mode"] == "auto":
            parser.error("--message-mask conflicts with --thinking-scale and explicit auto")
        try:
            args["message_mask"] = MessageMaskConfig.model_validate_json(raw_mask)
        except ValueError as exc:
            parser.error(f"invalid --message-mask: {exc}")
    if messages:
        if no_markers:
            parser.error("--no-bos-eos applies only to text")
        if args["sft_mask_mode"] is None:
            del args["sft_mask_mode"]
        try:
            message_stream_options(args)
        except ValueError as exc:
            parser.error(str(exc))
    else:
        if args.pop("thinking_scale") is not None or args.pop("sft_mask_mode") is not None:
            parser.error("SFT options require messages")
        args["add_bos_eos"] = not no_markers
    if mini:
        from titaninfra.data.grain_processors import Processor
        from titaninfra.data.inkling2_tokenizer import MiniText, validate_mini_tokenizer

        for name in ("tokenizer.json", "tokenizer_config.json"):
            if not (root / name).is_file():
                parser.error(f"missing tokenizer asset {name}")
        try:
            processor = Processor(str(root), True, args["family"])()
            from titaninfra.recipes.action.assets import read_override

            validate_mini_tokenizer(processor, override=read_override(root, args["family"]))
            if not messages:
                processor = MiniText(str(root))
        except ValueError as exc:
            parser.error(str(exc))
    elif args["family"] in ("qwen2_5", "qwen3"):
        from titaninfra.data.grain_processors import Processor

        try:
            processor = Processor(str(root), messages, args["family"], add_bos_eos=not no_markers)()
        except ValueError as exc:
            parser.error(str(exc))
    else:
        if not trust:
            parser.error("Kimi requires --trust-local-code for audited local assets")
        if messages:
            from titaninfra.data.sft_utils import load_tokenizer

            processor = load_tokenizer(str(root), trust_remote_code=True, local_files_only=True)
        else:
            from titaninfra.data.auto_fallback_tokenizer import AutoFallbackTokenizer

            processor = AutoFallbackTokenizer(tokenizer_path=str(root))
            if not no_markers and (processor.bos_id is None or processor.eos_id is None):
                parser.error("requested missing BOS/EOS")
    if audit_path is None:
        report = token_stats(tokenizer=processor, **args)
    else:
        with audit_path.open("x", encoding="utf-8") as audit_file:

            def record_image_budget(row):
                audit_file.write(json.dumps(row, allow_nan=False) + "\n")

            report = token_stats(tokenizer=processor, image_budget_audit=record_image_budget, **args)
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
