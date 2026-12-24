"""Run four exact-budget Qwen3 updates on nine complete AIME conversations."""

import argparse
import hashlib
import json
from pathlib import Path


def prepare(data: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    source = Path(__file__).resolve().parents[1] / "tests/fixtures/datasets/aime/sft/train/aime.jsonl"
    raw = source.read_bytes()
    source_id = hashlib.sha256(raw).hexdigest()
    records = [json.loads(line) for line in raw.splitlines() if line.strip()]
    # These fixture rows form two ordered prefixes of 2,688 shifted inputs each.
    indices = (18, 45, 60, 82, 14, 38, 85, 67, 95)
    rows = []
    for index in indices:
        row = records[index].copy()
        row.setdefault("id", f"{source_id}:{index}")
        row["messages"] = json.dumps(row["messages"], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        rows.append(row)

    split = data / "train"
    split.mkdir(parents=True, exist_ok=False)
    target = split / "records.parquet"
    with target.open("xb") as output:
        pq.write_table(pa.Table.from_pylist(rows), output, row_group_size=3, compression="zstd")
    if pq.ParquetFile(target).read().to_pylist() != rows:
        raise ValueError(f"AIME readback mismatch: {target}")
    print(f"Wrote {len(rows)} raw conversations to {target}")


def train(data: Path, tokenizer: Path, output: Path) -> None:
    from titaninfra import Trainer
    from titaninfra.config import AdamWConfig, CosineSchedulerConfig, ModelConfig, StreamConfig, TrainConfig

    model = ModelConfig(
        name="qwen3/0.6B",
        dtype="bf16",
        param_dtype="fp32",
        ac_mode="none",
        compile=False,
        attn_backend="flex",
        attn_mask_type="block_causal",
    )
    stream = StreamConfig(
        local=str(data.resolve()),
        split="train",
        stream_id="aime_variable",
        data_type="messages",
        pack_strategy="full_sample",
        repeat=2.0,
    )
    config = TrainConfig(
        data_loading="streaming",
        grain_end_policy="strict",
        tokenizer_path=str(tokenizer.resolve()),
        dump_folder=str(output.resolve()),
        seq_len=896,
        local_batch_size=1,
        global_batch_size=3,
        shuffle=False,
        num_workers=0,
        seed=9176,
        optimizer=AdamWConfig(
            state_dtype="fp32",
            lr=1e-4,
            beta1=0.9,
            beta2=0.95,
            eps=1e-8,
            weight_decay=0.01,
        ),
        max_grad_norm=1.0,
        scheduler=CosineSchedulerConfig(
            warmup_steps=1,
            min_lr_ratio=0.1,
        ),
        log_interval=2,
        ckpt_interval=4,
    )
    result = Trainer(model, config, [stream])
    print(result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    convert = commands.add_parser("prepare", help="Write a new train split from the repository AIME fixture")
    convert.add_argument("data", type=Path)
    run = commands.add_parser("train", help="Train with torchrun and a local Qwen3 tokenizer")
    run.add_argument("data", type=Path)
    run.add_argument("--tokenizer", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.data)
    else:
        train(args.data, args.tokenizer, args.output)


if __name__ == "__main__":
    main()
