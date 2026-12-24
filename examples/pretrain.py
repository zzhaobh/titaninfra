"""Qwen3-8B Grain pretraining: mix raw JSONL/Parquet text or RecordV1 bundles.

Supply unmarked text and a local fast tokenizer with a valid EOS. Each document
gets one EOS and, if defined, one BOS. Long-document cuts add no markers.
"""

import argparse
from pathlib import Path

from titaninfra import Trainer
from titaninfra.config import AdamWConfig, CosineSchedulerConfig, ModelConfig, PackStrategy, StreamConfig, TrainConfig


def build_config(
    data_a: str = "/data/general.jsonl",
    data_b: str = "/data/code.parquet",
    *,
    model_dir: str = "/models/Qwen3-8B",
    output: str = "/outputs/pretrain-qwen3-8b",
) -> tuple[ModelConfig, TrainConfig, list[StreamConfig]]:
    """Leave RecordV1 bundle identity to Trainer."""
    model = ModelConfig(
        name="qwen3/8B",
        dp_shard=-1,
        dp_replicate=1,
        tp=1,
        pp=1,
        cp=1,
        ep=1,
        dtype="bf16",
        param_dtype="fp32",
        attn_backend="flex",
        attn_mask_type="block_causal",
        ac_mode="selective",
        compile=False,
    )
    train = TrainConfig(
        data_loading="streaming",
        tokenizer_path=model_dir,
        local_batch_size=1,
        global_batch_size=-1,
        seq_len=16_384,
        steps=100_000,
        optimizer=AdamWConfig(
            lr=3e-4,
            beta1=0.9,
            beta2=0.95,
            eps=1e-8,
            weight_decay=0.1,
            state_dtype="fp32",
        ),
        scheduler=CosineSchedulerConfig(
            warmup_steps=2_000,
            min_lr_ratio=0.1,
        ),
        max_grad_norm=1.0,
        ckpt_interval=1_000,
        keep_latest_k=3,
        dump_folder=output,
        task_name="pretrain-qwen3-8b",
        log_interval=10,
        seed=42,
    )
    streams = [
        StreamConfig(
            stream_id=None if (Path(data) / "manifest.json").is_file() else raw_id,
            local=str(data),
            data_type="text",
            proportion=proportion,
            pack_strategy=PackStrategy.HARD_TRUNCATE,
            add_bos_eos=True,
        )
        for data, raw_id, proportion in ((data_a, "general-text", 0.7), (data_b, "code-text", 0.3))
    ]
    return model, train, streams


def main(**paths: str) -> None:
    model, train, streams = build_config(**paths)
    result = Trainer(
        model=model,
        train=train,
        streams=streams,
        hf_ckpt_path=train.tokenizer_path,
    )
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, argument_default=argparse.SUPPRESS)
    parser.add_argument("--data-a", help="General text file or complete RecordV1 bundle (70%% of packed rows)")
    parser.add_argument("--data-b", help="Code text file or complete RecordV1 bundle (30%% of packed rows)")
    parser.add_argument("--model-dir", help="Local Qwen3-8B weights and tokenizer")
    parser.add_argument("--output", help="Training output directory")
    main(**vars(parser.parse_args()))
