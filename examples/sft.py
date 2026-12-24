"""Grain SFT: three passes over local conversations using the Qwen3 chat template."""

import argparse
from pathlib import Path

from titaninfra import Trainer
from titaninfra.config import AdamWConfig, CosineSchedulerConfig, ModelConfig, PackStrategy, StreamConfig, TrainConfig


def build_config(
    data: str = "/data/sft.jsonl", *, model_dir: str = "/models/Qwen3-8B", output: str = "/outputs/sft-qwen3-8b"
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
        grain_end_policy="strict",
        tokenizer_path=model_dir,
        local_batch_size=1,
        global_batch_size=-1,
        seq_len=8_192,
        optimizer=AdamWConfig(
            lr=1e-5,
            beta1=0.9,
            beta2=0.95,
            eps=1e-8,
            weight_decay=0.1,
            state_dtype="fp32",
        ),
        scheduler=CosineSchedulerConfig(
            warmup_steps=200,
            min_lr_ratio=0.1,
        ),
        max_grad_norm=1.0,
        ckpt_interval=500,
        keep_latest_k=3,
        dump_folder=output,
        task_name="sft-qwen3-8b",
        log_interval=10,
        seed=42,
    )
    streams = [
        StreamConfig(
            stream_id=None if (Path(data) / "manifest.json").is_file() else "instruction-messages",
            local=str(data),
            data_type="messages",
            repeat=3.0,
            pack_strategy=PackStrategy.FULL_SAMPLE,
        )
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
    parser.add_argument("--data", help="Local messages file or complete RecordV1 bundle")
    parser.add_argument("--model-dir", help="Local Qwen3-8B weights and tokenizer")
    parser.add_argument("--output", help="Training output directory")
    main(**vars(parser.parse_args()))
