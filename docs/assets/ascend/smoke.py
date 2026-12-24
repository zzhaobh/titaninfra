"""Prepare once, then launch two NPU ranks with the Grain data pipeline."""

import argparse
import json
import os
import random
from pathlib import Path


def prepare(root):
    from tokenizers import Tokenizer, models, pre_tokenizers

    data = root / "data.jsonl"
    if data.exists() or data.is_symlink():
        raise FileExistsError(data)
    assets = root / "assets"
    assets.mkdir()
    vocab = {"[UNK]": 0, "[BOS]": 1, "[EOS]": 2}
    vocab.update({f"t{i}": i for i in range(3, 2048)})
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(assets / "tokenizer.json"))
    special = dict(bos_token="[BOS]", eos_token="[EOS]", unk_token="[UNK]")
    (assets / "tokenizer_config.json").write_text(json.dumps(special))
    rng = random.Random(87)
    rows = ({"text": " ".join(f"t{rng.randrange(3, 2048)}" for _ in range(31))} for _ in range(64))
    with data.open("x", encoding="utf-8") as writer:
        for row in rows:
            writer.write(json.dumps(row) + "\n")


def recipe(root):
    from titaninfra.config import AdamWConfig, CosineSchedulerConfig, ModelConfig, StreamConfig, TrainConfig

    model = ModelConfig(
        name="kimi_k2_7/debugmodel",
        dp_shard=2,
        dp_replicate=1,
        dtype="bf16",
        param_dtype="fp32",
        attn_backend="flex",
        attn_mask_type="block_causal",
        ac_mode="none",
        compile=False,
    )
    config = TrainConfig(
        data_loading="streaming",
        grain_end_policy="cycle",
        use_torchtitan_npu=True,
        torchtitan_overrides=["torchtitan_npu.override.common.rope.workaround"],
        tokenizer_path=str(root / "assets"),
        dump_folder=str(root / "out"),
        task_name="kimi-smoke",
        steps=2,
        seq_len=64,
        local_batch_size=1,
        global_batch_size=2,
        optimizer=AdamWConfig(
            implementation="for-loop",
            state_dtype="fp32",
            lr=3e-4,
            beta1=0.9,
            beta2=0.95,
            eps=1e-8,
            weight_decay=0.1,
        ),
        max_grad_norm=1.0,
        scheduler=CosineSchedulerConfig(
            warmup_steps=1,
            min_lr_ratio=0.1,
        ),
        log_interval=1,
        ckpt_interval=2,
        async_checkpoint="disabled",
        seed=42,
        num_workers=0,
        freeze_params=["vision_encoder"],
    )
    stream = StreamConfig(
        local=str(root / "data.jsonl"),
        tokenizer_name=model.family,
        data_type="text",
        proportion=1.0,
        add_bos_eos=False,
    )
    return model, config, [stream]


def train(root):
    import torch_npu  # noqa: F401

    from titaninfra import Trainer

    model, config, streams = recipe(root)
    print(Trainer(model=model, train=config, streams=streams))


if __name__ == "__main__":
    run_dir = Path(os.environ["RUN_DIR"])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare(run_dir)
    else:
        train(run_dir)
