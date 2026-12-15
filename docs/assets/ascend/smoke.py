"""Run from the TitanInfra checkout. Prepare once before launching both ranks."""
import json
import os
import random
import sys
from pathlib import Path


def prepare(root):
    from streaming import MDSWriter
    from tokenizers import Tokenizer, models, pre_tokenizers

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
    with MDSWriter(out=str(root / "data"), columns={"text": "str"}) as writer:
        for _ in range(64):
            text = " ".join(f"t{rng.randrange(3, 2048)}" for _ in range(31))
            writer.write({"text": text})


def train(root):
    import torch  # noqa: F401
    import torch_npu  # noqa: F401

    from titaninfra import ModelConfig, StreamConfig, TrainConfig, Trainer

    model = ModelConfig(
        name="kimi_k2_7/debugmodel", dtype="bf16", param_dtype="fp32",
        attn_backend="flex", attn_mask_type="block_causal", ac_mode="none", compile=False,
    )
    config = TrainConfig(
        use_torchtitan_npu=True,
        torchtitan_overrides=["torchtitan_npu.override.common.rope.workaround"],
        tokenizer_path=str(root / "assets"), dump_folder=str(root / "out"),
        task_name="kimi-smoke", steps=2, seq_len=64, local_batch_size=1, global_batch_size=-1,
        optimizer_name="AdamW", optimizer_implementation="for-loop", optimizer_state_dtype="fp32",
        lr=3e-4, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.1, max_grad_norm=1.0,
        warmup_steps=1, min_lr_ratio=0.1, lr_decay_type="cosine",
        log_interval=1, ckpt_interval=2, async_checkpoint="disabled", seed=42,
        num_workers=0, persistent_workers=False, prefetch_factor=None, pin_memory=False,
        freeze_params=["vision_encoder"],
    )
    stream = StreamConfig(
        local=str(root / "data"), tokenizer_name="qwen3", data_type="text",
        proportion=1.0, add_bos_eos=False,
    )
    print(Trainer(model=model, train=config, streams=[stream]))


if __name__ == "__main__":
    run_dir = Path(os.environ["RUN_DIR"])
    if sys.argv[1:] == ["--prepare"]:
        prepare(run_dir)
    else:
        train(run_dir)
