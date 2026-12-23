"""Teach assistant replies while preserving whole text or image conversations."""

from recipes.inkling2_mini.grain_config import DEFAULT_WIDTH, build_grain


def build_sft(
    *,
    mode,
    hf,
    data,
    output,
    ep,
    trim,
    resume_step,
    check,
    steps=15,
    dp_shard=None,
    global_batch_size=-1,
    seq_len=DEFAULT_WIDTH,
):
    if mode not in ("sft", "vision-sft"):
        raise ValueError("Expected sft or vision-sft")
    return build_grain(
        mode=mode,
        hf=hf,
        data=data,
        output=output,
        ep=ep,
        dp_shard=dp_shard,
        global_batch_size=global_batch_size,
        seq_len=seq_len,
        # Trim only the unused tail of a wave. Never truncate an assistant target.
        trim=trim,
        resume_step=resume_step,
        check=check,
        schedule=dict(
            steps=steps,
            optimizer_name="AdamW",
            lr=5e-6,
            warmup_steps=3,
            lr_decay_type="cosine",
            min_lr_ratio=0.1,
            max_grad_norm=1.0,
            weight_decay=0.1,
            ckpt_interval=5 if steps <= 15 else 50,
            keep_latest_k=2,
        ),
    )
