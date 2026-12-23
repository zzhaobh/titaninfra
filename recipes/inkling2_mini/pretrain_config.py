"""Continue Mini on raw text from the converted floating-point checkpoint."""

from recipes.inkling2_mini.grain_config import DEFAULT_WIDTH, build_grain


def build_pretrain(
    *, hf, data, output, ep, resume_step, check, steps=20, dp_shard=None, global_batch_size=-1, seq_len=DEFAULT_WIDTH
):
    # The family factory adds BOS/EOS and packs a continuous text stream.
    # Grain must be able to fill every update from this finite corpus.
    return build_grain(
        mode="pretrain",
        hf=hf,
        data=data,
        output=output,
        ep=ep,
        dp_shard=dp_shard,
        global_batch_size=global_batch_size,
        seq_len=seq_len,
        trim=False,
        resume_step=resume_step,
        check=check,
        schedule=dict(
            steps=steps,
            optimizer_name="AdamW",
            lr=1e-5,
            warmup_steps=5,
            lr_decay_type="cosine",
            min_lr_ratio=0.1,
            max_grad_norm=1.0,
            weight_decay=0.1,
            ckpt_interval=10 if steps <= 20 else 50,
            keep_latest_k=2,
        ),
    )
