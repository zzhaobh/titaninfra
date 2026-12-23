"""Shared Grain training recipe for tests and the distributed smoke driver."""

from titaninfra.config.train import TrainConfig


def recipe(**kw):
    return TrainConfig(
        **(
            dict(
                data_backend="grain",
                local_batch_size=1,
                seq_len=896,
                global_batch_size=2,
                lr=1e-4,
                beta1=0.9,
                beta2=0.95,
                eps=1e-8,
                weight_decay=0.01,
                optimizer_name="AdamW",
                optimizer_state_dtype="fp32",
                min_lr_ratio=0.1,
                lr_decay_type="cosine",
                max_grad_norm=1,
                warmup_steps=1,
                num_workers=0,
            )
            | kw
        )
    )
