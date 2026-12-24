"""Shared Grain training recipe for tests and the distributed smoke driver."""

from titaninfra.config import TrainConfig


def recipe(*, optimizer=None, scheduler=None, **kw):
    adam = {
        "name": "AdamW",
        "lr": 1e-4,
        "beta1": 0.9,
        "beta2": 0.95,
        "eps": 1e-8,
        "weight_decay": 0.01,
        "state_dtype": "fp32",
    }
    cosine = {"name": "cosine", "min_lr_ratio": 0.1}
    if optimizer is None or isinstance(optimizer, dict):
        optimizer = adam | (optimizer or {})
    if scheduler is None or isinstance(scheduler, dict):
        scheduler = cosine | (scheduler or {})
        if "warmup_steps" not in scheduler and "warmup_ratio" not in scheduler:
            scheduler["warmup_steps"] = 1
    return TrainConfig(
        optimizer=optimizer,
        scheduler=scheduler,
        **(
            dict(
                data_loading="streaming",
                local_batch_size=1,
                seq_len=896,
                global_batch_size=2,
                max_grad_norm=1,
                num_workers=0,
            )
            | kw
        ),
    )
