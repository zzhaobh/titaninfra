"""Supervise complete text or image conversations."""

import math
import sys

from titaninfra.config import (
    AdamWConfig,
    CheckpointSchedule,
    ClusterConfig,
    CosineSchedulerConfig,
    LoggingConfig,
    MetricsConfig,
    ModelConfig,
    StreamConfig,
    TrainConfig,
    inkling2_loop_settings,
    preflight,
)
from titaninfra.planning.allocation import torchrun_cluster

if __name__ == "__main__" and len(sys.argv) > 1:
    raise SystemExit(f"{sys.argv[0]} accepts no script arguments. Edit the Python recipe.")

hf = "/models/mini-hf"
preview = ClusterConfig(nodes=1, gpus_per_node=1)
cluster = torchrun_cluster() if __name__ == "__main__" else preview
shard = cluster.gpus_per_node

loop = inkling2_loop_settings("Mini", loop_lr_multiplier=0.5)
model = ModelConfig(
    name="inkling2_loop/Mini",
    dtype="bf16",
    param_dtype="fp32",
    attn_backend="flex",
    attn_mask_type="block_causal",
    ac_mode="full",
    compile=False,
    freeze_expert_bias=True,
    dp_shard=shard,
    dp_replicate=cluster.nodes,
    ep=math.gcd(shard, loop.num_experts),
    ep_backend="standard",
)

streams = [
    StreamConfig(
        local="/data/chat.jsonl",
        data_type="messages",
        family="inkling2_loop",
        tokenizer_name="inkling2_loop",
        pack_strategy="full_sample",
        add_bos_eos=False,
    ),
]

logging = LoggingConfig(
    # Add enabled=False to skip optional monitoring and keep the checkpoint schedule.
    metrics=MetricsConfig(interval=1),
    checkpoint=CheckpointSchedule(interval=5, keep_latest_k=2),
)

train = TrainConfig(
    data_loading="streaming",
    grain_budget_policy="cumulative",
    grain_end_policy="infinite",
    seq_len=2048,
    local_batch_size=1,
    global_batch_size=-1,
    steps=15,
    optimizer=AdamWConfig(
        state_dtype="bf16",
        lr=5e-6,
        layer_lr_overrides=loop.layer_lr_overrides,
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        weight_decay=0.1,
    ),
    freeze_params=["vision_encoder"],
    max_grad_norm=1.0,
    scheduler=CosineSchedulerConfig(
        warmup_steps=3,
        min_lr_ratio=0.1,
    ),
    chunked_loss=True,
    loss_num_chunks=8,
    seed=42,
    shuffle=True,
    shuffle_seed=42,
    num_workers=1,
    logging=logging,
    dump_folder="/runs/mini-sft",
    tokenizer_path=hf,
    initial_load_path=hf,
    initial_load_in_hf=True,
)

if __name__ == "__main__":
    preflight(model=model, train=train, cluster=cluster).require_valid()
    from titaninfra import Trainer

    Trainer(model=model, train=train, streams=streams)
