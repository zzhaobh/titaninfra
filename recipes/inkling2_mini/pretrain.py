"""Continue pretraining on packed text from converted Mini weights."""

import math
import os

from titaninfra import ModelConfig, StreamConfig, TrainConfig, Trainer
from titaninfra.models.inkling2_loop.flavors import MODEL_FLAVORS
from titaninfra.models.inkling2_loop.training import layer_lr_overrides
from titaninfra.monitoring.config import CheckpointSchedule, LoggingConfig, MetricsConfig

hf = "/models/mini-hf"
world = int(os.environ.get("WORLD_SIZE", "1"))
shard = int(os.environ.get("LOCAL_WORLD_SIZE", world))
if world < 1 or shard < 1 or world % shard:
    raise ValueError("Expected homogeneous pods with LOCAL_WORLD_SIZE dividing WORLD_SIZE")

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
    dp_replicate=world // shard,
    ep=math.gcd(shard, MODEL_FLAVORS["Mini"].num_experts),
    ep_backend="standard",
)

streams = [
    StreamConfig(
        local="/data/corpus.jsonl",
        data_type="text",
        family="inkling2_loop",
        tokenizer_name="inkling2_loop",
        pack_strategy="hard_truncate",
        add_bos_eos=True,
    ),
]

logging = LoggingConfig(
    metrics=MetricsConfig(interval=1),
    checkpoint=CheckpointSchedule(interval=10, keep_latest_k=2),
)

train = TrainConfig(
    data_backend="grain",
    grain_budget_policy="exact",
    grain_end_policy="strict",
    seq_len=2048,
    local_batch_size=1,
    global_batch_size=-1,
    steps=20,
    optimizer_name="AdamW",
    optimizer_state_dtype="bf16",
    lr=1e-5,
    layer_lr_overrides=layer_lr_overrides(model.flavor, loop_lr_multiplier=0.5),
    beta1=0.9,
    beta2=0.95,
    eps=1e-8,
    weight_decay=0.1,
    max_grad_norm=1.0,
    warmup_steps=5,
    min_lr_ratio=0.1,
    lr_decay_type="cosine",
    chunked_loss=True,
    loss_num_chunks=8,
    seed=42,
    shuffle=True,
    shuffle_seed=42,
    num_workers=1,
    logging=logging,
    dump_folder="/runs/mini-pretrain",
    tokenizer_path=hf,
    initial_load_path=hf,
    initial_load_in_hf=True,
)

if __name__ == "__main__":
    Trainer(model=model, train=train, streams=streams)
