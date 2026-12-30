"""Train Mini on packed text with full-matrix DistMuon on eight GPUs."""

import math
import sys

from titaninfra.config import (
    CheckpointSchedule,
    ClusterConfig,
    CosineSchedulerConfig,
    DistMuonConfig,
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
# Use None for text pretraining from scratch. In that case hf supplies only
# the tokenizer and the frozen, untrained visual stack is unsuitable for SFT.
initial_weights = hf
preview = ClusterConfig(nodes=1, gpus_per_node=8)
cluster = torchrun_cluster() if __name__ == "__main__" else preview
shard = cluster.gpus_per_node

loop = inkling2_loop_settings("Mini")  # Shared layers use half of each group's scheduled rate.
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
        local="/data/corpus.jsonl",
        data_type="text",
        family="inkling2_loop",
        tokenizer_name="inkling2_loop",
        pack_strategy="hard_truncate",
        add_bos_eos=True,
    ),
]

logging = LoggingConfig(
    # Add enabled=False to skip optional monitoring and keep the checkpoint schedule.
    metrics=MetricsConfig(interval=1),
    checkpoint=CheckpointSchedule(interval=10, keep_latest_k=2),
)

train = TrainConfig(
    grain_budget_policy="exact",
    grain_end_policy="strict",
    seq_len=2048,
    local_batch_size=2,
    global_batch_size=16,
    steps=20,
    optimizer=DistMuonConfig(
        state_dtype="bf16",
        lr=1e-5,
        layer_lr_overrides=loop.layer_lr_overrides,
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        weight_decay=0.1,
        muon_lr=1e-5,
        muon_momentum=0.95,
        muon_nesterov=True,
        muon_ns_steps=5,
        muon_weight_decay=0.01,
        muon_min_ndim_size=4096,
        muon_scale_factor=0.2,
        muon_ns_dtype="bf16",
        muon_gather_mode=True,
        muon_include_router=False,
        dist_muon_compile_ns=False,
    ),
    freeze_params=["vision_encoder"],
    max_grad_norm=1.0,
    scheduler=CosineSchedulerConfig(
        warmup_steps=5,
        min_lr_ratio=0.1,
    ),
    chunked_loss=True,
    loss_num_chunks=8,
    seed=42,
    deterministic_training=True,
    shuffle=False,
    shuffle_seed=42,
    logging=logging,
    dump_folder="/runs/mini-cpt-dist-muon" if initial_weights else "/runs/mini-scratch-dist-muon",
    tokenizer_path=hf,
    initial_load_path=initial_weights,
    initial_load_in_hf=initial_weights is not None,
)

if __name__ == "__main__":
    preflight(model=model, train=train, streams=streams, cluster=cluster).require_valid()
    from titaninfra import OfflineTrainer

    OfflineTrainer(model=model, train=train, streams=streams).run()
