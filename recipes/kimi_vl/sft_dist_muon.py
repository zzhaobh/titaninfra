"""Train Kimi-VL-A3B-Instruct on one pass of admitted image conversations.

Set the local paths below, then launch with torchrun --standalone --nproc-per-node=4.
Each Parquet messages row needs user text and PNG image blocks followed by
an assistant text reply. Grain excludes overlong conversations as a whole.
"""

import sys

from titaninfra.config import (
    CheckpointSchedule,
    ClusterConfig,
    CosineSchedulerConfig,
    DistMuonConfig,
    LoggingConfig,
    MetricsConfig,
    ModelConfig,
    ResolutionPolicy,
    StreamConfig,
    TrainConfig,
    preflight,
)
from titaninfra.planning.allocation import torchrun_cluster

if __name__ == "__main__" and len(sys.argv) > 1:
    raise SystemExit(f"{sys.argv[0]} accepts no script arguments. Edit the Python recipe.")

hf = "/models/Kimi-VL-A3B-Instruct"
preview = ClusterConfig(nodes=1, gpus_per_node=4)
cluster = torchrun_cluster() if __name__ == "__main__" else preview

model = ModelConfig(
    name="kimi_k2_7/Kimi-VL-A3B",
    dp_replicate=2,
    dp_shard=2,
    ep=2,
    ep_backend="standard",
    tp=1,
    pp=1,
    cp=1,
    dtype="bf16",
    param_dtype="fp32",
    attn_backend="flex",
    attn_mask_type="block_causal",
    ac_mode="full",
    compile=False,
    freeze_expert_bias=True,
)
streams = [
    StreamConfig(
        local="/data/kimi-vl-messages.parquet",
        data_type="messages",
        family="kimi_vl",
        tokenizer_name="kimi_vl",
        sft_mask_mode="manual",
        pack_strategy="full_sample",
        add_bos_eos=False,
        resolution_policy=ResolutionPolicy(),
        repeat=1,
    ),
]
logging = LoggingConfig(
    metrics=MetricsConfig(interval=1),
    checkpoint=CheckpointSchedule(interval=10, keep_latest_k=2, save_last=True),
)
train = TrainConfig(
    grain_budget_policy="cumulative",
    grain_end_policy="strict",
    seq_len=2048,
    local_batch_size=1,
    # Target 8 x 2048 input tokens per update. The finite quota determines steps.
    global_batch_size=8,
    chunked_loss=True,
    loss_num_chunks=8,
    freeze_params=["vision_encoder"],  # Includes the projector.
    # Starting values shared with image GRPO. Tune them for the SFT data.
    optimizer=DistMuonConfig(
        dist_muon_compile_ns=False,
        dist_muon_ns_backend="titaninfra",
        muon_lr=5e-6,
        muon_momentum=0.95,
        muon_nesterov=True,
        muon_ns_steps=5,
        muon_weight_decay=0.0,
        muon_min_ndim_size=4096,
        muon_scale_factor=0.2,
        muon_ns_dtype="bf16",
        muon_gather_mode=True,
        muon_include_router=False,
        # AdamW for embeddings, output, norms and routers.
        lr=1e-6,
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        weight_decay=0.1,
        state_dtype="fp32",
    ),
    scheduler=CosineSchedulerConfig(warmup_steps=0, min_lr_ratio=0.1),
    max_grad_norm=1.0,
    seed=42,
    shuffle=False,
    shuffle_seed=42,
    logging=logging,
    dump_folder="/outputs/kimi-vl-sft-dist-muon",
    tokenizer_path=hf,
    initial_load_path=hf,
    initial_load_in_hf=True,
)

if __name__ == "__main__":
    preflight(model=model, train=train, streams=streams, cluster=cluster).require_valid()
    from titaninfra import OfflineTrainer

    OfflineTrainer(model=model, train=train, streams=streams).run()
