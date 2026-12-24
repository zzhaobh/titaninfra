# Five-dimensional parallelism for Kimi-VL-A3B

[中文](../zh-CN/kimi-vl-5d.md) · [README](../../README.md) · [Training](training.md) · [Configuration](config.md)

**Four training GPUs can run four-way FSDP and four-way expert parallelism together.**
The same four ranks shard dense weights and exchange tokens for the MoE layers.
This guide uses the 16B Kimi-VL-A3B model. Its language backbone uses multi-head
latent attention (MLA) and 27 decoder layers. The first layer has a dense feed-forward
network. In each MoE layer, the router selects six of 64 routed experts per token.
The two shared experts sit outside that selection. See the
[model configuration](https://huggingface.co/moonshotai/Kimi-VL-A3B-Instruct/blob/main/config.json)
for the text and vision towers.

## Count ranks once

The five *strategies* describe different work. Data parallelism has two physical
axes, while expert parallelism reuses ranks from the dense mesh.

| Strategy | Configuration | What the ranks do |
|---|---|---|
| Data (DP) | `dp_replicate`, `dp_shard` | Read distinct rows. FSDP shards training state within a group. HSDP replicates that group and synchronizes gradients across copies. |
| Tensor (TP) | `tp` | Split a layer's tensor operations across ranks. |
| Pipeline (PP) | `pp` | Assign successive blocks of layers to stages. |
| Context (CP) | `cp` | Split the sequence of one sample. The MLA context-parallel transform gathers keys and values for attention. |
| Expert (EP) | `ep` | Place different routed experts on different ranks and send each token to its selected experts. |

Use the **trainer** process count for `W`. These products count ranks, independent
of the order of axes in memory.

```text
D = dp_replicate × dp_shard
W = D × pp × cp × tp

S = dp_shard × cp × tp
edp_shard = S / ep                    (S must be divisible by ep)
W = pp × dp_replicate × edp_shard × ep
```

With `dp_shard=-1`, divide `W` exactly by `dp_replicate × cp × tp × pp`.
For EP greater than one, the sparse mesh regroups the same ranks.
`edp_shard` gives the remaining sharding degree for each expert partition.
The current [configuration](../../titaninfra/config/model.py) exposes no
independent expert tensor parallelism (ETP) setting. Do not multiply by EP or
ETP again. The [mesh tests](../../tests/test_parallelism_matrix.py) check both
views of the world.

## Trace one update on four GPUs

Set `dp_replicate=1, dp_shard=4, pp=cp=tp=1, ep=4`. Then `D=4`,
`edp_shard=1` and each EP rank owns 16 routed experts per MoE layer.
The table uses illustrative expert IDs and two microbatches of one row per rank.

| Rank | Input rows in order | Dense state shard | Routed expert IDs |
|---:|---|---|---|
| 0 | A, E | 0 of 4 | 0–15 |
| 1 | B, F | 1 of 4 | 16–31 |
| 2 | C, G | 2 of 4 | 32–47 |
| 3 | D, H | 3 of 4 | 48–63 |

For a token on rank 0 routed to experts `2, 9, 17, 23, 40, 63`, two selections
are local and four go to other ranks. The standard dispatcher uses NCCL
all-to-all for dispatch and return. The originating rank combines the weighted
outputs. The exchange does not increase the number of input rows.

For the fixed-length text loader, choose an integer accumulation count
`global_batch_size / (local_batch_size × D)`. Here `8 / (1 × 4) = 2`.
Eight rows of length 2,048 provide **16,384 input positions per update**.
Count valid loss labels separately. Padding, masking and document boundaries
can change the number of supervised targets.

## Run text continued pretraining

This run starts from existing weights. With only a `text` stream, `Trainer`
sets `result.stage` to `"pretrain"`. Mixing `text` and `messages` selects `"cpt"`.

Save this as `train_kimi.py` in the repository root. Supply a trusted [Thinking snapshot](https://huggingface.co/moonshotai/Kimi-VL-A3B-Thinking)
with weights and tokenizer, JSONL records with a `text` field and a fresh output
location. The model uses TorchTitan's `kimi_k2_7` registry. The stream uses
`kimi_vl` for tokenization. This example uses `data_loading="full_preload"` with zero loader workers.

Choose compute and storage precision separately. BF16 reduces memory for
eligible operations. FP32 master weights retain small updates that could round
away in BF16. AdamW also stores two FP32 moments. Together the master weight
and moments cost about 12 bytes per trainable parameter before sharding,
excluding gradients, activations and temporary buffers.

If longer sequences push peak memory too high, try reducing the local batch
and increasing accumulation to keep the global batch fixed. Here the local batch is already
one. Selective activation checkpointing saves memory by repeating some forward
work during backward.
It leaves AdamW state unchanged. For per-layer learning rates, see the
[configuration guide](config.md).

```python
from titaninfra import Trainer
from titaninfra.config import AdamWConfig, CosineSchedulerConfig, ModelConfig, PackStrategy, StreamConfig, TrainConfig

hf = "/models/Kimi-VL-A3B-Thinking"
model = ModelConfig(
    name="kimi_k2_7/Kimi-VL-A3B",
    # For a new allocation, recompute dp_shard and check EP divisibility.
    dp_replicate=1,  # One copy of the sharded group.
    dp_shard=4,  # Shard dense parameters across trainer ranks.
    pp=1,  # Each rank runs every decoder layer.
    cp=1,  # Each rank processes the full sequence.
    tp=1,  # Keep each attention projection on one rank.
    ep=4,  # Distribute routed experts over the same ranks.
    ep_backend="standard",  # Use the standard all-to-all implementation.
    dtype="bf16",  # Cast weights for mixed-precision computation.
    param_dtype="fp32",  # Update persistent weights in FP32.
    attn_backend="flex",
    attn_mask_type="block_causal",  # Isolate packed documents and conversations.
    ac_mode="selective",  # Recompute selected activations to save memory.
    compile=False,  # Keep Kimi-VL defaults. FlexAttention compiles separately.
)
stream = StreamConfig(
    local="/data/kimi-text.jsonl",
    data_type="text",
    family="kimi_vl",  # Use Kimi's native message and text conventions.
    tokenizer_name="kimi_vl",
    proportion=1.0,  # Sampling weight per packed row.
    pack_strategy=PackStrategy.HARD_TRUNCATE,
    add_bos_eos=True,
)
train = TrainConfig(
    # Keep tokenizer_path and hf_ckpt_path on the same snapshot.
    data_loading="full_preload",  # Materialize packed rows in host RAM on each rank.
    tokenizer_path=hf,
    # Preserve global batch for a fixed row budget. Here we accumulate twice.
    local_batch_size=1,  # Rows per data rank per microbatch.
    global_batch_size=8,
    seq_len=2_048,  # Maximum input positions per row, including padding.
    # Revisit warmup and save cadence when changing the update count.
    steps=20,
    scheduler=CosineSchedulerConfig(
        warmup_steps=5,  # Ramp up the learning rate for this many updates.
        min_lr_ratio=0.1,  # Set the decay floor relative to each group's peak.
    ),
    optimizer=AdamWConfig(
        state_dtype="fp32",
        lr=1e-5,  # Peak rate before per-group scaling.
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        weight_decay=0.1,  # Decoupled AdamW weight decay.
    ),
    max_grad_norm=1.0,  # Clip the global gradient norm before the update.
    dump_folder="/outputs/kimi",
    task_name="ep4",
    ckpt_subdir="ckpt",
    log_interval=1,
    ckpt_interval=10,
    num_workers=0,  # Packing runs in this process.
    enable_wandb=False,
)

if __name__ == "__main__":
    result = Trainer(model=model, train=train, streams=[stream], hf_ckpt_path=hf)
    print(result)
```

```bash
torchrun --standalone --nproc-per-node=4 train_kimi.py
```

To try EP=2 on the same four GPUs, change only `ep`. Each EP partition now
covers 32 routed experts with `edp_shard=2`. The batch stays at eight rows.
If you instead double `seq_len` to 4,096, set `global_batch_size=4` to keep
16,384 input positions per update. That leaves one microbatch per update.

## Plan a larger mesh

**Arithmetic example only.** On 32 training ranks, set all five dense degrees
to two and EP to four. The dense product is `2 × 2 × 2 × 2 × 2 = 32`.
Each stage and replica has `2 × 2 × 2 = 8` ranks to regroup, so
`edp_shard=8/4=2`. The sparse product is `2 × 2 × 2 × 4 = 32`.
Only four independent DP rows enter each microbatch at local batch one.
Even though 16 divides 32, EP=16 cannot fit inside that eight-rank group.

The mesh calculation alone cannot establish Kimi-VL support. This example
keeps `pp=1` and `num_pp_microbatches=1`. For other models, check the
[pipeline constraints](config.md#parallelism-and-memory). Keep TP at one for this model because the QK-Clip hook
can apply global head scales to TP-local MLA shards at TP=2. Keep CP at one
for the recipes here.

## RL GPU layouts

Start with `W = resources.trainer_gpus`. A generator-only card adds a vLLM
replica and leaves `W` unchanged. The examples below use `dp_shard=-1` and
TP=CP=PP=1. Check the rank arithmetic and then the model's constraints.

| [Allocation](rl-settings.md#5-placement) | Trainers `W` | Replicas `dp_replicate` | `dp_shard` | Example EP and result |
|---|---:|---:|---:|---|
| Eight shared | 8 | 1 | 8 | EP8 gives `edp_shard=1` |
| Eight shared | 8 | 2 | 4 | EP4 fits within each replica. EP8 crosses replicas |
| Four trainers sharing eight generator cards | 4 | 1 | 4 | EP4 fits. Replicas 4–7 have a dedicated memory budget |
| Four trainers plus four separate generators | 4 | 1 | 4 | EP4 fits. Explicit `dp_shard=8` fails |
| Two trainers plus six separate generators | 2 | 1 | 2 | EP2 fits. Six TP1 vLLM replicas serve rollouts |
| Six shared, Mini with 128 experts | 6 | 1 | 6 | EP2 gives `edp_shard=3`. EP6 fails because 128 cannot be divided by six |

A fractional shard count is invalid. For example, four trainers cannot form
three equal replicas. With `device_ids=("3", "1", "0", "2")` and two
trainers, devices 3 and 1 train. All four generate under
`ColocatedGPUConfig(gpus=4, trainer_gpus=2)`. Only 0 and 2 generate under
`DisjointGPUConfig(trainer_gpus=2, generator_gpus=2)`. The IDs are logical
positions in the allocation. Pass the ordered list to the placement you choose.

## Check before launching

- Check the resolved trainer world size, the divisibility of `S` by EP and
  the even partition of 64 routed experts. Increasing EP changes ownership.
  The router still selects six experts per token. Check per-rank token counts for routing skew.
- Recompute accumulation when changing DP. Compare runs at the same global
  input budget and report the slowest rank's step time along with valid tokens.
- Launch one Python controller. [GRPO](../assets/kimi_vl/train_grpo.py)
  uses two EP2 trainers and one separate vLLM GPU.
  [PPO](../assets/kimi_vl/train_ppo.py) uses two EP2 trainers and two
  separate vLLM GPUs. For a shared four-GPU example, see
  [OpenMath16](rl.md#gpu-placement). Image GRPO requires expert replay off.
  Text MoE recipes can replay expert IDs selected during rollout.
