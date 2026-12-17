# Training and Complete Recipes

[简体中文](../zh-CN/training.md) · [README](../../README.md)

We use one TorchTitan-backed engine for Pretrain, SFT, and CPT. The data streams determine the training stage, so you can keep the same model and distributed configuration across recipes. See the [configuration reference](config.md) for all fields.

## 1. Prepare MDS data

Use the [data guide](data.md) to produce text and/or message MDS with `stream_stats.json`. A valid training directory contains MDS shards and `index.json`; the tokenizer name must match the recipe.

## 2. Complete Pretrain recipe

Open [examples/pretrain.py](../../examples/pretrain.py) and replace the neutral paths. Its `build_config()` returns `(model, train, streams)` without side effects.

Key settings:

- Model: `qwen3/8B`, `dp_shard=-1`, bf16 compute, fp32 master weights, flex + block-causal attention, selective activation recomputation.
- Optimizer: AdamW, `lr=3e-4`, `beta1=0.9`, `beta2=0.95`, `eps=1e-8`, `weight_decay=0.1`, fp32 optimizer states.
- Schedule: `steps=100_000`, `warmup_steps=2_000`, cosine decay, `min_lr_ratio=0.1`, `max_grad_norm=1.0`.
- Data: two text streams with `proportion=0.7/0.3`, `HARD_TRUNCATE`, 16K sequence length, and explicit epoch margins.
- Checkpoints: every 1,000 steps with the latest three retained.

The file explicitly sets all required fields:

```text
Model: dtype, param_dtype, attn_backend, attn_mask_type, ac_mode, compile
Train: local_batch_size, global_batch_size, seq_len, optimizer_name,
       lr, beta1, beta2, eps, weight_decay, optimizer_state_dtype,
       warmup_steps, min_lr_ratio, lr_decay_type, max_grad_norm
```

Run locally or through a distributed launcher:

```bash
python examples/pretrain.py
# Example distributed launch; choose the count for your node:
torchrun --nproc_per_node=8 examples/pretrain.py
```

`proportion` requires an explicit `steps` value. This is intentional: token proportions do not determine when training should stop.

## 3. Complete SFT recipe

Open [examples/sft.py](../../examples/sft.py). It uses native Qwen3 message encoding and `repeat=3.0`, so total steps are derived from the MDS statistics.

Key settings:

- Model and precision are the same as the Pretrain recipe.
- AdamW uses `lr=1e-5` with fp32 master weights and optimizer states.
- Sequence length is 8,192 with 200 warmup steps and cosine decay.
- The message stream uses `family="qwen3"`, `data_type="messages"`, and `FULL_SAMPLE` packing.
- Checkpoints are written every 500 steps.

```bash
python examples/sft.py
# Or:
torchrun --nproc_per_node=8 examples/sft.py
```

`FULL_SAMPLE` protects chat-template and assistant-loss boundaries. Do not change an SFT stream to `HARD_TRUNCATE`; configuration validation rejects it.

### Inkling 2 Mini

[RL preparation](rl.md#inkling-2-mini-experimental) uses the same floating-point conversion. Text rollout is experimental; image rollout remains gated.

The [four-GPU recipe](../../examples/inkling2_loop.py) uses the dedicated `inkling2_loop/Mini` family. The [released checkpoint](https://huggingface.co/thinkingmachines/Inkling-2-Mini) has 24 physical layers. Layers 6–17 share weights across three fixed passes. Each pass starts from the same prefix; passes two and three read the previous pass through separate Q, K, V, and MLP gates. This gives 48 layer visits per token, one final cross-entropy loss, and gradients through all three passes. `thinking_intent.effort` sets a reasoning prompt; the checkpoint configuration sets the pass count.

Run the [converter](../../scripts/tools/convert_inkling2_loop.py) in a separate `transformers==5.25.0` environment. It keeps the original FP32 scales while decoding NVFP4 experts in the first 20 layers and MXFP8 experts in the last four. The floating-point HF directory includes the vision tower, tokenizer, chat template, and processor. `mtp.safetensors` contains a separate drafter. Use new or empty directories outside the input trees for conversion and export.

```bash
hf download thinkingmachines/Inkling-2-Mini --revision 5703cc202c340ac1bfcaa761345d5fd4cfc1d21c --local-dir /models/mini-raw
python scripts/tools/convert_inkling2_loop.py /models/mini-raw /models/mini-hf
```

Prepare MDS in the training environment. Use `convert_to_mds(..., tokenizer_path="/models/mini-hf", tokenizer_name="inkling2_loop", add_bos=False, add_eos=True, store_token_count=True)` for raw text, appending EOS `200006` to each document. For conversations, run the command below. Image blocks in JSONL use `source={"type":"base64","data":"..."}`. Images retain their resolution and are padded to a 40×40 grid, with one reserved image token `200054` per grid cell.

```bash
python scripts/data/convert_sft_to_mds.py --family inkling2_loop --tokenizer /models/mini-hf --source /data/chat.jsonl --output /data/mds/chat
torchrun --standalone --nproc-per-node=4 examples/inkling2_loop.py pretrain --hf-path /models/mini-hf --data /data/mds/text --output /outputs/mini-pretrain
torchrun --standalone --nproc-per-node=4 examples/inkling2_loop.py sft --hf-path /models/mini-hf --data /data/mds/chat --output /outputs/mini-sft
```

- `scratch` and `pretrain` run 20 steps from random initialization and released weights respectively. `sft` and `vision-sft` run 15 steps on text and image messages respectively. Only `scratch` updates the expert routing correction bias. Use a separate output directory for each run.
- The recipe uses FSDP2, standard all-to-all EP (2 for `pretrain`, 4 otherwise), Flex document masking, full activation recomputation, BF16 compute, FP32 master weights and `tp=cp=pp=dp_replicate=1`. The default is `--seq-len 2048`. Bucket `full_sample` inputs by length: each document must fit in `seq_len+1` tokens before shifting.
- HSDP also works when `ep` divides both `dp_shard` and the expert count. Four-GPU `debugmodel` tests cover replica synchronization and updates with `dp_replicate=2, dp_shard=2, ep=1/2`. The full-size example uses a single replica. Mini currently requires `tp=cp=pp=1` and `ep_backend="standard"`.
- To resume an exact step, keep the same data, packing, seeds, worker count and topology. Select a new output directory and add `--resume-step /outputs/mini-pretrain/checkpoints/step-10`. For packed streams without a document cursor, a fresh loader checks sequence length, batch size, shuffle settings, stream order, MDS index digests and epoch sizes, then replays delivered batches on CPU. Older checkpoints without this metadata trigger a warning. Resume time grows with the number of consumed batches. To export with `to_hf`, set `model_name="inkling2_loop/Mini"`, `hf_assets_path="/models/mini-hf"` and `export_dtype="bfloat16"`.

## 4. CPT: mix text and messages

CPT uses the same engine with mixed stream types. Use a common scheduling mode—for example, `repeat` on both streams:

```python
streams = [
    StreamConfig(
        local="/data/mds/general/train",
        tokenizer_name="qwen3",
        data_type="text",
        repeat=2.0,
        pack_strategy=PackStrategy.HARD_TRUNCATE,
    ),
    StreamConfig(
        local="/data/mds/sft/train",
        tokenizer_name="qwen3",
        data_type="messages",
        family="qwen3",
        repeat=1.0,
        pack_strategy=PackStrategy.FULL_SAMPLE,
    ),
]
```

Do not mix `proportion`, `repeat`, and `choose` in one run.

## 5. Distributed strategies

`ModelConfig` exposes:

- `dp_replicate`: data replication for HSDP-style layouts.
- `dp_shard`: FSDP sharding; `-1` derives the degree from the mesh.
- `tp`: tensor parallelism.
- `cp`: context parallelism for long sequences.
- `ep`: expert parallelism for MoE models.

Pipeline Parallelism is outside the current supported scope. A configuration field or model-family capability does not mean every combination has been verified on every GPU/model. Start with a small debug model and validate the exact topology, tokenizer, and checkpoint path.

## 6. Checkpoint resume

The trainer checks `dump_folder/ckpt_subdir` for the latest DCP checkpoint by default. To migrate from another checkpoint, set:

```python
train.resume_from = "/outputs/run/checkpoints/step-1000"
```

Model, optimizer, scheduler, and dataloader state can resume together. Use `exclude_from_loading` only for deliberate partial restoration.

## 7. Export Hugging Face weights

After training, convert DCP to safetensors:

```python
from titaninfra import to_hf

to_hf(
    dcp_path="/outputs/run/checkpoints/step-1000",
    output_path="/exports/qwen3-8b",
    model_name="qwen3/8B",
    hf_assets_path="/models/Qwen3-8B",
    export_dtype="bfloat16",
    max_shard_size="5GB",
)
```

Use `from_hf(...)` when a training run must start from HF weights in DCP form. See the [API reference](api.md).

## 8. Native RL (GRPO and PPO)

Native RL is a separate public API under `titaninfra.rl` (`from titaninfra.rl
import RLConfig, RLTrainer, RLResult, GRPOConfig, PPOConfig`). It reuses
`ModelConfig`/`TrainConfig` but runs its own message-centric rollout/update
runtime: synchronous GRPO or critic-free PPO, single-turn or bounded
multi-turn environments, an instruction-following gym, on-policy DCP-save and
age-one pipeline schedules, and committed-barrier DCP resume, with a pinned
support matrix (`kimi_k2_7/Kimi-VL-A3B`, TP=PP=CP=1, EP=2/4 over FSDP, AdamW,
fp32 master/state, `kl_coef=0`, `token_mean`, controlled sampling).
Actor-critic PPO, multi-turn expert replay, PD disaggregation, policy age
beyond one, and other models/optimizers are not in this release.

The recipes under [examples/rl/](../../examples/rl/) — from
[kimi_math.py](../../examples/rl/kimi_math.py) to
[kimi_ppo.py](../../examples/rl/kimi_ppo.py) and
[kimi_if.py](../../examples/rl/kimi_if.py) — are import-safe and construct
their frozen configuration on CPU; only configuration construction is
supported on CPU. See the [RL guide](rl.md) for the full contract.
