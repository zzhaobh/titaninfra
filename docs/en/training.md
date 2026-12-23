# Training and Complete Recipes

[简体中文](../zh-CN/training.md) · [README](../../README.md)

We use one TorchTitan-backed engine for Pretrain, SFT, and CPT. The data streams determine the training stage, so you can keep the same model and distributed configuration across recipes. See the [configuration reference](config.md) for all fields.

### Grain block metrics

For Qwen3 Grain message training and fixed message validation, use the [DiagnosticsConfig example](config.md#diagnosticsconfig) with `TrainConfig.diagnostics`. CPT pretraining targets count as `text`.

Each train log window and validation pass sums across microbatches and DP ranks. `loss_block/tool_use` is mean unweighted CE; `tokens_block/tool_use` and `token_ratio/tool_use` give counts and fractions. `loss_contribution/tool_use` divides the weighted sum by all valid targets in the window. Other groups: `thinking`, `text`, `stop`. Validation keys start with `eval_`. Empty groups omit CE.

## Grain chunked CE

From the repository root, reuse the [dense Qwen3 SFT recipe](../../examples/sft.py) with Flex and world DP. This offline example validates a copy with chunked CE enabled. The original recipe keeps its defaults. With `local_batch_size=1` and `seq_len=8192`, each of eight chunks has 1,024 positions.

```python
from examples.sft import build_config
from titaninfra import TrainConfig

model, base, streams = build_config()
train = TrainConfig.model_validate(
    base.model_dump() | {"chunked_loss": True, "loss_num_chunks": 8}
)
```

TorchTitan keeps the output head on `ChunkedLossWrapper`. For weighted streams the inner `WeightedCELoss` applies token weights. Training divides the summed CE by the global valid-label count for the update. Validation sums the CE numerator across batches and ranks before dividing by the total valid validation labels. Weights scale the numerator only.

Keep `chunked_loss` and the enabled `loss_num_chunks` fixed across DCP resume. This recipe excludes MoE/EP, Inkling and images.

## GPT-OSS 20B Grain text

Use `gpt_oss/20b_titaninfra` on two ranks (`dp_shard=2`, `dp_replicate=tp=pp=cp=ep=1`), Flex `block_causal`, BF16 parameters and compute, full activation checkpointing and no compilation. Use MuonAdamW with `muon_gather_mode=False` and `muon_include_router=False`. Set `data_backend="grain"`, `grain_budget_policy="exact"`, `grain_end_policy="cycle"`, local/global batch 1/2, sequence length 4096, 30 steps and shuffle seed 42. Keep `dump_folder` separate from the HF checkpoint and input.

Point one local `text` stream at raw JSONL or a complete RecordV1 bundle. Use `family=tokenizer_name="gpt_oss"`, `proportion=1.0`, `hard_truncate` and `add_bos_eos=True` with the checkpoint tokenizer. BOS and EOS occur once per document, including across row boundaries. Only the two-rank CPU/Gloo input path has been verified.

## Grain CP SFT

The standard Grain path uses registered dense Qwen3 or Qwen2.5 models with Flex and world DP (`tp=pp=cp=ep=1`), with AdamW or MuonAdamW. Use `block_causal` for packing or explicit `no_pack` for causal. The table lists all experimental CP message SFT configurations. Small CPU/Gloo tests cover sharding, accounting and recovery. GPU training, DeepEP communication and distributed checkpoint recovery on 16 or 32 ranks still need validation.

Launch with `Trainer(model=model, train=train, streams=[stream], hf_ckpt_path=weights)`. Point `StreamConfig.local` at one [complete RecordV1 bundle](data.md#recordv1) and set `data_type="messages"`, `pack_strategy="full_sample"`. Set `TrainConfig.data_backend="grain"`, `grain_budget_policy="cumulative"` and a local `tokenizer_path`. Use `ModelConfig` with `dp_shard=8`, `dp_replicate=1`, `tp=pp=1`, `attn_backend="flex"` and `attn_mask_type="block_causal"`. Omit media, validation streams, LoRA, MTP, expert bias schedules and chunked CE.

| Model | CP / EP | Global / local batch | `seq_len` | Stream quota or steps | Optimizer |
|---|---:|---:|---:|---|---|
| `qwen2_5/32B-Instruct_titaninfra` | 4 / 1 | 64 / 4 | 4–36864 | `repeat=10` | AdamW |
| `qwen3/30B-A3B_titaninfra` | 2 / 8 | 32 / 4 | 32768 | `repeat=2` | AdamW |
| `qwen3/30B-A3B_titaninfra` | 4 / 8 | 96 / 6 | 32768 | `repeat=3` | MuonAdamW |
| `qwen3/30B-A3B_titaninfra` | 4 / 8 | 96 / 6 | 32768 | `proportion=1.0`, `steps=50` | MuonAdamW |

For dense CP4 set `compile=False` and use a sequence length divisible by four. Both MoE layouts require `ep_backend="deepep"`, `compile=True` and `ac_mode="selective"`. Keep the default top-8 router, leave `moe_top_k`, auxiliary loss and load-balancing coefficients unset, and do not freeze expert bias.

Both MoE CP4 rows (Math Agent and Agentic Think) also require `dtype="bf16"`, `param_dtype="fp32"`, `shuffle=True`, `shuffle_seed=9176`, `muon_gather_mode=True`, `muon_include_router=True` and `muon_min_ndim_size=4096`. Supply the other required Muon fields explicitly. Set `add_bos_eos=False` and `sft_mask_mode="auto"` on the stream; omit `message_mask` and `thinking_scale`.

For the first three rows set `grain_end_policy="strict"` and omit `steps` to derive the horizon from all selected trajectories. For the last row use `grain_end_policy="infinite"` without `repeat` or `choose` to complete 50 steps across epochs. Each update takes the whole-row prefix closest to the [cumulative target](data.md#choose-a-budget-for-your-data). Only eight logical DP coordinates own data. World size is DP × CP; EP partitions experts within that world. Padding in short rows and dummy slots contributes neither shifted inputs nor routing tokens. Each CP shard contributes loss once. Weights scale the numerator; the denominator counts globally valid labels (`!= -100`).

### Two-phase Grain SFT (CP1)

Use `qwen3/30B-A3B_titaninfra` on eight GPUs with `dp_shard=8`, `dp_replicate=tp=pp=cp=1`, `ep=8`, `ep_backend="deepep"`, `compile=False`, `ac_mode="selective"`, `dtype="bf16"`, `param_dtype="fp32"` and Flex `block_causal`. Keep the default top-8 router. Use AdamW, `chunked_loss=False`, `seq_len=36096`, `global_batch_size=32`, `local_batch_size=1`, and omit `steps` and validation streams.

Set `data_backend="grain"`, `grain_budget_policy="cumulative"`, `grain_end_policy="strict"` and `MoEBiasSchedule(calibration_steps=100)`. Use one complete local `messages` bundle with `pack_strategy="full_sample"` and `repeat=3`. Both planners have zero internal calibration. The infinite prefix runs 100 updates at zero LR while AdamW moments advance. Qwen3 has no expert bias feedback. Update 101 starts the independent strict three-pass quota and its warmup. Resume from the same dump folder with a two-phase FULL checkpoint to restore both cursors and the shared optimizer and scheduler.

## Grain DCP

The saved `weighted` flag applies only to training, including older weighted text runs. Validation uses weighted loss only when its own streams include messages, both before and after resume.

Full Grain resume preserves legacy `pad=0`. Other saved padding IDs must match the tokenizer.

Local text and message GrainLoader state binds each ordered stream digest. Switch to a complete [RecordV1 bundle](data.md#recordv1) with the same origin, split, stream ID, processor and recipe. Legacy states without digests require original sources. Validation has its own cursor. Cross-format testing covers CPU loaders; full GPU DCP recovery needs separate verification.

Use the [Grain install](../../README.md#elastic-grain) and [four-card example](data.md#elastic-grain-input-budgets). Outside the CP layouts above, registered dense Qwen3 and Qwen2.5 models use Flex and world DP (`tp=pp=cp=ep=1`). Use `block_causal` for packing or explicit `no_pack` for causal. MTP, images, custom TorchTitan overrides, and layer-specific learning rates are unsupported. See the [freeze_params restrictions](config.md#parameter-groups). Set `optimizer_name` to `"AdamW"` or `"MuonAdamW"`.

**Experimental MoE text pretraining (P1): `qwen3/30B-A3B_titaninfra`.** Use two GPUs with `dp_shard=2`, `dp_replicate=1`, local experts (`ep=1`) or standard dispatch (`ep=2`), `tp=pp=cp=1` and Flex `block_causal`. Set positive `steps` explicitly, use `hard_truncate` text with `exact` and `cycle`, and set `global_batch_size = 2 * local_batch_size`. EP2 requires `local_batch_size=1` and `global_batch_size=2`. Keep the same `ep` on FULL resume. Each update uses one full wave without padding or masked labels. Use `MuonAdamW` with `muon_gather_mode=False`. Omit validation streams, compilation, LoRA, chunked loss, auxiliary balancing, expert bias schedules, bias freezing and top-k overrides.

**Comparing MoE text runs with eight data-parallel ranks.** For `qwen3/30B-A3B_titaninfra`, set `dp_shard=8`, `dp_replicate=tp=pp=cp=1`, Flex `causal`, `dtype="bf16"`, `param_dtype="fp32"`, `ac_mode="selective"` and `compile=False`. Use `ep=1, ep_backend="standard"` for local experts or `ep=8, ep_backend="deepep"` for sharded experts. Use a separate `dump_folder` for each run. Keep the default top-8 router, AdamW and the same input settings:

- Use one local `text` stream with `proportion=1.0`, `pack_strategy="hard_truncate"` and `add_bos_eos=True`. Add BOS and EOS only at the original document boundaries when the tokenizer supplies them. Splitting a document across rows adds no special tokens.
- Set `data_backend="grain"`, `grain_budget_policy="exact"`, `grain_end_policy="cycle"`, `shuffle=False`, `shuffle_seed=42`, `seq_len=2048`, `local_batch_size=1`, `global_batch_size=8` and `steps=20`. Each update consumes 16,384 shifted inputs and 16,384 valid labels globally. EP partitions experts within those eight ranks, so the data budget is independent of the EP degree.

Both training and `val_streams` bind the local Qwen3 fast tokenizer independently per stream: text uses the backend encoder with configured BOS/EOS, messages require a chat template. Set positive `eval_freq` and `eval_steps`. Validation restarts in source order and repeats to its bound, independently of training quotas and shuffle. Check the logged input, label and weight totals.

- Set `async_checkpoint="disabled"`, `last_save_model_only=False`, `last_save_in_hf=False`, leave `exclude_from_loading` empty. Use `enable_first_step_checkpoint=True` to test access and `ckpt_interval` for periodic saves. One job writes each shared POSIX destination. All ranks need read/traverse access and permission to create and rename there. Budget space for full model, optimizer, LR, RNG, train and loader state, staging copies and retained steps; hashing and synchronous publication add I/O.
- For supported Qwen3 `hard_truncate` text recipes with eight data-parallel ranks, use the same position scheme on every rank and across restarts. `causal` counts positions across the entire row. EP8 also supports `block_causal`, which resets positions at document boundaries. Both the loader and FULL resume reject a mismatch before fetching a batch. Older checkpoints cannot distinguish the two schemes and are read as `block_causal`. If the old run used continuous positions, start a new `causal` run in a fresh directory and load only the weights.
- `train.grain_checkpoint_hash_workers` controls concurrent readers for full Grain checkpoint verification. It accepts an integer from 1 to 8, defaults to 4 and uses at most one reader per shard. Measure both reader counts on the same checkpoint in both orders. Page-cache hits can shorten the second pass. Each pass still checks every shard.
- Grain MoE FULL checkpoints record the expert parallel degree whenever `ep > 1`. Resume with the same degree. A missing `expert_parallel_degree` is treated as EP1, so a legacy checkpoint without this field cannot resume as EP8.
- On Grain FULL resume with `MuonAdamW`, `muon_gather_mode=False` requires the same logical DP degree. With `muon_gather_mode=True`, Muon updates full 2D matrices and DP may change if all other resume checks pass. CUDA results need not match byte for byte.
- After interruption rerun with the same `dump_folder` to load the latest `checkpoints/step-N` with `.metadata`. Keep the same logical recipe, tokenizer, snapshot, horizon and shifted budget. Changing DP size or local batch changes placement and GAS; `global_batch_size=-1` reuses the saved target. A conflicting explicit budget fails. Restore the original settings or start a new output with weights only.
- For migration set `resume_from="/shared/old/checkpoints"` and a fresh `dump_folder`. Even a `step-N` argument selects the latest sibling. A populated destination must match or descend from that source and takes precedence. Repair inaccessible or invalid checkpoints before retrying; preserve logs and lineage.
- Only without a selected resume does `initial_load_path` override `Trainer(..., hf_ckpt_path=...)`. For HF set `initial_load_in_hf=True`; for DCP use `False` and a root or exact step. Use `initial_load_model_only=True` for compatible legacy weights in an empty run; step zero is a seed. Full Grain resume requires an intact transaction including `READY`.
- Audit `logs/<stage>/*/attempt-*/grain.jsonl` for `gas`, `per_stream`, `occurrences`, `exclusions`, `pending`, `spans`, padding, skew and plan digests. Reconcile admitted = trained + pending + dropped. Use `titaninfra.tools.training_checks.check_checkpoint_dir(root, checkpoint_format="grain", expected_next=expected_next)` on a checkpoint root. For nonterminal steps obtain the next-plan evidence independently from matching replay, never from the checkpoint under test; omit it at the end.
- New committed events and DCP `steps.jsonl` store source snapshot digests by stream in `coordinates.sources`. Each `rows` entry is `[stream_id, slices]` in global packing order; its row ID is `first_row` plus the zero-based index. Each slice `[epoch, ordinal, index, start, stop]` identifies the epoch, draw ordinal, source record index and half-open range `[start, stop)` in the encoded document before shifting. Includes complete messages; excludes prefetch and dummy rows. Older logs may lack coordinates.

For example, if the latest checkpoint under the target root is `step-2`, use one `grain.jsonl` from an independent uninterrupted run with the same recipe, snapshot and seeds. Two updates have completed, so the next zero-based event is 2. Substitute your paths:

```python
import json
from titaninfra.data.grain_packing import digest
from titaninfra.tools.training_checks import check_checkpoint_dir

with open("reference/grain.jsonl", encoding="utf-8") as log:
    event, = (e for e in map(json.loads, log) if e["step"] == 2)
expected_next = digest([event[k] for k in ("step", "plan_digest", "row_hashes", "per_stream")])
check_checkpoint_dir("interrupted/checkpoints", checkpoint_format="grain", expected_next=expected_next)
```

For a terminal checkpoint use a separate check: `check_checkpoint_dir("finished/checkpoints", checkpoint_format="grain")`.


## 1. Prepare Grain inputs

Use raw JSONL, Parquet or Lance, or point `local` at a complete RecordV1 bundle. Check the source and packing budget in the [data guide](data.md).

## 2. Complete Pretrain recipe

Pass paths to [examples/pretrain.py](../../examples/pretrain.py) on the command line. `--model-dir` supplies both initial HF weights and the tokenizer. `build_config()` returns `(model, train, streams)`.

Key settings:

- Model: `qwen3/8B`, `dp_shard=-1`, bf16 compute, fp32 master weights, flex + block-causal attention, selective activation recomputation.
- Optimizer: AdamW, `lr=3e-4`, `beta1=0.9`, `beta2=0.95`, `eps=1e-8`, `weight_decay=0.1`, fp32 optimizer states.
- Schedule: `steps=100_000`, `warmup_steps=2_000`, cosine decay, `min_lr_ratio=0.1`, `max_grad_norm=1.0`.
- Data: `data_backend="grain"`, `HARD_TRUNCATE`, `seq_len=16_384`. Each rank reads `/data/general.jsonl` and `/data/code.parquet` directly. Each record needs a raw `text` string without boundary markers.

Each input accepts local text records or a complete RecordV1 directory containing `manifest.json`. Raw inputs use `general-text` and `code-text`, respectively. Bundles inherit `stream_id` and `split` from their manifests. Use distinct IDs in the same group: two bundles with `default` conflict. To reproduce the shuffle order with the same seed and recipe, retain the original stream IDs when converting:

```bash
python -m titaninfra.data.grain_cli convert /data/general.jsonl /data/general.lance --stream-id general-text
python -m titaninfra.data.grain_cli convert /data/code.parquet /data/code.lance --stream-id code-text
```
- Checkpoints: every 1,000 steps with the latest three retained.

The file explicitly sets all required fields:

```text
Model: dtype, param_dtype, attn_backend, attn_mask_type, ac_mode, compile
Train: local_batch_size, global_batch_size, seq_len, optimizer_name,
       lr, beta1, beta2, eps, weight_decay, optimizer_state_dtype,
       warmup_steps, min_lr_ratio, lr_decay_type, max_grad_norm
```

Set `TrainConfig.tokenizer_path` to a local Qwen3 fast tokenizer with `tokenizer.json` and `tokenizer_config.json`. `Trainer(hf_ckpt_path=...)` supplies initial HF weights when starting fresh; both paths point to `/models/Qwen3-8B` here. With `add_bos_eos=True`, each document gets a final EOS (required) and an initial BOS only if defined. Internal cuts add no markers. Set `add_bos_eos=False` to omit both.

Run locally or through a distributed launcher:

```bash
python examples/pretrain.py
# Example distributed launch; choose the count for your node:
torchrun --standalone --nproc-per-node=8 examples/pretrain.py --data-a /data/general.jsonl --data-b /data/code.parquet --model-dir /models/Qwen3-8B --output /outputs/pretrain-qwen3-8b
```

`proportion=0.7/0.3` weights packed rows from `general-text` and `code-text`; it guarantees no exact token ratio. Set `steps` explicitly. With `global_batch_size=-1` and local batch 1, each update needs exactly `initial DP × 16,384` real inputs after shifting. Each target must coincide with a packed-row boundary; a short row can make the budget unreachable. For `hard_truncate` text, [cycle each stream](data.md#cycle-text-streams) to fill rows across passes. New runs need no common cuts: match the [training recipe](data.md) and keep cumulative real-token differences within the small limits agreed for the comparison window. Full Grain resume reuses the saved budget across permitted DP changes and requires matching stream identities, snapshot, tokenizer and recipe. See [Grain DCP](#grain-dcp).

## 3. Complete SFT recipe

Open [examples/sft.py](../../examples/sft.py). Set `local` to a JSONL file readable by every rank (`/data/sft.jsonl` here). Each line holds one complete conversation, for example:

```json
{"messages":[{"role":"user","content":"2+2?"},{"role":"assistant","content":"4"}]}
```

Optional: from the repository root, check nonempty `messages` structure and export the directly readable local JSONL to a new bundle. The second command verifies order, content and source identity. Then change only `local` in `examples/sft.py` to the complete `/data/chat.parquet` directory. The check reports zero-based ordinals and preserves original fields and message representations. Apply any filtering, splitting or normalization explicitly before export. Training handles template encoding and supervision checks.

```bash
python -m titaninfra.data.grain_cli convert /data/sft.jsonl /data/chat.parquet --check-messages --stream-id instruction-messages
python -m titaninfra.data.grain_cli inspect /data/chat.parquet --baseline /data/sft.jsonl --baseline-stream-id instruction-messages
```

Use a local Qwen3 fast tokenizer with `tokenizer.json`, `tokenizer_config.json` and a chat template. The template controls boundaries; omit `add_bos_eos`. `TrainConfig.tokenizer_path` selects the tokenizer and `Trainer(hf_ckpt_path=...)` supplies initial HF weights. Both default to `/models/Qwen3-8B` in this example.

Key settings:

- Model and precision are the same as the Pretrain recipe.
- AdamW uses `lr=1e-5` with fp32 master weights and optimizer states.
- Sequence length is 8,192 with 200 warmup steps and cosine decay.
- `data_backend="grain"` inherits Qwen3 from the model. Set `data_type="messages"`, `repeat=3.0` and `FULL_SAMPLE`. Omit `steps`: Grain plans all three passes from actual packed lengths.
- Checkpoints are written every 500 steps.

Keep `grain_budget_policy="exact"` (default) for this three-pass recipe. For `repeat`, `choose` or fixed steps with variable inputs per update, see the [cumulative budget examples](data.md#choose-a-budget-for-your-data). With `global_batch_size=-1` and local batch 1, `T = initial DP × 8192` real inputs per update. Sum `n - 1` per packed row of `n` tokens, including masked prompts and excluding padding. Under `exact`, each target `T, 2T, …` must fall between packed rows of complete conversations. `grain_end_policy="strict"` rejects an incomplete tail. Divisibility alone is insufficient. If planning fails, adjust the budget or sequence length and recheck all three passes. Inspect `grain.jsonl` for exclusions and counts. Token weights scale the loss numerator; the denominator counts valid labels (`!= -100`).

```bash
python examples/sft.py
# Or:
torchrun --nproc_per_node=8 examples/sft.py
```

`FULL_SAMPLE` protects chat-template and assistant-loss boundaries. Do not change an SFT stream to `HARD_TRUNCATE`; configuration validation rejects it.

### Inkling 2 Mini

The maintained recipes derive `train.layer_lr_overrides` from the physical
loop interval. Layers 6–17 receive 0.5 times their optimizer's scheduled
rate once, including all three visits. An optional
`--router-lr-multiplier 0.3` gives a gate 0.3 times this base rate
outside the loop and 0.15 times inside. Both multipliers must be finite
and positive. `--freeze-router` takes precedence and removes only the
MoE gate from the optimizer. The expert selection bias is separate.
Use `--legacy-unscaled-loop` when reproducing an old unscaled schedule.
Continue a checkpoint with its original groups and freeze settings.

**Experimental DistMuon for text SFT.** Start with a Mini Grain recipe
using one text-only `messages` stream. Select the tested HSDP 2×4 and EP4
layout explicitly with `--dp-shard 4 --ep 4`. Set the following
fields together on the existing `TrainConfig`. Keep QK clipping and
`vision_training` unset. This example matches the two base learning rates.

```python
candidate = {
    "optimizer_name": "DistMuon",
    "dist_muon_compile_ns": False,
    "freeze_params": ["vision_encoder"],
    "muon_lr": train.lr,
    "muon_momentum": 0.95,
    "muon_nesterov": True,
    "muon_ns_steps": 5,
    "muon_ns_dtype": "bf16",
    "muon_weight_decay": 0.01,
    "muon_min_ndim_size": 4096,
    "muon_scale_factor": 0.2,
    "muon_gather_mode": True,
    "muon_include_router": False,
}
train = train.model_copy(update=candidate)
```

An explicit `False` uses eager Newton–Schulz iterations. `True` compiles
them and accepts an optional Boolean `muon_ns_inductor_deterministic`
for that kernel. Omitting both controls preserves the previous optimizer
selection. Each expert and each gate/up projection in W13 has its own
complete matrix for normalization, iteration and scaling. Physical shards
do not define matrix boundaries. Other trainable parameters use AdamW.
Keep these settings and the original schedule when resuming. The candidate
cannot load a MuonAdamW optimizer state. RL and image SFT remain outside
this experiment.

To train only the connector within the vision stack, set
`train.vision_training` on the Grain AdamW message recipe. For example,
`vision-sft` accepts the following option.

```shell
--vision-training '{"backbone":{"freeze":true},"connector":{"lr_multiplier":0.25}}'
```

The connector receives one quarter of the scheduled base rate. Mini
places it inside the vision encoder. The layout can also describe a
separate projector. In SFT an omitted group remains trainable with a
multiplier of 1. Multipliers must be positive and finite. An explicit
freeze excludes a group from updates, optimizer state and clipping.
Use these controls independently of `freeze_params` and keep language
LR rules disjoint from the two vision groups. Changing groups starts
a new optimizer schedule. Resume a full Grain checkpoint with the same
settings. In RL, both vision groups remain frozen and requests to train
either group are rejected pending weight-publication verification.

For message SFT, `--freeze-vision-encoder` excludes the full tower and
its merger from optimizer updates. It is opt-in. A frozen tower still
participates in the forward pass. On a `vision-sft` stream you can set
`image_budget` as below. The window includes text, image markers and the
answer. The adapter rejects a whole sample if any view cannot fit while
preserving its aspect ratio.

```python
from titaninfra.config.data import ResolutionPolicy, StreamConfig
from titaninfra.data.multimodal.inkling2_image_budget import Inkling2ImageBudgetConfig

budget = Inkling2ImageBudgetConfig(
    min_side=40, max_side=4096, max_tokens_per_image=1024, max_tokens_total=2048
)
stream = StreamConfig(
    local="/data/messages.parquet", family="inkling2_loop", tokenizer_name="inkling2_loop",
    data_type="messages", pack_strategy="full_sample", add_bos_eos=False,
    resolution_policy=ResolutionPolicy(min_pixels=1, max_pixels=4096**2),
    image_budget=budget,
)
```

`StreamConfig.image_budget` is opt-in and defaults to `None`; leaving it unset
preserves existing stream serialization and encoding. It currently requires
Inkling 2 Mini `messages`, a non-`None` `resolution_policy`, and
`full_sample` packing without truncation. `Inkling2ImageBudgetConfig` defaults
to a 40–4096 pixel side range, at most 1,024 visual tokens per image and 2,048
across the sample. Its side bounds must stay in `[40, 4096]` and token limits
must be positive. The whole packed sample budget includes text, image markers,
visual cells and the answer; a sample is rejected if its images cannot fit in
the remaining prompt space while preserving aspect ratio.

[RL preparation](rl.md#inkling-2-mini-experimental) uses the same floating-point conversion. Text rollout is experimental; image rollout remains gated.

The [Mini training recipe](../../examples/inkling2_loop.py) uses the dedicated `inkling2_loop/Mini` family. The [released checkpoint](https://huggingface.co/thinkingmachines/Inkling-2-Mini) has 24 physical layers. Layers 6–17 share weights across three fixed passes. Each pass starts from the same prefix; passes two and three read the previous pass through separate Q, K, V, and MLP gates. This gives 48 layer visits per token, one final cross-entropy loss, and gradients through all three passes. `thinking_intent.effort` sets a reasoning prompt; the checkpoint configuration sets the pass count.

Run the [converter](../../scripts/tools/convert_inkling2_loop.py) in a separate `transformers==5.25.0` environment. It keeps the original FP32 scales while decoding NVFP4 experts in the first 20 layers and MXFP8 experts in the last four. The floating-point HF directory includes the vision tower, tokenizer, chat template, and processor. `mtp.safetensors` contains a separate drafter. Use new or empty directories outside the input trees for conversion and export.

```bash
hf download thinkingmachines/Inkling-2-Mini --revision 5703cc202c340ac1bfcaa761345d5fd4cfc1d21c --local-dir /models/mini-raw
python scripts/tools/convert_inkling2_loop.py /models/mini-raw /models/mini-hf
```

### Read-only Grain data check

The maintained Mini recipe uses `train.seq_len=32768` for scratch training,
continued pretraining, text SFT, vision SFT and data preflight. It derives the
mesh from the `torchrun` world size. On eight ranks, fresh Mini jobs use
one eight-way shard group and EP8 at all sequence lengths. Each rank
owns 16 complete experts per MoE layer. For the historical two-group
layout use `--dp-shard 4 --ep 4`. To reproduce an eight-way shard group
with EP4 use `--dp-shard 8 --ep 4`. Other sizes default to one full-world group. Use
`--dp-shard` and `--ep` for explicit overrides. EP must divide both the shard
degree and the 128 experts. The historical four-rank pretraining and SFT
defaults are EP2 and EP4 respectively. Replicated vision SFT requires
`--freeze-vision-encoder` or explicit `--vision-training` controls.

With `global_batch_size=-1`, Grain derives the initial input budget from
sequence length, DP width, local batch size and pipeline microbatches. For
Mini at 32K with one row per rank, four ranks target 131,072 real input
tokens and eight ranks target 262,144. EP shares those ranks and contributes
no additional data replicas.

Restoring a Grain cursor reuses its saved target. An explicit
`--global-batch-size` must reproduce that target. In the 32K CPU/Gloo
check, restoring one DP8 cursor on 1, 2, 4 and 8 ranks yielded the same
21 packed rows, 255,339 inputs and 53,760 labels. The four layouts used
21, 11, 6 and 3 accumulation waves respectively. Full DCP continuation
still requires a compatible model and optimizer topology.

On `--resume-step`, a sealed Grain checkpoint supplies the width, budget
policy and optional trim alignment. Explicit values must agree. At the same
DP size the recipe also inherits the saved shard and EP degrees when present.
Older eight-rank checkpoints without a mesh hint retain the two-group default.
Specify the original `--dp-shard` and `--ep` for a custom legacy run. For an
unsealed 2,048-token checkpoint, pass `--seq-len 2048` explicitly.

For ordinary Mini AdamW SFT, `--grain-trim-alignment 128` opts into trimming
the padding shared by all ranks at the end of each microbatch. The alignment
must be a multiple of 128, divide `seq_len` and be divisible by `loss_num_chunks`.
Use one row per rank and block-causal FlexAttention. Each rank derives the
same rounded width from the full plan, including ranks with an empty row.
The plan, data cursor and global loss and routing counts stay fixed. Changed
execution shapes can affect floating-point results. Compare
`grain/window_slots` and `grain/window_executed_slots` alongside effective
input and supervised token throughput. Omit the option for full-width
execution on a fresh run.

For fused Grain AdamW, `train.adamw_moment_cpu_offload_fraction` or
`--adamw-moment-cpu-offload-fraction` sets the share of local first and
second moments held in pinned host memory. The range is 0 (default, all
on device) to 1 (all on host). Each optimizer rounds up to whole parameters,
including the separate loop group. Leave FSDP CPU offload disabled. Start
with the smallest share that fits. Check host memory and step time as
the GPU reads and writes those moments over the host link. For large
tensors append `pinned_max_round_threshold_mb:1` to `PYTORCH_ALLOC_CONF`
before launching. A new process uses the configured fraction for that run.

From the repository root, point `--hf-path` at the local Mini tokenizer and `--data` at a local Grain source. `--check-data` runs `check_streams()` with the launched CPU ranks using Gloo. Omit `--output`. `--resume-step` is unavailable during preflight.

Preflight needs only the tokenizer and data. It builds the training recipe’s TorchTitan `Trainer.Config`, creates the tokenizer and data loader from it, and binds the training steps and warmup to the loader’s actual per-step token budget. The recipe checks context length, EP settings and expert bias freezing; an over-limit `--seq-len` fails before the first batch.

The following small previews explicitly use 2,048 tokens. Omit
`--seq-len 2048` to preview the 32K training recipe on its actual data.

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 torchrun --standalone --nproc-per-node=4 examples/inkling2_loop.py pretrain --check-data --hf-path /models/mini-hf --data /data/text.jsonl --seq-len 2048
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 torchrun --standalone --nproc-per-node=4 examples/inkling2_loop.py sft --check-data --hf-path /models/mini-hf --data /data/chat.jsonl --seq-len 2048 --grain-budget-policy cumulative
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 torchrun --standalone --nproc-per-node=4 examples/inkling2_loop.py vision-sft --check-data --hf-path /models/mini-hf --data /data/vision-chat.jsonl --seq-len 2048 --grain-budget-policy cumulative
```

For a complete RecordV1 bundle, pass its directory (e.g. `--data /data/vision-chat.lance`) containing `manifest.json`. The check inherits `stream_id` and `split`.

When converting a raw file, pass its stream ID explicitly to reproduce the shuffle order with the same seed and recipe. For example, the check uses `vision-chat.jsonl` for `/data/vision-chat.jsonl`, while conversion defaults to `default`.

```bash
python -m titaninfra.data.grain_cli convert /data/vision-chat.jsonl /data/vision-chat.parquet --stream-id vision-chat.jsonl
```

The example uses `sft_mask_mode="auto"`: positive assistant message weights become 1 and zero stays zero. Explicit block weights still scale content. EOS inherits the resolved message weight.

- `scratch` and `pretrain` check 20 steps of `text` with `hard_truncate`. Mini has no BOS and appends EOS `200006` once per document. `sft` checks 15 steps of text-only `messages` with `full_sample`; each conversation must fit in `seq_len + 1` tokens before shifting.
- `vision-sft` checks 15 steps of `full_sample` image conversations. Use local Parquet or Lance with `messages`: include a user `image` block with binary `source.type="bytes"` and raw image bytes in `source.data`, a text prompt and an assistant reply. JSONL is text-only. Allow room for the expanded image positions before shifting. Compare `images` (image occurrences) with `image_tokens` (expanded image positions). Image positions count toward `inputs` and stay masked. `labels` counts valid targets; `weight` sums their effective weights.
- Choose a sequence length divisible by 8. The default `exact` policy requires the resolved budget of real, non-padding inputs each step. The four-rank example at 2,048 targets 8,192 per step: 163,840 over 20 steps or 122,880 over 15.
- Both `sft` and `vision-sft` support [cumulative budgeting](data.md#choose-a-budget-for-your-data) in training and preflight. They read across epochs (`infinite`) for the requested number of updates. The four-rank preview at `seq_len=2048` targets 122,880 inputs. After each completed step `g`, cumulative inputs `A` must satisfy `-1024 <= A - g*8192 < 1024`. Each rank’s actual counts must match its plan.
- Rank 0 prints JSON with zero-based `step`, per-rank `inputs` and valid `labels`, and `coordinates`. The final report includes `check_data`, `dp`, `ep`, `steps`, total `inputs`, valid `labels` and `weight` (summed loss weights, or the valid-label count for unweighted data).

The final report includes the resolved `dp`, `dp_shard` and `ep`. Preflight does not start `Trainer`, load model weights or restore DCP checkpoints. GPU training and expert communication require separate validation.

For normalized text and image conversations, use separate new RecordV1 directories for the four-rank Grain checks. Multimodal Parquet/Lance messages use binary image bytes in `source.data` with `source.type="bytes"`; JSONL is text-only.

```bash
python -m titaninfra.data.grain_cli convert /data/chat.jsonl /data/chat.parquet --stream-id chat.jsonl
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 torchrun --standalone --nproc-per-node=4 examples/inkling2_loop.py sft --check-data --hf-path /models/mini-hf --data /data/chat.parquet --grain-budget-policy cumulative
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 torchrun --standalone --nproc-per-node=4 examples/inkling2_loop.py vision-sft --check-data --hf-path /models/mini-hf --data /data/vision-chat.parquet --grain-budget-policy cumulative
```

The `--check-data` run checks Grain input and budget accounting only. Use the [Grain DCP guide](#grain-dcp) for supported training layouts and resume requirements.

## 4. CPT: mix text and messages

Run `python examples/api_tour.py` from the repository root to preview the configuration. The [API tour](../../examples/api_tour.py) returns `(model, train, streams)` from `build_config()`. Only `--train` starts CPT. `--model-dir` supplies the initial HF weights and tokenizer.

```bash
torchrun --standalone --nproc-per-node=4 examples/api_tour.py --train --text /data/raw/pretrain.jsonl --messages /data/raw/sft.parquet --model-dir /models/Qwen3-8B --output /outputs/cpt-qwen3-8b
```

Use raw files or complete RecordV1 directories independently for `--text` and `--messages`. Raw stream IDs default to `text` and `messages`, respectively. Trainer inherits each bundle’s `stream_id` and `split` from its manifest, so you can rename the directory. IDs must be unique within the training group. To reproduce the raw shuffle order with the same seed and recipe, pass `--stream-id text` and `--stream-id messages` to the respective `grain_cli convert` calls.

This Grain path uses dense Qwen3 Flex with world DP. CPT loads `qwen3/8B` HF weights from `/models/Qwen3-8B`. Set `tokenizer_path` to a compatible fast tokenizer with a valid EOS and a chat template. BOS is optional.

The stream IDs are `text` and `messages`. Export fails on a content or identity mismatch against the original stream. To use the bundles, change only each `local` to the full `text.parquet` or `messages.jsonl` directory, respectively.

JSONL `text` gets one final EOS and an optional initial BOS per document, with no markers at cuts. Parquet `messages` keeps whole conversations with native template boundaries, automatic masking and message weights. Weights scale the loss numerator; valid labels determine the denominator. `proportion=0.7/0.3` mixes packed rows with explicit `steps=1000`. Each update requires `8 × 4096 = 32768` real shifted inputs. Every cumulative target must hit a legal row boundary; short rows can prevent alignment. Resume with matching recipe, budget, tokenizer and data identity.

When mixing streams with explicit `steps`, Grain probes on demand. If it draws a positive-weight stream and finds no usable records in the entire stream for that epoch, planning stops. Use the reported stream ID, epoch and exclusion counts by reason to check record format and encoded length. Individual exclusions, normal exhaustion after valid records, and streams not yet drawn do not trigger this error.

On resume, Grain rejects a legacy replay anchor that disabled a positive-weight stream before it emitted any row in that epoch. Check the exclusion counts and the original data and tokenizer settings. Resume from a verified checkpoint before the exclusion, or start a new run if the recipe or data changed. Keep the original checkpoint intact. An epoch reset can erase this evidence; check earlier run logs too.

For a separate finite variant, use `repeat=2.0` for text and `repeat=1.0` for conversations, remove both proportions and omit `steps` when constructing a new `TrainConfig`. Check cuts as in §3.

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
