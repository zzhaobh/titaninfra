# Inkling-2-Mini training recipes

Begin with one short run on the allocated GPUs, inspect
its evidence, then choose a larger workload. The profiles below are training
examples. They do not establish convergence or multi-host scaling.
[中文操作指南](../../docs/zh-CN/recipes.md)

| File | What to look for |
| --- | --- |
| [run.sh](run.sh) | Bash → [standard launcher](../../scripts/tools/launch_multinode.sh) → `torchrun`. One Grain worker per GPU or one GRPO controller. |
| [train.py](train.py) | Local asset checks, Grain preview, prompt inventory, training and fresh output protection. |
| [grain_config.py](grain_config.py) | Shared placement rules for continued pretraining and SFT. |
| [pretrain_config.py](pretrain_config.py) | Continued training from released weights on raw text with an exact input budget. |
| [sft_config.py](sft_config.py) | [Grain factory](../../examples/inkling2_loop.py), assistant supervision, frozen encoder, optimizer and trimming. |
| [grpo_config.py](grpo_config.py) | [GRPO factory](../../examples/rl/inkling2_mini_grpo.py), sampling, expert replay, diagnostics and workload size. |

## Plan the mesh before reserving GPUs

Run from the repository root with Python 3.9+ and Bash. The offline
`plan` command needs only the Python standard library. It prints JSON
for every possible **fresh start** in the requested range. Use `check`
with the training stack and data for tokenizer, loader and budget checks.
Size GPU memory separately in a short training run.
Use `bash recipes/inkling2_mini/run.sh sft --help` to inspect the options
offline. Put the action immediately after the stage so the launcher can
hide CUDA for a data check before starting workers.

```bash
R=recipes/inkling2_mini/run.sh
NNODES=2:4 NPROC_PER_NODE=8 bash "$R" pretrain plan --global-batch-size 48
NNODES=2:4 NPROC_PER_NODE=8 bash "$R" sft plan --global-batch-size 48
NPROC_PER_NODE=6 bash "$R" vision-sft plan --seq-len 32768 --trim
```

The first two commands give EP8 and two, three or four replicas. All
three layouts target 48 × 2,048 = 98,304 inputs per update. EP shares
the data ranks. Multiplying by EP again would overstate throughput by 8×.
With `--dp-shard 16` the two endpoints fit, but the three-pod group has
24 ranks and cannot form complete shards. Both the planner and the
elastic workers check intermediate sizes.

`--seq-len` defaults to 2,048 for these short Grain runs. Use multiples of
eight for the eight loss chunks or multiples of 128 with SFT `--trim`.
Pass the same arguments to `plan`, `check` and `train`. With a fixed
row count, a wider sequence increases both the budget and memory demand.
For GRPO use `grpo check` and the separate `--long-context` profile.

## 1. Prepare a matched pair of checkpoints

Follow [installation](../../README.md#installation) and the
[RL runtime guide](../../docs/en/rl.md#runtime-environment). Use a separate
`transformers==5.25.0` environment for conversion. Keep the original
packed checkpoint for vLLM. The trainer needs its converted floating-point
sibling. Set `ROOT` to a large writable volume.

```bash
export ROOT="$HOME/mini-training"
export TITANINFRA_INKLING2_RAW="$ROOT/mini-raw"
export INKLING2_HF="$ROOT/mini-hf"
export RUNS="$ROOT/runs"
mkdir -p "$ROOT" "$RUNS"
hf download thinkingmachines/Inkling-2-Mini \
  --revision 5703cc202c340ac1bfcaa761345d5fd4cfc1d21c --local-dir "$TITANINFRA_INKLING2_RAW"
python scripts/tools/convert_inkling2_loop.py "$TITANINFRA_INKLING2_RAW" "$INKLING2_HF"
```

Switch back to the training environment. GRPO uses one training shard
in the current Hugging Face cache. Skip the dataset download for Grain runs.

```bash
hf download nvidia/OpenMathInstruct-2 data/train_1M-00000-of-00003.parquet \
  --repo-type dataset --revision 469216e3f46f4dacf476b382e192485ea51a143e
export HF_HUB_OFFLINE=1
R=recipes/inkling2_mini/run.sh
```

Each `train` command needs a new output path. Keep space for full optimizer
state, at least two retained checkpoints and a checkpoint in progress.
`recipe.json` captures launch settings. Save the Git revision, environment,
data revision and hardware alongside it. Rollout logs may contain user data.

## Kubernetes and local launch

Invoke `bash recipes/inkling2_mini/run.sh ...` once per pod from an identical
checkout. Mount the same data, tokenizer and persistent output path on every
worker. Use homogeneous GPU counts. Avoid nesting a second `torchrun`.
The standard launcher sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`,
NCCL and local compiler caches before the workers start. Recipes disable
host-wide stale process and cache removal. Override `LOCAL_CACHE_ROOT`,
`NCCL_IB_HCA` and `NCCL_SOCKET_IFNAME` to match your environment.

| Input | How it is used |
| --- | --- |
| `PET_NNODES`, `PET_NODE_RANK` | Pod count and index. Fallbacks are `NNODES` / `NODE_RANK`, then pod-level `WORLD_SIZE` / `RANK`. Local default is one pod. |
| `PET_NPROC_PER_NODE` | Falls back to `CHOGORI_VGPU`, `NPROC_PER_NODE`, `GPUS_PER_NODE`, then visible CUDA count. Set explicitly for a CPU-only check. |
| `PET_MASTER_ADDR`, `PET_MASTER_PORT` | Also accept `MASTER_ADDR` and `MASTER_PORT`. Use a reachable leader address. Static mode (`ELASTIC=0`) uses the master port. Default c10d uses `RDZV_PORT` (29400 by default). |
| `JOB_ID` or `PET_RDZV_ID` | Use one unique value shared by all pods. Required for a node range. Multi-pod runs without an explicit ID disable retries. |

Example for a cluster that injects the leader and pod index. When the
platform already sets `PET_*`, those variables take precedence. Run each
command on every pod. Set the same distinct job ID per invocation.

```bash
# Fixed allocation. The platform supplies NODE_RANK, MASTER_ADDR and GPU visibility.
NNODES=3 JOB_ID=mini-preview-01 bash "$R" sft check --global-batch-size 48
NNODES=3 JOB_ID=mini-train-01 bash "$R" sft train --global-batch-size 48 --output "$RUNS/fixed"

# The scheduler creates and removes pods. torchrun reforms the worker group.
PET_NNODES=2:4 JOB_ID=mini-scale-01 MAX_RESTARTS=3 bash "$R" sft train \
  --global-batch-size 48 --steps 1000 --output "$RUNS/elastic"
```

- **Pretraining and SFT placement.** On each rendezvous the default shard width is
  `LOCAL_WORLD_SIZE`. EP is the greatest common divisor of the shard width
  and the model expert count. Replicas = `WORLD_SIZE / dp_shard`. With
  three four-GPU pods this gives 12 ranks, EP4 and three replicas.
  `--ep` alone also selects the shard width. Set `--dp-shard` separately
  to decouple the two. Shards must divide the active world at every size.
- **Update budget.** The default `--global-batch-size -1` uses initial world
  DP rows per update. Grain reuses the saved token budget after a resize.
  Set a positive row count for matched experiments and a fixed budget even
  before the first save. LR and warmup stay explicit.
- **Restart.** Preserve `JOB_ID`, input, output and config. Only the replica
  count may change on rejoin. Keep the leader reachable. Elastic restarts
  reload the latest full Grain checkpoint and can repeat uncommitted work.
  Before the first save they restart from the initial weights. Use a new
  output for a deliberate migration with `--resume-step`.
- **GRPO.** The current Monarch provisioner uses one host. The Mini factory
  accepts four or eight GPUs, with `--saturated` restricted to eight.
  Multiple pods fail before provisioning. The launcher reserves a single
  controller process and preserves the assigned GPU count separately.

## 2. Check supervision before training

### Continue pretraining on text

Use the converted floating-point weights and a local JSONL corpus with
one text document per row, for example `{"text":"A complete document."}`.
Choose enough real text to fill the schedule. The tokenizer adds BOS and
EOS to each document. Grain can split a long document across packed rows.
The exact, strict loader fails when it cannot fill the requested budget.

```bash
export PRETRAIN_DATA="$ROOT/corpus.jsonl"
bash "$R" pretrain check
bash "$R" pretrain train --output "$RUNS/pretrain"
# Repeat the same schedule from an intermediate checkpoint.
bash "$R" pretrain train --resume-step "$RUNS/pretrain/checkpoints/step-10" \
  --output "$RUNS/pretrain-resume"
```

The short profile uses 20 updates, AdamW at 1e-5, five warmup steps and
a 0.5 multiplier on shared loop layers. Eight initial data ranks at the
default width require 327,680 inputs over 20 updates. Check the reported
`inputs` against that target, then inspect `labels` and `weight`
separately. For a shortfall, increase the available text or reduce the
planned steps before launching. Only SFT supports tail trimming here.

### Supervise complete conversations

Set `SFT_DATA` to a local JSONL file with one conversation per row. For example

```json
{"messages":[{"role":"user","content":"What is 6 times 7?"},{"role":"assistant","content":"42"}]}
```

Use a real, varied dataset. The cumulative loader can revisit rows to fill
the budget, so a single example is useful only for inspecting the schema.

```bash
export SFT_DATA="$ROOT/chat.jsonl"
bash "$R" sft check
bash "$R" sft train --output "$RUNS/sft"
```

Check that `dp` matches the active world and that `labels` and `weight`
are positive. Each update targets global rows × 2,048 input tokens.
For example, eight rows × 15 updates target 245,760 inputs with
cumulative error in [−1,024, 1,024). Padding, masked
prompts and valid labels have different denominators. Review the rank
counts even when the total looks right.

For image conversations use [Parquet or Lance with binary image blocks](../../docs/en/training.md).
Inspect both image occurrences and expanded token counts. A frozen vision
encoder can still produce features. Its gradient policy and the label mask
are independent.

```bash
export SFT_DATA="$ROOT/vision.parquet"
bash "$R" vision-sft check
bash "$R" vision-sft train --output "$RUNS/vision"
```

## 3. Confirm that GRPO actually updates

This is an independent math run initialized from the same release. An SFT
output directory cannot substitute for a matched serving/training pair.

```bash
bash "$R" grpo check --record-routes
bash "$R" grpo train --record-routes --output "$RUNS/grpo"
```

The check validates the config, local asset markers and distinct prompt
inventory. It does not generate answers, allocate KV cache or prove that
the rewards vary. Each pair of GPUs contributes one prompt with four completions.
Eight GPUs give 16 slots per step. Check `manifest.json` → `step_results` → `optimizer_updated` and
`committed_version`. A fresh two-update run should commit versions 1 and 2.
Look for `resolved_config.json` and `rollouts.jsonl` beside the manifest.
Expert replay (R3) reuses sampled routes during training. `--record-routes`
also stores the large route tensors for later replay. Keep it off when
storage is tight and offline replay is unnecessary.

## 4. Resume the same schedule

Use an intermediate complete step, for example step 10 of 15 or step 1
of 2. Use the actual retained directory printed by the trainer. Keep the
input snapshot, budget, mesh, optimizer, flags and **total** steps fixed.

```bash
export SFT_DATA="$ROOT/chat.jsonl"
bash "$R" sft train --resume-step "$RUNS/sft/checkpoints/step-10" --output "$RUNS/sft-resume"
bash "$R" grpo train --record-routes --resume-step "$RUNS/grpo/checkpoints/step-1" \
  --output "$RUNS/grpo-resume"
```

Compare the next batch IDs, labels or action masks, effective token counts,
LR, loss, gradient norm and updated policy against the continuous run.
For RL verify the restored policy on the generators before attributing a
difference to training. A new rollout can change the sampled trajectory.
Use fixed actions and routes for a numerical comparison.

## 5. Scale after the short run

```bash
# Example on an eight-GPU host with two shard groups.
bash "$R" sft check --ep 4
bash "$R" sft train --ep 4 --output "$RUNS/sft-ep4"
bash "$R" grpo check --ep 4
bash "$R" grpo train --ep 4 --output "$RUNS/grpo-ep4"

# Compare with the untrimmed SFT baseline before extending the horizon.
bash "$R" sft check --trim
bash "$R" sft train --trim --output "$RUNS/sft-trim"
bash "$R" sft check --trim --steps 1000
bash "$R" sft train --trim --steps 1000 --output "$RUNS/sft-1000"

# Check capacity with two updates before scheduling 100.
bash "$R" grpo check --saturated
bash "$R" grpo train --saturated --output "$RUNS/grpo-wide"
bash "$R" grpo check --saturated --steps 100
bash "$R" grpo train --saturated --steps 100 --output "$RUNS/grpo-100"
```

The Grain preview reads the **whole** schedule. Long runs save every 50
Grain or 10 GRPO updates. Size data and storage first. The eight-GPU saturation profile
uses 32 prompts × 4 completions, a shared queue, packing and up to 64
concurrent requests. For 100 updates it requests 4,000 distinct training
prompts from 32,000 candidate rows. Filtering may exhaust the pool.
Increasing `scan_rows` changes the shuffled order. Recheck sample IDs
and keep a disjoint evaluation set.

| Change | Meaning | How to judge it |
| --- | --- | --- |
| LR, loop multiplier, clipping, warmup, frozen parameters | Changes the update | Inspect actual group LRs, trainable names, gradient norms and held-out quality. |
| Effort, response cap, temperature, group size | Changes the sampled data and advantages | Track length finishes, mixed-reward groups and eligible actions. |
| `--ep 4` | Four ranks per group, two replicas in the eight-GPU example | Keep global budget fixed. Compare rank tails, memory and gradient normalization. |
| `--trim` | Skip SFT padding rounded to 128-token tiles | Compare coordinates, labels, weights, planned and executed slots. |
| `--saturated` | Changes batch, sample pool, packing and concurrency together | Capacity experiment only. Isolate one variable for a speedup claim. |

## Debugging field notes

- **Responses hit the cap.** In one frozen Mini probe, eight questions × four
  siblings at temperature 0.5 all stopped naturally within 4,096 tokens at
  both effort 0 and 0.1. Both produced thinking blocks. Mean completion
  lengths were 801 and 517 respectively. Inspect actual stops before paying
  for `--long-context` (32,768 total, 16,384 response including thinking).
  A longer budget can prolong a reasoning loop.
- **No useful gradient.** Discard length-truncated trajectories before group
  normalization. Check if the remaining siblings all got the same reward.
  Inspect answer formatting and task difficulty before changing LR.
- **vLLM cannot admit a sequence.** An eight-GPU vLLM 0.35 run measured
  4.75 GiB of KV space at a 0.40 memory fraction versus 7.52 GiB needed
  for 8K. At 0.45 the engines reported 11.74 GiB each. Recheck capacity
  on every engine for your window, then measure load, backward and wake-up
  peaks. The same fraction may be insufficient for 32K.
- **Scores disagree.** Compare token IDs, image grids, positions, masks,
  versions, sampling support and R3 routes first. Verify document isolation
  in both local and global attention. Keep prefix caching and request
  isolation compatible with R3. Then inspect [MAE, K3, pooled ESS/N and
  ratio tails](../../docs/en/rl.md#train-and-rollout-precision). A single
  large ULP does not measure the effect on the update.
- **Throughput looks high.** Report generated tokens per rollout second,
  supervised or eligible action tokens per training second and valid
  update tokens per end-to-end second per GPU. Include skipped work and
  checkpoint time in the last denominator. Compare matched versions, seeds,
  inputs, diagnostics and warmup periods. Measure individual request speed
  from its own timestamps.
