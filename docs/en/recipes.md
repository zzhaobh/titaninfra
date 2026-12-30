# Training Inkling-2-Mini and Kimi-VL with Python recipes

After [installation](../../README.md#installation), choose one entry point and edit its paths and typed settings. Each row below is an independent DistMuon candidate. End-to-end GPU validation is pending. The rates are starting values, with no measured speed or quality advantage implied.

| Recipe | GPU allocation | Training plan | Matrix `muon_lr` | AdamW `lr` |
| --- | --- | --- | --- | --- |
| [Mini pretraining or CPT](../../recipes/inkling2_mini/pretrain.py) | 8 trainers | 20 steps, 5 warmup | `1e-5` | `1e-5` |
| [Mini image SFT](../../recipes/inkling2_mini/sft.py) | 8 trainers | 15 steps, 3 warmup | `5e-6` | `5e-6` |
| [Mini text GRPO](../../recipes/inkling2_mini/grpo.py) | 8 shared | 2 scheduled steps, no warmup | `5e-6` | `1e-6` |
| [Kimi-VL image SFT](../../recipes/kimi_vl/sft_dist_muon.py) | 4 trainers | One admitted pass, no warmup | `5e-6` | `1e-6` |
| [Kimi-VL Geometry3K GRPO](../../examples/rl/kimi_geometry3k_dist_muon.py) | 4 trainers + 4 separate generators | 2 scheduled steps, no warmup | `5e-6` | `1e-6` |

Set both rates independently in the `DistMuonConfig` passed as `train.optimizer`. With `muon_include_router=False`, trainable routers use AdamW. Mini applies a 0.5 multiplier to matching shared loop layers in both groups. For example, Mini GRPO uses `2.5e-6` and `5e-7` on those layers before scheduling. Check the effective group rates after the cosine scheduler runs. Each stage has its own optimizer and schedule.

## Inspect and launch

Import the recipes on CPU to inspect their preview allocations without loading data or weights. Import configuration types from `titaninfra.config`. Inside the launch block, use `from titaninfra import OfflineTrainer` for Grain or `from titaninfra import RLTrainer` for GRPO. Start training with `.run()`.

```python
from recipes.inkling2_mini.sft import train as mini
from recipes.kimi_vl.sft_dist_muon import train as kimi
from examples.rl.kimi_geometry3k_dist_muon import config

for train in (mini, kimi, config.train):
    print(train.optimizer.muon_lr, train.optimizer.lr, train.freeze_params)
```

Omit `train.data_loading` in new recipes. Ordinary training defaults to Grain. Existing explicit `"streaming"` settings remain valid. GRPO receives rollout batches directly. Use a fresh persistent output directory per experiment. From the repository root, run one command with the allocation above. The [launcher](../../scripts/tools/launch_multinode.sh) starts one process per GPU for Grain. For GRPO it starts one controller and Monarch places the workers.

```bash
bash scripts/tools/launch_multinode.sh recipes/inkling2_mini/pretrain.py
bash scripts/tools/launch_multinode.sh recipes/inkling2_mini/sft.py
bash scripts/tools/launch_multinode.sh --controller recipes/inkling2_mini/grpo.py
bash scripts/tools/launch_multinode.sh recipes/kimi_vl/sft_dist_muon.py
bash scripts/tools/launch_multinode.sh --controller examples/rl/kimi_geometry3k_dist_muon.py
```

## Mini inputs and limits

Follow [weights and inputs](../../recipes/inkling2_mini/README.md#weights-and-inputs) to set `hf` to the converted weights. GRPO also needs the matching original snapshot at `raw` and the cached OpenMath shard. The examples target one host with EP8. The [Mini layout checks](config.md#mini-distmuon) also cover two groups of four with EP4 for Grain. The GRPO script requires exactly eight GPUs on one host.

Keep `freeze_params=["vision_encoder"]`, GPU-resident parameters, standard EP and block-causal FlexAttention. These examples use BF16 compute, FP32 master weights and eager BF16 Newton–Schulz. Mini uses BF16 optimizer state for Grain and FP32 for GRPO.

- **Text pretraining** reads one local JSONL stream with a `text` field. The exact, strict budget requires 16 × 2,048 input tokens per step. With `initial_weights=None`, HF supplies only the tokenizer. The frozen vision stack remains untrained, so use a pretrained visual stack for image SFT.
- **SFT** reads one local Parquet stream of complete conversations with image blocks. Omit `resolution_policy` for text-only Parquet. Grain targets 16 × 2,048 input tokens per step cumulatively and can repeat the stream. Both Grain recipes fix the expert selection bias and disable shuffling. Grain sizes the worker pools automatically.
- **GRPO** accepts text rollouts only. Each step draws four prompts with four replies each. The eight distinct prompts in `hard_math` cover two draws. Change `environment.dataset` before increasing the horizon. The colocated vLLM memory target is 45% per GPU. Verify committed updates since a draw can yield no eligible actions.

## Kimi-VL inputs and limits

Set `hf` to the local Kimi-VL-A3B-Instruct snapshot. Grain uses its `tiktoken.model`, `tokenization_moonshot.py` and `tokenizer_config.json`. Keep [HSDP 2 × 2 and EP2](config.md#kimi-vl-distmuon) with TP, PP and CP set to one. Both scripts freeze the expert selection bias and `vision_encoder`, including its projector. Keep standard EP, native MLA with block-causal FlexAttention and native QK-Clip. Leave `muon_qk_clip_tau` unset. Both use FP32 master weights and optimizer state with eager BF16 Newton–Schulz. Leave LoRA and CPU offload disabled.

- **SFT** uses one local Parquet stream. Each row contains user text and PNG image blocks followed by an assistant text reply. Keep manual masks, `full_sample`, `ResolutionPolicy()` and no extra BOS/EOS. Overlong conversations are excluded whole. With `repeat=1`, `cumulative` and `strict`, omit `steps`. Grain derives the horizon at a target of 8 × 2,048 input tokens per update.
- **Geometry3K GRPO** reads the local snapshot at `snapshot`, draws four training questions with four replies each and evaluates 300 validation questions before training and every two steps. Keep synchronous single-turn image requests, whole-batch token-mean loss and NCCL publication. Preserve the vision tower and projector during vLLM sleep. Keep route replay, TIS and packed trimming off.

## Checkpoints and historical controls

Mini pretraining, SFT and GRPO save every 10, 5 and 1 steps respectively. Kimi-VL SFT saves every 10 steps and at the end. Its GRPO checkpoint interval is one step. Resume with the original optimizer, group rates, layout and full scheduler state. To change optimizers, load model weights into a fresh run. Check the next update against uninterrupted training.

For earlier Mini runs use [AdamW pretraining](../../recipes/inkling2_mini/pretrain_adamw.py), [AdamW SFT](../../recipes/inkling2_mini/sft_adamw.py) or [MuonAdamW GRPO](../../recipes/inkling2_mini/grpo_muon_adamw.py). Kimi-VL examples include [AdamW SFT with Grain](../assets/kimi_vl/train_sft.py) and [AdamW Geometry3K](../../examples/rl/kimi_geometry3k.py) with two trainers and one generator. These examples differ in workload or placement. For comparisons match the inputs, effective supervision, hardware and checkpoint cadence, then report quality separately from end-to-end throughput.
