# Native RL (GRPO)

[简体中文](../zh-CN/rl.md) · [README](../../README.md) · [API reference](api.md) · [Training](training.md)

**New in 1.2.0.** TitanInfra ships its first native RL module: a message-centric,
strictly synchronous GRPO trainer. It is a standalone public API under
`titaninfra.rl` — it reuses the same `ModelConfig` and `TrainConfig` as
Pretrain/SFT/CPT, but it has its own trainer facade and its own rollout/update
runtime. The root `titaninfra` package does not re-export RL names, and there is
no separate pip extra: RL ships in the same package.

```python
from titaninfra.rl import RLConfig, RLTrainer, RLResult, GRPOConfig
```

This release is intentionally narrow. It replaces the legacy externally backed
RL engine with one native, fully typed recipe surface whose supported matrix is
stated explicitly below. Dedicated guards reject invalid combinations, but a
successfully constructed recipe is not evidence that an undocumented feature is
supported.

## Quick Start

Two complete recipes live in the repository:

| Recipe | What it demonstrates |
|---|---|
| [examples/rl/kimi_math.py](../../examples/rl/kimi_math.py) | Minimal GRPO run: small groups from GSM8K-style math prompts, a frozen-policy preflight, and the full strict-native consistency configuration. |
| [examples/rl/kimi_openmath16.py](../../examples/rl/kimi_openmath16.py) | Wider recipe: larger sibling groups and concurrent rollout groups, chunked lm_head+loss, preflight and periodic frozen-policy evaluation, and opt-in diagnostics. |

Both expose a no-argument `build_config()` factory. Importing either example or
calling `build_config()` performs no I/O, starts no servers, and touches no GPU;
it only constructs and validates the frozen `RLConfig`. This is the supported CPU
path: **on a CPU-only machine you can construct and validate configurations,
nothing more.** Real training requires GPUs (see the support matrix and the
runtime environment below).

```python
from examples.rl.kimi_math import build_config

config = build_config()  # recipe parameters: dump folder, server URL, ...
trainer = RLTrainer(config=config, hf_ckpt_path="/models/Kimi-VL-A3B")
result = trainer.run()
```

Constructing `RLTrainer` has no side effects; `run()` validates the recipe,
provisions the Monarch runtime, runs the strictly synchronous step loop, and
returns an `RLResult` with `stage="rl"`,
the checkpoint/run directories, the manifest path, the number of committed
optimizer updates, and the final policy version. Each run also writes a
resolved-config record and a manifest with per-step accepted/excluded/pending
closure and failure accounting into the run directory.

## Configuration shape

`RLConfig` is the single root recipe. `RLConfig.model` and `RLConfig.train`
are the exact same `ModelConfig`/`TrainConfig` classes used by Pretrain, SFT,
and CPT — there are no RL-specific copies and no field translation. The
remaining sections are small frozen Pydantic models (`extra="forbid"`), so a
misspelled or unsupported field fails at construction time:

| Section | Purpose |
|---|---|
| `algorithm` (`GRPOConfig`) | Group size, prompts per update, clipping, `kl_coef`, advantage normalization, loss reduction. |
| `environment` (`FunctionEnvConfig`) | Trusted import paths for the prompt dataset and the rollout function, plus turn/token budgets. |
| `rubric` (`FunctionRubricConfig`) | Trusted import path of the reward function. |
| `rollout` (`RolloutConfig`) | Sampling point, prompt/response token budgets, logprob mode, seed. |
| `resources` (`MonarchConfig`) | Trainer/generator GPU counts, rollout workers, concurrency, device ids, optional co-location. |
| `generator` (`VLLMConfig`) | The native vLLM generate server: URL, sampling mirror, server context, prefix caching. |
| `weights` (`VLLMWeightConfig`) | Weight-transfer backend and dtype between trainer and generator. |
| `schedule` (`SyncConfig`) | Strictly synchronous schedule marker and empty-step budget. |
| `stability` (`StabilityConfig`) | Consistency-gate mode and thresholds (recipe must state them explicitly). |
| `rollout_test` / `evaluation` | Optional frozen-policy preflight and periodic fixed-sample evaluation; `None` by default. |
| `diagnostics` (`DiagnosticsConfig`) | Optional heavy artifacts; scalar metrics and sample identity are always recorded. |

## Functional environment and rubric

The environment is functional, not class-based: a trusted dataset import path
yields `Sample` records (messages plus metadata), and a trusted rollout function
turns each sample into a single-turn completion. The rubric is a trusted reward
function import path that scores each rollout. Both are plain
`module:attribute` import paths validated against a strict pattern, so a recipe
names its code explicitly and the resolved config records it.

`environment.max_turns` must be `1`: the environment is strictly single-turn in
this release. Multi-turn loops, tool-use agent trajectories, and environment
state are out of scope.

`environment.dataset_mode` defaults to `stream`: each update consumes new prompts
and resume skips the persisted unique-sample cursor. Explicit `fixed_batch`
instead reuses one unique `num_prompts_per_step` batch with fresh rollouts on
every update; resume does not skip that fixed set. `num_prompts_per_step ×
group_size = train.global_batch_size`. Reusing prompts with fresh generations is
not the same as replaying old completions off-policy. Fixed-batch mode is a
train-fit/overfit diagnostic, and its preflight uses exactly the same batch size.
The OpenMath `build_config()` selects 16 fixed prompts with 16 generations each;
an independent held-out evaluation requires a disjoint set of problem IDs.

## Message, token, and logprob path

RL is message-centric end to end. Prompts are rich TitanInfra messages; the
`renderer` records the native family template (`kimi_vl`) and shares the native
SFT prompt-rendering contract. Completion token IDs and behavior logprobs remain
the original generated values: the training-sample bridge never reconstructs
them from decoded text. Token budgets are enforced on both the training path (`train.seq_len` covers
`max_prompt_tokens + max_response_tokens`) and the server path (the vLLM server
context must cover the same budget).

The only supported sampling point is `temperature=1, top_p=1, top_k=0` with
processed logprobs, enforced identically on the rollout config and the vLLM
server config. Token provenance is retained explicitly, and processed behavior
logprobs are not assumed to be bitwise-identical to trainer-recomputed values;
the optional ULP observer measures that difference. The GRPO loss is computed
from training-side logits over the original tokens, with behavior logprobs,
advantages, and loss masks aligned per token.

## Runtime: Monarch, vLLM, NCCL weights, and DCP transactions

The runtime has two sides on the same NCCL world:

- **Trainer side.** The model trains under FSDP with expert parallelism; the
  supported topology is TP=PP=CP=1 with EP=2 (two ranks) or EP=4 (four ranks).
  Each committed optimizer update closes a synchronous transaction: rollouts
  quiesce, the trainer publishes the updated weights to every vLLM replica over
  NCCL (`weights.backend="nccl"`, bfloat16 transfer), each replica verifies the
  published version, and a born-fresh probe rollouts against the served weights
  before any behavior rollout is admitted at the new policy version.
- **Generator side.** One single-GPU vLLM replica per generator GPU serves
  rollouts through a native generate-server interface. In the default static
  schedule, trainer and generator GPUs are disjoint sets.
- **Checkpoints.** Every committed update also writes a DCP checkpoint. Resume
  is designed as a committed barrier: `train.ckpt_interval` must be `1` and
  `train.async_checkpoint` must be `"disabled"`. Resume compatibility remains a
  validation boundary; two-rank to four-rank optimizer resharding is not supported.

## Support matrix

This table is the supported scope of the 1.2.0 RL release, not a promise about
other combinations:

| Dimension | Supported in this release |
|---|---|
| Model | `kimi_k2_7/Kimi-VL-A3B` (pinned upstream configuration) |
| Parallelism | TP=PP=CP=1; EP=2 or EP=4 over FSDP |
| Topology | Static disjoint trainer/generator GPUs by default; 4-trainer + 4-generator co-location is **opt-in** (`resources.colocate_generators=True`) |
| Algorithm | Synchronous, single-turn GRPO |
| Optimizer | AdamW with fp32 master weights and fp32 optimizer state |
| Loss | `kl_coef=0`, `loss_reduction="token_mean"` |
| Sampling | `temperature=1`, `top_p=1`, `top_k=0` |
| Consistency | `stability.mode="strict_native"` only |
| Checkpoints | `ckpt_interval=1`, `async_checkpoint="disabled"` |

Anything else — multi-turn or agentic training, prefill/decode (PD)
disaggregation, asynchronous RL schedules, other models, and other optimizers —
is **outside this release's validated support**. Do not infer support from a
successfully constructed config. We also do not promise any convergence speed or
performance level; the public recipes are bounded configurations for exercising
the contract.

## Expert replay (experimental, off by default)

`GRPOConfig.expert_replay` captures and can replay the MoE routed-expert
decisions vLLM returns, pinned to the `kimi_k2_7/Kimi-VL-A3B` architecture.
This is strictly experimental, defaults to disabled, and requires prefix
caching on the generator. Do not build production workflows on it.

## Diagnostics boundaries

Training scalar metrics and sample identity are always recorded and cannot be
switched off. Everything heavier is opt-in through `DiagnosticsConfig`:

- `record_rollouts` persists the complete raw rollout JSONL (full text, token
  ids, behavior logprobs). It is off by default and the file is never created
  unless requested.
- Weight ULP evidence against the served weights is sampled per tensor with a
  bounded sample size; it is evidence about the transfer, not a bitwise parity
  certificate.
- `logprob_ulp` recomputes per-token logprobs from existing training logits for
  ULP diagnostics; it does not change training math.
- Chunked lm_head+loss (`num_loss_chunks > 1`) bounds activation memory while
  preserving global token-mean normalization; chunking is not a bitwise parity
  claim.
- Periodic frozen-policy evaluation reports rewards with a bootstrap interval
  on a fixed sample snapshot. It is train-fit evidence under the current
  policy, not held-out generalization, and it never advances the training data
  cursor.

## Runtime environment

RL runs need the full GPU dependency stack:

- The public [Dockerfile](../../Dockerfile) provides the verified base runtime:
  CUDA 13.2 + cuDNN on Ubuntu 24.04, Python 3.12, and the pinned TorchTitan
  revision `3f967b109edc0c3653fd5a7c82152636a0cb6cdd` (verified to include the
  upstream `torchtitan.rl` package and native LoRA checkpoint type mapping).
- [docker/titaninfra-full.Dockerfile](../../docker/titaninfra-full.Dockerfile)
  defines the complete upstream GPU environment on top of that base: PyTorch
  2.15, vLLM 0.33.x, torchmonarch 0.7.0, DeepEP, FlashMLA, and MosaicML
  Streaming. That image is a build definition; building it and verifying it on
  your own GPUs is the operator's responsibility — the repository does not
  publish a prebuilt or pre-verified image.
- There is no RL pip extra. Do not install additional extras; use the same
  `pip install --no-deps -e ".[data]"` flow as Pretrain/SFT/CPT and provision
  vLLM and torchmonarch from the full Dockerfile definitions.

See the [API reference](api.md) for the shared `ModelConfig`/`TrainConfig`
fields and the [training guide](training.md) for the common checkpoint/export
workflow.
