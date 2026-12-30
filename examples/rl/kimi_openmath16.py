"""Harder, small MATH-source GRPO recipe for Kimi-VL-A3B.

The recipe uses 16 siblings per prompt. Stream mode consumes two new prompts per
update; explicit fixed-batch mode reuses all 16 prompts with fresh rollouts on
every update. Two bounded concurrent rollout groups and two single-GPU vLLM replicas are the default. The default token
budgets are 2048 prompt + 4096 response tokens inside an 8192-token training
and server context. A frozen-policy preflight rejects saturated data and a
length-truncation rate at or above 20% before the optimizer starts.

Diagnostics preserve raw training rollouts, per-rank training scalars, sampled
weight ULP evidence and opt-in per-token logprob ULP evidence. The default
``algorithm.num_loss_chunks=8`` uses upstream ``ChunkedLossWrapper`` to run
lm_head + GRPO loss on 1024-token chunks instead of materializing the full
8192 x vocab logits tensor. Global loss-token normalization and behavior
logprob/advantage/mask alignment are preserved; chunking is not a bitwise
parity claim.

Fixed evaluation uses a dedicated-iterator 16-problem snapshot before training,
every eight updates, and at the final version. By default, fixed-batch mode
reuses the same 16 problems for train-fit evidence. ``held_out_evaluation=True``
instead selects a disjoint, normalized-content-deduplicated window after the
training window in the same deterministic candidate pool.
The AdamW learning rate defaults to 1e-5 and stays constant
through ``min_lr_ratio=1.0``.

By default, two GPUs train with EP2 and two serve vLLM. Pass
``resources=ColocatedGPUConfig(gpus=4, trainer_gpus=2)`` to serve on all
four GPUs while keeping EP2. Use ``ColocatedGPUConfig(gpus=4)`` to share
all four GPUs with the EP4 trainer. Keep the trainer mesh fixed on resume.

For longer production runs, override train.ckpt_interval=10 and train.keep_latest_k=2.
Preserve the recipe cadence for acceptance and matched comparisons.
"""

from __future__ import annotations

import math

from examples.rl import math_env
from examples.rl.kimi_math16 import make_kimi_math16_convergence_config
from titaninfra.config import (
    ColocatedGPUConfig,
    DisjointGPUConfig,
    EvaluationConfig,
    FunctionEnvConfig,
    FunctionRubricConfig,
    RLConfig,
    RLDiagnosticsConfig,
    RolloutTestConfig,
)
from titaninfra.rl.rubrics.math import boxed_math_reward

OPENMATH_DATASET_PATH = "titaninfra.config:OpenMathDatasetConfig"

# Widened rollout budgets (see module docstring): the response budget grows
# from the measured 30.5%-truncation 640, and the server context length is
# pinned so prompt + response always fit the vLLM server and the training
# sequence length.
DEFAULT_MAX_PROMPT_TOKENS = 2048
DEFAULT_MAX_RESPONSE_TOKENS = 4096
DEFAULT_MAX_MODEL_LEN = 8192
# Cosine floor at 1.0 keeps the learning rate constant at its initial value;
# the 1e-7 cosine tail under-captures updates in bf16.
DEFAULT_MIN_LR_RATIO = 1.0
DEFAULT_LR = 1e-5
DEFAULT_ROLLOUT_TIMEOUT_SECONDS = None


def _strict_positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")
    return value


def _strict_nonnegative_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def _validate_min_lr_ratio(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"min_lr_ratio must be a number, got {value!r}")
    ratio = float(value)
    if math.isnan(ratio) or math.isinf(ratio):
        raise ValueError(f"min_lr_ratio must be finite, got {value!r}")
    if not 0.0 <= ratio <= 1.0:
        raise ValueError(f"min_lr_ratio must be within [0, 1], got {value!r}")
    return ratio


def _validate_lr(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"lr must be a number, got {value!r}")
    lr = float(value)
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError(f"lr must be finite and positive, got {value!r}")
    return lr


def _validate_rollout_timeout(value: float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"rollout_timeout_seconds must be a number or None, got {value!r}"
        )
    timeout = float(value)
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError(
            f"rollout_timeout_seconds must be finite and positive, got {value!r}"
        )
    return timeout


def build_config() -> RLConfig:
    """Build the fixed-batch OpenMath recipe with neutral artifact roots and no I/O."""
    return make_kimi_openmath16_config(
        dump_folder="/outputs/openmath-rl",
        ckpt_subdir="/outputs/openmath-rl-checkpoints",
        fixed_batch=True,
    )


def make_kimi_openmath16_config(
    *,
    dump_folder: str,
    ckpt_subdir: str,
    base_url: str = "http://127.0.0.1:18091",
    expert_replay: bool = True,
    max_response_tokens: int = DEFAULT_MAX_RESPONSE_TOKENS,
    max_prompt_tokens: int = DEFAULT_MAX_PROMPT_TOKENS,
    max_model_len: int = DEFAULT_MAX_MODEL_LEN,
    min_lr_ratio: float = DEFAULT_MIN_LR_RATIO,
    lr: float = DEFAULT_LR,
    num_prompts_per_step: int | None = None,
    max_concurrent_rollout_groups: int | None = None,
    rollout_timeout_seconds: float | None = DEFAULT_ROLLOUT_TIMEOUT_SECONDS,
    num_loss_chunks: int = 8,
    fixed_batch: bool = False,
    held_out_evaluation: bool = False,
    dataset_seed: int = 0,
    evaluation_samples: int | None = None,
    evaluation_interval: int = 8,
    resources: ColocatedGPUConfig | DisjointGPUConfig | None = None,
) -> RLConfig:
    """Build the bounded 32-update hard-math recipe with rollout preflight.

    Args:
        dump_folder: run artifact directory (the facade creates a fresh
            ``rl_run_*`` directory below it).
        ckpt_subdir: checkpoint subdirectory under ``dump_folder``.
        base_url: root URL of the native vLLM generate server.
        expert_replay: replay the rollout's expert IDs during training.
        max_response_tokens: per-completion output budget, set on both
            ``rollout.max_response_tokens`` and ``generator.max_tokens``.
        max_prompt_tokens: prompt budget recorded on
            ``rollout.max_prompt_tokens``.
        max_model_len: vLLM server context length, set on
            ``generator.max_model_len`` and ``train.seq_len``. It must cover
            ``max_prompt_tokens + max_response_tokens`` so the rollout budget
            never exceeds the training/server context. The value stays on the
            generator config — it is a server property, not a rollout
            sampling parameter.
        lr: initial AdamW learning rate. Defaults to ``1e-5``; combined with
            the default ``min_lr_ratio=1.0`` it remains constant.
        min_lr_ratio: cosine learning-rate floor relative to the initial lr.
            The default ``1.0`` keeps the learning rate constant (the 1e-7
            cosine tail under-captures updates in bf16).
        num_loss_chunks: sequence chunks for upstream chunked lm_head + loss.
            The default 8 avoids materializing full 8192-token logits.
        resources: Four-GPU placement. The default uses two trainers and
            two dedicated generators. A shared placement runs four generators
            and sleeps them during training. Explicit resource settings
            override the recipe's device order, timeouts and concurrency.
        num_prompts_per_step: independent prompts per optimizer update. The
            default derives 2 for stream mode and 16 for fixed-batch mode.
        fixed_batch: opt into one unique 16-prompt set reused with fresh
            rollouts on every update. False preserves the stream/cursor path.
        held_out_evaluation: when True, evaluate on the disjoint window directly
            after the training window in the same seeded, content-deduplicated
            candidate pool. False preserves the existing train-fit evaluation.
        dataset_seed: deterministic selection seed shared by the training and
            evaluation windows (the held-out window stays disjoint through its
            offset, not through a different seed). Default 0 preserves the
            original recipe.
        evaluation_samples: fixed evaluation prompt count. The default keeps
            the original recipe (``num_prompts_per_step`` in fixed-batch mode,
            else 16); an explicit value must stay divisible by
            ``num_prompts_per_step`` (the root config enforces it).
        evaluation_interval: committed optimizer updates between two
            frozen-policy evaluations (default 8, the original recipe).
        max_concurrent_rollout_groups: defaults to at most two groups, bounded
            by prompts and independent request credits. An explicit limit must
            agree with the one in resources. The default request budget covers
            the concurrent groups, even when the draw contains more prompts.
        rollout_timeout_seconds: shared function-environment and HTTP request
            deadline, covering queueing plus long generation. The default is
            600 seconds; it is a bounded infrastructure timeout, not a token
            budget.

    Returns:
        The frozen, fully explicit :class:`RLConfig` recipe, revalidated at
        the root so the 16-sibling batch/topology invariants hold.
    """
    max_response_tokens = _strict_positive_int("max_response_tokens", max_response_tokens)
    max_prompt_tokens = _strict_positive_int("max_prompt_tokens", max_prompt_tokens)
    max_model_len = _strict_positive_int("max_model_len", max_model_len)
    if num_prompts_per_step is None:
        num_prompts_per_step = 16 if fixed_batch else 2
    num_prompts_per_step = _strict_positive_int(
        "num_prompts_per_step", num_prompts_per_step
    )
    if max_concurrent_rollout_groups is not None:
        _strict_positive_int("max_concurrent_rollout_groups", max_concurrent_rollout_groups)
    min_lr_ratio = _validate_min_lr_ratio(min_lr_ratio)
    lr = _validate_lr(lr)
    rollout_timeout_seconds = _validate_rollout_timeout(rollout_timeout_seconds)
    num_loss_chunks = _strict_positive_int("num_loss_chunks", num_loss_chunks)
    dataset_seed = _strict_nonnegative_int("dataset_seed", dataset_seed)
    if evaluation_samples is None:
        evaluation_samples = num_prompts_per_step if fixed_batch else 16
    evaluation_samples = _strict_positive_int("evaluation_samples", evaluation_samples)
    evaluation_interval = _strict_positive_int("evaluation_interval", evaluation_interval)
    # Validated on the raw arguments before any model_copy below, so no
    # construction path can bypass the budget check.
    if max_model_len < max_prompt_tokens + max_response_tokens:
        raise ValueError(
            "max_model_len must cover the full rollout budget "
            f"(max_prompt_tokens={max_prompt_tokens} + "
            f"max_response_tokens={max_response_tokens} = "
            f"{max_prompt_tokens + max_response_tokens}), got {max_model_len}"
        )
    base = make_kimi_math16_convergence_config(
        dump_folder=dump_folder,
        ckpt_subdir=ckpt_subdir,
        base_url=base_url,
        expert_replay=expert_replay,
    )
    # Only caller-supplied limits constrain this draw. The base recipe
    # serves one prompt, so its own credits do not describe this workload.
    explicit = set()
    if resources is None:
        resources = base.resources
    else:
        if not isinstance(resources, (ColocatedGPUConfig, DisjointGPUConfig)):
            raise ValueError("resources must be a ColocatedGPUConfig or DisjointGPUConfig")
        if resources.allocated_gpu_count != 4 or resources.trainer_gpus not in (2, 4):
            raise ValueError(
                "OpenMath16 requires four GPUs with trainer_gpus=2 and two dedicated generators "
                "or four colocated generators with trainer_gpus=2 or 4"
            )
        explicit = resources.model_fields_set
    groups = max_concurrent_rollout_groups
    if "max_concurrent_rollout_groups" in explicit:
        if groups is not None and groups != resources.max_concurrent_rollout_groups:
            raise ValueError("max_concurrent_rollout_groups conflicts with resources.max_concurrent_rollout_groups")
        groups = resources.max_concurrent_rollout_groups
    siblings = base.algorithm.group_size
    if groups is None:
        groups = min(2, num_prompts_per_step)
        # A single group can serialize siblings. A shared pool queues
        # requests across groups, including the frozen evaluator.
        if not resources.global_rollout_pool and "max_concurrent_rollouts" in explicit:
            groups = min(groups, max(1, resources.max_concurrent_rollouts // siblings))
    defaults = {
        "device_ids": base.resources.device_ids,
        "startup_timeout_seconds": base.resources.startup_timeout_seconds,
        "rollout_workers": base.resources.rollout_workers,
        "max_concurrent_rollouts": siblings * groups,
        "max_concurrent_rollout_groups": groups,
    }
    # Keep the caller's placement type and its memory budgets. Both layouts
    # retain the frozen Kimi weights that the trainer omits from publication.
    retained = [*base.resources.sleep_preserve_parameter_names, *resources.sleep_preserve_parameter_names]
    resources = resources.model_copy(
        update={
            **{name: value for name, value in defaults.items() if name not in explicit},
            "sleep_preserve_parameter_names": list(dict.fromkeys(retained)),
        }
    )
    train_samples = num_prompts_per_step if fixed_batch else 128
    train_dataset_kwargs = {
        "seed": dataset_seed,
        "max_samples": train_samples,
        "max_prompt_chars": 4096,
    }
    evaluation_dataset_kwargs = {
        "seed": dataset_seed,
        "max_samples": evaluation_samples,
        "max_prompt_chars": 4096,
    }
    if held_out_evaluation:
        scan_rows = 1024
        train_dataset_kwargs["scan_rows"] = scan_rows
        evaluation_dataset_kwargs.update(
            scan_rows=scan_rows,
            offset=train_samples,
        )
    environment = FunctionEnvConfig(
        dataset=OPENMATH_DATASET_PATH,
        rollout_fn=math_env.rollout,
        max_turns=1,
        timeout_seconds=rollout_timeout_seconds,
        dataset_mode="fixed_batch" if fixed_batch else "stream",
        # Stream mode reserves 128 prompts. Fixed mode deliberately makes the
        # training set exactly one reusable batch; empty-step accounting never
        # relies on silently drawing replacement prompts from another batch.
        dataset_kwargs=train_dataset_kwargs,
    )
    # The rollout owns the sampling point; the generator's sampling fields
    # are derived from it, so the server samples exactly the distribution
    # the trainer scores.
    rollout = base.rollout.model_copy(
        update={
            "max_prompt_tokens": max_prompt_tokens,
            "max_response_tokens": max_response_tokens,
        }
    )
    generator = rollout.apply_to_generator(
        base.generator.model_copy(
            update={
                "max_model_len": max_model_len,
                "request_timeout_seconds": rollout_timeout_seconds,
            }
        )
    )
    rl_diagnostics = RLDiagnosticsConfig(
        record_rollouts=True,
        weight_ulp_sample_size=1024,
        logprob_ulp=True,
    )
    return RLConfig(
        model=base.model.model_copy(update={"ep": resources.trainer_gpus}),
        train=base.train.model_copy(
            update={
                "logging": base.train.logging.model_copy(update={"rl": rl_diagnostics}),
                "seq_len": max_model_len,
                "scheduler": base.train.scheduler.model_copy(update={"min_lr_ratio": min_lr_ratio}),
                "optimizer": base.train.optimizer.model_copy(update={"lr": lr}),
            }
        ),
        renderer=base.renderer,
        algorithm=base.algorithm.model_copy(
            update={
                "num_prompts_per_step": num_prompts_per_step,
                "num_loss_chunks": num_loss_chunks,
            }
        ),
        environment=environment,
        rubric=FunctionRubricConfig(fn=boxed_math_reward),
        rollout=rollout,
        resources=resources,
        generator=generator,
        weights=base.weights,
        schedule=base.schedule,
        stability=base.stability,
        rollout_test=RolloutTestConfig(
            sample_count=num_prompts_per_step if fixed_batch else 16,
            max_accuracy=0.95,
            max_truncation_rate=0.2,
        ),
        evaluation=EvaluationConfig(
            dataset=OPENMATH_DATASET_PATH,
            dataset_kwargs=evaluation_dataset_kwargs,
            sample_count=evaluation_samples,
            interval=evaluation_interval,
            before_training=True,
        ),
    )
