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

The trainer card count is selectable (``trainer_gpus``): the default two
ranks keep the landed EP=2 topology, while ``trainer_gpus=4`` runs the real
4-trainer + 4-generator recipe, time-multiplexing all four cards between
training (``model.ep=4``) and the four sleeping vLLM replicas. Phase 1 does
not reshard between two and four ranks inside a run, and two-rank DCP
optimizer state is not claimed to restore into the four-rank mesh.

For longer production runs, override train.ckpt_interval=10 and train.keep_latest_k=2.
Preserve the recipe cadence for acceptance and matched comparisons.
"""

from __future__ import annotations

import math

from examples.rl.kimi_math16 import make_kimi_math16_convergence_config
from titaninfra.rl import (
    DiagnosticsConfig,
    EvaluationConfig,
    FunctionEnvConfig,
    FunctionRubricConfig,
    RLConfig,
    RolloutTestConfig,
    ScheduleMode,
)
from titaninfra.rl.config import DEFAULT_COLOCATED_GPU_MEMORY_UTILIZATION

OPENMATH_DATASET_PATH = "titaninfra.rl.datasets.openmath:OpenMathDataset.Config"
ROLLOUT_FN_PATH = "examples.rl.math_env:rollout"
BOXED_REWARD_PATH = "titaninfra.rl.rubrics.math:boxed_math_reward"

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


def _validate_trainer_gpus(value: int, *, colocate_generators: bool) -> int:
    """Phase-1 trainer card count: exactly two or four, loud otherwise.

    Four trainer ranks occupy all four pinned cards, so the only supported
    four-rank topology is the co-located 4+4 recipe; a disjoint 4+2 split
    would need six cards and is rejected here instead of at mesh plan time.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"trainer_gpus must be an integer, got {value!r}")
    if value not in (2, 4):
        raise ValueError(
            "trainer_gpus phase-1 supports exactly 2 or 4 training ranks, "
            f"got {value}"
        )
    if value == 4 and not colocate_generators:
        raise ValueError(
            "trainer_gpus=4 occupies all four pinned cards, so the only "
            "phase-1 topology is trainer4+generator4 co-located on the same "
            "cards: pass colocate_generators=True (a disjoint 4+2 run would "
            "need six cards, exceeding the pinned four-GPU device plan)"
        )
    return value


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
    max_concurrent_rollout_groups: int = 2,
    rollout_timeout_seconds: float | None = DEFAULT_ROLLOUT_TIMEOUT_SECONDS,
    num_loss_chunks: int = 8,
    fixed_batch: bool = False,
    held_out_evaluation: bool = False,
    dataset_seed: int = 0,
    evaluation_samples: int | None = None,
    evaluation_interval: int = 8,
    colocate_generators: bool = False,
    colocated_gpu_memory_utilization: float = DEFAULT_COLOCATED_GPU_MEMORY_UTILIZATION,
    trainer_gpus: int = 2,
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
        colocate_generators: opt into four vLLM replicas across all four cards,
            retaining the resident trainer (``trainer_gpus`` ranks) and
            sleeping vLLM during updates. False preserves the
            two-trainer/two-generator static topology.
        colocated_gpu_memory_utilization: vLLM memory target on trainer cards;
            exclusive generator cards retain generator.gpu_memory_utilization.
        trainer_gpus: number of training ranks on the shared four cards. The
            default 2 keeps the landed two-rank trainer (``model.ep=2``); 4
            selects the real 4+4 same-card recipe — four trainer ranks
            (``model.ep=4``, ``dp_shard=-1`` for automatic four-way FSDP
            sharding, TP=PP=CP=1) time-multiplex the same four cards with the
            four vLLM replicas through the co-located
            pause -> hibernate(level 1) -> train -> wake-weights schedule.
            Phase 1 accepts only 2 or 4 and requires
            ``colocate_generators=True`` for 4: there is no in-run 2<->4
            resharding, and a two-rank DCP optimizer checkpoint is not
            claimed to restore into a four-rank training mesh.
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
        max_concurrent_rollout_groups: bounded prompt-group fan-out per step.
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
    max_concurrent_rollout_groups = _strict_positive_int(
        "max_concurrent_rollout_groups", max_concurrent_rollout_groups
    )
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
    trainer_gpus = _validate_trainer_gpus(
        trainer_gpus, colocate_generators=colocate_generators
    )
    base = make_kimi_math16_convergence_config(
        dump_folder=dump_folder,
        ckpt_subdir=ckpt_subdir,
        base_url=base_url,
        expert_replay=expert_replay,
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
        rollout_fn=ROLLOUT_FN_PATH,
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
                "enable_sleep_mode": colocate_generators,
            }
        )
    )
    return RLConfig(
        model=base.model.model_copy(update={"ep": trainer_gpus}),
        train=base.train.model_copy(
            update={
                "seq_len": max_model_len,
                "min_lr_ratio": min_lr_ratio,
                "lr": lr,
                "global_batch_size": base.algorithm.group_size * num_prompts_per_step,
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
        rubric=FunctionRubricConfig(fn=BOXED_REWARD_PATH),
        rollout=rollout,
        resources=base.resources.model_copy(
            update={
                "trainer_gpus": trainer_gpus,
                "generator_gpus": 4 if colocate_generators else base.resources.generator_gpus,
                "colocate_generators": colocate_generators,
                "colocated_gpu_memory_utilization": colocated_gpu_memory_utilization,
                "max_concurrent_rollouts": (
                    base.algorithm.group_size * num_prompts_per_step
                ),
                "max_concurrent_rollout_groups": max_concurrent_rollout_groups,
            }
        ),
        generator=generator,
        weights=base.weights,
        schedule=base.schedule.model_copy(
            update={
                "mode": (
                    ScheduleMode.COLOCATED_SLEEP
                    if colocate_generators
                    else ScheduleMode.STATIC_DISJOINT
                )
            }
        ),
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
        diagnostics=DiagnosticsConfig(
            record_rollouts=True,
            weight_ulp_sample_size=1024,
            logprob_ulp=True,
        ),
    )
