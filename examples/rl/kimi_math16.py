"""Kimi group-of-sixteen math recipes over two single-GPU vLLM replicas.

The group-16 sibling of :mod:`examples.rl.kimi_math`: the upstream
``kimi_k2_7/Kimi-VL-A3B`` model block, the AdamW numerics, the GRPO
``token_mean`` loss and the controlled sampling point are reused verbatim
from :func:`examples.rl.kimi_math.make_kimi_math_config`. These recipes enable
expert replay and prefix caching by default. GRPO now draws 16
siblings from a single prompt per update (global batch 16, one prompt x a
group of 16), and the generator pool grows to two single-GPU vLLM replicas on
the explicit device ids ``("0", "1", "2", "3")``: 2 trainer GPUs, then 2
generator GPUs, 1 rollout worker, up to 16 concurrent rollouts, and the nccl
weight-transfer rendezvous pinned at ``nccl_base_port=29500`` (replica ``i``
uses ``29500 + i``).

Two factories share that model/topology.
:func:`make_kimi_math16_config` is the live smoke recipe: by default it
points the environment at the trusted
:func:`examples.rl.kimi_math.smoke_dataset` — one real pinned-revision GSM8K
train sample repeated ``SMOKE_REPEAT`` times — and ``smoke_sample_id=None``
restores the pinned 4-sample GSM8K train environment unchanged. A smoke run
proves the 16-sibling pipeline wires up end to end (both replicas sample,
weights move, the updates commit); it is NOT convergence evidence — a single
repeated prompt says nothing about learning.

:func:`make_kimi_math16_convergence_config` is the real fitting target: 32
optimizer updates over the trusted
``titaninfra.rl.datasets.arithmetic:ArithmeticDataset.Config`` path with
``{"seed": 0, "num_samples": 128, "max_value": 20, "num_steps": 2}`` — 128
deterministic training samples, unique by sample id, rendered without any
held-out split. Reward improvement on them is train-fit evidence on the
training population, NOT held-out generalization: nothing here measures
transfer to unseen data. The response budget grows to 256 tokens on both the
rollout and the generator, the per-rollout timeout to 60s, and the
synchronous schedule tolerates up to 32 consecutive empty steps while
checkpointing stays bounded and synchronous: ``ckpt_interval=1``,
``keep_latest_k=2``, ``async_checkpoint='disabled'``.

Both factories assemble a fresh :class:`~titaninfra.rl.config.RLConfig` from
the reused base so the root recipe validation (batch = group x prompts,
committed-barrier checkpointing, controlled sampling, generator/rollout
mirroring) runs on the final object instead of trusting partial edits.
"""

from __future__ import annotations

from examples.rl.kimi_math import (
    KIMI_STARTUP_TIMEOUT_SECONDS,
    SMOKE_SAMPLE_ID,
    make_kimi_math_config,
)
from titaninfra.rl import (
    ExpertReplayConfig,
    FunctionEnvConfig,
    MonarchConfig,
    RLConfig,
    RolloutConfig,
    SyncConfig,
    VLLMConfig,
    VLLMWeightConfig,
)

# Trusted import paths: the deterministic arithmetic dataset config and the
# examples math rollout/reward functions (arithmetic rows carry the same
# expected/answer metadata the math rubric scores).
ARITHMETIC_DATASET_PATH = "titaninfra.rl.datasets.arithmetic:ArithmeticDataset.Config"
ROLLOUT_FN_PATH = "examples.rl.math_env:rollout"
REWARD_FN_PATH = "examples.rl.math_env:reward"

# Group-16 invariants shared by both factories: 16 siblings from 1 prompt,
# 2 trainer GPUs + 2 single-GPU generator replicas + 1 rollout worker on
# four explicit devices, 16 concurrent rollouts, nccl rendezvous at 29500.
_GROUP_SIZE = 16
_NUM_PROMPTS_PER_STEP = 1
_NCCL_BASE_PORT = 29500
_REQUEST_TIMEOUT_SECONDS = 120.0
_DEVICE_IDS = ("0", "1", "2", "3")

# Convergence invariants: 32 real optimizer updates over the pinned seeded
# arithmetic population, a 256-token response budget, a 60s per-rollout
# timeout, a 32-empty-step budget, and bounded synchronous checkpointing.
_CONVERGENCE_STEPS = 32
_CONVERGENCE_MAX_RESPONSE_TOKENS = 256
_CONVERGENCE_TIMEOUT_SECONDS = 60.0
_SYNC_MAX_CONSECUTIVE_EMPTY_STEPS = 32
_CONVERGENCE_KEEP_LATEST_K = 2
CONVERGENCE_DATASET_KWARGS = {
    "seed": 0,
    "num_samples": 128,
    "max_value": 20,
    "num_steps": 2,
}


def _assemble_group16_config(
    *,
    base: RLConfig,
    expert_replay: bool,
    steps: int,
    keep_latest_k: int,
    environment: FunctionEnvConfig,
    rollout: RolloutConfig,
    generator: VLLMConfig,
    schedule: SyncConfig,
) -> RLConfig:
    """Assemble the shared group-16 recipe from a validated group-2 base.

    The model, rubric and stability blocks are reused by identity from the
    base recipe; the train/algorithm/resources/weights blocks are overridden
    with the group-16 batch, topology and rendezvous port. The returned
    config is a fresh root construction, so every root recipe invariant is
    revalidated on the assembled object.
    """
    return RLConfig(
        model=base.model,
        train=base.train.model_copy(
            update={
                "global_batch_size": _GROUP_SIZE * _NUM_PROMPTS_PER_STEP,
                "steps": steps,
                "keep_latest_k": keep_latest_k,
            }
        ),
        renderer=base.renderer,
        algorithm=base.algorithm.model_copy(
            update={"group_size": _GROUP_SIZE, "expert_replay": ExpertReplayConfig(enabled=expert_replay)}
        ),
        environment=environment,
        rubric=base.rubric,
        rollout=rollout,
        resources=MonarchConfig(
            trainer_gpus=2,
            generator_gpus=2,
            rollout_workers=1,
            max_concurrent_rollouts=_GROUP_SIZE * _NUM_PROMPTS_PER_STEP,
            startup_timeout_seconds=KIMI_STARTUP_TIMEOUT_SECONDS,
            device_ids=_DEVICE_IDS,
        ),
        generator=generator.model_copy(
            update={
                # The request timeout has to cover the environment deadline,
                # otherwise the socket aborts first and the group ends
                # without a reward.
                "request_timeout_seconds": max(
                    _REQUEST_TIMEOUT_SECONDS, environment.timeout_seconds or 0.0
                ),
                "enable_prefix_caching": expert_replay,
            }
        ),
        weights=VLLMWeightConfig(
            backend="nccl",
            transfer_dtype="bfloat16",
            nccl_base_port=_NCCL_BASE_PORT,
        ),
        schedule=schedule,
        stability=base.stability,
    )


def make_kimi_math16_config(
    *,
    dump_folder: str,
    ckpt_subdir: str,
    base_url: str = "http://127.0.0.1:18091",
    expert_replay: bool = True,
    smoke_sample_id: str | None = SMOKE_SAMPLE_ID,
    steps: int = 2,
) -> RLConfig:
    """Build the group-16 live smoke recipe.

    Reuses the model, optimizer and sampling settings from
    :func:`examples.rl.kimi_math.make_kimi_math_config` with expert replay
    enabled by default, 16 siblings (global batch 16), two single-GPU
    generator replicas on all four devices, 16 concurrent rollouts, the
    pinned nccl rendezvous port, and the requested update count.

    Args:
        dump_folder: run artifact directory (the facade creates a fresh
            ``rl_run_*`` directory below it).
        ckpt_subdir: checkpoint subdirectory under ``dump_folder``.
        base_url: root URL of the native vLLM generate server.
        expert_replay: replay the rollout's expert IDs during training.
        smoke_sample_id: fixed GSM8K train sample id, forwarded to the base
            recipe. Defaults to the module-level ``SMOKE_SAMPLE_ID``; ``None``
            restores the pinned 4-sample GSM8K train environment.
        steps: number of optimizer updates (default 2, the live smoke
            length). The smoke dataset repeats its single real sample
            ``SMOKE_REPEAT`` times, so the default has ample headroom.

    Returns:
        The frozen, fully explicit :class:`RLConfig` recipe, revalidated at
        the root so the 16-sibling batch/topology invariants hold. A passing
        smoke run is wiring evidence only — it says nothing about
        convergence; see :func:`make_kimi_math16_convergence_config`.
    """
    base = make_kimi_math_config(
        dump_folder=dump_folder,
        ckpt_subdir=ckpt_subdir,
        base_url=base_url,
        smoke_sample_id=smoke_sample_id,
        expert_replay=expert_replay,
    )
    return _assemble_group16_config(
        base=base,
        expert_replay=expert_replay,
        steps=steps,
        keep_latest_k=base.train.keep_latest_k,
        environment=base.environment,
        rollout=base.rollout,
        generator=base.generator,
        schedule=base.schedule,
    )


def make_kimi_math16_convergence_config(
    *,
    dump_folder: str,
    ckpt_subdir: str,
    base_url: str = "http://127.0.0.1:18091",
    expert_replay: bool = True,
) -> RLConfig:
    """Build the real 32-update group-16 convergence recipe over arithmetic.

    Same model and Monarch topology as :func:`make_kimi_math16_config` (16
    siblings, two single-GPU generator replicas, all four devices, nccl
    rendezvous at 29500). The environment switches to the trusted
    :class:`ArithmeticDataset.Config` path with the pinned seeded kwargs
    (128 deterministic training samples, unique by sample id), the response
    budget grows to 256 tokens on both the rollout and the generator, the
    per-rollout timeout to 60s, and the synchronous schedule tolerates up to
    32 consecutive committed empty steps. Checkpointing stays bounded and
    synchronous: ``ckpt_interval=1``, ``keep_latest_k=2``,
    ``async_checkpoint='disabled'``.

    The 128 samples are the entire training population: reward improvement on
    them is train-fit evidence on the training problems, NOT held-out
    generalization — nothing here measures transfer to unseen data.

    Args:
        dump_folder: run artifact directory (the facade creates a fresh
            ``rl_run_*`` directory below it).
        ckpt_subdir: checkpoint subdirectory under ``dump_folder``.
        base_url: root URL of the native vLLM generate server.
        expert_replay: replay the rollout's expert IDs during training.

    Returns:
        The frozen, fully explicit :class:`RLConfig` recipe, revalidated at
        the root so the 32-update batch/topology invariants hold.
    """
    base = make_kimi_math_config(
        dump_folder=dump_folder,
        ckpt_subdir=ckpt_subdir,
        base_url=base_url,
        expert_replay=expert_replay,
    )
    environment = FunctionEnvConfig(
        dataset=ARITHMETIC_DATASET_PATH,
        rollout_fn=ROLLOUT_FN_PATH,
        max_turns=1,
        timeout_seconds=_CONVERGENCE_TIMEOUT_SECONDS,
        dataset_kwargs=dict(CONVERGENCE_DATASET_KWARGS),
    )
    return _assemble_group16_config(
        base=base,
        expert_replay=expert_replay,
        steps=_CONVERGENCE_STEPS,
        keep_latest_k=_CONVERGENCE_KEEP_LATEST_K,
        environment=environment,
        rollout=base.rollout.model_copy(
            update={"max_response_tokens": _CONVERGENCE_MAX_RESPONSE_TOKENS}
        ),
        generator=base.generator.model_copy(
            update={"max_tokens": _CONVERGENCE_MAX_RESPONSE_TOKENS}
        ),
        schedule=SyncConfig(max_consecutive_empty_steps=_SYNC_MAX_CONSECUTIVE_EMPTY_STEPS),
    )
