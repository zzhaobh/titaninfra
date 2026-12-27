"""Compose the fixed-set Kimi text regression without loading data or weights."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from examples.rl import math_env
from examples.rl.kimi_math import KIMI_STARTUP_TIMEOUT_SECONDS, make_kimi_math_config
from examples.rl.kimi_openmath16 import OPENMATH_DATASET_PATH
from titaninfra.config import (
    AdamWConfig,
    CheckpointSchedule,
    ColocatedGPUConfig,
    CosineSchedulerConfig,
    DisjointGPUConfig,
    DistMuonConfig,
    EvaluationConfig,
    FunctionEnvConfig,
    FunctionRubricConfig,
    LoggingConfig,
    ModelConfig,
    RLConfig,
    RLDiagnosticsConfig,
    RLGeneratorConfig,
    RolloutTestConfig,
    StreamTrainingConfig,
    SyncConfig,
    VLLMWeightConfig,
)
from titaninfra.rl.rubrics.math import boxed_math_reward

DEFAULT_HF_MODEL = "moonshotai/Kimi-VL-A3B-Instruct"
Dispatch = Literal["whole", "serial", "early", "adaptive"]


def make_kimi_fixed_math_config(
    *,
    dump_folder: str,
    ckpt_subdir: str,
    max_prompt_tokens: int,
    num_prompts_per_step: int = 16,
    group_size: int = 16,
    dataset: str = OPENMATH_DATASET_PATH,
    dataset_kwargs: Mapping[str, Any] | None = None,
    evaluation: EvaluationConfig | None = None,
    window: int = 32768,
    temperature: float = 0.8,
    top_p: float = 1.0,
    top_k: int = 0,
    seed: int = 0,
    evaluation_seed: int = 707,
    steps: int = 2,
    num_loss_chunks: int = 16,
    resources: ColocatedGPUConfig | DisjointGPUConfig | None = None,
    model: ModelConfig | None = None,
    optimizer: AdamWConfig | DistMuonConfig | Literal["AdamW", "DistMuon"] = "DistMuon",
    ep_backend: Literal["standard", "deepep"] | None = None,
    scheduler: CosineSchedulerConfig | None = None,
    generator: RLGeneratorConfig | Mapping[str, Any] | None = None,
    weights: VLLMWeightConfig | None = None,
    schedule: SyncConfig | None = None,
    logging: LoggingConfig | None = None,
    dispatch: Dispatch = "whole",
    groups_per_batch: int | None = None,
    ready_window: int | None = None,
    packed_trim_alignment: int | None = None,
    flex_attention_autotune: bool = False,
    rollout_test: RolloutTestConfig | None = None,
    base_url: str | None = None,
) -> RLConfig:
    """Derive dependent settings for one synchronous fixed-set experiment.

    Pass the measured maximum prompt length across both splits. For another
    dataset, supply its trusted import path, arguments and held-out evaluation.
    The runtime takes exactly P unique training IDs from that factory. The
    OpenMath default takes P from the front and holds out the next 16.
    A supplied placement keeps its device order and explicitly set credits.
    Partial generator settings inherit the recipe endpoint and sampling
    budget. For example, generator={"enforce_eager": False} permits graphs.
    Select optimizer="AdamW", ep_backend="standard" for the baseline.
    A supplied model owns its mesh. Use `DEFAULT_HF_MODEL` to select the
    external checkpoint when launching the returned config.
    """
    for field, value in (
        ("num_prompts_per_step", num_prompts_per_step),
        ("group_size", group_size),
        ("max_prompt_tokens", max_prompt_tokens),
        ("window", window),
    ):
        if type(value) is not int or value < 1:
            raise ValueError(f"{field} must be a positive integer")
    if max_prompt_tokens >= window:
        raise ValueError("max_prompt_tokens must leave room for a response inside window")
    if dispatch not in ("whole", "serial", "early", "adaptive"):
        raise ValueError(f"dispatch={dispatch!r} must be whole, serial, early or adaptive")
    if dispatch == "whole" and groups_per_batch is not None:
        raise ValueError("groups_per_batch applies to serial, early or adaptive dispatch")
    if dispatch not in ("early", "adaptive") and ready_window is not None:
        raise ValueError("ready_window requires early or adaptive dispatch")
    if schedule is not None and not isinstance(schedule, SyncConfig):
        raise ValueError("Fixed-set Kimi regression requires SyncConfig")
    stream_training = (
        None
        if dispatch == "whole"
        else StreamTrainingConfig(
            dispatch=dispatch,
            ready_window=ready_window,
            groups_per_batch=groups_per_batch if groups_per_batch is not None else 1,
        )
    )
    if rollout_test is None:
        rollout_test = RolloutTestConfig(
            sample_count=num_prompts_per_step,
            max_accuracy=0.95,
            max_truncation_rate=0.2,
        )

    if dataset == OPENMATH_DATASET_PATH and dataset_kwargs is None:
        dataset_kwargs = {
            "seed": seed,
            "max_samples": num_prompts_per_step,
            "max_prompt_chars": 4096,
            "scan_rows": 1024,
        }
        if evaluation is None:
            evaluation = EvaluationConfig(
                dataset=dataset,
                dataset_kwargs={**dataset_kwargs, "max_samples": 16, "offset": num_prompts_per_step},
                seed=evaluation_seed,
            )
    elif evaluation is None:
        raise ValueError("Supply a held-out EvaluationConfig for custom training input")
    if evaluation.seed is None:
        evaluation = evaluation.model_copy(update={"seed": evaluation_seed})

    base = make_kimi_math_config(dump_folder=dump_folder, ckpt_subdir=ckpt_subdir)
    if resources is None:
        resources = DisjointGPUConfig(global_rollout_pool=True)
    if model is None:
        # Use EP2 within each replica when the allocation supports it.
        ranks = resources.trainer_gpus
        ep = 2 if ranks % 2 == 0 else 1
        model = base.model.model_copy(
            update={"ac_mode": "full", "dp_replicate": ranks // ep, "dp_shard": ep, "ep": ep},
        )
    if ep_backend is not None and "ep_backend" in model.model_fields_set and model.ep_backend != ep_backend:
        raise ValueError("model.ep_backend conflicts with ep_backend")
    if ep_backend is not None or "ep_backend" not in model.model_fields_set:
        model = model.model_copy(update={"ep_backend": ep_backend or "deepep"})
    if optimizer == "AdamW":
        optimizer = base.train.optimizer
    elif optimizer == "DistMuon":
        optimizer = DistMuonConfig(
            **base.train.optimizer.model_dump(exclude_unset=True, exclude={"name"}),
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
        )
    if not isinstance(optimizer, (AdamWConfig, DistMuonConfig)):
        raise ValueError("Choose AdamW or DistMuon for fixed Kimi math")
    capacity = resources.max_concurrent_rollout_groups
    if "max_concurrent_rollout_groups" not in resources.model_fields_set:
        capacity = min(resources.generator_gpus, num_prompts_per_step)
    defaults = {
        "max_concurrent_rollout_groups": capacity,
        "max_concurrent_rollouts": group_size * capacity,
        "startup_timeout_seconds": KIMI_STARTUP_TIMEOUT_SECONDS,
    }
    retained = (*base.resources.sleep_preserve_parameter_names, *resources.sleep_preserve_parameter_names)
    resources = resources.model_copy(
        update={
            **{key: value for key, value in defaults.items() if key not in resources.model_fields_set},
            "sleep_preserve_parameter_names": list(dict.fromkeys(retained)),
        },
    )

    rollout = base.rollout.model_copy(
        update={
            "max_prompt_tokens": max_prompt_tokens,
            "max_response_tokens": window - max_prompt_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "seed": seed,
        }
    )
    derived_generator = {"max_model_len": window, **rollout.sampling_params()}
    if base_url is not None:
        derived_generator["base_url"] = base_url
    if isinstance(generator, Mapping):
        endpoint = base.generator.base_url if base_url is None else base_url
        generator = RLGeneratorConfig.model_validate({"base_url": endpoint, **generator})
    elif generator is not None and not isinstance(generator, RLGeneratorConfig):
        raise ValueError("generator must be an RLGeneratorConfig or a mapping of overrides")
    generator_overrides = (
        {key: getattr(generator, key) for key in generator.model_fields_set} if generator is not None else {}
    )
    for key, value in derived_generator.items():
        if key in generator_overrides and generator_overrides[key] != value:
            raise ValueError(f"generator.{key}={generator_overrides[key]!r} conflicts with the profile value {value!r}")
    generator = base.generator.model_copy(
        update={
            "max_num_batched_tokens": 4096,
            "enable_flashinfer_autotune": False,
            "enforce_eager": True,
            **generator_overrides,
            **derived_generator,
        },
    )

    if logging is None:
        logging = LoggingConfig(
            rl=RLDiagnosticsConfig(record_rollouts=True),
            checkpoint=CheckpointSchedule(interval=10, save_first=False, keep_latest_k=2),
        )
    train = base.train.model_copy(
        update={
            "optimizer": optimizer,
            "freeze_params": ["vision_encoder"],
            "scheduler": scheduler if scheduler is not None else base.train.scheduler,
            "seq_len": window,
            "steps": steps,
            "seed": seed,
            "logging": logging,
            "ckpt_interval": logging.checkpoint.interval if logging.checkpoint is not None else 10,
            "enable_first_step_checkpoint": logging.checkpoint.save_first if logging.checkpoint is not None else False,
            "keep_latest_k": logging.checkpoint.keep_latest_k if logging.checkpoint is not None else 2,
        }
    )
    algorithm = base.algorithm.model_copy(
        update={
            "num_prompts_per_step": num_prompts_per_step,
            "group_size": group_size,
            "num_loss_chunks": num_loss_chunks,
            "expert_replay": {"record_artifacts": True},
        }
    )
    return RLConfig(
        model=model,
        train=train,
        renderer=base.renderer,
        algorithm=algorithm,
        environment=FunctionEnvConfig(
            dataset=dataset,
            dataset_kwargs=dict(dataset_kwargs or {}),
            rollout_fn=math_env.rollout,
            dataset_mode="fixed_batch",
            timeout_seconds=generator.request_timeout_seconds,
        ),
        rubric=FunctionRubricConfig(fn=boxed_math_reward),
        rollout=rollout,
        resources=resources,
        generator=generator,
        weights=weights if weights is not None else base.weights.model_copy(update={"full_checksum_mode": "pinned"}),
        schedule=schedule if schedule is not None else SyncConfig(),
        stability=base.stability,
        rollout_test=rollout_test,
        evaluation=evaluation,
        stream_training=stream_training,
        packed_trim_alignment=packed_trim_alignment,
        flex_attention_autotune=flex_attention_autotune,
    )
