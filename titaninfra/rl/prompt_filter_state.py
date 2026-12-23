"""Keep a filtered training stream stable across empty draws and DCP restarts."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from titaninfra.rl.config import RLConfig
from titaninfra.rl.prompt_filter import screen_prompts
from titaninfra.rl.task_pair import _digest
from titaninfra.rl.types import Sample


def _config_digest(config: RLConfig) -> str:
    """Bind selection and sampling, leaving process-local paths and worker ports out."""
    payload = config.model_dump(mode="json")
    generator = payload["generator"]
    return _digest(
        {
            "horizon": config.train.steps,
            "model": config.model.name,
            **{
                name: payload[name]
                for name in ("prompt_filter", "environment", "renderer", "rubric", "rollout", "algorithm")
            },
            "generator": {
                key: generator.get(key)
                for key in (
                    "seed",
                    "temperature",
                    "top_p",
                    "top_k",
                    "max_tokens",
                    "max_model_len",
                    "stop_token_ids",
                    "inkling2_dspark",
                    "inkling2_r3_cache_isolation",
                    "inkling2_single_decode_split",
                )
            },
        }
    )


def has_resume_checkpoint(config: RLConfig) -> bool:
    """Even a partial checkpoint must go through the normal restore checks."""
    from titaninfra.rl.checkpoint_integrity import latest_checkpoint_step

    train = config.train
    return bool(train.resume_from) or latest_checkpoint_step(Path(train.dump_folder) / train.ckpt_subdir) is not None


def screening_config(config: RLConfig) -> RLConfig:
    """Project the validated recipe onto the inference-only Monarch topology.

    The training config is kept intact. The projected config is internal to
    screening_only=True. It has no trainer role, even for disjoint RL jobs.
    """
    from titaninfra.rl.runtime.monarch import plan_device_ids

    settings = config.prompt_filter
    if settings is None or not settings.enabled:
        raise ValueError("screening requires an enabled prompt_filter")
    limits = settings.resources
    resources = config.resources
    count = resources.allocated_gpu_count
    width = settings.resolve_prompts_per_batch(authorized_gpu_count=count, group_size=config.algorithm.group_size)
    pool = type(resources).model_validate(
        {
            **resources.model_dump(),
            "device_ids": tuple(plan_device_ids(count, resources.device_ids)),
            "generator_gpus": count,
            "colocate_generators": False,
            "rollout_workers": 1,
            "global_rollout_pool": True,
            "max_concurrent_rollouts": limits.resolve_max_concurrent_rollouts(count),
            "max_concurrent_rollout_groups": limits.resolve_max_concurrent_rollout_groups(width),
            "release_trainer_cache_before_generator_start": False,
            "trainer_cache_release_free_fraction": None,
            "trainer_tail_cache_release_free_fraction": None,
        }
    )
    generator = config.generator
    serving = type(generator).model_validate(
        {
            **generator.model_dump(),
            "gpu_memory_utilization": limits.gpu_memory_utilization,
            "max_num_seqs": limits.max_num_seqs,
            "max_num_batched_tokens": limits.max_num_batched_tokens,
            # DSpark and single-split servers require sleep capability. They
            # never sleep during screening, which has no weight handover.
            "enable_sleep_mode": bool(generator.inkling2_dspark or generator.inkling2_single_decode_split),
            "sleep_mode_offload_cudagraph": False,
            "sleep_preserve_parameter_names": [],
            "inkling2_dspark": "factory" if generator.inkling2_dspark else None,
            "inkling2_joint_verification": False,
            "inkling2_warm_target_pair_sha256": None,
        }
    )
    # RLConfig.model_copy revalidates the *training* topology when mtp is
    # changed. Only these two validated role configs apply to this runtime.
    return BaseModel.model_copy(config, update={"resources": pool, "generator": serving, "mtp": None})


def build_screening_runtime(config: RLConfig, hf_ckpt_path: str | None, *, screening_root: Path | None = None):
    from titaninfra.rl.runtime.monarch import MonarchRuntime

    return MonarchRuntime(config, hf_ckpt_path, screening_only=True, screening_root=screening_root)


def _screen(
    config: RLConfig, hf_ckpt_path: str | None, candidates: Sequence[Sample], evidence: dict[str, Any],
    *, screening_root: Path | None = None,
):
    projected = screening_config(config)
    resources, server = projected.resources, projected.generator
    execution = {
        "mode": "rollout_only",
        "training_initialized": False,
        "released_before_training": False,
        "trainer_gpus": 0,
        "devices": list(resources.device_ids),
        "generator_gpus": resources.generator_gpus,
        "rollout_workers": resources.rollout_workers,
        "global_rollout_pool": resources.global_rollout_pool,
        "max_concurrent_rollouts": resources.max_concurrent_rollouts,
        "max_concurrent_rollout_groups": resources.max_concurrent_rollout_groups,
        "gpu_memory_utilization": server.gpu_memory_utilization,
        "max_num_seqs": server.max_num_seqs,
        "max_num_batched_tokens": server.max_num_batched_tokens,
        "inkling2_dspark": server.inkling2_dspark,
        "started_at_ns": time.time_ns(),
    }
    evidence["execution"] = execution
    start = time.monotonic()
    runtime = build_screening_runtime(projected, hf_ckpt_path, screening_root=screening_root)
    ready = time.monotonic()
    execution["ready_at_ns"] = time.time_ns()
    try:
        selected, report = screen_prompts(projected, runtime, candidates)
    except BaseException as error:
        try:
            runtime.close()
        except BaseException as cleanup_error:
            execution["release_error"] = str(cleanup_error)
            error.add_note(f"prompt_filter cleanup failed: {cleanup_error}")
        else:
            execution.update(released_before_training=True, released_at_ns=time.time_ns())
        raise
    done = time.monotonic()
    # A close failure vetoes training, even with enough qualifying prompts.
    evidence.update(report)
    runtime.close()
    end = time.monotonic()
    tokens = report["global"]["raw_generated_tokens"]
    execution.update(
        released_before_training=True,
        released_at_ns=time.time_ns(),
        startup_seconds=ready - start,
        rollout_reward_seconds=done - ready,
        shutdown_seconds=end - done,
        wall_seconds=end - start,
        tokens_per_gpu_second=tokens / ((done - ready) * resources.generator_gpus),
        wall_tokens_per_gpu_second=tokens / ((end - start) * resources.generator_gpus),
        selected_prompts_per_second=len(selected) / (end - start),
    )
    report["execution"] = execution
    return selected, report


def prepare_stream(
    config: RLConfig,
    hf_ckpt_path: str | None,
    candidates: Sequence[Sample],
    state: Mapping[str, Any],
    evidence: dict[str, Any],
    *,
    screening_root: Path | None = None,
) -> tuple[Sample, ...]:
    """Resolve the selected stream before skipping its committed cursor.

    Only a fresh policy may profile. An empty draw can advance the cursor
    without advancing policy_version, so restored membership is authoritative
    even at version zero.
    """
    ids = [sample.sample_id for sample in candidates]
    if len(set(ids)) != len(ids) or len(ids) != config.prompt_filter.sample_count:
        raise ValueError("prompt_filter requires a complete source window of unique samples")
    source = _digest([(s.sample_id, s.messages, s.metadata) for s in candidates])
    settings = _config_digest(config)
    cursor = state["data_cursor"]
    version = state["policy_version"]
    batch_size = config.algorithm.num_prompts_per_step
    if cursor != state["step_serial"] * batch_size:
        raise ValueError("prompt_filter cursor does not match the committed draw count")
    saved = state.get("prompt_filter")
    if saved is None:
        if cursor or version or state["step_serial"]:
            raise ValueError("cannot reconstruct a missing prompt_filter on resume")
        selected, report = _screen(config, hf_ckpt_path, candidates, evidence, screening_root=screening_root)
        # Keep the complete diagnostic record separate from the compact checkpoint binding.
        evidence.update(report)
        selected_ids = [sample.sample_id for sample in selected]
        if report["candidate_ids"] != ids or report["selected_ids"] != selected_ids:
            raise ValueError("prompt_filter report disagrees with the candidate or selected stream")
        binding = {
            "schema_version": 1,
            "config_sha256": settings,
            "candidates_sha256": source,
            "report_sha256": _digest(report),
            "selected_ids": selected_ids,
        }
    else:
        if saved["schema_version"] != 1 or saved["config_sha256"] != settings or saved["candidates_sha256"] != source:
            raise ValueError("prompt_filter configuration or source changed on resume")
        binding = saved
        selected_ids = binding["selected_ids"]
        evidence.update(status="restored", selected_ids=selected_ids, policy_version=version)
    keep = set(selected_ids)
    ordered = tuple(sample for sample in candidates if sample.sample_id in keep)
    if [sample.sample_id for sample in ordered] != selected_ids:
        raise ValueError("prompt_filter selection must be a distinct source-ordered subset")
    remaining = (config.train.steps - version) * batch_size
    evidence.update(binding=binding, selected_cursor=cursor, minimum_remaining=remaining)
    if len(ordered) - cursor < remaining:
        evidence["status"] = "insufficient"
        raise RuntimeError(
            f"prompt_filter has {len(ordered) - cursor} selected prompts left, requires at least "
            f"{remaining} for {config.train.steps - version} updates"
        )
    return ordered
