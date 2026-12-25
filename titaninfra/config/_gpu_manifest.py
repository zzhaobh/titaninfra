"""Translate verified, pre-placement RL manifests at the archive boundary only."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from titaninfra.config.task_pair import _IMAGE_REWARDS

# The old task-pair projection included this generator field even when every
# replica used the separate colocated budget. Keep its serialized default fixed.
_LEGACY_DEDICATED_MEMORY = 0.85


def _budget(value: Any, path: str) -> float:
    if type(value) not in (int, float) or not 0 < value < 1:
        raise ValueError(f"archived {path} must be a number strictly between 0 and 1")
    return float(value)


def migrate_gpu_manifest(fields: Mapping[str, Any]) -> dict[str, Any]:
    """Project the GPU roles actually used by a verified legacy training run.

    The caller has already verified the original JSON envelope. Never mutate
    those dictionaries, including ignored fields and unused device suffixes.
    Modern manifests go directly through the discriminated resource schema.
    """
    data = dict(fields)
    original = data.get("resources")
    if not isinstance(original, Mapping) or "placement" in original:
        return data
    if "colocate_generators" not in original and "colocated_gpu_memory_utilization" not in original:
        return data  # Never infer the discriminator of a new recipe.
    if not isinstance(data.get("generator"), Mapping) or not isinstance(data.get("schedule"), Mapping):
        raise ValueError("archived resources require serialized generator and schedule sections")

    resources, generator, schedule = dict(original), dict(data["generator"]), dict(data["schedule"])
    if resources.keys() & {
        "gpus",
        "environment_gpus",
        "shared_gpu_memory_utilization",
        "dedicated_gpu_memory_utilization",
        "sleep_level",
        "sleep_preserve_parameter_names",
        "sleep_mode_offload_cudagraph",
    }:
        raise ValueError("archived resources mix retired fields with the new GPU placement schema")
    shared = resources.pop("colocate_generators", False)
    if type(shared) is not bool:
        raise ValueError("archived resources.colocate_generators must be a boolean")
    for key in ("trainer_gpus", "generator_gpus", "rollout_workers", "max_concurrent_rollouts"):
        if type(resources.get(key)) is not int or resources[key] < 1:
            raise ValueError(f"archived resources.{key} must be a positive integer")

    trainers = resources["trainer_gpus"]
    replicas = resources["generator_gpus"]
    if shared and trainers > replicas:
        raise ValueError(
            "archived colocated resources.trainer_gpus exceeds generator_gpus. "
            "The trainer-only suffix requires the original runtime."
        )
    count = replicas if shared else trainers + replicas
    ids = resources.get("device_ids")
    if ids is not None:
        # Monarch validated the entire list and planned only its ordered prefix.
        if (
            not isinstance(ids, (list, tuple))
            or len(ids) < count
            or not all(isinstance(item, str) and item.isdigit() for item in ids)
            or len(set(ids)) != len(ids)
        ):
            raise ValueError(f"archived resources.device_ids requires at least {count} unique numeric string IDs")
        resources["device_ids"] = ids[:count]

    mode = schedule.get("mode", "static_disjoint")
    if mode != "pipelined":
        if shared and mode != "colocated_sleep":
            raise ValueError(
                "archived resources.colocate_generators=True with a resident or ambiguous schedule.mode "
                "cannot resume as colocated_sleep. Use the original runtime."
            )
        if not shared and mode != "static_disjoint":
            raise ValueError("archived schedule.mode conflicts with resources.colocate_generators=False")
        schedule.pop("mode", None)

    enabled = generator.pop("enable_sleep_mode", False)
    if enabled is not shared:
        raise ValueError(
            "archived generator.enable_sleep_mode conflicts with resources.colocate_generators. "
            "Use the original runtime to preserve the server's sleep capability."
        )
    level = generator.pop("sleep_level", 1)
    offload = generator.pop("sleep_mode_offload_cudagraph", False)
    if type(level) is not int or level not in (1, 2) or type(offload) is not bool:
        raise ValueError("invalid archived generator.sleep_level or sleep_mode_offload_cudagraph")
    resources["sleep_preserve_parameter_names"] = generator.pop("sleep_preserve_parameter_names", [])
    overlap = _budget(
        resources.pop("colocated_gpu_memory_utilization", 0.40), "resources.colocated_gpu_memory_utilization"
    )
    dedicated = _budget(
        generator.pop("gpu_memory_utilization", _LEGACY_DEDICATED_MEMORY), "generator.gpu_memory_utilization"
    )
    if shared:
        resources.update(
            placement="colocated",
            gpus=resources.pop("generator_gpus"),
            shared_gpu_memory_utilization=overlap,
            sleep_level=level,
            sleep_mode_offload_cudagraph=offload,
        )
        if resources.pop("trainer_post_step_cache_release_free_fraction", None) is not None:
            raise ValueError("archived trainer_post_step_cache_release_free_fraction requires disjoint resources")
    else:
        resources["placement"] = "disjoint"
        if resources.pop("release_trainer_cache_before_generator_start", False) is not False or offload:
            raise ValueError(
                "archived generator cache release or CUDA graph sleep offload requires colocated resources"
            )
    if not shared or trainers < replicas:
        resources["dedicated_gpu_memory_utilization"] = dedicated

    # Old task-pair hashes covered some inactive fields. Their non-default
    # values cannot be reconstructed from an execution-only GPU configuration.
    env = data.get("environment")
    dataset = env.get("dataset") if isinstance(env, Mapping) else None
    bound = data.get("task_pair") is not None or (isinstance(dataset, str) and dataset in _IMAGE_REWARDS)
    inactive_budget = shared and trainers == replicas and dedicated != _LEGACY_DEDICATED_MEMORY
    if bound and (inactive_budget or (not shared and level != 1)):
        raise ValueError(
            "archived task pair binds an unused generator.gpu_memory_utilization or sleep_level. "
            "Use the original runtime to retain its digest."
        )
    return {**data, "resources": resources, "generator": generator, "schedule": schedule}
