"""GPU ownership and resource limits for a single Monarch RL run."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Final, Literal, Self

from pydantic import ConfigDict, Field, field_validator, model_serializer, model_validator

from titaninfra.config._base import ConfigModel

if TYPE_CHECKING:
    from titaninfra.config.vllm import RLGeneratorConfig, VLLMConfig

_DEFAULT_DEDICATED_UTILIZATION: Final = 0.85


def _check_count(ids: tuple[str, ...] | None, expected: int) -> None:
    if ids is not None and len(ids) != expected:
        raise ValueError(
            f"resources.device_ids must have exactly {expected} entries for this GPU placement, got {len(ids)}"
        )


def validate_device_ids(value: Any, *, expected: int | None = None) -> tuple[str, ...] | None:
    """Validate ordered logical CUDA indices without reading the host allocation."""
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError("resources.device_ids must be a non-empty list or tuple of numeric strings, or None")
    ids = tuple(value)
    for device in ids:
        if (
            not isinstance(device, str)
            or not device.isascii()
            or not device.isdigit()
            or (len(device) > 1 and device.startswith("0"))
        ):
            raise ValueError(
                f"resources.device_ids entries must be numeric strings without signs or leading zeros, got {device!r}"
            )
    if len(set(ids)) != len(ids):
        raise ValueError(f"resources.device_ids must be unique, got {ids!r}")
    if expected is not None:
        _check_count(ids, expected)
    return ids


def _check_replica(index: int, replicas: int) -> None:
    if type(index) is not int or not 0 <= index < replicas:
        raise ValueError(f"generator replica index must be an integer in [0, {replicas}), got {index!r}")


class _GPUConfig(ConfigModel):
    """Monarch rollout and lifecycle controls shared by both placements."""

    @staticmethod
    def serving_preserve_parameter_globs(family: str) -> list[str]:
        """Return the frozen vLLM parameter names excluded from text policy exports.

        Use serving module names here. A glob with no matches makes vLLM reject
        the update. Each recipe gets its own editable list.
        """
        if family == "kimi_vl":
            return ["vision_tower.*", "multi_modal_projector.*"]
        if family == "inkling2_loop":
            return ["visual.*"]
        return []

    model_config = ConfigDict(frozen=True)

    device_ids: tuple[str, ...] | None = Field(
        default=None,
        description=(
            "Ordered logical CUDA indices within the launch allocation. Supply one unique decimal string per "
            "allocated GPU. Trainers take the first indices. None selects devices in allocation order."
        ),
    )
    rollout_workers: int = Field(
        default=1,
        strict=True,
        ge=1,
        description="Positive rollout worker count. Defaults to 1. A global request pool requires exactly one worker.",
    )
    max_concurrent_rollouts: int = Field(
        default=8,
        strict=True,
        ge=1,
        description=(
            "Positive request budget, default 8. Each TP1 generator receives up to ceil(budget / generator_gpus) "
            "requests. For independent groups, allow at least group_size times max_concurrent_rollout_groups."
        ),
    )
    global_rollout_pool: bool = Field(
        default=False,
        strict=True,
        exclude_if=lambda value: not value,
        description=(
            "Share request credits across all serving replicas with sticky sessions and one rollout worker. "
            "Defaults to false. Ready groups can outnumber active requests in this mode."
        ),
    )
    max_concurrent_rollout_groups: int = Field(
        default=1,
        strict=True,
        ge=1,
        description=(
            "Positive concurrent prompt group limit for rendering and scoring. Defaults to 1. At most "
            "num_prompts_per_step, or the larger of that and evaluation.sample_count with a global pool."
        ),
    )
    checkpoint_hash_workers: int = Field(
        default=4,
        strict=True,
        ge=1,
        le=16,
        exclude_if=lambda value: value == 4,
        description=(
            "Concurrent SHA-256 shard readers for committed task-pair, draft or DistMuon checkpoints. "
            "Integer 1–16, default 4, capped by the number of shards. More readers increase CPU and I/O "
            "pressure. This does not change DCP writers, file coverage or the commit barrier."
        ),
    )
    checkpoint_prefetch_depth: int = Field(
        default=0,
        strict=True,
        ge=0,
        le=4,
        exclude_if=lambda value: value == 0,
        description=(
            "Read up to this many 8 MiB blocks concurrently per DCP shard during integrity checks. "
            "Zero keeps the sequential reader. The payload budget is 8 MiB times depth per active shard."
        ),
    )
    startup_timeout_seconds: float = Field(
        default=600.0,
        strict=True,
        gt=0,
        description=(
            "Positive timeout in seconds for the entire mesh, actor and service startup. Defaults to 600. "
            "A timeout cancels the pending start and triggers teardown."
        ),
    )
    shutdown_timeout_seconds: float = Field(
        default=120.0,
        strict=True,
        gt=0,
        description="Positive timeout in seconds shared by all actor and mesh cleanup operations. Defaults to 120.",
    )
    trainer_cache_release_free_fraction: float | None = Field(
        default=None,
        strict=True,
        gt=0,
        lt=1,
        exclude_if=lambda value: value is None,
        description=(
            "Optional free GPU memory threshold strictly between 0 and 1. Before each optimizer-warm update "
            "(policy version > 0), ranks below this threshold release unused CUDA allocator blocks once before "
            "image preprocessing. This can reduce retries but synchronizes affected ranks. None skips the check."
        ),
    )
    trainer_tail_cache_release_free_fraction: float | None = Field(
        default=None,
        strict=True,
        gt=0,
        lt=1,
        exclude_if=lambda value: value is None,
        description=(
            "Optional free GPU memory threshold strictly between 0 and 1. During synchronous GRPO updates "
            "with policy version > 0 and at least two microbatches, each trainer checks once before the final "
            "microbatch forward. Ranks below the threshold release unused CUDA blocks. None skips the check."
        ),
    )
    sleep_preserve_parameter_names: list[str] = Field(
        default_factory=list,
        description=(
            "Parameter-name globs for frozen weights retained by vLLM during weight publication on either "
            "placement. These weights need no resend. Defaults to an empty list."
        ),
    )

    @field_validator("device_ids", mode="before")
    @classmethod
    def _ids(cls, value: Any) -> tuple[str, ...] | None:
        return validate_device_ids(value)

    @model_validator(mode="after")
    def _validate_workers(self) -> Self:
        if self.global_rollout_pool and self.rollout_workers != 1:
            raise ValueError("resources.global_rollout_pool requires exactly one concurrent rollout worker")
        return self

    @model_serializer(mode="wrap")
    def _serialize(self, handler, info):
        values = handler(self)
        # Keep the union discriminator even in compact recipe dumps.
        if (info.include is None or "placement" in info.include) and not (info.exclude and "placement" in info.exclude):
            values["placement"] = self.placement
        if isinstance(self, ColocatedGPUConfig):
            # An omitted trainer count tracks gpus on later edits. Likewise the
            # dedicated default disappears when all cards become shared.
            for name in ("trainer_gpus", "dedicated_gpu_memory_utilization"):
                if name not in self.model_fields_set:
                    values.pop(name, None)
        return values


class ColocatedGPUConfig(_GPUConfig):
    """One TP1 generator per GPU, with trainers on a prefix of the same allocation."""

    placement: Literal["colocated"] = Field(
        default="colocated", description="Serialized placement tag for shared trainer and generator GPUs."
    )
    gpus: int = Field(
        default=8, strict=True, ge=1, description="Total GPU count and number of TP1 generators. Defaults to 8."
    )
    trainer_gpus: int = Field(
        default_factory=lambda data: data["gpus"],
        strict=True,
        ge=1,
        description=(
            "Trainer GPU count, from 1 through gpus. Omit to follow gpus. Trainers share the first "
            "trainer_gpus devices with generators. Remaining devices run only generators."
        ),
    )
    shared_gpu_memory_utilization: float = Field(
        default=0.40,
        strict=True,
        gt=0,
        lt=1,
        description=(
            "vLLM memory target on each shared GPU, strictly between 0 and 1. Defaults to 0.40. "
            "Leave room for the resident trainer, collective buffers and generator wake-up."
        ),
    )
    dedicated_gpu_memory_utilization: float | None = Field(
        default_factory=lambda data: _DEFAULT_DEDICATED_UTILIZATION if data["trainer_gpus"] < data["gpus"] else None,
        strict=True,
        gt=0,
        lt=1,
        description=(
            "vLLM memory target on generator-only GPUs, strictly between 0 and 1. Defaults to 0.85 when "
            "trainer_gpus < gpus. Omit when every GPU is shared."
        ),
    )
    sleep_level: Literal[1, 2] = Field(
        default=1,
        description=(
            "All replicas sleep before training, including generator-only replicas. Level 1 backs up weights "
            "to host memory and discards KV cache. Level 2 also discards weights and requires the verified "
            "Mini factory DSpark retention and complete target reload."
        ),
    )
    sleep_mode_offload_cudagraph: bool = Field(
        default=False,
        strict=True,
        description=(
            "Back up CUDA graph memory to host during sleep and restore it on wake. Defaults to false. "
            "Requires generator.enforce_eager=False. Trades GPU memory for host memory and copy time."
        ),
    )
    release_trainer_cache_before_generator_start: bool = Field(
        default=False,
        strict=True,
        exclude_if=lambda value: not value,
        description=(
            "Release unused trainer CUDA cache after initialization and policy-version validation, before "
            "starting any vLLM replica. Defaults to false."
        ),
    )

    @field_validator("sleep_level", mode="before")
    @classmethod
    def _sleep_level(cls, value: Any) -> int:
        if type(value) is not int or value not in (1, 2):
            raise ValueError(f"sleep_level must be integer 1 or 2, got {value!r}")
        return value

    @model_validator(mode="after")
    def _validate_placement(self) -> Self:
        if self.trainer_gpus > self.gpus:
            raise ValueError(f"resources.trainer_gpus={self.trainer_gpus} must not exceed resources.gpus={self.gpus}")
        if self.trainer_gpus == self.gpus and "dedicated_gpu_memory_utilization" in self.model_fields_set:
            raise ValueError(
                "Omit resources.dedicated_gpu_memory_utilization unless resources.trainer_gpus < resources.gpus"
            )
        if self.trainer_gpus < self.gpus and self.dedicated_gpu_memory_utilization is None:
            raise ValueError("resources.dedicated_gpu_memory_utilization must be a fraction when trainer_gpus < gpus")
        _check_count(self.device_ids, self.allocated_gpu_count)
        return self

    @property
    def is_colocated(self) -> Literal[True]:
        return True

    @property
    def allocated_gpu_count(self) -> int:
        return self.gpus

    @property
    def generator_gpus(self) -> int:
        return self.gpus

    def gpu_memory_for_replica(self, index: int) -> float:
        """Return the vLLM budget for a zero-based generator replica."""
        _check_replica(index, self.generator_gpus)
        if index < self.trainer_gpus:
            return self.shared_gpu_memory_utilization
        if self.dedicated_gpu_memory_utilization is None:
            raise ValueError("Missing dedicated GPU budget for a generator-only replica")
        return self.dedicated_gpu_memory_utilization


class DisjointGPUConfig(_GPUConfig):
    """Dedicated trainer, generator and optional vector environment GPUs, in that order."""

    placement: Literal["disjoint"] = Field(
        default="disjoint", description="Serialized placement tag for separate trainer and generator GPUs."
    )
    trainer_gpus: int = Field(
        default=4, strict=True, ge=1, description="Positive number of trainer-only GPUs. Defaults to 4."
    )
    generator_gpus: int = Field(
        default=4, strict=True, ge=1, description="Positive number of generator-only GPUs. Defaults to 4."
    )
    environment_gpus: int = Field(
        default=0,
        strict=True,
        ge=0,
        exclude_if=lambda count: count == 0,
        description=(
            "Dedicated GPUs after the generator devices, one vector environment worker per GPU. "
            "Set a positive integer for VectorEnvironmentConfig only. Defaults to 0."
        ),
    )
    dedicated_gpu_memory_utilization: float = Field(
        default=_DEFAULT_DEDICATED_UTILIZATION,
        strict=True,
        gt=0,
        lt=1,
        description="vLLM memory target on each generator GPU, strictly between 0 and 1. Defaults to 0.85.",
    )
    trainer_post_step_cache_release_free_fraction: float | None = Field(
        default=None,
        strict=True,
        gt=0,
        lt=1,
        exclude_if=lambda value: value is None,
        description=(
            "Optional free GPU memory threshold strictly between 0 and 1. After a warm optimizer update "
            "(input policy version > 0), ranks below the threshold return unused CUDA allocator blocks before "
            "publishing weights. This can synchronize affected ranks. None skips the check."
        ),
    )

    @model_validator(mode="after")
    def _validate_placement(self) -> Self:
        _check_count(self.device_ids, self.allocated_gpu_count)
        return self

    @property
    def is_colocated(self) -> Literal[False]:
        return False

    @property
    def allocated_gpu_count(self) -> int:
        return self.trainer_gpus + self.generator_gpus + self.environment_gpus

    def gpu_memory_for_replica(self, index: int) -> float:
        """Return the vLLM budget for a zero-based generator replica."""
        _check_replica(index, self.generator_gpus)
        return self.dedicated_gpu_memory_utilization


def replica_request_limit(credits: int, replicas: int) -> int:
    """Bound any one TP1 replica without increasing the pool's total credits."""
    return (credits + replicas - 1) // replicas


def resolve_generator_slots(
    resources: ColocatedGPUConfig | DisjointGPUConfig,
    generator: RLGeneratorConfig | VLLMConfig,
    *,
    replicas: int,
) -> int:
    """Use the same sequence budget at validation, admission and server launch."""
    if type(replicas) is not int or replicas != resources.generator_gpus:
        raise ValueError(
            f"Serving replicas={replicas!r} must match resources.generator_gpus={resources.generator_gpus}."
        )
    limit = replica_request_limit(resources.max_concurrent_rollouts, replicas)
    slots = generator.max_num_seqs if generator.max_num_seqs is not None else limit
    if resources.global_rollout_pool and slots < limit:
        raise ValueError(
            f"generator.max_num_seqs={slots} must be at least {limit} "
            f"for resources.max_concurrent_rollouts={resources.max_concurrent_rollouts} "
            f"and resources.generator_gpus={replicas} with resources.global_rollout_pool=True"
        )
    generator.check_token_budget(slots)
    return slots


def is_gpu_uuid(value: str) -> bool:
    """Accept only a complete CUDA GPU UUID, never a prefix alias."""
    return re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", value) is not None


def plan_device_partition(
    device_ids: Sequence[str], resources: ColocatedGPUConfig | DisjointGPUConfig
) -> tuple[list[str], list[str], list[str]]:
    """Partition an ordered grant of logical IDs or already resolved physical GPU UUIDs."""
    ids = list(device_ids)
    if (
        isinstance(device_ids, str)
        or len(ids) != resources.allocated_gpu_count
        or any(not isinstance(device, str) or not device for device in ids)
        or len({device.lower() for device in ids}) != len(ids)
    ):
        raise ValueError(f"resources require exactly {resources.allocated_gpu_count} unique device IDs")
    # The launch mask is validated before mapping ordinals to physical UUIDs.
    if not all(is_gpu_uuid(device) for device in ids):
        validate_device_ids(ids)
    trainer = ids[: resources.trainer_gpus]
    start = 0 if resources.is_colocated else resources.trainer_gpus
    end = start + resources.generator_gpus
    generators = ids[start:end]
    if len(trainer) != resources.trainer_gpus or len(generators) != resources.generator_gpus:
        raise ValueError("device assignment disagrees with resources.trainer_gpus or resources.generator_gpus")
    return trainer, generators, ids[end:]


def plan_role_device_ids(
    device_ids: Sequence[str], resources: ColocatedGPUConfig | DisjointGPUConfig
) -> tuple[list[str], list[str]]:
    """Return the two-role layout only when there are no environment devices."""
    trainer, generators, environments = plan_device_partition(device_ids, resources)
    if environments:
        raise ValueError("resources.environment_gpus requires plan_device_partition to retain all three roles")
    return trainer, generators
