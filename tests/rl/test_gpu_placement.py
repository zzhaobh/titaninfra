"""CPU-only contracts for the public RL GPU placement types."""

import json
from typing import Annotated

import pytest
from pydantic import Field, TypeAdapter, ValidationError

from titaninfra.config import ColocatedGPUConfig, DisjointGPUConfig

_PLACEMENTS = (ColocatedGPUConfig, DisjointGPUConfig)
_RESOURCE = TypeAdapter(Annotated[ColocatedGPUConfig | DisjointGPUConfig, Field(discriminator="placement")])


@pytest.mark.parametrize("cls", _PLACEMENTS)
def test_shared_worker_defaults_and_frozen_fields(cls):
    resource = cls()
    assert resource.device_ids is None
    assert resource.allocated_gpu_count == 8
    assert resource.rollout_workers == 1 and resource.max_concurrent_rollouts == 8
    assert resource.max_concurrent_rollout_groups == 1 and not resource.global_rollout_pool
    assert resource.checkpoint_hash_workers == 4
    assert (resource.startup_timeout_seconds, resource.shutdown_timeout_seconds) == (600.0, 120.0)
    assert resource.trainer_cache_release_free_fraction is None
    assert resource.trainer_tail_cache_release_free_fraction is None
    assert resource.sleep_preserve_parameter_names == []
    with pytest.raises(ValidationError, match="frozen"):
        resource.trainer_gpus = 1
    tuned = resource.model_copy(
        update={
            "global_rollout_pool": True,
            "max_concurrent_rollouts": 23,
            "max_concurrent_rollout_groups": 17,
            "checkpoint_hash_workers": 16,
            "startup_timeout_seconds": 30,
            "shutdown_timeout_seconds": 0.5,
            "sleep_preserve_parameter_names": ["visual.*", "draft.*"],
            "trainer_cache_release_free_fraction": 0.04,
            "trainer_tail_cache_release_free_fraction": 0.08,
        }
    )
    assert tuned.allocated_gpu_count == resource.allocated_gpu_count
    assert _RESOURCE.validate_json(tuned.model_dump_json()) == tuned
    with pytest.raises(ValidationError, match="global_rollout_pool.*one concurrent rollout worker"):
        tuned.model_copy(update={"rollout_workers": 2})


def test_all_shared_tracks_allocation_across_edits_and_reload():
    automatic = ColocatedGPUConfig()
    assert automatic.is_colocated and automatic.gpus == automatic.trainer_gpus == automatic.generator_gpus == 8
    assert automatic.sleep_level == 1 and not automatic.sleep_mode_offload_cudagraph
    assert not automatic.release_trainer_cache_before_generator_start
    assert automatic.dedicated_gpu_memory_utilization is None
    assert [automatic.gpu_memory_for_replica(i) for i in range(8)] == [0.40] * 8
    payload = automatic.model_dump()
    assert payload["placement"] == "colocated"
    assert {"trainer_gpus", "generator_gpus", "dedicated_gpu_memory_utilization"}.isdisjoint(payload)
    for source in (automatic, _RESOURCE.validate_python(payload), _RESOURCE.validate_json(automatic.model_dump_json())):
        resized = source.model_copy(update={"gpus": 6})
        assert resized.trainer_gpus == resized.generator_gpus == resized.allocated_gpu_count == 6
        assert resized.dedicated_gpu_memory_utilization is None
    explicit = automatic.model_copy(update={"trainer_gpus": 8})
    assert explicit.model_dump()["trainer_gpus"] == 8
    pinned = _RESOURCE.validate_json(explicit.model_dump_json())
    assert pinned.model_copy(update={"gpus": 12}).trainer_gpus == 8
    with pytest.raises(ValidationError, match="trainer_gpus=8.*gpus=6"):
        pinned.model_copy(update={"gpus": 6})


def test_partial_uses_two_budgets_and_full_sharing_drops_only_the_implicit_budget():
    partial = ColocatedGPUConfig(gpus=8, trainer_gpus=4, release_trainer_cache_before_generator_start=True)
    assert partial.is_colocated
    assert (partial.trainer_gpus, partial.generator_gpus, partial.allocated_gpu_count) == (4, 8, 8)
    assert partial.dedicated_gpu_memory_utilization == 0.85
    assert [partial.gpu_memory_for_replica(i) for i in range(8)] == [0.40] * 4 + [0.85] * 4
    restored = _RESOURCE.validate_json(partial.model_dump_json())
    assert restored.model_copy(update={"trainer_gpus": 8}).dedicated_gpu_memory_utilization is None

    tuned = partial.model_copy(
        update={
            "shared_gpu_memory_utilization": 0.31,
            "dedicated_gpu_memory_utilization": 0.72,
            "sleep_level": 2,
            "sleep_mode_offload_cudagraph": True,
        }
    )
    assert [tuned.gpu_memory_for_replica(i) for i in range(8)] == [0.31] * 4 + [0.72] * 4
    assert _RESOURCE.validate_python(tuned.model_dump(mode="json")) == tuned
    with pytest.raises(ValidationError, match="dedicated_gpu_memory_utilization.*trainer_gpus < resources.gpus"):
        tuned.model_copy(update={"trainer_gpus": 8})


def test_disjoint_reserves_both_roles_without_sleep():
    config = DisjointGPUConfig()
    assert not config.is_colocated and (config.trainer_gpus, config.generator_gpus) == (4, 4)
    assert config.trainer_post_step_cache_release_free_fraction is None
    assert config.model_dump()["placement"] == "disjoint"
    assert not hasattr(config, "sleep_level")
    assert [config.gpu_memory_for_replica(i) for i in range(4)] == [0.85] * 4
    tuned = config.model_copy(
        update={
            "trainer_gpus": 2,
            "generator_gpus": 6,
            "dedicated_gpu_memory_utilization": 0.75,
            "trainer_post_step_cache_release_free_fraction": 0.05,
        }
    )
    assert tuned.allocated_gpu_count == 8
    assert [tuned.gpu_memory_for_replica(i) for i in range(6)] == [0.75] * 6
    assert _RESOURCE.validate_json(tuned.model_dump_json()) == tuned


@pytest.mark.parametrize("cls", _PLACEMENTS)
def test_discriminator_required_in_union_and_preserved_in_compact_dump(cls):
    config = cls()
    compact = config.model_dump(exclude_unset=True)
    assert compact == {"placement": config.placement}
    assert _RESOURCE.validate_python(compact) == config
    with pytest.raises(ValidationError, match="union_tag_not_found"):
        _RESOURCE.validate_json(json.dumps(config.model_dump(exclude={"placement"})))
    with pytest.raises(ValidationError, match="union_tag_invalid"):
        _RESOURCE.validate_python({"placement": "other"})
    with pytest.raises(ValidationError, match="placement"):
        config.model_copy(update={"placement": "other"})


@pytest.mark.parametrize("cls", _PLACEMENTS)
def test_logical_devices_are_an_ordered_exact_allocation(cls):
    ids = ["7", "1", "3", "4", "0", "2", "5", "6"]
    config = cls(device_ids=ids)
    assert config.device_ids == tuple(ids)
    assert _RESOURCE.validate_json(config.model_dump_json()) == config
    assert config.model_dump(mode="json")["device_ids"] == ids
    for bad in (ids[:-1], ids + ["8"], ids[:-1] + ["1"], [], "01234567", set(ids)):
        with pytest.raises(ValidationError, match="device_ids"):
            cls(device_ids=bad)
    for bad in (True, 5, -1, "03", "-1", "1.0", "２", " 2", "", "GPU-uuid"):
        with pytest.raises(ValidationError, match="device_ids"):
            config.model_copy(update={"device_ids": ids[:-1] + [bad]})
    with pytest.raises(ValidationError, match="device_ids.*exactly"):
        config.model_copy(update={"gpus": 7} if config.is_colocated else {"generator_gpus": 3})
    for invalid in (-1, config.generator_gpus, True, 0.5, "0"):
        with pytest.raises(ValueError, match="replica index"):
            config.gpu_memory_for_replica(invalid)


@pytest.mark.parametrize("cls", _PLACEMENTS)
def test_legacy_keys_and_inapplicable_controls_fail_even_when_inactive(cls):
    invalid = dict(
        colocate_generators=False,
        colocated_gpu_memory_utilization=0.4,
        gpu_memory_utilization=0.85,
        enable_sleep_mode=False,
        is_colocated=False,
        allocated_gpu_count=8,
    )
    if cls is ColocatedGPUConfig:
        invalid.update(generator_gpus=8, trainer_post_step_cache_release_free_fraction=None)
    else:
        invalid.update(
            gpus=8,
            shared_gpu_memory_utilization=0.4,
            sleep_level=1,
            sleep_mode_offload_cudagraph=False,
            release_trainer_cache_before_generator_start=False,
        )
    for name, value in invalid.items():
        with pytest.raises(ValidationError, match=name):
            cls(**{name: value})


@pytest.mark.parametrize("cls", _PLACEMENTS)
def test_numeric_limits(cls):
    counts = (
        "trainer_gpus",
        "rollout_workers",
        "max_concurrent_rollouts",
        "max_concurrent_rollout_groups",
        "checkpoint_hash_workers",
        "gpus" if cls is ColocatedGPUConfig else "generator_gpus",
    )
    for count in counts:
        for value in (None, 0, -1, True, 1.0, "2"):
            with pytest.raises(ValidationError, match=count):
                cls(**{count: value})
    with pytest.raises(ValidationError, match="checkpoint_hash_workers"):
        cls(checkpoint_hash_workers=17)
    for seconds in ("startup_timeout_seconds", "shutdown_timeout_seconds"):
        for value in (0, -1, True, float("nan"), float("inf")):
            with pytest.raises(ValidationError, match=seconds):
                cls(**{seconds: value})

    fractions = [
        "trainer_cache_release_free_fraction",
        "trainer_tail_cache_release_free_fraction",
        "dedicated_gpu_memory_utilization",
    ]
    partial = cls(trainer_gpus=4)
    if cls is ColocatedGPUConfig:
        fractions.append("shared_gpu_memory_utilization")
    else:
        fractions.append("trainer_post_step_cache_release_free_fraction")
    for name in fractions:
        for value in (False, 0, -0.1, 1, 1.1, float("nan"), float("inf")):
            with pytest.raises(ValidationError, match=name):
                partial.model_copy(update={name: value})


def test_colocated_rejects_invalid_overlap_sleep_and_unused_dedicated_budget():
    with pytest.raises(ValidationError, match="trainer_gpus=5.*gpus=4"):
        ColocatedGPUConfig(gpus=4, trainer_gpus=5)
    for level in (False, True, 1.0, "2", 0, 3):
        with pytest.raises(ValidationError, match="sleep_level"):
            ColocatedGPUConfig(sleep_level=level)
    for value in (None, 0.85):
        with pytest.raises(ValidationError, match="dedicated_gpu_memory_utilization"):
            ColocatedGPUConfig(gpus=4, dedicated_gpu_memory_utilization=value)
    with pytest.raises(ValidationError, match="dedicated_gpu_memory_utilization"):
        ColocatedGPUConfig(gpus=8, trainer_gpus=4, dedicated_gpu_memory_utilization=None)
