"""Archived GPU plans are translated only after the original recipe checksum is verified."""

import hashlib
import json

import pytest

from tests.rl.public_config_fixtures import _make_config
from titaninfra.config import PipelinedConfig, RLConfig, ScheduleMode, SyncConfig
from titaninfra.config._gpu_manifest import migrate_gpu_manifest


def _archive(*, shared, replicas=2):
    fields = _make_config().model_dump(mode="json")
    fields["resources"] = dict(
        trainer_gpus=2,
        generator_gpus=replicas,
        colocate_generators=shared,
        colocated_gpu_memory_utilization=0.46,
        rollout_workers=1,
        max_concurrent_rollouts=8,
        device_ids=["6", "4", "1", "0", "2"],
    )
    fields["schedule"]["mode"] = "colocated_sleep" if shared else "static_disjoint"
    fields["generator"].update(
        gpu_memory_utilization=0.85,
        enable_sleep_mode=shared,
        sleep_level=1,
        sleep_preserve_parameter_names=["vision_tower.*"],
        sleep_mode_offload_cudagraph=False,
    )
    return fields


@pytest.mark.parametrize(
    "shared,replicas,ids,budgets",
    [
        (False, 2, ("6", "4", "1", "0"), [0.75, 0.75]),
        (True, 2, ("6", "4"), [0.46, 0.46]),
        (True, 3, ("6", "4", "1"), [0.46, 0.46, 0.75]),
    ],
)
def test_archive_preserves_physical_assignment(shared, replicas, ids, budgets):
    fields = _archive(shared=shared, replicas=replicas)
    fields["generator"]["gpu_memory_utilization"] = 0.75
    original = json.dumps(fields, sort_keys=True)
    checksum = hashlib.sha256(original.encode()).hexdigest()
    with pytest.raises(ValueError):
        RLConfig.model_validate(fields)
    restored = RLConfig.from_manifest(fields)
    assert hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest() == checksum
    assert restored.resources.device_ids == ids
    assert restored.resources.allocated_gpu_count == len(ids)
    assert restored.resources.is_colocated is shared
    assert isinstance(restored.schedule, SyncConfig)
    assert restored.physical_schedule is (ScheduleMode.COLOCATED_SLEEP if shared else ScheduleMode.STATIC_DISJOINT)
    servers = [restored.generator_for_replica(i) for i in range(replicas)]
    assert [s.gpu_memory_utilization for s in servers] == budgets
    assert all(
        s.enable_sleep_mode is shared and s.sleep_preserve_parameter_names == ["vision_tower.*"] for s in servers
    )
    modern = restored.model_dump(mode="json")
    assert "environment_gpus" not in modern["resources"]
    assert migrate_gpu_manifest(modern) == modern
    assert RLConfig.from_manifest(modern).model_dump(mode="json") == modern


def test_modern_zero_environment_count_does_not_change_the_verified_recipe():
    archived = _make_config().model_dump(mode="json")
    assert "environment_gpus" not in archived["resources"]
    explicit = {**archived, "resources": {**archived["resources"], "environment_gpus": 0}}
    before = json.dumps(explicit, sort_keys=True)
    assert RLConfig.from_manifest(explicit).model_dump(mode="json") == archived
    assert json.dumps(explicit, sort_keys=True) == before


def test_pipeline_keeps_its_own_mode_and_does_not_enable_resident_shared_sync():
    fields = _archive(shared=True)
    fields["schedule"] = PipelinedConfig().model_dump(mode="json")
    assert migrate_gpu_manifest(fields)["schedule"] == fields["schedule"]
    fields["schedule"] = {}
    with pytest.raises(ValueError, match="resident"):
        RLConfig.from_manifest(fields)


@pytest.mark.parametrize(
    "shared,section,key,value,message",
    [
        (True, "schedule", "mode", "static_disjoint", "resident"),
        (False, "schedule", "mode", "colocated_sleep", "schedule.mode"),
        (False, "generator", "enable_sleep_mode", True, "enable_sleep_mode"),
        (True, "generator", "enable_sleep_mode", False, "enable_sleep_mode"),
        (True, "resources", "trainer_gpus", 3, "trainer-only"),
        (True, "resources", "generator_gpus", 2.0, "generator_gpus"),
        (True, "resources", "colocate_generators", 1, "colocate_generators"),
        (True, "resources", "device_ids", ["2", "0", "2"], "device_ids"),
        (True, "resources", "device_ids", ["2"], "device_ids"),
        (False, "resources", "colocated_gpu_memory_utilization", True, "colocated_gpu_memory_utilization"),
        (True, "resources", "dedicated_gpu_memory_utilization", 0.85, "mix"),
        (True, "resources", "environment_gpus", 0, "mix"),
        (False, "resources", "environment_gpus", 1, "mix"),
        (True, "generator", "gpu_memory_utilization", 1.0, "gpu_memory_utilization"),
        (False, "generator", "sleep_mode_offload_cudagraph", True, "offload"),
    ],
)
def test_legacy_reader_fails_closed_on_unrepresentable_or_malformed_roles(shared, section, key, value, message):
    fields = _archive(shared=shared)
    fields[section][key] = value
    original = json.dumps(fields)
    with pytest.raises(ValueError, match=message):
        RLConfig.from_manifest(fields)
    assert json.dumps(fields) == original


def test_legacy_reader_never_guesses_a_new_placement():
    fields = _make_config().model_dump(mode="json")
    del fields["resources"]["placement"]
    with pytest.raises(ValueError, match="placement"):
        RLConfig.from_manifest(fields)


@pytest.mark.parametrize("reader", [RLConfig.model_validate, RLConfig.from_manifest])
@pytest.mark.parametrize("value", [None, False, {"enabled": False}, {"enabled": True}])
def test_removed_prompt_filter_is_rejected(reader, value):
    config = _make_config().model_dump(mode="json")
    assert "prompt_filter" not in config
    with pytest.raises(ValueError, match="prompt_filter"):
        reader({**config, "prompt_filter": value})
