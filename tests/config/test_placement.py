from __future__ import annotations

import pytest
from pydantic import ValidationError

from tests.rl.public_config_fixtures import _make_config
from titaninfra.config import ClusterConfig, preflight
from titaninfra.config.placement import (
    GPUSet,
    PlacementConfig,
    normalize_legacy_placement,
    resolve_placement,
)


def test_ordered_gpu_sets_resolve_to_ordered_role_ownership():
    requested = PlacementConfig(
        trainer_only=GPUSet(nodes=(2, 0), gpus=(3, 1)),
        generator_only=(GPUSet(nodes=(1,), gpus=(2, 0)), GPUSet(nodes=(3,), gpus=(4,))),
    )
    result = resolve_placement(requested, ClusterConfig(nodes=4, gpus_per_node=8))
    assert result.requested == requested
    assert result.resolved.trainer == ((2, 3), (2, 1), (0, 3), (0, 1))
    assert result.resolved.generator == ((1, 2), (1, 0), (3, 4))
    assert result.resolved.idle[:2] == ((0, 0), (0, 2))


def test_omitted_gpu_ids_select_all_slots_for_each_declared_node():
    requested = PlacementConfig(
        trainer_only=GPUSet(nodes=(1,)),
        generator_only=GPUSet(nodes=(0, 2)),
    )
    result = resolve_placement(requested, ClusterConfig(nodes=3, gpus_per_node=2))
    assert result.resolved.trainer == ((1, 0), (1, 1))
    assert result.resolved.generator == ((0, 0), (0, 1), (2, 0), (2, 1))
    assert result.requested_summary == {
        "trainer_only": "explicit nodes, all granted GPU slots",
        "generator_only": "explicit nodes, all granted GPU slots",
        "shared": "omitted",
        "environment_only": "omitted",
    }


@pytest.mark.parametrize(
    "placement, cluster, message",
    [
        (
            PlacementConfig(
                trainer_only=GPUSet(nodes=(0,), gpus=(0,)),
                generator_only=GPUSet(nodes=(0,), gpus=(0,)),
            ),
            ClusterConfig(nodes=1, gpus_per_node=2),
            "repeated.*trainer_only.*generator_only",
        ),
        (
            PlacementConfig(trainer_only=GPUSet(nodes=(1,), gpus=(0,)), generator_only=GPUSet(nodes=(0,), gpus=(0,))),
            ClusterConfig(nodes=1, gpus_per_node=2),
            "node 1.*outside",
        ),
        (
            PlacementConfig(trainer_only=GPUSet(nodes=(0,), gpus=(2,)), generator_only=GPUSet(nodes=(0,), gpus=(0,))),
            ClusterConfig(nodes=1, gpus_per_node=2),
            "GPU slot 2.*outside",
        ),
        (
            PlacementConfig(generator_only=GPUSet(nodes=(0,), gpus=(0,))),
            ClusterConfig(nodes=1, gpus_per_node=2),
            "trainer.*nonempty",
        ),
    ],
)
def test_preflight_rejects_overlap_out_of_range_and_empty_role(placement, cluster, message):
    with pytest.raises(ValueError, match=message):
        resolve_placement(placement, cluster)


def test_gpu_set_rejects_duplicate_nodes_or_gpu_slots():
    with pytest.raises(ValidationError, match="unique"):
        GPUSet(nodes=(0, 0), gpus=(1,))
    with pytest.raises(ValidationError, match="unique"):
        GPUSet(nodes=(0,), gpus=(1, 1))


def test_legacy_disjoint_config_is_migrated_with_device_order_preserved():
    requested = normalize_legacy_placement(
        {
            "placement": "disjoint",
            "trainer_gpus": 2,
            "generator_gpus": 1,
            "environment_gpus": 1,
            "device_ids": ("3", "1", "4", "0"),
        }
    )
    result = resolve_placement(requested, ClusterConfig(nodes=1, gpus_per_node=5))
    assert result.resolved.trainer == ((0, 3), (0, 1))
    assert result.resolved.generator == ((0, 4),)
    assert result.resolved.environment_only == ((0, 0),)


def test_legacy_colocated_normalization_preserves_intentional_sharing():
    requested = normalize_legacy_placement(
        {"placement": "colocated", "gpus": 3, "trainer_gpus": 2, "device_ids": ("2", "0", "1")}
    )
    result = resolve_placement(requested, ClusterConfig(nodes=1, gpus_per_node=3))
    assert result.resolved.trainer == ((0, 2), (0, 0))
    assert result.resolved.shared == ((0, 2), (0, 0))
    assert result.resolved.generator == ((0, 2), (0, 0), (0, 1))


def test_rl_optional_placement_matches_legacy_resource_ownership():
    config = _make_config()
    assert config.placement is None
    assert "placement" not in config.model_dump(mode="json", exclude_unset=True)

    normalized = normalize_legacy_placement(config.resources)
    explicit = config.model_copy(update={"placement": normalized})
    assert explicit.placement == normalized


def test_rl_rejects_explicit_placement_that_runtime_resources_would_not_use():
    config = _make_config()
    inconsistent = PlacementConfig(
        trainer_only=GPUSet(nodes=(0,), gpus=(0,)),
        generator_only=GPUSet(nodes=(0,), gpus=(1, 2)),
    )
    with pytest.raises(ValidationError, match="must match the single-host ownership"):
        config.model_copy(update={"placement": inconsistent})


def test_preflight_reports_requested_and_resolved_placement_for_legacy_match():
    config = _make_config()
    normalized = normalize_legacy_placement(config.resources)
    explicit = config.model_copy(update={"placement": normalized})
    candidate = preflight(rl=explicit, cluster=ClusterConfig(nodes=1, gpus_per_node=3)).require_valid()
    report = next(check.reason for check in candidate.checks if check.fields == ("placement", "resources"))
    assert "trainer=((0, 0), (0, 1))" in report
    assert "generator=((0, 2),)" in report
    assert "matches legacy runtime allocation" in report
