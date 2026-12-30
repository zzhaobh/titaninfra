"""Physical ownership and logical activation estimates. No measured savings are inferred."""

import subprocess
import sys
from dataclasses import replace
from math import prod
from pathlib import Path

import pytest

from tests.conftest import make_test_model_config, make_test_train_config
from tests.test_preflight_costs import _estimate, _mini, _phase, _sft
from titaninfra.config import DSparkConfig
from titaninfra.planning import costs
from titaninfra.planning.shapes import ShapeReport, _trace, parameter_ownership


def test_vision_ownership_needs_no_training_or_serving_stack():
    script = """
import sys

blocked = {"torch", "torchtitan", "vllm", "titaninfra.engine", "titaninfra.rl", "titaninfra.models.inkling2_loop"}
class Guard:
    def find_spec(self, fullname, path, target=None):
        if fullname in blocked:
            raise AssertionError(fullname)
sys.meta_path.insert(0, Guard())
from tests.conftest import make_test_model_config, make_test_train_config
from titaninfra.planning.shapes import inspect_shapes, parameter_ownership

model = make_test_model_config(name="inkling2_loop/Mini", ep=8)
train = make_test_train_config(vision_training={"connector": {"freeze": True}})
shapes = inspect_shapes(model, dp_shard=8)
owners = parameter_ownership(model, train, shapes)
assert owners.frozen_parameters == 4096 * (4096 + 2304)
assert not blocked.intersection(sys.modules)
"""
    subprocess.run(
        [sys.executable, "-B", "-c", script], check=True, cwd=Path(__file__).resolve().parents[1], timeout=30
    )


@pytest.mark.parametrize("freeze_backbone", [True, False])
@pytest.mark.parametrize("freeze_connector", [True, False])
def test_vision_costs_follow_the_physical_groups(freeze_backbone, freeze_connector):
    model = _mini(ep=8)
    train = make_test_train_config(
        vision_training={"backbone": {"freeze": freeze_backbone}, "connector": {"freeze": freeze_connector}}
    )
    shapes, report = _estimate(model, train)
    owners = parameter_ownership(model, train, shapes)
    merger = 4096 * (4096 + 2304)
    frozen = freeze_backbone * (shapes.global_vision_parameters - merger) + freeze_connector * merger
    assert owners.frozen_parameters == frozen
    assert owners.trainable_parameters + frozen == shapes.global_parameters
    for rank, local in enumerate(shapes.local_parameters):
        backbone = shapes.local_vision_parameters[rank] - merger // 8
        active = local - freeze_backbone * backbone - freeze_connector * (merger // 8)
        phase = _phase(report.ranks[rank])
        assert phase.weights_bytes == 4 * local
        assert phase.gradients_bytes == 4 * active
        assert phase.optimizer_bytes == 8 * active
    if frozen:
        assert any("input gradients" in line for line in report.pending)


def _tied():
    return _trace(
        ShapeReport(
            hidden_size=8,
            num_layers=3,
            effective_layers=3,
            aliases=(("lm_head.weight", "tok_embeddings.weight"),),
            tied_embeddings=True,
        ),
        {
            "tok_embeddings.weight": ((64, 8), "dense"),
            "layers.1.proj.weight": ((8, 8), "dense"),
            "layers.0.norm.weight": ((8,), "dense"),
        },
        2,
        1,
    )


def _decoder():
    return make_test_model_config(name="qwen3/8B", reduce_dtype="fp32")


def test_tied_projection_and_frozen_middle_layer_still_need_forward_and_input_gradients():
    model = _decoder()
    base = make_test_train_config()
    train = base.model_copy(update={"freeze_params": [r"^(tok_embeddings|lm_head|layers\.1\.proj)\.weight$"]})
    shapes = _tied()
    _, unmodified = _estimate(model, base, shapes=shapes, gpus=2)
    _, frozen = _estimate(model, train, shapes=shapes, gpus=2)
    owners = parameter_ownership(model, train, shapes)
    assert owners.trainable == ("layers.0.norm.weight",)
    assert owners.frozen_parameters == 512 + 64
    for rank in frozen.ranks:
        phase = _phase(rank)
        reference = _phase(unmodified.ranks[rank.device_id])
        assert phase.activations_bytes == reference.activations_bytes == 3 * 8 * train.seq_len * 2
        assert phase.weights_bytes == reference.weights_bytes == (512 + 64 + 8) // 2 * 4
        assert phase.gradients_bytes == 8 // 2 * 4
        assert phase.optimizer_bytes == 8 // 2 * 8
        # BF16 for the largest gathered weight, FP32 only for active gradients.
        assert phase.collective_buffer_bytes == max(512 * 2, 8 * 4)
    sent = {c.operation: c.sent_bytes_per_rank for c in frozen.collectives}
    assert sent == {"all_gather": 512 + 64 + 8, "reduce_scatter": 8 * 4 // 2}


@pytest.mark.parametrize(
    ("pattern", "reason"),
    [
        ("lm_head", "Conflicting freeze_params"),
        ("not_registered", "matched no training parameter"),
        (".*", "No trainable target parameters"),
    ],
)
def test_complete_physical_owners_catch_conflicts(pattern, reason):
    train = make_test_train_config(freeze_params=[pattern])
    with pytest.raises(ValueError, match=reason):
        _estimate(_decoder(), train, shapes=_tied(), gpus=2)


def test_calibration_preserves_state_and_reductions():
    # Mini Grain rejects calibration with a frozen visual encoder. Keep the legacy cost control.
    model = _mini(ep=8)
    train = _sft(data_loading="full_preload")
    calibration = _sft(data_loading="full_preload", moe_bias_schedule={"calibration_steps": 2})
    _, ordinary = _estimate(model, train)
    _, scheduled = _estimate(model, calibration)
    assert scheduled.ranks == ordinary.ranks
    assert scheduled.collectives == ordinary.collectives
    assert all(_phase(rank).gradients_bytes and _phase(rank).optimizer_bytes for rank in scheduled.ranks)
    assert any("calibration" in note for note in scheduled.assumptions)


@pytest.mark.parametrize(
    "loading",
    [
        {"resume_from": "/history/step-4"},
        {"initial_load_path": "/initial/step-2"},
        {"resume_from": "/history/step-4", "initial_load_path": "/seed", "initial_load_model_only": True},
    ],
)
def test_preload_restore_needs_group_evidence_before_claiming_savings(loading):
    model = _mini(ep=8)
    train = _sft(data_loading="full_preload", **loading)
    shapes, report = _estimate(model, train)
    assert parameter_ownership(model, train, shapes) is None
    phase = _phase(report.ranks[0])
    assert phase.weights_bytes == shapes.local_parameters[0] * 4
    assert phase.gradients_bytes is phase.optimizer_bytes is phase.estimated_bytes is None
    assert any("historical zero-LR" in line for line in report.pending)


def test_model_only_costs_are_conditional_until_the_checkpoint_folder_is_checked():
    model = _mini(ep=8)
    seed = _sft(data_loading="full_preload", initial_load_path="/seed", initial_load_model_only=True)
    _, conditional = _estimate(model, seed)
    assert any("assume no saved optimizer" in line for line in conditional.assumptions)
    assert any("takes precedence over model-only" in line for line in conditional.pending)
    # Explicit optimizer exclusion prevents a local DCP from supplying old zero-LR groups.
    reset = seed.model_copy(update={"resume_from": "/history/step-4", "exclude_from_loading": ["optimizer"]})
    shapes, fresh = _estimate(model, reset)
    assert fresh.ranks == conditional.ranks
    assert _phase(fresh.ranks[0]).gradients_bytes == 4 * (
        shapes.local_parameters[0] - shapes.local_vision_parameters[0]
    )
    assert not any("historical zero-LR" in line for line in fresh.pending)


def test_costs_use_the_same_resolution_including_unknown(monkeypatch):
    model, train = _decoder(), make_test_train_config()
    shapes = _tied()
    owners = parameter_ownership(model, train, shapes)
    _, expected = _estimate(model, train, shapes=shapes, gpus=2)

    def unexpected(*args, **kwargs):
        pytest.fail("Re-resolved ownership after planning")

    monkeypatch.setattr(costs, "parameter_ownership", unexpected)
    _, observed = _estimate(model, train, shapes=shapes, gpus=2, ownership=owners)
    assert observed == expected
    _, unknown = _estimate(model, train, shapes=shapes, gpus=2, ownership=None)
    assert _phase(unknown.ranks[0]).gradients_bytes is None
    assert _phase(unknown.ranks[0]).optimizer_bytes is None


def test_incomplete_physical_inventory_keeps_training_cost_pending():
    model, train = _decoder(), make_test_train_config()
    shapes = _tied()
    first, middle, last = shapes.layouts
    for broken in (
        replace(shapes, layouts=(middle, last)),
        replace(shapes, layouts=(first, first, last)),
        replace(shapes, aliases=(("lm_head.weight", "not_present.weight"),)),
        replace(shapes, layouts=(first, middle._replace(names=(*middle.names, "lm_head.weight")), last)),
        replace(shapes, local_parameters=(shapes.local_parameters[0] + 1, shapes.local_parameters[1] - 1)),
    ):
        assert parameter_ownership(model, train, broken) is None
        _, report = _estimate(model, train, shapes=broken, gpus=2)
        assert _phase(report.ranks[0]).optimizer_bytes is None
        assert any("physical shards" in line for line in report.pending)


def test_frozen_expert_reductions_are_separate_from_dense_dp_and_dispatch():
    # The Mini Grain adapter only supports the vision_encoder freeze scope.
    model = _mini(ep=4)
    train = make_test_train_config(data_loading="full_preload", freeze_params=[r"\.routed_experts\."])
    shapes, report = _estimate(model, train)
    frozen = sum(prod(p.shape) * sum(".routed_experts." in name for name in p.names) for p in shapes.layouts)
    assert frozen == 24 * 128 * 3 * 1152 * 2304
    sent = {(c.axis, c.operation): c.sent_bytes_per_rank for c in report.collectives}
    assert sent["edp_shard", "all_gather"] == frozen // 4
    assert sent["edp_shard", "reduce_scatter"] == 0
    assert sent["dp_shard", "reduce_scatter"] == 4 * (shapes.global_parameters - frozen) * 7 // 8
    assert sent["ep", "dispatch"] == sent["ep", "combine"] > 0


@pytest.mark.parametrize("matrix", [False, True], ids=["adamw", "dist-muon"])
def test_draft_only_charges_target_forward_without_target_optimizer(matrix):
    from recipes.inkling2_mini import sft

    model = sft.model
    train = sft.train if matrix else _sft()
    request = DSparkConfig(raw_model_path="/unopened", draft_only=True)
    offline = train.model_copy(update={"speculative": request})
    shapes, ordinary = _estimate(model, train)
    _, report = _estimate(model, offline, shapes=shapes)
    for rank, local in zip(report.ranks, shapes.local_parameters, strict=True):
        assert rank.weight_lower_bound_bytes == 2 * local
        for name in ("training", "optimizer"):
            phase = _phase(rank, name)
            assert phase.weights_bytes == 4 * local
            assert phase.gradients_bytes == phase.optimizer_bytes == 0
        assert _phase(rank).activations_bytes is None
        assert _phase(rank).estimated_bytes is None
    assert any("private draft" in line for line in report.pending)
    assert not any("DistMuon" in line for line in report.pending)
    for baseline, current in zip(ordinary.collectives, report.collectives, strict=True):
        if baseline.operation == "reduce_scatter":
            assert current.sent_bytes_per_rank == 0 < baseline.sent_bytes_per_rank
        else:
            assert current == baseline
    with pytest.raises(ValueError, match="fully frozen"):
        _estimate(model, offline, shapes=shapes, ownership=parameter_ownership(model, train, shapes))


def test_draft_only_capacity_uses_frozen_storage_floor_without_promising_a_peak():
    model = _mini(ep=8)
    train = _sft(speculative=DSparkConfig(raw_model_path="/unopened", draft_only=True))
    shapes, report = _estimate(model, train, gb=8)
    assert not report.capacity_violations
    for rank in report.ranks:
        assert rank.weight_lower_bound_bytes < report.capacity_bytes < _phase(rank).weights_bytes
    assert any("preserve_dtype_params" in note for note in report.pending)
    assert report.compare_peaks("step", {0: 10_000_000_000})[0].estimated_bytes is None

    _, insufficient = _estimate(model, train, shapes=shapes, gb=6)
    assert len(insufficient.capacity_violations) == len(shapes.local_parameters)
    assert f"{2 * shapes.local_parameters[0]} bytes" in insufficient.capacity_violations[0]
    assert "frozen target" in insufficient.capacity_violations[0]

    _, offloaded = _estimate(model.model_copy(update={"cpu_offload": True}), train, shapes=shapes, gb=1)
    assert not offloaded.capacity_violations
    for rank, local in zip(offloaded.ranks, shapes.local_parameters, strict=True):
        assert rank.weight_lower_bound_bytes == _phase(rank).weights_bytes == 0
        assert _phase(rank).host_offload_bytes == local * 4


@pytest.mark.parametrize(("dtype", "width"), [("fp32", 4), ("bf16", 2)])
def test_draft_only_equal_storage_and_compute_widths(dtype, width):
    # Exercise the byte estimator in isolation, independently of device admission.
    model = _mini(ep=8, param_dtype=dtype, dtype=dtype)
    train = _sft(speculative=DSparkConfig(raw_model_path="/unopened", draft_only=True))
    shapes, report = _estimate(model, train)
    for rank, local in zip(report.ranks, shapes.local_parameters, strict=True):
        assert rank.weight_lower_bound_bytes == _phase(rank).weights_bytes == width * local


def test_draft_only_missing_layout_has_no_target_state_but_unknown_resident_weights():
    train = _sft(speculative=DSparkConfig(raw_model_path="/unopened", draft_only=True))
    _, report = _estimate(_mini(ep=8), train, layouts=False)
    phase = _phase(report.ranks[0])
    assert phase.gradients_bytes == phase.optimizer_bytes == 0
    assert phase.weights_bytes is phase.estimated_bytes is None
    assert report.ranks[0].weight_lower_bound_bytes is None
    assert any("forward gathers" in line for line in report.pending)
