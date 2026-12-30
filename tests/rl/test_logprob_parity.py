import pytest
import torch

from titaninfra.config import RLDiagnosticsConfig, RolloutParityConfig


def check(mode, trainer, behavior, mask, **kwargs):
    from titaninfra.rl.diagnostics.parity import check_parity

    return check_parity(RolloutParityConfig(mode=mode, **kwargs), trainer, behavior, mask)


def test_default_off_skips_all_work():
    assert RLDiagnosticsConfig().parity.mode == "off"
    assert check("off", None, None, None) == {}


@pytest.mark.parametrize("mode", ["native", "bitwise", "report"])
def test_exact_and_masked(mode):
    x = torch.tensor([float("nan"), -1.0])
    result = check(mode, x, x, torch.tensor([False, True]))
    assert result["count"] == 1 and result["ulp"]["max"] == 0
    assert result["parity"]["mismatches"] == 0


def test_report_preserves_native_findings_and_rejects_invalid_data():
    x = torch.tensor([-1.0, -1.0])
    mask = torch.tensor([True, False])
    result = check("report", x, x, mask)
    assert result["parity"]["native_limit_failures"] == []
    result = check("report", x, x - 0.125, mask)
    assert result["parity"]["native_limit_failures"] == ["max_mean_abs_diff", "max_exceed_fraction"]
    assert result["abs_diff"]["over_0_1_count"] == result["count"] == 1
    assert result["abs_diff"]["over_0_1_excess_sum"] == pytest.approx(0.025)
    with pytest.raises(ValueError, match="non-finite"):
        check("report", x, x * torch.nan, mask)
    with pytest.raises(ValueError, match="empty"):
        check("report", x, x, torch.zeros_like(mask))


def test_one_ulp_boundary_and_positions():
    x = torch.tensor([-1., -1., -1.])
    y = x - 2**-23
    mask = torch.tensor([True, False, True])
    result = check("native", y, x, mask, max_ulp=1)
    assert result["ulp"]["max"] == 1
    assert result["abs_diff"]["p95"] == 2**-23
    assert result["parity"]["first_positions"] == [0, 2]
    with pytest.raises(ValueError, match="max_ulp"):
        check("native", y, x, mask, max_ulp=0)
    with pytest.raises(ValueError, match=r"mismatches.*2.*first_positions.*\[0, 2\]"):
        check("bitwise", y, x, mask)


def test_signed_zero_is_bitwise_mismatch():
    with pytest.raises(ValueError, match="mismatches"):
        check("bitwise", torch.tensor([0.]), torch.tensor([-0.]), torch.tensor([True]))


@pytest.mark.parametrize("field", ["max_mean_abs_diff", "max_exceed_fraction"])
def test_native_limits(field):
    with pytest.raises(ValueError, match=field):
        check("native", torch.tensor([-2.]), torch.tensor([-1.]), torch.tensor([True]), **{field: 0})


@pytest.mark.parametrize("size", [0, 3])
def test_empty_is_not_a_pass(size):
    x = torch.zeros(size)
    with pytest.raises(ValueError, match="empty"):
        check("bitwise", x, x, x.bool())


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_nonfinite(value):
    x = torch.tensor([value])
    for a, b in [(x, torch.zeros_like(x)), (torch.zeros_like(x), x)]:
        with pytest.raises(ValueError, match="non-finite"):
            check("native", a, b, torch.tensor([True]))


@pytest.mark.parametrize("field,value", [("max_ulp", -1), ("max_mean_abs_diff", float("inf")),
                                         ("max_exceed_fraction", 1.1), ("mode", "auto")])
def test_invalid_thresholds(field, value):
    with pytest.raises(ValueError, match=field):
        RLDiagnosticsConfig(parity={field: value})


def test_observer_rejects_nonfinite_original_behavior_after_writeback():
    from types import SimpleNamespace

    from tests.rl.test_loss_observer import _FakeInnerLoss, _logits_labels, _loss_inputs
    from titaninfra.rl.diagnostics.loss_observer import LogprobULPObserver
    from titaninfra.rl.diagnostics.parity import drain_checked

    observer = LogprobULPObserver(_FakeInnerLoss(), parity=RolloutParityConfig(mode="native"))
    logits, labels = _logits_labels(2, 3)
    batch = SimpleNamespace(labels=labels, **_loss_inputs(2, behavior=torch.tensor([-1., float("nan")])))
    observer.reset(microbatch_groups=[[batch]])
    batch.generator_logprobs = torch.zeros(2)
    observer(logits, labels, **_loss_inputs(2, behavior=batch.generator_logprobs))
    with pytest.raises(ValueError, match="non-finite"):
        drain_checked(observer)


def test_parity_alone_blocks_optimizer_on_divergence(monkeypatch, tmp_path):
    from tests.rl import test_trainer_service as service

    payloads = service._ulp_payloads()
    payloads[1]["loss_kwargs"]["generator_logprobs"][0] = -100.0
    config = service._ulp_config(tmp_path, parity=RolloutParityConfig(mode="bitwise"))
    fakes = service._initialize(service._make_service(
        monkeypatch, tmp_path, config=config, engine_loss_fn=service._FakeULPInnerLoss(),
        microbatch_payloads=payloads,
    ))
    with pytest.raises(ValueError, match="mismatches"):
        service._run(fakes.service.train_with_metrics(service._admitted_groups(fakes), expected_version=0))
    assert fakes.engine.num_completed_steps == 0
    assert fakes.engine.drains_at_optim == []


@pytest.mark.parametrize("counts,expected,fail", [([0, 3], 3, None), ([0, 0], 0, "empty"), ([0, 3], 4, "count")])
def test_distributed_parity_checks_global_mask(monkeypatch, counts, expected, fail):
    from types import SimpleNamespace

    from titaninfra.rl.diagnostics import parity

    monkeypatch.setattr(parity.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(parity.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(parity.dist, "get_rank", lambda: 0)

    def gather(output, local):
        output[:] = [local, (counts[1], expected, None)]

    monkeypatch.setattr(parity.dist, "all_gather_object", gather)
    x = torch.zeros(4)
    observer = SimpleNamespace(drain=lambda: check("native", x, x, x.bool()))
    if fail:
        with pytest.raises(ValueError, match=fail):
            parity.drain_checked(observer, expected_tokens=expected)
    else:
        result = parity.drain_checked(observer, expected_tokens=expected)
        assert result["count"] == 0 and result["reason"] == "empty_mask"
        assert result["global_count"] == 3 and result["ulp"]["max"] is None


@pytest.mark.parametrize("remote", [(0, 2, "rank 1: non-finite"), (0, 4, None)])
def test_distributed_parity_rejects_peer_failure_or_denominator_drift(monkeypatch, remote):
    from types import SimpleNamespace

    from titaninfra.rl.diagnostics import parity

    monkeypatch.setattr(parity.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(parity.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(parity.dist, "get_rank", lambda: 0)

    def gather(output, local):
        output[:] = [local, remote]

    monkeypatch.setattr(parity.dist, "all_gather_object", gather)
    values = torch.ones(2)
    observer = SimpleNamespace(drain=lambda: check("bitwise", values, values, values.bool()))
    with pytest.raises(ValueError, match="non-finite|count"):
        parity.drain_checked(observer, expected_tokens=2)


@pytest.mark.parametrize("field", ["labels", "temperature", "loss_mask", "advantages"])
def test_parity_rejects_a_shifted_loss_input_at_collective_drain(field):
    from types import SimpleNamespace

    from tests.rl.test_loss_observer import _FakeInnerLoss, _logits_labels, _loss_inputs
    from titaninfra.rl.diagnostics.loss_observer import LogprobULPObserver
    from titaninfra.rl.diagnostics.parity import drain_checked

    observer = LogprobULPObserver(_FakeInnerLoss(), parity=RolloutParityConfig(mode="native"))
    logits, labels = _logits_labels(5, 3)
    packed = dict(labels=labels, **_loss_inputs(5))
    batch = SimpleNamespace(**packed)
    observer.reset(microbatch_groups=[[batch]])
    for part in (slice(0, 2), slice(2, 5)):
        inputs = {name: tensor[part].clone() for name, tensor in packed.items()}
        if part.start == 2:
            values = inputs[field]
            values[1] = not values[1] if field == "loss_mask" else 0 if values[1] else 1
        observer(logits[part], **inputs)
    assert observer.num_observations == 2
    with pytest.raises(ValueError, match=rf"{field}.*microbatch 0.*offset 3"):
        drain_checked(observer)


def test_first_above_tolerance_and_max_report_actual_packed_indices():
    from titaninfra.rl.diagnostics.parity import check_parity

    behavior = torch.full((6,), -2.0)
    trainer = behavior + torch.tensor([0.0625, 1, -0.25, 0, 0.5, -0.5])
    mask = torch.tensor([True, False, True, False, True, True])
    report = check_parity(
        RolloutParityConfig(mode="native", max_mean_abs_diff=0.5, max_exceed_fraction=1.0),
        trainer,
        behavior,
        mask,
        sequence_ids=torch.tensor([0, 0, 0, 1, 1, 1]),
    )["parity"]
    assert report["first_positions"] == [0, 2, 4, 5]
    assert report["first_above_tolerance"] == {
        "packed_index": 2, "sequence_index": 0, "abs_diff": 0.25, "signed_diff": -0.25,
        "request_id": None, "response_offset": None,
    }
    assert report["max_abs_difference"] == {
        "packed_index": 4, "sequence_index": 1, "abs_diff": 0.5, "signed_diff": 0.5,
        "request_id": None, "response_offset": None,
    }


def test_parity_origin_identifies_turn_segment_token_offset_and_separates_age_from_drift():
    from titaninfra.rl.diagnostics.parity import check_parity
    from titaninfra.rl.diagnostics.response_origin import PackedResponseSpan

    report = check_parity(
        RolloutParityConfig(mode="native", abs_tolerance=0.1, max_mean_abs_diff=1.0, max_exceed_fraction=1.0),
        torch.tensor([-1.0, -1.25, -2.0]),
        torch.tensor([-1.0, -1.0, -2.0]),
        torch.tensor([False, True, False]),
        response_spans=(
            PackedResponseSpan(
                0, 3, "req-7", turn_index=2, segment_index=1, behavior_version=11, policy_age=1,
            ),
        ),
    )["parity"]

    assert report["first_above_tolerance"] == {
        "packed_index": 1,
        "sequence_index": None,
        "abs_diff": 0.25,
        "signed_diff": -0.25,
        "request_id": "req-7",
        "response_offset": 1,
        "turn_index": 2,
        "segment_index": 1,
        "token_offset": 1,
        "behavior_version": 11,
        "policy_age": 1,
    }
    assert report["numeric_drift_by_behavior_version"] == {
        "11": {"count": 1, "mean_abs_diff": 0.25, "max_abs_diff": 0.25, "exceed_fraction": 1.0}
    }
    assert report["policy_age_by_behavior_version"] == {"11": {"1": 1}}


def test_tolerance_boundary_does_not_report_an_exceedance():
    trainer = torch.tensor([-1.125])
    behavior = torch.tensor([-1.0])
    result = check("native", trainer, behavior, torch.tensor([True]), abs_tolerance=0.125, max_mean_abs_diff=1.0)
    report = result["parity"]
    assert report["first_above_tolerance"] is None
    assert report["max_abs_difference"]["packed_index"] == 0
    assert report["max_abs_difference"]["abs_diff"] == 0.125
    assert report["max_abs_difference"]["sequence_index"] is None
