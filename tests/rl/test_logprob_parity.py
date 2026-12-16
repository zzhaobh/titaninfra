import pytest
import torch

from titaninfra.rl.config import DiagnosticsConfig


def check(mode, trainer, behavior, mask, **kwargs):
    from titaninfra.rl.config import RolloutParityConfig
    from titaninfra.rl.diagnostics.parity import check_parity

    return check_parity(RolloutParityConfig(mode=mode, **kwargs), trainer, behavior, mask)


def test_default_off_skips_all_work():
    assert DiagnosticsConfig().parity.mode == "off"
    assert check("off", None, None, None) == {}


@pytest.mark.parametrize("mode", ["native", "bitwise"])
def test_exact_and_masked(mode):
    x = torch.tensor([float("nan"), -1.0])
    result = check(mode, x, x, torch.tensor([False, True]))
    assert result["count"] == 1 and result["ulp"]["max"] == 0
    assert result["parity"]["mismatches"] == 0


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
        DiagnosticsConfig(parity={field: value})


def test_observer_rejects_nonfinite_original_behavior_after_writeback():
    from types import SimpleNamespace

    from tests.rl.test_loss_observer import _FakeInnerLoss, _logits_labels, _loss_inputs
    from titaninfra.rl.config import RolloutParityConfig
    from titaninfra.rl.diagnostics.loss_observer import LogprobULPObserver
    from titaninfra.rl.diagnostics.parity import drain_checked

    observer = LogprobULPObserver(_FakeInnerLoss(), parity=RolloutParityConfig(mode="native"))
    batch = SimpleNamespace(generator_logprobs=torch.tensor([-1., float("nan")]))
    observer.reset(microbatch_groups=[[batch]])
    batch.generator_logprobs = torch.zeros(2)
    observer(*_logits_labels(2, 3), **_loss_inputs(2, behavior=batch.generator_logprobs))
    with pytest.raises(ValueError, match="non-finite"):
        drain_checked(observer)


def test_parity_alone_blocks_optimizer_on_divergence(monkeypatch, tmp_path):
    from tests.rl import test_trainer_service as service
    from titaninfra.rl.config import RolloutParityConfig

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
