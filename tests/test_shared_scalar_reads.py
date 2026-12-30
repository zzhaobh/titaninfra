"""Objective-independent scalar transfers, with the actual Grain and RL reductions."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from titaninfra.monitoring import scalars
from titaninfra.rl.diagnostics import train_metrics


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(()))

    def preprocess_inputs(self, batch, **kwargs):
        logits, labels, weights = batch
        return logits, labels, {}, {"loss_weights": weights}

    def forward(self, inputs):
        return inputs


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_grain_weighted_pair_and_integer_count(monkeypatch, device, dtype):
    from titaninfra.data.loss import WeightedCELoss
    from titaninfra.engine.grain import eval_loss

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    logits = torch.tensor([[2.0, 1.0], [5.0, 4.0], [1.0, 3.0]], device=device)
    labels = torch.tensor([0, 1, -100], device=device)
    weights = torch.tensor([0.25, 1 + 2**-40, 0.0], device=device, dtype=dtype)
    ce = WeightedCELoss(None)
    expected = float(ce(logits, labels, loss_weights=weights)[0]), float(weights.sum())
    reads = []
    cpu, to_float = torch.Tensor.cpu, torch.Tensor.__float__

    def copy(tensor):
        reads.append(("cpu", tensor.dtype, tuple(tensor.shape)))
        return cpu(tensor)

    def scalar(tensor):
        reads.append(("float", tensor.dtype, tuple(tensor.shape)))
        return to_float(tensor)

    with monkeypatch.context() as patch:
        if device == "cpu":
            patch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
        patch.setattr(torch.Tensor, "cpu", copy)
        patch.setattr(torch.Tensor, "__float__", scalar)
        patch.setattr(torch.Tensor, "item", lambda _: pytest.fail("unexpected scalar read"))
        result = eval_loss(_Model(), (logits, labels, weights), ce, None, None)
        assert reads == [("cpu", dtype, (2,))]
        reads.clear()
        unweighted = eval_loss(_Model(), (logits, labels, None), lambda x, y, **kw: (x.sum(), {}), None, None)
        assert reads == [("float", logits.dtype, ()), ("float", torch.int64, ())]
    assert result == expected
    assert unweighted == (float(logits.sum()), 2.0)


def test_no_values_no_transport_and_no_missing_rank_fabrication(monkeypatch):
    monkeypatch.setattr(train_metrics, "read_cuda_scalars", lambda _: pytest.fail("empty or singleton batch"))
    assert train_metrics.combine_microbatch_scalars([[], [{}]]) == ({}, [], [])
    value = train_metrics.combine_microbatch_scalars([[{"loss/mean": torch.tensor(0.125)}]])[0]
    assert value == {"loss/mean": 0.125}
    rank = {**value, train_metrics.PRENORMALIZED_KEYS_METRIC: ["loss/mean"]}
    merged = train_metrics.combine_rank_metrics([rank, {}])
    assert merged["loss/mean"] == [0.125]
    assert merged["rank_local_keys"] == ["loss/mean"] and merged["per_rank"] == [rank, {}]


@pytest.mark.parametrize("mode", ["disabled", "nonfinite-disabled", "nonfinite", "final-read-error", "normal"])
def test_grain_final_read_and_disabled_safety(monkeypatch, mode):
    from titaninfra.data.grain_workers import Group
    from titaninfra.engine.grain import DenseValidator

    enabled = "disabled" not in mode
    events = []
    model = _Model()

    class Loader:
        group, index = Group(), 0
        info = SimpleNamespace(global_input_tokens=3, global_loss_tokens=2)

        def __iter__(self):
            for loss in (1.0, float("inf") if "nonfinite" in mode else 2.0):
                self.index += 1
                batch = torch.tensor(loss), None, torch.tensor([0.25, 1.0])
                yield SimpleNamespace(labels=torch.tensor([1, 1, -100]), to_input_dict=lambda device, batch=batch: batch)

        def close(self):
            events.append("closed")

    def read(pair):
        events.append("read")
        if mode == "final-read-error" and events.count("read") == 2:
            raise RuntimeError("last transfer failed")
        return [float(x) for x in pair]

    monkeypatch.setattr(scalars, "read_cuda_scalars", read)
    processor = SimpleNamespace(
        scalars_enabled=enabled,
        reset=lambda: events.append("reset"),
        log_validation=lambda **kwargs: events.append(kwargs),
    )
    validator = SimpleNamespace(
        config=SimpleNamespace(steps=2),
        dl_config=SimpleNamespace(build=lambda **kwargs: Loader()),
        dp_world_size=1,
        dp_rank=0,
        tokenizer=None,
        seq_len=3,
        num_tokens_per_microbatch=3,
        vision_processor=None,
        parallelism_context=SimpleNamespace(activate_spmd=nullcontext),
        parallelism=None,
        metrics_processor=processor,
        loss_fn=lambda x, y, **kw: (x, {}),
    )
    error = {"nonfinite": "Nonfinite", "nonfinite-disabled": "Nonfinite", "final-read-error": "last transfer failed"}
    with pytest.raises(RuntimeError, match=error[mode]) if mode in error else nullcontext():
        DenseValidator.validate(validator, [model], 7)
    expected = ["reset", "read", "read"] if enabled else []
    if mode == "normal":
        expected.append({"loss": 0.75, "step": 7, "extra_metrics": {"validation_metrics/weight_sum": 2.5}})
    assert events == [*expected, "closed"] and model.training


@pytest.mark.cuda
@pytest.mark.parametrize("mode", ["plain", "weighted", "first-nonfinite", "read-error"])
def test_validation_reads_one_device_pair_after_final_batch(monkeypatch, mode):
    from titaninfra.data.grain_workers import Group
    from titaninfra.engine.grain import DenseValidator

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    events = []
    model = _Model().cuda()
    labels = torch.tensor([0, 1, -100])
    weights = torch.tensor([0.25, 1 + 2**-40, 0.0], dtype=torch.float64) if mode == "weighted" else None

    class Loader:
        group, index = Group(), 0
        info = SimpleNamespace(global_input_tokens=3, global_loss_tokens=2)

        def __iter__(self):
            for value in (float("nan") if mode == "first-nonfinite" else 1.0, 2.0):
                self.index += 1
                batch = (
                    torch.tensor(value, device="cuda"),
                    labels.cuda(),
                    weights.cuda() if weights is not None else None,
                )
                yield SimpleNamespace(labels=labels, to_input_dict=lambda device, batch=batch: batch)
                events.append(self.index)

        def close(self):
            events.append("closed")

    processor = SimpleNamespace(
        reset=lambda: None, log_validation=lambda **kwargs: events.append(kwargs), ntokens_since_last_log=0
    )
    validator = SimpleNamespace(
        config=SimpleNamespace(steps=2),
        dl_config=SimpleNamespace(build=lambda **kwargs: Loader()),
        dp_world_size=1,
        dp_rank=0,
        tokenizer=None,
        seq_len=3,
        num_tokens_per_microbatch=3,
        vision_processor=None,
        parallelism_context=SimpleNamespace(activate_spmd=nullcontext),
        parallelism=None,
        metrics_processor=processor,
        loss_fn=lambda x, y, **kw: (x, {}),
    )
    tolist = torch.Tensor.tolist

    def read(tensor):
        assert tensor.is_cuda and tensor.dtype == torch.float64 and tensor.shape == (2,)
        assert events == [1, 2]
        events.append("read")
        if mode == "read-error":
            raise RuntimeError("failed device read")
        return tolist(tensor)

    def reject(*args):
        pytest.fail("unexpected per-batch scalar read")

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "tolist", read)
        for name in ("item", "__float__", "cpu"):
            patch.setattr(torch.Tensor, name, reject)
        error = {"first-nonfinite": "Nonfinite", "read-error": "failed device read"}
        with pytest.raises(RuntimeError, match=error[mode]) if mode in error else nullcontext():
            DenseValidator.validate(validator, [model], 7)
    expected = [1, 2, "read"]
    if mode not in error:
        assert processor.ntokens_since_last_log == 6
        weight = 2.5 + 2**-39 if weights is not None else 4.0
        expected.append({"loss": 0.75, "step": 7, "extra_metrics": {"validation_metrics/weight_sum": weight}})
    assert events == [*expected, "closed"] and model.training
