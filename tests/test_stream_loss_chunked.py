"""Exercise the production Grain CE bindings with the CPU TorchTitan loss region."""

import copy
from types import SimpleNamespace

import pytest
import torch
from torchtitan.components import loss as native
from torchtitan.distributed import local_compile

from tests.grain_train_support import recipe
from tests.mtp_spmd import mtp_mesh as mtp_mesh
from titaninfra.data.loss import WeightedCELoss
from titaninfra.engine._pretrain_helpers import _build_loss_config
from titaninfra.engine.pretrain import _wire_grain_loss, _wire_stream_loss
from titaninfra.monitoring.stream_loss import STREAM_SUMS, StreamLossWindow

_IDS = ("z", "a", "unused")
_CHUNKS = 4


def _bind(head, *, weighted, enabled, ids=_IDS):
    config = _build_loss_config(
        recipe(chunked_loss=True, loss_num_chunks=_CHUNKS),
        native.ChunkedLossWrapper,
        native.CrossEntropyLoss,
        global_vocab_size=head.out_features,
    )
    wrapper = config.build()
    wrapper.set_lm_head(head)
    trainer = SimpleNamespace(engine=SimpleNamespace(loss_fn=wrapper), validator=SimpleNamespace())
    _wire_grain_loss(trainer, weighted, weighted)
    ids = ids if enabled else ()
    _wire_stream_loss(trainer, ids, ids)
    assert trainer.engine.loss_fn is trainer.validator.loss_fn is wrapper
    assert isinstance(wrapper.loss_fn, WeightedCELoss) == (weighted or enabled)
    if weighted or enabled:
        assert isinstance(wrapper.loss_fn._inner, native.CrossEntropyLoss)
    return wrapper


@pytest.fixture
def compile_ce(monkeypatch):
    """Run the actual fullgraph loss callback with a counting FX backend on CPU."""
    executions = []

    def backend(graph, _inputs):
        index = len(executions)
        executions.append(0)

        def run(*args):
            executions[index] += 1
            return graph(*args)

        return run

    def compile_region(reference, **options):
        if reference is not native.cross_entropy_loss.__wrapped__:
            return reference
        assert options["fullgraph"]
        return torch.compile(reference, backend=backend, **options)

    # Bind only the same named callbacks used by the installed engine. Avoid
    # compiling unrelated helpers or changing other model regions in this worker.
    monkeypatch.setattr(local_compile, "_ALWAYS_COMPILE_CALLBACKS", [])
    callbacks = local_compile._LOCAL_COMPILE_CALLBACKS["loss"]
    monkeypatch.setattr(local_compile, "_LOCAL_COMPILE_CALLBACKS", {"loss": callbacks})
    monkeypatch.setattr(local_compile.LocalCompileConfig, "_compile", staticmethod(compile_region))
    try:
        yield executions
    finally:
        local_compile.LocalCompileConfig().apply()


@pytest.mark.parametrize("weighted", [False, True])
def test_compiled_chunk_owners_and_gradients(mtp_mesh, compile_ce, monkeypatch, weighted):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(91)
        head = torch.nn.Linear(5, 7, bias=False)
        hidden = torch.randn(16, 5, requires_grad=True)
    # One fully masked chunk. Both owners cross chunk boundaries, and one
    # valid target has zero weight while still counting in the CE denominator.
    labels = torch.tensor([0, 2, -100, 5, -100, -100, -100, -100, 1, 4, 2, 3, 6, -100, 3, 1])
    owners = torch.tensor([1, 1, -1, 0, -1, -1, -1, -1, 0, 0, 1, 1, 1, -1, 0, 0], dtype=torch.int32)
    scales = torch.tensor([2.0, 0.25, 0, 1, 0, 0, 0, 0, 0, 3, 0.5, 1, 1, 0, 2, 0.75])
    kwargs = {"loss_weights": scales} if weighted else {}
    denominator = labels.ne(-100).sum()

    # Independent unchunked reference and production monitoring-off control.
    reference = copy.deepcopy(head)
    baseline = copy.deepcopy(head)
    x = hidden.detach().clone().requires_grad_()
    y = hidden.detach().clone().requires_grad_()
    logits = reference(x)
    plain = -logits.log_softmax(-1).gather(1, labels.clamp_min(0)[:, None]).squeeze(1)
    plain = plain.masked_fill(labels == -100, 0)
    scaled = plain * scales if weighted else plain
    expected = scaled.sum() / denominator
    expected.backward()
    local_compile.LocalCompileConfig(regions=["loss"]).apply()
    off = _bind(baseline, weighted=weighted, enabled=False)
    control, _ = off(y, labels, denominator, **kwargs)
    control.backward()
    assert compile_ce == [_CHUNKS]

    tracked = _bind(head, weighted=weighted, enabled=True)
    window = StreamLossWindow(_IDS, device="cpu")
    observe = window.observe
    seen = []

    def check_chunk(ids, ce, weighted_ce, targets, weights):
        start = len(seen) * 4
        span = slice(start, start + 4)
        assert torch.equal(ids, owners[span]) and torch.equal(targets, labels[span])
        if weighted:
            torch.testing.assert_close(weights, scales[span])
        else:
            assert weights is None
        torch.testing.assert_close(ce, plain.detach()[span])
        torch.testing.assert_close(weighted_ce, scaled.detach()[span])
        seen.append(ids.tolist())
        observe(ids, ce, weighted_ce, targets, weights)

    monkeypatch.setattr(window, "observe", check_chunk)
    with window.capture():
        actual, metrics = tracked(hidden, labels, denominator, stream_ids=owners, **kwargs)
        actual.backward()
    assert metrics == {}
    assert seen == owners.view(_CHUNKS, -1).tolist()
    # Weighted training already requests per-token CE, so monitoring reuses
    # that graph. Plain training changes from sum to unreduced CE.
    assert compile_ce == ([2 * _CHUNKS] if weighted else [_CHUNKS, _CHUNKS])
    for observed, disabled, dense in (
        (actual, control, expected),
        (hidden.grad, y.grad, x.grad),
        (head.weight.grad, baseline.weight.grad, reference.weight.grad),
    ):
        torch.testing.assert_close(observed, disabled)
        torch.testing.assert_close(observed, dense)

    window.commit(denominator)
    values = window.flush()
    valid = labels.ne(-100)
    if weighted:
        valid &= scales.gt(0)
    for index, name in enumerate(_IDS):
        mask = valid & owners.eq(index)
        count = int(mask.sum())
        assert values[f"tokens_stream/{name}"] == count
        assert values[f"ratio_stream/{name}"] == pytest.approx(count / int(valid.sum()))
        if count:
            assert values[f"loss_stream/{name}"] * count == pytest.approx(float(plain.detach()[mask].sum()))
        else:
            assert f"loss_stream/{name}" not in values
        contribution = values[f"loss_contribution_stream/{name}"]
        assert contribution * int(denominator) == pytest.approx(float(scaled.detach()[mask].sum()))


@pytest.mark.parametrize("weighted", [False, True])
def test_replay_consumes_only_committed_chunked_results(mtp_mesh, weighted):
    ids = ("z", "a")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        head = torch.nn.Linear(5, 7, bias=False)
        hidden = torch.randn(2, 8, 5, requires_grad=True)
    baseline = copy.deepcopy(head)
    control = hidden.detach().clone().requires_grad_()
    off = _bind(baseline, weighted=weighted, enabled=False)
    tracked = _bind(head, weighted=weighted, enabled=True, ids=ids)
    window = StreamLossWindow(ids, device="cpu", replay=True)
    labels = torch.tensor([[0, 1, -100, 2, 3, -100, -100, 4], [-100, 2, 3, 4, 5, 0, 1, 0]])
    owners = torch.tensor([[0, 0, 0, 1, 1, -1, -1, 0], [1, 1, 1, 1, 1, 0, 1, 1]], dtype=torch.int32)
    weights = torch.tensor([[1, 0.25, 1, 2, 0, 0, 0, 1], [1, 1, 1, 0.5, 2, 1, 1, 1]])
    denominator = labels.ne(-100).sum()

    def inputs(i):
        return {"loss_weights": weights[i]} if weighted else {}

    # A capture-only invocation must not write into the window. No discard
    # or reset separates it from the first real forward/backward.
    with window.capture(), torch.no_grad():
        _, captured = tracked(hidden[0].detach(), labels[0], denominator, stream_ids=owners[0], **inputs(0))
    assert captured.keys() == {STREAM_SUMS}
    del captured

    groups = []
    buffers = []
    for i in range(2):
        expected, disabled = off(control[i], labels[i], denominator, **inputs(i))
        expected.backward()
        assert disabled == {}
        with window.capture():
            loss, metrics = tracked(hidden[i], labels[i], denominator, stream_ids=owners[i], **inputs(i))
            loss.backward()
        torch.testing.assert_close(loss, expected)
        assert metrics.keys() == {STREAM_SUMS}
        sums = metrics[STREAM_SUMS]
        assert not sums.requires_grad and sums.dtype == torch.float64
        groups.append([metrics])
        buffers.append(sums)
    torch.testing.assert_close(hidden.grad, control.grad)
    torch.testing.assert_close(head.weight.grad, baseline.weight.grad)

    # TorchTitan has combined all four chunks of each microbatch. A graph
    # may overwrite those output tensors immediately after consumption.
    window.consume_replay(groups, groups=2)
    for buffer in buffers:
        buffer.fill_(float("nan"))
    assert window.flush() == {}
    window.commit(denominator)
    values = window.flush()

    with torch.no_grad():
        logits = head(hidden)
    plain = -logits.log_softmax(-1).gather(-1, labels.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    scaled = plain * weights if weighted else plain
    valid = labels.ne(-100)
    if weighted:
        valid &= weights.gt(0)
    for index, name in enumerate(ids):
        mask = owners.eq(index) & valid
        assert values[f"tokens_stream/{name}"] == int(mask.sum())
        assert values[f"ratio_stream/{name}"] == pytest.approx(int(mask.sum()) / int(valid.sum()))
        input_ratio = int(owners.eq(index).sum()) / int(owners.ge(0).sum())
        assert values[f"input_ratio_stream/{name}"] == pytest.approx(input_ratio)
        assert values[f"loss_stream/{name}"] == pytest.approx(float(plain[mask].mean()))
        assert values[f"loss_contribution_stream/{name}"] == pytest.approx(float(scaled[mask].sum() / denominator))

    # A journal failure must also discard results already staged outside
    # the graph, so the next successful update has no abandoned tokens.
    with torch.no_grad():
        with pytest.raises(RuntimeError, match="journal"), window.capture():
            _, failed = tracked(hidden[0].detach(), labels[0], denominator, stream_ids=owners[0], **inputs(0))
            window.consume_replay([[failed]], groups=1)
            raise RuntimeError("journal")
        assert window.flush() == {}
        with window.capture():
            _, retried = tracked(hidden[1].detach(), labels[1], denominator, stream_ids=owners[1], **inputs(1))
        window.consume_replay([[retried]], groups=1)
    window.commit(labels[1].ne(-100).sum())
    retry = window.flush()
    assert (retry["tokens_stream/z"], retry["tokens_stream/a"]) == (1, 6)


@pytest.mark.parametrize("failure", ["owner", "reduce"])
def test_failed_replay_flush_does_not_reuse_rejected_counts(mtp_mesh, monkeypatch, failure):
    window = StreamLossWindow(_IDS, device="cpu", replay=True)
    with torch.random.fork_rng(devices=[]):
        head = torch.nn.Linear(2, 2, bias=False)
    loss = _bind(head, weighted=False, enabled=True)
    labels = torch.zeros(8, dtype=torch.long)
    denominator = torch.tensor(len(labels))

    def stage(owner):
        with torch.no_grad(), window.capture():
            _, metrics = loss(torch.zeros(8, 2), labels, denominator, stream_ids=torch.full_like(labels, owner))
            window.consume_replay([[metrics]], groups=1)

    stage(-1 if failure == "owner" else 0)
    window.commit(denominator, data_epochs={"z": 0.25})
    stage(1)  # This pending group is independent of the completed window.
    if failure == "owner":
        with pytest.raises(ValueError, match="stream_ids"):
            window.flush()
    else:
        def reduce_then_fail(sums, *, group):
            sums.mul_(2)
            raise RuntimeError("incomplete reduction")

        monkeypatch.setattr(torch.distributed, "get_rank", lambda group: 0)
        monkeypatch.setattr(torch.distributed, "all_reduce", reduce_then_fail)
        with pytest.raises(RuntimeError, match="incomplete reduction"):
            window.flush(group=object())

    assert window.flush() == {}
    window.commit(denominator)
    report = window.flush()
    assert "data_epoch_stream/z" not in report and "loss_stream/z" not in report
    assert report["tokens_stream/a"] == len(labels)
    assert report["loss_contribution_stream/a"] == pytest.approx(report["loss_stream/a"])
