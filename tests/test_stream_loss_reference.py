"""Reference checks using target logits and optimizer commits, independent of the monitoring sums."""

from __future__ import annotations

import copy
import math
from datetime import timedelta
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss

from tests.mtp_spmd import mtp_mesh as mtp_mesh
from titaninfra.data.loss import WeightedCELoss
from titaninfra.monitoring.stream_loss import STREAM_SUMS, StreamLossWindow, active_stream_window, stream_sums

IDS = ("books", "code", "absent")


def reference(operands, denominator):
    # No production CE, tensor masking, stream counters or reduction helpers.
    unweighted = [[] for _ in IDS]
    weighted = [[] for _ in IDS]
    inputs = [0 for _ in IDS]
    for logits, labels, indices, weights in operands:
        for row, label, owner, weight in zip(logits, labels, indices, weights, strict=True):
            if owner >= 0:
                inputs[owner] += 1
            if label == -100 or weight <= 0:
                continue
            assert 0 <= owner < len(IDS)
            pivot = max(row)
            loss = pivot - row[label] + math.log(math.fsum(math.exp(x - pivot) for x in row))
            unweighted[owner].append(loss)
            weighted[owner].append(weight * loss)
    total = sum(map(len, unweighted))
    result = {}
    for name, plain, scaled in zip(IDS, unweighted, weighted, strict=True):
        result[f"tokens_stream/{name}"] = len(plain)
        if sum(inputs):
            result[f"input_ratio_stream/{name}"] = inputs[IDS.index(name)] / sum(inputs)
        if plain:
            result[f"loss_stream/{name}"] = math.fsum(plain) / len(plain)
        if total:
            result[f"ratio_stream/{name}"] = len(plain) / total
        if denominator:
            result[f"loss_contribution_stream/{name}"] = math.fsum(scaled) / denominator
    return result


@pytest.mark.parametrize("chunks", [1, 4])
@pytest.mark.parametrize("weighted", [False, True])
def test_shifted_main_ce_matches_logits_and_preserves_updates(mtp_mesh, weighted, chunks):
    """Two uneven updates, two microbatches in the first, with validation in between."""
    generator = torch.Generator().manual_seed(9176)
    head = torch.nn.Linear(3, 4, bias=False)
    with torch.no_grad():
        head.weight.copy_(torch.randn(head.weight.shape, generator=generator))
    control = copy.deepcopy(head)
    if chunks == 1:
        inner = CrossEntropyLoss.Config().build()
    else:
        inner = ChunkedLossWrapper(ChunkedLossWrapper.Config(num_chunks=chunks, loss_fn=CrossEntropyLoss.Config()))
        inner.set_lm_head(head)
    loss = WeightedCELoss(inner)
    aux = 0.625
    loss.set_aux_loss_source(NS(compute_microbatch_aux_loss=lambda: torch.tensor(aux)))
    window = StreamLossWindow(IDS, device="cpu")
    operands = []
    denominator = 0
    weighted_total = 0.0
    owners = [0, 0, 1, 0, 1, -1, 0, 0]
    weights = [0.25, 0.5, 3.0, 1.25, 0.5, 0.0, 2.0, 0.75] if weighted else [1.0] * 8
    batches = (
        ([2, 0, 1, 3, 0, -100, 1, 3], [-100, -100, 3, 0, -100, -100, 2, 1]),
        ([-100, 1, -100, 2, -100, -100, -100, 0],),
    )
    for i, batch in enumerate(batches):
        d = sum(y != -100 for labels in batch for y in labels)
        denominator += d
        head.zero_grad()
        control.zero_grad()
        with window.capture():
            for labels in batch:
                targets = torch.tensor(labels)
                hidden = torch.randn(8, 3, generator=generator, requires_grad=True)
                other = hidden.detach().clone().requires_grad_()
                logits = control(other)
                operands.append((logits.detach().tolist(), labels, owners, weights))
                ce = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
                expected = ((ce * torch.tensor(weights)).sum() + aux) / d
                expected.backward()
                actual, _ = loss(
                    head(hidden) if chunks == 1 else hidden,
                    targets,
                    torch.tensor(d),
                    stream_ids=torch.tensor(owners, dtype=torch.int32),
                    loss_weights=torch.tensor(weights) if weighted else None,
                )
                actual.backward()
                weighted_total += actual.item() * d - aux
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(hidden.grad, other.grad)
        torch.testing.assert_close(head.weight.grad, control.weight.grad)
        with torch.no_grad():
            for layer in (head, control):
                layer.weight.add_(layer.weight.grad, alpha=-0.02)
        torch.testing.assert_close(head.weight, control.weight)
        window.commit(torch.tensor(d))
        if not i:
            validation = StreamLossWindow(("dev",), device="cpu")
            with validation.capture(), torch.no_grad():
                predicted = torch.zeros((2, 4))
                WeightedCELoss(CrossEntropyLoss.Config().build())(
                    predicted, torch.tensor([1, 2]), stream_ids=torch.tensor([0, 0])
                )
            validation.commit(2)
            assert validation.flush(validation=True) == pytest.approx({"eval_loss_stream/dev": math.log(4)})
    values = window.flush()
    assert values == pytest.approx(reference(operands, denominator))
    assert sum(values[f"loss_contribution_stream/{s}"] for s in IDS) == pytest.approx(weighted_total / denominator)
    assert window.flush() == {}


def _distributed(rank, store):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2, timeout=timedelta(seconds=45))
    try:
        group = dist.group.WORLD
        window = StreamLossWindow(IDS, device="cpu")
        replay = StreamLossWindow(IDS, device="cpu", replay=True)
        # Rank zero owns no active tokens at the first update. The final
        # partial window is altogether empty on rank one.
        a = ([[0.0, 7.0]], [-100], [-1], [1.0])
        b = ([[4.0, 0.0], [-2.0, 1.0]], [1, 1], [0, 1], [0.5, 2.0])
        c = ([[0.1, 0.5], [0.0, 2.0], [3.0, 2.0]], [1, 1, 0], [0, 0, 0], [1.0, 0.25, 0.5])
        for parts in (((a, b), (c, b)), ((c, a),)):
            denominator = 0
            for shards in parts:
                logits, labels, ids, weights = map(torch.tensor, shards[rank])
                d = sum(y != -100 for _, targets, _, _ in shards for y in targets)
                denominator += d
                ce = torch.nn.functional.cross_entropy(logits, labels, reduction="none")
                window.observe(ids, ce, ce * weights, labels, weights)
                window.commit(d)

                # Replay accepts unweighted text. Keep two fixed groups even
                # when a rank has only dummy positions, then overwrite both
                # returned buffers before the optimizer commit.
                pad = (0, 4 - len(labels))
                owners = torch.nn.functional.pad(ids.int(), pad, value=-1)
                targets = torch.nn.functional.pad(labels, pad, value=-100)
                losses = torch.nn.functional.pad(ce, pad)
                groups = []
                for row in (slice(0, 2), slice(2, 4)):
                    per_token = losses[row]
                    sums = stream_sums(owners[row], per_token, per_token, targets[row], count=len(IDS))
                    groups.append([{STREAM_SUMS: sums}])
                replay.consume_replay(groups, groups=2)
                for (metrics,) in groups:
                    metrics[STREAM_SUMS].fill_(torch.nan)
                replay.commit(d)

            rows = [part for shards in parts for part in shards]
            plain = [(x, y, ids, [1.0] * len(y)) for x, y, ids, _ in rows]
            assert window.flush(group=group) == pytest.approx(reference(rows, denominator))
            assert replay.flush(group=group) == pytest.approx(reference(plain, denominator))
            assert window.flush(group=group) == {}
            assert replay.flush(group=group) == {}
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires two CPU ranks")
def test_two_ranks_pool_distinct_owners_with_an_empty_rank(tmp_path):
    mp.spawn(_distributed, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2)


def _resumed_trainer(*, enabled):
    """Restart at a closed scalar boundary. The first two draws consumed 2+3 inputs."""
    import json

    from titaninfra.data.grain_workers import Group

    sink = Mock()
    metrics = Mock(step_last_log=2, _pending=None, scalars_enabled=True, data_loading_times=[], loggers=[sink])
    metrics.should_log.side_effect = lambda s: s % 2 == 0
    optim = Mock(ema=None, _is_first_step_call=False)
    optim.parallelism_context.get_optional_mesh.return_value = None
    optim.gradient_clipper.clip_grad_norm_.return_value = torch.tensor(1.0)
    optim.lr_schedulers.get_metrics.return_value = {}
    engine = NS(
        num_completed_steps=2,
        device=torch.device("cpu"),
        optim=optim,
        loss=torch.tensor(1.0),
        checkpointer=Mock(load_only=True),
    )
    dl = NS(
        group=Group(),
        cfg=NS(stream_loss_ids=IDS if enabled else ()),
        weighted=False,
        pending=NS(rows=[]),
        planner=NS(refs=[]),
        balanced_records=False,
        trained=5,
    )

    def prepare():
        s = engine.num_completed_steps
        return NS(
            step=s,
            gas=1,
            global_input_tokens=s + 2,
            global_loss_tokens=s + 1,
            rank_inputs=[s + 2],
            rank_losses=[s + 1],
            per_stream={},
            physical_slots=8,
        )

    def forward_backward(global_loss_token_counts, **_kwargs):
        n = int(global_loss_token_counts)
        window = active_stream_window()
        assert (window is not None) == enabled
        if window is not None:
            ce = torch.full((n,), float(n))
            window.observe(torch.full((n,), engine.num_completed_steps % 2), ce, ce, torch.zeros(n))
        return NS(loss=torch.tensor(float(n)), num_flops=1)

    def commit(step):
        assert engine.num_completed_steps == step + 1
        dl.trained += step + 2

    dl.prepare_step = prepare
    dl.commit = commit
    dl.state_dict = lambda: {"data_plan": json.dumps({"planner": {"trained": {"total": [dl.trained, 0, 0]}}})}
    engine.forward_backward = forward_backward
    return NS(
        dataloader=dl,
        engine=engine,
        metrics_processor=metrics,
        config=NS(training=NS(steps=5)),
        _local_num_flops_since_last_log=0,
    )


def _update(trainer):
    from titaninfra.engine import grain

    n = trainer.engine.num_completed_steps + 1
    batch = NS(routing_token_counts=torch.tensor([n + 1]), loss_token_counts=n)
    grain.update(trainer, grain.dense_step, iter([batch]))


@pytest.mark.parametrize("failure", ["optimizer", "journal"])
def test_failed_step_is_not_published_then_clean_restart_and_partial_flush(monkeypatch, failure):
    from titaninfra.engine import grain

    journal = Mock()
    monkeypatch.setattr(grain, "record", journal)
    broken = _resumed_trainer(enabled=True)
    _update(broken)
    (journal if failure == "journal" else broken.engine.optim.optimizers.step).side_effect = RuntimeError("injected")
    with pytest.raises(RuntimeError, match="injected"):
        _update(broken)
    assert active_stream_window() is None
    with pytest.raises(RuntimeError, match="failed attempt"):
        _update(broken)
    broken.metrics_processor.log_async.assert_not_called()
    broken.metrics_processor.loggers[0].log.assert_not_called()
    committed = broken._grain_stream_loss.flush()
    assert committed["tokens_stream/books"] == 3
    assert committed["tokens_stream/code"] == 0
    assert committed["loss_contribution_stream/books"] == 3

    journal.side_effect = None
    trainer = _resumed_trainer(enabled=True)
    for _ in range(3):
        _update(trainer)
    metrics = trainer.metrics_processor
    metrics.log_async.assert_called_once()
    step, avg, *_ = metrics.log_async.call_args.args
    extra = metrics.log_async.call_args.kwargs["extra_metrics"]
    assert step == 4 and float(avg) == 4 and extra["n_tokens_seen"] == 14
    assert extra["tokens_stream/books"] == 3 and extra["tokens_stream/code"] == 4
    assert extra["loss_contribution_stream/books"] == pytest.approx(9 / 7)
    assert extra["loss_contribution_stream/code"] == pytest.approx(16 / 7)
    metrics.loggers[0].log.assert_called_once()
    tail, step = metrics.loggers[0].log.call_args.args
    assert step == 5 and tail["tokens_stream/books"] == 5 and tail["tokens_stream/code"] == 0
    assert tail["loss_stream/books"] == 5 and "loss_stream/code" not in tail
    assert trainer._grain_stream_loss.flush() == {}


def test_disabled_path_keeps_cursor_without_stream_allocations_or_reductions(monkeypatch):
    from titaninfra.engine import grain
    from titaninfra.monitoring import stream_loss

    monkeypatch.setattr(grain, "record", Mock())
    monkeypatch.setattr(stream_loss, "StreamLossWindow", Mock(side_effect=AssertionError))
    monkeypatch.setattr(dist, "all_reduce", Mock(side_effect=AssertionError))
    trainer = _resumed_trainer(enabled=False)
    for _ in range(3):
        _update(trainer)
    assert trainer.dataloader.trained == 20 and not hasattr(trainer, "_grain_stream_loss")
    trainer.metrics_processor.log_async.assert_called_once()
    extra = trainer.metrics_processor.log_async.call_args.kwargs["extra_metrics"]
    assert extra["n_tokens_seen"] == 14 and not any("_stream/" in key for key in extra)
    trainer.metrics_processor.loggers[0].log.assert_not_called()
