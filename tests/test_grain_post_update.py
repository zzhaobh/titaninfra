"""Exercise post-update probes on the fixed replay layout without claiming device capture."""

import os
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
import torch

from tests.grain_train_support import recipe
from tests.test_grain_accelerator_graph import _loader, _open
from titaninfra.config.schedule import resolve_schedule
from titaninfra.engine import grain
from titaninfra.monitoring import sv_entropy
from titaninfra.monitoring.update_dispatch import UpdateDispatch, install_dispatch, weight_norm


@pytest.mark.parametrize(
    ("failure", "retry"),
    [(None, False), ("write", False), ("fsync", False), ("fsync", True)],
)
def test_post_update_probes_follow_the_grain_journal(tmp_path, monkeypatch, failure, retry):
    train = recipe(
        steps=4,
        seq_len=128,
        local_batch_size=2,
        global_batch_size=3,
        grain_end_policy="infinite",
        logging={
            "metrics": {"interval": 2},
            "diagnostics": {
                "weight_norm": {"enabled": True, "interval": 1},
                "sv_entropy": {"enabled": True, "interval": 1, "asynchronous": True},
            },
            "checkpoint": {"enabled": False},
        },
    )
    journal = tmp_path / "grain.jsonl"
    model = torch.nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.diag(torch.tensor([2.0, 1.0])))
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    engine = NS(
        num_completed_steps=0,
        model_parts=[model],
        device=torch.device("cpu"),
        loss=torch.empty(()),
        checkpointer=NS(load_only=True),
        optim=NS(
            _is_first_step_call=False,
            optimizers=optimizer,
            ema=None,
            parameters=list(model.parameters()),
            config=NS(max_norm=2.0),
            parallelism_context=NS(get_optional_mesh=lambda _: None),
            gradient_clipper=NS(clip_grad_norm_=lambda p, n, **kw: torch.nn.utils.clip_grad_norm_(p, n)),
            lr_schedulers=NS(get_metrics=dict, step=Mock()),
        ),
    )
    positions, published, copies = [], [], []
    commits, norm_reads = [], []

    def sync(fd):
        # A flushed row is already visible even if its durability barrier fails.
        assert len(journal.read_text().splitlines()) == engine.num_completed_steps
        if failure == "fsync" and engine.num_completed_steps == 2:
            raise OSError("journal fsync")
        os.fsync(fd)
        commits.append(engine.num_completed_steps)

    monkeypatch.setattr(grain, "os", NS(fsync=sync))

    def forward_backward(*, microbatch_groups, global_loss_token_counts, **kwargs):
        # Reuse the output buffer as the document boundaries change. The
        # optimizer, journal, sampling and logging all stay outside this call.
        ((first,), (tail,)) = microbatch_groups
        positions.append(first.positions.clone())
        optimizer.zero_grad()
        loss = model.weight[0, 0] * ((first.loss_token_counts + tail.loss_token_counts) / global_loss_token_counts)
        loss.backward()
        engine.loss.copy_(loss.detach())
        return NS(loss=engine.loss, num_flops=1)

    def publish(values, step):
        published.append((step, len(commits), values))

    def stage(step, *args, **kwargs):
        processor._pending = NS(step=step)

    processor = NS(
        loggers=[NS(log=publish)],
        step_last_log=None,
        reset=Mock(),
        log_async=stage,
        _pending=None,
        flush=Mock(),
        close=Mock(),
    )
    engine.forward_backward = forward_backward
    sampler = sv_entropy.SVEntropyPlugin([model], interval=1, min_ndim_size=1, asynchronous=True)
    materialize = sv_entropy._materialize_full_cpu

    def capture(param, *, copy):
        snapshot = materialize(param, copy=copy)
        copies.append((engine.num_completed_steps, len(commits), snapshot))
        return snapshot

    monkeypatch.setattr(sv_entropy, "_materialize_full_cpu", capture)
    with _open(_loader(tmp_path)) as loader, journal.open("x") as events:
        trainer = NS(
            engine=engine,
            dataloader=loader,
            metrics_processor=processor,
            events=events,
            config=NS(training=NS(steps=4)),
            output=NS(identity=NS(attempt=3)),
            transaction=NS(run="post-update", selection=NS(info=None), seen={}),
            _monitoring_attempt=3,
        )
        trainer.train_step = lambda: grain.update(trainer, grain.dense_step, iter(loader))
        install_dispatch(trainer, train, sv=sampler)
        norm = trainer.update_dispatch.norm

        def read_norm():
            norm_reads.append((engine.num_completed_steps, len(commits)))
            return norm()

        monkeypatch.setattr(trainer.update_dispatch, "norm", read_norm)
        try:
            # Hold delivery until close, independently of CPU worker speed.
            with patch.object(sampler, "poll", return_value=[]):
                trainer.train_step()
                if failure:
                    if failure == "write":
                        monkeypatch.setattr(events, "write", Mock(side_effect=OSError("journal write")))
                    with pytest.raises(OSError, match=f"journal {failure}"):
                        trainer.train_step()
                    if retry:
                        # Rejecting reuse must not count the mutated optimizer
                        # step as committed when closing the first SV sample.
                        with pytest.raises(RuntimeError, match="cannot reuse failed attempt"):
                            trainer.train_step()
                else:
                    trainer.train_step()
            assert engine.num_completed_steps == loader.index == 2
            assert trainer.grain_failed is bool(failure)
            if failure:
                assert processor._pending is None
            else:
                assert processor._pending.step == 2
        finally:
            processor.close()

    assert not torch.equal(*positions)
    assert len(journal.read_text().splitlines()) == (1 if failure == "write" else 2)
    assert commits == ([1] if failure else [1, 2])
    assert norm_reads == [(step, step) for step in commits]
    ((step, committed, snapshot),) = copies
    assert step == committed == 1 and not snapshot.requires_grad
    assert snapshot.device.type == "cpu" and snapshot.data_ptr() != model.weight.data_ptr()
    torch.testing.assert_close(snapshot, torch.eye(2))
    torch.testing.assert_close(model.weight, torch.diag(torch.tensor([0.0, 1.0])))
    assert published[0] == (1, 1, {"diagnostics/weight_norm": pytest.approx(2**0.5)})
    if not failure:
        assert published[1] == (2, 2, {"diagnostics/weight_norm": 1.0, "diagnostics/sv_skipped": 1})
    source, committed, late = published[-1]
    assert len(published) == 1 + len(commits) and source == 1
    assert committed == len(commits)
    assert late["sv_entropy/mean"] == pytest.approx(1.0)
    assert late["diagnostics/sv_lag"] == committed - source
    assert late["diagnostics/sv_failed"] == 0
    assert sampler.stats["submitted"] == sampler.stats["completed"] == 1
    assert sampler.stats["skipped_busy"] == int(not failure)
    assert sampler.stats["pending"] == 0 and processor.flush.call_count == int(not failure)


def test_sparse_post_update_reads_and_sv_failure_recovery():
    train = recipe(
        steps=10,
        logging={
            "metrics": {"interval": 2},
            "diagnostics": {
                "weight_norm": {"enabled": True, "interval": 3},
                "sv_entropy": {"enabled": True, "interval": 4, "offset": 1},
            },
            "checkpoint": {"enabled": False},
        },
    )
    model = torch.nn.Linear(2, 2, bias=False)
    sampler = sv_entropy.SVEntropyPlugin([model], interval=4, offset=1, min_ndim_size=1)
    norm = Mock(side_effect=lambda: weight_norm([model]))
    events = []
    dispatch = UpdateDispatch(
        resolve_schedule(train), attempt=4, horizon=train.steps, emit=events.append, sv=sampler, norm=norm
    )

    # Start after two completed updates. Neither probe follows scalar windows
    # or starts a new period at the beginning of the attempt.
    with patch.object(sv_entropy, "_materialize_full_cpu", wraps=sv_entropy._materialize_full_cpu) as copies:
        for step in range(3, train.steps + 1):
            if step == 9:  # Both probes are due. An empty candidate must not consume either sample.
                dispatch.begin_update(step)
                dispatch.finish_update(False)
            due = dispatch.begin_update(step)
            assert due.metrics == (step % 2 == 0)
            assert (norm.call_count, copies.call_count) == ((step - 1) // 3, (step - 2) // 4)
            with torch.no_grad():
                model.weight.copy_(torch.eye(2) * step)
            if step == 5:
                with patch.object(sv_entropy, "_compute_sv_entropy", side_effect=RuntimeError("SVD failed")):
                    dispatch.finish_update(True)
            else:
                dispatch.finish_update(True)
            assert norm.call_count == step // 3
            assert copies.call_count == (step - 1) // 4
        dispatch.close(train.steps)

    assert all(event.attempt == 4 for event in events)
    samples = [(event.step, dict(event.values)) for event in events]
    norms = {step: row["diagnostics/weight_norm"] for step, row in samples if "diagnostics/weight_norm" in row}
    assert norms == pytest.approx({step: step * 2**0.5 for step in (3, 6, 9)})
    sv = {step: row for step, row in samples if "diagnostics/sv_failed" in row}
    assert set(sv) == {5, 9}
    assert sv[5] == {"diagnostics/sv_failed": 1, "diagnostics/sv_lag": 0}
    assert sv[9]["diagnostics/sv_failed"] == 0 and sv[9]["sv_entropy/mean"] == pytest.approx(1.0)
    assert sampler.stats["failed"] == sampler.stats["completed"] == 1
