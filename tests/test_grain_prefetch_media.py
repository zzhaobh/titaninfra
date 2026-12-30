"""Compare multimodal and draft delivery with the native committed Grain sequence."""

import os
from contextlib import ExitStack, closing, nullcontext
from dataclasses import replace
from datetime import timedelta
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch
from weakref import ref

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp

from tests import test_mtp_grain_native_rows as mini
from tests.test_grain_async_prefetch import _pipeline, _storage
from tests.test_grain_record_loader import _documents, _reader
from tests.test_grain_record_workers import _base_processor
from titaninfra.checkpointing import grain
from titaninfra.config import StreamConfig
from titaninfra.config._grain_inputs import grain_inputs
from titaninfra.data.grain_loader import GrainLoader, _batch_id
from titaninfra.data.grain_packing import digest
from titaninfra.data.grain_prefetch import GrainStepPipeline
from titaninfra.data.grain_processors import Processor
from titaninfra.data.inkling2_base import EOS, PAD
from titaninfra.data.record_quota import source_index


def _mini(tmp_path, *, base=False):
    from recipes.inkling2_mini.sft import model

    path = tmp_path / "train.parquet"
    samples = [mini._image((i * 17, 250 - i * 13, 32), " side" * 12) for i in range(12)]
    pq.write_table(pa.Table.from_pylist(samples), path)
    inputs = grain_inputs(model)
    stream = inputs.bind(
        StreamConfig(
            local=str(path),
            stream_id="mini",
            data_type="messages",
            pack_strategy="full_sample",
            add_bos_eos=False,
            resolution_policy=inputs.native_resolution(),
            repeat=1,
            **({} if base else dict(sft_mask_mode="manual", thinking_scale=0.25)),
        )
    )
    cfg = GrainLoader.Config(
        streams=[stream],
        processors=[_base_processor if base else Processor(str(mini._ROOT), True)],
        asset_files=[(str(mini._ROOT / "tokenizer.json"),)],
        label_vocab_size=mini._VOCAB,
        pad_id=PAD if base else mini._PAD,
        spatial_merge_size=1,
        shuffle=False,
        global_batch_size=2,
        budget_policy="cumulative",
        weighted=True,
        lookahead=1,
        stream_loss_ids=("mini",),
        num_mtp_layers=1,
    )
    outcomes = _documents(cfg, samples, 512)
    assert all(item.reason is None for item in outcomes)
    docs = [item.document for item in outcomes]
    length = len(docs[0].tokens)
    assert all(len(doc.tokens) == length for doc in docs)
    # Two complete messages per row. Exercise exact fit on Base and padded tails on Chat.
    size = 2 * length - 1 + (0 if base else 3)
    return cfg, size, docs


def _receipt(step):
    assert not step.trimmed
    return step.update, step.plan, step.refs, tuple(map(_batch_id, step.full))


@pytest.mark.parametrize("mixed", [False, True])
def test_interleaved_prefetch_replays_uncommitted_waves_with_exact_storage(tmp_path, monkeypatch, mixed):
    from tests.test_grain_interleaved_budget import _config, _consume, _open
    from titaninfra.engine.grain import _step_lookahead

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    cfg, tokenizer = _config(tmp_path, mixed)
    monkeypatch.setattr("titaninfra.data.grain_workers._available_host_bytes", lambda: 128 << 30)
    split = replace(cfg, num_workers=1, worker_cpu_cores=2)
    with _open(cfg, tokenizer) as native, _open(split, tokenizer) as loader:
        assert not _step_lookahead(native, detached=False, alignment=None)
        assert _step_lookahead(loader, detached=False, alignment=None)
        assert not _step_lookahead(loader, detached=False, alignment=1)
        with patch.object(loader.group, "collect", side_effect=lambda check: [check(), "no split image workers"]):
            assert not _step_lookahead(loader, detached=False, alignment=None)
        with _pipeline(loader) as pipe:
            first = pipe.acquire()
            assert (first.update, first.refs) == _consume(native, tokenizer)
            assert first.tensor_bytes == sum(_storage(first.full).values())
            assert any("mrope_positions" in batch.model_kwargs for batch in first.full)
            assert any("pixel_values" not in batch.model_kwargs for batch in first.full) is mixed
            pipe.commit(first)
            saved = pipe.state_dict()
            assert saved == native.state_dict()
            queued, _, private = pipe._future.result(timeout=30)
            assert pipe.state_dict() == saved and pipe.index == 1
            assert (queued.update, queued.refs) == _consume(native, tokenizer)
            assert queued.tensor_bytes == sum(_storage(queued.full).values())
            assert native.state_dict()["data_plan"] == private
            assert pipe.peak_resident_bytes <= 2 << 20
            assert loader.worker_stats["stages"]["_split_image_run"]["completed"] > 0
            expected = _receipt(queued)

    with _open(cfg, tokenizer) as cold, _pipeline(cold) as resumed:
        resumed.load_state_dict(saved)
        step = resumed.acquire()
        assert _receipt(step) == expected
        resumed.commit(step)
        assert resumed.state_dict()["data_plan"] == private


def test_image_messages_without_draft_match_sync(tmp_path):
    cfg, size, _ = _mini(tmp_path, base=True)
    cfg = replace(cfg, num_mtp_layers=0)
    with _reader(cfg, local=1, size=size) as loader, _pipeline(loader) as pipe:
        step = pipe.acquire()
        assert all("mtp_target_mask" not in b.model_kwargs["loss_kwargs"] for b in step.full)
        assert step.tensor_bytes == sum(_storage(step.full).values())
        pipe.commit(step)
        queued, _, _ = pipe._future.result(timeout=30)
        saved = pipe.state_dict()
    with _reader(cfg, local=1, size=size) as cold:
        cold.load_state_dict(saved)
        assert cold.prepare_step() == queued.update
        assert tuple(map(_batch_id, cold.batches)) == _receipt(queued)[-1]


def test_kimi_multiple_images_preserve_order_and_private_cursor(tmp_path):
    from tests.test_grain_kimi_pipeline import chain, check_rgb, images, loader
    from titaninfra.config import ResolutionPolicy

    row, assets = images(tmp_path)
    other = dict(row, id="second", image_refs=["a.png", "b.png", "b.png"])
    path = next(chain(tmp_path, row, other, media=assets))
    with closing(loader(
        path, 25, training=True, repeat=1.0, add_bos_eos=True, pack_strategy="full_sample",
        resolution_policy=ResolutionPolicy(min_pixels=1),
    )) as source, _pipeline(source) as pipe:
        first = pipe.acquire()
        queued, _, private = pipe._future.result(timeout=30)
        assert pipe.index == 0 and pipe.state_dict()["data_plan"] != private
        red, blue = [[255, 0, 0]] * 8, [[0, 0, 255]] * 12
        for step, colors in ((first, blue + red + blue), (queued, red + blue + blue)):
            (batch,) = step.full
            check_rgb(batch, colors)
            assert step.tensor_bytes == sum(_storage(step.full).values())
        pipe.commit(first)
        pipe.commit(pipe.acquire())
        assert pipe.state_dict()["data_plan"] == private


def test_interleaved_mrope_budget_guard_rejects_before_decode(tmp_path, monkeypatch):
    from tests.test_grain_interleaved_budget import WIDTH, _config, _open
    from titaninfra.engine.grain import _step_lookahead

    cfg, tokenizer = _config(tmp_path, mixed=True)
    with _open(cfg, tokenizer) as loader, _pipeline(loader, enabled=False) as pipe:
        first = pipe.acquire()
        # Only the first wave contains images. The planner knows the local
        # total, so it must admit positions for both waves before decode.
        assert first.update.gas == 2 and pipe.peak_resident_bytes - first.tensor_bytes >= WIDTH * 3 * 8
        limit = pipe.peak_resident_bytes - 1
    with _open(cfg, tokenizer) as loader, _pipeline(loader, budget=limit) as pipe:
        before = pipe.state_dict()
        with patch.object(loader, "_local", side_effect=AssertionError("materialized")) as materialize:
            with pytest.raises(ValueError, match="prefetch tensor budget"):
                pipe.acquire()
            materialize.assert_not_called()
        assert pipe.state_dict() == before and pipe.index == 0 and loader.closed

    # The same number of bytes can cover the device input yet be too small
    # for the CPU positions, labels and grids. Auto must not reject that step.
    monkeypatch.setattr("titaninfra.data.grain_workers._available_host_bytes", lambda: 128 << 30)
    split = replace(cfg, device_memory_budget=limit, num_workers=1, worker_cpu_cores=2)
    with _open(split, tokenizer) as loader:
        bound = GrainStepPipeline.host_batch_limit(loader)
        assert bound > limit and _step_lookahead(loader, detached=False, alignment=None)
        with patch.object(loader.workers, "max_step_bytes", bound - 1):
            assert not _step_lookahead(loader, detached=False, alignment=None)
        before = loader.workers._inflight_bytes
        loader.workers.reserve_step_buffers(bound)
        loader.workers.reserve_step_buffers(bound)
        assert loader.workers._inflight_bytes == before + 2 * (bound - limit)
        with _pipeline(loader, enabled=False, budget=bound) as pipe:
            assert pipe.acquire().update == first.update
            assert limit < pipe.peak_resident_bytes <= bound


def _native_sequence(cfg, size, docs):
    expected = []
    with _reader(cfg, local=1, size=size) as native:
        assert native.main_steps == 3
        for i in range(3):
            update = native.prepare_step()
            assert update.step == i and update.gas == 2
            iterator = iter(native)
            batches = [next(iterator) for _ in range(update.gas)]
            inputs = labels = 0
            for wave, batch in enumerate(batches):
                offset = i * 4 + wave * 2
                pack = docs[offset : offset + 2]
                loss = batch.model_kwargs["loss_kwargs"]
                view = batch
                if cfg.pad_id == PAD:
                    # Base records have no weight column. Check the binary weights
                    # from source labels separately from the shared row oracle.
                    valid = [label != -100 for doc in pack for _, label in doc.tokens][1:]
                    assert loss["loss_weights"].tolist() == [float(x) for x in valid]
                    view = replace(batch, model_kwargs={**batch.model_kwargs, "loss_kwargs": {}})
                mask, _ = mini._expected_rows(view, [pack], size)
                assert torch.equal(loss["mtp_target_mask"], mask)
                assert not mask[len(docs[offset].tokens) - 1]  # no draft target across messages
                assert torch.equal(loss["stream_ids"], -batch.padding_mask.int())
                assert batch.input.eq(200054).sum() == native.pending.rows[wave].visual_patches == 4
                assert batch.labels.eq(EOS if cfg.pad_id == PAD else 200006).sum() == 2
                inputs += int((~batch.padding_mask).sum())
                labels += int(batch.labels.ne(-100).sum())
            assert update.per_stream == {"mini": (inputs, labels, 4)}
            assert update.global_trajectories == 4
            assert update.plan_digest == native.pending.digest
            assert update.realized_digest == digest(update.row_hashes)
            receipt = (update, native.pending, native.planner.refs, tuple(map(_batch_id, batches)))
            native.commit(i)
            expected.append((receipt, native.state_dict()))
    return expected


@pytest.mark.parametrize(
    ("host_gib", "expected_workers", "ahead"),
    [(57, 5, True), (41, 3, True), (25, 3, False)],
)
def test_mini_auto_workers_leave_room_for_both_cpu_updates(tmp_path, monkeypatch, host_gib, expected_workers, ahead):
    from titaninfra.engine.grain import _step_lookahead

    cfg, size, _ = _mini(tmp_path, base=True)
    cfg = replace(cfg, num_workers=None, stream_loss_ids=(), device_memory_budget=256 << 20)
    # Stop before the first draw so no subprocess binds to the synthetic cores.
    monkeypatch.setattr(GrainLoader, "_reset", lambda self, raw: None)
    from titaninfra.data.cpu_affinity import RankCpuBudget

    budget = RankCpuBudget((), tuple(range(8)), "unknown_topology")
    monkeypatch.setattr("titaninfra.data.grain_loader.rank_cpu_budget", lambda *a, **kw: budget)
    monkeypatch.setattr("titaninfra.data.grain_workers._available_host_bytes", lambda: host_gib << 30)
    with _reader(cfg, local=1, size=size) as loader:
        workers = loader.workers
        assert workers.worker_counts == {"tokenize": 1, "multimodal": expected_workers - 1}
        assert _step_lookahead(loader, detached=True, alignment=None) is ahead
        assert not _step_lookahead(loader, detached=False, alignment=None)
        if ahead:
            bound = GrainStepPipeline.host_batch_limit(loader)
            before = workers._inflight_bytes
            workers.reserve_step_buffers(bound)
            assert workers._inflight_bytes - before == 2 * (bound - cfg.device_memory_budget)
            assert workers._worker_bytes <= ((host_gib << 30) - 2 * cfg.device_memory_budget) // 4


def test_inline_fallback_does_not_reserve_training_cores(tmp_path, monkeypatch):
    from titaninfra.data.cpu_affinity import RankCpuBudget

    cfg, size, _ = _mini(tmp_path, base=True)
    cfg = replace(cfg, num_workers=None)
    budget = RankCpuBudget((0, 1), (2, 3, 4, 5, 6, 7), None)
    monkeypatch.setattr("titaninfra.data.grain_loader.rank_cpu_budget", lambda *a, **kw: budget)
    monkeypatch.setattr("titaninfra.data.grain_workers._available_host_bytes", lambda: 1 << 30)
    monkeypatch.setattr("titaninfra.data.grain_loader.bind_process_threads", lambda *a, **kw: pytest.fail("inline"))
    with _reader(cfg, local=1, size=size) as loader:
        assert not any(loader.workers.worker_counts.values())
        placement = loader.worker_stats["affinity"]
        assert placement["reason"] == "no_worker_pool"
        assert placement["training"] == placement["launcher"]
        assert not placement["data"]


@pytest.mark.skipif(not hasattr(os, "sched_getaffinity"), reason="Linux thread affinity")
def test_mini_training_and_prefetch_release_their_cpu_masks(tmp_path, monkeypatch):
    from titaninfra.data.cpu_affinity import cpu_topology, rank_cpu_budget

    launch = sorted(os.sched_getaffinity(0))
    budget = rank_cpu_budget([launch], 0, topology=[cpu_topology(launch)])
    if budget.reason:
        pytest.skip(budget.reason)
    cfg, size, _ = _mini(tmp_path, base=True)
    cfg = replace(cfg, num_workers=None, device_memory_budget=256 << 20)
    # Allow two workers and both CPU updates without starting a host-sized pool.
    monkeypatch.setattr("titaninfra.data.grain_workers._available_host_bytes", lambda: 33 << 30)
    with _reader(cfg, local=1, size=size) as loader, _pipeline(loader) as pipe:
        assert os.sched_getaffinity(0) == set(budget.training_cpus)
        assert pipe._pool.submit(os.sched_getaffinity, 0).result() == set(budget.worker_cpus)
        step = pipe.acquire()
        pipe.commit(step)
        assert loader.worker_stats["affinity"]["producer_bound"]
        assert pipe.index == 1
    assert sorted(os.sched_getaffinity(0)) == launch
    restored = loader.worker_stats["affinity"]
    assert restored["restored"] == restored["eligible"] > 0

    def fail_during_startup(self, state):
        assert os.sched_getaffinity(0) == set(budget.training_cpus)
        raise ValueError("startup failed")

    monkeypatch.setattr(GrainLoader, "_reset", fail_during_startup)
    with pytest.raises(ValueError, match="startup failed"):
        _reader(cfg, local=1, size=size)
    assert sorted(os.sched_getaffinity(0)) == launch


def test_mini_base_shuffled_images_replay_from_committed_cursor(tmp_path):
    cfg, size, docs = _mini(tmp_path, base=True)
    cfg = replace(cfg, shuffle=True, seed=271)
    changed = replace(cfg, seed=272)

    def ordered(seed):
        order = [source_index(len(docs), i, "mini", seed, 0, True) for i in range(len(docs))]
        assert sorted(order) == list(range(len(docs))) and order != sorted(order)
        return [docs[i] for i in order]

    # Source pixels distinguish the twelve otherwise identical messages. Check
    # them alongside shifted labels and draft boundaries before comparing seals.
    expected = _native_sequence(cfg, size, ordered(cfg.seed))
    with _reader(cfg, local=1, size=size) as loader, _pipeline(loader) as pipe:
        first = pipe.acquire()
        assert _receipt(first) == expected[0][0]
        pipe.commit(first)
        assert _receipt(pipe.acquire()) == expected[1][0]
        saved = pipe.state_dict()
        assert saved == expected[0][1]

    with _reader(cfg, local=1, size=size) as loader, _pipeline(loader) as resumed:
        resumed.load_state_dict(saved)
        for receipt, state in expected[1:]:
            step = resumed.acquire()
            assert _receipt(step) == receipt
            resumed.commit(step)
            assert resumed.state_dict() == state
        assert resumed.acquire() is None

    other = _native_sequence(changed, size, ordered(changed.seed))
    assert [receipt[-1] for receipt, _ in other] != [receipt[-1] for receipt, _ in expected]
    for conflict in (changed, replace(cfg, shuffle=False)):
        with _reader(conflict, local=1, size=size) as loader, pytest.raises(ValueError, match="finite anchor drift"):
            loader.load_state_dict(saved)


@pytest.mark.parametrize("base", [True, False], ids=["base", "chat"])
def test_images_and_draft_mask_match_after_full_queue_cold_restore(tmp_path, base):
    cfg, size, docs = _mini(tmp_path, base=base)
    expected = _native_sequence(cfg, size, docs)
    with _reader(cfg, local=1, size=size) as loader, _pipeline(loader, enabled=False) as sync:
        for receipt, state in expected:
            step = sync.acquire()
            assert _receipt(step) == receipt
            sync.commit(step)
            assert sync.state_dict() == state
        assert sync.acquire() is None and sync.peak_entries == 0

    path = tmp_path / "committed"
    with _reader(cfg, local=1, size=size) as loader:
        with pytest.raises(RuntimeError, match="rejected image update"), _pipeline(loader) as pipe:
            first = pipe.acquire()
            assert _receipt(first) == expected[0][0]
            pipe.commit(first)
            active = pipe.acquire()
            queued, _, private = pipe._future.result(timeout=30)
            assert _receipt(active) == expected[1][0] and _receipt(queued) == expected[2][0]
            assert pipe.peak_entries == 1 and private == expected[2][1]["data_plan"]
            # The producer has reached EOF, but only the first update was accepted.
            assert pipe.index == 1 and pipe.state_dict() == expected[0][1]
            dcp.save({"dataloader": pipe}, checkpoint_id=path, no_dist=True)
            raise RuntimeError("rejected image update")
        assert loader.closed and pipe._active is pipe._future is None
        assert pipe.state_dict() == expected[0][1]

    with _reader(cfg, local=1, size=size) as loader, _pipeline(loader) as resumed:
        dcp.load({"dataloader": resumed}, checkpoint_id=path, no_dist=True)
        assert resumed.index == 1 and resumed.state_dict() == expected[0][1]
        for old, (receipt, state) in zip((active, queued), expected[1:], strict=True):
            replay = resumed.acquire()
            old.full[0].model_kwargs["pixel_values"].zero_()
            old.full[0].model_kwargs["loss_kwargs"]["mtp_target_mask"].zero_()
            assert _receipt(replay) == receipt
            resumed.commit(replay)
            assert resumed.state_dict() == state
        assert resumed.acquire() is None


def _trainer_output(pipe):
    from titaninfra.engine.train_step import OfflineTrainer
    from titaninfra.monitoring.output import RunOutput

    # Use TorchTitan's actual Trainer.close and RunOutput's resource-before-stack order.
    trainer = object.__new__(OfflineTrainer)
    trainer.dataloader = pipe
    trainer.engine = Mock()
    trainer.metrics_processor = Mock()
    output = object.__new__(RunOutput)
    output.resource = trainer
    output.state = {}
    output.monitor = output.native_console = None
    output._compiler_receipt = Mock()
    output.persist = Mock()
    output.failure = Mock()
    output.stack = ExitStack()
    output.stack.enter_context(pipe)
    return output


def _exit_during_prefetch(loader, rank, *, trainer_oom=False):
    """One consumer raises while the other closes its output stack normally."""
    entered, release = Event(), Event()
    materialize = loader._local

    def hold_last(plan, *args):
        if plan.step == 2:
            entered.set()
            if not release.wait(timeout=30):
                raise TimeoutError("consumer did not drain the pending image update")
        return materialize(plan, *args)

    failing = rank == (0 if trainer_oom else 1)
    failure = torch.cuda.OutOfMemoryError("local OOM") if trainer_oom else RuntimeError("rank-local model failure")
    expected = pytest.raises(type(failure)) if failing else nullcontext()
    with expected as caught, ExitStack() as stack:
        stack.enter_context(patch.object(loader, "_local", hold_last))
        pipe = GrainStepPipeline(loader, prefetch=True, max_batch_bytes=1 << 20, alignment=None)
        shutdown = pipe._pool.shutdown

        def drain():
            release.set()
            shutdown()

        stack.enter_context(patch.object(pipe._pool, "shutdown", drain))
        actions = stack.enter_context(patch.object(pipe, "_action", wraps=pipe._action))
        output = _trainer_output(pipe) if failing and trainer_oom else None
        if output is None:
            stack.enter_context(pipe)
        pipe.commit(pipe.acquire())
        committed = pipe.state_dict()
        pipe.acquire()
        future = pipe._future
        assert entered.wait(timeout=30) and not future.done()
        if output is not None:
            # The peer can finish producer work but cannot join another consumer vote.
            with patch.object(pipe._control, "agree", side_effect=AssertionError("close vote")) as vote, output:
                raise failure
        if failing:
            raise failure
        if trainer_oom:
            release.set()
            future.result(timeout=30)
        stack.close()

    if failing:
        assert caught.value is failure
    if output is not None:
        vote.assert_not_called()
        assert output.state["status"] == "failed" and "cleanup_error" not in output.state
        output.resource.engine.close.assert_called_once_with()
        output.resource.metrics_processor.close.assert_called_once_with()
    assert [call.args[0] for call in actions.call_args_list] == ["acquire", "commit", "acquire"]
    assert future.done() and future.result()[0].update.step == 2
    assert loader.closed and pipe._active is pipe._future is None
    assert pipe.index == 1 and pipe.state_dict() == committed


def _fail_image_peer(rank, store, cfg, size, case="worker"):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2, timeout=timedelta(seconds=90))
    try:
        with _reader(cfg, local=1, size=size, dp=2, rank=rank) as loader, ExitStack() as stack:
            if case in ("consumer", "trainer_oom"):
                _exit_during_prefetch(loader, rank, trainer_oom=case == "trainer_oom")
                return
            pipe = stack.enter_context(_pipeline(loader))
            if case == "stale":
                previous = iter(pipe)
                next(previous)
                pipe.commit(0)
                saved = pipe.state_dict()
                pipe.load_state_dict(saved)
                iterator = previous if rank == 1 else iter(pipe)
                with pytest.raises(ValueError, match="stale iterator"):
                    next(iterator)
                assert pipe.index == 1 and pipe.state_dict() == saved
                return
            materialize = loader._local

            def fail_second(plan, *args, **kwargs):
                result = materialize(plan, *args, **kwargs)
                if rank == 1 and plan.step == 1:
                    raise ArithmeticError("failed after image collation")
                return result

            with patch.object(loader, "_local", fail_second):
                first = pipe.acquire()
                assert first.update.gas == 1 and len(first.full[0].model_kwargs["grid_thw"]) == 2
                future = pipe._future
                pipe.commit(first)
                saved = pipe.state_dict()
                with pytest.raises(ValueError, match="failed after image collation"):
                    pipe.acquire()
                assert future.done() and loader.closed and pipe._active is pipe._future is None
                assert pipe.index == 1 and pipe.state_dict() == saved
    finally:
        dist.destroy_process_group()


def test_image_prefetch_failure_drains_both_gloo_ranks(tmp_path):
    cfg, size, _ = _mini(tmp_path, base=True)
    torch.multiprocessing.spawn(_fail_image_peer, args=((tmp_path / "store").as_uri(), cfg, size), nprocs=2)


def test_one_stale_iterator_after_restore_rejects_both_gloo_draws(tmp_path):
    cfg, size, _ = _mini(tmp_path, base=True)
    torch.multiprocessing.spawn(_fail_image_peer, args=((tmp_path / "store").as_uri(), cfg, size, "stale"), nprocs=2)


def test_asymmetric_consumer_exit_drains_inflight_images_on_both_gloo_ranks(tmp_path):
    cfg, size, _ = _mini(tmp_path, base=True)
    torch.multiprocessing.spawn(_fail_image_peer, args=((tmp_path / "store").as_uri(), cfg, size, "consumer"), nprocs=2)


def test_run_output_rank_local_oom_drains_trainer_without_close_vote(tmp_path):
    cfg, size, _ = _mini(tmp_path, base=True)
    torch.multiprocessing.spawn(_fail_image_peer, args=((tmp_path / "store").as_uri(), cfg, size, "trainer_oom"), nprocs=2)


def _check_progress(pipe, native):
    assert pipe.state_dict() == native.state_dict()
    assert pipe.index == native.index
    assert pipe.committed_input_tokens == native.committed_input_tokens
    assert pipe.mix_unit == native.mix_unit == "row"
    assert pipe.committed_stream_epochs() == native.committed_stream_epochs() == {"mini": native.index / 3}
    assert pipe.terminal_audit == native.terminal_audit


def test_trainer_peek_draw_commit_and_restore_follow_consumer_cursor(tmp_path):
    cfg, size, _ = _mini(tmp_path, base=True)
    with (
        _reader(cfg, local=1, size=size) as native,
        _reader(cfg, local=1, size=size) as loader,
        closing(GrainStepPipeline(loader, prefetch=True, max_batch_bytes=1 << 20, alignment=None)) as pipe,
    ):
        config = SimpleNamespace(training=SimpleNamespace(steps=native.main_steps))
        trainer = SimpleNamespace(dataloader=pipe, config=config)
        reference = SimpleNamespace(dataloader=native, config=config)
        for i in range(native.main_steps):
            expected = grain.peek(reference)
            saved = pipe.state_dict()
            assert grain.peek(trainer) == expected
            update = pipe.prepare_step()
            plan = pipe.pending
            assert update == native.info and plan == native.pending
            assert grain.peek(trainer) == expected
            assert pipe.prepare_step() is update and pipe.pending is plan and pipe.drawn == 0
            if i == 1:
                # The producer has reached the end. Discard the half-consumed
                # second update and the queued third one, then replay both.
                pipe._future.result(timeout=30)
                next(iter(pipe))
                assert pipe.drawn == 1 and pipe.terminal_audit is None
                _check_progress(pipe, native)
                pipe.load_state_dict(saved)
                assert pipe.drawn == 0 and pipe.pending is None
                update = pipe.prepare_step()
                assert grain.update_digest(update) == expected and pipe.pending == plan
                assert grain.peek(trainer) == expected
            assert pipe.state_dict() == saved
            for drawn in range(1, update.gas + 1):
                assert _batch_id(next(iter(pipe))) == _batch_id(next(iter(native)))
                assert pipe.drawn == drawn
                _check_progress(pipe, native)
            pipe.commit(update.step)
            native.commit(update.step)
            assert pipe.drawn == 0 and pipe.pending is None
            _check_progress(pipe, native)
        assert pipe.terminal_audit is not None
        assert grain.peek(trainer) == grain.peek(reference)
        assert pipe.prepare_step() is None
        _check_progress(pipe, native)


def test_trainer_cannot_commit_partly_consumed_image_update(tmp_path):
    cfg, size, _ = _mini(tmp_path, base=True)
    with _reader(cfg, local=1, size=size) as loader, _pipeline(loader) as pipe:
        saved = pipe.state_dict()
        update = pipe.prepare_step()
        next(iter(pipe))
        assert pipe.drawn == 1 < update.gas
        with pytest.raises(ValueError, match="commit"):
            pipe.commit(update.step)
        assert pipe.state_dict() == saved and pipe.index == 0


@pytest.mark.parametrize("failed", [False, True], ids=["normal", "consumer-failure"])
def test_output_stack_close_drains_pending_step_without_failure_vote(tmp_path, failed):
    cfg, size, _ = _mini(tmp_path, base=True)
    with _reader(cfg, local=1, size=size) as loader, ExitStack() as stack:
        pipe = stack.enter_context(GrainStepPipeline(loader, prefetch=True, max_batch_bytes=1 << 20, alignment=None))
        pipe.commit(pipe.acquire())
        committed = pipe.state_dict()
        pipe.acquire()
        future = pipe._future
        assert future is not None
        primary = RuntimeError("target forward failed")
        expected = pytest.raises(RuntimeError, match="target forward failed") if failed else nullcontext()
        with patch.object(pipe, "_action", wraps=pipe._action) as vote:
            with expected as error:
                try:
                    if failed:
                        raise primary
                finally:
                    # RunOutput.close calls ExitStack.close(), which passes a
                    # null exception triple even while unwinding the model.
                    stack.close()
            if failed:
                assert error.value is primary
            vote.assert_not_called()
        assert future.done() and loader.closed and pipe._active is pipe._future is None
        assert pipe.index == 1 and pipe.state_dict() == committed


def test_update_releases_last_image_before_prefetching_a_third_step(tmp_path):
    from titaninfra.engine import grain as engine
    from titaninfra.engine.train_step import OfflineTrainer
    from titaninfra.monitoring.ordinary import OrdinaryRunOutput

    cfg, size, _ = _mini(tmp_path, base=True)
    # Keep TorchTitan's metered generator. This input-only check has no model CE.
    cfg = replace(cfg, stream_loss_ids=())
    trainer = object.__new__(OfflineTrainer)
    trainer.config = SimpleNamespace(
        training=SimpleNamespace(steps=3, num_tokens_per_microbatch_per_dp_rank=size),
        model=SimpleNamespace(max_context_length=size),
    )
    trainer.metrics_processor = SimpleNamespace(
        data_loading_times=[], ntokens_since_last_log=0, step_last_log=0, reset=lambda: None,
    )
    trainer.engine = SimpleNamespace(
        num_completed_steps=0, optim=SimpleNamespace(lr_schedulers=SimpleNamespace(get_metrics=dict))
    )
    generators, images = [], []

    def consume(t, batches, update, lr):
        # Hold the actual iterator so only explicit close can release its suspended frame.
        generators.append(batches)
        for _ in range(update.gas):
            batch = next(batches)
        images.append(ref(batch.model_kwargs["pixel_values"]))
        t.engine.num_completed_steps += 1

    with _reader(cfg, local=1, size=size) as loader, _pipeline(loader) as pipe, patch.object(engine, "record"):
        trainer.dataloader = pipe
        outer = trainer.microbatch_generator(pipe)
        for i in range(3):
            engine.update(trainer, consume, outer)
            assert all(image() is None for image in images)
            assert trainer.metrics_processor.ntokens_since_last_log == 2 * size * (i + 1)
            if i == 0:
                grain.peek(trainer)
                pipe._future.result(timeout=30)
                assert loader.index == 3 and pipe.index == 1
                assert pipe.committed_stream_epochs() == {"mini": 1 / 3}
                output = SimpleNamespace(rank=0, trainer=trainer, _train=SimpleNamespace(uses_grain=True), state={})
                OrdinaryRunOutput.record_stream_exposure(output, "start")
                report = output.state["stream_exposure"]["start"]
                stream = report["streams"]["mini"]
                assert report["completed_steps"] == 1 and stream["committed"] == 4
                assert stream["committed_passes"] == 1 / 3 and stream["input_tokens"] == 2 * size
        assert len(trainer.metrics_processor.data_loading_times) == 6
