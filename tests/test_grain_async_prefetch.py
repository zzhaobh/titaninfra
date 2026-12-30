"""Untrimmed Grain lookahead with real rows, private progress and one speculative slot."""

import json
from contextlib import closing
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from threading import Event
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch.utils._pytree import tree_leaves

from tests.test_grain_fixed_records import _fixed_text
from tests.test_grain_record_loader import _SIZE, _reader, _text
from titaninfra.data.grain_layout import compact_record_groups
from titaninfra.data.grain_loader import _batch_id
from titaninfra.data.grain_prefetch import GrainStepPipeline


def _config(tmp_path, messages=False):
    cfg = _text(tmp_path)[0] if messages else _fixed_text(tmp_path)
    return replace(
        cfg, mode="infinite", steps=3, global_batch_size=4, stream_loss_ids=("chat" if messages else "x",)
    )


def _pipeline(loader, *, enabled=True, budget=1 << 20):
    return closing(GrainStepPipeline(loader, prefetch=enabled, max_batch_bytes=budget, alignment=None))


def _storage(batches):
    by_address = {}
    for batch in batches:
        fields = batch.as_input_dict(), batch.loss_token_counts, batch.routing_token_counts
        for tensor in tree_leaves(fields):
            if not torch.is_tensor(tensor):  # The image wire also carries integer special-token IDs.
                continue
            storage = tensor.untyped_storage()
            by_address[storage.data_ptr()] = storage.nbytes()
    return by_address


def test_exact_single_row_pretraining_preserves_every_target(tmp_path):
    cfg = replace(_fixed_text(tmp_path), global_batch_size=1, mode="strict", budget_policy="exact")
    rows = ["A" * 128 + letter for letter in "XYZW"]
    Path(cfg.streams[0].local).write_text("".join(json.dumps({"text": row}) + "\n" for row in rows))
    with _reader(cfg, local=1, size=128) as loader, _pipeline(loader, budget=128 * 25 + 16) as pipe:
        for row in rows:
            step = pipe.acquire()
            (batch,) = step.full
            assert step.tensor_bytes == sum(_storage(step.full).values()) == 128 * 25 + 16
            assert batch.input.tolist() == list(map(ord, row[:-1]))
            assert batch.labels.tolist() == list(map(ord, row[1:]))
            assert step.update.global_input_tokens == step.update.global_loss_tokens == 128
            pipe.commit(step)
        assert pipe.acquire() is None


def test_untrimmed_path_rejects_unsupported_delivery_before_submission(tmp_path):
    with _reader(_config(tmp_path), local=2, size=5) as loader:
        before = loader.state_dict()
        with patch("titaninfra.data.grain_prefetch.ThreadPoolExecutor") as pool:
            for owner, field, value in (
                (loader, "delivery", object()), (loader, "mm", True), (loader.cfg, "num_mtp_layers", 1),
                (loader.cfg, "varlen", True), (loader.cfg, "calibration", 1),
            ):
                with patch.object(owner, field, value), pytest.raises(ValueError, match="idle flat DP"):
                    _pipeline(loader)
            pool.assert_not_called()
        assert loader.state_dict() == before


def test_tampered_stream_ids_cannot_publish_a_consumer_cursor(tmp_path):
    with _reader(_config(tmp_path), local=2, size=5) as loader, _pipeline(loader) as pipe:
        before = pipe.state_dict()
        step = pipe.acquire()
        step.full[0].model_kwargs["loss_kwargs"]["stream_ids"][0] = 1
        with pytest.raises(ValueError, match="consumer batch drift"):
            pipe.commit(step)
        assert pipe.state_dict() == before and loader.closed


def test_prefetched_pairs_use_the_active_placement_across_cold_restore(tmp_path):
    cfg, _ = _text(tmp_path, repeat=1.5)
    # Put the two longest prompts together in update two. Consecutive
    # updates then have different placements despite identical geometry.
    path = Path(cfg.streams[0].local)
    lines = path.read_text().splitlines(keepends=True)
    lines[-3], lines[-2] = lines[-2], lines[-3]
    path.write_text("".join(lines))

    def consume(pipe):
        step = pipe.acquire()
        queued, _, _ = pipe._future.result(timeout=30)
        assert queued.record_placement != step.record_placement
        batches = iter(pipe)
        groups = [[next(batches)] for _ in range(step.update.gas)]
        args = dict(loader=pipe, update=step.update, isolation="flex")
        # Even a fully advanced producer cannot attest to this update.
        with patch.object(pipe, "_loader", None):
            packed = compact_record_groups(groups, **args)
        assert all(b.input.numel() == _SIZE for (b,) in packed)
        assert sum(int(b.loss_token_counts) for (b,) in packed) == step.update.global_loss_tokens
        pipe.commit(step.update.step)
        with pytest.raises(ValueError, match="active"):
            compact_record_groups(groups, **args)
        return step.record_placement, tuple(_batch_id(b) for (b,) in packed), pipe.state_dict()

    with _reader(cfg, local=2) as loader:
        loader.bind_record_isolation("flex")
        with _pipeline(loader) as pipe:
            _, _, saved = consume(pipe)
            expected = consume(pipe)
    with _reader(cfg, local=2) as loader:
        loader.bind_record_isolation("flex")
        with _pipeline(loader) as cold:
            cold.load_state_dict(saved)
            assert consume(cold) == expected


def test_prefetched_pairs_reject_changed_placement_before_compaction_and_commit(tmp_path):
    cfg, _ = _text(tmp_path, choose=8)
    with _reader(cfg, local=2) as loader:
        loader.bind_record_isolation("flex")
        with _pipeline(loader) as pipe:
            before = pipe.state_dict()
            step = pipe.acquire()
            batches = iter(pipe)
            groups = [[next(batches)] for _ in range(step.update.gas)]
            (waves,) = step.record_placement
            object.__setattr__(step, "record_placement", (waves[::-1],))
            with pytest.raises(ValueError, match="active"):
                compact_record_groups(groups, loader=pipe, update=step.update, isolation="flex")
            with pytest.raises(ValueError, match="consumer update drift"):
                pipe.commit(step.update.step)
            assert pipe.state_dict() == before and pipe.index == 0


@pytest.mark.parametrize("messages", [False, True], ids=["text", "sft"])
@pytest.mark.parametrize("prefetch", [False, True], ids=["sync", "async"])
def test_no_trim_matches_native_draws_and_reserves_full_storage(tmp_path, messages, prefetch):
    cfg = _config(tmp_path, messages)
    size = _SIZE if messages else 5
    budget = 2 * (2 * size * (25 + 4 + 4 * int(messages)) + 16)
    with (
        _reader(cfg, local=2, size=size) as baseline,
        _reader(cfg, local=2, size=size) as loader,
        _pipeline(loader, enabled=prefetch, budget=budget) as pipe,
    ):
        for i in range(cfg.steps):
            before = baseline.state_dict()
            update = baseline.prepare_step()
            batches = iter(baseline)
            hashes = tuple(_batch_id(next(batches)) for _ in range(update.gas))
            step = pipe.acquire()
            assert step.update == update and step.update.gas == 2
            assert step.plan == baseline.pending and step.refs == baseline.planner.refs
            assert step.trimmed == () and tuple(map(_batch_id, step.full)) == hashes
            allocations = _storage(step.full)
            assert sum(allocations.values()) == step.tensor_bytes == budget
            if prefetch and i + 1 < cfg.steps:
                future = pipe._future
                queued, _, _ = future.result(timeout=30)
                assert queued.update.step == i + 1
                assert allocations.keys().isdisjoint(_storage(queued.full))
                assert pipe.peak_entries == 1 and pipe.peak_bytes == budget
                with pytest.raises(ValueError, match="commit required"):
                    pipe.acquire()
                assert pipe._future is future
            assert pipe.index == i and pipe.state_dict() == before
            baseline.commit(i)
            pipe.commit(step)
            assert pipe.index == i + 1 and pipe.state_dict() == baseline.state_dict()
        assert pipe.acquire() is None and pipe.peak_entries == int(prefetch)


def test_cancel_and_restore_full_slot_never_recycles_abandoned_tensors(tmp_path):
    cfg = _config(tmp_path)
    with _reader(cfg, local=2, size=5) as loader, _pipeline(loader) as pipe:
        initial = pipe.state_dict()
        cancelled = pipe.acquire()
        future, _, _ = pipe._future.result(timeout=30)
        hashes = tuple(map(_batch_id, cancelled.full))
        pipe.load_state_dict(initial)
        assert pipe.index == 0 and pipe._active is None and pipe._future is None
        replay = pipe.acquire()
        cancelled.full[0].labels.fill_(0)
        assert tuple(map(_batch_id, replay.full)) == hashes
        pipe.commit(replay)
        saved = pipe.state_dict()
        queued, _, private = pipe._future.result(timeout=30)
        assert queued.update == future.update and private != saved["data_plan"]
        expected = tuple(map(_batch_id, queued.full))
        pipe.load_state_dict(saved)
        resumed = pipe.acquire()
        for old in (future, queued):
            old.full[-1].model_kwargs["loss_kwargs"]["stream_ids"].fill_(9)
        assert tuple(map(_batch_id, resumed.full)) == expected
        pipe.commit(resumed)
        assert pipe.state_dict()["data_plan"] == private


def test_mini_infinite_group_cold_restore_discards_full_prefetch_slot(tmp_path):
    import torch.distributed.checkpoint as dcp

    from tests.test_grain_prefetch_media import _mini, _receipt

    cfg, packed, docs = _mini(tmp_path, base=True)
    # Keep two whole image conversations per row while leaving enough
    # padding for the second update to need two complete groups.
    size = packed + packed // 3
    assert 2 * len(docs[0].tokens) <= size + 1 < 3 * len(docs[0].tokens)
    stream = cfg.streams[0].model_copy(update={"repeat": None, "proportion": 1.0})
    cfg = replace(cfg, streams=[stream], steps=3, mode="infinite")
    path = tmp_path / "committed"
    with _reader(cfg, local=2, size=size) as loader, _pipeline(loader) as pipe:
        first = pipe.acquire()
        pipe.commit(first)
        committed = pipe.state_dict()
        assert json.loads(committed["data_plan"])["planner"]["group_layout"] == [1, 2, 1]
        assert pipe.committed_input_tokens == 2 * packed < pipe.target
        active = pipe.acquire()
        queued, _, private = pipe._future.result(timeout=30)
        assert pipe.peak_entries == 1 and pipe.index == 1 and pipe.state_dict() == committed
        assert json.loads(private)["planner"]["cursor"]["epoch"] == 1
        for step, groups in zip((first, active, queued), (1, 2, 1), strict=True):
            assert step.update.gas == len(step.full) == groups and step.update.dummy_slots == 0
            assert step.update.global_input_tokens == 2 * groups * packed
            assert step.update.global_trajectories == 4 * groups
            assert sum(int(b.labels.ne(-100).sum()) for b in step.full) == step.update.global_loss_tokens > 0
            for batch in step.full:
                mask = batch.model_kwargs["loss_kwargs"]["mtp_target_mask"]
                assert mask.any() and not mask[batch.padding_mask].any()
                assert len(batch.model_kwargs["grid_thw"]) == 4
        expected = _receipt(active), _receipt(queued)
        # The private producer has exhausted the horizon. Persist only
        # the first successful update and abandon both resident batches.
        dcp.save({"dataloader": pipe}, checkpoint_id=path, no_dist=True)

    with _reader(cfg, local=2, size=size) as loader, _pipeline(loader) as cold:
        dcp.load({"dataloader": cold}, checkpoint_id=path, no_dist=True)
        assert cold.index == 1 and cold.state_dict() == committed
        resumed = cold.acquire()
        assert _receipt(resumed) == expected[0]
        cold.commit(resumed)
        assert cold.committed_input_tokens == 6 * packed > 2 * cold.target
        saved = cold.state_dict()
        assert cold._future.result(timeout=30)[2] == private

    with _reader(cfg, local=2, size=size) as loader, _pipeline(loader, enabled=False) as sync:
        sync.load_state_dict(saved)
        final = sync.acquire()
        assert _receipt(final) == expected[1]
        sync.commit(final)
        assert sync.state_dict()["data_plan"] == private and sync.acquire() is None


def _mini_row_evidence(step, rank, size, count):
    """Compare real rows by logical identity across changed DP placements and update boundaries."""
    from titaninfra.data.inkling2_base import EOS
    from titaninfra.models.inkling2_loop.draft_taps import DraftTaps
    from titaninfra.planning.inputs import place_grain_rows
    from titaninfra.speculative.anchors import _select_anchors
    from titaninfra.speculative.draft import supervised_draft_rows

    update = step.update
    assert len(step.plan.rows) == count and update.global_trajectories == 2 * count
    assert update.global_input_tokens == count * size and update.dummy_slots == (count % 2) * size
    assert update.gas == len(step.full) == (count + 1) // 2
    assert update.physical_slots == update.gas * 2 * size and update.in_row_padding == 0
    assert sum(int(b.loss_token_counts) for b in step.full) == update.rank_losses[rank]
    assert sum(update.rank_losses) == update.global_loss_tokens > 0
    waves = place_grain_rows(step.plan, dp=2, local_batch_size=1)[rank]
    evidence = []
    for (slot,), batch in zip(waves, step.full, strict=True):
        loss = batch.model_kwargs["loss_kwargs"]
        mask = loss["mtp_target_mask"]
        taps = DraftTaps(torch.zeros((), dtype=torch.bfloat16).expand(size, 4, 2304), batch.positions, batch.padding_mask)
        rows = supervised_draft_rows(
            labels=batch.labels, positions=batch.positions, padding_mask=batch.padding_mask, taps=taps,
            loss_weights=loss["loss_weights"], mtp_target_mask=mask,
        )
        anchors, targets = _select_anchors(rows, device=batch.labels.device, hidden=2304, block_size=8, limit=4)
        if slot is None:
            assert batch.padding_mask.all() and not mask.any() and not batch.loss_token_counts.item()
            assert not loss["loss_weights"].any() and "pixel_values" not in batch.model_kwargs
            assert not targets.valid_mask.any() and not anchors.numel()
            continue
        assert len(batch.model_kwargs["grid_thw"]) == 2 and batch.labels.eq(EOS).sum() == 2
        assert not mask[size // 2] and mask[-1] and batch.labels[-1] == EOS
        assert anchors.numel() == 4
        evidence.append((
            step.plan.rows[slot].row_id, update.row_hashes[slot], _batch_id(batch), anchors.tolist(),
            targets.valid_mask[anchors].tolist(), targets.token_ids[anchors].tolist(), targets.counts.tolist(),
        ))
    return evidence


def _finite_mini_tail(rank, store, cfg, size, path):
    import torch.distributed.checkpoint as dcp

    from tests.test_grain_prefetch_media import _receipt

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2, timeout=timedelta(seconds=90))
    try:
        def reader(config):
            return _reader(config, local=1, size=size, dp=2, rank=rank)

        legacy, grouped = [], []
        with reader(replace(cfg, saved_group_layout=())) as loader, _pipeline(loader, enabled=False) as pipe:
            assert "group_layout" not in json.loads(pipe.state_dict()["data_plan"])["planner"]
            for count in (2, 3, 2):
                step = pipe.acquire()
                legacy.extend(_mini_row_evidence(step, rank, size, count))
                pipe.commit(step)
            assert pipe.acquire() is None

        with reader(cfg) as loader, _pipeline(loader) as pipe:
            assert pipe.main_steps == 3
            first = pipe.acquire()
            grouped.extend(_mini_row_evidence(first, rank, size, 2))
            pipe.commit(first)
            active = pipe.acquire()
            grouped.extend(_mini_row_evidence(active, rank, size, 2))
            queued, _, private = pipe._future.result(timeout=30)
            expected = _receipt(queued)
            assert pipe.index == 1 and queued.update.step == 2 and pipe.peak_entries == 1
            pipe.commit(active)
            committed = pipe.state_dict()
            planner = json.loads(committed["data_plan"])["planner"]
            assert planner["group_layout"] == [2, 1, 1] and planner["finite_rows"] == 7
            assert pipe.index == 2 and pipe.committed_input_tokens == 4 * size and committed["data_plan"] != private
            dcp.save({"dataloader": pipe}, checkpoint_id=path)

        with reader(cfg) as loader, _pipeline(loader) as cold:
            dcp.load({"dataloader": cold}, checkpoint_id=path)
            assert cold.index == 2 and cold.state_dict() == committed
            final = cold.acquire()
            assert _receipt(final) == expected
            grouped.extend(_mini_row_evidence(final, rank, size, 3))
            cold.commit(final)
            assert cold.committed_input_tokens == 7 * size and cold.state_dict()["data_plan"] == private
            assert cold.acquire() is None

        peers = [None, None]
        dist.all_gather_object(peers, (legacy, grouped))
        before, after = (sorted(a + b) for a, b in zip(*peers, strict=True))
        assert [row[0] for row in after] == list(range(7))
        assert before == after
    finally:
        dist.destroy_process_group()


def test_finite_mini_complete_groups_restore_prefetched_partial_tail(tmp_path):
    from tests.test_grain_prefetch_media import _mini

    cfg, size, _ = _mini(tmp_path, base=True)
    # ceil(12 * 1.125) = 14 messages, two per row. The finite horizon
    # balances 7 rows across 3 updates, reserving the odd row for the end.
    stream = cfg.streams[0].model_copy(update={"repeat": 1.125})
    args = ((tmp_path / "store").as_uri(), replace(cfg, streams=[stream]), size, tmp_path / "committed")
    torch.multiprocessing.spawn(_finite_mini_tail, args=args, nprocs=2)


def test_over_budget_rejected_before_allocating_multirow_batch(tmp_path):
    cfg = _config(tmp_path)
    with _reader(cfg, local=2, size=5) as loader, _pipeline(loader, budget=2 * (2 * 5 * 29 + 16) - 1) as pipe:
        before = pipe.state_dict()
        with patch.object(loader, "_local", side_effect=AssertionError("allocated")) as materialize:
            with pytest.raises(ValueError, match="prefetch tensor budget"):
                pipe.acquire()
            materialize.assert_not_called()
        assert pipe.state_dict() == before and pipe.peak_bytes == 0 and loader.closed


def test_mini_reserves_patches_and_grids_before_materializing_both_slots(tmp_path):
    from tests.test_grain_prefetch_media import _mini

    cfg, size, docs = _mini(tmp_path)
    # Each wave packs two 80x40 images. Reserve one grid per patch, then
    # measure the actual one grid per image. All controls include stream IDs.
    fields = 2 * (size * (25 + 4 + 4 + 1) + 16)
    pixels = sum(doc.images[0].nbytes for doc in docs[:4])
    actual = fields + pixels + 4 * 24
    limit = fields + pixels + 8 * 24
    with _reader(cfg, local=1, size=size) as loader, _pipeline(loader, budget=limit - 1) as pipe:
        before = pipe.state_dict()
        with patch.object(loader, "_local", side_effect=AssertionError("allocated")) as materialize:
            with pytest.raises(ValueError, match="prefetch tensor budget"):
                pipe.acquire()
            materialize.assert_not_called()
        assert loader.closed and pipe.peak_resident_bytes == 0 and pipe.state_dict() == before
    with _reader(cfg, local=1, size=size) as loader, _pipeline(loader, budget=limit) as pipe:
        first = pipe.acquire()
        queued, _, _ = pipe._future.result(timeout=30)
        assert first.tensor_bytes == queued.tensor_bytes == actual
        assert sum(_storage(first.full + queued.full).values()) == 2 * actual
        assert pipe.peak_entries == 1 and pipe.peak_bytes == limit
        assert pipe.peak_resident_bytes == actual + limit
        pipe.commit(first)


@pytest.mark.parametrize("field", ["pixel_values", "grid_thw", "mtp_target_mask", "visual_patches", "segment_squares"])
def test_mini_rejects_changed_draft_or_visual_delivery_before_publishing(tmp_path, field):
    from tests.test_grain_prefetch_media import _mini

    cfg, size, _ = _mini(tmp_path)
    with _reader(cfg, local=1, size=size) as loader, _pipeline(loader) as pipe:
        before = pipe.state_dict()
        step = pipe.acquire()
        kw = step.full[0].model_kwargs
        if field in ("visual_patches", "segment_squares"):
            row = step.plan.rows[0]
            object.__setattr__(row, field, getattr(row, field) + 1)
            assert step.plan.digest == step.update.plan_digest
        elif field == "mtp_target_mask":
            kw["loss_kwargs"][field][0].logical_not_()
        else:
            kw[field].view(-1)[0] += 1
        with pytest.raises(ValueError, match="consumer (batch|update) drift"):
            pipe.commit(step)
        assert pipe.state_dict() == before and pipe.index == 0
        assert loader.closed and pipe._active is pipe._future is None


def test_mini_no_pack_and_trim_stay_outside_draft_prefetch(tmp_path):
    from tests.test_mtp_grain_native_rows import _source

    cfg, size, _ = _source(tmp_path, "no_pack")
    with _reader(replace(cfg, num_mtp_layers=1), local=2, size=size) as loader:
        with pytest.raises(ValueError, match="idle flat DP"):
            _pipeline(loader)
    cfg, size, _ = _source(tmp_path, "full_sample")
    with _reader(replace(cfg, num_mtp_layers=1), local=1, size=size) as loader:
        with pytest.raises(ValueError, match="idle flat DP"):
            GrainStepPipeline(loader, prefetch=True, max_batch_bytes=1 << 20, alignment=128)
        with patch.object(loader.cfg, "num_mtp_layers", 2), pytest.raises(ValueError, match="idle flat DP"):
            _pipeline(loader)


def test_mini_image_free_wave_and_dummy_keep_only_token_and_mask_storage(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from tests.test_mtp_grain_native_rows import _image, _source

    cfg, size, _ = _source(tmp_path, "full_sample")
    # Two images per packed row on the first wave. The last admitted
    # document is text-only and its peer slot is empty.
    samples = [_image(color, " side" * 720) for color in ("red", "blue", "green", "orange", "purple")]
    del samples[-1]["messages"][0]["blocks"][0]
    pq.write_table(pa.Table.from_pylist(samples), cfg.streams[0].local)
    with _reader(replace(cfg, num_mtp_layers=1), local=2, size=size) as loader, _pipeline(loader) as pipe:
        step = pipe.acquire()
        images, plain = step.full
        assert len(images.model_kwargs["grid_thw"]) == 4
        assert "pixel_values" not in plain.model_kwargs and "grid_thw" not in plain.model_kwargs
        mask = plain.model_kwargs["loss_kwargs"]["mtp_target_mask"]
        assert step.update.dummy_slots == size and plain.padding_mask[size:].all()
        assert mask[:size].any() and not mask[size:].any()
        assert step.tensor_bytes == sum(_storage(step.full).values())
        pipe.commit(step)
        assert pipe.acquire() is None


@pytest.mark.parametrize("consumer_error", [False, True])
def test_worker_exception_preserves_the_last_consumer_commit(tmp_path, consumer_error):
    cfg = _config(tmp_path)
    entered, release = Event(), Event()
    with _reader(cfg, local=2, size=5) as loader:
        materialize = loader._local

        def fail_second(plan, refs, grid):
            if plan.step == 1:
                entered.set()
                if not release.wait(timeout=30):
                    raise TimeoutError("consumer did not finish")
                raise ArithmeticError("future worker failed")
            return materialize(plan, refs, grid)

        expected = (
            pytest.raises(RuntimeError, match="consumer failed")
            if consumer_error else pytest.raises(ArithmeticError, match="future worker failed")
        )
        with patch.object(loader, "_local", fail_second), expected as error, _pipeline(loader) as pipe:
            initial = pipe.state_dict()
            first = pipe.acquire()
            future = pipe._future
            try:
                assert entered.wait(timeout=30)
                if consumer_error:
                    raise RuntimeError("consumer failed")
                pipe.commit(first)
                saved = pipe.state_dict()
            finally:
                release.set()
            pipe.acquire()
        if consumer_error:
            assert any("future worker failed" in note for note in error.value.__notes__)
            assert pipe.state_dict() == initial
        else:
            assert pipe.state_dict() == saved != initial
        assert future.done() and loader.closed and pipe._active is pipe._future is None
        pipe.close()


def _fail_peer(rank, store, cfg):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        with _reader(cfg, local=2, size=5, rank=rank, dp=2) as loader, _pipeline(loader) as pipe:
            assert pipe.group.control is not loader.group.control
            materialize = loader._local

            def fail_rank(plan, refs, grid):
                if rank == 1 and plan.step == 1:
                    raise ArithmeticError("rank one worker failed")
                return materialize(plan, refs, grid)

            with patch.object(loader, "_local", fail_rank):
                first = pipe.acquire()
                assert bool(first.refs) == (rank == 0)
                pipe.commit(first)
                saved = pipe.state_dict()
                with pytest.raises(ValueError, match="rank one worker failed"):
                    pipe.acquire()
                assert loader.closed and pipe.state_dict() == saved and pipe.index == 1
    finally:
        dist.destroy_process_group()


def test_untrimmed_worker_failure_reaches_all_gloo_consumers(tmp_path):
    torch.multiprocessing.spawn(
        _fail_peer, args=((tmp_path / "store").as_uri(), _config(tmp_path)), nprocs=2
    )
