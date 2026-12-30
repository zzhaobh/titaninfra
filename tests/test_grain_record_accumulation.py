"""Finite and fixed-step no_pack updates keep global row order across complete DP waves."""

from dataclasses import replace
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist

from tests.test_grain_fixed_records import _fixed_text, _plain_step
from tests.test_grain_record_loader import _SIZE, _consume, _reader, _text
from tests.test_grain_trim import _leaf, _prepared, _trim
from titaninfra.data.elastic_plan import PackedRow, StepPlan
from titaninfra.planning.inputs import place_grain_rows, place_record_rows


@pytest.mark.parametrize("repeating", [False, True])
def test_record_waves_require_a_complete_global_microbatch(repeating):
    assert place_record_rows(12, dp=2, local_batch_size=2, repeating=repeating) == (
        ((0, 1), (4, 5), (8, 9)), ((2, 3), (6, 7), (10, 11)),
    )
    grid = place_record_rows(32, dp=8, local_batch_size=1, repeating=repeating)
    assert [i for wave in zip(*grid, strict=True) for (i,) in wave] == list(range(32))
    for count in (2, 5, 10):
        with pytest.raises(ValueError, match="divisible"):
            place_record_rows(count, dp=2, local_batch_size=2, repeating=repeating)
    rows = tuple(PackedRow(i, "chat", str(i), 5, 2, 1) for i in range(4))
    for changes in ({"stream_id": "other"}, {"visual_patches": 1}, {"loss_tokens": 0}, {"trajectories": 2}):
        plan = StepPlan(0, (*rows[:-1], replace(rows[-1], **changes)))
        if not repeating and "visual_patches" in changes:
            assert place_grain_rows(plan, dp=2, local_batch_size=1, record_batch_size=4) == (
                ((0,), (2,)), ((1,), (3,)),
            )
            continue
        with pytest.raises(ValueError, match="supervised records"):
            place_grain_rows(plan, dp=2, local_batch_size=1, record_batch_size=4, repeating=repeating)
    with pytest.raises(ValueError, match="supervised records"):
        place_grain_rows(StepPlan(0, rows), dp=2, local_batch_size=1, pipeline_microbatches=2,
                         record_batch_size=4, repeating=repeating)


def test_text_gas_two_preserves_single_wave_cursor_and_cropped_records(tmp_path):
    cfg = replace(_fixed_text(tmp_path), global_batch_size=4, steps=3)
    texts = ["ABC", "EFGHIJ", "MN"] * 4
    with _reader(cfg, local=4, size=5) as baseline:
        state = baseline.state_dict()
        for step in range(3):
            expected = texts[step * 4 : step * 4 + 4]
            reference = _plain_step(baseline, expected)
            with _reader(cfg, local=2, size=5) as accumulated:
                accumulated.load_state_dict(state)
                update = accumulated.prepare_step()
                assert update == replace(reference, gas=2)
                batches = iter(accumulated)
                for wave in range(2):
                    batch = next(batches)
                    for slot in range(2):
                        section = slice(slot * 5, (slot + 1) * 5)
                        valid = ~batch.padding_mask[section]
                        text = expected[2 * wave + slot]
                        assert batch.input[section][valid].tolist() == list(map(ord, text[:-1]))
                        assert batch.labels[section][valid].tolist() == list(map(ord, text[1:]))
                    assert accumulated.state_dict() == state
                accumulated.commit(step)
                state = accumulated.state_dict()
                assert state == baseline.state_dict()
        assert baseline.prepare_step() is None


def _message_peers(rank, rendezvous, cfg, saved, references, final):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=90))
    try:
        with _reader(cfg, dp=2, rank=rank, local=2) as loader:
            loader.load_state_dict(saved)
            for reference, inputs, labels, weights in references:
                before = loader.state_dict()
                update = loader.prepare_step()
                assert update.gas == 2 and update.dummy_slots == 0
                assert update.global_trajectories == 8
                assert update.row_hashes == reference.row_hashes
                assert update.plan_digest == reference.plan_digest
                assert update.global_loss_tokens == reference.global_loss_tokens
                assert update.global_input_tokens == reference.global_input_tokens
                batches = iter(loader)
                rank_inputs = rank_losses = 0
                for wave in range(2):
                    batch = next(batches)
                    start = (4 * wave + 2 * rank) * _SIZE
                    part = slice(start, start + 2 * _SIZE)
                    assert torch.equal(batch.input, inputs[part])
                    assert torch.equal(batch.labels, labels[part])
                    assert torch.equal(batch.model_kwargs["loss_kwargs"]["loss_weights"], weights[part])
                    rank_inputs += int((~batch.padding_mask).sum())
                    rank_losses += int(batch.loss_token_counts)
                    assert loader.state_dict() == before
                assert update.rank_inputs[rank] == rank_inputs and update.rank_losses[rank] == rank_losses
                loader.commit(update.step)
            assert loader.state_dict() == final
            assert loader.prepare_step() is None
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("finite", [False, True])
def test_dp1_to_gloo_dp2_message_waves_keep_masks_and_global_state(tmp_path, finite):
    cfg, docs = _text(tmp_path, repeat=3 if finite else None)
    cfg = replace(cfg, global_batch_size=8, mode="strict" if finite else "infinite", steps=None if finite else 3)
    with _reader(cfg, local=8) as baseline:
        _consume(baseline, docs, 0)
        saved = baseline.state_dict()
        references = []
        for step in (1, 2):
            update, batch = _consume(baseline, docs, step)
            references.append((update, batch.input, batch.labels, batch.model_kwargs["loss_kwargs"]["loss_weights"]))
        final = baseline.state_dict()
    torch.multiprocessing.spawn(
        _message_peers, args=((tmp_path / "store").as_uri(), cfg, saved, references, final), nprocs=2,
    )


def test_message_trim_uses_each_unsorted_record_wave():
    rows = tuple(PackedRow(i, "chat", str(i), n, i + 1, 1) for i, n in enumerate((12, 20, 115, 34)))
    plan = StepPlan(0, rows)
    for rank, loader in enumerate(_prepared()):
        loader.cfg.mode = "infinite"
        loader.record_batch_size = 4
        loader.pending = plan
        loader.batches = [_leaf(row) for row in rows[rank::2]]
        loader.info = replace(
            loader.info, global_input_tokens=181, global_loss_tokens=10, global_trajectories=4,
            rank_inputs=(127, 54), rank_losses=(4, 6), in_row_padding=4 * loader.size - 181,
            dummy_slots=0, plan_digest=plan.digest,
        )
        batches, stats = _trim(loader)
        assert stats["widths"] == [32, 128]
        assert [int(batch.loss_token_counts) for (batch,) in batches] == [rank + 1, rank + 3]
