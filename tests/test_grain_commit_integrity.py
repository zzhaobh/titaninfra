"""Grain must expose only committed progress after drift or an interrupted update."""

from contextlib import closing
from types import SimpleNamespace as NS

import pytest

from tests.test_grain_loader import build, config
from tests.test_grain_plan import stream


@pytest.fixture
def cfg(tmp_path):
    # One 3-token row and one 2-token row per update, with distinct
    # payloads so a speculative draw cannot masquerade as its successor.
    source = stream(tmp_path, ["abcd", "xyz", "efgh", "ijk", "lmno", "pqr"], name="x", pack_strategy="no_pack")
    return config(source.config, steps=3, stream_loss_ids=("x",), num_mtp_layers=1)


def test_live_update_fields_preserve_cross_rank_wire_digest(cfg):
    from dataclasses import asdict

    from titaninfra.data.grain_loader import _update_fields
    from titaninfra.data.grain_packing import digest

    with closing(build(cfg)) as loader:
        assert _update_fields(None, None) == (None, None)
        info = loader.prepare_step()
        assert digest(_update_fields(info, loader.pending)) == digest((asdict(info), asdict(loader.pending)))


def _read(loader):
    update = loader.prepare_step()
    assert update.gas == 2 and update.global_input_tokens == update.global_loss_tokens == 5
    batches = iter(loader)
    items = []
    for _ in range(update.gas):
        batch = next(batches)
        items.append((batch.input.tolist(), batch.labels.tolist(), batch.positions.tolist(), batch.padding_mask.tolist()))
    return update, items


def test_commit_votes_once_on_transition_and_live_ledger(cfg, monkeypatch):
    with closing(build(cfg)) as loader:
        start = loader.state_dict()
        _read(loader)
        votes = []
        agree = loader.group.agree

        def vote(check):
            votes.append(loader.index)
            return agree(check)

        monkeypatch.setattr(loader.group, "agree", vote)
        with pytest.raises(ValueError, match="invalid commit"):
            loader.commit(1)
        assert votes == [0] and loader.state_dict() == start
        loader.commit(0)
        assert votes == [0, 0] and loader.index == 1


@pytest.mark.parametrize("fault", ["inside_collate", "before_draw", "after_draw"])
def test_one_full_text_row_keeps_its_seal_across_collation_and_draw(tmp_path, monkeypatch, fault):
    source = stream(tmp_path, ["abcdef", "ghijkl"], pack_strategy="no_pack")
    with closing(build(config(source.config, steps=2))) as loader:
        start = loader.state_dict()
        if fault == "inside_collate":
            collate = loader.collate

            def substitute(rows):
                rows[0][0]["input"].numpy()[0] ^= 1
                return collate(rows)

            with monkeypatch.context() as patch:
                patch.setattr(loader, "collate", substitute)
                with pytest.raises(ValueError):
                    loader.prepare_step()
        else:
            info = loader.prepare_step()
            assert info.gas == 1 and info.global_input_tokens == info.global_loss_tokens == 5
            if fault == "before_draw":
                loader.batches[0].input.numpy()[0] ^= 1
                with pytest.raises(ValueError, match="prepared batch drift"):
                    next(iter(loader))
            else:
                batch = next(iter(loader))
                assert loader.matches_prepared_draw()
                batch.input.numpy()[0] ^= 1
                assert not loader.matches_prepared_draw()

        assert loader.state_dict() == start
        loader.load_state_dict(start)
        batch = next(iter(loader))
        assert batch.input.tolist() == list(map(ord, "abcde"))
        assert batch.labels.tolist() == list(map(ord, "bcdef"))
        loader.commit(0)
        assert loader.index == 1


@pytest.mark.parametrize("field", ["labels", "stream_ids", "mtp_target_mask"])
def test_live_tensor_alias_is_checked_at_delivery_and_before_recovery(cfg, field):
    def corrupt(batch):
        # A NumPy write aliases CPU storage without using a torch in-place
        # operation. It leaves shape, dtype and the loss denominator intact.
        tensor = batch.labels if field == "labels" else batch.model_kwargs["loss_kwargs"][field]
        tensor.numpy()[0] = int(tensor[0]) ^ 1

    with closing(build(cfg)) as loader:
        start = loader.state_dict()
        loader.prepare_step()
        batches = iter(loader)
        next(batches)
        assert not loader.matches_prepared_draw()
        corrupt(loader.batches[1])
        with pytest.raises(ValueError, match="prepared batch drift"):
            next(batches)
        assert loader.drawn == 1 and loader.state_dict() == start

        loader.load_state_dict(start)
        expected = _read(loader)
        assert loader.matches_prepared_draw()
        corrupt(loader.batches[0])
        assert not loader.matches_prepared_draw()
        assert loader.state_dict() == start
        loader.load_state_dict(start)
        assert _read(loader) == expected and loader.matches_prepared_draw()


@pytest.mark.parametrize("field", ["labels", "padding_mask", "per_stream", "segment_squares", "visual_patches"])
def test_commit_rechecks_live_counts_and_fields_outside_the_plan_digest(cfg, field):
    with closing(build(cfg)) as loader:
        start = loader.state_dict()
        update, items = _read(loader)
        if field == "labels":
            loader.batches[-1].labels[0] = -100
        elif field == "padding_mask":
            loader.batches[-1].padding_mask[0] = True
        elif field == "per_stream":
            # The dataclass is frozen but its stream map is mutable.
            update.per_stream["other"] = update.per_stream.pop("x")
        else:
            # Neither placement cost contributes to StepPlan.digest.
            row = loader.pending.rows[0]
            object.__setattr__(row, field, getattr(row, field) + 1)
        assert loader.pending.digest == update.plan_digest
        assert not loader.matches_prepared_draw()
        with pytest.raises(ValueError):
            loader.commit(0)
        assert loader.state_dict() == start and loader.index == 0
        loader.load_state_dict(start)
        recovered, actual = _read(loader)
        assert actual == items and recovered.row_hashes == update.row_hashes
        assert set(recovered.per_stream) == {"x"}
        loader.commit(0)
        assert loader.index == 1


def test_failed_engine_update_replays_the_draw_from_the_last_committed_cursor(cfg):
    from titaninfra.engine.grain import update

    with closing(build(cfg)) as loader:
        _read(loader)
        loader.commit(0)
        saved = loader.state_dict()
        trainer = NS(
            dataloader=loader,
            metrics_processor=NS(scalars_enabled=False),
            engine=NS(num_completed_steps=1, optim=NS(lr_schedulers=NS(get_metrics=lambda: {}))),
        )
        attempted = []

        def fail(trainer, batches, info, lr):
            assert trainer.gradient_accumulation_steps == info.gas == 2
            for _ in range(info.gas):
                batch = next(batches)
                attempted.append((batch.input.tolist(), batch.labels.tolist()))
            raise RuntimeError("injected optimizer failure")

        with pytest.raises(RuntimeError, match="injected optimizer"):
            update(trainer, fail, iter(loader))
        assert trainer.grain_failed and loader.matches_prepared_draw()
        assert loader.state_dict() == saved and loader.index == trainer.engine.num_completed_steps == 1
        with pytest.raises(RuntimeError, match="failed attempt"):
            update(trainer, fail, iter(loader))
        failed = loader.info

    with closing(build(cfg)) as restored:
        restored.load_state_dict(saved)
        replay, items = _read(restored)
        assert replay == failed and [item[:2] for item in items] == attempted
        restored.commit(replay.step)
        assert restored.index == 2


def test_publish_failure_after_ack_does_not_expose_the_private_cursor(cfg, monkeypatch):
    with closing(build(cfg)) as loader, closing(build(cfg)) as control:
        for current in (loader, control):
            _read(current)
            current.commit(0)
        saved = loader.state_dict()
        assert control.state_dict() == saved
        assert _read(loader) == _read(control)
        control.commit(1)
        leader = loader.group.leader

        def interrupt(publish):
            leader(publish)
            assert loader.planner.kernel.cursor.step == 2
            raise RuntimeError("injected publication failure")

        with monkeypatch.context() as patch:
            patch.setattr(loader.group, "leader", interrupt)
            with pytest.raises(RuntimeError, match="injected publication"):
                loader.commit(1)
        assert loader.poison and loader.index == 1 and loader.state_dict() == saved
        assert not loader.matches_prepared_draw()
        with pytest.raises(ValueError, match="restore required"):
            loader.prepare_step()

        loader.load_state_dict(saved)
        assert not loader.poison and loader.index == 1
        _read(loader)
        loader.commit(1)
        assert loader.state_dict() == control.state_dict()
        assert _read(loader) == _read(control)
