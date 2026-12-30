"""A migrated preload cursor must keep its row sampler across Grain restarts."""

import json
from contextlib import closing
from dataclasses import replace

import pytest

from tests.test_grain_loader import Text, build, config
from tests.test_grain_plan import stream
from titaninfra.data.grain_packing import digest


@pytest.fixture
def rows(tmp_path):
    streams = [
        stream(tmp_path, [c * 6 for c in text], name=sid, pack_strategy="no_pack", proportion=weight).config
        for sid, weight, text in (("z", 0.75, "abcdefg"), ("a", 0.25, "hijklmno"))
    ]
    return config(
        streams[0],
        streams=streams,
        processors=[Text, Text],
        asset_files=[(__file__,)] * 2,
        stream_loss_ids=("z", "a"),
        mix_unit="row",
        seed=37,
        steps=3,
        global_batch_size=2,
    )


def _consume(loader, streams, letters):
    before = loader.state_dict()
    step = loader.prepare_step()
    assert step.gas == 2 and step.global_input_tokens == step.global_loss_tokens == 10
    batches = iter(loader)
    for sid, letter in zip(streams, letters, strict=True):
        batch = next(batches)
        assert batch.input.tolist() == batch.labels.tolist() == [ord(letter)] * 5
        ids = batch.model_kwargs["loss_kwargs"]["stream_ids"]
        assert ids.tolist() == [loader.cfg.stream_loss_ids.index(sid)] * 5
    assert loader.state_dict() == before
    loader.commit(step.step)
    return loader.state_dict()


def test_two_restores_keep_the_preload_draw_that_first_differs_on_row_six(rows):
    # Both versions select z, z, z, a, a. Only v2 then returns to z.
    replay = replace(rows, preload_v2=True)
    with closing(build(replay)) as first:
        assert first.preload_v2 is first.planner.preload_v2 is True
        one = _consume(first, "zz", "ab")
        data = json.loads(one["data_plan"])
        assert data["preload_v2"] is data["planner"]["preload_v2"] is True
        first.prepare_step()
        next(iter(first))
        assert first.state_dict() == one

    inherited = replace(replay, mix_unit=None, saved_mix_unit="row")
    with closing(build(inherited)) as second:
        second.load_state_dict(one)
        assert second.state_dict() == one and second.mix_unit == "row"
        two = _consume(second, "za", "ch")
        expected = _consume(second, "az", "id")
    with closing(build(replay)) as final:
        final.load_state_dict(two)
        assert final.state_dict() == two
        assert _consume(final, "az", "id") == expected
        assert final.prepare_step() is None

    with closing(build(rows)) as ordinary:
        old = _consume(ordinary, "zz", "ab")
        untagged = json.loads(old["data_plan"])
        assert "preload_v2" not in untagged and "preload_v2" not in untagged["planner"]
        assert untagged["planner"]["key"] != data["planner"]["key"]
        with pytest.raises(ValueError, match="preload_v2"):
            ordinary.load_state_dict(one)
        assert ordinary.state_dict() == old
    with closing(build(replace(rows, mix_unit=None))) as ordinary:
        assert ordinary.mix_unit == "input_tokens"
        ordinary.load_state_dict(old)
        assert ordinary.mix_unit == "row" and ordinary.state_dict() == old
        _consume(ordinary, "za", "ch")
        _consume(ordinary, "aa", "ij")
    with closing(build(replay)) as migrated:
        with pytest.raises(ValueError, match="preload_v2"):
            migrated.load_state_dict(old)


def _reseal(data):
    for part in (data["planner"], data):
        del part["checksum"]
        part["checksum"] = digest(part)
    return {"data_plan": json.dumps(data, sort_keys=True, separators=(",", ":")).encode()}


def test_resealed_sampler_drift_is_rejected_before_replacing_the_live_cursor(rows):
    with closing(build(replace(rows, preload_v2=True))) as loader:
        state = _consume(loader, "zz", "ab")
        for nested in (False, True):
            for value in (False, 1, None, "absent", "input_tokens"):
                data = json.loads(state["data_plan"])
                part = data["planner"] if nested else data
                if value == "absent":
                    del part["preload_v2"]
                elif value == "input_tokens":
                    part["mix_unit"] = value
                else:
                    part["preload_v2"] = value
                with pytest.raises(ValueError, match="preload_v2"):
                    loader.load_state_dict(_reseal(data))
                assert loader.state_dict() == state
        _consume(loader, "za", "ch")
    with closing(build(rows)) as ordinary:
        state = ordinary.state_dict()
        data = json.loads(state["data_plan"])
        data["preload_v2"] = data["planner"]["preload_v2"] = False
        with pytest.raises(ValueError, match="preload_v2"):
            ordinary.load_state_dict(_reseal(data))
        assert ordinary.state_dict() == state


def test_preload_v2_is_training_only_and_absent_from_ordinary_config(rows):
    replay = replace(rows, preload_v2=True)
    assert "preload_v2" not in rows.to_dict()
    assert replay.to_dict()["preload_v2"] is True
    validation = replay.for_validation(steps=-1)
    assert validation.to_dict() == rows.for_validation(steps=-1).to_dict()
    with closing(build(validation)) as loader:
        assert not loader.preload_v2
        assert next(iter(loader)).input.tolist() == [ord("a")] * 5
    for cfg in (
        replace(rows, preload_v2=1),
        replace(replay, weighted=True),
        replace(replay, mix_unit=None),
        replace(validation, preload_v2=True),
        replace(rows, prefix=replay),
        replace(replay, prefix=rows),
    ):
        with pytest.raises(ValueError, match="preload_v2"):
            build(cfg)
    with pytest.raises(ValueError, match="preload_v2"):
        build(replay, m=3)


def test_multiline_replay_keeps_draw_order_across_checkpoint(rows):
    replay = replace(rows, preload_v2=True)
    with closing(build(replay, m=2)) as before:
        step = before.prepare_step()
        assert step.gas == 1
        assert next(iter(before)).input.flatten().tolist() == list(b"aaaaabbbbb")
        before.commit(step.step)
        state = before.state_dict()
    with closing(build(replay, m=2)) as after:
        after.load_state_dict(state)
        for expected in (b"ccccchhhhh", b"iiiiiddddd"):
            step = after.prepare_step()
            batch = next(iter(after))
            assert step.gas == 1 and step.global_loss_tokens == 10
            assert batch.input.flatten().tolist() == batch.labels.flatten().tolist() == list(expected)
            after.commit(step.step)
        assert after.prepare_step() is None
