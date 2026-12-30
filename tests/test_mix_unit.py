"""Configuration identity and global token deficit selection, independent of a device mesh."""

import pytest

from tests.grain_train_support import recipe
from titaninfra.config import StreamConfig, TrainConfig
from titaninfra.config.data import (
    resolve_mix_unit,
    resolve_preload_streams,
    validate_mix_unit,
    validate_scheduling_combination,
)
from titaninfra.config.train import _RolloutTrainConfig
from titaninfra.data.stream_mix import select_stream


def test_omission_and_explicit_row_survive_config_edits_and_export():
    old = recipe(steps=4)
    assert old.mix_unit is None and "mix_unit" not in old.model_fields_set
    assert "mix_unit" not in old.model_dump()
    assert TrainConfig.from_manifest(old.model_dump()).mix_unit is None
    explicit = recipe(steps=4, mix_unit="row")
    changed = old.model_copy(update={"mix_unit": "input_tokens"})
    assert changed.model_dump()["mix_unit"] == "input_tokens"
    assert TrainConfig.from_manifest(changed.model_dump()).mix_unit == "input_tokens"
    changed.mix_unit = "row"
    for current in (explicit, changed):
        assert current.model_fields_set == old.model_fields_set | {"mix_unit"}
        assert current.model_dump(exclude_unset=True) == old.model_dump(exclude_unset=True) | {"mix_unit": "row"}
        assert TrainConfig.from_manifest(current.model_dump()).mix_unit == "row"
        assert TrainConfig.model_validate_json(current.model_dump_json()).mix_unit == "row"
    with pytest.raises(ValueError, match="mix_unit"):
        old.mix_unit = "tokens"
    assert old.mix_unit is None
    rollout = old.model_dump(exclude_unset=True)
    del rollout["data_loading"]
    with pytest.raises(ValueError, match="mix_unit"):
        _RolloutTrainConfig(**rollout, mix_unit="input_tokens")


def test_loss_token_mixing_cannot_be_requested_even_when_saved():
    field = TrainConfig.model_json_schema()["properties"]["mix_unit"]
    assert [entry["enum"] for entry in field["anyOf"] if "enum" in entry] == [["row", "input_tokens"]]
    train = recipe(steps=4)
    bad = {"mix_unit": "loss_tokens"}
    error = "mix_unit=.*loss_tokens.*Omit mix_unit.*row"
    with pytest.raises(ValueError, match=error):
        recipe(steps=4, **bad)
    with pytest.raises(ValueError, match=error):
        train.model_copy(update=bad)
    with pytest.raises(ValueError, match=error):
        train.mix_unit = "loss_tokens"
    assert train.mix_unit is None and "mix_unit" not in train.model_fields_set
    with pytest.raises(ValueError, match=error):
        TrainConfig.model_validate(train.model_dump() | bad)
    with pytest.raises(ValueError, match=error):
        validate_mix_unit([], "loss_tokens")
    for saved in (None, "row", "input_tokens", "loss_tokens"):
        with pytest.raises(ValueError, match=error):
            resolve_mix_unit([], "loss_tokens", saved=saved)


@pytest.mark.parametrize("loader", ["streaming", "full_preload"])
def test_verified_loss_manifest_requires_matching_cursor_across_edits(loader):
    original = recipe(steps=4, data_loading=loader)
    saved = original.model_dump() | {"mix_unit": "loss_tokens"}
    train = TrainConfig.from_manifest(saved)
    assert saved["mix_unit"] == "loss_tokens"
    assert "requires_loss_token_cursor" not in TrainConfig.model_json_schema()["properties"]
    assert not original.requires_loss_token_cursor
    for candidate in (
        train,
        train.model_copy(),
        train.model_copy(deep=True),
        train.model_copy(update={"steps": 5}),
        train.model_copy(update={"mix_unit": None}, deep=True),
    ):
        assert candidate.mix_unit is None and candidate.requires_loss_token_cursor
        assert "mix_unit" not in candidate.model_dump()
        assert "requires_loss_token_cursor" not in candidate.model_dump_json()
        assert not TrainConfig.model_validate(candidate.model_dump()).requires_loss_token_cursor
    train.steps = 6
    assert train.steps == 6 and train.requires_loss_token_cursor
    for unit in ("input_tokens", "row"):
        with pytest.raises(ValueError, match="mix_unit.*fresh cursor"):
            train.model_copy(update={"mix_unit": unit})
        with pytest.raises(ValueError, match="mix_unit.*fresh cursor"):
            train.mix_unit = unit
    assert train.mix_unit is None and train.requires_loss_token_cursor
    with pytest.raises((AttributeError, ValueError)):
        train.requires_loss_token_cursor = False
    with pytest.raises(ValueError, match="requires_loss_token_cursor"):
        original.model_copy(update={"requires_loss_token_cursor": True})
    without_loader = {k: v for k, v in saved.items() if k != "data_loading"}
    with pytest.raises(ValueError, match="mix_unit=.*loss_tokens"):
        _RolloutTrainConfig.from_manifest(without_loader)


def test_only_cursor_inheritance_preserves_the_old_grain_cost(tmp_path):
    from tests.test_grain_plan import plan, stream

    inputs = [stream(tmp_path, ["abc"] * 8, sid, proportion=0.5) for sid in ("first", "second")]
    with pytest.raises(ValueError, match="Omit mix_unit"):
        plan(inputs, 2, 4, steps=3, mix_unit="loss_tokens")
    old = plan(inputs, 2, 4, steps=3, saved_mix_unit="loss_tokens")
    old.ack(old.advance())
    saved = old.snapshot()
    assert saved["mix_unit"] == "loss_tokens"
    for field in ("mix_unit", "saved_mix_unit"):
        with pytest.raises(ValueError, match="mix_unit.*fresh cursor"):
            plan(inputs, 2, 4, steps=3, snapshot=saved, **{field: "input_tokens"})
    restored = plan(inputs, 2, 4, steps=3, snapshot=saved)
    assert restored.snapshot() == saved
    expected, actual = old.advance(), restored.advance()
    assert actual == expected
    old.ack(expected)
    restored.ack(actual)
    assert restored.snapshot() == old.snapshot()
    assert restored.snapshot()["mix_unit"] == "loss_tokens"


@pytest.mark.parametrize("quota", [{}, {"repeat": 1}, {"choose": 1}, {"proportion": 0.5}])
def test_fresh_and_recovered_default(quota):
    streams = [StreamConfig(local=s, tokenizer_name="qwen3", **quota) for s in ("left", "right")]
    assert resolve_mix_unit(streams[:1], None) == "row"
    assert resolve_mix_unit(streams, None) == ("input_tokens" if "proportion" in quota else "row")
    assert resolve_mix_unit(streams, "row") == "row"
    assert resolve_mix_unit(streams, None, saved="row") == "row"
    if "proportion" in quota:
        for saved in ("row", "input_tokens", "loss_tokens"):
            assert resolve_mix_unit(streams, None, saved=saved) == saved
            if saved != "loss_tokens":
                assert resolve_mix_unit(streams, saved, saved=saved) == saved
            for requested in {"row", "input_tokens"} - {saved}:
                with pytest.raises(ValueError, match="mix_unit.*fresh cursor"):
                    validate_scheduling_combination(streams, recipe(steps=4, mix_unit=requested), saved_mix_unit=saved)


def test_legacy_preload_rows_can_reuse_a_basename_before_cursor_is_opened():
    streams = [StreamConfig(local=f"{name}/train", proportion=0.5) for name in ("left", "right")]
    train = recipe(steps=4, data_loading="full_preload")
    validate_scheduling_combination(streams, train)
    validate_scheduling_combination(streams, train, saved_mix_unit="row")
    assert resolve_mix_unit(streams, train.mix_unit, saved="row") == "row"
    with pytest.raises(ValueError, match="distinct"):
        resolve_mix_unit(streams, train.mix_unit)
    explicit = train.model_copy(update={"mix_unit": "input_tokens"})
    validate_scheduling_combination(streams, explicit)
    effective = resolve_preload_streams(streams)
    assert [s.stream_id for s in effective] == ["stream_0_train", "stream_1_train"]
    assert resolve_mix_unit(effective, None) == resolve_mix_unit(effective, explicit.mix_unit) == "input_tokens"
    assert all(s.stream_id is None for s in streams)
    collision = [streams[0], streams[1].model_copy(update={"stream_id": "stream_0_train"})]
    with pytest.raises(ValueError, match="distinct"):
        validate_scheduling_combination(collision, train.model_copy(update={"mix_unit": "row"}))


@pytest.mark.parametrize("loader", ["streaming", "full_preload"])
def test_training_requires_unambiguous_explicit_proportions(loader):
    train = recipe(steps=4, mix_unit="input_tokens", data_loading=loader)
    stream = StreamConfig(local="train", tokenizer_name="qwen3")
    for other in (stream, stream.model_copy(update={"choose": 2}), stream.model_copy(update={"repeat": 1})):
        with pytest.raises(ValueError, match="explicit proportion"):
            validate_scheduling_combination([other], train)
    pos = stream.model_copy(update={"proportion": 0.8})
    zero = stream.model_copy(update={"proportion": 0, "local": "test/train"})
    with pytest.raises(ValueError, match="positive proportion"):
        validate_scheduling_combination([zero], train)
    if loader == "full_preload":
        validate_scheduling_combination([pos, zero], train)
    else:
        with pytest.raises(ValueError, match="distinct"):
            validate_scheduling_combination([pos, zero], train)
    with pytest.raises(ValueError, match="distinct"):
        validate_scheduling_combination([s.model_copy(update={"stream_id": "train"}) for s in (pos, zero)], train)
    validate_scheduling_combination([pos, zero.model_copy(update={"stream_id": "held"})], train)


@pytest.mark.parametrize("cost", [(4096, 1024), (128, 512)])
def test_cost_feedback_and_exhaustion_rebase(cost):
    counts = [0, 0, 0]
    for _ in range(100):
        selected = select_stream([0.5, 0.5, 0], counts)
        counts[selected] += cost[selected]
        assert abs(counts[0] - sum(counts) / 2) <= max(cost)
    assert counts[0] == counts[1] and counts[2] == 0
    # Exhausted stream 0 must not inflate the target of stream 1.
    assert select_stream([0, 0.6, 0.2], [10000, 30, 1]) == 2
    assert select_stream([0, 0.1, 0.9], [10000, 0, 0]) == 1


@pytest.mark.parametrize("weights,counts", [([0], [0]), ([1], []), ([1], [-1]), ([float("nan")], [0])])
def test_invalid_selector_state(weights, counts):
    with pytest.raises(ValueError):
        select_stream(weights, counts)


def test_cumulative_rollback_does_not_publish_speculative_exhaustion(tmp_path, caplog):
    import json
    from pathlib import Path

    from titaninfra.data.grain_documents import Occurrence
    from titaninfra.data.grain_packing import Stream
    from titaninfra.data.grain_plan import Planner
    from titaninfra.data.grain_sources import IndexedSource
    from titaninfra.engine.grain import Processor

    tok = Processor(str(Path(__file__).parent / "fixtures/tokenizers/qwen3"), True)()
    row = {"messages": [{"role": "user", "content": "ask"}, {"role": "assistant", "content": "answer"}]}
    streams = []
    for sid, size, weight in (("z", 1, 0.75), ("a", 5, 0.25)):
        path = tmp_path / f"{sid}.jsonl"
        path.write_text((json.dumps(row) + "\n") * size)
        cfg = StreamConfig(
            local=str(path),
            stream_id=sid,
            family="qwen3",
            data_type="messages",
            proportion=weight,
            pack_strategy="full_sample",
        )
        streams.append(Stream(cfg, IndexedSource.from_stream(cfg), tok, "assets"))

    (probe,) = streams[0].probe((Occurrence(streams[0].source.digest, "z", 0, 0, 0),), 256)
    width = probe.length - 1
    assert width > 4
    options = dict(
        seq_len=width,
        target=2 * width + 1,
        steps=2,
        budget_policy="cumulative",
        shuffle=False,
        lookahead=1,
    )
    planner = Planner(streams, **options)
    assert planner.mix_unit == "input_tokens"
    initial = planner.snapshot()
    # The third candidate must discover EOF on z. The closest prefix
    # instead ends after two rows and must leave that discovery uncommitted.
    first = planner.advance()
    assert planner.snapshot() == initial and [r.stream_id for r in first.rows] == ["z", "a"]
    planner.ack(first)
    assert not planner.exhaustions and "Grain stream exhausted" not in caplog.text
    saved = json.loads(json.dumps(planner.snapshot(), sort_keys=True))
    assert saved["mix_unit"] == "input_tokens"
    restored = Planner(streams, snapshot=saved, **options)
    restored.advance(restoring=True)
    second = planner.advance()
    replay = restored.advance()
    assert second == replay and planner.refs == restored.refs
    assert [r.stream_id for r in second.rows] == ["a", "a"]
    assert not planner.exhaustions
    planner.ack(second)
    assert planner.exhaustions == (dict(stream_id="z", epoch=0, draw=3, mix_unit="input_tokens", deficit=width / 2),)
    assert "Grain stream exhausted" in caplog.text


def test_record_selection_source_identity_and_ceiling():
    from titaninfra.data.record_quota import select_records, verify_disjoint

    cfg = StreamConfig(local="source", repeat=2.25)
    params = dict(size=4, seed=123, shuffle=False, snapshot="pinned", admitted={3: "c", 1: "a", 2: "b"})
    selected = select_records(cfg, **params)
    # The first epoch retains the missing row's original ordinal. Later
    # passes number only admitted records. A fractional pass rounds up once.
    assert [(o.epoch, o.ordinal, o.index) for o in selected] == [
        (0, 1, 1),
        (0, 2, 2),
        (0, 3, 3),
        (1, 0, 1),
        (1, 1, 2),
        (1, 2, 3),
        (2, 0, 1),
    ]
    verify_disjoint([selected])
    with pytest.raises(ValueError, match="duplicate physical"):
        verify_disjoint([selected, select_records(cfg, **params, sid="elsewhere")])
    with pytest.raises(ValueError, match="duplicate business ID"):
        select_records(cfg, **params, business_ids={0: "c", **params["admitted"]})
    with pytest.raises(ValueError, match="invalid source identity"):
        select_records(cfg, **(params | {"size": 3}))
    # Binary float arithmetic can put the product just above an integer.
    exact = select_records(
        StreamConfig(local="source", repeat=1.1), **(params | {"size": 100, "admitted": dict.fromkeys(range(100))})
    )
    assert len(exact) == 110


@pytest.mark.parametrize("window", [1, 3])
def test_shuffled_repeat_order_survives_grain_window_and_restore(tmp_path, window):
    from tests.test_grain_plan import plan, stream
    from titaninfra.data.record_quota import select_records

    source = stream(tmp_path, ["abc", "", "def", "ghi"], repeat=3.25, pack_strategy="no_pack")
    expected = select_records(
        source.config, size=4, seed=39, shuffle=True, snapshot=source.source.digest, admitted={0: 0, 2: 2, 3: 3}
    )
    p = plan([source], 2, 2, window=window, seed=39, shuffle=True)
    assert tuple(d.occurrence for d in p.selection[source.sid]) == expected
    for _ in range(4):
        p.ack(p.advance())
    restored = plan([source], 2, 2, window=4 - window, seed=39, shuffle=True, snapshot=p.snapshot())
    assert p.advance() == restored.advance()
    assert restored.refs[0].spans[0].occurrence == expected[4]
