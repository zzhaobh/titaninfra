"""The v2 row RNG belongs to a pinned migration, never to a fresh Grain run."""

import json
import random
from copy import deepcopy

import pytest

from tests.test_grain_plan import plan, stream
from titaninfra.data.grain_packing import digest
from titaninfra.data.grain_plan import ProbeLimit
from titaninfra.data.grain_sources import MAX_WINDOW


def _sources(root, count=6, weights=(0.75, 0.25), *, text="abc", packing="no_pack"):
    return [
        stream(root, [text] * count, sid, proportion=weight, pack_strategy=packing)
        for sid, weight in zip("za", weights, strict=True)
    ]


def _saved(planner):
    return json.loads(json.dumps(planner.snapshot(), sort_keys=True))


def _seal(data):
    data["checksum"] = digest({k: v for k, v in data.items() if k != "checksum"})
    return data


@pytest.mark.parametrize("seed", [37, 9176])
@pytest.mark.parametrize("lengths", [(6, 6), (1, 2), (3, 4)])
@pytest.mark.parametrize("shuffle", [False, True])
def test_legacy_draw_retries_and_two_restores_follow_the_continuous_global_rng(tmp_path, seed, lengths, shuffle):
    streams = [
        stream(tmp_path, ["abc"] * n, sid, proportion=w, pack_strategy="no_pack")
        for sid, n, w in zip("za", lengths, (0.75, 0.25), strict=True)
    ]
    oracle = random.Random(seed)
    expected = oracle.choices("za", weights=(0.75, 0.25), k=6)
    if seed == 37:
        assert "".join(expected) == "zzzaaz"
    positions = dict.fromkeys("za", 0)
    options = dict(steps=3, seed=seed, preload_v2=True, lookahead=1, shuffle=shuffle)
    replay = plan(streams, 2, 4, mix_unit="row", **options)
    if shuffle:
        initial = _saved(replay)
        replay.validate_preload_shuffle()
        assert _saved(replay) == initial
    for number in range(3):
        before = _saved(replay)
        assert replay.preload_v2 and before["preload_v2"] is True
        assert replay.mix_unit == "row" and "mix_unit" not in before
        # A one-record lookahead cannot satisfy a two-record update. Neither
        # the failed probe nor inspecting a pending step can consume RNG state.
        with pytest.raises(ProbeLimit):
            replay.plan()
        assert _saved(replay) == before
        step = replay.advance()
        assert replay.plan() is step and _saved(replay) == before
        assert [row.stream_id for row in step.rows] == expected[2 * number : 2 * number + 2]
        for ref in replay.refs:
            sid = ref.row.stream_id
            (span,) = ref.spans
            epoch, ordinal = divmod(positions[sid], len(replay.streams[sid].source))
            assert span.occurrence.epoch == epoch
            assert span.occurrence.ordinal == ordinal
            stream_index = "za".index(sid)
            order = list(range(lengths[stream_index]))
            if shuffle:
                random.Random(seed + 10007 * epoch + 131 * stream_index).shuffle(order)
            assert span.occurrence.index == order[ordinal]
            positions[sid] += 1
        replay.ack(step)
        saved = _saved(replay)
        assert saved["state"]["draw"] == 2 * (number + 1)
        assert saved["state"]["epoch"] == 0
        assert saved["state"]["positions"] == {sid: [n, 0] for sid, n in positions.items()}
        assert {sid: o["trained"] for sid, o in replay.occurrences.items()} == positions
        if number < 2:
            replay = plan(streams, 2, 4, snapshot=saved, **options)
            replay.advance(restoring=True)
            assert _saved(replay) == saved
            assert replay.row_history[-1] == (number + 1, positions)
    assert replay.advance() is None
    assert saved["state"]["rng"] == json.loads(json.dumps(oracle.getstate()))


def test_wrapped_position_cannot_be_replaced_with_a_pool_local_offset(tmp_path):
    streams = _sources(tmp_path, count=1)
    p = plan(streams, 2, 4, steps=3, seed=37, mix_unit="row", preload_v2=True)
    for _ in range(2):
        p.ack(p.advance())
    data = _saved(p)
    anchor = data["anchor"]
    previous = anchor["previous"]
    assert previous["state"]["positions"]["z"] == [2, 0]
    previous["state"]["positions"]["z"] = [0, 0]
    anchor["binding"] = digest((previous, anchor["step_digest"]))
    with pytest.raises(ValueError, match="stream position drift"):
        plan(streams, 2, 4, steps=3, seed=37, preload_v2=True, snapshot=_seal(data))


def test_row_order_marker_and_key_cannot_be_swapped_at_an_identical_prefix(tmp_path):
    streams = _sources(tmp_path)
    old = plan(streams, 2, 4, steps=3, seed=37, saved_mix_unit="row", preload_v2=True)
    native = plan(streams, 2, 4, steps=3, seed=37, mix_unit="row")
    identities = [(s.identity, s.config.proportion) for s in streams]
    assert native.key == digest(("grain-v2", identities, 2, 4, "strict", 37, False, 0, 3, {}))
    assert old.key != native.key and not native.preload_v2
    for _ in range(2):
        left, right = old.advance(), native.advance()
        assert left == right and old.refs == native.refs
        old.ack(left)
        native.ack(right)
    saved, ordinary = _saved(old), _saved(native)
    assert "preload_v2" not in ordinary and "rng" not in ordinary["state"]
    assert "".join(r.stream_id for r in old.advance().rows) == "az"
    assert "".join(r.stream_id for r in native.advance().rows) == "aa"
    for cursor, requested in ((saved, False), (ordinary, True)):
        with pytest.raises(ValueError, match="preload_v2"):
            plan(streams, 2, 4, steps=3, seed=37, snapshot=cursor, preload_v2=requested)
    for marker in (False, None, 1, "true"):
        with pytest.raises(ValueError, match="preload_v2"):
            plan(streams, 2, 4, steps=3, seed=37, snapshot=_seal(dict(saved, preload_v2=marker)), preload_v2=True)
    with pytest.raises(ValueError, match="snapshot drift"):
        plan(streams, 2, 4, steps=3, seed=37, snapshot=_seal(dict(ordinary, preload_v2=True)), preload_v2=True)
    with pytest.raises(ValueError, match="snapshot drift"):
        plan(streams, 2, 4, steps=3, seed=9176, snapshot=saved, preload_v2=True)
    with pytest.raises(ValueError, match="snapshot drift"):
        plan(streams, 2, 4, steps=3, seed=37, snapshot=saved, preload_v2=True, shuffle=True)
    with pytest.raises(ValueError, match="snapshot drift"):
        plan(streams[::-1], 2, 4, steps=3, seed=37, snapshot=saved, preload_v2=True)
    with pytest.raises(ValueError, match="mix_unit"):
        plan(streams, 2, 4, steps=3, seed=37, snapshot=saved, preload_v2=True, mix_unit="input_tokens")


def test_resealed_rng_and_anchor_drift_cannot_silently_reset_draws(tmp_path):
    streams = _sources(tmp_path)
    p = plan(streams, 2, 4, steps=3, mix_unit="row", preload_v2=True)
    for _ in range(2):
        p.ack(p.advance())
    saved = _saved(p)
    for field, value in (("draw", 0), ("rng", [3, [1], None]), ("positions", {"z": [0, 0], "a": [0, 0]})):
        data = deepcopy(saved)
        anchor = data["anchor"]
        anchor["previous"]["state"][field] = value
        anchor["binding"] = digest((anchor["previous"], anchor["step_digest"]))
        with pytest.raises(ValueError, match="drift"):
            plan(streams, 2, 4, steps=3, preload_v2=True, snapshot=_seal(data))
    saved["state"]["rng"] = saved["anchor"]["previous"]["state"]["rng"]
    with pytest.raises(ValueError, match="transition drift"):
        plan(streams, 2, 4, steps=3, preload_v2=True, snapshot=_seal(saved))


@pytest.mark.parametrize(
    "change",
    [
        dict(mix_unit=None),
        dict(mix_unit="input_tokens"),
        dict(mode="infinite"),
        dict(budget_policy="cumulative"),
        dict(shuffle=1),
        dict(causal_rows=True),
        dict(calibration=1),
        dict(steps=None),
        dict(preload_v2=1),
    ],
)
def test_legacy_requires_an_explicit_row_horizon(tmp_path, change):
    streams = _sources(tmp_path)
    options = dict(preload_v2=True, steps=3, mix_unit="row") | change
    with pytest.raises(ValueError, match="preload_v2"):
        plan(streams, 2, 4, **options)


def test_only_historical_shuffle_needs_a_bounded_permutation(tmp_path):
    streams = _sources(tmp_path, count=MAX_WINDOW // 2 + 1)
    with pytest.raises(ValueError, match="source records in total"):
        plan(streams, 2, 4, steps=3, mix_unit="row", preload_v2=True, shuffle=True)
    for shuffle, legacy in ((True, False), (False, True)):
        p = plan(streams, 2, 4, steps=3, mix_unit="row", shuffle=shuffle, preload_v2=legacy)
        assert len(p.advance().rows) == 2
        with pytest.raises(ValueError, match="historical"):
            p.validate_preload_shuffle()


@pytest.mark.parametrize("bad", ["", "ab", "abcd"])
def test_shuffle_rejects_unobserved_filtered_short_or_truncated_rows(tmp_path, bad):
    streams = _sources(tmp_path, count=3)
    streams[1] = stream(tmp_path, ["abc", bad, "abc"], "a", proportion=0.25, pack_strategy="no_pack")
    p = plan(streams, 2, 4, seed=37, steps=1, mix_unit="row", preload_v2=True, shuffle=True)
    assert [r.stream_id for r in p.advance().rows] == ["z", "z"]
    before = _saved(p)
    with pytest.raises(ValueError, match="unfiltered full-width"):
        p.validate_preload_shuffle()
    assert _saved(p) == before


def test_legacy_rejects_other_stream_roles_and_incomplete_rows(tmp_path):
    for weights in ((None, None), (1.0, 0.0)):
        streams = _sources(tmp_path, weights=weights)
        with pytest.raises(ValueError, match="preload_v2"):
            plan(streams, 2, 4, steps=3, mix_unit="row", preload_v2=True)
    streams = _sources(tmp_path, packing="hard_truncate")
    with pytest.raises(ValueError, match="preload_v2"):
        plan(streams, 2, 4, steps=3, mix_unit="row", preload_v2=True)
    streams = [stream(tmp_path, ["abc"] * 6, sid, choose=3, pack_strategy="no_pack") for sid in "za"]
    with pytest.raises(ValueError, match="preload_v2"):
        plan(streams, 2, 4, mix_unit="row", preload_v2=True)
    for text in ("", "ab", "abcd"):
        streams = _sources(tmp_path, text=text)
        p = plan(streams, 2, 4, steps=3, mix_unit="row", preload_v2=True)
        initial = _saved(p)
        with pytest.raises(ValueError, match="preload_v2"):
            p.advance()
        assert _saved(p) == initial


def test_large_updates_keep_one_rng_boundary_and_use_normalized_proportions(tmp_path):
    streams = _sources(tmp_path, count=96, weights=(0.3, 0.15))
    replay = plan(streams, 2, 64, steps=3, seed=9176, mix_unit="row", preload_v2=True, lookahead=8)
    rng = random.Random(9176)
    weights = [s.config.proportion for s in streams]
    normalized = [w / sum(weights) for w in weights]
    for step in range(3):
        expected = [i for _ in range(8) for i in rng.choices("za", weights=normalized, k=4)]
        pending = replay.advance()
        assert [row.stream_id for row in pending.rows] == expected
        replay.ack(pending)
        cursor = _saved(replay)
        assert cursor["state"]["rng"] == json.loads(json.dumps(rng.getstate()))
        assert cursor["state"]["draw"] == (step + 1) * 32
        assert set(cursor["state"]) == {"epoch", "audit", "positions", "weights", "draw", "rng"}
