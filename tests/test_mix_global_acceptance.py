"""Replay a committed cross-format update after a one-fragment source runs out."""

import json
from collections import Counter

from tests.test_mix_sources import _source
from tests.test_mix_token_costs import _mask_targets
from titaninfra.data.elastic_plan import place_rows
from titaninfra.data.grain_plan import Planner


def test_sparse_targets_and_draw_after_rare_exhaustion(tmp_path, monkeypatch):
    # Use binary fractions to bring exhaustion into a small first update.
    # The rare row costs two units of 128. Its next selection fails after
    # 9 common and 7 medium rows, leaving 4:3 allocation on the survivors.
    cases = [
        _source(tmp_path, "common", 40, 128, 3, 4 / 8),
        _source(tmp_path, "medium", 30, 128, 2, 3 / 8),
        _source(tmp_path, "rare", 1, 256, 1, 1 / 8),
    ]
    streams = [s for s, _ in cases]
    raw = {s.sid: rows for s, rows in cases}
    targets = {"c": 16, "m": 32, "r": 64}
    _mask_targets(monkeypatch, weighted=False).update(targets)
    options = dict(seq_len=256, target=24 * 128, steps=2, seed=97, shuffle=True)
    planner = Planner(streams, **options)
    seen = set()
    ordinal = Counter()
    for index, order in enumerate(("cmrcmcmccmcmcmccmcmcmcc", "mcmcmccmcmcmccmcmcmccmcm")):
        step = planner.advance()
        refs = planner.refs
        assert "".join(ref.row.stream_id[0] for ref in refs) == order
        assert step.global_input_tokens == 3072
        assert step.global_loss_tokens == sum(targets[key] for key in order)
        for ref in refs:
            sid = ref.row.stream_id
            (span,) = ref.spans
            occurrence = span.occurrence
            assert (occurrence.epoch, occurrence.ordinal) == (0, ordinal[sid])
            ordinal[sid] += 1
            original = raw[sid][occurrence.index]
            assert original["id"] not in seen
            seen.add(original["id"])
            tokens = list(map(ord, original["text"]))
            width, count = len(tokens) - 1, targets[sid[0]]
            assert (span.start, span.stop) == (0, width + 1)
            inputs, labels = planner.streams[sid].materialize(ref, 256, pad_id=0)
            assert inputs["input"].tolist() == tokens[:-1] + [0] * (256 - width)
            assert labels.tolist() == [-100] * (width - count) + tokens[-count:] + [-100] * (256 - width)
            assert (ref.row.input_tokens, ref.row.loss_tokens) == (width, count)
        planner.ack(step)
        if index == 0:
            assert [e["stream_id"] for e in planner.exhaustions] == ["rare"]
            saved = json.dumps(planner.snapshot(), sort_keys=True)

    assert ordinal == {"common": 26, "medium": 20, "rare": 1}
    for dp in (1, 2, 8, 64):
        resumed = Planner(streams, snapshot=json.loads(saved), **options)
        replay = resumed.advance()
        assert replay == step and resumed.refs == refs
        slots = [i for waves in place_rows(replay, dp=dp) for (i,) in waves]
        assert sorted(i for i in slots if i is not None) == list(range(24))
        assert slots.count(None) == (40 if dp == 64 else 0)
        resumed.ack(replay)
        assert resumed.snapshot() == planner.snapshot()
        assert resumed.advance() is None
