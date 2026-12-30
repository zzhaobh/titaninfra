"""Independent stream passes on the native Grain planner, including historical draws."""

import json
from collections import Counter
from pathlib import Path

import pytest

from tests.test_grain_plan import plan, stream
from tests.test_stream_loss_weighted import _ROOT, _example
from titaninfra.config.data import PackStrategy
from titaninfra.data.grain_packing import Stream
from titaninfra.data.grain_sources import IndexedSource
from titaninfra.engine.grain import Processor


def test_three_stream_budget_carries_shifted_inputs_through_local_eof(tmp_path):
    tokenizer = Processor(str(_ROOT), True)()
    sources, expected = [], {}
    shares = {"z": 0.5, "b": 0.25, "a": 0.25}
    for sid, copies, extra in (("z", 1, 0), ("b", 2, 3), ("a", 5, 6)):
        cfg, wire = _example(tmp_path, tokenizer, name=sid, answer="done" + " x" * extra, scale=0.0)
        cfg = cfg.model_copy(update={"pack_strategy": PackStrategy.FULL_SAMPLE, "proportion": shares[sid]})
        path = Path(cfg.local)
        record = json.loads(path.read_text())
        path.write_text("".join(json.dumps(dict(record, id=f"{sid}-{i}")) + "\n" for i in range(copies)))
        sources.append(Stream(cfg, IndexedSource.from_stream(cfg), tokenizer, "assets"))
        expected[sid] = wire

    # Each shifted conversation occupies more than half a row. The spare
    # capacity and masked prompts must never enter the token deficit ledger.
    width = max(len(x) for x, _, _ in expected.values())
    assert min(len(x) for x, _, _ in expected.values()) > width / 2
    options = dict(mode="infinite", steps=14, budget_policy="cumulative", group_layout=(2, 1, 1))
    planner = plan(sources, width, 2 * width, **options)
    counts, tokens, labels = Counter(), Counter(dict.fromkeys(shares, 0)), Counter()
    for step in range(options["steps"]):
        update = planner.advance()
        assert update.step == step and len(update.rows) % 2 == 0
        if step in (1, 12):
            # Lose an uncommitted update, including any speculative EOF probes.
            saved = json.loads(json.dumps(planner.snapshot(), sort_keys=True))
            cold = plan(sources, width, 2 * width, snapshot=saved, lookahead=1, window=1, **options)
            cold.advance(restoring=True)
            replay = cold.advance()
            assert replay == update and cold.refs == planner.refs
            planner = cold
            update = replay
        for ref in planner.refs:
            sid = ref.row.stream_id
            # Check the winner against each peer using the original proportions
            # and wire lengths, independent of the planner's costs and weights.
            total = tokens.total()
            debt = {name: share * total - tokens[name] for name, share in shares.items()}
            assert sid == max(debt, key=debt.get)
            (span,) = ref.spans
            source = planner.streams[sid]
            epoch, index = divmod(counts[sid], len(source.source))
            assert (span.occurrence.epoch, span.occurrence.index) == (epoch, index)
            x, y, _ = expected[sid]
            batch, targets = source.materialize(ref, width, pad_id=0)
            assert batch["input"][~batch["padding_mask"]].tolist() == x
            assert targets.tolist() == y + [-100] * (width - len(y))
            counts[sid] += 1
            tokens[sid] += len(x)
            labels[sid] += sum(t != -100 for t in y)
        planner.ack(update)
        assert planner.state["consumed"] == dict(tokens)
        for sid, share in shares.items():
            assert planner.trained[sid] == (tokens[sid], labels[sid], counts[sid])
            assert abs(tokens[sid] - share * tokens.total()) <= 2 * width
    assert planner.advance() is None
    assert all(counts[s.sid] > len(s.source) for s in sources)
    assert counts["z"] > counts["b"] >= counts["a"]


def test_row_draws_keep_their_seed_and_retry_the_same_stream_after_failed_rollover(tmp_path):
    sources = [stream(tmp_path, ["abc"], sid, proportion=0.5, pack_strategy="no_pack") for sid in ("z", "a")]
    failed = False

    def read(source, occurrences, width):
        nonlocal failed
        if not failed and occurrences[0].epoch == 1:
            failed = True
            raise OSError("interrupted next pass")
        return source.probe(occurrences, width)

    p = plan(sources, 2, 8, steps=3, mode="infinite", mix_unit="row", reader=read)
    before = p.snapshot()
    with pytest.raises(OSError, match="interrupted next pass"):
        p.advance()
    assert p.snapshot() == before
    order = []
    while step := p.advance():
        order.extend(row.stream_id for row in step.rows)
        p.ack(step)
    # Same seed-zero draws as plentiful sources, even when every reuse crosses EOF.
    assert "".join(order) == "azzazzaazzaa"
