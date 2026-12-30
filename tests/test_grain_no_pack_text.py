"""Fixed-step no_pack truncates plain text only, before the causal shift."""

import json
from dataclasses import replace

import pytest

from tests.test_grain_loader import qwen
from tests.test_grain_plan import plan, stream
from titaninfra.config import StreamConfig
from titaninfra.data.grain_packing import Stream, digest
from titaninfra.data.grain_sources import IndexedSource


def _fixed(source, width=4, **options):
    return plan([source], width, width, mode="infinite", steps=4, budget_policy="cumulative", **options)


def test_one_row_per_admitted_record_through_restarts(tmp_path):
    source = stream(tmp_path, ["", "x", "abcdefghi", "yz", "12345"], pack_strategy="no_pack")
    planner = _fixed(source, window=1)
    # The sixth token of the long record must never begin a continuation row.
    for epoch, index, prefix in [(0, 2, "abcde"), (0, 3, "yz"), (0, 4, "12345"), (1, 2, "abcde")]:
        saved = json.loads(json.dumps(planner.snapshot()))
        update = planner.plan()
        restored = _fixed(source, snapshot=saved, window=3)
        assert restored.plan() == update and restored.refs == planner.refs
        (ref,) = planner.refs
        (span,) = ref.spans
        assert (span.occurrence.epoch, span.occurrence.index) == (epoch, index)
        assert (span.start, span.stop) == (0, len(prefix))
        n = len(prefix) - 1
        assert update.global_input_tokens == update.global_loss_tokens == n
        assert update.global_trajectories == 0
        batch, labels = source.materialize(ref, 4, pad_id=0)
        assert batch["input"].tolist() == list(map(ord, prefix[:-1])) + [0] * (4 - n)
        assert labels.tolist() == list(map(ord, prefix[1:])) + [-100] * (4 - n)
        assert batch["positions"].tolist() == list(range(n)) + [-1] * (4 - n)
        assert batch["padding_mask"].tolist() == [False] * n + [True] * (4 - n)
        planner.ack(update)
        restored.ack(restored.plan())
        assert restored.snapshot() == planner.snapshot()
    assert planner.plan() is None
    assert planner.audit["a"] == {"empty": 2, "too_short": 2}


def test_prefix_requires_full_source_identity_and_only_a_complete_cut(tmp_path):
    source = stream(tmp_path, ["abcdef"], pack_strategy="no_pack")
    planner = _fixed(source)
    planner.plan()
    (ref,) = planner.refs
    (span,) = ref.spans
    (raw,) = source.probe((span.occurrence,), 4)
    assert raw.length == 6
    with pytest.raises(ValueError, match="illegal span"):
        source.packed(ref._replace(spans=(span._replace(digest=raw.digest),)), 4)
    with pytest.raises(ValueError, match="illegal span"):
        source.packed(ref._replace(spans=(span._replace(stop=4),)), 4)
    for invalid in (raw._replace(labels=5), raw._replace(first=0), raw._replace(patches=1)):
        with pytest.raises(ValueError, match="unsafe no_pack"):
            source.admit_no_pack_text((invalid,), 4)

    class ChangedSuffix:
        def encode(self, text, *, add_bos, add_eos):
            return list(map(ord, text[:-1] + "!"))

    # Same source and retained prefix, but a different token in the discarded suffix.
    with pytest.raises(ValueError, match="native content drift"):
        replace(source, tokenizer=ChangedSuffix()).packed(ref, 4)


@pytest.mark.parametrize("text,error", [("x", "short"), ("abcdef", "oversized")])
def test_exact_no_pack_keeps_historical_key_and_admission(tmp_path, text, error):
    source = stream(tmp_path, ["abcde", text], pack_strategy="no_pack")
    opts = dict(steps=4, mode="infinite", window=1)
    exact = plan([source], 4, 4, **opts)
    assert exact.key == digest(("grain-v2", [(source.identity, 1.0)], 4, 4, "infinite", 0, False, 0, 4, {}))
    fixed = _fixed(source)
    assert exact.key != fixed.key
    assert exact.plan() == fixed.plan() and exact.refs == fixed.refs
    exact.ack(exact.plan())
    restarted = plan([source], 4, 4, snapshot=exact.snapshot(), **opts)
    with pytest.raises(ValueError, match=error):
        restarted.plan()
    with pytest.raises(ValueError, match="snapshot drift"):
        _fixed(source, snapshot=exact.snapshot())


def test_short_records_cannot_fill_a_repeating_batch(tmp_path):
    source = stream(tmp_path, ["x", ""], pack_strategy="no_pack")
    with pytest.raises(ValueError, match="no admissible rows"):
        _fixed(source).plan()


def test_fixed_no_pack_messages_still_reject_the_whole_long_conversation(tmp_path):
    path = tmp_path / "messages.jsonl"
    turn = [dict(role=role, blocks=[dict(type="text", text="hello world")]) for role in ("user", "assistant")]
    path.write_text("".join(json.dumps(dict(messages=messages)) + "\n" for messages in (turn * 10, turn)))
    cfg = StreamConfig(
        local=str(path), stream_id="chat", data_type="messages", tokenizer_name="qwen3", pack_strategy="no_pack"
    )
    source = Stream(cfg, IndexedSource.from_stream(cfg), qwen(), "assets")
    planner = _fixed(source, width=64)
    step = planner.plan()
    (ref,) = planner.refs
    assert ref.spans[0].occurrence.index == 1 and step.global_trajectories == 1
    _, labels = source.materialize(ref, 64, pad_id=0)
    assert 0 < step.global_loss_tokens == labels.ne(-100).sum().item() < step.global_input_tokens < 64
    planner.ack(step)
    assert planner.audit["chat"] == {"overlength": 1}
