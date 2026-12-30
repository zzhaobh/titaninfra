"""Ordered, whole-message updates in a finite cumulative Grain plan."""

import json
from dataclasses import replace

import pytest

from titaninfra.config import PackStrategy, ResolutionPolicy, StreamConfig
from titaninfra.data.elastic_plan import Crossing, FiniteTail
from titaninfra.data.grain_packing import Probe, Stream, digest
from titaninfra.data.grain_plan import Planner
from titaninfra.data.grain_sources import IndexedSource
from titaninfra.planning.inputs import place_grain_rows


@pytest.fixture
def records(tmp_path, monkeypatch):
    """Use known post-shift sizes, including a rejected record, to check the exact boundaries."""
    sizes = {}

    def probe(self, req, seq_len):
        def describe(o):
            n = sizes[self.sid][o.index]
            if not n:
                return Probe(o, o.index, "overlength", digest(o), 0, 0, 0, (), 0)
            first = o.index % 2
            patches = 4 * (o.index + 1) if self.config.resolution_policy else 0
            return Probe(o, o.index, None, digest(o), n + 1, 2 + first, first, (), patches)

        return tuple(map(describe, req))

    monkeypatch.setattr(Stream, "probe", probe)

    def build(lengths=(3, 4, 0, 31, 32), *, name="s", family="qwen3", **options):
        sizes[name] = lengths
        path = tmp_path / f"{name}.jsonl"
        path.write_text('{"messages":[]}\n' * len(lengths))
        config = StreamConfig(
            local=str(path), stream_id=name, family=family, data_type="messages", pack_strategy="no_pack", **options
        )
        return Stream(config, IndexedSource.from_stream(config), None, "assets")

    return build


def plan(*streams, **options):
    defaults = dict(seq_len=32, target=64, shuffle=False, budget_policy="cumulative", reader=Stream.probe)
    return Planner(list(streams), **(defaults | options))


def test_repeat_preserves_boundaries_and_replays_the_exact_next_update(records):
    stream = records(repeat=1.5)
    p = plan(stream, window=1)
    assert (p.record_batch_size, p.main_steps, p.longest_row) == (2, 3, 32)
    # The first update is much shorter than the average. The token-budget
    # rule would reject this prefix on restore and would change step two.
    expected = [(7, [(0, 0), (0, 1)]), (63, [(0, 3), (0, 4)]), (7, [(1, 0), (1, 1)])]
    for i, (inputs, occurrences) in enumerate(expected):
        before = json.loads(json.dumps(p.snapshot()))
        step = p.plan()
        assert p.plan() is step
        assert json.loads(json.dumps(p.snapshot())) == before
        assert (step.global_input_tokens, step.global_loss_tokens, step.global_trajectories) == (inputs, 4, 2)
        assert [row.row_id for row in step.rows] == [2 * i, 2 * i + 1]
        assert [(s.occurrence.epoch, s.occurrence.index) for r in p.refs for s in r.spans] == occurrences
        assert all(
            len(r.spans) == 1 and r.spans[0].start == 0 and r.spans[0].stop == r.row.input_tokens + 1 for r in p.refs
        )
        replay = plan(stream, snapshot=before, window=3)
        assert replay.advance() == step and replay.refs == p.refs
        replay.ack(replay.plan())
        p.ack(step)
        assert replay.snapshot() == p.snapshot()
    assert p.plan() is None and p.tail is None
    assert p.terminal_audit["totals"]["trained"] == (77, 12, 6)
    assert p.terminal_audit["totals"]["dropped"] == (0, 0, 0)
    assert p.occurrences["s"]["excluded"] == 1
    terminal = plan(stream, snapshot=p.snapshot())
    assert terminal.plan() is None and terminal.terminal_audit == p.terminal_audit


def test_choose_uses_admitted_order_and_nondefault_batch_size(records):
    stream = records((9, 0, 6, 7, 30, 31, 32, 4), name="other", choose=6)
    p = plan(stream, target=96)
    assert p.record_batch_size == 3 and p.main_steps == 2
    for indices, inputs in [([0, 2, 3], 22), ([4, 5, 6], 93)]:
        step = p.plan()
        assert step.global_input_tokens == inputs
        assert [r.spans[0].occurrence.index for r in p.refs] == indices
        p.ack(step)
    assert p.plan() is None and p.selected["other"] == (115, 12, 6)


def test_finite_record_trial_visits_each_selected_span_once_before_placement(records, monkeypatch):
    stream = records((3, 0, 11, 32), repeat=4)
    visited = []
    reference = Stream.reference

    def trace(self, row_id, spans, *args):
        visited.extend((s.occurrence.epoch, s.occurrence.index) for s in spans)
        return reference(self, row_id, spans, *args)

    monkeypatch.setattr(Stream, "reference", trace)
    p = plan(stream, target=4 * 32)
    ordered = [(epoch, index) for epoch in range(4) for index in (0, 2, 3)]
    assert visited == ordered
    visited.clear()
    for i in range(3):
        step = p.plan()
        refs = p.refs
        assert visited == ordered[: (i + 1) * 4]
        assert tuple(ref.row for ref in refs) == step.rows
        for dp, local in ((1, 4), (2, 1), (4, 1)):
            grid = place_grain_rows(step, dp=dp, local_batch_size=local, record_batch_size=4)
            assert [refs[j] for wave in zip(*grid, strict=True) for rank in wave for j in rank] == list(refs)
        assert p.plan() is step and p.refs is refs
        p.ack(step)
    assert p.plan() is None and visited == ordered


def test_four_full_passes_of_finite_messages_span_updates_without_reordering(records):
    # The 87th and 261st DP waves end a source pass halfway through an update.
    lengths = tuple(3 + i % 30 for i in range(1392))
    stream = records(lengths, repeat=4, family="inkling2_loop", resolution_policy=ResolutionPolicy(min_pixels=1))
    p = plan(stream, seq_len=3840, target=32 * 3840, group_layout=(8, 2, 1))
    assert p.record_batch_size == 32 and p.main_steps == 174
    assert not p.group_layout  # no_pack binds records, not the full_sample token budget.
    seen = []
    cross_pass = []
    for update in range(p.main_steps):
        step = p.plan()
        grid = place_grain_rows(step, dp=8, local_batch_size=2, record_batch_size=32)
        assert all(len(rank) == 2 for rank in grid)
        order = [slot for wave in zip(*grid, strict=True) for rank in wave for slot in rank]
        assert order == list(range(32))
        assert step.global_trajectories == 32 and step.global_loss_tokens == 64
        occurrences = [p.refs[i].spans[0].occurrence for i in order]
        if occurrences[0].epoch != occurrences[-1].epoch:
            cross_pass.append(update + 1)
            assert occurrences[15].index == 1391 and occurrences[16].index == 0
        seen.extend((o.epoch, o.ordinal, o.index) for o in occurrences)
        p.ack(step)
    assert p.plan() is None and p.tail is None
    assert cross_pass == [44, 131]
    assert seen == [(epoch, i, i) for epoch in range(4) for i in range(1392)]
    totals = p.terminal_audit["totals"]
    assert totals["trained"] == totals["selected"] == (sum(lengths) * 4, 5568 * 2, 5568)
    assert totals["dropped"] == (0, 0, 0)


@pytest.mark.parametrize("family", ["inkling2_loop", "kimi_vl"])
def test_image_probe_metadata_stays_with_the_record(records, family):
    stream = records((12, 26, 16, 29), repeat=1, family=family, resolution_policy=ResolutionPolicy(min_pixels=1))
    p = plan(stream)
    assert [r.visual_patches for r in p.plan().rows] == [4, 8]
    p.ack(p.plan())
    replay = plan(stream, snapshot=p.snapshot())
    assert replay.plan() == p.plan()
    assert [r.visual_patches for r in replay.plan().rows] == [12, 16]
    with pytest.raises(ValueError, match="media"):
        plan(stream, budget_policy="exact")


def test_one_unsupervised_record_cannot_hide_in_a_nonempty_step(records, monkeypatch):
    stream = records(choose=2)
    probe = Stream.probe

    def missing_labels(*args):
        return tuple(d._replace(labels=d.first) if d.occurrence.index == 1 else d for d in probe(*args))

    monkeypatch.setattr(Stream, "probe", missing_labels)
    with pytest.raises(ValueError, match="supervised record"):
        plan(stream)


@pytest.mark.parametrize("quota", [{"choose": 3}, {"repeat": 0.75}, {"repeat": 1.25}])
def test_nonempty_tail_is_rejected_at_construction(records, quota):
    with pytest.raises(FiniteTail, match="record_batch_size=2"):
        plan(records(**quota))


@pytest.mark.parametrize(
    "invalid",
    [{"shuffle": True}, {"target": 63}, {"calibration": 1}, {"mode": "drop_last"}, {"mode": "infinite"}, {"steps": 2}],
)
def test_record_mode_is_finite_and_ordered_only(records, invalid):
    with pytest.raises(ValueError, match="cumulative"):
        plan(records(repeat=1), **invalid)


def test_only_one_stream_and_an_explicit_quota(records):
    with pytest.raises(ValueError, match="no_pack"):
        plan(records(choose=4), records(name="other", choose=4))
    with pytest.raises(ValueError, match="no_pack"):
        plan(records(name="unbounded"), steps=2)
    with pytest.raises(ValueError, match="selection shortfall"):
        plan(records(name="short", choose=5))


def test_record_and_token_plans_are_not_interchangeable(records):
    stream = records((32,) * 4, choose=4)
    packed = replace(stream, config=stream.config.model_copy(update={"pack_strategy": PackStrategy.FULL_SAMPLE}))
    fixed = plan(stream)
    exact = plan(stream, budget_policy="exact")
    cumulative = plan(packed)
    assert fixed.plan() == exact.plan()
    assert exact.record_batch_size is cumulative.record_batch_size is None
    assert len({fixed.key, exact.key, cumulative.key}) == 3
    with pytest.raises(ValueError, match="snapshot drift"):
        plan(stream, snapshot=exact.snapshot())
    with pytest.raises(ValueError, match="snapshot drift"):
        plan(stream, snapshot=fixed.snapshot(), budget_policy="exact")
    with pytest.raises(Crossing):
        plan(records(name="skew", choose=4), budget_policy="exact")


def test_resealed_counter_and_changed_batch_rejected(records):
    stream = records(repeat=1.5)
    p = plan(stream)
    p.ack(p.plan())
    p.ack(p.plan())
    saved = json.loads(json.dumps(p.snapshot()))
    with pytest.raises(ValueError, match="drift"):
        plan(stream, snapshot=saved, target=96)
    saved["trained"]["s"][0] -= 1
    saved.pop("checksum")
    saved["checksum"] = digest(saved)
    with pytest.raises(ValueError, match="drift"):
        plan(stream, snapshot=saved)


def test_native_message_mask_and_whole_record_filtering(tmp_path):
    from transformers import PreTrainedTokenizerFast

    tokenizer = PreTrainedTokenizerFast.from_pretrained("tests/fixtures/tokenizers/qwen3", local_files_only=True)
    turn = [dict(role=role, blocks=[dict(type="text", text="hello world")]) for role in ("user", "assistant")]
    path = tmp_path / "messages.jsonl"
    path.write_text("".join(json.dumps({"messages": turn * n}) + "\n" for n in (1, 10, 1, 1, 1)))
    config = StreamConfig(
        local=str(path),
        stream_id="chat",
        tokenizer_name="qwen3",
        data_type="messages",
        pack_strategy="no_pack",
        repeat=1,
    )
    stream = Stream(config, IndexedSource.from_stream(config), tokenizer, "qwen")
    p = plan(stream, seq_len=64, target=128)
    assert p.main_steps == 2 and [x.reason for x in p.exclusions["chat"]] == ["overlength"]
    for indices in ([0, 2], [3, 4]):
        step = p.plan()
        assert [ref.spans[0].occurrence.index for ref in p.refs] == indices
        realized = [stream.materialize(ref, 64, pad_id=0) for ref in p.refs]
        assert step.global_input_tokens == sum(int((~batch["padding_mask"]).sum()) for batch, _ in realized)
        assert step.global_loss_tokens == sum(int(labels.ne(-100).sum()) for _, labels in realized)
        p.ack(step)
    assert p.plan() is None
