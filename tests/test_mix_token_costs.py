"""Independent global draw and shifted-target checks before any device execution."""

from contextlib import closing

import pytest
import torch

from tests.test_grain_plan import Text, _mix_options, plan, stream
from titaninfra.data import grain_documents
from titaninfra.data.stream_mix import select_stream

# The long row ranks first on ties, despite the reverse lexical order.
_COSTS = {"z": (4096, 128), "a": (1024, 512)}
_CYCLES = {"input_tokens": "zaaaa", "loss_tokens": "zazzz"}


def _mask_targets(monkeypatch, *, weighted):
    # Only the label mask is synthetic. Both loaders read, pack, shift and pad real source rows.
    encode = grain_documents._document
    limits = {}

    def masked(data, *args):
        pairs = encode(data, *args)
        weight = 0.25 if weighted and data["text"].startswith("Z") else 1.0
        start = len(pairs) - limits.get(data["text"][0].lower(), len(pairs))
        # Deliberately supervise token zero. It must disappear after the causal shift.
        return [
            (token, label, weight) if i == 0 or (i >= start and chr(token).islower()) else (token, -100, 0.0)
            for i, (token, label) in enumerate(pairs)
        ]

    monkeypatch.setattr(grain_documents, "_document", masked)
    return limits


def _masked_sources(path, monkeypatch, *, weighted):
    _mask_targets(monkeypatch, weighted=weighted)
    return _sources(path)


def _sources(path, count=5):
    return [
        stream(
            path,
            [sid.upper() * (width + 1 - targets) + sid * targets] * count,
            name=sid,
            proportion=0.5,
            pack_strategy="no_pack",
        )
        for sid, (width, targets) in _COSTS.items()
    ]


@pytest.mark.parametrize("unit,order", [(None, _CYCLES["input_tokens"]), ("row", "azza"), *_CYCLES.items()])
def test_grain_uses_whole_unpadded_rows_and_shifted_positive_targets(tmp_path, monkeypatch, unit, order):
    sources = _masked_sources(tmp_path, monkeypatch, weighted=True)
    target = sum(_COSTS[s][0] for s in order)
    planner = plan(sources, 4096, target, steps=1, seed=0, **_mix_options(unit))
    assert planner.mix_unit == (unit or "input_tokens")
    step = planner.advance()
    assert "".join(row.stream_id for row in step.rows) == order
    consumed = {s: 0 for s in _COSTS}
    for ref, sid in zip(planner.refs, order, strict=True):
        source = sources[int(sid == "a")]
        (span,) = ref.spans
        assert (span.occurrence.index, span.start, span.stop) == (consumed[sid], 0, _COSTS[sid][0] + 1)
        inputs, labels = source.materialize(ref, 4096, pad_id=0)
        valid = labels.ne(-100) & inputs["loss_weights"].gt(0)
        realized = int((~inputs["padding_mask"]).sum()), int(valid.sum())
        assert realized == _COSTS[sid] == (ref.row.input_tokens, ref.row.loss_tokens)
        assert not valid[inputs["padding_mask"]].any()
        consumed[sid] += 1
    planner.ack(step)
    left = planner.trained["z"]
    expected = {"row": (0.8, 0.2), "input_tokens": (0.5, 1 / 17), "loss_tokens": (16 / 17, 0.5)}
    assert (left.input_tokens / step.global_input_tokens, left.loss_tokens / step.global_loss_tokens) == expected[
        planner.mix_unit
    ]


def test_retired_policy_is_replay_only(tmp_path, monkeypatch):
    from titaninfra.data.token_dataloader import TokenTextDataLoader

    _mask_targets(monkeypatch, weighted=False)
    sources = _sources(tmp_path, count=12)
    error = "loss_tokens.*[Oo]mit.*row"
    with pytest.raises(ValueError, match=error):
        plan(sources, 4096, 17408, steps=3, mix_unit="loss_tokens")
    with pytest.raises(ValueError, match=error):
        TokenTextDataLoader.Config(streams=[s.config for s in sources], mix_unit="loss_tokens")

    # The two costs select opposite streams after the second draw.
    options = {"saved_mix_unit": "loss_tokens"}
    for i in range(3):
        planner = plan(sources, 4096, 17408, steps=3, **options)
        step = planner.advance()
        assert "".join(row.stream_id for row in step.rows) == "zazzz"
        assert [ref.spans[0].occurrence.index for ref in planner.refs] == [4 * i, i, 4 * i + 1, 4 * i + 2, 4 * i + 3]
        assert (step.global_input_tokens, step.global_loss_tokens) == (17408, 1024)
        planner.ack(step)
        saved = planner.snapshot()
        assert saved["mix_unit"] == "loss_tokens"
        with pytest.raises(ValueError, match=error):
            plan(sources, 4096, 17408, steps=3, mix_unit="loss_tokens", snapshot=saved)
        options = {"snapshot": saved}


@pytest.mark.parametrize("unit", [None, "input_tokens"])
def test_mask_only_changes_denominator_not_draw(tmp_path, monkeypatch, unit):
    from titaninfra.data.token_dataloader import TokenTextDataLoader

    sources = _sources(tmp_path)
    limits = _mask_targets(monkeypatch, weighted=False)
    options = _mix_options(unit)
    expected = [("z", 0), ("a", 0), ("a", 1), ("a", 2), ("a", 3)]
    cfg = TokenTextDataLoader.Config(
        streams=[s.config for s in sources], shuffle=False, shuffle_seed=0, stream_loss_ids=tuple(_COSTS), **options
    )
    for z, a in [(128, 512), (64, 128)]:
        limits.update(z=z, a=a)
        planner = plan(sources, 4096, 8192, steps=1, seed=0, **options)
        step = planner.advance()
        assert [(ref.row.stream_id, ref.spans[0].occurrence.index) for ref in planner.refs] == expected
        assert (step.global_input_tokens, step.global_loss_tokens) == (8192, z + 4 * a)
        planner.ack(step)
        assert [planner.trained[sid].loss_tokens for sid in _COSTS] == [z, 4 * a]
        with closing(
            TokenTextDataLoader(
                cfg,
                dp_world_size=1,
                dp_rank=0,
                tokenizer=Text(),
                max_context_length=4096,
                num_tokens_per_microbatch=5 * 4096,
            )
        ) as loader:
            batch = next(loader)
            assert [(("z", "a")[r.stream], r.position) for r in loader.last_draw] == expected
            assert batch.loss_token_counts.item() == step.global_loss_tokens
            owners = batch.model_kwargs["loss_kwargs"]["stream_ids"]
            assert [int((owners.eq(i) & batch.labels.ne(-100)).sum()) for i in range(2)] == [z, 4 * a]


def test_zero_after_shift_cannot_consume_a_loss_share(tmp_path, monkeypatch):
    # The first stream's only unmasked label occupies token zero, before the causal shift.
    _mask_targets(monkeypatch, weighted=True)
    sources = [
        stream(tmp_path, [text], sid, proportion=0.5, pack_strategy="no_pack")
        for sid, text in [("empty", "ZZZ"), ("valid", "aaa")]
    ]
    planner = plan(sources, 2, 4, steps=1, saved_mix_unit="loss_tokens", mode="infinite")
    initial = planner.snapshot()
    with pytest.raises(ValueError, match="zero loss_tokens.*empty"):
        planner.advance()
    assert planner.snapshot() == initial
    inputs = plan(sources, 2, 4, steps=1, mix_unit="input_tokens")
    assert [row.loss_tokens for row in inputs.advance().rows] == [0, 2]


@pytest.mark.parametrize("unit", [None, "row", *_CYCLES])
@pytest.mark.parametrize("dp", [1, 2, 8])
def test_preload_draws_before_slicing_with_the_same_global_batch(tmp_path, monkeypatch, unit, dp):
    from titaninfra.data.token_dataloader import TokenTextDataLoader

    sources = _masked_sources(tmp_path, monkeypatch, weighted=False)
    options = {} if unit in (None, "loss_tokens") else {"mix_unit": unit}
    cfg = TokenTextDataLoader.Config(
        streams=[s.config for s in sources], shuffle=False, shuffle_seed=0, stream_loss_ids=tuple(_COSTS), **options
    )
    global_order = []
    for rank in range(dp):
        with closing(
            TokenTextDataLoader(
                cfg,
                dp_world_size=dp,
                dp_rank=rank,
                tokenizer=Text(),
                max_context_length=4096,
                num_tokens_per_microbatch=(8 // dp) * 4096,
            )
        ) as loader:
            if unit == "loss_tokens":
                from tests.test_preload_mix import _legacy_loss_state

                loader.load_state_dict(_legacy_loss_state(loader))
            assert loader.mix_unit == (unit or "input_tokens")
            batch = next(loader)
        live = ~batch.padding_mask
        owners = batch.model_kwargs["loss_kwargs"]["stream_ids"]
        assert torch.all(owners[~live] == -1)
        starts = (live & batch.positions.eq(0)).nonzero().flatten().tolist()
        assert len(starts) == 8 // dp
        for start, stop in zip(starts, [*starts[1:], int(live.sum())], strict=True):
            sid = chr(int(batch.input[start])).lower()
            assert torch.all(owners[start:stop] == int(sid == "a"))
            assert (stop - start, int(batch.labels[start:stop].ne(-100).sum())) == _COSTS[sid]
            global_order.append(sid)
    expected = "aazzazaz" if unit == "row" else (_CYCLES[unit or "input_tokens"] * 2)[:8]
    assert "".join(global_order) == expected


@pytest.mark.parametrize("parts", [(1, 1), (90, 9, 1), (8, 2, 1, 3)])
def test_largest_deficit_and_whole_row_discrepancy_at_every_prefix(parts):
    # Integer arithmetic is independent of the selector's floating point implementation.
    weights = (*parts, 0)
    consumed = [0] * len(parts)
    total = maximum = 0
    mass = sum(parts)
    for draw in range(2048):
        deficit = [p * total - mass * n for p, n in zip(parts, consumed, strict=True)]
        # A previously exhausted stream has no influence even with a nonzero history.
        chosen = select_stream(weights, [*consumed, 10**9])
        assert chosen == deficit.index(max(deficit))
        cost = (17, 1024, 128, 513, 4096)[(draw + chosen) % 5]
        maximum = max(cost, maximum)
        consumed[chosen] += cost
        total += cost
        for p, n in zip(parts, consumed, strict=True):
            assert abs(mass * n - p * total) <= mass * (len(parts) - 1) * maximum
    assert all(consumed)
