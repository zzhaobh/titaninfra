"""Exercise the native Kimi two-image wire, Grain admission, and the committed batch."""

from contextlib import closing
from copy import deepcopy

import pytest
import torch
from PIL import Image

from tests import test_grain_kimi_pipeline as kimi
from tests.test_grain_kimi_pipeline import assets as assets
from titaninfra.config import ImageBudgetConfig, ResolutionPolicy, StreamConfig
from titaninfra.data.grain_documents import process_window
from titaninfra.data.grain_sources import RawRow

_GRIDS = [[1, 2, 4], [1, 6, 2]]
_RED, _BLUE, _BLACK = [255, 0, 0], [0, 0, 255], [0, 0, 0]
_LIMITS = ImageBudgetConfig(min_side=28, max_side=224, max_tokens_per_image=24, max_tokens_total=48)


@pytest.fixture(params=["kimi_vl", kimi.THINKING])
def options(request):
    opts = dict(kimi.CHAT, resolution_policy=ResolutionPolicy(), family=request.param)
    if request.param == kimi.THINKING:
        opts["thinking_scale"] = 0.25
    return opts


def _sample(tmp_path, options, sizes):
    _, media = kimi.images(tmp_path)
    names = ["a.png", "b.png"]
    for name, size, color in zip(names, sizes, ("red", "blue"), strict=True):
        Image.new("RGB", size, color).save(media / name)
    answer, reason = "答案是四。", "先算 2+2"
    thinking = options["family"] == kimi.THINKING
    prefix = f"◁think▷{reason}◁/think▷" if thinking else ""
    # Render the complete legacy wire independently of the budgeted encoder.
    ids, labels = kimi.chat_oracle(kimi.chat_row(media, names, prefix + answer), (2, 3))
    tail = kimi.encode(answer + "<|im_end|>")
    weights = [0.25] * len(kimi.encode(prefix)) + [1.0] * len(tail)
    weights = [0.0] * (len(ids) - 1 - len(weights)) + weights
    row = kimi.chat_row(media, names, answer)
    if thinking:
        row["messages"][1]["blocks"].insert(0, dict(type="thinking", text=reason))
    return row, (ids, labels, weights)


def _process(row, options, width, audits=None):
    config = StreamConfig(local="unused", stream_id="kimi", **options)
    (outcome,) = process_window(
        [RawRow("source", 0, row, frozenset(row))],
        config,
        kimi.hf(),
        seq_len=width,
        epoch=0,
        start_ordinal=0,
        image_budget_audit=audits.append if audits is not None else None,
    )
    return outcome


def _check(batch, expected, width, colors):
    ids, labels, weights = expected
    kimi.check(batch, ids, labels, width, weights)
    assert batch.model_kwargs["grid_thw"].tolist() == _GRIDS
    assert batch.model_kwargs["special_tokens"]["image_id"] == kimi.hf().convert_tokens_to_ids("<|media_pad|>")
    kimi.check_rgb(batch, colors)


def _deliver(path, options, expected, width, colors, *, rejected=False):
    ids, labels, _ = expected
    with closing(kimi.loader(path, width, training=True, steps=1, repeat=1.0, **options)) as reader:
        info = reader.prepare_step()
        assert info.global_trajectories == 1 and info.global_input_tokens == len(ids) - 1
        assert info.global_loss_tokens == sum(y != -100 for y in labels)
        batch = next(iter(reader))
        _check(batch, expected, width, colors)
        reader.commit(info.step)
        assert reader.prepare_step() is None
        if rejected:
            assert reader.terminal_audit["streams"]["kimi"]["exclusions"] == {"image_budget": 1}
        return batch


def test_budget_preserves_native_padded_grid(tmp_path, options):
    # Each view ends on a 14px patch boundary but needs one black stripe to
    # complete a 2x2 group. The second stripe is along the other axis.
    row, expected = _sample(tmp_path, options, [(42, 28), (28, 70)])
    width = len(expected[0]) - 1
    colors = ([_RED] * 3 + [_BLACK]) * 2 + [_BLUE] * 10 + [_BLACK] * 2
    path = next(kimi.chain(tmp_path, row))
    _deliver(path, options, expected, width, colors)
    budgeted = dict(options, image_budget=_LIMITS)
    audits = []
    before = _process(row, options, width)
    after = _process(row, budgeted, width, audits)
    assert after.digest == before.digest and after.reason is None
    (audit,) = audits
    assert [v["transform"] for v in audit["image_budget"]["decisions"]] == ["unchanged", "unchanged"]
    _deliver(path, budgeted, expected, width, colors)


@pytest.mark.parametrize("extra", [0, 15], ids=["context", "group-cap"])
def test_two_images_reserve_entire_supervised_wire(tmp_path, options, extra, caplog):
    row, expected = _sample(tmp_path, options, [(112, 56), (56, 168)])
    ids, labels, weights = expected
    width = len(ids) - 1
    # Without the budget the two original views take 8 + 12 placeholders.
    legacy = _process(row, options, width)
    assert legacy.reason == "overlength" and legacy.document is None
    limits = _LIMITS.model_copy(update={"max_tokens_total": 5}) if extra else _LIMITS
    budgeted = dict(options, image_budget=limits)
    audits = []
    result = _process(row, budgeted, width + extra, audits)
    assert result.reason is None and result.digest == _process(row, budgeted, width + extra).digest
    assert result.document.tokens == list(zip(ids, labels, [0.0, *weights], strict=True))
    (audit,) = audits
    assert audit["document_sha256"] == result.digest
    assert audit["encoded_tokens"] == width + 1
    plan = audit["image_budget"]
    assert plan["available_prompt_tokens"] == 5 + extra
    assert plan["effective_token_limit"] == plan["visual_tokens"] == 5
    views = plan["decisions"]
    assert [tuple(v["resized_size"]) for v in views] == [(56, 28), (28, 84)]
    assert [list(v["grid_thw"]) for v in views] == _GRIDS
    assert [v["visual_tokens"] for v in views] == [2, 3]
    colors = [_RED] * 8 + [_BLUE] * 12
    if extra:
        # The image cap leaves 15 unused positions. Verify the padded validation batch.
        path = next(kimi.chain(tmp_path, row))
        (batch,) = kimi.batches(path, width + extra, **budgeted)
        _check(batch, expected, width + extra, colors)
    else:
        # One extra answer token on the preceding record must not push the
        # final stop or either image out of the first training batch.
        too_long = deepcopy(row)
        too_long["messages"][1]["blocks"][-1]["text"] += "X"
        path = next(kimi.chain(tmp_path, too_long, row))
        batch = _deliver(path, budgeted, expected, width, colors, rejected=True)
        assert "reason=image_budget" in caplog.text
    assert torch.equal(batch.model_kwargs["pixel_values"], result.document.images[0])

    # Even rounding the 2:1 and 1:3 aspect ratios down to 55px and 83px
    # leaves ceil(55/28) + ceil(83/28) = 5 slots at the minimum short side.
    rejected = _process(row, budgeted, width - 1, audits)
    assert rejected.reason == "image_budget" and rejected.document is None
    assert audits == [audit]


def test_budget_rejects_legacy_smart_resize(options):
    other = dict(options, resolution_policy=ResolutionPolicy(min_pixels=1))
    assert StreamConfig(local="unused", **other).image_budget is None
    with pytest.raises(ValueError, match="native Kimi-VL grid"):
        StreamConfig(local="unused", image_budget=_LIMITS, **other)
