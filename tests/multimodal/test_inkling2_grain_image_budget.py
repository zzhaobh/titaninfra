"""Whole-row native Grain accounting for opt-in Mini image sizing."""

import base64
import io

import pytest
from PIL import Image
from pydantic import ValidationError

from tests.sft.test_inkling2_loop import hf as hf_fixture
from titaninfra.config import StreamConfig
from titaninfra.data.grain_documents import process_window
from titaninfra.data.grain_sources import RawRow
from titaninfra.data.grain_workers import Admission, _stream_task_kinds
from titaninfra.data.packer import MMDoc

hf = hf_fixture
_CONFIG = {"min_side": 40, "max_side": 4096, "max_tokens_per_image": 16, "max_tokens_total": 32}


def _config(**overrides):
    return StreamConfig.model_validate(
        {
            "local": "test",
            "family": "inkling2_loop",
            "data_type": "messages",
            "resolution_policy": {},
            "image_budget": _CONFIG,
            **overrides,
        }
    )


def _image(size, color):
    raw = io.BytesIO()
    Image.new("RGBA", size, color).save(raw, "PNG")
    return {"type": "image", "source": {"type": "base64", "data": base64.b64encode(raw.getvalue()).decode()}}


def _row(sizes):
    return RawRow(
        "a" * 64,
        0,
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        *[_image(size, color) for size, color in zip(sizes, ("red", "green"), strict=True)],
                        {"type": "text", "text": "Describe their colors."},
                    ],
                },
                {"role": "assistant", "content": "Red and green."},
            ],
        },
        source_format="parquet",
    )


def test_stream_configuration_and_transport():
    original = _config(image_budget=None)
    assert "image_budget" not in original.model_dump()
    assert "image_budget" not in original.replay_options()
    assert _stream_task_kinds(original) == ("tokenize", "decode")
    enabled = _config()
    assert enabled.replay_options()["image_budget"] == _CONFIG
    assert _stream_task_kinds(enabled) == ("multimodal_legacy",)


@pytest.mark.parametrize(
    "override",
    [
        {"family": "qwen3"},
        {"family": "kimi_vl", "resolution_policy": {"min_pixels": 1}},
        {"data_type": "text"},
        {"resolution_policy": None},
        {"truncate_at_last_segment": True},
    ],
)
def test_unsupported_profiles_fail(override):
    with pytest.raises(ValidationError, match="image_budget requires complete image messages"):
        _config(**override)


def test_actual_native_length_limits_two_ordered_images(hf):
    old_config = _config(image_budget=None)
    (small,) = process_window([_row([(40, 40), (40, 40)])], old_config, hf, seq_len=512, epoch=0, start_ordinal=0)
    assert isinstance(small.document, MMDoc)
    complete = len(small.document.tokens)
    row = _row([(81, 80), (80, 81)])
    (full,) = process_window([row], old_config, hf, seq_len=512, epoch=0, start_ordinal=0)
    assert full.document.images[1] == [(1, 2, 3), (1, 3, 2)]
    (bounded,) = process_window([row], _config(), hf, seq_len=complete - 1, epoch=0, start_ordinal=0)
    assert bounded.reason is None
    assert isinstance(bounded.document, MMDoc)
    assert bounded.document.images[1] == [(1, 1, 1), (1, 1, 1)]
    assert bounded.document.tokens == small.document.tokens
    (rejected,) = process_window([row], _config(), hf, seq_len=complete - 2, epoch=0, start_ordinal=0)
    assert rejected.reason == "image_budget" and rejected.document is None


def test_admission_accounts_for_raw_and_potential_resize():
    row = _row([(39, 39), (100, 80)])
    config = _config(image_budget={**_CONFIG, "max_tokens_per_image": 4, "max_tokens_total": 5})
    raw_pixels = 39 * 39 + 100 * 80
    patched_pixels = 5 * 40 * 40
    denied = Admission(1_000_000, raw_pixels + patched_pixels - 1).admit(row.data, config)
    assert denied.fatal and denied.reason == "raw or resized media budget"
    admission = Admission(1_000_000, raw_pixels + patched_pixels)
    assert admission.admit(row.data, config).admitted
    assert admission.pixels_charged == raw_pixels + patched_pixels


def test_tokenizer_only_alignment_conflicts_with_image_budget():
    with pytest.raises(ValidationError, match="incompatible with tokenizer-only validate_template_alignment"):
        _config(validate_template_alignment=True)
    assert _config(image_budget=None, validate_template_alignment=True).validate_template_alignment


def test_encoder_contract_errors_are_not_reported_as_budget_exhaustion(hf, monkeypatch):
    from titaninfra.data.multimodal import inkling2_image_budget

    def wrong_decoded_count(_images, _config, *, token_limit, measure_tokens):
        assert token_limit == 513
        return measure_tokens([])

    monkeypatch.setattr(inkling2_image_budget, "budget_image_bytes", wrong_decoded_count)
    with pytest.raises(ValueError, match="more IMAGE segments than decoded_images"):
        process_window([_row([(40, 40), (40, 40)])], _config(), hf, seq_len=512, epoch=0, start_ordinal=0)


@pytest.mark.parametrize("num_workers", [0, 1])
def test_budgeted_rows_use_whole_multimodal_path(num_workers, monkeypatch):
    from concurrent.futures import Future
    from types import SimpleNamespace

    from titaninfra.data import grain_workers
    from titaninfra.data.grain_loader import GrainLoader

    config = _config()
    other = _config(image_budget=None)
    streams = {
        sid: SimpleNamespace(config=stream, tokenizer=None) for sid, stream in (("budget", config), ("split", other))
    }
    cfg = GrainLoader.Config(
        streams=[config, other], processors=[], asset_files=[], label_vocab_size=200058, num_workers=num_workers
    )
    trace = []

    def whole_row(local, job):
        actual = (streams if local is None else local)[job[0]].config
        assert actual is config
        trace.append(("whole", actual.image_budget.model_dump()))
        return "encoded"

    class Executor:
        def __init__(self, *args, **kwargs):
            pass

        def submit(self, fn, *args):
            assert self is workers.multimodal_pool
            assert fn is whole_row
            future = Future()
            future.set_result(fn(*args))
            return future

        def shutdown(self, **kwargs):
            pass

    monkeypatch.setattr(grain_workers, "ProcessPoolExecutor", Executor)
    monkeypatch.setattr(grain_workers, "processor_key", lambda _: "test")
    monkeypatch.setattr(grain_workers, "_run", whole_row)
    workers = grain_workers.Workers(streams, cfg, list(range(4)), host_bytes=128 << 30)
    try:
        assert workers.split_candidates == {"split"}
        assert workers.split_enabled is bool(num_workers)
        assert list(workers.ordered([("budget", (0,), 512, None)])) == ["encoded"]
        assert trace == [("whole", _CONFIG)]
    finally:
        workers.close()
