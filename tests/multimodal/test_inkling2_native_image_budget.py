"""Cross-check native image budgeting at the SFT, RL and standalone boundaries."""

import base64
import copy
import hashlib
import io
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from PIL import Image

from tests.multimodal.test_inkling2_grain_image_budget import _CONFIG, _config, _row
from tests.sft.test_inkling2_loop import FAMILY
from tests.sft.test_inkling2_loop import hf as hf_fixture
from titaninfra.data.grain_documents import process_window
from titaninfra.data.grain_token_stats import main as grain_token_stats_main
from titaninfra.data.multimodal.image_budget import ImageDecision
from titaninfra.data.multimodal.image_processor import preprocess_image
from titaninfra.data.multimodal.inkling2_image_budget import ImageBudgetExceeded
from titaninfra.data.native_encoder import MessageEncoder, image_options
from titaninfra.data.packer import MMDoc
from titaninfra.message_center import MessageCenter
from titaninfra.rl.vision import image_payload, placeholder_ranges, server_ranges

hf = hf_fixture


def test_rendered_budget_matches_ordered_grain_input_and_vllm_payload(hf):
    small = _row([(40, 40), (40, 40)])
    row = _row([(81, 80), (80, 81)])
    prompt = row.data["messages"][:1]
    original = copy.deepcopy(prompt)
    legacy = MessageCenter(hf, family=FAMILY)
    limit = len(legacy.render(small.data["messages"][:1]).token_ids)
    options = dict(family=FAMILY, image_budget=_CONFIG, image_prompt_tokens=limit)
    center = MessageCenter(hf, **options)
    rendered = center.render(prompt)
    assert prompt == original
    assert len(rendered.token_ids) == limit
    assert rendered.token_ids.count(200005) == rendered.token_ids.count(200054) == 2
    assert len(legacy.render(prompt).token_ids) == limit + 10
    for other in (center.renderer.render(prompt), MessageEncoder(hf, **options).render(prompt)):
        assert other.token_ids == rendered.token_ids
        assert other.multimodal == rendered.multimodal
        assert other.receipt.options == rendered.receipt.options
    (template,) = process_window([small], _config(image_budget=None), hf, seq_len=512, epoch=0, start_ordinal=0)
    (sft,) = process_window([row], _config(), hf, seq_len=len(template.document.tokens) - 1, epoch=0, start_ordinal=0)
    ids = [t[0] for t in sft.document.tokens]
    assert ids[:limit] == list(rendered.token_ids)
    assert ids == center.encode_messages(row.data["messages"], add_generation_prompt=False)
    audit = rendered.receipt.options["image_budget"]
    assert audit["effective_token_limit"] == audit["visual_tokens"] == 2
    images = rendered.multimodal
    spans = server_ranges(rendered.token_ids, images)
    assert len(spans) == 2 and all(s["is_embed"] == [False, True] for s in spans)
    for offset, count in placeholder_ranges(ids, images):
        assert count == 1 and sft.document.tokens[offset][1] == -100
    payload = image_payload(rendered.token_ids, images)
    assert 200054 not in payload["token_ids"] and payload["token_ids"].count(200005) == 2
    for i, part in enumerate(payload["content_parts"]):
        raw = base64.b64decode(part["url"].split(",")[1], validate=True)
        assert hashlib.sha256(raw).hexdigest() == images[i].digest == audit["image_sha256"][i]
        with Image.open(io.BytesIO(raw)) as im:
            assert im.size == tuple(audit["decisions"][i]["resized_size"])
        pixels, grid = preprocess_image(raw, family=FAMILY)
        assert tuple(grid.tolist()) == images[i].grid_thw == sft.document.images[1][i]
        assert torch.equal(sft.document.images[0][i], pixels[0])
    with pytest.raises(ImageBudgetExceeded):
        MessageEncoder(hf, **{**options, "image_prompt_tokens": limit - 1}).render(prompt)


@pytest.mark.parametrize("limit", [None, True, 0, -1, 1.5])
def test_budget_needs_an_explicit_input_reservation(limit):
    with pytest.raises(ValueError, match="image_prompt_tokens"):
        image_options(FAMILY, _CONFIG, limit)


def test_unsupported_family_uses_its_existing_image_path():
    assert image_options("kimi_vl", None, None) == (None, None)
    with pytest.raises(ValueError, match="Inkling"):
        image_options("kimi_vl", _CONFIG, 512)


def test_ordinary_tokenizer_export_preserves_the_exact_resized_images(hf, tmp_path):
    options = dict(family=FAMILY, image_budget={**_CONFIG, "max_tokens_total": 2}, image_prompt_tokens=512)
    messages = _row([(81, 80), (80, 81)]).data["messages"][:1]
    prompt = MessageCenter(hf, **options).render(messages)
    _check_isolated_encoder(hf, tmp_path, options, messages, prompt, full_audit=False)


def test_budgeted_jpegs_match_grain_rl_and_isolated_encoder(hf, tmp_path, monkeypatch, capsys):
    # Both checked-in JPEGs have a 4:3 aspect ratio. With a 40-pixel minimum
    # short side each view needs two cells, even at the smallest legal size.
    fixtures = Path(__file__).resolve().parents[1] / "fixtures" / "images"
    originals = [(fixtures / name).read_bytes() for name in ("gradient.jpg", "green_landscape.jpg")]
    template = _row([(53, 40), (53, 40)])
    data = copy.deepcopy(template.data)
    messages = data["messages"][:1]
    for block, raw in zip(messages[0]["content"][:2], originals, strict=True):
        block["source"]["data"] = base64.b64encode(raw).decode("ascii")
    row = replace(template, data=data)
    legacy = MessageCenter(hf, family=FAMILY)
    limit = len(legacy.render(template.data["messages"][:1]).token_ids)
    options = dict(family=FAMILY, image_budget=_CONFIG, image_prompt_tokens=limit)
    center = MessageCenter(hf, **options)
    prompt = center.render(messages)
    assert len(prompt.token_ids) == limit
    assert len(legacy.render(messages).token_ids) > limit
    for other in (center.renderer.render(messages), MessageEncoder(hf, **options).render(messages)):
        assert other == prompt
        assert other.receipt.options == prompt.receipt.options

    (reference,) = process_window([template], _config(image_budget=None), hf, seq_len=512, epoch=0, start_ordinal=0)
    width = len(reference.document.tokens) - 1
    grain_audits = []
    (sft,) = process_window(
        [row], _config(), hf, seq_len=width, epoch=0, start_ordinal=0, image_budget_audit=grain_audits.append
    )
    (unaudited,) = process_window([row], _config(), hf, seq_len=width, epoch=0, start_ordinal=0)
    assert sft.digest == unaudited.digest
    assert sft.reason is None
    assert isinstance(sft.document, MMDoc)
    sft_tokens = sft.document.tokens
    ids = [token[0] for token in sft_tokens]
    assert ids[:limit] == list(prompt.token_ids)
    assert ids == center.encode_messages(data["messages"], add_generation_prompt=False)
    assert any(token[1] != -100 for token in sft_tokens[limit:])

    images = prompt.multimodal
    audit = prompt.receipt.options["image_budget"]
    (grain_audit,) = grain_audits
    assert grain_audit["occurrence"] == sft.occurrence._asdict()
    assert grain_audit["document_sha256"] == sft.digest
    assert grain_audit["encoded_tokens"] == len(ids)
    assert grain_audit["image_budget"] == audit
    source = tmp_path / "chat.parquet"
    pq.write_table(pa.table({"messages": [json.dumps(data["messages"])]}), source)
    output = tmp_path / "grain-budget.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "grain_token_stats",
            str(source),
            "--tokenizer",
            hf.name_or_path,
            "--family",
            FAMILY,
            "--data-type",
            "messages",
            "--vision",
            "--seq-len",
            str(width),
            "--image-budget",
            json.dumps(_CONFIG),
            "--image-budget-audit",
            str(output),
        ],
    )
    grain_token_stats_main()
    summary = json.loads(capsys.readouterr().out)
    assert (summary["accepted"], summary["images"], summary["image_tokens"]) == (1, 2, 4)
    (written,) = map(json.loads, output.read_text().splitlines())
    assert written["image_budget"] == json.loads(json.dumps(audit))
    assert written["encoded_tokens"] == len(ids)
    with pytest.raises(FileExistsError):
        grain_token_stats_main()
    assert audit["available_prompt_tokens"] == audit["effective_token_limit"] == audit["visual_tokens"] == 4
    payload = image_payload(prompt.token_ids, images)
    assert 200054 not in payload["token_ids"] and payload["token_ids"].count(200005) == 2
    assert [span["is_embed"] for span in server_ranges(prompt.token_ids, images)] == [[False, True, True]] * 2
    sft_pixels, sft_grids = sft.document.images
    assert sft_pixels.shape == (4, 40, 40, 3)
    patch_offset = 0
    for i, (original_size, image, part, (offset, count)) in enumerate(
        zip(
            ((200, 150), (640, 480)),
            images,
            payload["content_parts"],
            placeholder_ranges(ids, images),
            strict=True,
        )
    ):
        decision = ImageDecision(**audit["decisions"][i])
        assert tuple(decision.original_size) == original_size
        assert decision.transform == "downsample"
        assert tuple(decision.resized_size) == (53, 40)
        assert tuple(decision.grid_thw) == image.grid_thw == (1, 1, 2)
        assert decision.visual_tokens == count == 2
        assert all(token[0] == 200054 and token[1] == -100 for token in sft_tokens[offset : offset + count])
        coordinate = (original_size[0] / 4, original_size[1] / 2)
        mapped = decision.map_point(*coordinate)
        assert mapped == pytest.approx((13.25, 20.0))
        assert decision.map_point(*mapped, inverse=True) == pytest.approx(coordinate)
        assert decision.scale_xy == pytest.approx((53 / original_size[0], 40 / original_size[1]))
        assert part["url"] == "data:image/png;base64," + image.png
        raw = base64.b64decode(image.png, validate=True)
        assert hashlib.sha256(raw).hexdigest() == image.digest == audit["image_sha256"][i]
        with Image.open(io.BytesIO(raw)) as resized:
            assert resized.format == "PNG" and resized.size == (53, 40)
        pixels, grid = preprocess_image(raw, family=FAMILY)
        assert tuple(grid.tolist()) == sft_grids[i] == image.grid_thw
        assert pixels.shape == (count, 40, 40, 3)
        assert torch.equal(pixels, sft_pixels[patch_offset : patch_offset + count])
        patch_offset += count
    assert patch_offset == len(sft_pixels)
    assert len(set(audit["image_sha256"])) == 2

    with pytest.raises(ImageBudgetExceeded):
        MessageEncoder(hf, **{**options, "image_prompt_tokens": limit - 1}).render(messages)
    (rejected,) = process_window(
        [row], _config(), hf, seq_len=width - 1, epoch=0, start_ordinal=0, image_budget_audit=grain_audits.append
    )
    assert rejected.reason == "image_budget" and rejected.document is None
    assert grain_audits == [grain_audit]
    _check_isolated_encoder(hf, tmp_path, options, messages, prompt, full_audit=True)


def _check_isolated_encoder(hf, tmp_path, options, messages, prompt, *, full_audit):
    from titaninfra.recipes.action.portable import encoder_hashes, export_native_encoder

    hf.save_pretrained(tmp_path)
    export_native_encoder(tmp_path, family=FAMILY, expected=encoder_hashes(FAMILY))
    expected = [list(prompt.token_ids), [image.digest for image in prompt.multimodal]]
    if full_audit:
        expected.extend([prompt.receipt.options["image_budget"], [image.png for image in prompt.multimodal]])
    code = """
import json, sys
from pathlib import Path
sys.modules["titaninfra"] = sys.modules["torchtitan"] = None
sys.path.insert(0, str(Path.cwd()))
from encoding import load_encoder
options, messages, expected, full_audit = json.load(sys.stdin)
rendered = load_encoder(**options).render(messages)
actual = [list(rendered.token_ids), [image.digest for image in rendered.multimodal]]
if full_audit:
    actual.extend([rendered.receipt.options["image_budget"], [image.png for image in rendered.multimodal]])
assert json.loads(json.dumps(actual)) == expected
"""
    subprocess.run(
        [sys.executable, "-I", "-B", "-c", code],
        cwd=tmp_path,
        check=True,
        input=json.dumps([options, messages, expected, full_audit]),
        text=True,
        timeout=90,
    )
