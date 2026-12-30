"""Exercise Grain text, interleaved documents and HF messages on the same assets."""

import os
import pickle
from pathlib import Path
from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast

from tests.test_grain_documents import jpeg
from titaninfra.config import ResolutionPolicy, StreamConfig
from titaninfra.config._grain_inputs import GrainInputs
from titaninfra.data.grain_documents import process_window
from titaninfra.data.grain_processors import Processor, Text, _Qwen3EosOnly, processor_for, tokenizer_assets
from titaninfra.data.grain_sources import RawRow
from titaninfra.data.grain_workers import processor_key

_VISION = GrainInputs("qwen3_5", "qwen3_5")
_MARKERS = ("<|vision_start|>", "<|image_pad|>", "<|vision_end|>")


@pytest.fixture(scope="module", params=["qwen3-vl-structure", "qwen35-35b"])
def assets(request):
    if request.param == "qwen35-35b":
        explicit = os.environ.get("QWEN35_35B_CKPT")
        root = Path(explicit or "/root/torch216/models/Qwen3.5-35B-A3B")
        if not explicit and not root.is_dir():
            pytest.skip("Qwen3.5-35B-A3B checkpoint not mounted")
    else:
        # download_all.py pins Qwen3-VL here. It only exercises the common interface.
        root = Path(__file__).parent / "fixtures/tokenizers/qwen3_5"
        if not (root / "tokenizer.json").is_file():
            pytest.skip("Qwen3-VL tokenizer fixture missing")
    files, hf = tokenizer_assets(_VISION, root)
    assert hf.bos_token is hf.bos_token_id is None
    assert hf.eos_token == "<|im_end|>" and hf.eos_token_id is not None
    if request.param == "qwen35-35b":
        assert (hf.pad_token_id, hf.eos_token_id) == (248044, 248046)
        assert tuple(hf.backend_tokenizer.token_to_id(t) for t in _MARKERS) == (248053, 248056, 248054)
    return root, files, hf


def test_text_preserves_marker_and_cursor_contracts(assets):
    root, _, hf = assets
    stream = StreamConfig(local="input.jsonl", add_bos_eos=True)
    expected = hf.encode("hello", add_special_tokens=False)
    for inputs in (GrainInputs("qwen3_5"), _VISION):
        plain = processor_for(stream, inputs, root)()
        assert processor_key(plain) == processor_key(_Qwen3EosOnly(hf))
        assert plain.encode("hello", add_bos=True, add_eos=True) == [*expected, hf.eos_token_id]
        assert plain.encode("hello", add_bos=False, add_eos=False) == expected
        raw = processor_for(stream.model_copy(update={"add_bos_eos": False}), inputs, root)()
        assert processor_key(raw) == processor_key(Text(hf))


def test_ordinary_text_label_at_inkling_image_id():
    # Exercise the same vocabulary collision even on hosts with only the smaller VL fixture.
    backend = Tokenizer(models.WordLevel({"<unk>": 0, "ordinary": 200054}, unk_token="<unk>"))
    hf = SimpleNamespace(backend_tokenizer=backend, bos_token_id=None, eos_token_id=248046)
    cfg = StreamConfig(local="text.jsonl", family="qwen3_5", add_bos_eos=True)
    row = RawRow("data", 0, {"text": "ordinary"})
    (outcome,) = process_window([row], cfg, _Qwen3EosOnly(hf), seq_len=16, epoch=0, start_ordinal=0)
    assert outcome.document == [(200054, 200054), (248046, 248046)]


def test_inkling_grain_text_still_excludes_reserved_image_placeholder():
    root = Path(__file__).parent / "fixtures/tokenizers/inkling2_loop"
    if not (root / "tokenizer.json").is_file():
        pytest.skip("Inkling tokenizer fixture missing")
    cfg = StreamConfig(local="text.jsonl", family="inkling2_loop", add_bos_eos=True)
    text = processor_for(cfg, GrainInputs("inkling2_loop", "loop"), root)()
    row = RawRow("data", 0, {"text": "<|unused_200054|>"})
    (outcome,) = process_window([row], cfg, text, seq_len=16, epoch=0, start_ordinal=0)
    assert outcome.reason == "invalid_sample" and outcome.document is None


@pytest.mark.parametrize("markers", [True, False])
def test_interleaved_text_has_one_document_boundary_and_masked_image(assets, markers):
    root, _, hf = assets
    cfg = StreamConfig(
        local="visual.parquet", data_type="text", pack_strategy="full_sample", add_bos_eos=markers,
        family="qwen3_5", tokenizer_name="qwen3_5", resolution_policy=ResolutionPolicy(min_pixels=1024),
    )
    factory = processor_for(cfg, _VISION, root)
    text = factory()
    assert processor_key(text) == processor_key(pickle.loads(pickle.dumps(factory))())
    assert processor_key(text) != processor_key(Processor(str(root), False, "qwen3_5", markers)())
    assert (text.bos_id, text.eos_id) == (None, hf.eos_token_id)
    assert text.get_vocab() == hf.get_vocab()
    start, pad, end = (text.backend_tokenizer.token_to_id(token) for token in _MARKERS)
    row = RawRow("data", 0, dict(text_segments=["first", "last"], image_positions=[1], images=[jpeg("red")]))
    (outcome,) = process_window([row], cfg, text, seq_len=512, epoch=0, start_ordinal=0)
    assert outcome.reason is None
    doc = outcome.document
    (grid,) = doc.images[1]
    pads = grid[0] * grid[1] * grid[2] // 4
    assert pads > 0
    expected = [(t, t) for t in hf.encode("first", add_special_tokens=False)]
    expected += [(start, -100), *[(pad, -100)] * pads, (end, -100)]
    expected += [(t, t) for t in hf.encode("last", add_special_tokens=False)]
    if markers:
        expected.append((hf.eos_token_id, hf.eos_token_id))
    assert doc.tokens == expected


def test_messages_keep_local_template_and_processor_identity(assets):
    root, files, hf = assets
    stream = StreamConfig(local="sft.parquet", data_type="messages", resolution_policy=ResolutionPolicy())
    messages = processor_for(stream, _VISION, root)()
    key = processor_key(hf)
    assert type(messages) is PreTrainedTokenizerFast and processor_key(messages) == key
    template = root / "chat_template.jinja"
    if template.is_file():
        assert str(template) in files and messages.chat_template == template.read_text()
    turn = [{"type": "image"}, {"type": "text", "text": "What is shown?"}]
    rendered = messages.apply_chat_template(
        [{"role": "user", "content": turn}, {"role": "assistant", "content": "Red."}], tokenize=False,
    )
    assert "".join(_MARKERS) in rendered and "Red.<|im_end|>" in rendered
    messages.chat_template += " "
    assert processor_key(messages) != key


def test_only_an_absent_bos_is_optional(monkeypatch):
    backend = Tokenizer(models.WordLevel({"a": 0, "<eos>": 1}, unk_token="a"))
    hf = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<eos>")
    monkeypatch.setattr(PreTrainedTokenizerFast, "from_pretrained", lambda *args, **kwargs: hf)
    with pytest.raises(ValueError, match="missing BOS/EOS"):
        Processor("unused", False, family="other")()
    for family in ("qwen3", "qwen2_5", "qwen3_5"):
        plain = Processor("unused", False, family)()
        assert plain.encode("a", add_bos=True, add_eos=True) == [0, 1]
    factory = Processor("unused", False, "qwen3_5")
    hf.bos_token = "a"
    assert processor_key(factory()) == processor_key(Text(hf))
    with monkeypatch.context() as patch:
        patch.setattr(type(hf), "bos_token_id", None, raising=False)
        with pytest.raises(ValueError, match="missing BOS/EOS"):
            factory()
    hf.bos_token = hf.eos_token = None
    for call in (factory, factory.interleaved):
        with pytest.raises(ValueError, match="missing BOS/EOS"):
            call()
