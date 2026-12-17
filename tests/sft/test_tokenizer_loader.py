"""Local ByteLevel preservation and HF routing."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from titaninfra.data.sft_utils import load_tokenizer


def test_deepseek_v3_preserves_spaces():
    path = Path("tests/fixtures/tokenizers/deepseek_v3")
    with patch("transformers.AutoTokenizer.from_pretrained") as auto:
        tok = load_tokenizer(path, trust_remote_code=True)
        auto.assert_not_called()
    text = "What is 2+2?"
    ids = tok.encode(text, add_special_tokens=False)
    assert tok.convert_ids_to_tokens(ids)[1:3] == ["Ġis", "Ġ"]
    assert tok.decode(ids) == text


@pytest.mark.parametrize(("name", "kind"), [
    ("LlamaTokenizerFast", "Metaspace"),
    ("Qwen2Tokenizer", "ByteLevel"),
    ("TokenizersBackend", "ByteLevel"),
])
def test_auto_routing(tmp_path, name, kind):
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": name}))
    (tmp_path / "tokenizer.json").write_text(json.dumps({
        "model": {"type": "BPE"}, "pre_tokenizer": {"type": kind},
    }))
    with patch("transformers.AutoTokenizer.from_pretrained") as auto:
        assert load_tokenizer(tmp_path, trust_remote_code=True) is auto.return_value
        auto.assert_called_once_with(tmp_path, trust_remote_code=True)


def test_hub_kwargs():
    with patch("transformers.AutoTokenizer.from_pretrained") as auto:
        load_tokenizer("org/model", revision="pinned", trust_remote_code=False)
        auto.assert_called_once_with("org/model", revision="pinned", trust_remote_code=False)


def test_corrupt_tokenizer(tmp_path):
    (tmp_path / "tokenizer.json").write_text("{")
    with patch("transformers.AutoTokenizer.from_pretrained") as auto:
        with pytest.raises(json.JSONDecodeError):
            load_tokenizer(tmp_path)
        auto.assert_not_called()
