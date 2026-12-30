"""Exercise the serializable worker factory with the real Moonshot tokenizer."""

import json
import pickle
import shutil
from contextlib import closing
from pathlib import Path

import pytest

from tests.test_grain_kimi_pipeline import (
    CHAT,
    LOSS_VOCAB,
    ROOT,
    THINKING,
    chain,
    chat_oracle,
    chat_row,
    check,
    check_rgb,
    encode,
    images,
)
from titaninfra.config import StreamConfig
from titaninfra.data.grain_kimi_tokenizer import KimiProcessor, kimi_tokenizer_files
from titaninfra.data.grain_loader import GrainLoader


@pytest.mark.parametrize("messages", [False, True], ids=["native-text", "thinking-images"])
def test_kimi_worker_round_trip(tmp_path, messages):
    opts = dict(stream_id="kimi", tokenizer_name="kimi_vl", add_bos_eos=not messages)
    if messages:
        _, media = images(tmp_path)
        row = chat_row(media, ["a.png", "b.png"], "四")
        ids, labels = chat_oracle(row, (2, 3))
        parquet = next(chain(tmp_path, row))
        stream = StreamConfig(local=str(parquet), **opts, **CHAT, family=THINKING)
    else:
        row = {"text": "甲 123 甲 456"}
        ids = labels = [163584, *encode(row["text"]), 163585]
        path = tmp_path / "doc.jsonl"
        path.write_text(json.dumps(row) + "\n")
        stream = StreamConfig(local=str(path), **opts, pack_strategy="full_sample")
    factory = KimiProcessor(str(ROOT), messages)
    restored = pickle.loads(pickle.dumps(factory))
    assert restored == factory
    native = KimiProcessor(str(ROOT), False)()
    assert native.encode("A", add_bos=False, add_eos=False) == encode("A")
    cfg = GrainLoader.Config(
        streams=[stream],
        processors=[restored],
        asset_files=[kimi_tokenizer_files(ROOT)],
        label_vocab_size=LOSS_VOCAB,
        pad_id=163838,
        weighted=True,
        steps=1,
        shuffle=False,
    ).for_validation(-1)
    with closing(
        cfg.build(
            dp_world_size=1,
            dp_rank=0,
            tokenizer=native,
            vision_processor=None,
            max_context_length=128,
            num_tokens_per_microbatch=128,
        )
    ) as dl:
        (batch,) = list(dl)
    check(batch, ids, labels, 128)
    if messages:
        assert batch.model_kwargs["grid_thw"].tolist() == [[1, 2, 4], [1, 6, 2]]
        check_rgb(batch, [[255, 0, 0]] * 8 + [[0, 0, 255]] * 12)
        assert labels[-1] == 163586


def test_kimi_local_assets(tmp_path):
    names = ("tiktoken.model", "tokenization_moonshot.py", "tokenizer_config.json")
    for name in names:
        shutil.copyfile(ROOT / name, tmp_path / name)
    assert tuple(Path(f).name for f in kimi_tokenizer_files(tmp_path)) == names
    template = tmp_path / "chat_template.jinja"
    template.write_text("template")
    assert kimi_tokenizer_files(tmp_path)[-1] == str(template.resolve())
    alternate = tmp_path / "vocab.txt"
    alternate.write_text("a")
    with pytest.raises(ValueError, match="conflicting"):
        KimiProcessor(str(tmp_path), False)()
    alternate.unlink()
    cfg = tmp_path / names[2]
    data = json.loads(cfg.read_bytes())
    data["auto_map"]["AutoTokenizer"][0] = "external--tokenization_moonshot.TikTokenTokenizer"
    cfg.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="audited"):
        KimiProcessor(str(tmp_path), True)()
    shutil.copyfile(ROOT / names[2], cfg)
    (tmp_path / names[1]).write_text("raise AssertionError('must not execute')")
    with pytest.raises(ValueError, match="audited"):
        KimiProcessor(str(tmp_path), True)()
    (tmp_path / names[0]).unlink()
    with pytest.raises(ValueError, match="tiktoken.model"):
        kimi_tokenizer_files(tmp_path)
