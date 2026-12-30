"""Live Mini Base SFT exports must bind the serving tokenizer before hashing the HF target."""

import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from titaninfra.data import inkling2_base as base

_CONFIG = "tokenizer_config.json"
_TRAINING = "inkling2-base/geometry3k-shared-v3"
_SERVING = "inkling2-base/geometry3k-v1"


def _json(fields: dict) -> bytes:
    return (json.dumps(fields, indent=2, ensure_ascii=False) + "\n").encode()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _inventory(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): _sha(p.read_bytes()) for p in root.rglob("*") if p.is_file()}


@pytest.fixture
def assets(tmp_path, monkeypatch):
    """Use a tiny release with independently pinned raw, training and serving profiles."""
    source, training = tmp_path / "base", tmp_path / "shared-v3"
    training.mkdir()
    (source / "tiktoken").mkdir(parents=True)
    tokenizer = {"vocabulary": "小", "eos_token": "<|endoftext|>", "pad_token": "<|unused|>"}
    ids = {"eos_token_id": 199999, "pad_token_id": 199998}
    files = {
        _CONFIG: _json(tokenizer),
        "tokenizer.json": _json({"model": "Base"}),
        "generation_config.json": _json(ids),
        "special_tokens_map.json": _json(tokenizer),
        "processor_config.json": _json({"image_token": "<|unused_200054|>"}),
    }
    for name, data in files.items():
        (source / name).write_bytes(data)
        (training / name).write_bytes(data)
    (training / _CONFIG).write_bytes(_json(dict(tokenizer, message_recipe=_TRAINING)))
    (source / "config.json").write_bytes(_json(dict(ids, text_config=ids)))
    (source / "tiktoken/tokenizer.model").write_bytes(b"Base vocabulary")
    serving = _json(dict(tokenizer, message_recipe=_SERVING))
    pins = _inventory(source)
    monkeypatch.setattr(base, "RAW_TOKENIZER_CONFIG", pins[_CONFIG])
    monkeypatch.setattr(base, "FLOAT_CONFIG", pins["config.json"])
    monkeypatch.setattr(base, "TOKENIZER_MODEL", pins["tiktoken/tokenizer.model"])
    monkeypatch.setattr(base, "ASSETS", {name: pins[name] for name in files} | {_CONFIG: _sha(serving)})
    return source, training, serving


def test_live_writer_binds_serving_profile_before_draft_hash(assets, tmp_path):
    import torch
    from safetensors.torch import load_file, save_file

    from tests.test_mtp_sft_export import _export_fixture
    from titaninfra.checkpointing.hf import export_live_hf
    from titaninfra.models import load_model_spec
    from titaninfra.speculative.checkpoint import hash_target_snapshot

    source, training, serving = assets
    cfg = load_model_spec("inkling2_loop", "debugmodel")
    model = cfg.build()
    model.init_states()
    adapter = model.state_dict_adapter_cls(cfg, str(training))
    save_file(adapter.to_hf(model.state_dict()), source / "model.safetensors")
    before = _inventory(source), _inventory(training)
    with torch.no_grad():
        model.message_query.fill_(0.625)
    hf = tmp_path / "hf"
    engine = SimpleNamespace(model_parts=[model], state_dict_adapter=adapter)
    export_live_hf(engine, hf_path=hf, source=source, dtype="bfloat16")
    assert (hf / _CONFIG).read_bytes() == serving
    assert (source / _CONFIG).read_bytes() != serving != (training / _CONFIG).read_bytes()
    assert before == (_inventory(source), _inventory(training))
    for name in before[0].keys() - {_CONFIG, "model.safetensors"}:
        assert (hf / name).read_bytes() == (source / name).read_bytes()
    key = "model.language_model.message_input.query"
    index = json.loads((hf / "model.safetensors.index.json").read_bytes())["weight_map"]
    assert torch.equal(load_file(hf / index[key])[key], model.message_query)
    _export_fixture(tmp_path)
    identity = json.loads((tmp_path / "draft/manifest.json").read_bytes())["source"]["target_snapshot_sha256"]
    assert identity == hash_target_snapshot(hf)
    (hf / _CONFIG).write_bytes((training / _CONFIG).read_bytes())
    assert identity != hash_target_snapshot(hf)


@pytest.mark.parametrize(
    "side,name",
    [
        ("hf", "config.json"),
        ("hf", "generation_config.json"),
        ("hf", _CONFIG),
        ("hf", "tokenizer.json"),
        ("hf", "tiktoken/tokenizer.model"),
        ("hf", "chat_template.jinja"),
        ("training", "processor_config.json"),
        ("training", "special_tokens_map.json"),
        ("training", "added_tokens.json"),
        ("training", "chat_template.jinja"),
    ],
)
def test_wrong_or_chat_asset_never_partially_rewrites_staging(assets, tmp_path, side, name):
    source, training, _ = assets
    hf = shutil.copytree(source, tmp_path / "hf")
    root = hf if side == "hf" else training
    (root / name).write_bytes(_json({"eos_token_id": 200006, "pad_token_id": 199999}))
    before = _inventory(tmp_path)
    with pytest.raises(ValueError, match=Path(name).name):
        base.finalize_base_sft_export(hf, tokenizer_path=training)
    assert before == _inventory(tmp_path)


@pytest.mark.parametrize(
    "changes",
    [
        {"message_recipe": _SERVING},
        {"message_recipe": "inkling2-base/other"},
        {"eos_token": "<|content_model_end_sampling|>", "pad_token": "<|endoftext|>"},
        {"chat_template": "Chat"},
    ],
)
def test_no_relabeling_of_mismatched_training_profile(assets, tmp_path, changes):
    source, training, _ = assets
    hf = shutil.copytree(source, tmp_path / "hf")
    active = training / _CONFIG
    active.write_bytes(_json(json.loads(active.read_bytes()) | changes))
    with pytest.raises(ValueError, match="Mini Base SFT"):
        base.finalize_base_sft_export(hf, tokenizer_path=training)
    assert _inventory(source) == _inventory(hf)


@pytest.mark.parametrize(
    "side,name",
    [
        ("hf", _CONFIG),
        ("training", _CONFIG),
        ("hf", "config.json"),
        ("training", "generation_config.json"),
    ],
)
def test_missing_assets_rejected_before_serving(assets, tmp_path, side, name):
    source, training, _ = assets
    hf = shutil.copytree(source, tmp_path / "hf")
    root = hf if side == "hf" else training
    (root / name).unlink()
    before = _inventory(tmp_path)
    with pytest.raises(ValueError):
        base.finalize_base_sft_export(hf, tokenizer_path=training)
    assert before == _inventory(tmp_path)


@pytest.mark.parametrize("side", ["hf", "training"])
def test_symlinked_tokenizer_rejected(assets, tmp_path, side):
    source, training, _ = assets
    hf = shutil.copytree(source, tmp_path / "hf")
    target = (hf if side == "hf" else training) / _CONFIG
    original = target.rename(tmp_path / "original.json")
    target.symlink_to(original)
    with pytest.raises(ValueError, match=_CONFIG):
        base.finalize_base_sft_export(hf, tokenizer_path=training)
    assert target.is_symlink()


def test_wrong_serving_digest_keeps_source_and_target_unchanged(assets, tmp_path, monkeypatch):
    source, training, _ = assets
    hf = shutil.copytree(source, tmp_path / "hf")
    monkeypatch.setitem(base.ASSETS, _CONFIG, "0" * 64)
    before = _inventory(tmp_path)
    with pytest.raises(ValueError, match="serving tokenizer_config"):
        base.finalize_base_sft_export(hf, tokenizer_path=training)
    assert before == _inventory(tmp_path)


@pytest.mark.parametrize("mode", ["raw", "chat", "debug", "no_profile"])
def test_ordinary_conversion_keeps_profile(assets, tmp_path, mode):
    source, _, _ = assets
    if mode == "chat":
        (source / _CONFIG).write_bytes(_json({"eos_token": "<|content_model_end_sampling|>", "chat_template": "Chat"}))
        (source / "chat_template.jinja").write_text("Chat")
    if mode == "debug":
        (source / _CONFIG).unlink()
    hf = shutil.copytree(source, tmp_path / "hf")
    before = _inventory(tmp_path)
    base.finalize_base_sft_export(hf, tokenizer_path=None if mode == "no_profile" else source)
    assert before == _inventory(tmp_path)
