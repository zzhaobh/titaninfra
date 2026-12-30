"""Use an independent Mini draft with the native Base SFT tokenizer and optimizer."""

import hashlib
import json
from pathlib import Path

import pytest
import torch

from recipes.inkling2_mini import sft
from tests import test_mtp_import_boundary as fixture
from tests.conftest import make_test_train_config
from titaninfra.config import DistMuonConfig, MTPConfig
from titaninfra.config._inkling2 import MODEL_FLAVORS
from titaninfra.config.mtp import validate_mtp, validate_mtp_assets
from titaninfra.data.inkling2_base import EOS, PAD, RECIPE, SPECIAL
from titaninfra.engine.inkling2_mtp import SupervisedDraft
from titaninfra.speculative import checkpoint, draft
from titaninfra.speculative.binding import bind_draft_optimizer


def _write(path: Path, fields: dict) -> None:
    path.write_text(json.dumps(fields))


@pytest.fixture(scope="module")
def raw_assets(tmp_path_factory):
    """Keep real Mini input and output widths, using small attention and FFN projections."""
    shape = MODEL_FLAVORS["Mini"]
    root = tmp_path_factory.mktemp("detached")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(fixture, "_VOCAB", shape.vocab_size)
        pins = fixture._write_assets(root)
    path = root / "config.json"
    config = json.loads(path.read_bytes())
    config["text_config"].update(unpadded_vocab_size=shape.output_vocab_size, eos_token_id=200006, pad_token_id=199999)
    _write(path, dict(config, eos_token_id=200006, pad_token_id=199999))
    pins["MINI_CONFIG_SHA256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    # A misplaced tokenizer read from this directory fails, even though its decoder is usable.
    (root / "tokenizer_config.json").write_text("draft only")
    return root, pins


@pytest.fixture
def train(raw_assets, tmp_path, monkeypatch):
    raw, pins = raw_assets
    for name, pin in pins.items():
        monkeypatch.setattr(checkpoint, name, pin)
        monkeypatch.setattr(draft, name, pin)
    model, profile = tmp_path / "base", tmp_path / "sft"
    model.mkdir()
    profile.mkdir()
    text = json.loads((raw / "config.json").read_bytes())["text_config"]
    ids = {"eos_token_id": EOS, "pad_token_id": PAD}
    _write(model / "config.json", dict(model_type="inkling2_loop", text_config=text | ids, **ids))
    tokenizer = {"eos_token": SPECIAL[EOS], "pad_token": SPECIAL[PAD]}
    _write(model / "tokenizer_config.json", tokenizer)
    _write(profile / "tokenizer_config.json", dict(tokenizer, message_recipe=RECIPE))
    for root in (model, profile):
        _write(root / "generation_config.json", ids)
        _write(root / "special_tokens_map.json", tokenizer)
        _write(root / "tokenizer.json", {"model": "Base"})
        _write(root / "processor_config.json", {"image_token": SPECIAL[200054]})
    return sft.train.model_copy(update={
        "initial_load_path": str(model), "tokenizer_path": str(profile),
        "mtp": MTPConfig(raw_model_path=str(raw)),
    })


def test_native_base_uses_its_own_profile_and_the_detached_decoder(train, raw_assets):
    raw, pins = raw_assets
    assert train.initial_load_in_hf and not (Path(train.initial_load_path) / "mtp.safetensors").exists()
    assert train.mtp.raw_model_path == str(raw)
    assert train.local_batch_size == 2 and train.uses_grain
    before = train.model_dump_json()
    validate_mtp(sft.model, train, train.mtp, streams=sft.streams)
    validate_mtp_assets(train.mtp, train=train, hf_ckpt_path=str(raw))
    binding = bind_draft_optimizer(train.mtp, train.optimizer)
    assert isinstance(binding.optimizer, DistMuonConfig)
    assert binding.optimizer.lr == binding.optimizer.muon_lr == train.mtp.lr
    runtime = SupervisedDraft(train.mtp, optimizer=binding.optimizer, grain=True)
    runtime.initialize(torch.device("cpu"))
    assert runtime.receipt(0) == {
        "asset_sha256": pins["MINI_DRAFT_SHA256"],
        "policy_version": 0, "draft_version": 0, "recipe_sha256": binding.recipe_sha256,
    }
    assert all(p.dtype == torch.float32 for p in runtime.draft.decoder.parameters())
    assert train.model_dump_json() == before


@pytest.mark.parametrize("key", ["vocab_size", "unpadded_vocab_size", "hidden_size", "num_hidden_layers", "loop_config"])
def test_shared_draft_geometry_is_checked_on_the_actual_target(train, key):
    target = Path(train.initial_load_path) / "config.json"
    config = json.loads(target.read_bytes())
    config["text_config"][key] = 1
    _write(target, config)
    fallback = train.model_copy(update={"initial_load_path": None, "initial_load_in_hf": False})
    with pytest.raises(ValueError, match=f"text_config.{key}"):
        validate_mtp_assets(train.mtp, train=fallback, hf_ckpt_path=train.initial_load_path)


@pytest.mark.parametrize("filename", [
    "chat_template.jinja", "tokenizer.json", "generation_config.json", "processor_config.json", "special_tokens_map.json",
])
def test_profile_cannot_import_chat_or_replace_a_base_asset(train, filename):
    (Path(train.tokenizer_path) / filename).write_text("{}")
    with pytest.raises(ValueError, match=filename):
        validate_mtp_assets(train.mtp, train=train)


@pytest.mark.parametrize("changes", [
    {"message_recipe": "inkling2-base/geometry3k-v1"},
    {"eos_token": SPECIAL[200006], "pad_token": SPECIAL[EOS]},
    {"chat_template": "Chat"},
])
def test_profile_keeps_original_base_markers_and_sft_format(train, changes):
    path = Path(train.tokenizer_path) / "tokenizer_config.json"
    _write(path, json.loads(path.read_bytes()) | changes)
    with pytest.raises(ValueError, match="target tokenizer"):
        validate_mtp_assets(train.mtp, train=train)


def test_chat_stop_cannot_replace_base_eos(train):
    path = Path(train.initial_load_path) / "generation_config.json"
    _write(path, {"eos_token_id": 200006, "pad_token_id": 199999})
    with pytest.raises(ValueError, match="EOS/PAD"):
        validate_mtp_assets(train.mtp, train=train)


def test_base_profile_does_not_make_the_draft_a_student_model(train):
    wrong = train.model_copy(update={"initial_load_path": train.mtp.raw_model_path})
    with pytest.raises(ValueError, match="Base target"):
        validate_mtp_assets(wrong.mtp, train=wrong)


def test_wrong_draft_release_fails_before_loading_the_target(train, monkeypatch):
    monkeypatch.setattr(checkpoint, "MINI_CONFIG_SHA256", "0" * 64)
    validate_mtp_assets(train.mtp)  # The standalone header inspector remains usable for offline fixtures.
    with pytest.raises(ValueError, match="config SHA-256"):
        validate_mtp_assets(train.mtp, train=train)
    with pytest.raises(ValueError, match="mtp_config"):
        validate_mtp_assets(MTPConfig(raw_model_path=train.initial_load_path), train=train)


def test_dcp_restore_does_not_reopen_a_missing_base_profile(train, tmp_path):
    resumed = train.model_copy(update={
        "initial_load_path": str(tmp_path / "dcp"), "initial_load_in_hf": False,
        "tokenizer_path": str(tmp_path / "offline"),
    })
    validate_mtp_assets(resumed.mtp, train=resumed, hf_ckpt_path=train.initial_load_path)


def test_final_grain_hf_export_keeps_full_dcp_restore(train, tmp_path):
    export = train.model_copy(update={"last_save_model_only": True, "last_save_in_hf": True})
    validate_mtp(sft.model, export, export.mtp, streams=sft.streams)
    assert export.logging.checkpoint.interval == train.logging.checkpoint.interval
    assert export.async_checkpoint == "disabled"
    partial = export.model_copy(update={
        "initial_load_path": str(tmp_path / "step-5"), "initial_load_in_hf": False, "initial_load_model_only": True,
    })
    with pytest.raises(ValueError, match="full DCP"):
        validate_mtp(sft.model, partial, partial.mtp, streams=sft.streams)


@pytest.mark.parametrize("hf", [True, False])
def test_preload_still_requires_full_dcp(hf):
    mtp = MTPConfig(raw_model_path="/draft")
    train = make_test_train_config(data_loading="full_preload", mtp=mtp, last_save_model_only=True, last_save_in_hf=hf)
    with pytest.raises(ValueError, match="full DCP"):
        validate_mtp(sft.model, train, mtp)
