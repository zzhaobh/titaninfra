"""Import a private decoder into a fresh Grain model and resume only through DCP."""

import hashlib
import shutil
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed.checkpoint as dcp
from safetensors.torch import load_file
from torch import nn

from tests.conftest import make_test_train_config
from tests.grain_train_support import recipe
from tests.rl.test_inkling2_draft_taps import _Backbone
from tests.test_live_hf_export import _read_export, _write_source
from tests.test_mtp_import_boundary import _HIDDEN, _VOCAB, _update, _write_assets
from tests.test_mtp_matrix import _config
from titaninfra.checkpointing.grain import Selection, _check_draft_header, select
from titaninfra.config import MTPConfig
from titaninfra.config.mtp import validate_mtp, validate_mtp_assets
from titaninfra.engine.inkling2_mtp import SupervisedDraft, warm_start_grain_draft
from titaninfra.speculative import checkpoint, draft
from titaninfra.speculative.binding import bind_draft_optimizer
from titaninfra.utils.resume import CheckpointSetup


def _target():
    # Preserve the 48 native visits and four real 2304-wide taps. Only the
    # target blocks, inner draft widths and vocabulary are reduced.
    model = _Backbone()
    model.tok_embeddings = nn.Embedding(_VOCAB, _HIDDEN)
    model.embed_norm = nn.RMSNorm(_HIDDEN)
    model.lm_head = nn.Linear(_HIDDEN, _VOCAB, bias=False)
    return model


def _runtime(config, *, saved=None):
    binding = bind_draft_optimizer(config, _config(), saved=saved)
    runtime = SupervisedDraft(config, optimizer=binding.optimizer, grain=True)
    runtime.initialize(torch.device("cpu"))
    assert runtime.draft.identity == binding.recipe_sha256
    return runtime


@pytest.fixture(scope="module")
def pretraining(tmp_path_factory):
    root = tmp_path_factory.mktemp("pretraining")
    raw = root / "factory"
    raw.mkdir()
    with torch.random.fork_rng(devices=[]), pytest.MonkeyPatch.context() as patch:
        torch.random.default_generator.manual_seed(41)
        pins = _write_assets(raw)
        for module in (checkpoint, draft):
            for key, value in pins.items():
                patch.setattr(module, key, value)
        patch.setattr(
            checkpoint,
            "_FACTORY",
            {
                "config_sha256": pins["MINI_CONFIG_SHA256"],
                "mtp_sha256": pins["MINI_DRAFT_SHA256"],
            },
        )
        model = _target()
        producer = _runtime(MTPConfig(raw_model_path=str(raw), anchor_chunk_size=4))
        _update(model, producer, 0)
        slots = producer.state_dict()["dist_muon"]
        for suffix in (".momentum_buffer", ".exp_avg"):
            assert any(value.any() for key, value in slots.items() if key.endswith(suffix))

        # The reduced target uses the same names on disk and in memory.
        # Keep its real tensors and both HF shards in the authenticated pair.
        output = root / "weights"
        output.mkdir()
        _write_source(output / "hf", model.state_dict())
        shutil.copyfile(raw / "config.json", output / "hf" / "config.json")
        manifest = checkpoint.save_sft_draft_for_hf(output / "draft", producer, hf_path=output / "hf", step=1)
        assert manifest["schema_version"] == 2 and manifest["artifact"] == "decoder_only"
        assert manifest["policy_version"] == manifest["draft_version"] == 1
        assert {p.name for p in (output / "draft").iterdir()} == {"manifest.json", "decoder.safetensors"}
        assert not list(output.rglob("*.distcp"))
        yield raw, output, manifest


@pytest.fixture
def pair(tmp_path, pretraining):
    raw, source, manifest = pretraining
    output = shutil.copytree(source, tmp_path / "seed")
    config = MTPConfig(
        raw_model_path=str(raw),
        anchor_chunk_size=4,
        lr=0.0007,
        warm_start_path=str(output / "draft"),
        warm_start_manifest_sha256=manifest["manifest_sha256"],
    )
    setup = CheckpointSetup("checkpoints", str(tmp_path), str(output / "hf"), True)
    train = recipe(
        optimizer=_config(), mtp=config, steps=2, initial_load_path=setup.initial_load_path, initial_load_in_hf=True
    )
    choice = select(train, setup)
    assert choice.hf and choice.model_only and not choice.info
    return config, choice


def _engine(runtime, step=0):
    return SimpleNamespace(mini_draft=runtime, num_completed_steps=step)


def _assert_exact(runtime, expected):
    actual = runtime.state_dict()
    assert actual.keys() == expected.keys()
    for key in ("versions", "identity", "decoder"):
        torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)
    assert actual["optimizer_contract"] == expected["optimizer_contract"]
    slots = actual["dist_muon"]
    assert slots.keys() == expected["dist_muon"].keys()
    for key, value in slots.items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(value, expected["dist_muon"][key], atol=0, rtol=0)
        else:
            assert value == expected["dist_muon"][key]


def test_warm_start_requires_grain_for_supervised_training(pair):
    from recipes.inkling2_mini import sft

    config, choice = pair
    train = sft.train.model_copy(
        update={
            "mtp": config,
            "initial_load_path": str(choice.path),
            "tokenizer_path": str(choice.path),
        }
    )
    validate_mtp(sft.model, train, config, streams=sft.streams)
    validate_mtp_assets(config, train=train)
    preload = make_test_train_config(
        data_loading="full_preload", local_batch_size=1, mtp=config, async_checkpoint="disabled"
    )
    with pytest.raises(ValueError, match="warm start requires Grain"):
        validate_mtp(sft.model, preload, config, streams=sft.streams)
    with pytest.raises(ValueError, match="transfer requires Grain"):
        SupervisedDraft(config, grain=False)


def test_fresh_hf_import_then_exact_restart_without_seed(pair, tmp_path):
    config, choice = pair
    target = _target()
    state = target.state_dict()
    dcp.load(state, storage_reader=dcp.HuggingFaceStorageReader(str(choice.path)), no_dist=True)
    target.load_state_dict(state, strict=True)
    torch.testing.assert_close(target.state_dict(), _read_export(choice.path), rtol=0, atol=0)
    runtime = _runtime(config)
    original = deepcopy(runtime.state_dict())
    before = torch.get_rng_state()
    warm_start_grain_draft(_engine(runtime), choice, loaded=True)
    assert torch.equal(torch.get_rng_state(), before)
    decoder = load_file(Path(config.warm_start_path) / "decoder.safetensors")
    imported = {name.removeprefix("decoder."): value for name, value in decoder.items()}
    assert not torch.equal(original["decoder"]["markov_head.hidden_out.bias"], imported["markov_head.hidden_out.bias"])
    _assert_exact(runtime, {**original, "decoder": imported})
    assert runtime.receipt(0)["draft_version"] == 0
    assert all(not v.any() for k, v in original["dist_muon"].items() if k.startswith("state."))

    _update(target, runtime, 0)
    saved = deepcopy(runtime.state_dict())
    assert saved["versions"].tolist() == [1, 1]
    assert not torch.equal(saved["decoder"]["markov_head.hidden_out.bias"], imported["markov_head.hidden_out.bias"])
    info = {"step": 1, "schedule": {"inkling2_mtp": runtime.draft.identity}}
    _check_draft_header(saved, info)
    step = tmp_path / "step-1"
    dcp.save({"inkling2_mtp": runtime}, checkpoint_id=step, no_dist=True)
    _update(target, runtime, 1)

    # The factory remains available. The prior stage and its entire HF
    # snapshot may disappear after the first SFT commit.
    (tmp_path / "seed").rename(tmp_path / "offline")
    resumed = _runtime(config, saved=runtime.draft.identity)
    dcp.load({"inkling2_mtp": resumed}, checkpoint_id=step, no_dist=True)
    warm_start_grain_draft(_engine(resumed, 1), Selection(path=step, info=info), loaded=True)
    _assert_exact(resumed, saved)
    _update(target, resumed, 1)
    _assert_exact(resumed, runtime.state_dict())

    wrong = config.model_copy(update={"warm_start_manifest_sha256": "0" * 64})
    with pytest.raises(ValueError, match="exact resume"):
        bind_draft_optimizer(wrong, _config(), saved=runtime.draft.identity)
    with pytest.raises(ValueError, match="recipe"):
        _runtime(wrong).load_state_dict(saved)


@pytest.mark.parametrize("fault", ["not_loaded", "scratch", "dcp", "full", "stepped"])
def test_only_fresh_hf_model_load_can_import(pair, fault):
    config, choice = pair
    runtime = _runtime(config)
    if fault == "scratch":
        choice = Selection()
    elif fault == "dcp":
        choice = replace(choice, hf=False)
    elif fault == "full":
        choice = replace(choice, model_only=False)
    engine = _engine(runtime, int(fault == "stepped"))
    before = deepcopy(runtime.draft.decoder.state_dict())
    with pytest.raises(ValueError, match="fresh HF target"):
        warm_start_grain_draft(engine, choice, loaded=fault != "not_loaded")
    torch.testing.assert_close(runtime.draft.decoder.state_dict(), before, rtol=0, atol=0)


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("target", "target snapshot differs"),
        ("pin", "manifest SHA-256 differs"),
        ("decoder", "weights SHA-256 differs"),
        ("momentum", "pristine private DistMuon"),
        ("duplicate", "already applied"),
    ],
)
def test_handoff_faults_fail_before_copying_a_decoder(pair, fault, reason):
    config, choice = pair
    if fault == "target":
        (choice.path / "tokenizer_config.json").write_bytes(b'{"eos_token_id": 123}')
    elif fault == "pin":
        config = config.model_copy(update={"warm_start_manifest_sha256": "0" * 64})
    elif fault == "decoder":
        path = Path(config.warm_start_path) / "decoder.safetensors"
        with path.open("ab") as stream:
            stream.write(b"!")
    runtime = _runtime(config)
    if fault == "duplicate":
        runtime.warm_start(choice.path)
    elif fault == "momentum":
        matrix, _ = runtime.draft.optimizer.optimizers
        next(iter(matrix.state.values()))["momentum_buffer"].fill_(1)
    before = deepcopy(runtime.draft.decoder.state_dict())
    with pytest.raises(ValueError, match=reason):
        runtime.warm_start(choice.path)
    torch.testing.assert_close(runtime.draft.decoder.state_dict(), before, rtol=0, atol=0)


def test_legacy_rl_handoff_cannot_seed_grain(pair, tmp_path):
    config, choice = pair
    producer = SupervisedDraft(MTPConfig(raw_model_path=config.raw_model_path), grain=True)
    producer.initialize(torch.device("cpu"))
    legacy = producer.draft
    sum(p.sum() for p in legacy.decoder.parameters()).backward()
    legacy.optimizer.step()
    target = checkpoint.hash_target_snapshot(choice.path)
    source = {
        "target_snapshot_sha256": target,
        "target_rank_state_sha256": {str(rank): "a" * 64 for rank in range(8)},
        "request_id": "offline",
        "rollouts_sha256": "b" * 64,
        "verified_sft_record_sha256": "c" * 64,
    }
    path = tmp_path / "legacy"
    manifest = checkpoint.save_sft_draft(path, legacy, source=source, step=1)
    assert manifest["schema_version"] == 1
    pin = hashlib.sha256((path / "manifest.json").read_bytes()).hexdigest()
    assert pin == manifest["manifest_sha256"]
    # A valid historical handoff remains readable via the existing reader.
    legacy_config = config.model_copy(update={"warm_start_path": str(path), "warm_start_manifest_sha256": pin})
    runtime = _runtime(legacy_config)
    before = deepcopy(runtime.draft.decoder.state_dict())
    with pytest.raises(ValueError, match="schema-2 decoder-only"):
        runtime.warm_start(choice.path)
    torch.testing.assert_close(runtime.draft.decoder.state_dict(), before, rtol=0, atol=0)
    fresh = _runtime(legacy_config)
    checkpoint.warm_start_sft_draft(path, fresh.draft, manifest_sha256=pin, target_snapshot_sha256=target)
    torch.testing.assert_close(fresh.draft.decoder.state_dict(), legacy.decoder.state_dict(), rtol=0, atol=0)
