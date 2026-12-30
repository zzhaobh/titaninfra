import hashlib
import json

import pytest
import torch
import torch.distributed.checkpoint as dcp
from safetensors.torch import load_file, save_file

from titaninfra.speculative import checkpoint
from titaninfra.rl import inkling2_draft_export as export
from titaninfra.rl.inkling2_draft import MINI_DRAFT_TENSOR_COUNT, _draft_shapes
from titaninfra.rl.inkling2_dspark import Inkling2DSparkDecoder


@pytest.fixture
def assets(monkeypatch, tmp_path):
    raw = tmp_path / "factory"
    raw.mkdir()
    config = {
        "model_type": "inkling2_loop",
        "text_config": {
            "hidden_size": 4,
            "num_hidden_layers": 24,
            "vocab_size": 16,
            "unpadded_vocab_size": 15,
            "final_logit_softcapping": 30.0,
            "rms_norm_eps": 1e-6,
            "loop_config": {
                "core_start": 6,
                "core_end": 18,
                "num_passes": 3,
                "gate_rank": 64,
                "is_varloop": False,
            },
        },
        "mtp_config": {
            "hidden_size": 4,
            "num_hidden_layers": 3,
            "num_attention_heads": 3,
            "num_key_value_heads": 1,
            "head_dim": 2,
            "intermediate_size": 8,
            "max_position_embeddings": 1024,
            "torch_dtype": "bfloat16",
            "q_bias": False,
            "o_bias": False,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "local_layer_ids": [0, 2],
            "sliding_window_size": 32,
            "block_size": 8,
            "markov_rank": 2,
            "markov_head_type": "rnn_hidden",
            "target_layer_ids": [5, 23, 41, 48],
        },
    }
    _, shapes = _draft_shapes(config)
    values = {
        name: (torch.zeros(shape) + (index + 1) / 32).to(torch.bfloat16)
        for index, (name, shape) in enumerate(shapes.items())
    }
    (raw / "config.json").write_text(json.dumps(config))
    save_file(values, raw / "mtp.safetensors")
    raw_config = (raw / "config.json").read_bytes()
    raw_weights = (raw / "mtp.safetensors").read_bytes()
    monkeypatch.setattr(export, "MINI_CONFIG_SHA256", hashlib.sha256(raw_config).hexdigest())
    monkeypatch.setattr(export, "MINI_DRAFT_SHA256", hashlib.sha256(raw_weights).hexdigest())
    model = Inkling2DSparkDecoder.from_raw(
        raw,
        expected_sha256=export.MINI_DRAFT_SHA256,
        expected_config_sha256=export.MINI_CONFIG_SHA256,
        device=torch.device("cpu"),
    )
    return raw, tmp_path / "published", model.state_dict()


def _receipt(policy=1, draft=1, *, recipe="d" * 64):
    return {
        "policy_version": policy,
        "draft_version": draft,
        "asset_sha256": export.MINI_DRAFT_SHA256,
        "recipe_sha256": recipe,
    }


def _publish(assets, receipt=None):
    raw, root, state = assets
    return export.publish_draft(root, raw, state, draft_receipt=receipt or _receipt(), model_sha256="e" * 64)


def _verify(path, manifest, **kwargs):
    return export.verify_draft_export(
        path,
        **(
            dict(
                expected_receipt=manifest["draft_receipt"],
                model_sha256="e" * 64,
                expected_manifest_sha256=manifest["manifest_sha256"],
            )
            | kwargs
        ),
    )


def test_export_round_trip_recombines_fusion_and_preserves_all_native_markov_weights(assets):
    raw, _, state = assets
    before = {path.name: path.read_bytes() for path in raw.iterdir()}
    state["fuse_weight"].fill_(0.75)
    state["markov_head.fuse_weight"].fill_(0.25)
    state["markov_head.rnn_proj.bias"].fill_(0.125)

    path, manifest = _publish(assets)

    assert _verify(path, manifest) == manifest
    assert (path / "config.json").read_bytes() == before["config.json"]
    payload = load_file(path / "mtp.safetensors")
    assert set(payload) == set(manifest["tensors"]) == set(state) - {"markov_head.fuse_weight"}
    assert len(payload) == MINI_DRAFT_TENSOR_COUNT == 54
    assert all(value.dtype == torch.bfloat16 for value in payload.values())
    assert not any("lm_head" in name or "embed_tokens" in name for name in payload)
    for name, value in payload.items():
        expected = state[name]
        if name == "fuse_weight":
            expected = torch.cat((expected, state["markov_head.fuse_weight"][None]), dim=0)
        assert torch.equal(value, expected.to(torch.bfloat16))
    assert before == {path.name: path.read_bytes() for path in raw.iterdir()}


def test_retry_and_policy_only_advance_are_immutable(assets):
    _, root, state = assets
    first, manifest = _publish(assets)
    stamp = first.stat()
    assert _publish(assets) == (first, manifest)
    assert (first.stat().st_ino, first.stat().st_mtime_ns) == (stamp.st_ino, stamp.st_mtime_ns)
    second, next_manifest = _publish(assets, _receipt(2, 1))
    assert second != first
    assert next_manifest["files"] == manifest["files"]
    assert next_manifest["manifest_sha256"] != manifest["manifest_sha256"]
    with pytest.raises(ValueError, match="stale"):
        _publish(assets)
    with pytest.raises(ValueError, match="stale"):
        _publish(assets, _receipt(3, 0))
    state["mask_embed"].fill_(3)
    with pytest.raises(ValueError, match="without advancing"):
        _publish(assets, _receipt(3, 1))
    assert not (root / "policy-3-draft-1").exists()
    third, latest = _publish(assets, _receipt(3, 2))
    assert _verify(third, latest) == latest
    assert latest["files"]["mtp.safetensors"] != manifest["files"]["mtp.safetensors"]


def test_rejects_identity_mismatches_and_tampering(assets):
    path, manifest = _publish(assets)
    with pytest.raises(ValueError, match="identity"):
        _verify(path, manifest, model_sha256="f" * 64)
    with pytest.raises(ValueError, match="identity"):
        _verify(path, manifest, expected_receipt=_receipt(recipe="b" * 64))
    with pytest.raises(ValueError, match="versions"):
        _verify(path, manifest, expected_receipt=_receipt(2, 1))
    with pytest.raises(ValueError, match="identity"):
        _publish(assets, _receipt(2, 2, recipe="b" * 64))

    weights = path / "mtp.safetensors"
    data = weights.read_bytes()
    modified = data[:-1] + bytes([data[-1] ^ 1])
    weights.write_bytes(modified)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        _verify(path, manifest)
    # A forged file digest still fails against the trusted outer manifest hash.
    forged = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    forged["files"]["mtp.safetensors"]["sha256"] = hashlib.sha256(modified).hexdigest()
    (path / "manifest.json").write_bytes(export._canonical_json(forged))
    with pytest.raises(ValueError, match="manifest SHA-256"):
        _verify(path, manifest)


def test_bad_state_or_failed_rename_never_exposes_partial_directory(monkeypatch, assets):
    raw, root, state = assets
    state["lm_head.weight"] = torch.zeros(2)
    with pytest.raises(ValueError, match="unexpected"):
        _publish(assets)
    del state["lm_head.weight"]

    def fail_rename(path, destination):
        assert {entry.name for entry in path.iterdir()} == {"config.json", "mtp.safetensors", "manifest.json"}
        assert not destination.exists()
        raise OSError("injected rename failure")

    with monkeypatch.context() as patch:
        patch.setattr(type(root), "rename", fail_rename)
        with pytest.raises(OSError, match="injected"):
            _publish(assets)
    assert {path.name for path in root.iterdir()} == {".draft.lock"}
    assert (raw / "mtp.safetensors").is_file()
    assert _publish(assets)[0].is_dir()


def test_target_identity_is_independent_of_inventory_order():
    files = {"config.json": "a" * 64, "tokenizer.json": "b" * 64, "model.safetensors": "c" * 64}
    digest = export.target_model_sha256(files)
    assert digest == export.target_model_sha256(dict(reversed(list(files.items()))))
    assert digest != export.target_model_sha256(files | {"tokenizer.json": "d" * 64})
    with pytest.raises(ValueError, match="target identity"):
        export.target_model_sha256({"config.json": "a" * 64, "tokenizer.json": "b" * 64, "mtp.safetensors": "c" * 64})


def _target_directory(path):
    path.mkdir()
    files = {
        "config.json": b'{"model_type":"inkling2_loop"}',
        "tokenizer.json": b'{"model":{}}',
        "tokenizer_config.json": b'{"add_bos_token":false}',
        "model-00001-of-00002.safetensors": b"first shard bytes",
        "model-00002-of-00002.safetensors": b"second shard bytes",
    }
    files["model.safetensors.index.json"] = json.dumps(
        {
            "weight_map": {
                "one": "model-00001-of-00002.safetensors",
                "two": "model-00001-of-00002.safetensors",
                "three": "model-00002-of-00002.safetensors",
            }
        }
    ).encode()
    for name, data in files.items():
        (path / name).write_bytes(data)
    return files


def test_snapshot_hash_covers_all_hf_assets_once_and_is_mount_independent(tmp_path, monkeypatch):
    a, b = tmp_path / "a", tmp_path / "b"
    files = _target_directory(a)
    _target_directory(b)
    visited = []
    original = checkpoint._file_receipt

    def counted(path, **kwargs):
        visited.append(path.name)
        return original(path, **kwargs)

    monkeypatch.setattr(checkpoint, "_file_receipt", counted)
    expected = export.target_model_sha256(
        {name: hashlib.sha256(content).hexdigest() for name, content in files.items()}
    )
    assert export.hash_target_snapshot(a) == expected
    assert sorted(visited) == sorted(set(files) - {"model.safetensors.index.json"})
    assert export.hash_target_snapshot(b) == expected
    (b / "tokenizer_config.json").write_text('{"add_bos_token":true}')
    assert export.hash_target_snapshot(b) != expected


@pytest.mark.parametrize("shard", ["../other.safetensors", "/absolute.safetensors", "mtp.safetensors"])
def test_snapshot_hash_rejects_nonlocal_or_draft_shard_names(tmp_path, shard):
    converted = tmp_path / "converted"
    _target_directory(converted)
    (converted / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"weight": shard}}))
    with pytest.raises(ValueError, match="local HF weight shard"):
        export.hash_target_snapshot(converted)


def test_snapshot_hash_rejects_symlink_and_changes_during_hash(tmp_path, monkeypatch):
    converted = tmp_path / "converted"
    _target_directory(converted)
    tokenizer = converted / "tokenizer_config.json"
    tokenizer.unlink()
    tokenizer.symlink_to(converted / "tokenizer.json")
    with pytest.raises(ValueError, match="regular"):
        export.hash_target_snapshot(converted)
    tokenizer.unlink()
    tokenizer.write_text("{}")
    original = checkpoint._file_receipt

    def mutate(path, **kwargs):
        result = original(path, **kwargs)
        if path == tokenizer:
            path.write_text('{"changed":true}')
        return result

    monkeypatch.setattr(checkpoint, "_file_receipt", mutate)
    with pytest.raises(ValueError, match="changed during hashing"):
        export.hash_target_snapshot(converted)


def test_restored_dcp_exports_same_bytes_in_fresh_attempt(assets, tmp_path):
    raw, _, state = assets
    state["markov_head.fuse_weight"].fill_(0.231)
    original_path, original_manifest = _publish(assets)
    checkpoint = tmp_path / "dcp"
    dcp.save({"decoder": state}, checkpoint_id=checkpoint)
    restored = {name: torch.empty_like(state[name]) for name in reversed(state)}
    dcp.load({"decoder": restored}, checkpoint_id=checkpoint)

    restored_path, restored_manifest = _publish((raw, tmp_path / "fresh-attempt", restored))

    assert restored_manifest == original_manifest
    for name in ("config.json", "mtp.safetensors", "manifest.json"):
        assert (restored_path / name).read_bytes() == (original_path / name).read_bytes()
