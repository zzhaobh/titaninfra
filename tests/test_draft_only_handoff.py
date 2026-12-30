"""A frozen HF target authorizes a decoder-only handoff, never a training resume."""

import hashlib
import json
import logging
import os
from copy import deepcopy
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import safetensors
import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file

from tests.rl.test_inkling2_mtp_checkpoint import _assert_equal_state
from tests.rl.test_mtp_draft_replicas import _policy, _row
from tests.test_mtp_matrix import _config, _decoder
from tests.test_mtp_sft_export import _assets
from tests.test_speculative_restore import _advance
from titaninfra.checkpointing.grain import Selection
from titaninfra.config import DSparkConfig
from titaninfra.engine.inkling2_mtp import SupervisedDraft, warm_start_grain_draft
from titaninfra.speculative import checkpoint
from titaninfra.speculative.binding import bind_draft_optimizer
from titaninfra.speculative.dspark import Inkling2DSparkDecoder


def _target(path, *, capture=None):
    _assets(path)
    values = _policy().state_dict()
    save_file(values, path / "model.safetensors")
    index = {"weight_map": dict.fromkeys(values, "model.safetensors")}
    (path / "model.safetensors.index.json").write_text(json.dumps(index))
    return checkpoint.hash_target_snapshot(path, capture=capture)


def _read_target(path):
    target = _policy().requires_grad_(False).eval()
    target.load_state_dict(load_file(path / "model.safetensors"), strict=True)
    return target


def _supervised(*, matrix=False, frozen=True, **options):
    config = DSparkConfig(raw_model_path="/factory", draft_only=frozen, **options)
    optimizer = bind_draft_optimizer(config, _config()).optimizer if matrix else None
    owner = SupervisedDraft(config, optimizer=optimizer, grain=True)
    with patch.object(Inkling2DSparkDecoder, "from_raw", return_value=_decoder()):
        owner.initialize(torch.device("cpu"))
    return owner


def _consumer(path, digest, **options):
    return _supervised(warm_start_path=str(path), warm_start_manifest_sha256=digest, **options)


def _warm_start(owner, hf, pin, *, inventory=None):
    engine = SimpleNamespace(
        mini_draft=owner,
        draft_only=True,
        draft_target_sha256=pin,
        num_completed_steps=0,
        draft_target_inventory=inventory,
    )
    selection = Selection(path=hf, hf=True, model_only=True)
    warm_start_grain_draft(engine, selection, loaded=True)


def _save(path, owner, hf, pin, *, consumed=2, inventory=None):
    return checkpoint.save_draft_only_for_hf(
        path, owner, hf_path=hf, target_snapshot_sha256=pin, consumed_steps=consumed, target_inventory=inventory
    )


def _load(path, runtime, hf, pin, digest):
    return checkpoint.warm_start_draft_only(
        path, runtime, hf_path=hf, target_snapshot_sha256=pin, manifest_sha256=digest
    )


def test_local_inventory_reads_target_once_but_rechecks_storage_at_each_boundary(tmp_path):
    hf, export = tmp_path / "hf", tmp_path / "draft"
    inventory = {}
    shard = hf / "model.safetensors"
    with (
        patch.object(checkpoint, "_file_receipt", wraps=checkpoint._file_receipt) as hashed,
        patch.object(safetensors, "safe_open", wraps=safetensors.safe_open) as opened,
    ):
        pin = _target(hf, capture=inventory)
        assert inventory["files"].keys() == inventory["stamps"].keys()
        assert len(inventory["files"][shard.name]) == 64
        assert inventory["stamps"][shard.name] == checkpoint._stamp(shard)
        assert checkpoint.target_model_sha256(inventory["files"]) == pin
        assert sum(call.args[0] == shard for call in hashed.call_args_list) == 1
        target = _read_target(hf)
        owner = _supervised()
        _advance(owner.draft, target, [1, 7, 3])
        hashed.reset_mock()
        opened.reset_mock()
        checkpoint.verify_target_inventory(hf, target_inventory=inventory, expected_sha256=pin)
        saved = _save(export, owner, hf, pin, consumed=1, inventory=inventory)
        consumer = _consumer(export, saved["manifest_sha256"])
        _warm_start(consumer, hf, pin, inventory=inventory)
        _assert_equal_state(consumer.draft.decoder.state_dict(), owner.draft.decoder.state_dict())
        assert sum(call.args[0] == shard for call in opened.call_args_list) == 3
        assert not any(call.args[0].parent == hf for call in hashed.call_args_list)
        assert saved["source"] == {"target_snapshot_sha256": pin}

        # A plain or reconstructed inventory cannot authorize skipped reads.
        plain = {name: inventory[name] for name in ("files", "stamps")}
        for untrusted in (None, plain, deepcopy(inventory)):
            hashed.reset_mock()
            checkpoint.verify_target_inventory(hf, target_inventory=untrusted, expected_sha256=pin)
            assert sum(call.args[0] == shard for call in hashed.call_args_list) == 1


def test_failed_or_partial_hash_cannot_seed_a_local_inventory(tmp_path):
    hf, capture = tmp_path / "hf", {}
    pin = _target(hf)
    with pytest.raises(ValueError, match="empty dict"):
        checkpoint.hash_target_snapshot(hf, capture={"files": {}})
    save_file({"unindexed": torch.ones(1)}, hf / "extra.safetensors")
    with pytest.raises(ValueError, match="inventory"):
        checkpoint.hash_target_snapshot(hf, capture=capture)
    assert not capture
    (hf / "extra.safetensors").unlink()

    def raced(files):
        (hf / "tokenizer.json").write_text('{"changed":true}')
        return pin

    with patch.object(checkpoint, "target_model_sha256", side_effect=raced), pytest.raises(ValueError, match="changed"):
        checkpoint.hash_target_snapshot(hf, capture=capture)
    assert not capture


@pytest.mark.parametrize("fault", ["replace", "mtime", "weight", "asset", "unindexed", "dcp", "files", "stamps"])
def test_frozen_target_inventory_must_still_match_at_publication(tmp_path, fault):
    hf, export, inventory = tmp_path / "hf", tmp_path / "draft", {}
    pin = _target(hf, capture=inventory)
    owner = _supervised()
    _advance(owner.draft, _read_target(hf), [2, 3, 5])
    shard = hf / "model.safetensors"
    if fault == "replace":
        copy = tmp_path / "copy"
        copy.write_bytes(shard.read_bytes())
        copy.replace(shard)
    elif fault == "mtime":
        stamp = shard.stat()
        os.utime(shard, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 1_000_000_000))
    elif fault == "weight":
        values = {name: tensor.clone() for name, tensor in load_file(shard).items()}
        values["lm_head.weight"][0, 0] += 1
        save_file(values, shard)
    elif fault == "asset":
        (hf / "tokenizer_config.json").write_text('{"changed":true}')
    elif fault == "unindexed":
        save_file({"new": torch.ones(1)}, hf / "extra.safetensors")
    elif fault == "dcp":
        (hf / "__0_0.distcp").write_bytes(b"unpublished")
    elif fault == "files":
        inventory["files"][shard.name] = "e" * 64
    else:
        inventory["stamps"][shard.name] = (0,) * 5
    with pytest.raises(ValueError):
        _save(export, owner, hf, pin, consumed=1, inventory=inventory)
    assert not export.exists() and not list(tmp_path.glob(".sft-draft-*"))


def test_index_digest_is_recomputed_even_if_filesystem_stamps_appear_unchanged(tmp_path):
    hf, inventory = tmp_path / "hf", {}
    pin = _target(hf, capture=inventory)
    index = hf / "model.safetensors.index.json"
    original = inventory["stamps"][index.name]
    data = index.read_text()
    index.write_text(data.replace(" ", "\t", 1))
    assert index.read_text() != data
    identity = checkpoint._identity

    def stale(info):
        return original if (info.st_dev, info.st_ino) == original[:2] else identity(info)

    with patch.object(checkpoint, "_identity", side_effect=stale), pytest.raises(ValueError, match="verified"):
        checkpoint.verify_target_inventory(hf, target_inventory=inventory, expected_sha256=pin)


@pytest.mark.parametrize("matrix", [False, True], ids=["AdamW", "DistMuon"])
def test_frozen_decoder_survives_relocation_with_fresh_private_optimizer(tmp_path, matrix):
    hf, export = tmp_path / "hf", tmp_path / "draft"
    pin = _target(hf)
    target = _read_target(hf)
    owner = _supervised(matrix=matrix)
    draft = owner.draft
    _advance(draft, target, [1, 4, 7, 2])
    _advance(draft, target, [9])  # Consumed data, no private update.
    with patch.object(draft.optimizer, "state_dict", side_effect=AssertionError("must not serialize optimizer")):
        saved = _save(export, owner, hf, pin)
    assert saved["schema_version"] == 3 and saved["artifact"] == "draft_only"
    assert (saved["policy_version"], saved["consumed_steps"], saved["draft_version"]) == (0, 2, 1)
    assert saved["source"] == {"target_snapshot_sha256": pin}
    assert saved["recipe_sha256"] == draft.identity
    assert {p.name for p in export.iterdir()} == {"manifest.json", "decoder.safetensors"}
    payload = (export / "manifest.json").read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    assert json.loads(payload) | {"manifest_sha256": digest} == saved
    expected = {f"decoder.{k}": v for k, v in draft.decoder.state_dict().items()}
    _assert_equal_state(load_file(export / "decoder.safetensors"), expected)
    assert saved["tensors"].keys() == expected.keys()
    with pytest.raises(FileExistsError):
        _save(export, owner, hf, pin)

    relocated = hf.rename(tmp_path / "relocated")
    consumer = _consumer(export, digest, matrix=matrix)
    fresh = consumer.draft
    initial = deepcopy(fresh.state_dict())
    assert fresh.identity != draft.identity
    _warm_start(consumer, relocated, pin)
    initial["decoder"] = draft.decoder.state_dict()
    _assert_equal_state(fresh.state_dict(), initial)
    assert fresh.receipt(0)["draft_version"] == 0
    _advance(fresh, _read_target(relocated), [3, 7, 5])
    assert fresh.receipt(0)["draft_version"] == 1

    # The next handoff has a new source pin. Only the compatibility
    # check of a decoder-only transfer may ignore that difference.
    second = tmp_path / "second"
    published = _save(second, consumer, relocated, pin, consumed=1)
    assert published["recipe_sha256"] == saved["recipe_sha256"]
    next_digest = published["manifest_sha256"]
    assert next_digest != digest
    next_owner = _consumer(second, next_digest, matrix=matrix)
    assert len({draft.identity, fresh.identity, next_owner.draft.identity}) == 3
    pristine = deepcopy(next_owner.state_dict())
    _warm_start(next_owner, relocated, pin)
    pristine["decoder"] = fresh.decoder.state_dict()
    _assert_equal_state(next_owner.state_dict(), pristine)
    with pytest.raises(ValueError, match="recipe"):
        _consumer(second, next_digest, matrix=matrix).load_state_dict(consumer.state_dict())
    assert pin == checkpoint.hash_target_snapshot(relocated)
    _assert_equal_state(_read_target(relocated).state_dict(), target.state_dict())


def test_offline_transfer_checks_the_configured_pin_path_and_other_training_fields(tmp_path):
    hf, export = tmp_path / "hf", tmp_path / "draft"
    pin = _target(hf)
    owner = _supervised()
    _advance(owner.draft, _read_target(hf), [1, 2, 3])
    digest = _save(export, owner, hf, pin, consumed=1)["manifest_sha256"]
    for invalid in (_supervised(), _consumer(export, "e" * 64), _consumer(tmp_path / "other", digest)):
        with pytest.raises(ValueError, match="configured path or manifest pin"):
            _load(export, invalid.draft, hf, pin, digest)
        assert invalid.draft.failed
    with pytest.raises(ValueError, match="manifest SHA-256"):
        _warm_start(_consumer(export, "f" * 64), hf, pin)
    for changed in ({"lr": 0.01}, {"anchors_per_microbatch": 3}, {"mtp_scale": 0.5}):
        with pytest.raises(ValueError, match="recipe"):
            _warm_start(_consumer(export, digest, **changed), hf, pin)


def test_only_committed_nonempty_frozen_steps_can_publish(tmp_path):
    hf, export = tmp_path / "hf", tmp_path / "draft"
    pin = _target(hf)
    target = _read_target(hf)
    owner = _supervised()
    _advance(owner.draft, target, [2])
    with pytest.raises(ValueError, match="positive updates"):
        _save(export, owner, hf, pin)
    owner.draft.update_rows(target, lambda: [_row([1, 3, 2], seed=16)], expected_version=0)
    with pytest.raises(RuntimeError, match="committed"):
        _save(export, owner, hf, pin)
    owner.commit(0)
    for consumed in (True, 0, -1, 1.0):
        with pytest.raises(ValueError, match="consumed"):
            _save(export, owner, hf, pin, consumed=consumed)
    with pytest.raises(ValueError, match="outside"):
        _save(hf / "draft", owner, hf, pin)
    owner.draft.policy_version = 1
    with pytest.raises(RuntimeError, match="committed"):
        _save(export, owner, hf, pin)
    owner.draft.policy_version = 0
    owner.draft.version = 2
    with pytest.raises(ValueError, match="optimizer"):
        _save(export, owner, hf, pin)
    owner.abort()
    with pytest.raises(RuntimeError, match="committed"):
        _save(export, owner, hf, pin)
    assert not export.exists() and not (hf / "draft").exists()


def test_changed_target_aborts_publication_and_cannot_be_rebound_on_load(tmp_path):
    hf, export = tmp_path / "hf", tmp_path / "draft"
    pin = _target(hf)
    owner = _supervised()
    _advance(owner.draft, _read_target(hf), [2, 3])
    digest = _save(export, owner, hf, pin, consumed=1)["manifest_sha256"]
    target = _read_target(hf)
    with torch.no_grad():
        target.lm_head.weight[0, 0].add_(1)
    save_file(target.state_dict(), hf / "model.safetensors")
    changed = checkpoint.hash_target_snapshot(hf)
    assert pin != changed
    with pytest.raises(ValueError, match="frozen HF"):
        _save(tmp_path / "bad", owner, hf, pin)
    assert {p.name for p in tmp_path.iterdir()} == {"hf", "draft"}
    for candidate in (pin, changed):
        fresh = _consumer(export, digest).draft
        with pytest.raises(ValueError, match="target"):
            _load(export, fresh, hf, candidate, digest)
        assert fresh.failed


def test_joint_and_frozen_artifacts_and_optimizer_identities_cannot_mix(tmp_path, caplog):
    hf, export = tmp_path / "hf", tmp_path / "draft"
    pin = _target(hf)
    target = _read_target(hf)
    owner = _supervised()
    _advance(owner.draft, target, [2, 3, 8])
    digest = _save(export, owner, hf, pin, consumed=1)["manifest_sha256"]
    for fresh in (_consumer(export, digest, frozen=False).draft, _consumer(export, digest, matrix=True).draft):
        with pytest.raises(ValueError, match="recipe"):
            _load(export, fresh, hf, pin, digest)
        assert fresh.failed
    joint = _supervised(frozen=False)
    with pytest.raises(ValueError, match="schema"):
        checkpoint.warm_start_sft_draft(export, joint.draft, target_snapshot_sha256=pin, manifest_sha256=digest)
    with pytest.raises(ValueError, match="frozen training recipe"):
        _save(tmp_path / "bad", joint, hf, pin)
    _advance(joint.draft, target, [1, 2, 4])
    path = tmp_path / "joint"
    with (
        caplog.at_level(logging.INFO, logger=checkpoint.__name__),
        patch.object(checkpoint, "perf_counter", side_effect=[1.0, 2.5, 2.75]),
    ):
        saved = checkpoint.save_sft_draft_for_hf(path, joint, hf_path=hf, step=1)
    assert caplog.messages.count("HF draft export target_snapshot_s=1.500 draft_write_s=0.250") == 1
    assert saved["schema_version"] == 2 and not {"target_snapshot_s", "draft_write_s"}.intersection(saved)
    with pytest.raises(ValueError, match="schema"):
        _warm_start(_consumer(path, saved["manifest_sha256"]), hf, pin)


@pytest.mark.parametrize("fault", ["policy_version", "consumed_steps", "draft_version", "recipe_sha256", "tensor"])
def test_rehashed_manifest_cannot_hide_invalid_counts_or_a_changed_tensor(tmp_path, fault):
    hf, export = tmp_path / "hf", tmp_path / "draft"
    pin = _target(hf)
    owner = _supervised()
    _advance(owner.draft, _read_target(hf), [1, 2, 3])
    saved = _save(export, owner, hf, pin, consumed=1)
    saved.pop("manifest_sha256")
    if fault == "tensor":
        next(iter(saved["tensors"].values()))["sha256"] = "0" * 64
    else:
        saved[fault] = {"policy_version": 1, "consumed_steps": 0, "draft_version": 0, "recipe_sha256": "b" * 64}[fault]
    data = json.dumps(saved, sort_keys=True, separators=(",", ":")).encode() + b"\n"
    (export / "manifest.json").write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    fresh = _consumer(export, digest).draft
    before = deepcopy(fresh.decoder.state_dict())
    with pytest.raises(ValueError):
        _load(export, fresh, hf, pin, digest)
    _assert_equal_state(fresh.decoder.state_dict(), before)
    with pytest.raises(RuntimeError, match="committed"):
        fresh.receipt(0)


def _worker(rank, rendezvous, root, pin, parent_inventory):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=rendezvous, timeout=timedelta(seconds=30))
    try:
        hf, export = root / "hf", root / "draft"
        owner = _supervised()
        owner.draft.update_rows(_read_target(hf), lambda: [_row([1, 5, 8] if rank else [2], seed=rank)], 0)
        owner.commit(0)
        with pytest.raises(ValueError, match="disagreement"):
            _save(export, owner, hf, pin, consumed=rank + 1)
        with (
            patch.object(checkpoint, "_target_snapshot", wraps=checkpoint._target_snapshot) as reader,
            patch.object(checkpoint, "_file_receipt", wraps=checkpoint._file_receipt) as hashed,
        ):
            saved = _save(export, owner, hf, pin, consumed=1, inventory=parent_inventory)
            assert reader.call_count == int(rank == 0)
            assert sum(call.args[0] == hf / "model.safetensors" for call in hashed.call_args_list) == int(rank == 0)
        # Rank 0 has already loaded its copy when the rank 1 readback fails.
        fresh = _consumer(export, saved["manifest_sha256"]).draft
        original = checkpoint._warm_start_readback

        def readback(*args, **kwargs):
            if rank == 1:
                raise ValueError("readback fault")
            return original(*args, **kwargs)

        with (
            patch.object(checkpoint, "_warm_start_readback", readback),
            pytest.raises(ValueError, match="readback fault"),
        ):
            _load(export, fresh, hf, pin, saved["manifest_sha256"])
        assert fresh.failed
        with pytest.raises(RuntimeError, match="committed"):
            fresh.state_dict()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="requires Gloo")
def test_two_ranks_agree_before_publication_and_discard_partial_loads(tmp_path):
    from tests.rl.test_inkling2_draft_distributed import _run_gloo

    inventory = {}
    pin = _target(tmp_path / "hf", capture=inventory)
    _run_gloo(tmp_path, _worker, tmp_path, pin, inventory)
