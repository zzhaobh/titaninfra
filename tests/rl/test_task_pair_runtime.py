"""Check controller-to-worker input identity and checkpoint resolution."""

import asyncio
import dataclasses
import json

import pytest

from examples.rl.kimi_vlm_grpo import build_config
from titaninfra.rl import RLConfig


def _snapshot(root):
    root.mkdir()
    (root / "config.json").write_text("{}")
    (root / "tokenizer_config.json").write_text('{"eos_token": "a"}')
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "a.safetensors"}}))
    (root / "a.safetensors").write_bytes(b"1234")
    return str(root)


@pytest.mark.parametrize("asset", ["config.json", "tokenizer_config.json", "a.safetensors"])
def test_workers_reject_input_drift_before_build(tmp_path, asset):
    from titaninfra.rl.task_pair import bind_task_pair

    path = _snapshot(tmp_path / "hf")
    binding = bind_task_pair(build_config(), path, tmp_path)
    record = json.loads((tmp_path / "task_pair.json").read_text())
    assert record["digest"] == binding.digest
    assert record["content"]["sample_ids"]
    assert len(record["content"]["runtime_identity"]["asset_sha256"]["a.safetensors"]) == 64
    assert binding.verify() == binding.digest
    (tmp_path / "hf" / asset).write_bytes(b"9876")
    with pytest.raises(ValueError, match="task pair"):
        binding.verify()


def test_task_digest_binds_mesh_but_not_attempt_or_mount(tmp_path):
    from titaninfra.rl.task_pair import bind_task_pair

    cfg = build_config()
    left = bind_task_pair(cfg, _snapshot(tmp_path / "a"))
    right = bind_task_pair(cfg, _snapshot(tmp_path / "b"))
    assert left.digest == right.digest
    changed = cfg.model_dump()
    changed["model"].update(dp_replicate=2, dp_shard=2)
    changed["resources"].update(trainer_gpus=4, device_ids=None)
    cfg2 = RLConfig(**changed)
    assert bind_task_pair(cfg2, right.path).digest != left.digest
    with pytest.raises(ValueError, match="task pair"):
        dataclasses.replace(left, config=cfg2).verify()


def test_task_digest_binds_explicit_rollout_document_cap(tmp_path):
    from titaninfra.rl.task_pair import bind_task_pair

    config = build_config()
    path = _snapshot(tmp_path / "hf")
    data = config.model_dump()
    assert "max_num_documents" not in data
    baseline = bind_task_pair(config, path, tmp_path)
    record = json.loads((tmp_path / "task_pair.json").read_text())
    assert "max_num_documents" not in record["content"]["runtime_identity"]
    capped = RLConfig(**data, max_num_documents=1)
    assert bind_task_pair(capped, path).digest != baseline.digest
    with pytest.raises(ValueError, match="task pair"):
        baseline.verify(config=capped)


def test_custom_grid_compatible_rubric_preserves_nonstandard_environments():
    from titaninfra.rl.task_pair import resolve_task_pair

    data = build_config().model_dump()
    data["environment"].update(
        dataset="titaninfra.rl.gym.image_qa:image_lookup_dataset",
        factory="titaninfra.rl.gym.image_qa:ImageLookupEnv",
        max_turns=2,
        require_session_score=True,
    )
    assert resolve_task_pair(RLConfig(**data)) is None


def test_pair_digest_follows_real_factory_to_trainer(tmp_path):
    from titaninfra.rl.runtime.monarch import TrainerServiceFactory
    from titaninfra.rl.task_pair import bind_task_pair

    cfg = build_config()
    path = _snapshot(tmp_path / "a")
    binding = bind_task_pair(cfg, path)
    factory = TrainerServiceFactory(cfg, path, task_binding=binding)
    service = factory.build()
    assert service._task_pair_digest == binding.digest
    with pytest.raises(ValueError, match="task pair"):
        dataclasses.replace(factory, task_binding=dataclasses.replace(binding, digest="0" * 64)).build()


def test_driver_binds_restore_target_before_spawning(tmp_path):
    from titaninfra.rl.checkpoint_integrity import CheckpointIntegrityError, build_checkpoint_integrity
    from titaninfra.rl.runtime.monarch import _bound_checkpoint_step

    data = build_config().model_dump()
    data["train"].update(ckpt_subdir=str(tmp_path / "ckpt"))
    cfg = RLConfig(**data)
    digest = "1" * 64
    assert _bound_checkpoint_step(cfg, digest) == 0
    step = tmp_path / "ckpt" / "step-1"
    step.mkdir(parents=True)
    (step / ".metadata").write_bytes(b"saved")
    (step / "__0_0.distcp").write_bytes(b"weights")
    sidecar = dict(
        schema_version=1,
        state="committed",
        policy_version=1,
        task_pair_digest=digest,
        checkpoint_integrity=build_checkpoint_integrity(step),
    )
    (step / "rl_state.json").write_text(json.dumps(sidecar))
    assert _bound_checkpoint_step(cfg, digest) == 1
    (tmp_path / "ckpt" / "step-2").mkdir()
    with pytest.raises(CheckpointIntegrityError):
        _bound_checkpoint_step(cfg, digest)


@pytest.mark.parametrize("fault", [None, "inventory", "version", "partial", "previous", "stale", "empty", "missing"])
def test_restored_publication_is_verified_and_retained(tmp_path, fault):
    from types import SimpleNamespace

    from titaninfra.rl.runtime.monarch import _record_restored_policy
    from titaninfra.rl.types import WeightVerification

    state = dict(
        policy_version=2,
        step_serial=3,
        data_cursor=12,
        task_pair_digest="d" * 64,
        weight_verification={"verification_mode": "full", "inventory_sha256": "a" * 64},
    )
    proof = WeightVerification(
        policy_version=2,
        previous_policy_version=0,
        weight_version="2",
        checksum_count=3,
        changed=1,
        unchanged=2,
        changed_keys=("w",),
        added=(),
        removed=(),
        inventory_sha256="a" * 64,
        total_tensor_count=3,
        last_full_verified_version=2,
    )
    receipt = SimpleNamespace(policy_version=2, weight_version="2", num_generators=1, channel_workers=())
    calls = []

    async def probe(version):
        calls.append(version)
        if fault == "missing":
            return None
        return SimpleNamespace(
            policy_version=1 if fault == "stale" else version,
            token_ids=() if fault == "empty" else (91,),
            request_id="rl-probe-v2-1",
        )

    changes = {
        "inventory": {"inventory_sha256": "b" * 64},
        "version": {"policy_version": 1},
        "partial": {"checksum_count": 2},
        "previous": {"previous_policy_version": 1},
    }

    def run():
        candidate = dataclasses.replace(proof, **changes.get(fault, {}))
        asyncio.run(_record_restored_policy(tmp_path, state, receipt, candidate, 1, probe=probe))

    if fault:
        with pytest.raises(ValueError, match="restored"):
            run()
        assert calls == ([] if fault in changes else [2])
        assert not (tmp_path / "restored_policy.json").exists()
    else:
        run()
        assert calls == [2]
        saved = json.loads((tmp_path / "restored_policy.json").read_text())
        assert saved["replicas"][0]["probe"] == {"policy_version": 2, "request_id": "rl-probe-v2-1", "token_ids": [91]}
        assert saved["policy_version"] == 2
        assert saved["replicas"][0]["inventory_sha256"] == "a" * 64
        assert saved["step_serial"] == 3 and saved["data_cursor"] == 12


def test_bound_restore_uses_same_integrity_budget_for_source_and_copy(monkeypatch, tmp_path):
    from titaninfra.rl import checkpoint_integrity
    from titaninfra.rl.runtime.monarch import _bound_checkpoint_step

    data = build_config().model_dump()
    source = tmp_path / "source"
    step = source / "step-1"
    step.mkdir(parents=True)
    (step / ".metadata").write_bytes(b"metadata")
    for rank in range(8):
        (step / f"__{rank}_0.distcp").write_bytes(bytes([rank]))
    (step / "rl_state.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "state": "committed",
                "policy_version": 1,
                "task_pair_digest": "1" * 64,
                "checkpoint_integrity": checkpoint_integrity.build_checkpoint_integrity(step),
            }
        )
    )
    data["train"].update(ckpt_subdir=str(tmp_path / "new"), resume_from=str(source))
    data["resources"]["checkpoint_hash_workers"] = 6
    config = RLConfig(**data)
    calls = []

    scan = checkpoint_integrity._receipt_files

    def observe(path, *args, **options):
        calls.append((path == step, options.get("copy_to") is not None, options["hash_workers"]))
        return scan(path, *args, **options)

    monkeypatch.setattr(checkpoint_integrity, "_receipt_files", observe)
    assert _bound_checkpoint_step(config, "1" * 64) == 1
    assert calls == [(True, True, 6), (False, False, 6)]
