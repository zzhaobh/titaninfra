"""Check controller-to-worker input identity and checkpoint resolution."""

import asyncio
import dataclasses
import hashlib
import json

import pytest

from examples.rl.kimi_vlm_grpo import build_config
from tests.conftest import _MUON_DEFAULTS
from tests.rl.public_config_fixtures import _train
from titaninfra.config import RLConfig


def _legacy_train_fields(train):
    """Recreate the old on-disk fields independently of task-pair serialization."""
    data = train.model_dump(mode="json")
    optimizer = data.pop("optimizer")
    scheduler = data.pop("scheduler")
    data.update(
        optimizer_name=optimizer.pop("name"),
        optimizer_implementation=optimizer.pop("implementation"),
        optimizer_state_dtype=optimizer.pop("state_dtype"),
        lr_decay_type=scheduler.pop("name"),
    )
    return data | optimizer | scheduler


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


def test_task_digest_binds_ratio_and_resolved_warmup(tmp_path):
    from titaninfra.rl.task_pair import bind_task_pair

    data = build_config().model_dump()
    del data["train"]["scheduler"]["warmup_steps"]
    data["train"]["scheduler"]["warmup_ratio"] = 0.5
    data["train"]["steps"] = 2
    config = RLConfig(**data)
    binding = bind_task_pair(config, _snapshot(tmp_path / "hf"), tmp_path)
    saved = json.loads((tmp_path / "task_pair.json").read_text())
    optimization = saved["content"]["runtime_identity"]["optimization"]
    assert optimization["warmup_ratio"] == 0.5 and optimization["warmup_steps"] == 1
    assert binding.verify(RLConfig.model_validate_json(config.model_dump_json())) == binding.digest
    # Different ratios may round to the same integer. A longer horizon can
    # also change the count without changing the user's ratio.
    for update in ({"scheduler": {"warmup_ratio": 0.75}}, {"scheduler": {"warmup_ratio": 1.0}}, {"steps": 4}):
        with pytest.raises(ValueError, match="task pair digest mismatch"):
            binding.verify(config.model_copy(update={"train": update}))


def test_task_digest_preserves_first_matching_lr_rule(tmp_path):
    from titaninfra.rl.task_pair import bind_task_pair

    rules = {r"layers\.0\.": 0.5, "attention": 0.3}
    config = build_config().model_copy(update={"train": {"optimizer": {"layer_lr_overrides": rules}}})
    binding = bind_task_pair(config, _snapshot(tmp_path / "hf"), tmp_path)
    saved = json.loads((tmp_path / "task_pair.json").read_text())
    assert saved["content"]["runtime_identity"]["optimization"]["layer_lr_order"] == list(rules)
    assert binding.verify(RLConfig.model_validate_json(config.model_dump_json())) == binding.digest
    reversed_rules = dict(reversed(list(rules.items())))
    with pytest.raises(ValueError, match="task pair digest mismatch"):
        binding.verify(config.model_copy(update={"train": {"optimizer": {"layer_lr_overrides": reversed_rules}}}))


@pytest.mark.parametrize("backend", [None, "in_memory", "torchtitan"])
def test_legacy_adamw_defaults_preserve_task_pair_identity(tmp_path, backend):
    from titaninfra.rl.task_pair import bind_task_pair

    config = build_config()
    binding = bind_task_pair(config, _snapshot(tmp_path / "hf"), tmp_path)
    saved = config.model_dump(mode="json")
    saved["train"] = _legacy_train_fields(config.train)
    saved["train"].update(_MUON_DEFAULTS, muon_qk_clip_tau=None)
    with pytest.raises(ValueError, match="optimizer_name"):
        RLConfig.model_validate(saved)
    if backend is not None:
        saved["train"]["data_backend"] = backend
    digest = hashlib.sha256(json.dumps(saved, sort_keys=True).encode()).hexdigest()
    restored = RLConfig.from_manifest(saved)
    assert hashlib.sha256(json.dumps(saved, sort_keys=True).encode()).hexdigest() == digest
    assert restored.train.receives_rollouts and not restored.train.uses_grain
    assert "data_loading" not in restored.model_dump()["train"]
    assert binding.verify(restored) == binding.digest
    with pytest.raises(ValueError, match="task pair digest mismatch"):
        binding.verify(restored.model_copy(update={"train": {"optimizer": {"lr": 2 * restored.train.optimizer.lr}}}))


def test_archived_rl_monitoring_migration_preserves_task_pair_identity(tmp_path):
    from titaninfra.rl.task_pair import bind_task_pair

    config = build_config()
    binding = bind_task_pair(config, _snapshot(tmp_path / "hf"), tmp_path)
    archived = config.model_dump(mode="json")
    archived["diagnostics"] = archived["train"]["logging"].pop("rl", {}) | {
        "record_rollouts": True,
        "weight_ulp_sample_size": 64,
        "resources": {"enabled": True},
    }
    restored = RLConfig.from_manifest(archived)
    assert restored.train.logging.rl.record_rollouts
    assert restored.train.logging.diagnostics.resources.enabled
    assert binding.verify(restored) == binding.digest
    disabled = restored.model_copy(update={"train": {"logging": {"enabled": False}}})
    assert binding.verify(disabled) == binding.digest
    with pytest.raises(ValueError, match="task pair digest mismatch"):
        binding.verify(disabled.model_copy(update={"train": {"optimizer": {"lr": 2 * disabled.train.optimizer.lr}}}))


def test_muon_settings_affect_only_the_active_algorithm():
    from titaninfra.rl.task_pair import _optimization_identity

    changes = {
        "muon_lr": 0.001,
        "muon_weight_decay": 0.1,
        "muon_momentum": 0.8,
        "muon_nesterov": False,
        "muon_ns_steps": 4,
    }
    k3 = _train(data_loading="full_preload", optimizer={"name": "DistMuon", "dist_muon_ns_backend": "torchtitan"})
    with pytest.raises(ValueError, match="requires the model"):
        _optimization_identity(k3.model_copy(update={"optimizer": {"dist_muon_ns_backend": "titaninfra"}}))
    original = _optimization_identity(k3)
    assert {field for field in original if field.startswith("muon_")} == changes.keys()
    for field, value in changes.items():
        changed = _optimization_identity(k3.model_copy(update={"optimizer": {field: value}}))
        assert changed == {**original, field: value}
    assert _optimization_identity(k3.model_copy(update={"optimizer": {"max_nccl_ctas_for_comms": 4}})) == original

    mixed = _train(optimizer={"name": "MuonAdamW"})
    original = _optimization_identity(mixed)
    assert {field: original[field] for field in _MUON_DEFAULTS} == _MUON_DEFAULTS
    changes.update(
        muon_min_ndim_size=512,
        muon_include_router=True,
        muon_ns_dtype="fp32",
        muon_scale_factor=0.2,
        muon_gather_mode=True,
        muon_ns_inductor_deterministic=False,
        muon_qk_clip_tau=30.0,
    )
    for field, value in changes.items():
        changed = _optimization_identity(mixed.model_copy(update={"optimizer": {field: value}}))
        assert changed == {**original, field: value}


def test_text_mtp_keeps_separate_draft_binding(tmp_path):
    from examples.rl.inkling2_mini_grpo import build_config as mini_config
    from titaninfra.config import MTPConfig
    from titaninfra.rl.task_pair import bind_task_pair

    config = mini_config(tmp_path, saturated=True, mtp=MTPConfig(raw_model_path=str(tmp_path / "raw")))
    assert config.train.optimizer.name == "MuonAdamW" and config.mtp is not None
    assert bind_task_pair(config, str(tmp_path / "unused"), tmp_path) is None
    assert not (tmp_path / "task_pair.json").exists()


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


@pytest.mark.parametrize("profile", ["adamw", "single_rule", "ordered_rules", "ratio", "muon"])
def test_driver_binds_restore_target_before_spawning(tmp_path, profile):
    from titaninfra.rl.checkpoint_integrity import CheckpointIntegrityError, build_checkpoint_integrity
    from titaninfra.rl.runtime.monarch import _bound_checkpoint_step
    from titaninfra.rl.task_pair import TaskPairManifest, bind_task_pair

    data = build_config().model_dump()
    data["train"].update(ckpt_subdir=str(tmp_path / "ckpt"))
    if profile == "ratio":
        del data["train"]["scheduler"]["warmup_steps"]
        data["train"]["scheduler"]["warmup_ratio"] = 0.5
    elif profile == "muon":
        data["train"]["optimizer"].update(name="MuonAdamW", **_MUON_DEFAULTS)
    elif profile in ("single_rule", "ordered_rules"):
        rules = {"attention": 0.3}
        if profile == "ordered_rules":
            rules["layers"] = 0.5
        data["train"]["optimizer"]["layer_lr_overrides"] = rules
    cfg = RLConfig(**data)
    binding = bind_task_pair(cfg, _snapshot(tmp_path / "hf"), tmp_path)
    digest = binding.digest
    # Freeze the previous projection while allowing local package versions
    # and source hashes to vary across test environments.
    content = json.loads((tmp_path / "task_pair.json").read_text())["content"]
    previous_fields = {
        "seed", "lr", "optimizer_name", "optimizer_implementation", "optimizer_state_dtype",
        "muon_ns_inductor_deterministic", "beta1", "beta2", "eps", "weight_decay", "freeze_params",
        "vision_training", "seq_len", "warmup_steps", "global_batch_size", "local_batch_size",
        "max_grad_norm", "min_lr_ratio", "shuffle_seed", "decay_ratio", "layer_lr_overrides", "lr_decay_type",
    }
    content["runtime_identity"]["optimization"] = {
        k: v for k, v in _legacy_train_fields(cfg.train).items() if k in previous_fields
    }
    previous = TaskPairManifest(content).digest
    assert _bound_checkpoint_step(cfg, digest) == 0
    step = tmp_path / "ckpt" / "step-1"
    step.mkdir(parents=True)
    (step / ".metadata").write_bytes(b"saved")
    (step / "__0_0.distcp").write_bytes(b"weights")
    sidecar = dict(
        schema_version=1,
        state="committed",
        policy_version=1,
        task_pair_digest=previous,
        checkpoint_integrity=build_checkpoint_integrity(step),
    )
    (step / "rl_state.json").write_text(json.dumps(sidecar))
    if profile in ("adamw", "single_rule"):
        assert previous == digest
    else:
        assert previous != digest
        with pytest.raises(CheckpointIntegrityError, match="different task pair"):
            _bound_checkpoint_step(cfg, digest)
        sidecar["task_pair_digest"] = digest
        (step / "rl_state.json").write_text(json.dumps(sidecar))
    if profile == "muon":
        changed = cfg.model_copy(update={"train": {"optimizer": {"muon_lr": 0.001}}})
        with pytest.raises(ValueError, match="task pair digest mismatch"):
            binding.verify(changed)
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
    data["resources"].update(checkpoint_hash_workers=6, checkpoint_prefetch_depth=3)
    config = RLConfig(**data)
    calls = []

    scan = checkpoint_integrity._receipt_files

    def observe(path, *args, **options):
        calls.append((path == step, options.get("copy_to") is not None, options["hash_workers"],
                      options["prefetch_depth"]))
        return scan(path, *args, **options)

    monkeypatch.setattr(checkpoint_integrity, "_receipt_files", observe)
    assert _bound_checkpoint_step(config, "1" * 64) == 1
    assert calls == [(True, True, 6, 3), (False, False, 6, 3)]


@pytest.mark.parametrize("shared,replicas,budget", [(False, 1, 0.79), (True, 2, 0.85), (True, 3, 0.79)])
def test_archived_gpu_fields_reconstruct_task_pair_wire_identity(tmp_path, shared, replicas, budget):
    from titaninfra.rl.task_pair import TaskPairManifest, bind_task_pair

    original = build_config().model_dump(mode="json")
    original["resources"] = dict(
        trainer_gpus=2,
        generator_gpus=replicas,
        colocate_generators=shared,
        rollout_workers=1,
        max_concurrent_rollouts=16,
        colocated_gpu_memory_utilization=0.45,
    )
    original["schedule"]["mode"] = "colocated_sleep" if shared else "static_disjoint"
    original["generator"].update(
        enable_sleep_mode=shared,
        sleep_level=1,
        sleep_preserve_parameter_names=["vision_tower.*", "multi_modal_projector.*"],
        sleep_mode_offload_cudagraph=False,
        gpu_memory_utilization=budget,
    )
    cfg = RLConfig.from_manifest(original)
    binding = bind_task_pair(cfg, _snapshot(tmp_path / "hf"), tmp_path)
    content = json.loads((tmp_path / "task_pair.json").read_text())["content"]
    identity = content["runtime_identity"]
    identity["resources"] = {
        k: original["resources"][k]
        for k in ("trainer_gpus", "generator_gpus", "colocate_generators", "rollout_workers")
    }
    identity["generator"] = {
        key: value
        for key, value in original["generator"].items()
        if key
        not in {
            "base_url",
            "policy_version",
            "expected_weight_version",
            "request_timeout_seconds",
            "weight_request_timeout_seconds",
        }
    }
    identity["schedule"] = original["schedule"]["mode"]
    assert binding.digest == TaskPairManifest(content).digest
    assert binding.verify(RLConfig.model_validate_json(cfg.model_dump_json())) == binding.digest
    if shared and replicas == 2:
        original["generator"]["gpu_memory_utilization"] = 0.78
        with pytest.raises(ValueError, match="task pair.*unused"):
            RLConfig.from_manifest(original)
