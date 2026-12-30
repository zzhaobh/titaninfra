"""Independent Mini draft training restores only the published target on each replica."""

import json
from dataclasses import asdict, replace

import pytest

from examples.rl.inkling2_mini_grpo import build_config, build_mtp_config
from tests.rl.test_runtime import (
    _Endpoint,
    _make_completion,
    _make_runtime,
    _make_seams,
    _publish_receipt,
    _verification,
)
from titaninfra.config import MTPConfig
from titaninfra.monitoring.lifecycle import resolve_lifecycle
from titaninfra.rl.runtime import monarch
from titaninfra.rl.services.generator_pool import GeneratorPool


def _resume(monkeypatch, tmp_path, *, mtp, serving=None, sampled=False):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    for key in ("TITANINFRA_RUN_IDENTITY", "WORLD_SIZE", "RANK", "TORCHELASTIC_RUN_ID", "TORCHELASTIC_RESTART_COUNT"):
        monkeypatch.delenv(key, raising=False)
    if mtp:
        draft = MTPConfig(raw_model_path=str(tmp_path))
        config = build_mtp_config(tmp_path, mtp=draft, rollout_draft=serving)
    else:
        config = build_config(tmp_path, saturated=True)
    config = config.model_copy(
        update={
            "train": {"logging": {"enabled": False}},
            "weights": {"verification_mode": "sampled" if sampled else "full"},
        }
    )
    assert config.task_pair is None and config.train.optimizer.name == "MuonAdamW"
    identity = resolve_lifecycle(config.train, inferred_task="rl")
    replicas = config.resources.generator_gpus
    restored = replace(
        _verification(1, restore=True),
        checksum_count=3,
        unchanged=2,
        total_tensor_count=3,
        last_full_verified_version=1,
        inventory_sha256="a" * 64,
    )
    saved = restored
    if sampled:
        saved = replace(
            restored,
            verification_mode="sampled",
            checksum_count=1,
            unchanged=0,
            last_full_verified_version=0,
            inventory_sha256=None,
            sampled_digests=(("weight", "f" * 64),),
        )
    prompts = config.algorithm.num_prompts_per_step
    state = {
        "policy_version": 1,
        "step_serial": 1,
        "data_cursor": prompts,
        "totals": {"accepted": prompts * config.algorithm.group_size, "excluded": 0, "pending": 0},
        "weight_receipt": asdict(_publish_receipt(1, num_generators=replicas)),
    }
    if mtp:
        state["inkling2_mtp"] = {"policy_version": 1, "draft_version": 1}
    seams = _make_seams(config, device_ids=None, resume_state=state, restore_result=restored)
    pool = GeneratorPool.from_actors(seams.generator_actors)
    state["weight_verification"] = asdict(pool._aggregate([saved] * replicas))
    seams.trainer_actor.release_unused_memory = _Endpoint(
        seams.events,
        "trainer.release_unused_memory",
        num_actors=config.resources.trainer_gpus,
    )
    for index, actor in enumerate(seams.generator_actors):
        actor.probe._returns = replace(_make_completion("rl-probe-v1-1", 1), token_ids=(index, 13))

    # Exercise the real startup transaction and replica pool, without local HF assets or a DCP.
    def checkpoint_step(recipe, digest, *, draft):
        assert mtp and recipe.mtp == config.mtp and digest is None
        assert draft is not None
        return 1

    monkeypatch.setattr(monarch, "_bound_checkpoint_step", checkpoint_step)
    monkeypatch.setattr(monarch, "_factory_dspark_inputs", lambda path: (tmp_path, {}))
    monkeypatch.setattr(monarch, "_default_generator_server_spec", lambda *a, **k: (("vllm",), 8000, ()))
    factory = seams.kwargs["controller_factory"]

    def controller(*args, max_concurrent_rollout_groups=1, **kwargs):
        return factory(*args, **kwargs)

    seams.kwargs["controller_factory"] = controller
    return config, identity, seams, state


@pytest.mark.parametrize(("serving", "sampled"), [(None, False), ("factory", True)])
def test_independent_mtp_restores_full_target_and_probes_each_replica_once(monkeypatch, tmp_path, serving, sampled):
    config, identity, seams, state = _resume(monkeypatch, tmp_path, mtp=True, serving=serving, sampled=sampled)
    runtime = _make_runtime(config, seams, run_identity=identity)
    try:
        assert seams.captured["initial_state"] == state
        assert seams.trainer_actor.publish_weights.calls == [((1,), {})]
        assert seams.trainer_actor.train.calls == []
        trainer = seams.trainer_mesh.spawns[0][2][0]
        assert trainer.checkpoint_step == 1 and trainer.task_binding is None and trainer.draft_binding is None
        assert all(mesh.spawns[0][2][0].draft_binding is None for mesh in seams.generator_meshes)
        proof = json.loads((identity.paths.attempt_root / "restored_policy.json").read_text())
        assert "draft_export" not in proof and "task_pair_digest" not in proof
        assert proof["checkpoint_inventory_sha256"] == (None if sampled else "a" * 64)
        assert len(proof["replicas"]) == len(seams.generator_actors) == 8
        events = seams.events
        assert max(events.index(f"generator_{i}.restore") for i in range(8)) < min(
            events.index(f"generator_{i}.probe") for i in range(8)
        )
        for index, actor in enumerate(seams.generator_actors):
            assert actor.start.calls == [((), {})]
            assert actor.pause.calls == [(("wait",), {"clear_cache": True})]
            assert actor.restore.calls == [((1, _publish_receipt(1, num_generators=8)), {})]
            assert actor.probe.calls == [((1,), {})]
            assert events.index(f"generator_{index}.probe") < events.index("controller")
            row = proof["replicas"][index]
            assert row["generator_index"] == index and row["verification_mode"] == "full"
            assert row["inventory_sha256"] == "a" * 64 and row["checksum_count"] == 3
            assert row["probe"] == {"policy_version": 1, "request_id": "rl-probe-v1-1", "token_ids": [index, 13]}
    finally:
        runtime.close()


def test_independent_mtp_rejects_partial_restore_before_any_request(monkeypatch, tmp_path):
    config, identity, seams, _ = _resume(monkeypatch, tmp_path, mtp=True, sampled=True)
    for actor in seams.generator_actors:
        actor.restore._returns = replace(actor.restore._returns, checksum_count=1, unchanged=0)
    with pytest.raises(ValueError, match="did not verify the complete policy"):
        _make_runtime(config, seams, run_identity=identity)
    assert not any(actor.probe.calls for actor in seams.generator_actors)
    assert "controller" not in seams.events
    assert not (identity.paths.attempt_root / "restored_policy.json").exists()


def test_unbound_mini_muon_adamw_keeps_ordinary_restore(monkeypatch, tmp_path):
    config, identity, seams, _ = _resume(monkeypatch, tmp_path, mtp=False)
    runtime = _make_runtime(config, seams, run_identity=identity)
    try:
        assert seams.trainer_mesh.spawns[0][2][0].checkpoint_step is None
        assert seams.trainer_actor.publish_weights.calls == [((1,), {})]
        assert all(len(actor.restore.calls) == 1 and not actor.probe.calls for actor in seams.generator_actors)
        assert not (identity.paths.attempt_root / "restored_policy.json").exists()
    finally:
        runtime.close()
