"""Keep Mini's RL optimizer identity on both sides of an empty-draw refresh."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from examples.rl.inkling2_mini_grpo import build_config
from tests.rl.public_config_fixtures import _train
from tests.rl.test_trainer_service import (
    _barrier_state,
    _bound_publication,
    _initialize,
    _make_service,
    _read_sidecar,
    _run,
    _write_sidecar,
)
from titaninfra.config import RLConfig
from titaninfra.rl.services.trainer import (
    TrainerStateError,
    _check_training_determinism,
    _optimizer_bindings,
)
from titaninfra.rl.task_pair import _optimization_identity, mini_dist_muon_digest

_KEY = "mini_dist_muon_sha256"


def _recipe(root, *, ep=8, refill=False):
    recipe = build_config(
        root,
        ep=ep,
        saturated=True,
        max_candidate_groups=48 if refill else None,
        dist_muon_compile_ns=False,
        muon_lr=5e-6,
    )
    return recipe.model_copy(update={"train": {"ckpt_subdir": str(root / "rl-ckpt")}})


@pytest.mark.parametrize("optimizer", ["DistMuon", "MuonAdamW"])
def test_monarch_preflights_explicit_mini_step_without_task_pair_or_mtp(monkeypatch, tmp_path, optimizer):
    from titaninfra.rl import checkpoint_integrity
    from titaninfra.rl.runtime.monarch import MonarchRuntime

    config = _recipe(tmp_path) if optimizer == "DistMuon" else build_config(tmp_path, saturated=True)
    root = Path(config.train.dump_folder) / config.train.ckpt_subdir
    selected = root / "step-1"
    if optimizer == "MuonAdamW":
        root = tmp_path / "ordinary-target"
        selected = tmp_path / "ordinary-source" / "step-1"
        selected.mkdir(parents=True)
        (selected / ".metadata").write_bytes(b"ordinary")
        (selected.parent / "step-2").mkdir()
    config = config.model_copy(update={"train": {"resume_from": str(selected), "ckpt_subdir": str(root)}})
    assert config.train.optimizer.name == optimizer
    assert config.train.optimizer.model_dump(exclude_unset=True)["implementation"] == "fused"
    assert config.task_pair is None and config.mtp is None
    digest = mini_dist_muon_digest(config)

    class StopStartup(Exception):
        pass

    def stop_at_preflight(source, *, step, require_checkpoint, task_pair_digest, **bindings):
        assert (source, step, require_checkpoint, task_pair_digest) == (root, 1, True, None)
        assert digest is not None and bindings[_KEY] == digest
        raise StopStartup("checkpoint")

    def stop_before_rollout(workers):
        assert (root / "step-1" / ".metadata").read_bytes() == b"ordinary"
        assert not (root / "step-2").exists()
        raise StopStartup("rollout")

    # Injecting the GPU factory skips CUDA discovery. Ignore a masked test runner's device count too.
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(checkpoint_integrity, "preflight_checkpoint", stop_at_preflight)
    with pytest.raises(StopStartup, match="checkpoint" if optimizer == "DistMuon" else "rollout"):
        MonarchRuntime(
            config,
            spawn_rollout_mesh=stop_before_rollout,
            spawn_gpu_meshes=lambda ids: pytest.fail("unexpected GPU mesh allocation"),
        )


def test_legacy_bindings_need_no_model_or_placement():
    train = _train(data_loading="full_preload", optimizer={"name": "DistMuon"})
    identity = _optimization_identity(train)
    assert {key for key in identity if key.startswith("muon_")} == {
        "muon_lr",
        "muon_weight_decay",
        "muon_momentum",
        "muon_nesterov",
        "muon_ns_steps",
    }
    assert "dist_muon_compile_ns" not in identity
    assert "dist_muon_ns_backend" not in identity
    assert "steps" not in identity
    assert _optimizer_bindings(SimpleNamespace(train=train)) == {}
    assert _optimizer_bindings(SimpleNamespace()) == {}


def test_only_matching_mini_optimizer_and_layout_can_resume(tmp_path):
    recipe = _recipe(tmp_path)
    digest = mini_dist_muon_digest(recipe)
    assert len(digest) == 64
    assert digest == mini_dist_muon_digest(RLConfig.model_validate_json(recipe.model_dump_json()))
    expected = _optimization_identity(recipe.train)
    assert expected["dist_muon_compile_ns"] is False
    assert expected["dist_muon_ns_backend"] == "titaninfra"
    assert expected["muon_ns_dtype"] == "bf16"
    assert expected["muon_scale_factor"] == 0.2
    assert expected["muon_gather_mode"] is True
    assert expected["muon_include_router"] is False
    assert expected["steps"] == recipe.train.steps
    explicit = recipe.model_copy(
        update={"train": {"optimizer": {"dist_muon_ns_backend": "titaninfra", "max_nccl_ctas_for_comms": 4}}}
    )
    assert _optimization_identity(explicit.train) == expected
    assert mini_dist_muon_digest(explicit) == digest
    assert mini_dist_muon_digest(recipe.model_copy(update={"model": {"dp_shard": -1}})) == digest
    assert mini_dist_muon_digest(_recipe(tmp_path, ep=4)) != digest
    assert mini_dist_muon_digest(recipe.model_copy(update={"model": {"freeze_router": True}})) != digest
    for field, value in (("param_dtype", "bf16"), ("dtype", "fp32"), ("reduce_dtype", "bf16")):
        changed = recipe.model_copy(update={"model": {field: value}})
        assert mini_dist_muon_digest(changed) != digest
        with pytest.raises(TrainerStateError, match=_KEY):
            _check_training_determinism(changed, {_KEY: digest}, {_KEY: digest})
    for key, value in (
        ("dist_muon_ns_backend", "torchtitan"),
        ("lr", 2 * recipe.train.optimizer.lr),
        ("muon_lr", 2 * recipe.train.optimizer.muon_lr),
        ("muon_ns_steps", recipe.train.optimizer.muon_ns_steps + 1),
        ("steps", recipe.train.steps + 1),
    ):
        update = {key: value} if key == "steps" else {"optimizer": {key: value}}
        changed = recipe.model_copy(update={"train": update})
        assert _optimization_identity(changed.train)[key] == value
        assert mini_dist_muon_digest(changed) != digest
        with pytest.raises(TrainerStateError, match=_KEY):
            _check_training_determinism(changed, {_KEY: digest}, {_KEY: digest})


def test_rule_order_and_kernel_controls_are_bound_before_canonical_json(tmp_path):
    recipe = _recipe(tmp_path, ep=4)
    rules = {r"layers\.6\.": 0.5, r"layers\.7\.": 0.75}
    left = recipe.model_copy(update={"train": {"optimizer": {"layer_lr_overrides": rules}}})
    right = recipe.model_copy(update={"train": {"optimizer": {"layer_lr_overrides": dict(reversed(rules.items()))}}})
    assert _optimization_identity(left.train)["layer_lr_order"] == list(rules)
    assert mini_dist_muon_digest(left) != mini_dist_muon_digest(right)
    compiled = recipe.model_copy(update={"train": {"optimizer": {"dist_muon_compile_ns": True}}})
    fp32 = recipe.model_copy(update={"train": {"optimizer": {"muon_ns_dtype": "fp32"}}})
    deterministic = compiled.model_copy(update={"train": {"optimizer": {"muon_ns_inductor_deterministic": True}}})
    assert len({mini_dist_muon_digest(item) for item in (recipe, compiled, fp32, deterministic)}) == 4


def test_absent_or_stale_mirror_and_switch_to_legacy_are_rejected(tmp_path):
    recipe = _recipe(tmp_path)
    wire = _optimizer_bindings(recipe)
    _check_training_determinism(recipe, wire, dict(wire))
    for bad in ({}, {_KEY: None}, {_KEY: 1}, {_KEY: "0" * 64}):
        with pytest.raises(TrainerStateError, match=_KEY):
            _check_training_determinism(recipe, wire, bad)
        with pytest.raises(TrainerStateError, match=_KEY):
            _check_training_determinism(recipe, bad, wire)
    with pytest.raises(TrainerStateError, match=_KEY):
        _check_training_determinism(build_config(tmp_path), wire, wire)


def _service(monkeypatch, root, config, mirror=None):
    return _make_service(
        monkeypatch,
        root,
        config=config,
        dp_size=8,
        named_parameters={"vision_encoder.blocks.0.weight": True, "layers.0.attn.weight": True},
        num_completed_steps=int(mirror is not None),
        restored_resume=mirror,
    )


@pytest.mark.parametrize("refill", [False, True])
def test_fresh_update_and_empty_refresh_share_a_physical_optimizer(monkeypatch, tmp_path, refill):
    config = _recipe(tmp_path, refill=refill)
    job = _initialize(_service(monkeypatch, tmp_path, config))
    save = job.engine.save_checkpoint

    def save_shards(**kwargs):
        save(**kwargs)
        step = Path(job.ckpt_root) / "step-1"
        (step / ".metadata").write_bytes(b"mini optimizer test")
        (step / "__0_0.distcp").write_bytes(b"policy and optimizer")
        return True

    monkeypatch.setattr(job.engine, "save_checkpoint", save_shards)
    digest = mini_dist_muon_digest(config)
    assert _run(job.service.resume_state())[_KEY] == digest
    job.service._version = job.engine.num_completed_steps = 1
    width = config.algorithm.num_prompts_per_step
    siblings = config.algorithm.group_size
    consumed = width + (4 if refill else 0)
    accepted = siblings * 2
    updated = dict(_barrier_state(1, consumed, 1), **_bound_publication())
    updated["totals"] = {"accepted": accepted, "excluded": consumed * siblings - accepted, "pending": 0}
    with pytest.raises(TrainerStateError, match="publication weight_verification"):
        _run(job.service.save_checkpoint({**updated, "weight_verification": None}))
    assert not job.engine.saved_resume_values
    assert _run(job.service.save_checkpoint(updated))
    integrity = _read_sidecar(job.ckpt_root, 1)["checkpoint_integrity"]
    assert _KEY not in updated
    (mirror,) = job.engine.saved_resume_values
    assert mirror[_KEY] == digest

    consumed += config.algorithm.max_candidate_groups or width
    empty = _barrier_state(1, consumed, 2)
    empty["totals"] = {"accepted": accepted, "excluded": consumed * siblings - accepted, "pending": 0}
    assert _run(job.service.save_checkpoint(empty, optimizer_updated=False))
    sidecar = _read_sidecar(job.ckpt_root, 1)
    assert sidecar[_KEY] == digest and sidecar["step_serial"] == 2
    assert sidecar["checkpoint_integrity"] == integrity
    assert mirror["step_serial"] == 1 and len(job.engine.saved_resume_values) == 1
    restored = _initialize(_service(monkeypatch, tmp_path, config, mirror))
    assert _run(restored.service.resume_state()) == {**sidecar, "consecutive_empty": 1}

    switched = config.model_copy(update={"train": {"optimizer": {"dist_muon_ns_backend": "torchtitan"}}})
    incompatible = _service(monkeypatch, tmp_path, switched, mirror)
    incompatible.service._checkpoint_step = 1
    with pytest.raises(TrainerStateError, match=_KEY):
        _initialize(incompatible)
    assert not incompatible.engine_factory_calls
    bad = dict(sidecar, **{_KEY: "0" * 64})
    _write_sidecar(job.ckpt_root, 1, bad)
    later = _barrier_state(1, 2 * consumed - mirror["data_cursor"], 3)
    later["totals"] = {"accepted": accepted, "excluded": later["data_cursor"] * siblings - accepted, "pending": 0}
    with pytest.raises(TrainerStateError, match=_KEY):
        _run(job.service.save_checkpoint(later, optimizer_updated=False))
    assert _read_sidecar(job.ckpt_root, 1) == bad
