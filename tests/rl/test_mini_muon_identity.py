"""Keep Mini's RL optimizer identity on both sides of an empty-draw refresh."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from examples.rl.inkling2_mini_grpo import build_config
from tests.conftest import make_test_model_config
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
        optimizer_name="DistMuon",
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
    train = _train(data_loading="full_preload", optimizer={"name": "DistMuon", "dist_muon_ns_backend": "torchtitan"})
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


def test_native_k3_identity_replays_the_minimal_record_but_enhanced_k3_is_distinct():
    model = make_test_model_config(name="kimi_k3/debugmodel")
    train = _train(data_loading="full_preload", optimizer={"name": "DistMuon"})
    native = train.model_copy(update={"optimizer": {"dist_muon_ns_backend": "torchtitan"}})
    historical = _optimization_identity(native)
    with pytest.raises(ValueError, match="requires the model"):
        _optimization_identity(train)
    eager = train.model_copy(update={"optimizer": {"dist_muon_compile_ns": False}})
    assert _optimization_identity(native, model) == historical
    enhanced = _optimization_identity(train, model)
    assert _optimization_identity(eager, model) == enhanced
    assert enhanced == {
        **historical,
        "dist_muon_layout": "mla_kda",
        "dist_muon_ns_backend": "titaninfra",
        "dist_muon_compile_ns": False,
        "muon_ns_dtype": "bf16",
        "steps": train.steps,
    }


def test_omitted_mini_controls_restore_the_original_explicit_eager_digest(tmp_path):
    recipe = _recipe(tmp_path)
    raw = recipe.model_dump(mode="json")
    for key in ("dist_muon_compile_ns", "dist_muon_ns_backend", "muon_include_router", "muon_gather_mode"):
        raw["train"]["optimizer"].pop(key, None)
    implicit = RLConfig.model_validate(raw)
    assert mini_dist_muon_digest(implicit) == mini_dist_muon_digest(recipe)
    assert _optimization_identity(implicit.train, implicit.model) == _optimization_identity(recipe.train, recipe.model)
    with pytest.raises(ValueError, match="requires the model"):
        _optimizer_bindings(SimpleNamespace(train=implicit.train))


def test_only_matching_mini_optimizer_and_layout_can_resume(tmp_path):
    recipe = _recipe(tmp_path)
    digest = mini_dist_muon_digest(recipe)
    assert len(digest) == 64
    assert digest == mini_dist_muon_digest(RLConfig.model_validate_json(recipe.model_dump_json()))
    expected = _optimization_identity(recipe.train, recipe.model)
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
    assert _optimization_identity(explicit.train, explicit.model) == expected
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
        assert _optimization_identity(changed.train, changed.model)[key] == value
        assert mini_dist_muon_digest(changed) != digest
        with pytest.raises(TrainerStateError, match=_KEY):
            _check_training_determinism(changed, {_KEY: digest}, {_KEY: digest})


def test_rule_order_and_kernel_controls_are_bound_before_canonical_json(tmp_path):
    recipe = _recipe(tmp_path, ep=4)
    rules = {r"layers\.6\.": 0.5, r"layers\.7\.": 0.75}
    left = recipe.model_copy(update={"train": {"optimizer": {"layer_lr_overrides": rules}}})
    right = recipe.model_copy(update={"train": {"optimizer": {"layer_lr_overrides": dict(reversed(rules.items()))}}})
    assert _optimization_identity(left.train, left.model)["layer_lr_order"] == list(rules)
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


def test_grain_matrix_identity_cannot_supply_an_rl_optimizer_binding(monkeypatch):
    from functools import partial

    from tests.conftest import make_test_train_config
    from tests.test_dist_muon_resolution import _THRESHOLD
    from titaninfra.config._dist_muon import resolve_dist_muon, saved_matrix_layout
    from titaninfra.rl import task_pair

    train = make_test_train_config(data_loading="streaming", optimizer={"name": "DistMuon", **_THRESHOLD})
    model = make_test_model_config(name="qwen3/0.6B")
    config = SimpleNamespace(model=model, train=train)
    fresh = _optimization_identity(train, model)
    assert fresh["dist_muon_layout"] == "qkv"
    with pytest.raises(ValueError, match="qkv DistMuon layout is Grain-only"):
        _optimizer_bindings(config)

    # Exercise the same reader with a historical Grain resolution. RL must
    # never read the Grain header itself or turn it into a Mini sidecar.
    saved = saved_matrix_layout({"schedule": {"matrix_dist_muon": {"layout": "matrix"}}})
    monkeypatch.setattr(task_pair, "resolve_dist_muon", partial(resolve_dist_muon, saved_matrix_layout=saved))
    assert _optimization_identity(train, model) == {**fresh, "dist_muon_layout": "matrix"}
    with pytest.raises(ValueError, match="matrix DistMuon layout is Grain-only"):
        _optimizer_bindings(config)


@pytest.mark.parametrize("layout", ["matrix", "qkv", "v4_hybrid"])
def test_grain_matrix_header_cannot_override_mini_loop_layout(tmp_path, layout):
    from titaninfra.config._dist_muon import resolve_dist_muon

    recipe = _recipe(tmp_path)
    with pytest.raises(ValueError, match="incompatible with the resolved DistMuon layout 'loop'"):
        resolve_dist_muon(recipe.train, recipe.model, saved_matrix_layout=layout)


def test_historical_muonadamw_cannot_resume_as_dist_muon_even_at_the_same_rate(tmp_path):
    legacy = build_config(tmp_path, optimizer_name="MuonAdamW", saturated=True, muon_lr=5e-6)
    manifest = legacy.train.model_dump(mode="json")
    restored = type(legacy.train).from_manifest(manifest)
    assert restored.optimizer.name == "MuonAdamW"
    assert _optimization_identity(restored, legacy.model) == _optimization_identity(legacy.train, legacy.model)
    assert not _optimizer_bindings(legacy)
    matrix = _recipe(tmp_path)
    assert restored.optimizer.muon_lr == matrix.train.optimizer.muon_lr
    wire = _optimizer_bindings(matrix)
    # A historical sidecar cannot be upgraded by changing the requested class.
    with pytest.raises(TrainerStateError, match=_KEY):
        _check_training_determinism(matrix, {}, {})
    with pytest.raises(TrainerStateError, match=_KEY):
        _check_training_determinism(legacy, wire, wire)
    # The scheduler is part of the binding even when the physical groups match.
    ratio = matrix.train.scheduler.min_lr_ratio
    changed = matrix.model_copy(update={"train": {"scheduler": {"min_lr_ratio": 0.25 if ratio != 0.25 else 0.5}}})
    with pytest.raises(TrainerStateError, match=_KEY):
        _check_training_determinism(changed, wire, wire)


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
