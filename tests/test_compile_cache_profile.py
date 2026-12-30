"""Restart identity checks using only CPU recipe validation."""

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from tests.conftest import _MUON_DEFAULTS, make_test_model_config, make_test_train_config
from tests.rl.public_config_fixtures import (
    _algorithm,
    _critic,
    _dense,
    _gae_ppo_algorithm,
    _generator,
    _make_config,
    _resources,
    _rollout,
    _train,
)
from titaninfra.compile_cache import profile
from titaninfra.compile_cache.profile import recipe_profile
from titaninfra.config import FusedSwiGLU, KernelConfig, MTPConfig


def _trainer(*, world_size=4, model=None, **train):
    return recipe_profile(
        make_test_model_config(name="qwen3/8B", **(model or {})),
        make_test_train_config(**train),
        world_size=world_size,
        role="trainer",
    )


def _rl(**updates):
    config = _make_config(**updates)
    return recipe_profile(config.model, config.train, rl=config, world_size=config.resources.trainer_gpus, role="rl")


def _private_fused_profile(model):
    config = _make_config(model=model)
    config.model.kernels = KernelConfig(overrides=(FusedSwiGLU(),))
    return recipe_profile(config.model, config.train, rl=config, world_size=config.resources.trainer_gpus, role="rl")


def test_grain_profile_distinguishes_unbound_auto_from_eager():
    from tests.grain_train_support import recipe

    model = make_test_model_config(name="qwen3/0.6B", attn_mask_type="block_causal")
    for request, planned in (("auto", "pending"), ("off", "off"), ("all_groups", "all_groups")):
        train = recipe(steps=3, accelerator_graph=request, grain_end_policy="infinite")
        result = recipe_profile(model, train, world_size=1, role="trainer")
        assert json.loads(result["compiler"])["planned_graph"] == planned


def test_restart_ignores_run_and_input_identity():
    base = _trainer()
    assert set(base) == {"revision", "operators", "shapes", "parallelism", "compiler"}
    assert all(isinstance(value, str) and value.strip() for value in base.values())
    assert base == _trainer(
        log_interval=7,
        steps=300,
        ckpt_interval=17,
        initial_load_path="/models/init",
        resume_from="/checkpoints/step-2",
        dump_folder="/runs/y",
        tokenizer_path="/data/tokens",
        optimizer={"lr": 0.004, "layer_lr_overrides": {"layers": 0.3}},
    )
    assert _rl() == _rl(generator=_generator(base_url="http://localhost:19999"))
    assert _rl(model=_dense(), algorithm=_gae_ppo_algorithm(critic=_critic(lr_multiplier=2.0))) == _rl(
        model=_dense(), algorithm=_gae_ppo_algorithm(critic=_critic(lr_multiplier=3.0))
    )


@pytest.mark.parametrize(
    ("group", "changes"),
    [
        ("operators", {"model": {"dtype": "fp32"}}),
        ("operators", {"model": {"attn_mask_type": "block_causal"}}),
        ("operators", {"optimizer": {"implementation": "foreach"}}),
        ("shapes", {"seq_len": 2048}),
        ("shapes", {"chunked_loss": True, "loss_num_chunks": 4}),
        ("parallelism", {"world_size": 8}),
        ("parallelism", {"model": {"cp": 2}}),
        ("compiler", {"model": {"compile": True}}),
        ("compiler", {"accelerator_graph": "off"}),
    ],
)
def test_training_workload(group, changes):
    assert _trainer(**changes)[group] != _trainer()[group]


def test_optional_compilation_regions_and_optimizer_kernels():
    assert (
        _trainer(model={"compile": True})["compiler"]
        != _trainer(model={"compile": True, "local_compile_regions": ("rope",)})["compiler"]
    )

    with pytest.warns(UserWarning, match="NCCL AllToAll"):
        model = make_test_model_config(name="inkling2_loop/Mini", dp_replicate=2, dp_shard=4, ep=4)

    def mini(**settings):
        optimizer = dict(_MUON_DEFAULTS, name="DistMuon", muon_scale_factor=0.2, muon_gather_mode=True, **settings)
        return recipe_profile(
            model,
            make_test_train_config(optimizer=optimizer, freeze_params=["vision_encoder"]),
            world_size=8,
            role="trainer",
        )

    eager = mini(dist_muon_compile_ns=False)
    assert mini(dist_muon_compile_ns=False, dist_muon_ns_backend="torchtitan") != eager
    assert mini(dist_muon_compile_ns=True) != eager
    assert mini(dist_muon_compile_ns=False, muon_lr=0.003) == eager


def test_rl_binds_both_sides_of_the_controller():
    base = _rl()
    assert base["revision"] != _trainer()["revision"]
    layout = json.loads(base["parallelism"])
    assert layout["roles"] == ["trainer", "generator"]
    assert (layout["role"], layout["trainer_gpus"], layout["generator_gpus"]) == ("rl", 2, 1)
    assert _rl(resources=_resources(generator_gpus=2))["parallelism"] != base["parallelism"]
    assert _rl(algorithm=_algorithm(num_loss_chunks=2))["shapes"] != base["shapes"]
    assert _rl(generator=_generator(max_num_seqs=8)) == base
    assert _rl(resources=_resources(max_concurrent_rollouts=16))["shapes"] != base["shapes"]
    assert _rl(generator=_generator(max_num_seqs=32))["shapes"] != base["shapes"]
    assert _rl(flex_attention_autotune=True)["compiler"] != base["compiler"]
    assert _rl(generator=_generator(enforce_eager=False))["compiler"] != base["compiler"]


def test_profile_rejects_ambiguous_owner_or_allocation():
    config = _make_config()
    with pytest.raises(ValueError, match="role"):
        recipe_profile(config.model, config.train, world_size=2, role="rl")
    with pytest.raises(ValueError, match="role"):
        recipe_profile(config.model, config.train, rl=config, world_size=2, role="trainer")
    with pytest.raises(ValueError, match="world_size"):
        _trainer(world_size=True)


def test_revision_tracks_runtime_code_by_relative_path(tmp_path, monkeypatch):
    monkeypatch.setattr(profile, "_PACKAGE", tmp_path)
    monkeypatch.setattr(profile, "_TRAINER_SOURCE", ("kernels",))
    kernels = tmp_path / "kernels"
    kernels.mkdir()
    implementation = kernels / "attention.py"
    implementation.write_text("version = 1")
    initial = _trainer()
    (kernels / "README.md").write_text("New documentation")
    assert _trainer() == initial
    implementation.write_text("version = 2")
    assert _trainer()["revision"] != initial["revision"]


def test_profile_requires_no_accelerator_runtime():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from tests.test_compile_cache_profile import _dense, _private_fused_profile, _trainer, _rl
_trainer()
assert 'titaninfra.rl' not in sys.modules
_rl()
_private_fused_profile(_dense())
assert not {'torch', 'torchtitan', 'vllm', 'triton'} & sys.modules.keys()
""",
        ],
        check=True,
    )


def test_rl_precision_is_bound_without_sampling_state():
    base = _rl(model=_dense())
    operators = json.loads(base["operators"])
    precision = operators["numerics"]
    assert precision["compute_dtype"] == "bfloat16"
    assert precision["generator_dtype"] is None
    assert operators["weights"]["transfer_dtype"] == "bfloat16"
    assert base == _rl(
        model=_dense(),
        train=_train(dump_folder="/other/run"),
        generator=_generator(seed=15, temperature=0.8, stop_token_ids=(999,)),
        rollout=_rollout(seed=15, temperature=0.8),
    )


@pytest.mark.parametrize(
    "field",
    [
        "compute_dtype",
        "master_dtype",
        "reduction_dtype",
        "residual_dtype",
        "residual_add_dtype",
        "norm_accumulation_dtype",
        "logits_dtype",
        "logprob_dtype",
        "generator_dtype",
    ],
)
def test_rl_resolved_cast_changes_operators_only(monkeypatch, field):
    from titaninfra.config import _rl_numerics as numerics

    config = _make_config(model=_dense())
    baseline = _rl(model=config.model)
    resolved = numerics.resolve_numerics(config)
    changed = "bfloat16" if getattr(resolved, field) == "float32" else "float32"
    monkeypatch.setattr(numerics, "resolve_numerics", lambda config: replace(resolved, **{field: changed}))
    candidate = _rl(model=config.model)
    assert {key for key in candidate if candidate[key] != baseline[key]} == {"operators"}


def test_revision_scopes_rl_precision_and_draft_code(monkeypatch):
    original = Path.read_bytes
    trainer = _trainer()
    rl = _rl()
    builtin, draft = MTPConfig(), MTPConfig(raw_model_path="/models/mini")
    variants = [(serving, config) for serving in (True, False) for config in (builtin, draft)]
    baseline = [profile._revision(reinforcement=rl_mode, mtp=config) for rl_mode, config in variants]
    for module in (
        "rl/numerics",
        "speculative/targets",
        "speculative/objective",
        "speculative/anchors",
        "speculative/dspark",
        "speculative/draft",
        "speculative/checkpoint",
    ):
        target = profile._PACKAGE / f"{module}.py"
        assert target.is_file()

        def changed(path, target=target):
            return original(path) + (b"# changed" if path == target else b"")

        monkeypatch.setattr(Path, "read_bytes", changed)
        assert _trainer() == trainer
        assert (_rl()["revision"] != rl["revision"]) == (module == "rl/numerics")
        for (rl_mode, config), before in zip(variants, baseline, strict=True):
            affected = (
                (rl_mode and module == "rl/numerics")
                or module in ("speculative/targets", "speculative/objective")
                or (config.detached and module in ("speculative/draft", "speculative/anchors", "speculative/dspark"))
            )
            assert (profile._revision(reinforcement=rl_mode, mtp=config) != before) == affected



@pytest.mark.parametrize(
    "relative, optional",
    [
        ("rl/backends/qwen3_weights.py", True),
        ("rl/backends/vllm/qwen3_swiglu.py", True),
        ("rl/services/generator_kernels.py", True),
        ("rl/services/kernel_binding.py", True),
        ("rl/backends/vllm/client.py", False),
        ("rl/services/generator.py", False),
    ],
)
def test_generator_source_changes_invalidate_only_affected_rl_profiles(monkeypatch, relative, optional):
    config = _make_config(model=_dense())
    config.model.kernels = KernelConfig(overrides=(FusedSwiGLU(),))

    def paired():
        return recipe_profile(config.model, config.train, rl=config, world_size=2, role="rl")

    kimi, reference, fused = _rl(), _rl(model=_dense()), paired()
    target = profile._PACKAGE / relative
    assert target.is_file()
    original = Path.read_bytes

    def changed(path):
        return original(path) + (b"\n# changed\n" if path == target else b"")

    monkeypatch.setattr(Path, "read_bytes", changed)
    assert (_rl() == kimi) is optional
    assert (_rl(model=_dense()) == reference) is optional
    candidate = paired()
    assert {key for key in candidate if candidate[key] != fused[key]} == {"revision"}


def test_rl_kernel_identity_does_not_admit_a_private_pair():
    config = _make_config(model=_dense())

    def operators():
        return json.loads(recipe_profile(config.model, config.train, rl=config, world_size=2, role="rl")["operators"])

    assert "generator_kernel" not in operators()
    config.model.kernels = KernelConfig(overrides=(FusedSwiGLU(),))
    selected = operators()
    assert selected["kernel_overrides"][0]["role"] == "trainer"
    assert selected["generator_kernel"] == {
        "worker": "titaninfra.rl.backends.vllm.qwen3_swiglu.FusedSwiGLUWorker",
        "implementation": "torchtitan::silu_and_mul",
    }
    assert selected["numerics"]["generator_dtype"] == "bfloat16"
    with pytest.raises(ValueError, match="model.kernels"):
        config.generator_for_replica()


@pytest.mark.parametrize(("constant", "field"), [("WORKER_CLS", "worker"), ("IMPLEMENTATION", "implementation")])
def test_cache_binds_the_selected_worker_and_kernel_only(monkeypatch, constant, field):
    from titaninfra.rl.backends.vllm import qwen3_swiglu

    plain, paired = _rl(model=_dense()), _private_fused_profile(_dense())
    assert paired["revision"] == profile._revision(reinforcement=True, generator_override=True)
    replacement = f"{getattr(qwen3_swiglu, constant)}_replacement"
    monkeypatch.setattr(qwen3_swiglu, constant, replacement)
    changed = _private_fused_profile(_dense())
    assert {key for key in changed if changed[key] != paired[key]} == {"operators"}
    assert json.loads(changed["operators"])["generator_kernel"][field] == replacement
    assert _rl(model=_dense()) == plain


def test_private_fused_cache_distinguishes_equal_depth_layouts():
    small = _private_fused_profile(make_test_model_config(name="qwen3/0.6B"))
    larger = _private_fused_profile(make_test_model_config(name="qwen3/1.7B"))
    a, b = (json.loads(item["shapes"])["decoder"] for item in (small, larger))
    assert a["layers"] == b["layers"]
    assert a["dim"] != b["dim"]
    assert a["ffn"] != b["ffn"]


def test_private_fused_cache_rejects_incomplete_trainer_binding(monkeypatch):
    from titaninfra.planning import kernel_overrides

    resolve = kernel_overrides.resolve_kernel_overrides

    def incomplete(model):
        (binding,) = resolve(model)
        return (replace(binding, paths=binding.paths[:-1]),)

    monkeypatch.setattr(kernel_overrides, "resolve_kernel_overrides", incomplete)
    with pytest.raises(ValueError, match="matching trainer and generator kernels"):
        _private_fused_profile(_dense())


def test_auto_reopens_kimi_after_an_unused_generator_edit(tmp_path, monkeypatch):
    from titaninfra.compile_cache import artifacts, launch
    from titaninfra.config import CompileCacheConfig

    def compatibility(workload):
        def probe(*, build):
            return dict(
                build=build,
                torch="2.16.0",
                triton="3.9",
                flashinfer="unavailable",
                vllm="0.35.0",
                gpu="Test GPU",
                arch="9.0",
                cuda="13.2",
                driver="570",
            )

        return artifacts.workload_compatibility(workload, probe=probe)

    monkeypatch.setattr(launch, "workload_compatibility", compatibility)
    policy = CompileCacheConfig(directory=str(tmp_path.resolve() / "node"))
    with launch.cache_session(policy, _rl()) as first:
        assert first.source == "fresh"
        (first.runtime / "triton" / "marker").write_bytes(b"ready")

    original = Path.read_bytes
    changed = {profile._PACKAGE / "rl/backends/vllm/qwen3_swiglu.py"}
    monkeypatch.setattr(Path, "read_bytes", lambda path: original(path) + (b"# edit" if path in changed else b""))
    with launch.cache_session(policy, _rl()) as restart:
        assert restart.source == "local" and restart.runtime == first.runtime
        assert (restart.runtime / "triton" / "marker").read_bytes() == b"ready"

    changed.add(profile._PACKAGE / "rl/services/generator.py")
    with launch.cache_session(policy, _rl()) as shared:
        assert shared.source == "fresh" and shared.runtime != first.runtime


def test_qwen3_alias_checks_cover_both_text_exports(monkeypatch):
    def revisions():
        result = []
        for fused in (False, True):
            cfg = _make_config(model=make_test_model_config(name="qwen3/0.6B"))
            if fused:
                cfg.model.kernels = KernelConfig(overrides=(FusedSwiGLU(),))
            result.append(recipe_profile(cfg.model, cfg.train, rl=cfg, world_size=2, role="rl")["revision"])
        return result

    kimi, before = _rl(), revisions()
    target = profile._PACKAGE / "rl/backends/qwen3_weights.py"
    original = Path.read_bytes

    def changed(path):
        return original(path) + (b"# alias check" if path == target else b"")

    monkeypatch.setattr(Path, "read_bytes", changed)
    assert kimi == _rl()
    assert all(old != new for old, new in zip(before, revisions(), strict=True))
