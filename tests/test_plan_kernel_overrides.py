"""CPU planning and cache identity for explicit component replacements."""

import json
from dataclasses import replace

import pytest

from tests.conftest import make_test_model_config, make_test_train_config
from titaninfra.compile_cache.profile import recipe_profile
from titaninfra.config import ClusterConfig, FusedSwiGLU, KernelConfig, preflight
from titaninfra.planning.resolution import RuntimeReceipt

_IMPLEMENTATION = "torchtitan_recipes.overrides.fused_swiglu.FusedSwiGLU"
_LEGACY_FACTORY = "torchtitan_recipes.overrides.fused_swiglu.fused_swiglu"
_PATHS = tuple(f"layers.{i}.feed_forward.activation_fn" for i in range(36))
_CLUSTER = ClusterConfig(gpus_per_node=2)


def _recipe(*, train=None, **model):
    return dict(
        model=make_test_model_config(name="qwen3/8B", **model),
        train=make_test_train_config() if train is None else train,
    )


def _requested(**options):
    return _recipe(kernels=KernelConfig(overrides=(FusedSwiGLU(),)), **options)


@pytest.mark.parametrize("name", ["qwen3/0.6B", "qwen2_5/7B-Instruct", "llama3/8B"])
def test_legacy_swiglu_bypasses_explicit_dense_activation_region(name):
    model = make_test_model_config(name=name, compile=True, local_compile_regions=["rope", "fused_binary_activation"])
    grain_model = model.model_copy(update={"attn_mask_type": "block_causal"})
    preflight(model=grain_model, train=make_test_train_config(), cluster=_CLUSTER).require_valid()
    # Grain rejects arbitrary legacy factories before checking region conflicts.
    train = make_test_train_config(data_loading="full_preload")
    preflight(model=model, train=train, cluster=_CLUSTER).require_valid()
    train.torchtitan_overrides.append(_LEGACY_FACTORY)
    with pytest.raises(ValueError, match=r"train.torchtitan_overrides.*fused_binary_activation"):
        preflight(model=model, train=train, cluster=_CLUSTER).require_valid()


@pytest.mark.parametrize(
    ("factory", "regions"),
    [(_LEGACY_FACTORY, None), (_LEGACY_FACTORY, ["rope"]), ("vendor.fused_swiglu", ["fused_binary_activation"])],
)
def test_legacy_override_without_a_known_region_conflict(factory, regions):
    train = make_test_train_config(data_loading="full_preload")
    recipe = _recipe(train=train, compile=True, local_compile_regions=regions)
    recipe["train"].torchtitan_overrides.append(factory)
    preflight(**recipe, cluster=_CLUSTER).require_valid()


def _receipt(paths=_PATHS, *, rank=1, device="cuda:1"):
    return {
        "role": "trainer",
        "rank": rank,
        "observed": [{"path": path, "implementation": _IMPLEMENTATION, "device": device} for path in paths],
    }


def test_empty_request_preserves_preflight_and_cache():
    base, empty = _recipe(), _recipe(kernels=KernelConfig(overrides=()))
    plan = preflight(**base, cluster=_CLUSTER)
    assert preflight(**empty, cluster=_CLUSTER).to_json() == plan.to_json()
    report = plan.explain(**base)
    assert report == plan.explain(**empty)
    assert report.compilation.kernel_overrides == ()
    assert recipe_profile(**base, world_size=2, role="trainer") == recipe_profile(**empty, world_size=2, role="trainer")
    with pytest.raises(ValueError, match="kernel_overrides"):
        plan.explain(**base, observed=RuntimeReceipt(rank=1, kernel_overrides=_receipt()))


def test_planned_kernel_changes_only_operator_identity():
    base, requested = _recipe(), _requested()
    plan = preflight(**requested, cluster=_CLUSTER)
    wire = plan.to_json()
    assert any(check.fields == ("model.kernels.overrides",) for check in plan.require_valid().pending)
    comp = plan.explain(**requested).compilation
    (item,) = comp.kernel_overrides
    assert (item.role, item.requested, item.resolved) == ("trainer", "fused_swiglu", _IMPLEMENTATION)
    assert item.paths == _PATHS
    assert item.status == "pending" and item.observed is None
    assert replace(comp, kernel_overrides=()) == preflight(**base, cluster=_CLUSTER).explain(**base).compilation
    assert plan.to_json() == wire
    before = recipe_profile(**base, world_size=2, role="trainer")
    after = recipe_profile(**requested, world_size=2, role="trainer")
    assert {key for key in before if before[key] != after[key]} == {"operators"}
    assert _IMPLEMENTATION in after["operators"]
    assert "cuda:1" not in after["operators"]
    requested["train"].log_interval = 3
    assert recipe_profile(**requested, world_size=2, role="trainer") == after


def test_compare_exact_binding_from_one_rank():
    recipe = _requested()
    plan = preflight(**recipe, cluster=_CLUSTER)
    raw = json.loads(json.dumps(_receipt()))
    actual = RuntimeReceipt(rank=1, world_size=2, recipe_sha256=plan.recipe_sha256, kernel_overrides=raw)
    (item,) = plan.explain(**recipe, observed=actual).compilation.kernel_overrides
    assert item.status == "verified"
    assert tuple(obs.path for obs in item.observed) == item.paths
    assert {obs.device for obs in item.observed} == {"cuda:1"}
    raw["observed"].clear()
    assert len(item.observed) == len(_PATHS)
    with pytest.raises(ValueError, match="world_size"):
        plan.explain(**recipe, observed=replace(actual, world_size=4))


def test_explicit_component_cache_tracks_the_installed_implementation(monkeypatch):
    from importlib import metadata

    def profile(recipe):
        return recipe_profile(**recipe, world_size=2, role="trainer")

    base, candidate = _recipe(), _requested()
    original = profile(base)
    with monkeypatch.context() as patch:
        patch.setattr(metadata, "version", lambda name: "0.5.0+first")
        first = profile(candidate)
        patch.setattr(metadata, "version", lambda name: "0.5.0+second")
        second = profile(candidate)
        assert profile(base) == original
    assert {key for key in first if first[key] != second[key]} == {"operators"}


@pytest.mark.parametrize(
    "bad",
    [
        {"role": "generator"},
        {"rank": 0},
        {"rank": True},
        {"observed": None},
        {"observed": []},
        {"observed": _receipt(_PATHS[:-1])["observed"]},
        {"path": _PATHS[1]},
        {"path": "layers.36.feed_forward.activation_fn"},
        {"device": "cpu"},
        {"device": "cuda:0"},
        {"implementation": "SwiGLU"},
    ],
)
def test_reject_inconsistent_worker_evidence(bad):
    recipe = _requested()
    plan = preflight(**recipe, cluster=_CLUSTER)
    raw = _receipt()
    if bad.keys() & raw.keys():
        raw.update(bad)
    else:
        raw["observed"][0].update(bad)
    with pytest.raises(ValueError, match="kernel_overrides"):
        plan.explain(**recipe, observed=RuntimeReceipt(rank=1, kernel_overrides=raw))


def test_pipeline_rank_cannot_verify_the_whole_tree():
    # Verify the Grain restriction separately from the earlier PP receipts.
    recipe = _requested(pp=2, num_pp_microbatches=2)
    with pytest.raises(ValueError, match="Grain FusedSwiGLU.*TP=PP=CP=EP=1"):
        preflight(**recipe, cluster=_CLUSTER).require_valid()
    train = make_test_train_config(data_loading="full_preload")
    recipe = _requested(train=train, pp=2, num_pp_microbatches=2)
    plan = preflight(**recipe, cluster=_CLUSTER)
    for paths in ((), _PATHS[18:]):
        actual = RuntimeReceipt(rank=1, kernel_overrides=_receipt(paths))
        (item,) = plan.explain(**recipe, observed=actual).compilation.kernel_overrides
        assert item.status == "pending"
        assert tuple(obs.path for obs in item.observed) == paths


def test_same_world_size_does_not_make_a_data_parallel_receipt_pipeline_evidence():
    train = make_test_train_config(data_loading="full_preload")
    dp = _requested(train=train)
    pp = _requested(train=train, pp=2, num_pp_microbatches=2)
    dp_plan = preflight(**dp, cluster=_CLUSTER)
    pp_plan = preflight(**pp, cluster=_CLUSTER)
    actual = RuntimeReceipt(rank=1, world_size=2, kernel_overrides=_receipt())
    assert dp_plan.explain(**dp, observed=actual).compilation.kernel_overrides[0].status == "verified"
    (item,) = pp_plan.explain(**pp, observed=actual).compilation.kernel_overrides
    assert item.status == "pending" and tuple(obs.path for obs in item.observed) == _PATHS
    with pytest.raises(ValueError, match="recipe_sha256"):
        pp_plan.explain(**pp, observed=replace(actual, recipe_sha256=dp_plan.recipe_sha256))
    with pytest.raises(ValueError, match="missing bindings"):
        dp_plan.explain(**dp, observed=replace(actual, kernel_overrides=_receipt(_PATHS[18:])))


def test_stale_preflight_and_rank_receipts_are_rejected_after_resize():
    recipe = _requested()
    plan = preflight(**recipe, cluster=_CLUSTER)
    with pytest.raises(ValueError, match="Recipe differs"):
        plan.explain(**_recipe())
    resized = preflight(**recipe, cluster=ClusterConfig(gpus_per_node=4))
    with pytest.raises(ValueError, match="world_size"):
        resized.explain(**recipe, observed=RuntimeReceipt(rank=1, world_size=2, kernel_overrides=_receipt()))
    assert resized.explain(**recipe).compilation.kernel_overrides[0].status == "pending"


def test_cpu_resolution_never_imports_the_worker():
    import subprocess
    import sys

    script = """
import sys
from tests.test_plan_kernel_overrides import _requested, _CLUSTER, preflight, recipe_profile
recipe = _requested()
preflight(**recipe, cluster=_CLUSTER).explain(**recipe)
recipe_profile(**recipe, world_size=2, role="trainer")
assert not {"torch", "torchtitan", "torchtitan_recipes", "titaninfra.kernels"} & sys.modules.keys()
"""
    subprocess.run([sys.executable, "-c", script], check=True)


@pytest.mark.parametrize(
    "device,missing_sha,error",
    [("cuda:0", False, None), ("cuda:0", True, "recipe_sha256"), ("cuda:7", False, "cuda:0")],
)
def test_rl_trainer_kernel_receipt_requires_recipe_and_visible_rank_device(device, missing_sha, error):
    from tests.rl.public_config_fixtures import _generator, _make_config, _resources
    from titaninfra.config import RendererConfig

    config = _make_config(
        model=make_test_model_config(
            name="qwen3/0.6B", dp_shard=1, attn_backend="varlen", attn_mask_type="block_causal",
            kernels=KernelConfig(overrides=(FusedSwiGLU(),)),
        ),
        resources=_resources(trainer_gpus=1, generator_gpus=1, max_concurrent_rollouts=4),
        renderer=RendererConfig(family="qwen3"),
        generator=_generator(
            stop_token_ids=(151645, 151643), enforce_eager=True, enable_prefix_caching=False, async_scheduling=False
        ),
    )
    plan = preflight(rl=config, cluster=_CLUSTER)
    (pending,) = plan.explain(rl=config).compilation.kernel_overrides
    assert pending.status == "pending"
    actual = RuntimeReceipt(
        rank=0,
        recipe_sha256=None if missing_sha else plan.recipe_sha256,
        kernel_overrides=_receipt(_PATHS[:28], rank=0, device=device),
    )
    if error:
        with pytest.raises(ValueError, match=error):
            plan.explain(rl=config, observed=actual)
        return
    (item,) = plan.explain(rl=config, observed=actual).compilation.kernel_overrides
    assert item.role == "trainer" and item.status == "verified"
