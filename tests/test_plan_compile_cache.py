"""Offline compile-cache advice is separate from recipe identity and execution."""

import json
from dataclasses import asdict, replace

import pytest

from examples.rl.kimi_fixed_math import make_kimi_fixed_math_config
from tests.conftest import make_test_model_config, make_test_train_config
from tests.test_preflight_mini_grain import _dist_muon_config
from tests.test_preflight_recovery import _digest, _selection
from titaninfra.config import ClusterConfig, CompileCacheConfig, preflight
from titaninfra.planning.resolution import CompileCostReceipt, RuntimeReceipt, compile_break_even


def test_launch_policy_is_offline_and_excluded_from_checkpoint_identity(monkeypatch):
    model = make_test_model_config(name="qwen3/8B")
    train = make_test_train_config(seq_len=8, steps=3, scheduler={"warmup_steps": 0})
    checkpoint = _selection() | {"receipt": _digest("seal")}
    plan = preflight(model=model, train=train, cluster=ClusterConfig(gpus_per_node=4), checkpoint=checkpoint)
    wire = plan.to_json()
    observed = RuntimeReceipt(rank=0, checkpoint_receipt=checkpoint["receipt"], update_step=2)
    monkeypatch.setenv("TITANINFRA_COMPILE_CACHE", "not valid JSON")
    monkeypatch.setattr(CompileCacheConfig, "from_env", lambda: pytest.fail("offline inspection read the environment"))
    baseline = plan.explain(model=model, train=train, observed=observed)
    default = baseline.compilation.compile_cache
    assert default.mode == "auto" and default.break_even is None
    assert {
        "local_compile_regions",
        "worker_compatibility",
        "accepted_artifacts",
        "hits",
        "misses",
        "recompiles",
        "native_builds",
    } <= set(default.pending_facts)
    policy = CompileCacheConfig(
        mode="warm", directory="/private/local", shared_directory="/private/seed", seed_sha256="a" * 64
    )
    report = plan.explain(model=model, train=train, observed=observed, compile_cache=policy)
    assert report.compilation.compile_cache == replace(default, mode="warm")
    serialized = json.dumps(asdict(report))
    for value in ("directory", "shared_directory", "seed_sha256", "/private", "a" * 64):
        assert value not in serialized and value not in repr(report)
    assert plan.to_json() == wire
    with pytest.raises(TypeError, match="CompileCacheConfig"):
        plan.explain(model=model, train=train, compile_cache={"mode": "off"})


@pytest.mark.parametrize("mode", ["auto", "warm", "cold", "off"])
def test_cache_never_changes_explicit_model_policy(mode):
    model = make_test_model_config(name="qwen3/8B", compile=True, local_compile_regions=("rope",))
    train = make_test_train_config(data_loading="full_preload")
    plan = preflight(model=model, train=train, cluster=ClusterConfig(gpus_per_node=2))
    seed = {"shared_directory": "/readonly", "seed_sha256": "b" * 64} if mode == "warm" else {}
    policy = CompileCacheConfig(mode=mode, **seed)
    base = plan.explain(model=model, train=train).compilation
    comp = plan.explain(model=model, train=train, compile_cache=policy).compilation
    assert replace(comp, compile_cache=base.compile_cache) == base
    assert comp.local_compile_regions.resolved == ("rope",)
    assert comp.compile_cache.mode == mode
    assert comp.compile_cache.eligible_regions == (("rope",) if mode in ("auto", "warm") else ())
    assert "local_compile_regions" not in comp.compile_cache.pending_facts


def test_mini_model_regions_and_optimizer_compilation_are_independent():
    model, train = _dist_muon_config(2, 4)
    for enable in (False, True):
        recipe = train.model_copy(update={"optimizer": {"dist_muon_compile_ns": enable}})
        plan = preflight(model=model, train=recipe, cluster=ClusterConfig(gpus_per_node=8))
        comp = plan.explain(model=model, train=recipe).compilation
        assert comp.local_compile_regions.resolved == ()
        assert comp.compile_cache.eligible_regions == (("dist_muon_compile_ns",) if enable else ())
        assert "local_compile_regions" not in comp.compile_cache.pending_facts


def test_rl_reports_only_requested_tuning_without_inferring_generator_kernels():
    rl = make_kimi_fixed_math_config(dump_folder="runs/test", ckpt_subdir="checkpoints", max_prompt_tokens=384)
    for tune in (False, True):
        recipe = rl.model_copy(update={"flex_attention_autotune": tune})
        plan = preflight(rl=recipe, cluster=ClusterConfig(gpus_per_node=8))
        comp = plan.explain(rl=recipe).compilation
        assert comp.compile_cache.eligible_regions == (("flex_attention_autotune",) if tune else ())
        assert "local_compile_regions" in comp.compile_cache.pending_facts
        assert comp.generator_enforce_eager and comp.trainer_graph.mode == "off"


def test_short_run_requires_matched_evidence_and_strictly_positive_net_savings():
    costs = dict(expected_calls=3, measured_savings_per_call_s=0.1, exposed_setup_s=0.3)
    assert compile_break_even() is None
    assert compile_break_even(**costs) is None
    assert compile_break_even(**costs, comparable=False) is None
    assert compile_break_even(**costs, comparable=True) is False
    for key in costs:
        assert compile_break_even(**(costs | {key: None}), comparable=True) is None
    for calls, savings, worthwhile in ((0, 1.0, False), (4, 0.1, True), (3, -0.1, False)):
        assert (
            compile_break_even(
                expected_calls=calls, measured_savings_per_call_s=savings, exposed_setup_s=0.3, comparable=True
            )
            is worthwhile
        )


def test_explain_one_region_without_changing_the_plan_or_assuming_a_hit():
    model = make_test_model_config(name="qwen3/8B", compile=True, local_compile_regions=("rope",))
    train = make_test_train_config(data_loading="full_preload")
    plan = preflight(model=model, train=train, cluster=ClusterConfig(gpus_per_node=2))
    wire = plan.to_json()
    cost = CompileCostReceipt(region="rope", expected_calls=4, measured_savings_per_call_s=0.1, exposed_setup_s=0.3)

    def explain(measurement, mode="auto"):
        return plan.explain(
            model=model,
            train=train,
            observed=RuntimeReceipt(rank=1, compile_cost=measurement),
            compile_cache=CompileCacheConfig(mode=mode),
        ).compilation.compile_cache

    assert explain(cost).break_even is None
    paired = replace(cost, comparable=True)
    assert explain(paired).break_even is True
    assert explain(paired).measurement == paired
    assert "hits" in explain(paired).pending_facts
    assert explain(replace(paired, expected_calls=3)).break_even is False
    assert explain(replace(paired, exposed_setup_s=None)).break_even is None
    assert explain(paired, "cold").eligible_regions == ()
    assert explain(paired, "cold").break_even is True
    with pytest.raises(ValueError, match="region"):
        explain(replace(paired, region="loss"))
    with pytest.raises(TypeError, match="CompileCostReceipt"):
        explain({"region": "rope"})
    with pytest.raises(ValueError, match="finite"):
        explain(replace(paired, exposed_setup_s=float("nan")))
    assert plan.to_json() == wire
    assert plan.explain(model=model, train=train).compilation.compile_cache.break_even is None


def test_observed_factory_regions_remain_candidates_without_claiming_execution():
    model = make_test_model_config(name="qwen3_5/35B-A3B", compile=True)
    train = make_test_train_config(data_loading="full_preload")
    plan = preflight(model=model, train=train, cluster=ClusterConfig(gpus_per_node=8))
    measured = CompileCostReceipt(region="partial_rope", comparable=True)
    receipt = RuntimeReceipt(rank=0, compile_cost=measured)
    with pytest.raises(ValueError, match="region"):
        plan.explain(model=model, train=train, observed=receipt)
    observed = replace(receipt, local_compile_regions=("partial_rope", "gated_rmsnorm"))
    comp = plan.explain(model=model, train=train, observed=observed).compilation
    assert comp.compile_cache.eligible_regions == observed.local_compile_regions
    assert comp.compile_cache.measurement == measured and comp.compile_cache.break_even is None
    assert comp.local_compile_regions.status == "pending" and "hits" in comp.compile_cache.pending_facts
    for control in ("flex_attention_autotune", "dist_muon_compile_ns"):
        with pytest.raises(ValueError, match="local_compile_regions"):
            plan.explain(model=model, train=train, observed=RuntimeReceipt(rank=0, local_compile_regions=(control,)))


@pytest.mark.parametrize(
    "field,value",
    [
        ("expected_calls", True),
        ("expected_calls", -1),
        ("expected_calls", 1.5),
        ("measured_savings_per_call_s", float("inf")),
        ("measured_savings_per_call_s", True),
        ("exposed_setup_s", -1),
        ("exposed_setup_s", float("nan")),
        ("comparable", 1),
    ],
)
def test_compile_cost_rejects_invalid_measurements(field, value):
    costs = dict(expected_calls=5, measured_savings_per_call_s=1, exposed_setup_s=2, comparable=True)
    with pytest.raises(ValueError, match=field):
        compile_break_even(**(costs | {field: value}))
