"""Compiler receipts observe the current process without forcing a compiler import."""

import json
import os
import subprocess
import sys
from collections import Counter, defaultdict, deque
from types import ModuleType, SimpleNamespace

import pytest

from titaninfra.compile_cache.artifacts import COMPILER_CACHE_OPTIONS
from titaninfra.compile_cache.observations import CompilerObservations, observed_environment, process_compiler_totals

_UTILS = "torch._dynamo.utils"
_UNKNOWN = {"hits": None, "misses": None, "bypasses": None}
_INDUCTOR = {
    "async_compile_cache_miss": None,
    "async_compile_cache_hit": None,
    "select_algorithm_autotune": None,
    "select_algorithm_num_precompiles": None,
}


@pytest.fixture
def utils(monkeypatch):
    module = ModuleType(_UTILS)
    module.counters = defaultdict(Counter)
    monkeypatch.setitem(sys.modules, _UTILS, module)
    return module


def test_no_torch_import_or_implicit_initialization():
    code = """
import sys
from titaninfra.compile_cache.artifacts import COMPILER_CACHE_OPTIONS
from titaninfra.compile_cache.observations import CompilerObservations, observed_environment, process_compiler_totals
assert CompilerObservations().finish()["status"] == "not_loaded"
assert process_compiler_totals()["status"] == "not_loaded"
observed_environment()
assert not any(name == "torch" or name.startswith("torch.") for name in sys.modules)
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=20)


@pytest.mark.parametrize("before", [None, "", "0", "random", "42"])
def test_torchtitan_seed_observation_keeps_parent_counts_and_child_environment(utils, monkeypatch, before):
    from titaninfra.compile_cache.observations import TorchTitanSeed
    from titaninfra.monitoring.compiler import CompilerReceipt, bind_compiler_seed

    monkeypatch.setenv("TITANINFRA_COMPILE_CACHE_MODE", "warm")
    monkeypatch.setenv("TITANINFRA_COMPILE_CACHE_LAUNCH_ID", "a" * 32)
    if before is None:
        monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    else:
        monkeypatch.setenv("PYTHONHASHSEED", before)
    state = {}
    receipt = CompilerReceipt(state)
    seed = TorchTitanSeed.start()
    monkeypatch.setenv("PYTHONHASHSEED", "42")
    engine = SimpleNamespace(compiler_seed_change=seed.observed(2**32 + 42))
    bind_compiler_seed(SimpleNamespace(_compiler_receipt=receipt), engine)
    utils.counters["inductor"].update(fxgraph_cache_hit=2)
    utils.counters["aot_autograd"].update(autograd_cache_miss=1)
    receipt.finish()
    report = state["compile_cache"]
    assert report["environment"].get("PYTHONHASHSEED") == before
    assert os.environ["PYTHONHASHSEED"] == "42"
    assert report["events"].get("torchtitan_pythonhashseed") == ("42" if before != "42" else None)
    assert report["events"]["status"] == "observed"
    assert report["events"]["fx"]["hits"] == 2 and report["warm_miss_observed"] is True


@pytest.mark.parametrize("fault", ["launch", "before", "other_option", "seed", "after", "pid", "unmanaged"])
def test_seed_observer_preserves_attribution_guards(utils, monkeypatch, fault):
    from titaninfra.compile_cache.observations import TorchTitanSeed

    monkeypatch.setenv("PYTHONHASHSEED", "0")
    monkeypatch.setenv("TITANINFRA_COMPILE_CACHE_LAUNCH_ID", "?" if fault == "unmanaged" else "a" * 32)
    obs = CompilerObservations()
    with monkeypatch.context() as during:
        if fault == "before":
            during.setenv("PYTHONHASHSEED", "1")
        if fault == "pid":
            during.setattr(os, "getpid", lambda: -1)
        if fault == "launch":
            during.setenv("TITANINFRA_COMPILE_CACHE_LAUNCH_ID", "b" * 32)
        seed = TorchTitanSeed.start()
        during.setenv("PYTHONHASHSEED", "42")
        change = seed.observed(43 if fault == "seed" else 42) if seed is not None else None
    monkeypatch.setenv("PYTHONHASHSEED", "44" if fault == "after" else "42")
    if fault == "other_option":
        monkeypatch.setenv("TORCHINDUCTOR_FX_GRAPH_CACHE", "unexpected")
    utils.counters["inductor"].update(fxgraph_cache_hit=2)
    report = obs.finish(seed_change=change)
    assert report["status"] == "environment_changed" and report["fx"] == _UNKNOWN
    assert "torchtitan_pythonhashseed" not in report


def test_missing_keys_stay_unknown_without_mutating_defaultdict(utils):
    counters = utils.counters
    report = CompilerObservations().finish()
    assert report["status"] == "no_events"
    assert report["fx"] == report["aot"] == _UNKNOWN
    assert not counters


def test_compiler_loaded_after_begin(monkeypatch, utils):
    monkeypatch.delitem(sys.modules, _UTILS)
    observation = CompilerObservations()
    monkeypatch.setitem(sys.modules, _UTILS, utils)
    utils.counters["inductor"].update(fxgraph_cache_miss=2)
    utils.counters["aot_autograd"].update(autograd_cache_miss=1, autograd_cache_saved=1)
    report = observation.finish()
    assert report["status"] == "initialized_during_run"
    assert report["fx"] == _UNKNOWN | {"misses": 2}
    assert report["aot"] == _UNKNOWN | {"misses": 1}


def test_cumulative_counts_exclude_prior_activity_and_preserve_unknowns(utils):
    fx = utils.counters["inductor"]
    aot = utils.counters["aot_autograd"]
    fx.update(fxgraph_cache_hit=11, fxgraph_cache_bypass=3)
    aot.update(autograd_cache_miss=7, autograd_cache_saved=3)
    observation = CompilerObservations()
    fx.update(fxgraph_cache_hit=2, fxgraph_cache_miss=2)
    aot.update(autograd_cache_hit=1, autograd_cache_bypass=2, total=5, ok=5)
    utils.counters["stats"].update(unique_graphs=2)
    utils.counters["graph_break"]["private traceback"] += 1
    report = observation.finish()
    assert report["status"] == "observed" and report["start_pid"] == report["pid"] == os.getpid()
    assert report["fx"] == {"hits": 2, "misses": 2, "bypasses": 0}
    assert report["aot"] == {"hits": 1, "misses": 0, "bypasses": 2}
    assert report["dynamo_recompiles"] is None
    assert "private traceback" not in json.dumps(report, allow_nan=False)
    assert fx["fxgraph_cache_hit"] == 13 and aot["autograd_cache_miss"] == 7
    assert CompilerObservations().finish()["fx"] == dict.fromkeys(_UNKNOWN, 0)


def test_raw_inductor_counts_do_not_relabel_async_requests_as_compilations(utils):
    fx = utils.counters["inductor"]
    fx.update(async_compile_cache_miss=11, select_algorithm_autotune=8)
    observation = CompilerObservations()
    fx.update(async_compile_cache_miss=4, async_compile_cache_hit=2, select_algorithm_num_precompiles=7)
    report = observation.finish()
    assert report["status"] == "observed"
    assert report["inductor"] == dict(
        async_compile_cache_miss=4,
        async_compile_cache_hit=2,
        select_algorithm_autotune=0,
        select_algorithm_num_precompiles=7,
    )
    assert report["fx"] == report["aot"] == _UNKNOWN
    totals = process_compiler_totals()
    assert totals["inductor"]["async_compile_cache_miss"] == 15
    assert totals["inductor"]["select_algorithm_autotune"] == 8
    fx["select_algorithm_autotune"] = 7
    assert observation.finish()["status"] == "reset"
    assert observation.finish()["inductor"] == _INDUCTOR


def test_guarded_recompiles_are_process_deltas_only(utils):
    history = utils._compilation_metrics = deque(maxlen=64)
    observation = CompilerObservations()
    for reason in (None, "private shape and source"):
        history.append(
            SimpleNamespace(
                is_forward=True, is_runtime=False, fail_type=None, has_guarded_code=True, recompile_reason=reason
            )
        )
    report = observation.finish()
    assert report["status"] == "observed"
    assert report["dynamo_guarded_compiles"] == 2 and report["dynamo_recompiles"] == 1
    assert "private" not in json.dumps(report)
    assert process_compiler_totals()["dynamo_recompiles"] is None


@pytest.mark.parametrize(
    "name",
    [
        "TRITON_CACHE_DIR",
        "TITANINFRA_COMPILE_CACHE_LAUNCH_ID",
        "TITANINFRA_COMPILE_CACHE_MODE",
        *COMPILER_CACHE_OPTIONS,
    ],
)
def test_managed_environment_change_prevents_counter_attribution(utils, monkeypatch, name):
    monkeypatch.setenv("TITANINFRA_COMPILE_CACHE_MODE", "auto")
    monkeypatch.setenv("TITANINFRA_COMPILE_CACHE_LAUNCH_ID", "a" * 32)
    monkeypatch.setenv("TRITON_CACHE_DIR", "/a")
    observation = CompilerObservations()
    utils.counters["inductor"].update(fxgraph_cache_hit=5, select_algorithm_autotune=2)
    monkeypatch.setenv(name, "b" * 32)
    report = observation.finish()
    assert report["status"] == "environment_changed"
    assert report["fx"] == report["aot"] == _UNKNOWN
    assert report["inductor"] == _INDUCTOR and report["dynamo_recompiles"] is None


@pytest.mark.parametrize("reset", ["decrease", "deleted", "replaced", "cleared", "root"])
def test_detect_counter_resets_even_when_replacement_is_larger(utils, reset):
    counters = utils.counters
    fx = counters["inductor"]
    fx["fxgraph_cache_hit"] = 4
    observation = CompilerObservations()
    if reset == "decrease":
        fx["fxgraph_cache_hit"] = 1
    elif reset == "deleted":
        del fx["fxgraph_cache_hit"]
    elif reset == "replaced":
        counters["inductor"] = Counter(fxgraph_cache_hit=8)
    elif reset == "cleared":
        counters.clear()
        counters["inductor"]["fxgraph_cache_hit"] = 8
    else:
        utils.counters = {"inductor": Counter(fxgraph_cache_hit=8)}
    report = observation.finish()
    assert report["status"] == "reset" and report["fx"] == _UNKNOWN


def test_fork_does_not_report_parent_counts(utils, monkeypatch):
    observation = CompilerObservations()
    utils.counters["inductor"]["fxgraph_cache_hit"] = 2
    parent = os.getpid()
    monkeypatch.setattr(os, "getpid", lambda: parent + 1)
    report = observation.finish()
    assert report["status"] == "pid_changed" and report["pid"] != report["start_pid"]
    assert report["fx"] == report["aot"] == _UNKNOWN


@pytest.mark.parametrize("value", [None, False, -1, 2.5, float("inf"), object()])
def test_malformed_baselines_cannot_become_hits(utils, value):
    fx = utils.counters["inductor"]
    fx["fxgraph_cache_hit"] = value
    observation = CompilerObservations()
    fx["fxgraph_cache_hit"] = 8
    report = observation.finish()
    assert report["fx"]["hits"] is None
    json.dumps(report, allow_nan=False)


def test_unavailable_counters(utils):
    del utils.counters
    observation = CompilerObservations()
    utils.counters = {"inductor": Counter(fxgraph_cache_hit=2)}
    report = observation.finish()
    assert report["status"] == "unavailable" and report["fx"] == _UNKNOWN


def test_environment_allowlist_excludes_credentials_and_raw_launch_configuration(monkeypatch):
    allowed = {
        "TORCHINDUCTOR_CACHE_DIR": "/workspace/inductor",
        "TRITON_CACHE_DIR": "/workspace/triton",
        "FLASHINFER_WORKSPACE_BASE": "/workspace/flashinfer",
        "VLLM_CACHE_ROOT": "/workspace/vllm",
        "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR": "/workspace/tuning",
        "PYTHONHASHSEED": "0",
        "TORCHINDUCTOR_FX_GRAPH_CACHE": "1",
        "TORCH_COMPILE_FORCE_DISABLE_CACHES": "1",
        "CUDA_CACHE_DISABLE": "1",
    }
    denied = dict.fromkeys(
        ("API_KEY", "TITANINFRA_COMPILE_CACHE", "TORCHINDUCTOR_TOKEN", "CACHE_ROOT_SECRET"), "secret"
    )
    monkeypatch.setattr(os, "environ", {**allowed, **denied})
    assert observed_environment() == allowed


@pytest.mark.parametrize("decreased", [False, True])
def test_first_new_shape_after_a_hit_can_copy_the_inductor_bucket(utils, decreased):
    counters = utils.counters
    counters["inductor"]["fxgraph_cache_hit"] = 2
    counters["aot_autograd"]["autograd_cache_hit"] = 1
    observation = CompilerObservations()
    # Torch 2.16 pattern_matcher.init_once_fakemode restores a copy after tracing.
    counters["inductor"] = counters["inductor"].copy()
    counters["inductor"]["fxgraph_cache_miss"] = 2
    counters["aot_autograd"]["autograd_cache_miss"] = 1
    if decreased:
        counters["inductor"]["fxgraph_cache_hit"] = 1
    result = observation.finish()
    assert result["fx_group_replaced"] is True
    if decreased:
        assert result["status"] == "reset" and result["fx"] == _UNKNOWN
    else:
        assert result["status"] == "observed"
        assert result["fx"] == {"hits": 0, "misses": 2, "bypasses": None}
        assert result["aot"] == {"hits": 0, "misses": 1, "bypasses": None}


def test_process_totals_are_one_snapshot_without_a_synthetic_baseline(utils):
    fx = utils.counters["inductor"]
    fx.update(fxgraph_cache_hit=9, fxgraph_cache_miss=0, fxgraph_cache_bypass=1)
    utils.counters["aot_autograd"].update(autograd_cache_miss=3, total=12)
    report = process_compiler_totals()
    assert report == {
        "status": "observed",
        "pid": os.getpid(),
        "fx": {"hits": 9, "misses": 0, "bypasses": 1},
        "aot": _UNKNOWN | {"misses": 3},
        "inductor": _INDUCTOR,
        "dynamo_guarded_compiles": None,
        "dynamo_recompiles": None,
    }
    fx["fxgraph_cache_hit"] += 2
    assert process_compiler_totals()["fx"]["hits"] == 11
    assert report["fx"]["hits"] == 9
    assert json.loads(json.dumps(report, allow_nan=False)) == report


def test_process_totals_preserve_empty_and_malformed_counters(utils):
    report = process_compiler_totals()
    assert report["status"] == "no_events" and report["fx"] == report["aot"] == _UNKNOWN
    assert not utils.counters
    utils.counters["inductor"]["fxgraph_cache_hit"] = 4
    utils.counters["aot_autograd"]["autograd_cache_hit"] = float("nan")
    report = process_compiler_totals()
    assert report["status"] == "unavailable" and report["fx"] == report["aot"] == _UNKNOWN
    json.dumps(report, allow_nan=False)
