"""Worker receipts measure only their own process, independently of scalar logging."""

import json
import os
import sys
from collections import Counter
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from tests.conftest import make_test_train_config
from titaninfra.config import LoggingConfig
from titaninfra.monitoring.lifecycle import resolve_lifecycle
from titaninfra.monitoring.output import RunOutput
from titaninfra.monitoring.workers import WorkerLoggingOutput


@pytest.fixture(autouse=True)
def no_optional_adapters(monkeypatch):
    # Scalar sinks are disabled. Exercise the receipt even on a config-only installation.
    monkeypatch.setitem(
        sys.modules,
        "titaninfra.monitoring.adapters",
        SimpleNamespace(open_structured_logging=lambda *a, **kw: nullcontext()),
    )


@pytest.mark.parametrize("actor", [False, True])
@pytest.mark.parametrize("fail", [False, True])
def test_compiler_evidence_is_process_local(tmp_path, monkeypatch, actor, fail):
    train = make_test_train_config(dump_folder=str(tmp_path), logging=LoggingConfig(enabled=False))
    monkeypatch.setenv("TITANINFRA_COMPILE_CACHE_MODE", "warm")
    monkeypatch.setenv("TITANINFRA_COMPILE_CACHE", "private-launch-policy")
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", "/worker/build")
    counts = Counter(fxgraph_cache_hit=4)
    monkeypatch.setitem(sys.modules, "torch._dynamo.utils", SimpleNamespace(counters={"inductor": counts}))

    if actor:
        identity = resolve_lifecycle(train, inferred_task="rl")
        output = WorkerLoggingOutput(identity, role="generator", rank=1, enabled=False)
        path = output.directory / "run.json"
    else:
        output = RunOutput(train, train.model_dump, inferred_task="sft", role="trainer")
        path = output.worker_state
        assert "compile_cache" not in json.loads(output.paths.resolved_config.read_text())

    try:
        with output:
            start = json.loads(path.read_text())["compile_cache"]
            assert start["mode"] == "warm" and start["scope"] == "process"
            assert start["environment"]["TORCHINDUCTOR_CACHE_DIR"] == "/worker/build"
            assert start["events"] is None
            counts.update(fxgraph_cache_hit=1, fxgraph_cache_miss=2)
            if fail:
                raise RuntimeError("model failure")
    except RuntimeError as error:
        assert fail and str(error) == "model failure"
    state = json.loads(path.read_text())
    assert "private-launch-policy" not in path.read_text()
    assert (state["status"] == "failed") is fail
    report = state["compile_cache"]
    assert report["events"]["pid"] == os.getpid()
    assert report["events"]["fx"] == {"hits": 1, "misses": 2, "bypasses": None}
    assert report["events"]["aot"]["hits"] is None
    assert report["warm_miss_observed"] is True


@pytest.mark.parametrize("mode", [None, "auto", "cold", "off", "warm", "malformed"])
def test_no_claim_for_missing_evidence(tmp_path, monkeypatch, mode):
    train = make_test_train_config(dump_folder=str(tmp_path), logging=LoggingConfig(enabled=False))
    monkeypatch.delenv("TITANINFRA_COMPILE_CACHE_MODE", raising=False)
    if mode is not None:
        monkeypatch.setenv("TITANINFRA_COMPILE_CACHE_MODE", mode)
    monkeypatch.delitem(sys.modules, "torch._dynamo.utils", raising=False)
    with RunOutput(train, train.model_dump, inferred_task="pretrain", role="trainer") as output:
        pass
    state = json.loads(output.worker_state.read_text())
    if mode in (None, "malformed"):
        assert "compile_cache" not in state
    else:
        report = state["compile_cache"]
        assert report["events"]["status"] == "not_loaded"
        assert report["warm_miss_observed"] is None
