import json
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from titaninfra.config import LoggingConfig
from titaninfra.monitoring import lifecycle
from titaninfra.planning.elastic_agent import ADMITTED, KEYS, Membership, Scope

_PLAN = "b" * 64
_FIRST = Membership(owner="a" * 64, epoch="1" * 64, generation=0)
_SECOND = Membership(owner=_FIRST.owner, epoch="2" * 64, generation=1)


def _train(root):
    return SimpleNamespace(logging=LoggingConfig(enabled=False), dump_folder=str(root))


def _env(member, *, agent=0, size=1, retries=0, plan=_PLAN):
    scope = Scope("test-job", "rank", plan)
    return {
        ADMITTED: plan or "",
        "TORCHELASTIC_RUN_ID": scope.run_id,
        "TORCHELASTIC_USE_AGENT_STORE": "True",
        "TORCHELASTIC_RESTART_COUNT": str(retries),
        "ROLE_NAME": scope.role,
        "GROUP_RANK": str(agent),
        "GROUP_WORLD_SIZE": str(size),
        "WORLD_SIZE": str(size),
        "RANK": str(agent),
        "LOCAL_WORLD_SIZE": "1",
        "LOCAL_RANK": "0",
        **member.environment(scope, agent, size),
    }


@pytest.fixture
def worker(tmp_path, monkeypatch):
    monkeypatch.setattr(lifecycle, "_ORDINALS", {})
    monkeypatch.delenv("TITANINFRA_RUN_IDENTITY", raising=False)
    monkeypatch.setenv("TITANINFRA_PLAN", str(tmp_path / "must-not-be-reread"))
    for key, value in _env(_FIRST).items():
        monkeypatch.setenv(key, value)
    return _train(tmp_path)


def _claim(train, plan=_PLAN):
    return lifecycle.resolve_lifecycle(train, inferred_task="sft", plan_sha256=plan, timeout_seconds=15)


def test_launcher_checks_slot_before_consuming_it(worker, monkeypatch):
    first, second = _claim(worker), _claim(worker)
    assert (first.membership_slot, second.membership_slot) == (0, 1)
    assert first.run_id != second.run_id
    before = first.paths.attempt_root.stat()
    monkeypatch.setattr(lifecycle, "_ORDINALS", {})
    monkeypatch.setenv("TORCHELASTIC_RESTART_COUNT", "8")
    for invalid in (
        second,  # Valid current epoch, wrong call.
        replace(second, membership_slot=0),  # Cannot move a different identity into this slot.
        replace(first, membership_slot=None),
        replace(first, membership_slot=False),
        replace(first, membership_slot=-1),
        replace(first, rendezvous_id="test-job", membership_slot=None),
        replace(first, restart_count=8),
        replace(first, plan_sha256=None),
    ):
        monkeypatch.setenv("TITANINFRA_RUN_IDENTITY", invalid.to_json())
        with pytest.raises(ValueError, match="slot|membership|lineage|configuration"):
            _claim(worker)
    monkeypatch.setenv("TITANINFRA_RUN_IDENTITY", first.to_json())
    assert _claim(worker) == first
    assert first.paths.attempt_root.stat().st_mtime_ns == before.st_mtime_ns
    with pytest.raises(ValueError, match="slot"):
        _claim(worker)
    monkeypatch.setenv("TITANINFRA_RUN_IDENTITY", second.to_json())
    assert _claim(worker) == second


def test_launcher_cannot_fall_back_or_cross_epochs(worker, monkeypatch):
    first = _claim(worker)
    monkeypatch.setenv("TITANINFRA_RUN_IDENTITY", first.to_json())
    for member in (replace(_FIRST, epoch="3" * 64), replace(_FIRST, owner="c" * 64), _SECOND):
        for key, value in _env(member).items():
            monkeypatch.setenv(key, value)
        with pytest.raises(ValueError, match="lineage"):
            _claim(worker)
    monkeypatch.delenv(KEYS[0])
    with pytest.raises(ValueError, match="missing agent proof"):
        _claim(worker)
    for key in (*KEYS, ADMITTED):
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(ValueError, match="membership"):
        _claim(worker)
    monkeypatch.delenv("TITANINFRA_RUN_IDENTITY")
    legacy = _claim(worker, None)
    record = json.loads(legacy.to_json())
    assert "membership_slot" not in record and "plan_sha256" not in record
    assert legacy.rendezvous_id == "test-job"
    assert lifecycle.RunIdentity.from_json(legacy.to_json()) == legacy


def test_plan_mismatch_precedes_claim_and_disabled_output_keeps_scope(worker, monkeypatch, tmp_path):
    from tests.conftest import make_test_train_config
    from titaninfra.monitoring.output import RunOutput

    with pytest.raises(ValueError, match="admitted plan mismatch"):
        _claim(worker, "d" * 64)
    assert not (tmp_path / "logs").exists()
    monkeypatch.setattr(RunOutput, "_code", staticmethod(lambda: {}))
    monkeypatch.setattr(RunOutput, "_versions", staticmethod(lambda: {}))
    train = make_test_train_config(dump_folder=str(tmp_path), logging={"enabled": False, "run_id": "explicit"})
    with RunOutput(
        train, lambda: train.model_dump(mode="json"), inferred_task="sft", role="trainer", plan_sha256=_PLAN
    ) as output:
        assert output.identity.run_id == "explicit"
        assert output.monitor is None and output.metrics_sink is None
        for path in (output.worker_state, output.paths.run_manifest):
            assert json.loads(path.read_text())["elastic_membership"] == {
                "generation": 0,
                "slot": 0,
                "scope": output.identity.rendezvous_id,
            }


def test_unplanned_membership_and_legacy_rl(worker, monkeypatch):
    for key, value in _env(_SECOND, retries=9, plan=None).items():
        monkeypatch.setenv(key, value)
    ordinary = _claim(worker, None)
    assert ordinary.membership_slot == 0 and ordinary.restart_count == 1
    assert ordinary.plan_sha256 is None
    driver = lifecycle.resolve_lifecycle(worker, inferred_task="rl")
    assert driver.membership_slot is None and driver.restart_count == 9


def _rank(agent, root, port):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    train = _train(root)
    rounds = []
    for member, retries in ((_SECOND, 8 * agent), (Membership(_FIRST.owner, "3" * 64, 2), 1 - agent)):
        os.environ.update(_env(member, agent=agent, size=2, retries=retries))
        rounds.append([_claim(train).to_json(), _claim(train).to_json()])
    (Path(root) / f"{agent}.json").write_text(json.dumps(rounds))


def test_singleton_grows_then_restarts_with_different_local_retry_counts(worker, tmp_path, monkeypatch):
    import torch.distributed as dist
    import torch.multiprocessing as mp

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    initial = [_claim(worker), _claim(worker)]
    # Simulated two-agent layout over a real CPU store, with one process per agent.
    store = dist.TCPStore(host_name="127.0.0.1", port=0, is_master=True, wait_for_workers=False)
    mp.spawn(_rank, args=(tmp_path, store.port), nprocs=2)
    rounds = json.loads((tmp_path / "0.json").read_text())
    assert rounds == json.loads((tmp_path / "1.json").read_text())
    for generation, records in enumerate(rounds, start=1):
        for slot, raw in enumerate(records):
            identity = lifecycle.RunIdentity.from_json(raw)
            assert identity.membership_slot == slot and identity.restart_count == generation
            assert identity.run_id == initial[slot].run_id and identity.attempt == generation + 1
            assert identity.rendezvous_id != initial[slot].rendezvous_id
