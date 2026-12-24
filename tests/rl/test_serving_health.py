"""A diagnostic RPC and the server's HTTP status report independent failures."""

import asyncio
import errno
import json
from itertools import chain, repeat
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest


def test_replica_progress_tracks_only_the_current_owned_server(monkeypatch):
    from titaninfra.monitoring.resources import VLLMMetrics
    from titaninfra.rl.runtime.serving_health import ReplicaProgress, probe_replica

    actor = MagicMock()
    rank = actor.flatten.return_value.slice.return_value
    identity = {"actor_pid": 7, "server_pid": 41, "server_exit": None}
    rank.health.call_one = AsyncMock(return_value=identity)
    response = SimpleNamespace(status=200, body=b'{"version":"0.35.0"}')
    http = SimpleNamespace(request=AsyncMock(return_value=response))
    samples = iter([(2, 12), (4, 44), (6, 15)])

    def scrape(sampler):
        assert sampler.url == "http://localhost:8001/metrics" and sampler.max_bytes == 262144
        now, tokens = next(samples)
        return sampler.parse(
            f"vllm:generation_tokens_total {tokens}\nvllm:num_requests_running 1\nvllm:num_requests_waiting 0\n",
            now=now,
        )

    monkeypatch.setattr(VLLMMetrics, "scrape", scrape)
    progress = ReplicaProgress("http://localhost:8001/v1", max_bytes=262144)

    def observe():
        return asyncio.run(probe_replica(1, actor, http, timeout=0.25, progress=progress))

    assert observe()["serving"]["generation_progress"] == "unknown"
    advancing = observe()["serving"]
    assert advancing["metrics"]["generation_tokens_per_second"] == 16
    assert advancing["generation_progress"] == "advancing"
    assert "series" not in advancing
    response.status = 503
    stale = observe()
    assert stale["actor"]["available"] and not stale["http"]["available"]
    assert stale["serving"]["generation_progress"] == "unknown"
    assert stale["serving"]["status"] == "stale"
    response.status = 200
    identity["server_pid"] += 1
    assert observe()["serving"]["generation_progress"] == "unknown"
    identity["server_exit"] = 9
    assert not observe()["serving"]["available"]
    rank.generate.call_one.assert_not_called()
    rank.probe.call_one.assert_not_called()


def test_unreadable_replica_version_keeps_rpc_and_http_health_independent():
    from titaninfra.rl.runtime.serving_health import ReplicaProgress, probe_replica

    actor = MagicMock()
    rank = actor.flatten.return_value.slice.return_value
    rank.health.call_one = AsyncMock(return_value={"actor_pid": 8, "server_pid": 42, "server_exit": None})
    http = SimpleNamespace(request=AsyncMock(return_value=SimpleNamespace(status=200, body=b"no version")))
    observer = ReplicaProgress("http://localhost:8002", max_bytes=4096)
    row = asyncio.run(probe_replica(0, actor, http, timeout=0.1, progress=observer))
    assert row["actor"]["available"] and row["http"]["available"]
    assert row["serving"]["status"] == "unavailable"
    assert row["serving"]["generation_progress"] == "unknown"


@pytest.mark.parametrize("fault", ["rpc", "http", "both", "none"])
def test_health_fault_scope_without_touching_generation(fault):
    from titaninfra.rl.runtime.serving_health import probe_replica

    async def hung():
        await asyncio.Event().wait()

    actor = MagicMock()
    rank = actor.flatten.return_value.slice.return_value
    rank.health.call_one = AsyncMock(
        side_effect=hung if fault in {"rpc", "both"} else None,
        return_value={"actor_pid": 8, "server_pid": 18, "server_exit": None},
    )
    http = SimpleNamespace(
        request=AsyncMock(return_value=SimpleNamespace(status=503 if fault in {"http", "both"} else 200))
    )
    report = asyncio.run(probe_replica(3, actor, http, timeout=0.05))
    assert report["replica"] == 3
    assert report["actor"]["available"] is (fault not in {"rpc", "both"})
    assert report["http"]["available"] is (fault not in {"http", "both"})
    if fault in {"rpc", "both"}:
        assert report["actor"]["error"] == "TimeoutError"
    else:
        assert report["actor"]["server_pid"] == 18
    http.request.assert_awaited_once_with("GET", "/version")
    rank.generate.call_one.assert_not_called()
    rank.probe.call_one.assert_not_called()


def test_monitor_writes_replica_identity_and_can_be_cancelled(tmp_path):
    from titaninfra.rl.runtime.serving_health import watch_replicas

    async def observe():
        path = tmp_path / "serving_health.jsonl"
        actor = MagicMock()
        rank = actor.flatten.return_value.slice.return_value
        rank.health.call_one = AsyncMock(return_value={"actor_pid": 42, "server_pid": 64, "server_exit": 7})
        http = SimpleNamespace(request=AsyncMock(side_effect=OSError("private server detail")))
        run = asyncio.create_task(watch_replicas([(actor, http)], path, interval=30, timeout=0.05))
        try:
            async with asyncio.timeout(3):
                while not path.exists() or not path.read_text().strip():
                    await asyncio.sleep(0.01)
        finally:
            run.cancel()
            with pytest.raises(asyncio.CancelledError):
                await run
        assert "private server detail" not in path.read_text()
        row = json.loads(path.read_text())
        assert row["actor"]["available"] is True
        assert row["actor"]["server_exit"] == 7
        assert row["http"] == {"available": False, "error": "OSError"}
        assert row["observed_at"] > 0

    asyncio.run(observe())


def test_health_journal_append_failure_records_monitor_outcome(tmp_path, monkeypatch):
    from titaninfra.rl.runtime.serving_health import watch_replicas

    journal = tmp_path / "serving_health.jsonl"
    actor = MagicMock()
    rank = actor.flatten.return_value.slice.return_value
    rank.health.call_one = AsyncMock(return_value={"actor_pid": 42, "server_pid": 64, "server_exit": None})
    http = SimpleNamespace(request=AsyncMock(return_value=SimpleNamespace(status=200)))
    open_path = Path.open

    def reject_journal_append(path, mode="r", *args, **kwargs):
        if path == journal and mode == "a":
            raise OSError(errno.EIO, "injected health journal write failure")
        return open_path(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", reject_journal_append)
    asyncio.run(watch_replicas([(actor, http)], journal, interval=30, timeout=0.05))

    outcome_path = tmp_path / "serving_health_failure.json"
    assert outcome_path.is_file(), "monitor failure must be recorded outside the failed journal"
    outcome = json.loads(outcome_path.read_text())
    assert outcome["scope"] == "monitoring"
    assert outcome["status"] == "failed"
    assert outcome["operation"] == "journal_append"
    assert outcome["error"] == "OSError"
    assert outcome["errno"] == errno.EIO
    assert not journal.exists()
    rank.generate.call_one.assert_not_called()


@pytest.mark.parametrize(
    ("actor_pid", "pid", "exit_code", "valid"),
    [
        (7, None, None, True),
        (7, 42, -9, True),
        (0, 42, None, False),
        (7, True, None, False),
        (7, 42, False, False),
        (7, None, 9, False),
        (7, 2**128, None, False),
    ],
)
def test_actor_heartbeat_keeps_only_owned_process_fields(actor_pid, pid, exit_code, valid):
    from titaninfra.rl.runtime.serving_health import probe_replica

    actor = MagicMock()
    identity = {"actor_pid": actor_pid, "server_pid": pid, "server_exit": exit_code}
    actor.flatten.return_value.slice.return_value.health.call_one = AsyncMock(
        return_value={**identity, "available": False, "private": object()}
    )
    http = SimpleNamespace(request=AsyncMock(return_value=SimpleNamespace(status=200)))
    row = asyncio.run(probe_replica(0, actor, http, timeout=1))
    expected = {"available": True, **identity} if valid else {"available": False, "error": "ValueError"}
    assert row["actor"] == expected
    assert row["http"] == {"available": True, "status": 200}


def test_malformed_heartbeats_leave_peers_and_recovery_visible(tmp_path, monkeypatch):
    from titaninfra.monitoring.resources import VLLMMetrics
    from titaninfra.rl.runtime.serving_health import ReplicaProgress, watch_replicas

    def scrape(sampler):
        now = sampler.last["sample_time"] + 1 if sampler.last else 1
        return sampler.parse(f"vllm:generation_tokens_total {now}", now=now)

    monkeypatch.setattr(VLLMMetrics, "scrape", scrape)
    journal = tmp_path / "replica_health.jsonl"
    replicas, progress = [], []
    healthy = SimpleNamespace(status=200, body=b'{"version":"0.35.0"}')
    for index in range(3):
        actor = MagicMock()
        identity = {"actor_pid": 10 + index, "server_pid": 20 + index, "server_exit": None}
        # Only the middle round has faulty replies. Replica 2 stays healthy.
        actor.flatten.return_value.slice.return_value.health.call_one = AsyncMock(
            side_effect=chain((identity, None if index == 0 else identity), repeat(identity))
        )
        middle = SimpleNamespace(status="private response") if index == 1 else healthy
        request = AsyncMock(side_effect=chain((healthy, middle), repeat(healthy)))
        replicas.append((actor, SimpleNamespace(request=request)))
        progress.append(ReplicaProgress(f"http://localhost:{8000 + index}", max_bytes=4096))

    async def observe():
        task = asyncio.create_task(watch_replicas(replicas, journal, interval=0.01, timeout=1, progress=progress))
        try:
            async with asyncio.timeout(3):
                while not journal.exists() or journal.read_text().count("\n") < 9:
                    assert not task.done()
                    await asyncio.sleep(0.01)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        assert task.cancelled()

    asyncio.run(observe())
    assert not (tmp_path / "replica_health_failure.json").exists()
    data = journal.read_text()
    assert "private response" not in data
    rows = [json.loads(line) for line in data.splitlines()[:9]]
    assert [row["replica"] for row in rows] == [0, 1, 2] * 3
    assert rows[3]["actor"] == rows[4]["http"] == {"available": False, "error": "ValueError"}
    for index, row in enumerate(rows[3:6]):
        assert row["actor"]["available"] is (index != 0)
        assert row["http"]["available"] is (index != 1)
        serving = row["serving"]
        if index == 2:
            assert serving["status"] == "fresh" and serving["generation_progress"] == "advancing"
        else:
            assert serving["status"] == "stale" and serving["generation_progress"] == "unknown"
            assert serving["sample_time"] == rows[index]["serving"]["sample_time"]
    for row, (actor, http) in zip(rows[6:], replicas, strict=True):
        assert row["actor"]["available"] and row["http"]["available"]
        assert row["serving"]["status"] == "fresh"
        assert row["serving"]["generation_progress"] == "advancing"
        rank = actor.flatten.return_value.slice.return_value
        rank.generate.call_one.assert_not_called()
        rank.probe.call_one.assert_not_called()
        rank.close.call_one.assert_not_called()
        assert all(call.args == ("GET", "/version") for call in http.request.await_args_list)
