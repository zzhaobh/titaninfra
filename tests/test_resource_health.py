import asyncio
import builtins
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from titaninfra.monitoring import resources


def test_cpu_roles_never_import_torch(monkeypatch):
    original = builtins.__import__

    def guarded(name, *args, **kwargs):
        assert not name.startswith("torch")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    for role in ("env", "environment", "rollout", "driver", "generator"):
        sample = resources.allocator_snapshot(role)
        assert sample["available"] is False
        assert sample["reason"] == "not a local CUDA training worker"


def test_nvml_missing_is_unavailable(monkeypatch):
    def missing(name):
        raise ImportError("NVML missing")

    monkeypatch.setattr(resources.importlib, "import_module", missing)
    result = resources.device_snapshot()
    assert result["available"] is False
    assert "NVML missing" in result["reason"]
    assert "used_bytes" not in result


def test_allocator_uninitialized_does_not_touch_device():
    cuda = SimpleNamespace(is_initialized=lambda: False)
    assert resources.allocator_snapshot("trainer", cuda=cuda)["reason"] == "CUDA not initialized"


def test_allocator_uses_uuid_not_visible_ordinal(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,1")
    cuda = SimpleNamespace(
        is_initialized=lambda: True, current_device=lambda: 0,
        get_device_properties=lambda device: SimpleNamespace(uuid="GPU-physical-three"),
        memory_stats=lambda device: {
            "allocated_bytes.all.current": 10, "reserved_bytes.all.current": 20,
            "allocated_bytes.all.peak": 15, "reserved_bytes.all.peak": 25,
            "num_alloc_retries": 2, "num_ooms": 1,
        },
    )
    result = resources.allocator_snapshot("trainer", cuda=cuda)
    assert result["gpu_uuid"] == "GPU-physical-three"
    assert result["logical_device"] == 0
    assert result["allocated_bytes"] == 10
    assert result["reserved_bytes"] == 20
    assert result["peak_allocated_bytes"] == 15
    assert result["allocation_retries"] == 2
    assert result["ooms"] == 1


def test_allocator_missing_counter_not_zero():
    cuda = SimpleNamespace(is_initialized=lambda: True, current_device=lambda: 0,
                           get_device_properties=lambda device: SimpleNamespace(),
                           memory_stats=lambda device: {})
    result = resources.allocator_snapshot("trainer", cuda=cuda)
    assert result["gpu_uuid"] is None
    assert "allocated_bytes" not in result
    assert result["missing_fields"]


def test_process_pid_reuse_is_not_same_identity():
    first = resources.ProcessIdentity(host="host", pid=42, started_at=1.0)
    reused = resources.ProcessIdentity(host="host", pid=42, started_at=2.0)
    assert first != reused


def test_colocated_device_dedup_and_unmapped():
    samples = [{"host": "h", "gpu_uuid": "GPU-1", "used_bytes": 10},
               {"host": "h", "gpu_uuid": "GPU-1", "used_bytes": 10},
               {"host": "h", "gpu_uuid": None, "used_bytes": 20}]
    assert resources.deduplicate_devices(samples) == samples[:1]


def test_sampler_bounded_queue_and_close():
    sampler = resources.HostSampler(lambda: {"ok": True}, interval=0.001, capacity=2)
    sampler.start()
    time.sleep(0.03)
    sampler.close(timeout=0.1)
    assert len(sampler.drain()) <= 2
    assert sampler.dropped > 0
    sampler.close(timeout=0.1)


def test_sampler_close_bounded_when_collector_stuck():
    entered, release = threading.Event(), threading.Event()

    def blocked():
        entered.set()
        release.wait(2)
        return {}

    sampler = resources.HostSampler(blocked, interval=0.001, capacity=1)
    sampler.start()
    assert entered.wait(1)
    started = time.monotonic()
    sampler.close(timeout=0.02)
    assert time.monotonic() - started < 0.2
    release.set()


def test_vllm_whitelist_missing_stale_and_counter_reset():
    scrape = resources.VLLMMetrics("http://unused/metrics", engine_id="engine-a", replica=0, version="0.33.1")
    body = 'vllm:kv_cache_usage_perc{model_name="m"} 0.5\nvllm:prompt_tokens_total{model_name="m"} 10\nsecret_metric 4\n'
    first = scrape.parse(body, now=10)
    assert first["metrics"]["kv_cache_usage_perc"] == 0.5
    assert "secret_metric" not in first["metrics"]
    assert "num_requests_waiting" in first["missing_fields"]
    assert "prompt_tokens_per_second" not in first["metrics"]
    second = scrape.parse(body.replace(' 10\n', ' 20\n'), now=12)
    assert second["metrics"]["prompt_tokens_per_second"] == 5
    reset = scrape.parse(body, now=13)
    assert "prompt_tokens_per_second" not in reset["metrics"]
    stale = scrape.unavailable("timeout", now=30)
    assert stale["status"] == "stale"
    assert stale["sample_time"] == 13
    assert stale["observed_at"] == 30


def test_vllm_version_fail_closed():
    scrape = resources.VLLMMetrics("http://unused/metrics", engine_id="e", replica=0, version="99.0")
    result = scrape.parse("vllm:kv_cache_usage_perc 1", now=1)
    assert result["available"] is False
    assert "unsupported" in result["reason"]


def test_vllm_timeout_and_size_are_bounded():
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/slow":
                time.sleep(0.1)
            self.send_response(200)
            self.end_headers()
            try:
                self.wfile.write(b"x" * 100)
            except BrokenPipeError:
                pass

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}"
        scrape = resources.VLLMMetrics(url + "/slow", engine_id="e", replica=0, version="0.33.1", timeout=0.01, max_bytes=32)
        assert scrape.scrape()["status"] == "unavailable"
        large = resources.VLLMMetrics(url + "/large", engine_id="e", replica=0, version="0.33.1", timeout=0.2, max_bytes=32)
        assert "size" in large.scrape()["reason"]
    finally:
        server.shutdown()
        server.server_close()


def test_phase_real_elapsed_primary_and_failure_written_first(tmp_path, monkeypatch):
    journal = resources.ResourceJournal(tmp_path, role="trainer", rank=0, interval=5)
    primary = RuntimeError("original OOM text")
    try:
        with pytest.raises(RuntimeError) as caught:
            with journal.phase("optimizer"):
                time.sleep(0.01)
                raise primary
        assert caught.value is primary
        paths = list((tmp_path / "failures" / "resources").glob("*.json"))
        assert paths
        raw = json.loads(paths[0].read_text())
        assert raw["error"] == "original OOM text"
        assert "RuntimeError" in raw["traceback"]
        events = [json.loads(line) for line in journal.path.read_text().splitlines()]
        end = [event for event in events if event["event"] == "phase" and event["stage"] == "failed"][0]
        assert end["elapsed_seconds"] >= 0.01
        assert end["unsynchronized"] is True
        assert end["phase"] == "optimizer"
        attachment = json.loads((paths[0].parent / raw["snapshot_attachment"]).read_text())
        assert attachment["resource_snapshot"]["reason"] == "failure boundary"
    finally:
        journal.close()


def test_evidence_failure_cannot_replace_primary(tmp_path, monkeypatch):
    journal = resources.ResourceJournal(tmp_path, role="env", rank=0)
    primary = ValueError("business")
    monkeypatch.setattr(journal, "snapshot", lambda **kwargs: (_ for _ in ()).throw(RuntimeError("collector")))
    try:
        with pytest.raises(ValueError) as caught:
            with journal.phase("env"):
                raise primary
        assert caught.value is primary
        raw = json.loads(next((tmp_path / "failures" / "resources").glob("*.json")).read_text())
        assert raw["error"] == "business"
        attachment = json.loads((tmp_path / "failures" / "resources" / raw["snapshot_attachment"]).read_text())
        assert "collector" in attachment["resource_snapshot"]["reason"]
    finally:
        journal.close()


def test_tool_only_counts_actual_invocation_and_session(tmp_path):
    from titaninfra.rl.environments.message import LocalToolEnv
    from titaninfra.rl.types import Sample

    journal = resources.ResourceJournal(tmp_path, role="env", rank=0)

    async def exercise():
        env = LocalToolEnv("calc", lambda args: "2")
        await env.init(Sample(sample_id="s", messages=({"role": "user", "content": "q"},)))
        with resources.observation_context(journal, session="session-1"):
            await env.step({"content": '{"name":"calc","arguments":{}}'})
            await env.step({"content": "answer"})
        await env.close()

    asyncio.run(exercise())
    journal.close()
    calls = [json.loads(line) for line in journal.path.read_text().splitlines() if json.loads(line).get("phase") == "tool.call" and json.loads(line).get("stage") == "returned"]
    assert len(calls) == 1
    assert calls[0]["session"] == "session-1"
    assert calls[0]["tool_calls"] == 1


def test_system_export_uses_wall_axis_and_no_commits():
    from titaninfra.rl.metrics_export import RLMetricsExporter

    rows, scalars = [], []
    exporter = RLMetricsExporter(sink=SimpleNamespace(emit=rows.append),
                                 loggers=[SimpleNamespace(log=lambda values, step: scalars.append((values, step)))],
                                 task="rl", run_id="r", attempt=1)
    exporter.export_system({"event": "resource", "system/sample_time": 42.5,
                            "role": "env", "scalars": {"resources/env/rss_bytes": 10}})
    assert rows[0]["system/sample_time"] == 42.5
    assert "trainer/step" not in rows[0]
    assert scalars == [({"resources/env/rss_bytes": 10}, 42.5)]


def test_message_budget_timeout_real_count_and_elapsed(tmp_path):
    from titaninfra.rl.environments.message import MessageRolloutConfig, run_message_rollout
    from titaninfra.rl.types import RolloutStatus, Sample

    class SlowEnv:
        async def init(self, sample):
            await asyncio.sleep(1)

        async def close(self):
            pass

    journal = resources.ResourceJournal(tmp_path, role="rollout", rank=0)

    async def exercise():
        with resources.observation_context(journal, session="timeout-session"):
            return await run_message_rollout(
                Sample(sample_id="slow", messages=({"role": "user", "content": "q"},)),
                environment=SlowEnv(), renderer=None, generate_ids_fn=None,
                request_id_prefix="timeout-session", policy_version=0,
                config=MessageRolloutConfig(timeout_seconds=0.02),
            )

    try:
        result = asyncio.run(exercise())
    finally:
        journal.close()
    assert result.status is RolloutStatus.ERROR_INFRA
    events = [json.loads(line) for line in journal.path.read_text().splitlines()]
    timeouts = [event for event in events if event.get("timeout_count") == 1]
    assert len(timeouts) == 1
    assert timeouts[0]["timeout_scope"] == "message_rollout_budget"
    assert timeouts[0]["elapsed_seconds"] >= 0.02
    assert timeouts[0]["session"] == "timeout-session"


def test_reader_keeps_distinct_devices_and_deduplicates_colocated(tmp_path):
    reader = resources.ResourceEventReader(tmp_path)
    event = {"role": "trainer", "rank": 0, "host": "h", "system/sample_time": 10,
             "snapshot": {"device": {"devices": [
                 {"host": "h", "gpu_uuid": "GPU-a", "device_index": 0, "used_bytes": 10},
                 {"host": "h", "gpu_uuid": "GPU-b", "device_index": 1, "used_bytes": 20},
             ]}}}
    scalars = reader.scalars(event)
    memory = {key: value for key, value in scalars.items() if key.endswith("/used_bytes")}
    assert sorted(memory.values()) == [10, 20]
    assert not any(key.endswith("/used_bytes") for key in reader.scalars({**event, "role": "generator"}))


def test_host_sampler_only_one_nvml_owner_and_every_process_rss(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(resources, "device_snapshot", lambda: calls.append(1) or {"available": True, "devices": []})
    first = resources.ResourceJournal(tmp_path, role="trainer", rank=0, interval=60)
    second = resources.ResourceJournal(tmp_path, role="rollout", rank=0, interval=60)
    first.activate()
    second.activate()
    deadline = time.monotonic() + 1
    while (first.last is None or second.last is None) and time.monotonic() < deadline:
        time.sleep(0.005)
    try:
        assert len(calls) == 1
        assert first.last["cpu"]["rss_bytes"] > 0
        assert second.last["cpu"]["rss_bytes"] > 0
        assert sum(sample.last["device"].get("reason") == "sampled by host owner" for sample in (first, second)) == 1
    finally:
        first.close()
        second.close()


def test_resource_reader_incremental_and_incomplete_line(tmp_path):
    folder = tmp_path / "h"
    folder.mkdir()
    path = folder / "events.jsonl"
    event = {"event": "resource", "role": "env", "rank": 0, "system/sample_time": 10}
    path.write_text(json.dumps(event) + "\n" + '{"event":')
    reader = resources.ResourceEventReader(tmp_path)
    assert len(reader.read()) == 1
    assert reader.read() == []
    with path.open("a") as stream:
        stream.write('"resource","role":"env","rank":0,"system/sample_time":11}\n')
    assert len(reader.read()) == 1


def test_exporter_drains_more_than_one_bounded_batch(tmp_path):
    from titaninfra.rl.metrics_export import RLMetricsExporter

    folder = tmp_path / "h"
    folder.mkdir()
    event = {"event": "resource", "role": "env", "rank": 0, "system/sample_time": 10}
    (folder / "events.jsonl").write_text((json.dumps(event) + "\n") * 5)
    emitted = []
    exporter = RLMetricsExporter(sink=SimpleNamespace(emit=emitted.append), loggers=[], task="rl", run_id="r", attempt=1)
    exporter.resource_reader = resources.ResourceEventReader(tmp_path, max_events=2)
    exporter.drain_resources()
    assert len(emitted) == 5


def test_phase_records_allocator_start_and_end_without_peak_reset(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(resources, "allocator_snapshot", lambda role: calls.append(role) or {"available": True})
    journal = resources.ResourceJournal(tmp_path, role="trainer", rank=0)
    try:
        with journal.phase("trainer.optimizer"):
            pass
        assert calls == ["trainer", "trainer"]
    finally:
        journal.close()


def test_inner_timeout_not_mislabelled_as_rollout_budget(tmp_path):
    from titaninfra.rl.environments.message import MessageRolloutConfig, run_message_rollout
    from titaninfra.rl.types import Sample

    class TimeoutEnv:
        async def init(self, sample):
            raise TimeoutError("external service deadline")

        async def close(self):
            pass

    journal = resources.ResourceJournal(tmp_path, role="rollout", rank=0)

    async def exercise():
        with resources.observation_context(journal, session="inner-timeout"):
            return await run_message_rollout(
                Sample(sample_id="s", messages=({"role": "user", "content": "q"},)),
                environment=TimeoutEnv(), renderer=None, generate_ids_fn=None,
                request_id_prefix="inner-timeout", policy_version=0,
                config=MessageRolloutConfig(timeout_seconds=1),
            )

    asyncio.run(exercise())
    journal.close()
    timeouts = [json.loads(line) for line in journal.path.read_text().splitlines() if json.loads(line).get("timeout_count") == 1]
    assert len(timeouts) == 1
    assert timeouts[0]["timeout_scope"] == "inner_operation"


def test_host_pid_reuse_is_unavailable(monkeypatch):
    identity = resources.ProcessIdentity(host="host", pid=42, started_at=1.0)
    monkeypatch.setattr(resources.psutil, "Process", lambda pid: SimpleNamespace(create_time=lambda: 2.0))
    sample = resources.host_snapshot(identity, collect_device=False)
    assert sample["cpu"]["available"] is False
    assert "PID reused" in sample["cpu"]["reason"]
    assert "rss_bytes" not in sample["cpu"]


def test_vllm_slow_trickle_has_total_deadline():
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            try:
                for _ in range(50):
                    self.wfile.write(b"x")
                    self.wfile.flush()
                    time.sleep(0.005)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        scrape = resources.VLLMMetrics(f"http://127.0.0.1:{server.server_port}/metrics", engine_id="e", replica=0,
                                       version="0.33.1", timeout=0.02, max_bytes=1024)
        started = time.monotonic()
        result = scrape.scrape()
        assert time.monotonic() - started < 0.12
        assert result["available"] is False
        assert "deadline" in result["reason"]
    finally:
        server.shutdown()
        server.server_close()


def test_activate_persists_cpu_before_background_thread_runs(tmp_path, monkeypatch):
    journal = resources.ResourceJournal(tmp_path, role="trainer", rank=0)
    monkeypatch.setattr(journal.sampler, "start", lambda: None)
    try:
        journal.activate()
        events = [json.loads(line) for line in journal.path.read_text().splitlines()]
        assert events[0]["snapshot"]["cpu"]["rss_bytes"] > 0
    finally:
        journal.close()


def test_cached_host_in_phase_is_not_projected_as_new_measurement(tmp_path):
    reader = resources.ResourceEventReader(tmp_path)
    event = {"role": "trainer", "rank": 0, "system/sample_time": 100,
             "snapshot": {"host": {"sample_time": 10, "cpu": {"available": True, "rss_bytes": 12}},
                          "allocator": {"allocated_bytes": 42}}}
    scalars = reader.scalars(event)
    assert not any(key.endswith("/rss_bytes") for key in scalars)
    assert scalars["resources/trainer/rank_0/allocated_bytes"] == 42


def test_environment_actor_records_real_timeout_and_error_envelope(tmp_path):
    from titaninfra.rl.environments.message import EnvInit
    from titaninfra.rl.services.environment import EnvironmentSessionService
    from titaninfra.rl.types import Sample

    class TimeoutEnv:
        async def init(self, sample):
            return EnvInit(messages=sample.messages)

        async def step(self, message):
            raise TimeoutError("tool transport deadline")

        async def close(self):
            pass

    journal = resources.ResourceJournal(tmp_path, role="environment", rank=0)
    service = EnvironmentSessionService(TimeoutEnv)

    async def exercise():
        with resources.observation_context(journal):
            await service.start_session("actor-session", Sample(sample_id="s", messages=({"role": "user", "content": "q"},)))
            error = await service.step_session("actor-session", {"content": "call"})
            await service.close_session("actor-session")
            return error

    result = asyncio.run(exercise())
    journal.close()
    assert result.type_name == "TimeoutError"
    events = [json.loads(line) for line in journal.path.read_text().splitlines()]
    timeouts = [event for event in events if event.get("timeout_count") == 1]
    assert len(timeouts) == 1
    assert timeouts[0]["session"] == "actor-session"
    assert timeouts[0]["timeout_scope"] == "environment_operation"
    outcomes = [event for event in events if event.get("event") == "outcome" and event.get("phase") == "env.step_session"]
    assert outcomes[0]["status"] == "error"
    assert outcomes[0]["error_type"] == "TimeoutError"


def test_vllm_pinned_installed_revision_is_whitelisted():
    version = "0.33.1.dev0+g4ba787ec9.d20261108.cu132"
    scrape = resources.VLLMMetrics("http://unused/metrics", engine_id="engine", replica=0, version=version)
    result = scrape.parse("vllm:num_requests_running 2\nvllm:kv_cache_usage_perc 0.2", now=1)
    assert result["available"] is True
    assert result["version"] == version
    assert result["metrics"]["num_requests_running"] == 2


def test_vllm_actual_pinned_latency_names():
    scrape = resources.VLLMMetrics("http://unused/metrics", engine_id="engine", replica=0, version="0.33.1")
    body = "\n".join(f"vllm:{field}_seconds_{suffix} 2" for field in (
        "inter_token_latency", "request_time_per_output_token", "request_queue_time"
    ) for suffix in ("sum", "count"))
    metrics = scrape.parse(body, now=1)["metrics"]
    assert metrics["inter_token_latency_seconds_sum"] == 2
    assert metrics["request_time_per_output_token_seconds_count"] == 2
    assert metrics["request_queue_time_seconds_sum"] == 2


def test_failure_attachment_write_cannot_truncate_primary(tmp_path, monkeypatch):
    from pathlib import Path

    journal = resources.ResourceJournal(tmp_path, role="trainer", rank=0)
    original = Path.write_text
    writes = []

    def fail_second(path, text, *args, **kwargs):
        writes.append(path)
        if len(writes) == 2:
            original(path, "{")
            raise OSError("attachment disk full")
        return original(path, text, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail_second)
    primary = RuntimeError("primary OOM")
    try:
        with pytest.raises(RuntimeError) as caught:
            with journal.phase("trainer.optimizer"):
                raise primary
        assert caught.value is primary
        raw = json.loads(writes[0].read_text())
        assert raw["error"] == "primary OOM"
        assert "RuntimeError: primary OOM" in raw["traceback"]
        assert writes[1] != writes[0]
    finally:
        journal.close()


def test_periodic_sink_failure_health_is_bounded_and_visible(tmp_path, monkeypatch, caplog):
    journal = resources.ResourceJournal(tmp_path, role="env", rank=0, interval=0.001)
    real_emit = journal.emit
    baseline = threading.Event()

    def emit(event):
        if event.get("reason") == "startup CPU baseline":
            baseline.set()
            return real_emit(event)
        raise OSError("periodic disk full " + "x" * 10000)

    monkeypatch.setattr(journal, "emit", emit)
    journal.activate()
    assert baseline.wait(1)
    deadline = time.monotonic() + 1
    while journal.sampler.dropped < 2 and time.monotonic() < deadline:
        time.sleep(0.005)
    try:
        health = journal.sampler.health()
        assert health["available"] is False
        assert health["dropped_samples"] >= 2
        assert health["error_count"] >= 2
        assert "periodic disk full" in health["first_error"]["reason"]
        assert len(health["first_error"]["reason"]) <= 2048
        assert len(health["latest_error"]["reason"]) <= 2048
        journal.close()
        assert "resource sampler unhealthy" in caplog.text
        assert "dropped_samples" in caplog.text
    finally:
        monkeypatch.setattr(journal, "emit", real_emit)
        journal.close()


def test_health_failure_does_not_replace_primary(tmp_path, monkeypatch):
    journal = resources.ResourceJournal(tmp_path, role="env", rank=0)
    journal.sampler.record_error(OSError("periodic write failed"), dropped=1)
    primary = ValueError("business primary")
    monkeypatch.setattr(journal, "emit", lambda event: (_ for _ in ()).throw(OSError("health write failed")))
    try:
        with pytest.raises(ValueError) as caught:
            with journal.phase("env.step"):
                raise primary
        assert caught.value is primary
    finally:
        journal.close()


def test_reader_file_limit_and_export_drain_fail_loudly(tmp_path):
    from titaninfra.rl.metrics_export import RLMetricsExporter

    folder = tmp_path / "h"
    folder.mkdir()
    event = {"event": "resource", "role": "env", "rank": 0, "system/sample_time": 1}
    for name in ("a", "b"):
        (folder / f"{name}.jsonl").write_text(json.dumps(event) + "\n")
    reader = resources.ResourceEventReader(tmp_path, max_files=1)
    exporter = RLMetricsExporter(sink=None, loggers=[], task="rl", run_id="r", attempt=1)
    exporter.resource_reader = reader
    with pytest.raises(ValueError, match="file limit"):
        exporter.drain_resources()
    assert reader.offsets == {}


def test_one_mib_vllm_response_event_round_trips(tmp_path):
    scrape = resources.VLLMMetrics("http://unused/metrics", engine_id="e", replica=0, version="0.33.1", max_bytes=1048576)
    line = 'vllm:kv_cache_usage_perc{model_name="m",engine="0"} 0.5\n'
    body = line * (1048576 // len(line))
    event = {"event": "serving", "serving": scrape.parse(body, now=1)}
    journal = resources.ResourceJournal(tmp_path, role="generator", rank=0, replica=0)
    try:
        journal.emit(event)
    finally:
        journal.close()
    assert journal.path.stat().st_size > 1048576
    reader = resources.ResourceEventReader(tmp_path / "resources")
    rows = reader.read() + reader.read()
    assert len(rows) == 2  # byte-bounded serving batch plus close health
    assert len(rows[0]["serving"]["series"]) == len(body.splitlines())
    assert reader.read() == []


def test_oversize_complete_line_is_not_an_incomplete_tail(tmp_path):
    folder = tmp_path / "h"
    folder.mkdir()
    path = folder / "large.jsonl"
    path.write_bytes(b'{"payload":"' + b"x" * (17 * 1024 * 1024) + b'"}\n')
    reader = resources.ResourceEventReader(tmp_path)
    with pytest.raises(ValueError, match="event size limit"):
        reader.read()
    assert reader.offsets == {}


def test_producer_and_reader_share_event_limit(tmp_path):
    journal = resources.ResourceJournal(tmp_path, role="env", rank=0)
    try:
        with pytest.raises(ValueError, match="event size limit"):
            journal.emit({"payload": "x" * (17 * 1024 * 1024)})
        assert not journal.path.exists()
    finally:
        journal.close()


def test_replica_rank_zero_resources_and_timing_are_distinct(tmp_path):
    reader = resources.ResourceEventReader(tmp_path)
    metrics = {}
    for replica, rss, elapsed in ((0, 100, 0.1), (1, 200, 0.2)):
        event = {"role": "generator", "rank": 0, "replica": replica, "system/sample_time": 1,
                 "snapshot": {"cpu": {"available": True, "rss_bytes": rss}},
                 "stage": "returned", "phase": "generator.generate", "elapsed_seconds": elapsed}
        metrics.update(reader.scalars(event))
    assert metrics["resources/generator/replica_0/rank_0/rss_bytes"] == 100
    assert metrics["resources/generator/replica_1/rank_0/rss_bytes"] == 200
    assert metrics["timing/generator/replica_0/rank_0/generator_generate_seconds"] == 0.1
    assert metrics["timing/generator/replica_1/rank_0/generator_generate_seconds"] == 0.2


@pytest.mark.parametrize("replica", [-1, True, "0", 1024])
def test_replica_scalar_identifier_is_bounded(tmp_path, replica):
    reader = resources.ResourceEventReader(tmp_path)
    with pytest.raises(ValueError, match="replica"):
        reader.scalars({"role": "generator", "rank": 0, "replica": replica, "system/sample_time": 1})


def test_journal_reuses_handle_and_bounds_pending_events(tmp_path, monkeypatch):
    opened = []
    original = Path.open

    def track(path, *args, **kwargs):
        if path.suffix == ".jsonl":
            opened.append(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", track)
    journal = resources.ResourceJournal(tmp_path, role="env", rank=0)
    for serial in range(130):
        journal.emit({"serial": serial})
        assert journal.pending_events < 64
        assert journal.pending_bytes < 65536
    journal.close()
    assert opened.count(journal.path) == 1
    rows = [json.loads(line) for line in journal.path.read_text().splitlines()]
    assert [row["serial"] for row in rows[:-1]] == list(range(130))
    assert rows[-1]["health"]["available"]


def test_journal_flush_failure_counts_buffered_events_and_keeps_primary(tmp_path, monkeypatch):
    journal = resources.ResourceJournal(tmp_path, role="env", rank=0)
    journal.emit({"serial": 1})
    journal.emit({"serial": 2})

    class Broken:
        def write(self, value):
            raise OSError("batch disk full")

        def close(self):
            pass

    journal.stream.close()
    journal.stream = Broken()
    with pytest.raises(OSError, match="batch disk full"):
        journal.flush()
    assert journal.sampler.health()["dropped_samples"] == 2
    primary = ValueError("primary retained")
    with pytest.raises(ValueError) as caught:
        with journal.phase("env.step"):
            raise primary
    assert caught.value is primary
    journal.close()
    assert journal.sampler.health()["available"] is False


def test_reader_reuses_streams_and_throttles_discovery_but_force_finds_new(tmp_path, monkeypatch):
    folder = tmp_path / "host"
    folder.mkdir()
    row = {"event": "resource", "role": "env", "rank": 0, "system/sample_time": 1}
    path = folder / "a.jsonl"
    path.write_text(json.dumps(row) + "\n")
    counts = {"open": 0, "glob": 0}
    original_open, original_glob = Path.open, Path.glob

    def opening(self, *args, **kwargs):
        counts["open"] += 1
        return original_open(self, *args, **kwargs)

    def globbing(self, *args, **kwargs):
        counts["glob"] += 1
        return original_glob(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", opening)
    monkeypatch.setattr(Path, "glob", globbing)
    reader = resources.ResourceEventReader(tmp_path)
    assert len(reader.read()) == 1
    assert reader.read() == []
    assert counts == {"open": 1, "glob": 1}
    (folder / "b.jsonl").write_text(json.dumps(row) + "\n")
    assert len(reader.read(force=True)) == 1
    streams = list(reader.streams.values())
    reader.close()
    assert all(stream.closed for stream in streams)


def test_journal_partial_write_only_counts_unwritten_events(tmp_path):
    journal = resources.ResourceJournal(tmp_path, role="env", rank=0)
    journal.emit({"serial": 1})
    journal.emit({"serial": 2})
    real = journal.stream

    class Partial:
        def __init__(self):
            self.calls = 0

        def write(self, value):
            self.calls += 1
            if self.calls == 1:
                prefix = bytes(value).index(b"\n") + 1
                return real.write(value[:prefix])
            raise OSError("partial batch failure")

        def close(self):
            real.close()

    journal.stream = Partial()
    with pytest.raises(OSError):
        journal.flush()
    assert journal.sampler.health()["dropped_samples"] == 1
    assert journal.pending_events == 0
    journal.close()
    rows = [json.loads(line) for line in journal.path.read_text().splitlines()]
    assert [row["serial"] for row in rows] == [1]


def test_journal_close_retries_failed_handle_without_replacing_primary(tmp_path):
    journal = resources.ResourceJournal(tmp_path, role="env", rank=0)
    journal.emit({"serial": 1})
    real = journal.stream

    class CloseOnce:
        calls = 0

        def write(self, value):
            return real.write(value)

        def close(self):
            self.calls += 1
            if self.calls == 1:
                raise OSError("close failed once")
            real.close()

    stream = CloseOnce()
    journal.stream = stream
    journal.close()
    assert not journal.closed
    assert journal.sampler.health()["error_count"] == 1
    journal.close()
    assert journal.closed and real.closed
    assert stream.calls == 2


def test_preflush_failure_counts_new_rejected_event_too(tmp_path):
    journal = resources.ResourceJournal(tmp_path, role="env", rank=0)
    journal.emit({"payload": "x" * 60000})
    real = journal.stream

    class Broken:
        def write(self, value):
            raise OSError("preflush failure")

        def close(self):
            real.close()

    journal.stream = Broken()
    journal.safe_emit({"payload": "y" * 10000})
    assert journal.sampler.health()["dropped_samples"] == 2
    journal.close()
