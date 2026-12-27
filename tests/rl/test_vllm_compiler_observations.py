"""Observe a real worker extension call without a vLLM engine or GPU."""

import json
import logging
import os
import socket
import sys
from types import SimpleNamespace

import pytest

from titaninfra.compile_cache import observations
from titaninfra.rl.backends.vllm import digest_extension as extension


@pytest.fixture
def worker(monkeypatch, caplog):
    monkeypatch.setattr(extension, "_compiler_log_pid", None)
    monkeypatch.setattr(extension, "logger", logging.getLogger(__name__))
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(get_device_properties=lambda device: SimpleNamespace(uuid="GPU-test"))),
    )
    caplog.set_level(logging.INFO, logger=extension.logger.name)
    worker = extension.DigestWorker()
    worker.device = "cuda:0"
    worker.parallel_config = SimpleNamespace(data_parallel_index=0, world_size=1, rank=0)
    worker.weight_transfer_engine = SimpleNamespace(model_update_group=None, rank_offset=1)
    return worker


@pytest.mark.parametrize("mode", ["auto", "cold", "warm", "off"])
def test_first_inventory_logs_process_totals_once_without_changing_worker_reply(worker, monkeypatch, caplog, mode):
    monkeypatch.setenv("TITANINFRA_COMPILE_CACHE_MODE", mode)
    monkeypatch.setenv("TITANINFRA_COMPILE_CACHE_LAUNCH_ID", "ab" * 16)
    monkeypatch.setenv("VLLM_CACHE_ROOT", "/private/vllm")
    monkeypatch.setenv("VLLM_API_KEY", "do-not-log")
    counters = {"inductor": {"fxgraph_cache_hit": 2}, "aot_autograd": {"autograd_cache_miss": 1}}
    monkeypatch.setitem(sys.modules, "torch._dynamo.utils", SimpleNamespace(counters=counters))
    worker.weight_transfer_engine.model_update_group = SimpleNamespace(rank=1, world_size=2)
    assert worker.titaninfra_weight_channel()["channel_rank"] == 1
    assert not caplog.records

    worker.weight_transfer_engine.model_update_group = None
    expected = dict(
        host=socket.gethostname(),
        pid=os.getpid(),
        device="cuda:0",
        gpu_uuid="GPU-test",
        dp_index=0,
        model_world_size=1,
        rank=0,
        channel_rank=None,
        world_size=None,
        rank_offset=None,
    )
    assert worker.titaninfra_weight_channel() == expected
    assert worker.titaninfra_weight_channel() == expected
    (record,) = caplog.messages
    tag, payload = record.split(" ", 1)
    assert tag == "vllm_compiler_cache" and "do-not-log" not in payload
    report = json.loads(payload)
    assert report["mode"] == mode
    assert report["environment"]["TITANINFRA_COMPILE_CACHE_LAUNCH_ID"] == "ab" * 16
    assert report["scope"] == "vllm_gpu_worker_process_totals"
    assert report["phase"] == "first_uninitialized_weight_channel"
    assert report["environment"]["VLLM_CACHE_ROOT"] == "/private/vllm"
    assert report["events"]["fx"]["hits"] == 2
    assert report["events"]["aot"]["misses"] == 1
    assert report["pid"] == report["events"]["pid"] == os.getpid()
    assert report["gpu_uuid"] == expected["gpu_uuid"]
    assert "numerics" not in report


@pytest.mark.parametrize(
    ("dtype", "mode", "canonical"),
    [
        ("torch.bfloat16", "processed_logprobs", "bfloat16"),
        ("float16", "raw_logprobs", "float16"),
        ("torch.float32", "processed_logits", "float32"),
        ("torch.float16", "raw_logits", "float16"),
    ],
)
def test_first_inventory_records_only_resolved_model_numerics(worker, monkeypatch, caplog, dtype, mode, canonical):
    monkeypatch.delenv("TITANINFRA_COMPILE_CACHE_MODE", raising=False)
    expected = worker.titaninfra_weight_channel()
    monkeypatch.setenv("TITANINFRA_COMPILE_CACHE_MODE", "auto")
    worker.model_config = SimpleNamespace(dtype=dtype, logprobs_mode=mode, model="private-model")
    assert worker.titaninfra_weight_channel() == expected
    worker.model_config = None
    assert worker.titaninfra_weight_channel() == expected
    (message,) = caplog.messages
    assert "private-model" not in message
    report = json.loads(message.split(" ", 1)[1])
    assert report["numerics"] == {"dtype": canonical, "logprobs_mode": mode}


@pytest.mark.parametrize(
    "fields",
    [
        {"dtype": "torch.bfloat16"},
        {"logprobs_mode": "processed_logprobs"},
        {"dtype": "auto", "logprobs_mode": "processed_logprobs"},
        {"dtype": "torch.float16", "logprobs_mode": "private-mode"},
        {"dtype": None, "logprobs_mode": "raw_logprobs"},
    ],
)
def test_incomplete_numerics_preserve_compiler_observations(worker, monkeypatch, caplog, fields):
    monkeypatch.setenv("TITANINFRA_COMPILE_CACHE_MODE", "auto")
    worker.model_config = SimpleNamespace(**fields)
    assert "numerics" not in worker.titaninfra_weight_channel()
    (message,) = caplog.messages
    report = json.loads(message.split(" ", 1)[1])
    assert "numerics" not in report and report["events"]["pid"] == os.getpid()


def test_unavailable_model_config_preserves_compiler_observations(worker, monkeypatch, caplog):
    def unavailable(self):
        raise RuntimeError("not initialized")

    monkeypatch.setattr(type(worker), "model_config", property(unavailable), raising=False)
    monkeypatch.setenv("TITANINFRA_COMPILE_CACHE_MODE", "auto")
    assert "numerics" not in worker.titaninfra_weight_channel()
    (message,) = caplog.messages
    assert "numerics" not in json.loads(message.split(" ", 1)[1])


def test_unmanaged_and_invalid_modes_do_not_consume_first_inventory(worker, monkeypatch, caplog):
    monkeypatch.delenv("TITANINFRA_COMPILE_CACHE_MODE", raising=False)
    expected = worker.titaninfra_weight_channel()
    monkeypatch.setenv("TITANINFRA_COMPILE_CACHE_MODE", "invalid")
    assert worker.titaninfra_weight_channel() == expected
    assert not caplog.records
    monkeypatch.setattr(extension, "_compiler_log_pid", os.getpid() + 1)
    monkeypatch.setenv("TITANINFRA_COMPILE_CACHE_LAUNCH_ID", "private-invalid-id")
    monkeypatch.setenv("TITANINFRA_COMPILE_CACHE_MODE", "auto")
    assert worker.titaninfra_weight_channel() == expected
    assert len(caplog.records) == 1
    assert "TITANINFRA_COMPILE_CACHE_LAUNCH_ID" not in caplog.text and "private-invalid-id" not in caplog.text


@pytest.mark.parametrize("layout", ["rank", "aot"])
@pytest.mark.parametrize("case", ["matching", "wrong_model", "redirect", "missing", "no_id", "other_rank"])
def test_native_inductor_witness_requires_active_configuration(worker, monkeypatch, caplog, tmp_path, layout, case):
    root = tmp_path.resolve()
    monkeypatch.setenv("TITANINFRA_COMPILE_CACHE_MODE", "auto")
    monkeypatch.setenv("TITANINFRA_COMPILE_CACHE_LAUNCH_ID", "12" * 16 if case != "no_id" else "")
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(root))
    folder = "123456789a/rank_0_0" if layout == "rank" else "torch_aot_compile/" + "a" * 64
    model = root / "torch_compile_cache" / folder
    configured = model / "backbone" if layout == "rank" else model
    configured.mkdir(parents=True)
    if case == "wrong_model":
        configured = root / "other"
        configured.mkdir()
    if case == "other_rank":
        worker.parallel_config.rank = 1
    if case != "missing":
        worker.vllm_config = SimpleNamespace(compilation_config=SimpleNamespace(local_cache_dir=str(configured)))
    directory = model / "inductor_cache"
    if case == "redirect":
        directory.symlink_to(root, target_is_directory=True)
    else:
        directory.mkdir()
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(directory))
    assert "inductor_layout" not in worker.titaninfra_weight_channel()
    (message,) = caplog.messages
    report = json.loads(message.split(" ", 1)[1])
    if case == "matching":
        assert report["inductor_layout"] == layout
    else:
        assert "inductor_layout" not in report


@pytest.mark.parametrize("failure", ["counter", "logger"])
def test_worker_inventory_survives_diagnostic_failure(worker, monkeypatch, failure):
    monkeypatch.delenv("TITANINFRA_COMPILE_CACHE_MODE", raising=False)
    expected = worker.titaninfra_weight_channel()
    monkeypatch.setenv("TITANINFRA_COMPILE_CACHE_LAUNCH_ID", "private-invalid-id")
    monkeypatch.setenv("TITANINFRA_COMPILE_CACHE_MODE", "auto")
    calls = []

    def fail(*args):
        calls.append(args)
        raise RuntimeError("unavailable")

    if failure == "counter":
        monkeypatch.setattr(observations, "process_compiler_totals", fail)
    else:
        monkeypatch.setattr(extension.logger, "info", fail)
    assert worker.titaninfra_weight_channel() == expected
    assert worker.titaninfra_weight_channel() == expected
    assert len(calls) == 1
