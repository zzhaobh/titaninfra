"""Production Mini single-split config, wire and generator-barrier contracts."""

import asyncio
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import pytest
from pydantic import ValidationError

from examples.rl.inkling2_mini_grpo import build_config
from tests.rl.inkling2_serving_fixtures import idle_split_receipt as _idle_receipt
from titaninfra.config import DisjointGPUConfig, RLConfig
from titaninfra.rl.backends.vllm import inkling2_split_worker as worker
from titaninfra.rl.backends.vllm.errors import VLLMResponseError
from titaninfra.rl.backends.vllm.weights import VLLMWeightClient
from titaninfra.rl.runtime import monarch
from titaninfra.rl.services.generator import GeneratorQuarantinedError, GeneratorService, GeneratorVerificationError

_INSTALL = "titaninfra_install_single_split"
_READ = "titaninfra_read_single_split"


def _config(root, *, enabled=False, dspark=None):
    data = build_config(root, saturated=True).model_dump()
    data["generator"].update(inkling2_single_decode_split=enabled, inkling2_dspark=dspark)
    if dspark == "online":
        data["mtp"] = {"raw_model_path": str(root / "raw")}
    return RLConfig.model_validate(data)


@pytest.mark.parametrize("dspark", [None, "factory", "online"])
def test_launcher_changes_only_one_worker_extension(tmp_path, monkeypatch, dspark):
    raw, converted = tmp_path / "raw", tmp_path / "converted"
    for folder in (raw, converted):
        folder.mkdir()
    (raw / "hf_quant_config.json").write_text("{}")
    for name in ("tokenizer.json", "tokenizer_config.json"):
        (converted / name).write_text("{}")
    monkeypatch.setenv("TITANINFRA_INKLING2_RAW", str(raw))
    monkeypatch.setattr(monarch, "_inkling2_plugin_pythonpath", lambda: "/plugin")
    options = {"factory_draft": (raw, {})} if dspark is not None else {}
    stock = _config(tmp_path, dspark=dspark)
    enabled = _config(tmp_path, enabled=True, dspark=dspark)
    assert "inkling2_single_decode_split" not in stock.model_dump()["generator"]
    assert enabled.generator.inkling2_single_decode_split is True
    stock_cmd, stock_port, stock_env = monarch._default_generator_server_spec(stock, str(converted), 0, **options)
    split_cmd, split_port, split_env = monarch._default_generator_server_spec(enabled, str(converted), 0, **options)
    assert (stock_port, stock_env) == (split_port, split_env)
    assert split_cmd.count("--worker-extension-cls") == stock_cmd.count("--worker-extension-cls") == 1
    position = stock_cmd.index("--worker-extension-cls") + 1
    suffix = "SingleSplitDSparkWorker" if dspark else "SingleSplitDigestWorker"
    assert split_cmd == (*stock_cmd[:position], f"{worker.__name__}.{suffix}", *stock_cmd[position + 1 :])
    assert stock_cmd[position].endswith(".DSparkDigestWorker" if dspark else ".DigestWorker")


def test_inkling2_single_decode_split_requires_shared_gpus(tmp_path):
    config = _config(tmp_path, enabled=True)
    resources = DisjointGPUConfig(
        trainer_gpus=8, generator_gpus=8, global_rollout_pool=True,
        max_concurrent_rollouts=64, max_concurrent_rollout_groups=32,
        sleep_preserve_parameter_names=config.resources.sleep_preserve_parameter_names,
    )
    with pytest.raises(ValidationError, match="inkling2_single_decode_split"):
        config.model_copy(update={"resources": resources})


@pytest.mark.parametrize(
    ("section", "field", "value", "match"),
    [
        ("generator", "inkling2_single_decode_split", 1, "inkling2_single_decode_split"),
        ("generator", "enforce_eager", False, "requires eager execution"),
        ("generator", "async_scheduling", True, "requires eager execution"),
        ("generator", "enable_prefix_caching", False, "requires eager execution"),
        ("generator", "enable_sleep_mode", False, "enable_sleep_mode"),
        ("resources", "sleep_level", 2, "requires eager execution|sleep_level"),
        ("algorithm", "expert_replay", {"enabled": False}, "inkling2_single_decode_split"),
        ("model", "tp", 2, "inkling2_loop requires tp=cp=pp=1"),
        ("weights", "backend", "sparse_nccl", "inkling2_loop requires synchronous GRPO with NCCL"),
    ],
)
def test_single_split_config_fails_closed(tmp_path, section, field, value, match):
    data = _config(tmp_path, enabled=True).model_dump()
    data[section][field] = value
    if field == "enable_prefix_caching":
        data["generator"]["inkling2_r3_cache_isolation"] = False
    with pytest.raises(ValidationError, match=match):
        RLConfig.model_validate(data)


def test_named_worker_rpcs_install_and_read_no_callable_argument(monkeypatch):
    native = Mock()
    expected = _idle_receipt()
    expected["worker_pid"] = os.getpid()
    receipt = {key: value for key, value in expected.items() if key != "worker_pid"}
    read = Mock(return_value=receipt)
    monkeypatch.setattr(worker, "install_decode_split", native)
    monkeypatch.setattr(worker, "read_decode_split", read)
    for cls in (worker.SingleSplitDigestWorker, worker.SingleSplitDSparkWorker):
        native.reset_mock()
        read.reset_mock()
        instance = cls()
        assert instance.titaninfra_install_single_split() == expected
        native.assert_called_once_with(instance)
        assert instance.titaninfra_read_single_split() == expected
        native.assert_called_once_with(instance)
        assert read.call_args_list == [call(instance), call(instance)]


def test_client_uses_fixed_no_argument_rpcs_and_accepts_idle(tmp_path):
    config = _config(tmp_path, enabled=True).generator_for_replica()
    client = VLLMWeightClient(config)
    idle = _idle_receipt()
    client._post = AsyncMock(return_value={"results": [idle]})
    assert asyncio.run(client.inkling2_decode_split(install=True)) is idle
    assert asyncio.run(client.inkling2_decode_split()) is idle
    timeout = min(30, config.control_timeout_seconds)
    assert client._post.await_args_list == [
        call("/collective_rpc", {"method": _INSTALL, "timeout": timeout}),
        call("/collective_rpc", {"method": _READ, "timeout": timeout}),
    ]
    with pytest.raises(ValueError, match="requires an enabled Mini"):
        asyncio.run(client.inkling2_decode_split(install=1))
    assert client._post.await_count == 2
    stock = VLLMWeightClient(_config(tmp_path).generator_for_replica())
    stock._post = AsyncMock()
    with pytest.raises(ValueError, match="requires an enabled Mini"):
        asyncio.run(stock.inkling2_decode_split(install=True))
    stock._post.assert_not_called()


@pytest.mark.parametrize(
    "fault", ["missing", "multiple", "restored", "wrong_mapping", "missing_effective", "missing_pid", "invalid_pid"]
)
def test_client_rejects_invalid_receipts(tmp_path, fault):
    client = VLLMWeightClient(_config(tmp_path, enabled=True).generator_for_replica())
    idle = _idle_receipt()
    payload = {"results": [idle]}
    if fault == "missing":
        payload = {}
    elif fault == "multiple":
        payload["results"].append(idle)
    elif fault == "restored":
        idle["restored"] = True
    elif fault == "wrong_mapping":
        idle["layers"][0].update(calls=1, native_splits={"0": 1}, effective_splits={"1": 1})
    elif fault == "missing_effective":
        del idle["layers"][0]["effective_splits"]
    elif fault == "missing_pid":
        del idle["worker_pid"]
    else:
        idle["worker_pid"] = True
    client._post = AsyncMock(return_value=payload)
    match = "planner worker PID" if fault.endswith("_pid") else "planner receipt"
    with pytest.raises(VLLMResponseError, match=match):
        asyncio.run(client.inkling2_decode_split())


@pytest.mark.parametrize("fault", ["disabled", "install", "pause", "publish", "replacement_worker", None])
def test_generator_install_recheck_and_failure_isolation(tmp_path, fault):
    config = _config(tmp_path, enabled=fault != "disabled").generator_for_replica()
    client = VLLMWeightClient(config)
    generate = SimpleNamespace(generate=AsyncMock())
    service = GeneratorService(config, detokenize=lambda _tokens: "", generate_client=generate, weight_client=client)
    events = []
    label = "default"

    async def post(path, data):
        assert path == "/collective_rpc"
        method = data["method"]
        events.append(method)
        if (
            (fault == "install" and method == _INSTALL)
            or (fault == "pause" and method == _READ and label == "default")
            or (fault == "publish" and method == _READ and label == "1")
        ):
            return {"results": [{}]}
        row = _idle_receipt()
        if fault == "replacement_worker" and method == _READ and label == "1":
            row["worker_pid"] += 1
        return {"results": [row]}

    async def version():
        events.append("version")
        return label

    async def checksum():
        events.append("checksum")
        return {"weight": ("a" if label == "default" else "b") * 64}

    client._post = post
    client.current_version = version
    client.checksum = checksum
    client.pause = AsyncMock(side_effect=lambda *args, **kwargs: events.append("pause"))
    client.resume = AsyncMock(side_effect=lambda: events.append("resume"))

    async def first_round():
        nonlocal label
        await service.start()
        await service.pause("wait", clear_cache=True)
        label = "1"
        return await service.verify_and_resume(1, SimpleNamespace(policy_version=1, weight_version="1"))

    if fault in ("install", "pause", "publish", "replacement_worker"):
        error = GeneratorVerificationError if fault == "replacement_worker" else VLLMResponseError
        match = "worker" if fault == "replacement_worker" else "planner receipt"
        with pytest.raises(error, match=match):
            asyncio.run(first_round())
        assert service._quarantined and service._version == 0
        assert service._paused is (fault != "install")
        client.resume.assert_not_called()
        with pytest.raises(GeneratorQuarantinedError):
            asyncio.run(service.generate("quarantined", [1]))
        generate.generate.assert_not_called()
        if fault == "install":
            assert events == ["version", _INSTALL]
        elif fault == "pause":
            assert events == ["version", _INSTALL, "checksum", "pause", _READ]
        else:
            assert events == ["version", _INSTALL, "checksum", "pause", _READ, "version", "checksum", _READ]
    else:
        evidence = asyncio.run(first_round())
        assert evidence.policy_version == 1 and service._version == 1
        assert events == (
            ["version", "checksum", "pause", "version", "checksum", "resume"]
            if fault == "disabled"
            else ["version", _INSTALL, "checksum", "pause", _READ, "version", "checksum", _READ, "resume"]
        )
