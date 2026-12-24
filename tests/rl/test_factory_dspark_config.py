"""Verify opt-in factory DSpark configuration and managed generator provisioning."""

import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from examples.rl.inkling2_mini_grpo import build_config
from tests.rl._dspark_test_support import (
    _factory_config,
    assert_joint_checksum_launch,
    assert_stock_launch,
    assert_verify_cap_launch,
)
from tests.rl._dspark_test_support import snapshots as snapshots
from titaninfra.config import DisjointGPUConfig, RLConfig
from titaninfra.rl.backends.vllm import inkling2_dspark
from titaninfra.rl.runtime import monarch


def test_factory_launch_preflights_one_source_and_uses_its_static_options(tmp_path, monkeypatch, snapshots):
    raw, converted = snapshots
    receipt = {"sha256": "verified"}
    seen = []

    def read_source(path):
        seen.append(path)
        return receipt

    monkeypatch.setattr(inkling2_dspark, "source_receipt", read_source)
    config = _factory_config(tmp_path, mtp=tmp_path / "independent-training-source")
    preflight = monarch._factory_dspark_inputs(str(converted))
    assert preflight == (raw, receipt) and seen == [raw]

    for replica in (0, 1):
        command, _, _ = monarch._default_generator_server_spec(config, str(converted), replica, factory_draft=preflight)
        assert command[1:3] == ("serve", str(raw))
        assert command[command.index("--dtype") + 1] == "bfloat16"
        assert command.count("--worker-extension-cls") == 1
        assert command[command.index("--worker-extension-cls") + 1] == (
            "titaninfra.rl.backends.vllm.inkling2_dspark.DSparkDigestWorker"
        )
        assert json.loads(command[command.index("--speculative-config") + 1]) == {
            "method": "dspark",
            "model": str(raw),
            "num_speculative_tokens": 7,
            "kv_cache_dtype": "bfloat16",
            "draft_tensor_parallel_size": 1,
            "rejection_sample_method": "standard",
            "draft_sample_method": "greedy",
            "enable_adaptive_verification": False,
        }
    assert seen == [raw]


def test_factory_launch_cannot_bypass_the_source_validation(tmp_path, monkeypatch, snapshots):
    _, converted = snapshots
    config = _factory_config(tmp_path)

    def invalid(_raw):
        raise ValueError("factory receipt mismatch")

    monkeypatch.setattr(inkling2_dspark, "source_receipt", invalid)
    with pytest.raises(ValueError, match="factory receipt mismatch"):
        monarch._default_generator_server_spec(config, str(converted))


def test_factory_launch_rejects_action_override_before_reading_the_source(tmp_path, monkeypatch, snapshots):
    _, converted = snapshots
    from titaninfra.recipes.action import assets

    monkeypatch.setattr(assets, "read_override", lambda *_args: {"ids": {"<|content_action|>": 200007}})
    with pytest.raises(ValueError, match="does not support Action vocabulary"):
        monarch._default_generator_server_spec(_factory_config(tmp_path), str(converted))


def test_factory_build_passes_attested_source_to_the_service(tmp_path, monkeypatch, snapshots):
    raw, converted = snapshots
    config = _factory_config(tmp_path)
    from titaninfra.rl.services import generator

    monkeypatch.setattr(monarch, "_with_renderer_stop_policy", lambda value, _renderer: value)
    # Only capture constructor kwargs. The real service must perform the live
    # worker readback before returning a started replica.
    monkeypatch.setattr(
        monarch,
        "_build_renderer",
        lambda *_args, **_kwargs: SimpleNamespace(detokenize=None, parse_completion=None),
    )
    monkeypatch.setattr(generator, "GeneratorService", lambda _config, **kwargs: kwargs)
    factory_kwargs = {
        "vllm_config": config.generator_for_replica(),
        "hf_ckpt_path": str(converted),
        "model_family": "inkling2_loop",
        "renderer_family": "inkling2_loop",
        "server_command": ("vllm", "serve"),
        "server_port": 18091,
    }
    with pytest.raises(ValueError, match="requires a verified source receipt"):
        monarch.GeneratorServiceFactory(**factory_kwargs).build()
    proof = {"sha256": "verified"}
    service, _ = monarch.GeneratorServiceFactory(
        **factory_kwargs,
        dspark_raw_path=str(raw),
        dspark_source=proof,
    ).build()
    assert service["dspark_raw_path"] == str(raw)
    assert service["dspark_source"] == proof


def test_inkling2_dspark_requires_shared_gpus(tmp_path):
    config = _factory_config(tmp_path)
    resources = DisjointGPUConfig(
        trainer_gpus=8, generator_gpus=8, global_rollout_pool=True,
        max_concurrent_rollouts=64, max_concurrent_rollout_groups=32,
        sleep_preserve_parameter_names=config.resources.sleep_preserve_parameter_names,
    )
    with pytest.raises(ValidationError, match="inkling2_dspark"):
        config.model_copy(update={"resources": resources})


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("generator", "inkling2_dspark", "online"),
        ("generator", "enforce_eager", False),
        ("generator", "async_scheduling", True),
        ("generator", "enable_prefix_caching", False),
        ("generator", "enable_sleep_mode", False),
        ("resources", "sleep_level", 2),
        ("weights", "backend", "sparse_nccl"),
        ("algorithm", "expert_replay", {"enabled": False}),
        ("model", "tp", 2),
    ],
)
def test_factory_rejects_unsupported_modes(tmp_path, section, key, value):
    payload = _factory_config(tmp_path).model_dump()
    payload[section][key] = value
    if key == "enable_prefix_caching":
        payload["generator"]["inkling2_r3_cache_isolation"] = False
    # The model-level gates run before the more specific speculative checks.
    expected = {
        ("generator", "enable_sleep_mode"): "enable_sleep_mode",
        ("resources", "sleep_level"): "inkling2_dspark|sleep_level",
        ("model", "tp"): "inkling2_loop requires tp=cp=pp=1",
        ("weights", "backend"): "inkling2_loop requires synchronous GRPO with NCCL",
    }.get((section, key), "inkling2_dspark")
    with pytest.raises(ValidationError, match=expected):
        RLConfig.model_validate(payload)


def test_online_dspark_needs_training_and_full_target_proof(tmp_path, snapshots):
    raw, _ = snapshots
    config = _factory_config(tmp_path, mtp=raw, mode="online")
    assert config.mtp.raw_model_path == str(raw) and config.generator.inkling2_dspark == "online"
    payload = config.model_dump()
    payload["weights"]["verification_mode"] = "sampled"
    with pytest.raises(ValidationError, match="full target verification"):
        RLConfig.model_validate(payload)


@pytest.mark.parametrize("cap", [0, 8, 1.0, True, "1"])
def test_dspark_cap_is_strict(tmp_path, cap):
    data = _factory_config(tmp_path).model_dump()
    data["generator"]["inkling2_dspark_verify_cap"] = cap
    with pytest.raises(ValidationError, match="inkling2_dspark_verify_cap"):
        RLConfig.model_validate(data)
    with pytest.raises(ValueError, match="verification cap"):
        inkling2_dspark.options(tmp_path, verify_cap=cap, max_num_seqs=8)


def test_dspark_cap_requires_draft_and_resolved_schedule(tmp_path):
    data = _factory_config(tmp_path, mode=None).model_dump()
    data["generator"]["inkling2_dspark_verify_cap"] = 1
    with pytest.raises(ValidationError, match="inkling2_dspark_verify_cap"):
        RLConfig.model_validate(data)
    with pytest.raises(ValueError, match="max_num_seqs"):
        inkling2_dspark.options(tmp_path, verify_cap=1)


def test_stock_factory_mode_keeps_public_serialization_and_launch(tmp_path, snapshots):
    _, converted = snapshots
    config = build_config(tmp_path, saturated=True)
    assert_stock_launch(config, tmp_path, converted)


def test_public_joint_verification_profile_and_buffer_validation(tmp_path, snapshots):
    raw, converted = snapshots
    config = _factory_config(tmp_path, mtp=raw, mode="online")
    assert "inkling2_joint_verification" not in config.model_dump()["generator"]
    payload = config.model_dump()
    payload["generator"]["inkling2_joint_verification"] = True
    enabled = RLConfig.model_validate(payload)
    assert enabled.generator.inkling2_joint_verification is True
    factory = _factory_config(tmp_path).model_dump()
    factory["generator"]["inkling2_joint_verification"] = True
    with pytest.raises(ValidationError, match="requires online DSpark"):
        RLConfig.model_validate(factory)
    assert_joint_checksum_launch(enabled, raw, converted)


@pytest.mark.parametrize("slots", [None, 8, 16])
@pytest.mark.parametrize("mode,cap", [("factory", 1), ("online", 7)])
def test_public_dspark_cap_uses_resolved_replica_capacity(tmp_path, snapshots, slots, mode, cap):
    raw, converted = snapshots
    config = _factory_config(tmp_path, mtp=raw, mode=mode)
    assert "inkling2_dspark_verify_cap" not in config.generator.model_dump()
    data = config.model_dump()
    data["generator"]["max_num_seqs"] = slots
    data["generator"]["inkling2_dspark_verify_cap"] = cap
    tuned = RLConfig.model_validate(data)
    assert_verify_cap_launch(tuned, raw, converted, slots, cap)
