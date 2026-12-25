"""Public-only DSpark fixtures and launch contract assertions."""

import json

import pytest
from pydantic import ValidationError

from examples.rl.inkling2_mini_grpo import build_config
from titaninfra.config import RLConfig
from titaninfra.rl.runtime import monarch


@pytest.fixture
def snapshots(tmp_path, monkeypatch):
    raw, converted = tmp_path / "raw", tmp_path / "converted"
    for folder in (raw, converted):
        folder.mkdir()
        for name in ("tokenizer.json", "tokenizer_config.json"):
            (folder / name).write_text("{}")
    (raw / "hf_quant_config.json").write_text("{}")
    monkeypatch.setenv("TITANINFRA_INKLING2_RAW", str(raw))
    monkeypatch.setattr(monarch, "_inkling2_plugin_pythonpath", lambda: "/plugin")
    return raw, converted


def _factory_config(root, *, mtp=None, mode="factory"):
    data = build_config(root, saturated=True).model_dump()
    data["generator"]["inkling2_dspark"] = mode
    if mtp is not None:
        data["mtp"] = {"raw_model_path": str(mtp)}
    return RLConfig.model_validate(data)


def assert_stock_launch(config, tmp_path, converted):
    assert config.generator.inkling2_dspark is None
    assert "inkling2_dspark" not in config.generator.model_dump()
    assert config.model_dump_json() == _factory_config(tmp_path, mode=None).model_dump_json()
    command, _, _ = monarch._default_generator_server_spec(config, str(converted))
    assert "--speculative-config" not in command
    assert command[command.index("--worker-extension-cls") + 1].endswith(".digest_extension.DigestWorker")


def assert_joint_checksum_launch(enabled, raw, converted):
    payload = enabled.model_dump()
    payload["weights"]["full_checksum_mode"] = "profile"
    profiled = RLConfig.model_validate(payload)
    assert profiled.weights.full_checksum_mode == "profile"
    command, _, env = monarch._default_generator_server_spec(profiled, str(converted), 1, factory_draft=(raw, {}))
    assert dict(env)["TITANINFRA_FULL_CHECKSUM_MODE"] == "profile"
    assert command[command.index("--worker-extension-cls") + 1].endswith(".DSparkDigestWorker")
    for mode in ("pinned", "paired"):
        for size in (None, 1, 16, 64):
            payload["weights"].update(full_checksum_mode=mode, full_checksum_buffer_mib=size)
            staged = RLConfig.model_validate(payload)
            command, _, env = monarch._default_generator_server_spec(staged, str(converted), 1, factory_draft=(raw, {}))
            assert dict(env)["TITANINFRA_FULL_CHECKSUM_MODE"] == mode
            assert dict(env)["TITANINFRA_FULL_CHECKSUM_BUFFER_MIB"] == str(16 if size is None else size)
            assert dict(env)["TITANINFRA_FULL_CHECKSUM_REPLICA"] == "1"
            assert command[command.index("--worker-extension-cls") + 1].endswith(".DSparkDigestWorker")
            assert command[command.index("--middleware") + 1].endswith(".full_digest_middleware")
        for bad in (True, "16", 0, 65):
            payload["weights"]["full_checksum_buffer_mib"] = bad
            with pytest.raises(ValidationError, match="full_checksum_buffer_mib"):
                RLConfig.model_validate(payload)
        payload["weights"].update(full_checksum_buffer_mib=16, verification_mode="sampled")
        with pytest.raises(ValidationError, match="requires verification_mode='full'"):
            RLConfig.model_validate(payload)
        payload["weights"]["verification_mode"] = "full"
    payload = enabled.model_dump()
    payload["generator"]["inkling2_joint_verification"] = 1
    with pytest.raises(ValidationError, match="inkling2_joint_verification"):
        RLConfig.model_validate(payload)


def assert_verify_cap_launch(tuned, raw, converted, slots, cap):
    command, _, _ = monarch._default_generator_server_spec(tuned, str(converted), 1, factory_draft=(raw, {}))
    resolved = int(command[command.index("--max-num-seqs") + 1])
    assert resolved == (slots or 8)
    assert monarch._replica_generator_config(tuned, 1).max_num_seqs == resolved
    spec = json.loads(command[command.index("--speculative-config") + 1])
    assert spec["num_speculative_tokens"] == 7
    assert spec["num_speculative_tokens_per_batch_size"] == [[1, resolved, cap]]
    assert spec["rejection_sample_method"] == "standard"
