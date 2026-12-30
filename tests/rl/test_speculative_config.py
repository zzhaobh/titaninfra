"""Generator requests preserve the validated Mini worker and its historical inputs."""

import pytest
from pydantic import ValidationError

from examples.rl.inkling2_mini_grpo import build_config
from examples.rl.kimi_math import make_kimi_math_config
from titaninfra.config import ColocatedGPUConfig, RLConfig
from titaninfra.config.vllm import RLGeneratorConfig, SpeculativeDecodingConfig, VLLMConfig

URL = "http://127.0.0.1:18091"
PAIR = "a" * 64
LEGACY = {
    "inkling2_dspark": "online",
    "inkling2_dspark_verify_cap": 3,
    "inkling2_joint_verification": True,
    "inkling2_warm_target_pair_sha256": PAIR,
}


def test_omission_and_explicit_none_keep_target_only_bytes():
    plain = RLGeneratorConfig(base_url=URL)
    assert plain.speculative is plain.inkling2_dspark is None
    assert plain.legacy_speculative_fields() == {}
    assert not ({"speculative", *LEGACY} & plain.model_dump().keys())
    assert plain.model_dump_json() == RLGeneratorConfig(base_url=URL, speculative=None).model_dump_json()
    assert plain.model_dump_json() == RLGeneratorConfig(base_url=URL, inkling2_dspark=None).model_dump_json()


def test_old_manifest_and_typed_request_project_identical_active_worker_settings():
    old = RLGeneratorConfig(base_url=URL, **LEGACY)
    original = (
        '{"inkling2_dspark":"online","inkling2_dspark_verify_cap":3,"inkling2_joint_verification":true,'
        '"inkling2_warm_target_pair_sha256":"' + PAIR + '"}'
    )
    assert old.model_dump_json(include={"speculative", *LEGACY}) == original
    assert RLGeneratorConfig.model_validate_json(old.model_dump_json()).model_dump_json() == old.model_dump_json()
    request = SpeculativeDecodingConfig(
        source="online", method="dspark", verify_cap=3, joint_verification=True, warm_target_pair_sha256=PAIR,
    )
    new = RLGeneratorConfig(base_url=URL, speculative=request)
    assert new.legacy_speculative_fields() == old.legacy_speculative_fields() == LEGACY
    assert new.model_dump(exclude={"speculative"}) | new.legacy_speculative_fields() == old.model_dump()
    # compile_cache.profile explicitly asks for active settings under these keys.
    worker_fields = {"enforce_eager", "inkling2_dspark", "inkling2_dspark_verify_cap", "inkling2_joint_verification"}
    assert new.model_dump(include=worker_fields) == old.model_dump(include=worker_fields)
    for serialized in (new.model_dump(), new.model_dump(exclude_unset=True), new.model_dump(mode="json")):
        assert serialized["speculative"] == request.model_dump()
        assert LEGACY.keys().isdisjoint(serialized)
        restored = RLGeneratorConfig.model_validate(serialized)
        assert LEGACY.keys().isdisjoint(restored.model_fields_set)
        assert restored.legacy_speculative_fields() == LEGACY
    assert RLGeneratorConfig.model_validate(new).model_dump_json() == new.model_dump_json()


def test_typed_updates_refresh_mirrors_and_removal_disables_speculation():
    first = RLGeneratorConfig(base_url=URL, speculative=SpeculativeDecodingConfig())
    assert first.legacy_speculative_fields() == {"inkling2_dspark": "factory"}
    assert first.model_dump()["speculative"] == {"source": "static"}
    enabled = first.model_copy(update={"speculative": {"source": "online", "joint_verification": True}})
    assert enabled.inkling2_dspark == "online" and enabled.inkling2_joint_verification
    changed = enabled.model_copy(update={"seed": 11}, deep=True)
    assert changed.legacy_speculative_fields() == enabled.legacy_speculative_fields()
    assert changed.model_copy(update={"speculative": None}).legacy_speculative_fields() == {}
    assert first.inkling2_dspark == "factory" and not first.inkling2_joint_verification


@pytest.mark.parametrize(("legacy", "value"), [*LEGACY.items(), ("inkling2_joint_verification", False)])
def test_no_mixed_request_even_when_values_agree(legacy, value):
    request = SpeculativeDecodingConfig(source="online", verify_cap=3)
    with pytest.raises(ValidationError, match="speculative conflicts"):
        RLGeneratorConfig(base_url=URL, speculative=request, **{legacy: value})
    with pytest.raises(ValidationError, match="speculative conflicts"):
        RLGeneratorConfig(base_url=URL, speculative=request).model_copy(update={legacy: value})
    with pytest.raises(ValidationError, match="speculative conflicts"):
        RLGeneratorConfig(base_url=URL, **LEGACY).model_copy(update={"speculative": request})


@pytest.mark.parametrize(
    "bad",
    [
        {"source": "factory"},
        {"method": "eagle"},
        {"method": "dspark", "raw_model_path": "/unverified"},
        {"verify_cap": True},
        {"verify_cap": 0},
        {"verify_cap": 8},
        {"verify_cap": "2"},
        {"source": "online", "joint_verification": 1},
        {"source": "online", "warm_target_pair_sha256": "F" * 64},
        {"joint_verification": True},
        {"warm_target_pair_sha256": PAIR},
    ],
)
def test_unsupported_source_or_worker_controls_fail_at_the_boundary(bad):
    with pytest.raises(ValidationError, match="speculative"):
        RLGeneratorConfig(base_url=URL, speculative=bad)


@pytest.mark.parametrize("source", ["static", "online"])
def test_native_heads_cannot_fall_through_to_a_dspark_worker(tmp_path, source):
    request = SpeculativeDecodingConfig(method="mtp", source=source)
    data = build_config(tmp_path, saturated=True).model_dump()
    data["generator"]["speculative"] = request
    with pytest.raises(ValidationError, match="method='mtp'"):
        RLConfig.model_validate(data)
    with pytest.raises(ValidationError, match="method='mtp'"):
        VLLMConfig(base_url=URL, enable_sleep_mode=True, enable_prefix_caching=True, speculative=request)


def test_static_auto_does_not_admit_an_unqualified_model(tmp_path):
    base = make_kimi_math_config(dump_folder=str(tmp_path), ckpt_subdir=str(tmp_path / "ckpts"))
    # Supply sleep support so the failure is specific to worker qualification.
    placement = ColocatedGPUConfig(
        gpus=base.resources.trainer_gpus,
        max_concurrent_rollouts=base.resources.max_concurrent_rollouts,
        sleep_preserve_parameter_names=base.resources.sleep_preserve_parameter_names,
    )
    colocated = base.model_copy(update={"resources": placement})
    with pytest.raises(ValidationError, match="Inkling-2-Mini TP1"):
        colocated.model_copy(update={"generator": {"speculative": {}}})


def test_static_draft_stays_static_after_replay_resolution_and_concurrent_training(tmp_path):
    data = build_config(tmp_path, saturated=True).model_dump()
    data["generator"].pop("enable_prefix_caching")
    # Both defaults are resolved together after constructing the generator.
    data["generator"].pop("inkling2_r3_cache_isolation")
    data["generator"]["speculative"] = {}
    data["mtp"] = {"raw_model_path": str(tmp_path / "independent")}
    config = RLConfig.model_validate(data)
    assert config.generator.enable_prefix_caching
    assert config.generator.speculative == SpeculativeDecodingConfig()
    assert config.generator.legacy_speculative_fields() == {"inkling2_dspark": "factory"}
    assert config.generator_for_replica().inkling2_dspark == "factory"
    assert RLConfig.model_validate(config.model_dump()).generator == config.generator


def test_online_needs_training_full_proof_and_matched_warm_start(tmp_path):
    data = build_config(tmp_path, saturated=True).model_dump()
    data["generator"]["speculative"] = {"source": "online"}
    with pytest.raises(ValidationError, match="full target verification"):
        RLConfig.model_validate(data)
    data["mtp"] = {"raw_model_path": str(tmp_path / "draft")}
    enabled = RLConfig.model_validate(data)
    assert enabled.generator_for_replica().inkling2_dspark == "online"
    with pytest.raises(ValidationError, match="full target verification"):
        enabled.model_copy(update={"weights": {"verification_mode": "sampled"}})
    with pytest.raises(ValidationError, match="warm_target_pair_sha256"):
        enabled.model_copy(update={"generator": {"speculative": {"warm_target_pair_sha256": PAIR}}})
