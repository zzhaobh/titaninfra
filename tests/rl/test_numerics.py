"""CPU-only numerical intent. Resolving it neither binds workers nor admits new RL models."""

import json
import sys
from dataclasses import FrozenInstanceError, asdict

import pytest

from tests.conftest import make_test_model_config
from tests.rl.public_config_fixtures import _generator, _make_config, _rollout
from titaninfra.config import FusedSwiGLU, KernelConfig, RendererConfig, VLLMWeightConfig
from titaninfra.rl.numerics import resolve_numerics


def test_default_rl_numerics_preserve_the_recipe_and_do_not_require_the_device_stack(monkeypatch):
    config = _make_config()
    before = config.model_dump_json()
    for name in ("torch", "torchtitan", "vllm", "triton"):
        monkeypatch.setitem(sys.modules, name, None)
    resolved = resolve_numerics(config)
    assert resolved.kernel_overrides == ()
    assert (resolved.master_dtype, resolved.compute_dtype, resolved.reduction_dtype) == (
        "float32",
        "bfloat16",
        "float32",
    )
    assert resolved.logprob_dtype == "float32"
    assert resolved.logits_dtype is resolved.residual_dtype is resolved.residual_add_dtype is None
    assert resolved.norm_accumulation_dtype is resolved.generator_dtype is None
    assert resolved.transfer_backend == "nccl" and resolved.transfer_dtype == "bfloat16"
    assert not resolved.match_inkling2_hf_export_dtypes
    assert {"trainer_cast_points", "generator_cast_points", "transfer_tensor_dtypes"} <= set(resolved.pending)
    assert resolved == resolve_numerics(config)
    assert json.loads(json.dumps(asdict(resolved)))["model_name"] == config.model.name
    assert config.model_dump_json() == before
    with pytest.raises(FrozenInstanceError):
        resolved.master_dtype = "bfloat16"


def test_runtime_binds_trainer_storage_and_checks_replica_before_request_seed_derivation():
    from titaninfra.rl.numerics import trainer_precision, verify_generator_sampling

    config = _make_config()
    resolved = resolve_numerics(config)
    assert trainer_precision(config) == {"dtype": "float32", "param_dtype": "bfloat16", "reduce_dtype": "float32"}
    replica = config.generator_for_replica()
    verify_generator_sampling(resolved, replica)
    for name, value in (
        ("temperature", 0.7),
        ("top_p", 0.99),
        ("top_k", 3),
        ("max_tokens", replica.max_tokens + 1),
        ("seed", replica.seed + 1),
        ("stop_token_ids", (1, 2)),
        ("structured_outputs", {"choice": ["a", "b"]}),
    ):
        with pytest.raises(ValueError, match=name):
            verify_generator_sampling(resolved, replica.model_copy(update={name: value}))
    changed = config.generator.model_copy(
        update={"repetition_detection": dict(min_pattern_size=0, max_pattern_size=8, min_count=4, reward=-3.0)}
    )
    with pytest.raises(ValueError, match="repetition_detection"):
        verify_generator_sampling(resolved, changed)


def test_distinguish_mxfp8_compute_base_from_storage_and_reduction():
    model = make_test_model_config(name="qwen3/0.6B", dtype="mxfp8", reduce_dtype="bf16")
    resolved = resolve_numerics(_make_config(model=model))
    assert resolved.compute_mode == "mxfp8"
    assert resolved.compute_dtype == resolved.reduction_dtype == "bfloat16"
    assert resolved.master_dtype == "float32"
    bf16 = model.model_copy(update={"dtype": "bf16", "param_dtype": "bf16", "reduce_dtype": "fp32"})
    other = resolve_numerics(_make_config(model=bf16))
    assert other.compute_mode == "bf16" and other.master_dtype == "bfloat16"
    assert other.reduction_dtype == "float32"


@pytest.mark.parametrize("match_export", [False, True])
def test_mini_preserves_fp32_operations_and_transfer_exceptions(match_export):
    config = _make_config(
        model=make_test_model_config(name="inkling2_loop/Mini"),
        generator=_generator(stop_token_ids=()),
        renderer=RendererConfig(family="inkling2_loop"),
        weights=VLLMWeightConfig(match_inkling2_hf_export_dtypes=match_export),
    )
    resolved = resolve_numerics(config)
    assert resolved.residual_add_dtype == resolved.norm_accumulation_dtype == resolved.logits_dtype == "float32"
    assert resolved.residual_dtype is resolved.generator_dtype is None
    assert "preserved_parameter_dtypes" in resolved.pending
    assert resolved.transfer_dtype == "bfloat16"
    assert resolved.match_inkling2_hf_export_dtypes is match_export
    assert resolved.stop_token_ids == () and "stop_rules" in resolved.pending


def test_rollout_is_the_sampling_source_not_an_observed_server_payload():
    rollout = _rollout(
        temperature=0.8,
        max_response_tokens=127,
        seed=91,
        repetition_detection=dict(min_pattern_size=0, max_pattern_size=8, min_count=4, reward=-3.0),
    )
    config = _make_config(rollout=rollout, generator=_generator(seed=91))
    resolved = resolve_numerics(config)
    for key, value in rollout.sampling_params().items():
        assert getattr(resolved, key) == value
    assert resolved.logprobs_mode == "processed_logprobs"
    assert dict(resolved.repetition_detection) == rollout.repetition_detection.sampling_params()
    assert resolved.stop_token_ids == config.generator.stop_token_ids
    assert resolved.renderer_family == config.renderer.family
    assert {"sampling_support", "sampling_processors", "stop_rules"} <= set(resolved.pending)


def test_private_request_records_managed_dtype_without_opening_the_public_rl_gate():
    config = _make_config(model=make_test_model_config(name="qwen3/0.6B"))
    config.model.kernels = KernelConfig(overrides=(FusedSwiGLU(),))
    resolved = resolve_numerics(config)
    assert resolved.kernel_overrides == ("fused_swiglu",)
    assert resolved.generator_dtype == "bfloat16"
    assert "generator_cast_points" in resolved.pending
    with pytest.raises(ValueError, match="model.kernels"):
        config.generator_for_replica()


def test_sparse_publication_keeps_the_configured_default_wire_dtype():
    config = _make_config(weights=VLLMWeightConfig(backend="sparse_nccl"))
    resolved = resolve_numerics(config)
    assert resolved.transfer_backend == "sparse_nccl"
    assert resolved.transfer_dtype == "bfloat16" and not resolved.match_inkling2_hf_export_dtypes


def test_factory_dspark_has_a_managed_launch_dtype_but_no_worker_observations(tmp_path):
    from tests.rl._dspark_test_support import _factory_config

    resolved = resolve_numerics(_factory_config(tmp_path))
    assert resolved.generator_dtype == "bfloat16"
    assert "generator_cast_points" in resolved.pending
