"""Tests for the P2 public RLConfig API (design §4, plan Task 1).

These tests pin the public recipe surface defined in
``docs/superpowers/specs/2026-11-28-rl-monarch-mvp-design.md`` §4:

- ``RLConfig`` nests the *existing* ``ModelConfig`` / ``TrainConfig`` objects
  by identity — the exact same instances are shared, with no ``RLModelConfig``
  or ``RLTrainConfig`` copies.
- Every sub-config is a strongly typed, dump-able model; unknown fields,
  batch/group-size mismatches and uncontrolled P2 sampling fail loudly at
  construction time.
- PD/EPD-separation fields do not exist and are rejected.
"""

import json

import pytest
from pydantic import ValidationError

from tests.conftest import make_test_model_config, make_test_train_config
from titaninfra.config.model import ModelConfig
from titaninfra.config.train import TrainConfig
from titaninfra.rl import (
    DiagnosticsConfig,
    ExpertReplayConfig,
    FunctionEnvConfig,
    FunctionRubricConfig,
    GRPOConfig,
    MonarchConfig,
    RLConfig,
    RolloutConfig,
    RolloutTestConfig,
    ScheduleMode,
    StabilityConfig,
    SyncConfig,
    VLLMConfig,
    VLLMWeightConfig,
)

# Trusted import paths from the design's minimal recipe (§4.1).
_DATASET_PATH = "titaninfra.rl.datasets.arithmetic:ArithmeticDataset.Config"
_ROLLOUT_FN_PATH = "examples.rl.math_env:rollout"
_REWARD_FN_PATH = "examples.rl.math_env:reward"


def _model():
    return make_test_model_config(name="kimi_k2_7/Kimi-VL-A3B")


def _train(**overrides):
    kwargs = dict(steps=2, global_batch_size=4, seq_len=2048, ckpt_interval=1, data_backend="torchtitan")
    kwargs.update(overrides)
    return make_test_train_config(**kwargs)


def _algorithm(**overrides):
    kwargs = dict(
        group_size=2,
        num_prompts_per_step=2,
        clip_epsilon=0.2,
        kl_coef=0.0,
        normalize_advantage=True,
        advantage_epsilon=1e-6,
        loss_reduction="token_mean",
    )
    kwargs.update(overrides)
    return GRPOConfig(**kwargs)


def _environment(**overrides):
    kwargs = dict(
        dataset=_DATASET_PATH,
        rollout_fn=_ROLLOUT_FN_PATH,
        max_turns=1,
        timeout_seconds=30,
    )
    kwargs.update(overrides)
    return FunctionEnvConfig(**kwargs)


def _rollout(**overrides):
    kwargs = dict(
        temperature=1,
        top_p=1,
        top_k=0,
        max_prompt_tokens=1024,
        max_response_tokens=256,
        logprobs_mode="processed_logprobs",
        seed=42,
    )
    kwargs.update(overrides)
    return RolloutConfig(**kwargs)


def _resources(**overrides):
    kwargs = dict(
        trainer_gpus=2,
        generator_gpus=1,
        rollout_workers=1,
        max_concurrent_rollouts=8,
    )
    kwargs.update(overrides)
    return MonarchConfig(**kwargs)


def _generator(**overrides):
    kwargs = dict(
        base_url="http://127.0.0.1:18090",
        stop_token_ids=(163586,),
        policy_version=0,
        expected_weight_version="default",
        seed=42,
    )
    kwargs.update(overrides)
    return VLLMConfig(**kwargs)


def _make_config(**overrides):
    kwargs = dict(
        model=_model(),
        train=_train(),
        algorithm=_algorithm(),
        environment=_environment(),
        rubric=FunctionRubricConfig(fn=_REWARD_FN_PATH),
        rollout=_rollout(),
        resources=_resources(),
        generator=_generator(),
        weights=VLLMWeightConfig(backend="nccl", transfer_dtype="bfloat16"),
        schedule=SyncConfig(),
        stability=StabilityConfig(
            mode="strict_native",
            max_abs_logprob_diff=0.1,
            max_k3_kl=0.01,
        ),
    )
    kwargs.update(overrides)
    return RLConfig(**kwargs)




def test_diagnostics_ulp_controls_are_typed_and_default_compatible():
    defaults = DiagnosticsConfig()
    assert defaults.weight_ulp_sample_size == 1024
    assert defaults.logprob_ulp is False
    assert defaults.record_gae_evidence is False

    enabled = DiagnosticsConfig(weight_ulp_sample_size=128, logprob_ulp=True)
    assert enabled.weight_ulp_sample_size == 128
    assert enabled.logprob_ulp is True
    assert _make_config().diagnostics == defaults

    gae = DiagnosticsConfig(record_gae_evidence=True)
    assert gae.record_gae_evidence is True
    assert gae.record_rollouts is False

    for value in (0, -1, True, 1.5, "1024"):
        with pytest.raises(ValidationError):
            DiagnosticsConfig(weight_ulp_sample_size=value)
    with pytest.raises(ValidationError):
        DiagnosticsConfig(logprob_ulp=1)
    with pytest.raises(ValidationError):
        DiagnosticsConfig(record_gae_evidence=1)


def test_rollout_test_truncation_gate_is_optional_and_bounded():
    assert RolloutTestConfig().max_truncation_rate is None
    assert RolloutTestConfig(max_truncation_rate=0.1).max_truncation_rate == 0.1
    assert RolloutTestConfig(max_truncation_rate=0).max_truncation_rate == 0
    assert RolloutTestConfig(max_truncation_rate=1).max_truncation_rate == 1
    for value in (-0.1, 1.1, True, float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            RolloutTestConfig(max_truncation_rate=value)


def test_fixed_batch_preflight_must_use_the_exact_training_batch():
    assert _environment().dataset_mode == "stream"
    with pytest.raises(ValueError, match="fixed_batch"):
        _make_config(
            environment=_environment(dataset_mode="fixed_batch"),
            rollout_test=RolloutTestConfig(sample_count=8),
        )


def test_rollout_budget_must_fit_training_sequence_length():
    with pytest.raises(ValueError, match="train.seq_len"):
        _make_config(train=_train(seq_len=1024))


def test_rollout_budget_must_fit_implicit_server_context_default():
    with pytest.raises(ValueError, match="generator.max_model_len"):
        _make_config(
            train=_train(seq_len=4096),
            rollout=_rollout(max_response_tokens=2048),
            generator=_generator(max_tokens=2048),
        )


def test_rollout_budget_must_fit_explicit_server_context_length():
    with pytest.raises(ValueError, match="generator.max_model_len"):
        _make_config(generator=_generator(max_model_len=1024))

    config = _make_config(generator=_generator(max_model_len=1280))
    assert config.generator.max_model_len == 1280


def test_grpo_loss_chunking_is_strict_and_divides_training_sequence():
    assert _algorithm().num_loss_chunks == 1
    assert _algorithm(num_loss_chunks=8).num_loss_chunks == 8
    for value in (0, -1, True, 1.5, "8"):
        with pytest.raises(ValidationError):
            _algorithm(num_loss_chunks=value)
    with pytest.raises(ValueError, match="num_loss_chunks"):
        _make_config(
            train=_train(seq_len=2049),
            algorithm=_algorithm(num_loss_chunks=8),
        )


def test_rl_config_reuses_shared_model_and_train_objects():
    model = _model()
    train = _train()

    config = _make_config(model=model, train=train)

    assert config.model is model
    assert config.train is train
    assert type(config.model) is ModelConfig
    assert type(config.train) is TrainConfig


def test_algorithm_type_and_identity_preserved():
    algorithm = _algorithm(expert_replay=ExpertReplayConfig(enabled=False))

    config = _make_config(algorithm=algorithm)

    assert config.algorithm is algorithm
    assert type(config.algorithm) is GRPOConfig


def test_all_sub_configs_can_dump():
    config = _make_config()

    for sub in (
        config.model,
        config.train,
        config.renderer,
        config.algorithm,
        config.environment,
        config.rubric,
        config.rollout,
        config.resources,
        config.generator,
        config.weights,
        config.schedule,
        config.stability,
        config.diagnostics,
    ):
        assert isinstance(sub.model_dump(), dict)

    resolved = config.model_dump()
    assert isinstance(resolved, dict)
    for key in (
        "model",
        "train",
        "renderer",
        "algorithm",
        "environment",
        "rubric",
        "rollout",
        "resources",
        "generator",
        "weights",
        "schedule",
        "stability",
        "evaluation",
        "diagnostics",
    ):
        assert key in resolved


def test_unknown_fields_rejected():
    with pytest.raises(ValidationError):
        _make_config(unknown=True)
    with pytest.raises(ValidationError):
        _rollout(unknown=True)
    with pytest.raises(ValidationError):
        _resources(unknown=True)


def test_moe_rl_defaults_enable_expert_replay_and_prefix_caching():
    algorithm = _algorithm()
    # A standalone model-independent algorithm still has no topology decision.
    assert algorithm.expert_replay == ExpertReplayConfig()
    assert algorithm.expert_replay.enabled is False

    config = _make_config(algorithm=algorithm)
    assert config.algorithm.expert_replay == ExpertReplayConfig(enabled=True)
    assert config.generator.enable_prefix_caching is True
    # Default resolution must not mutate an algorithm object reused elsewhere.
    assert algorithm.expert_replay.enabled is False
    dumped = config.model_dump()
    assert dumped["algorithm"]["expert_replay"] == ExpertReplayConfig(enabled=True).model_dump()
    assert RLConfig.model_validate(dumped).algorithm.expert_replay.enabled is True


def test_moe_rl_defaults_respect_missing_nested_enabled_and_record_artifacts():
    config = _make_config(algorithm=_algorithm(expert_replay=ExpertReplayConfig(record_artifacts=True)))
    assert config.algorithm.expert_replay == ExpertReplayConfig(enabled=True, record_artifacts=True)
    with pytest.raises(ValidationError, match="enable_prefix_caching"):
        _make_config(generator=_generator(enable_prefix_caching=False))


@pytest.mark.parametrize("options", [{}, {"record_artifacts": True}])
def test_unresolved_algorithm_serialization_does_not_opt_out_of_r3(options):
    template = _algorithm(expert_replay=ExpertReplayConfig(**options))
    assert template.model_dump()["expert_replay"] == options
    for algorithm in (template.model_dump(), GRPOConfig.model_validate_json(template.model_dump_json())):
        recipe = _make_config(algorithm=algorithm)
        assert recipe.algorithm.expert_replay.enabled
        assert recipe.algorithm.expert_replay.record_artifacts is options.get("record_artifacts", False)
        assert recipe.model_dump()["algorithm"]["expert_replay"]["num_experts"] == 64


def test_archiving_routes_requires_a_live_replay_source():
    with pytest.raises(ValidationError, match="record_artifacts"):
        _make_config(algorithm=_algorithm(expert_replay={"enabled": False, "record_artifacts": True}))
    with pytest.raises(ValidationError, match="record_artifacts"):
        _make_config(
            model=_model().model_copy(update={"name": "qwen3/8B", "ep": 1}),
            algorithm=_algorithm(expert_replay={"record_artifacts": True}),
        )


def test_expert_replay_config_fields_and_identity_are_preserved():
    spec = ExpertReplayConfig(
        enabled=True,
        num_hidden_layers=27,
        top_k=6,
        num_experts=64,
        record_artifacts=True,
    )
    algorithm = _algorithm(expert_replay=spec)
    config = _make_config(
        algorithm=algorithm,
        generator=_generator(enable_prefix_caching=True),
    )
    assert config.algorithm.expert_replay is spec
    assert config.algorithm.expert_replay.record_artifacts is True


def test_expert_replay_enabled_requires_prefix_caching():
    enabled = ExpertReplayConfig(enabled=True)
    with pytest.raises(ValueError, match="enable_prefix_caching"):
        _make_config(algorithm=_algorithm(expert_replay=enabled), generator=_generator(enable_prefix_caching=False))

    config = _make_config(
        algorithm=_algorithm(expert_replay=enabled),
        generator=_generator(enable_prefix_caching=True),
    )
    assert config.algorithm.expert_replay.enabled is True


def test_expert_replay_rejects_an_unpinned_model_family():
    with pytest.raises(ValueError, match="kimi_k2_7/Kimi-VL-A3B"):
        _make_config(
            model=_model().model_copy(update={"name": "deepseek_v3/16B"}),
            algorithm=_algorithm(expert_replay=ExpertReplayConfig(enabled=True)),
            generator=_generator(enable_prefix_caching=True),
        )


def test_unsupported_moe_defaults_fail_closed_even_without_expert_parallelism():
    with pytest.raises(ValueError, match="No verified R3 topology"):
        _make_config(model=_model().model_copy(update={"name": "deepseek_v3/16B", "ep": 1}))


def test_dense_policy_does_not_inherit_kimi_expert_capture():
    config = _make_config(model=_model().model_copy(update={"name": "qwen3/8B", "ep": 1}))
    assert not config.algorithm.expert_replay.enabled
    assert not config.generator.enable_prefix_caching


def test_kimi_r3_rejects_an_explicit_topology_mismatch():
    with pytest.raises(ValueError, match="expert_replay topology"):
        _make_config(algorithm=_algorithm(expert_replay=ExpertReplayConfig(top_k=8)))


def test_expert_replay_disabled_keeps_legacy_prefix_caching_default():
    config = _make_config(algorithm=_algorithm(expert_replay=ExpertReplayConfig(enabled=False)))
    assert config.generator.enable_prefix_caching is False
    assert config.algorithm.expert_replay.enabled is False
    restored = RLConfig.model_validate(config.model_dump())
    assert restored.algorithm.expert_replay.enabled is False
    assert restored.generator.enable_prefix_caching is False


def test_weight_config_exposes_a_validated_nccl_base_port():
    assert VLLMWeightConfig().nccl_base_port == 29500
    assert VLLMWeightConfig(nccl_base_port=29600).nccl_base_port == 29600
    with pytest.raises(ValidationError):
        VLLMWeightConfig(nccl_base_port=0)
    with pytest.raises(ValidationError):
        VLLMWeightConfig(nccl_base_port=65536)


def test_nccl_replica_ports_cannot_overflow():
    with pytest.raises(ValidationError, match="nccl_base_port"):
        _make_config(
            resources=_resources(generator_gpus=2),
            weights=VLLMWeightConfig(nccl_base_port=65535),
        )


def test_http_and_nccl_replica_port_ranges_cannot_overlap():
    with pytest.raises(ValidationError, match="overlap|collision"):
        _make_config(
            resources=_resources(generator_gpus=2),
            generator=_generator(base_url="http://127.0.0.1:29500"),
            weights=VLLMWeightConfig(nccl_base_port=29500),
        )


def test_zero_variance_warning_threshold_is_explicit_and_validated():
    assert SyncConfig().zero_variance_warning_threshold == 4
    assert SyncConfig(zero_variance_warning_threshold=2).zero_variance_warning_threshold == 2
    with pytest.raises(ValidationError):
        SyncConfig(zero_variance_warning_threshold=0)
    with pytest.raises(ValidationError):
        SyncConfig(zero_variance_warning_threshold=True)


def test_renderer_config_is_typed_and_persisted():
    from titaninfra.rl import RendererConfig

    config = _make_config()
    assert config.renderer == RendererConfig(family="kimi_vl")
    assert config.model_dump()["renderer"] == {"family": "kimi_vl"}
    with pytest.raises(ValidationError):
        RendererConfig(family="unknown")
    with pytest.raises(ValidationError):
        RendererConfig(unknown=True)


def test_rollout_test_config_is_optional_and_validated():
    from titaninfra.rl import RolloutTestConfig

    assert _make_config().rollout_test is None
    config = _make_config(
        rollout_test=RolloutTestConfig(sample_count=8, max_accuracy=0.95)
    )
    assert config.rollout_test.sample_count == 8
    assert config.rollout_test.max_accuracy == 0.95
    assert RolloutTestConfig().sample_count == 16
    assert RolloutTestConfig().max_accuracy == 0.99
    with pytest.raises(ValidationError):
        RolloutTestConfig(sample_count=0)
    with pytest.raises(ValidationError):
        RolloutTestConfig(sample_count=True)
    with pytest.raises(ValidationError):
        RolloutTestConfig(max_accuracy=1.1)
    with pytest.raises(ValidationError):
        RolloutTestConfig(max_accuracy=True)
    with pytest.raises(ValidationError, match="divisible"):
        _make_config(rollout_test=RolloutTestConfig(sample_count=1))


def test_rl_config_rejects_tensor_parallel_until_loss_group_reduction_exists():
    model = _model().model_copy(update={"tp": 2})
    with pytest.raises(ValueError, match="model.tp=1"):
        _make_config(model=model)


def test_batch_size_must_match_group_size_times_prompts():
    # TrainConfig itself accepts global_batch_size=3; the mismatch must be
    # caught when it is validated against group_size * num_prompts_per_step.
    train = _train(global_batch_size=3)
    assert train.global_batch_size == 3
    with pytest.raises(ValidationError):
        _make_config(train=train)


def test_a_below_unit_temperature_is_accepted():
    # The temperature is not pinned to 1: a reasoning model re-derives the
    # same result in a loop when the sampling is too wide. The generator
    # inherits it from the rollout.
    config = _make_config(rollout=_rollout(temperature=0.7))
    assert config.rollout.temperature == 0.7
    assert config.generator.temperature == 0.7


def test_greedy_sampling_rejected():
    # The trainer divides its logits by the temperature, so zero would
    # divide by zero.
    with pytest.raises(ValidationError):
        _make_config(rollout=_rollout(temperature=0))
    with pytest.raises(ValidationError):
        _make_config(rollout=_rollout(temperature=0.0))


def test_a_masked_nucleus_is_rejected():
    # The trainer does not replay the server's sampling support, so a
    # truncated nucleus would make the two sides score different
    # distributions.
    with pytest.raises(ValidationError):
        _make_config(rollout=_rollout(top_p=0.9))
    with pytest.raises(ValidationError):
        _make_config(rollout=_rollout(top_k=20))


def test_pd_fields_do_not_exist_and_are_rejected():
    with pytest.raises(ValidationError):
        _resources(enable_pd_disagg=True)
    with pytest.raises(ValidationError):
        _resources(prefill_gpus=1)
    with pytest.raises(ValidationError):
        _make_config(enable_pd=True)


def test_generator_rollout_sampling_and_token_budget_mismatch_rejected():
    # A generator that sets a sampling field to something the rollout does
    # not have is a recipe mistake and is reported, not silently resolved.
    with pytest.raises(ValidationError):
        _make_config(generator=_generator(temperature=0.7))
    with pytest.raises(ValidationError):
        _make_config(generator=_generator(top_p=0.9))
    with pytest.raises(ValidationError):
        _make_config(generator=_generator(top_k=5))
    with pytest.raises(ValidationError):
        _make_config(generator=_generator(max_tokens=128))


def test_generator_inherits_the_rollout_sampling_point():
    # The generator's sampling fields are the rollout's, so a recipe that
    # changes one side cannot leave the other behind.
    config = _make_config(rollout=_rollout(temperature=0.8))
    assert config.generator.temperature == 0.8
    assert config.generator.top_p == config.rollout.top_p
    assert config.generator.top_k == config.rollout.top_k
    assert config.generator.max_tokens == config.rollout.max_response_tokens
    assert config.generator.seed == config.rollout.seed


def test_initial_version_must_be_policy_zero_default():
    with pytest.raises(ValidationError):
        _make_config(generator=_generator(policy_version=1))
    with pytest.raises(ValidationError):
        _make_config(generator=_generator(expected_weight_version="1"))


def test_function_arm_recipe_rejects_a_multiturn_environment():
    # The function-env arm is single-turn only (max_turns=1); the bounded
    # multi-turn contract belongs to the message arms. Assertions unchanged
    # from the original test — the rename only names the arm explicitly.
    with pytest.raises(ValidationError):
        _make_config(environment=_environment(max_turns=2))


def test_rl_gym_environment_inherits_the_bounded_max_turns_contract():
    # RLGymEnvironmentConfig inherits MessageEnvironmentConfig.max_turns
    # unchanged: default 2, strict integers in [1, 8] (bool/float/str are
    # validation errors, never lax-coerced).
    from titaninfra.rl.config import RLGymEnvironmentConfig

    assert RLGymEnvironmentConfig(max_context_tokens=1024).max_turns == 2
    for value in (1, 8):
        assert RLGymEnvironmentConfig(max_context_tokens=1024, max_turns=value).max_turns == value
    for value in (0, 9, True, 1.0, "3"):
        with pytest.raises(ValidationError):
            RLGymEnvironmentConfig(max_context_tokens=1024, max_turns=value)


def test_bool_numeric_inputs_rejected():
    with pytest.raises(ValidationError):
        _rollout(top_k=True)
    with pytest.raises(ValidationError):
        _rollout(seed=False)
    with pytest.raises(ValidationError):
        _rollout(temperature=True)
    with pytest.raises(ValidationError):
        _resources(trainer_gpus=True)
    with pytest.raises(ValidationError):
        _algorithm(group_size=True)
    with pytest.raises(ValidationError):
        _algorithm(clip_epsilon=True)


# ---------------------------------------------------------------------------
# FunctionEnvConfig.dataset_kwargs (trusted dataset construction arguments)
# ---------------------------------------------------------------------------


def test_environment_dataset_kwargs_defaults_to_empty_and_serializable():
    environment = _environment()

    assert environment.dataset_kwargs == {}
    dumped = environment.model_dump()
    assert dumped["dataset_kwargs"] == {}
    assert json.loads(json.dumps(dumped))["dataset_kwargs"] == {}


def test_environment_dataset_kwargs_are_frozen():
    environment = _environment(dataset_kwargs={"seed": 7})

    assert environment.dataset_kwargs == {"seed": 7}
    with pytest.raises(ValidationError):
        environment.dataset_kwargs = {"seed": 8}


def test_environment_dataset_kwargs_reject_non_string_keys():
    with pytest.raises(ValidationError):
        _environment(dataset_kwargs={1: "seed-as-int-key"})


def test_environment_dataset_kwargs_reject_non_serializable_values():
    with pytest.raises(ValidationError):
        _environment(dataset_kwargs={"rows": object()})


def test_environment_dataset_kwargs_reject_bool_keys():
    with pytest.raises(ValidationError):
        _environment(dataset_kwargs={True: "bool-key"})


# ---------------------------------------------------------------------------
# MonarchConfig.device_ids (explicit GPU selection for the runtime)
# ---------------------------------------------------------------------------


def test_resources_device_ids_default_to_none_for_automatic_selection():
    resources = _resources()

    assert resources.device_ids is None


def test_resources_device_ids_accept_numeric_strings_in_order():
    resources = _resources(device_ids=("3", "1", "2"))

    assert resources.device_ids == ("3", "1", "2")


def test_resources_device_ids_reject_invalid_entries():
    with pytest.raises(ValidationError):
        _resources(device_ids=())  # empty
    with pytest.raises(ValidationError):
        _resources(device_ids=("1", "1"))  # duplicate
    with pytest.raises(ValidationError):
        _resources(device_ids=("a",))  # non-numeric
    with pytest.raises(ValidationError):
        _resources(device_ids=("1", 2))  # non-string
    with pytest.raises(ValidationError):
        _resources(device_ids="12")  # bare string, not a sequence
    with pytest.raises(ValidationError):
        _resources(device_ids=("1", True))  # boolean
    with pytest.raises(ValidationError):
        _resources(device_ids=("[1]",))  # punctuation


def test_full_recipe_round_trips_device_ids_and_dataset_kwargs():
    environment = _environment(dataset_kwargs={"seed": 7, "num_samples": 4})
    resources = _resources(device_ids=("1", "2", "3"))

    config = _make_config(environment=environment, resources=resources)

    assert config.resources.device_ids == ("1", "2", "3")
    assert config.environment.dataset_kwargs == {"seed": 7, "num_samples": 4}
    resolved = config.model_dump()
    assert resolved["resources"]["device_ids"] == ("1", "2", "3")
    assert resolved["environment"]["dataset_kwargs"] == {"seed": 7, "num_samples": 4}


# ---------------------------------------------------------------------------
# MonarchConfig startup/shutdown budgets (bounded runtime provisioning)
# ---------------------------------------------------------------------------


def test_resources_startup_and_shutdown_timeouts_default_and_round_trip():
    # Legacy recipes construct unchanged: both budgets are infra defaults.
    resources = _resources()

    assert resources.startup_timeout_seconds == 600.0
    assert resources.shutdown_timeout_seconds == 120.0

    resources = _resources(startup_timeout_seconds=30.5, shutdown_timeout_seconds=2.0)
    assert resources.startup_timeout_seconds == 30.5
    assert resources.shutdown_timeout_seconds == 2.0

    config = _make_config(resources=resources)
    resolved = config.model_dump()
    assert resolved["resources"]["startup_timeout_seconds"] == 30.5
    assert resolved["resources"]["shutdown_timeout_seconds"] == 2.0


@pytest.mark.parametrize("field", ["startup_timeout_seconds", "shutdown_timeout_seconds"])
def test_resources_timeouts_reject_bool_nan_and_infinite(field):
    for bad in (True, False, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValidationError):
            _resources(**{field: bad})


@pytest.mark.parametrize("field", ["startup_timeout_seconds", "shutdown_timeout_seconds"])
def test_resources_timeouts_reject_nonpositive_values(field):
    with pytest.raises(ValidationError):
        _resources(**{field: 0})
    with pytest.raises(ValidationError):
        _resources(**{field: 0.0})
    with pytest.raises(ValidationError):
        _resources(**{field: -1.0})


def test_resources_timeouts_accept_plain_positive_numbers():
    assert _resources(startup_timeout_seconds=1).startup_timeout_seconds == 1.0
    assert _resources(shutdown_timeout_seconds=0.5).shutdown_timeout_seconds == 0.5


def test_sync_config_empty_step_budget_defaults_and_validation():
    # Explicit infrastructure default (8) with a strictly positive budget:
    # zero would forbid any empty step outright.
    assert SyncConfig().max_consecutive_empty_steps == 8
    assert SyncConfig(max_consecutive_empty_steps=3).max_consecutive_empty_steps == 3
    with pytest.raises(ValidationError):
        SyncConfig(max_consecutive_empty_steps=0)
    with pytest.raises(ValidationError):
        SyncConfig(max_consecutive_empty_steps=-1)
    with pytest.raises(ValidationError):
        SyncConfig(max_consecutive_empty_steps=True)
    with pytest.raises(ValidationError):
        SyncConfig(max_consecutive_empty_steps=2.0)


def test_recipe_allows_positive_checkpoint_intervals():
    assert _make_config(train=_train(ckpt_interval=500)).train.ckpt_interval == 500
    with pytest.raises(ValueError, match="async_checkpoint='disabled'"):
        _make_config(train=_train(async_checkpoint="async"))


def test_public_run_rejects_unwired_diagnostic_modes_and_kl():
    with pytest.raises(ValueError, match="strict_native"):
        _make_config(
            stability=StabilityConfig(
                mode="freeze_policy",
                max_abs_logprob_diff=0.1,
                max_k3_kl=0.01,
            )
        )
    with pytest.raises(ValueError, match="kl_coef=0"):
        _make_config(algorithm=_algorithm(kl_coef=0.1))


def test_generator_and_rollout_seeds_must_agree():
    with pytest.raises(ValueError, match="seed"):
        _make_config(generator=_generator(seed=0))


# ---------------------------------------------------------------------------
# DiagnosticsConfig (optional heavy artifacts; metrics stay always-on)
# ---------------------------------------------------------------------------


def test_diagnostics_config_defaults_and_contract():
    from titaninfra.rl import DiagnosticsConfig

    diagnostics = DiagnosticsConfig()

    assert diagnostics.record_rollouts is False
    assert DiagnosticsConfig(record_rollouts=True).record_rollouts is True
    assert diagnostics.model_dump() == {
        "record_rollouts": False,
        "weight_ulp_sample_size": 1024,
        "logprob_ulp": False,
        "record_gae_evidence": False,
        "parity": {"mode": "off", "max_ulp": 2**30, "max_mean_abs_diff": 0.05,
                   "abs_tolerance": 0.1, "max_exceed_fraction": 0.1},
    }
    # lax coercion would silently turn 1 into True; the switch is strict.
    with pytest.raises(ValidationError):
        DiagnosticsConfig(record_rollouts=1)
    with pytest.raises(ValidationError):
        DiagnosticsConfig(unknown=True)
    with pytest.raises(ValidationError):
        diagnostics.record_rollouts = True  # frozen


# ---------------------------------------------------------------------------
# EvaluationConfig (periodic fixed-sample evaluation under the frozen policy)
# ---------------------------------------------------------------------------

_EVAL_DATASET_PATH = "titaninfra.rl.datasets.arithmetic:ArithmeticDataset.Config"


def test_evaluation_config_defaults_and_serializable_dump():
    from titaninfra.rl import EvaluationConfig

    evaluation = EvaluationConfig(dataset=_EVAL_DATASET_PATH)

    assert evaluation.dataset == _EVAL_DATASET_PATH
    assert evaluation.dataset_kwargs == {}
    assert evaluation.sample_count == 16
    assert evaluation.interval == 8
    assert evaluation.before_training is True
    assert evaluation.bootstrap_samples == 10000
    assert evaluation.seed is None
    dumped = evaluation.model_dump()
    assert dumped == {
        "seed": None,
        "dataset": _EVAL_DATASET_PATH,
        "dataset_kwargs": {},
        "sample_count": 16,
        "interval": 8,
        "before_training": True,
        "bootstrap_samples": 10000,
    }
    assert json.loads(json.dumps(dumped)) == dumped


def test_evaluation_config_dataset_is_required_trusted_module_attr_path():
    from titaninfra.rl import EvaluationConfig

    with pytest.raises(ValidationError):
        EvaluationConfig()  # dataset is required
    with pytest.raises(ValidationError):
        EvaluationConfig(dataset="")
    with pytest.raises(ValidationError):
        EvaluationConfig(dataset="no-colon-here")
    with pytest.raises(ValidationError):
        EvaluationConfig(dataset=":Config")
    with pytest.raises(ValidationError):
        EvaluationConfig(dataset="titaninfra.rl.datasets.arithmetic:")
    with pytest.raises(ValidationError):
        EvaluationConfig(dataset="titaninfra.rl.datasets.arithmetic:Bad Attr")
    # dotted module and dotted attr stay admissible (e.g. Dataset.Config).
    evaluation = EvaluationConfig(
        dataset="titaninfra.rl.datasets.arithmetic:ArithmeticDataset.Config"
    )
    assert evaluation.dataset == _EVAL_DATASET_PATH


def test_evaluation_config_numeric_fields_are_strict_and_bounded():
    from titaninfra.rl import EvaluationConfig

    with pytest.raises(ValidationError):
        EvaluationConfig(dataset=_EVAL_DATASET_PATH, sample_count=0)
    with pytest.raises(ValidationError):
        EvaluationConfig(dataset=_EVAL_DATASET_PATH, sample_count=True)
    with pytest.raises(ValidationError):
        EvaluationConfig(dataset=_EVAL_DATASET_PATH, sample_count=2.0)
    with pytest.raises(ValidationError):
        EvaluationConfig(dataset=_EVAL_DATASET_PATH, interval=0)
    with pytest.raises(ValidationError):
        EvaluationConfig(dataset=_EVAL_DATASET_PATH, interval=True)
    with pytest.raises(ValidationError):
        EvaluationConfig(dataset=_EVAL_DATASET_PATH, bootstrap_samples=99)
    with pytest.raises(ValidationError):
        EvaluationConfig(dataset=_EVAL_DATASET_PATH, bootstrap_samples=True)
    assert (
        EvaluationConfig(dataset=_EVAL_DATASET_PATH, bootstrap_samples=100).bootstrap_samples
        == 100
    )
    with pytest.raises(ValidationError):
        EvaluationConfig(dataset=_EVAL_DATASET_PATH, before_training=1)
    with pytest.raises(ValidationError):
        EvaluationConfig(dataset=_EVAL_DATASET_PATH, before_training="yes")


def test_evaluation_config_dataset_kwargs_must_be_a_json_object():
    from titaninfra.rl import EvaluationConfig

    with pytest.raises(ValidationError):
        EvaluationConfig(dataset=_EVAL_DATASET_PATH, dataset_kwargs=[("split", "test")])
    with pytest.raises(ValidationError):
        EvaluationConfig(dataset=_EVAL_DATASET_PATH, dataset_kwargs={1: "x"})
    with pytest.raises(ValidationError):
        EvaluationConfig(dataset=_EVAL_DATASET_PATH, dataset_kwargs={True: "x"})
    with pytest.raises(ValidationError):
        EvaluationConfig(dataset=_EVAL_DATASET_PATH, dataset_kwargs={"rows": object()})

    evaluation = EvaluationConfig(
        dataset=_EVAL_DATASET_PATH, dataset_kwargs={"split": "test", "seed": 7}
    )
    assert evaluation.dataset_kwargs == {"split": "test", "seed": 7}
    with pytest.raises(ValidationError):
        EvaluationConfig(dataset=_EVAL_DATASET_PATH, unknown=True)
    with pytest.raises(ValidationError):
        evaluation.dataset_kwargs = {}  # frozen


def test_rl_config_diagnostics_default_preserves_legacy_behavior():
    from titaninfra.rl import DiagnosticsConfig

    # Legacy recipes construct without either new field and resolve to the
    # always-on contract: metrics and sample identity recorded, raw rollout
    # JSONL off.
    config = _make_config()

    assert config.evaluation is None
    assert config.diagnostics == DiagnosticsConfig()
    assert config.diagnostics.record_rollouts is False
    resolved = config.model_dump()
    assert resolved["evaluation"] is None
    assert resolved["diagnostics"] == {
        "record_rollouts": False,
        "weight_ulp_sample_size": 1024,
        "logprob_ulp": False,
        "record_gae_evidence": False,
        "parity": {"mode": "off", "max_ulp": 2**30, "max_mean_abs_diff": 0.05,
                   "abs_tolerance": 0.1, "max_exceed_fraction": 0.1},
    }


def test_rl_config_resolved_dump_contains_evaluation_concrete_values():
    from titaninfra.rl import EvaluationConfig

    config = _make_config(
        evaluation=EvaluationConfig(
            dataset=_EVAL_DATASET_PATH,
            dataset_kwargs={"split": "test"},
            sample_count=32,
            interval=4,
            before_training=False,
            bootstrap_samples=2000,
        )
    )
    assert config.evaluation.seed is None

    resolved = config.model_dump()
    assert resolved["evaluation"] == {
        "seed": None,
        "dataset": _EVAL_DATASET_PATH,
        "dataset_kwargs": {"split": "test"},
        "sample_count": 32,
        "interval": 4,
        "before_training": False,
        "bootstrap_samples": 2000,
    }
    assert json.loads(json.dumps(resolved["evaluation"])) == resolved["evaluation"]


def test_evaluation_sample_count_must_match_freeze_step_batch_contract():
    from titaninfra.rl import EvaluationConfig

    # Default recipe has num_prompts_per_step=2: the default sample_count=16
    # already satisfies the freeze_step batch contract.
    config = _make_config(evaluation=EvaluationConfig(dataset=_EVAL_DATASET_PATH))
    assert config.evaluation.sample_count == 16
    with pytest.raises(ValidationError, match="divisible"):
        _make_config(evaluation=EvaluationConfig(dataset=_EVAL_DATASET_PATH, sample_count=3))
    # The preflight rollout test keeps its own independent divisibility
    # contract; both can be configured at once.
    from titaninfra.rl import RolloutTestConfig

    config = _make_config(
        rollout_test=RolloutTestConfig(sample_count=8),
        evaluation=EvaluationConfig(dataset=_EVAL_DATASET_PATH, sample_count=16),
    )
    assert config.rollout_test.sample_count == 8
    assert config.evaluation.sample_count == 16


# ---------------------------------------------------------------------------
# MonarchConfig.max_concurrent_rollout_groups (bounded group fan-out)
# ---------------------------------------------------------------------------


def test_max_concurrent_rollout_groups_defaults_to_one_and_serial():
    resources = _resources()

    assert resources.max_concurrent_rollout_groups == 1
    assert _resources(max_concurrent_rollout_groups=3).max_concurrent_rollout_groups == 3

    config = _make_config()
    assert config.resources.max_concurrent_rollout_groups == 1
    resolved = config.model_dump()
    assert resolved["resources"]["max_concurrent_rollout_groups"] == 1
    config = _make_config(resources=_resources(max_concurrent_rollout_groups=2))
    assert config.model_dump()["resources"]["max_concurrent_rollout_groups"] == 2


def test_max_concurrent_rollout_groups_is_strict_and_bounded():
    for bad in (0, -1, True, False, 2.0, "2"):
        with pytest.raises(ValidationError):
            _resources(max_concurrent_rollout_groups=bad)
    # frozen like every other field: mutation fails loudly.
    resources = _resources(max_concurrent_rollout_groups=2)
    with pytest.raises(ValidationError):
        resources.max_concurrent_rollout_groups = 3


def test_concurrent_groups_require_enough_rollout_slots():
    # group_size=2, groups=3 -> the pool must serve 6 concurrent siblings.
    with pytest.raises(ValidationError, match="max_concurrent_rollouts must"):
        _make_config(
            algorithm=_algorithm(num_prompts_per_step=4),
            train=_train(global_batch_size=8),
            resources=_resources(max_concurrent_rollout_groups=3, max_concurrent_rollouts=4),
        )
    # Exactly at the bound is admissible.
    config = _make_config(
        algorithm=_algorithm(num_prompts_per_step=4),
        train=_train(global_batch_size=8),
        resources=_resources(max_concurrent_rollout_groups=3, max_concurrent_rollouts=6),
    )
    assert config.resources.max_concurrent_rollout_groups == 3


def test_concurrent_groups_cannot_exceed_prompts_per_step():
    # More concurrent groups than prompts per step buys nothing.
    with pytest.raises(ValidationError, match="num_prompts_per_step"):
        _make_config(
            algorithm=_algorithm(num_prompts_per_step=2),
            resources=_resources(max_concurrent_rollout_groups=3, max_concurrent_rollouts=8),
        )
    # Exactly at the prompt count is admissible.
    config = _make_config(
        algorithm=_algorithm(num_prompts_per_step=2),
        resources=_resources(max_concurrent_rollout_groups=2, max_concurrent_rollouts=4),
    )
    assert config.resources.max_concurrent_rollout_groups == 2


def test_default_groups_keep_legacy_recipes_unconstrained():
    # groups=1 (the default) preserves legacy serial-per-group behavior
    # exactly: even fewer rollout slots than one group's siblings stay valid.
    config = _make_config(
        algorithm=_algorithm(group_size=4, num_prompts_per_step=2),
        train=_train(global_batch_size=8),
        resources=_resources(max_concurrent_rollouts=1),
    )
    assert config.resources.max_concurrent_rollout_groups == 1


def test_colocated_generators_default_off_and_validate_the_complete_opt_in():
    config = _make_config()
    assert config.resources.colocate_generators is False
    assert config.resources.colocated_gpu_memory_utilization == 0.40
    assert config.generator.gpu_memory_utilization == 0.85
    assert config.generator.enable_sleep_mode is False
    assert config.generator.sleep_level == 1

    static_colocated = _make_config(
        resources=_resources(generator_gpus=4, colocate_generators=True)
    )
    assert static_colocated.schedule.mode is ScheduleMode.STATIC_DISJOINT
    assert static_colocated.generator.enable_sleep_mode is False

    config = _make_config(
        resources=_resources(generator_gpus=4, colocate_generators=True),
        generator=_generator(enable_sleep_mode=True),
        schedule=SyncConfig(mode=ScheduleMode.COLOCATED_SLEEP),
    )
    assert config.resources.colocate_generators is True
    assert config.resources.generator_gpus == 4
    assert config.generator.enable_sleep_mode is True
    assert config.schedule.mode is ScheduleMode.COLOCATED_SLEEP
    resolved = config.model_dump(mode="json")
    assert json.loads(json.dumps(resolved)) == resolved


def test_schedule_config_accepts_exact_strings_but_not_unknown_modes():
    assert SyncConfig(mode="colocated_sleep").mode is ScheduleMode.COLOCATED_SLEEP
    assert SyncConfig().model_dump(mode="json")["mode"] == "static_disjoint"
    with pytest.raises(ValidationError):
        SyncConfig(mode="async")


def test_colocated_sleep_schedule_validates_resources_and_native_sleep():
    with pytest.raises(ValidationError, match="colocate_generators"):
        _make_config(
            generator=_generator(enable_sleep_mode=True),
            schedule=SyncConfig(mode=ScheduleMode.COLOCATED_SLEEP),
        )
    with pytest.raises(ValidationError, match="enable_sleep_mode"):
        _make_config(
            resources=_resources(generator_gpus=4, colocate_generators=True),
            schedule=SyncConfig(mode=ScheduleMode.COLOCATED_SLEEP),
        )
    with pytest.raises(ValidationError, match="generator_gpus.*trainer_gpus"):
        _make_config(
            resources=_resources(generator_gpus=1, colocate_generators=True),
            generator=_generator(enable_sleep_mode=True),
            schedule=SyncConfig(mode=ScheduleMode.COLOCATED_SLEEP),
        )


@pytest.mark.parametrize("field", ["gpu_memory_utilization", "colocated_gpu_memory_utilization"])
@pytest.mark.parametrize("value", [True, False, 0, -0.1, 1, 1.1, float("nan"), float("inf")])
def test_gpu_memory_utilization_is_a_finite_fraction_below_one(field, value):
    with pytest.raises(ValidationError):
        if field == "gpu_memory_utilization":
            _generator(**{field: value})
        else:
            _resources(**{field: value})


def test_native_sleep_level_excludes_scheduler_only_level_zero():
    assert _generator(sleep_level=1).sleep_level == 1
    assert _generator(sleep_level=2).sleep_level == 2
    for value in (0, 3, True, "2"):
        with pytest.raises(ValidationError):
            _generator(sleep_level=value)


def test_colocated_partial_weight_publish_requires_level_one_restore():
    with pytest.raises(ValidationError, match="sleep_level=1"):
        _make_config(
            resources=_resources(generator_gpus=4, colocate_generators=True),
            generator=_generator(enable_sleep_mode=True, sleep_level=2),
            schedule=SyncConfig(mode=ScheduleMode.COLOCATED_SLEEP),
        )


def test_vllm_scheduler_and_kernel_controls_are_explicit_and_serializable():
    defaults = _generator()
    assert defaults.max_num_seqs is None
    assert defaults.max_num_batched_tokens is None
    assert defaults.enforce_eager is True
    assert defaults.async_scheduling is False
    assert defaults.enable_prefix_caching is False
    assert defaults.sleep_mode_offload_cudagraph is False

    generator = _generator(
        max_num_seqs=32,
        max_num_batched_tokens=16384,
        enforce_eager=False,
        async_scheduling=True,
        enable_prefix_caching=True,
    )
    assert generator.max_num_seqs == 32
    assert generator.max_num_batched_tokens == 16384
    assert generator.enforce_eager is False
    assert generator.async_scheduling is True
    assert generator.enable_prefix_caching is True
    resolved = _make_config(generator=generator).model_dump(mode="json")["generator"]
    assert json.loads(json.dumps(resolved)) == resolved


def test_cudagraph_sleep_offload_requires_sleep_and_cuda_graphs():
    with pytest.raises(ValidationError, match="sleep_mode_offload_cudagraph"):
        _generator(sleep_mode_offload_cudagraph=True)
    with pytest.raises(ValidationError, match="sleep_mode_offload_cudagraph"):
        _generator(enable_sleep_mode=True, sleep_mode_offload_cudagraph=True)

    generator = _generator(
        enable_sleep_mode=True,
        enforce_eager=False,
        sleep_mode_offload_cudagraph=True,
    )
    assert generator.sleep_mode_offload_cudagraph is True
    assert "sleep_mode_offload_cudagraph" in generator.model_dump(mode="json")


@pytest.mark.parametrize("field", ["max_num_seqs", "max_num_batched_tokens"])
@pytest.mark.parametrize("value", [True, 0, -1, 1.5, "32"])
def test_vllm_scheduler_limits_require_strict_positive_integers(field, value):
    with pytest.raises(ValidationError):
        _generator(**{field: value})


@pytest.mark.parametrize(
    "field", ["enforce_eager", "async_scheduling", "enable_prefix_caching"]
)
@pytest.mark.parametrize("value", [0, 1, "true", None])
def test_vllm_kernel_switches_require_real_booleans(field, value):
    with pytest.raises(ValidationError):
        _generator(**{field: value})


def test_vllm_token_budget_must_cover_effective_sequence_slots():
    with pytest.raises(ValidationError, match="max_num_batched_tokens"):
        _make_config(
            resources=_resources(generator_gpus=4, max_concurrent_rollouts=128),
            generator=_generator(max_num_batched_tokens=16),
        )
    config = _make_config(
        resources=_resources(generator_gpus=4, max_concurrent_rollouts=128),
        generator=_generator(max_num_seqs=16, max_num_batched_tokens=16384),
    )
    assert config.generator.max_num_seqs == 16


# ---------------------------------------------------------------------------
# MessageEnvironmentConfig (typed bounded N-turn message environment recipe)
# ---------------------------------------------------------------------------

_MESSAGE_FACTORY_PATH = "examples.rl.message_math_env:make_environment"


def _message_environment(**overrides):
    from titaninfra.rl import MessageEnvironmentConfig

    kwargs = dict(
        dataset=_DATASET_PATH,
        factory=_MESSAGE_FACTORY_PATH,
        max_context_tokens=1536,
        timeout_seconds=30,
    )
    kwargs.update(overrides)
    return MessageEnvironmentConfig(**kwargs)


def test_message_environment_config_fields_defaults_and_strict_context_budget():
    environment = _message_environment()

    assert isinstance(environment, FunctionEnvConfig)
    assert environment.factory == _MESSAGE_FACTORY_PATH
    assert environment.max_turns == 2
    assert environment.max_context_tokens == 1536
    # Inherited function-environment fields stay available to the shared
    # dataset/preflight/evaluation iterators.
    assert environment.dataset == _DATASET_PATH
    assert environment.dataset_mode == "stream"
    assert environment.dataset_kwargs == {}
    assert environment.timeout_seconds == 30
    # The message branch never reads rollout_fn; it stays optional and unset.
    assert environment.rollout_fn is None

    dumped = environment.model_dump()
    assert dumped["factory"] == _MESSAGE_FACTORY_PATH
    assert dumped["max_turns"] == 2
    assert dumped["max_context_tokens"] == 1536

    with pytest.raises(ValidationError):
        _message_environment(unknown_field=True)  # extra="forbid"
    with pytest.raises(ValidationError):
        environment.max_context_tokens = 2048  # frozen
    # max_context_tokens is a required strict int >= 1.
    for value in (0, -1, True, 1.5, "1536"):
        with pytest.raises(ValidationError):
            _message_environment(max_context_tokens=value)


@pytest.mark.parametrize("value", [1, 2, 3, 8])
def test_message_environment_accepts_bounded_turn_counts(value):
    assert _message_environment(max_turns=value).max_turns == value


@pytest.mark.parametrize("value", [0, -1, 9, True, 1.0, "3"])
def test_message_environment_rejects_invalid_turn_counts(value):
    # max_turns is a strict int in [1, 8]: pydantic's lax coercion would
    # silently accept True/1.0/"3", so those fail loudly like out-of-range ints.
    with pytest.raises(ValidationError):
        _message_environment(max_turns=value)


def test_message_environment_factory_must_be_a_trusted_import_path():
    for value in ("", "no-colon-here", ":make_environment", "examples.rl.env:", "Bad Attr"):
        with pytest.raises(ValidationError, match="factory"):
            _message_environment(factory=value)
    # Dotted module and dotted attr stay admissible.
    environment = _message_environment(factory="examples.rl.env:make.make_environment")
    assert environment.factory == "examples.rl.env:make.make_environment"


def test_message_environment_does_not_require_rollout_fn_at_recipe_level():
    # FunctionEnv keeps its rollout_fn requirement; the message branch only
    # requires the dataset and the factory.
    config = _make_config(environment=_message_environment())
    assert config.environment.rollout_fn is None
    with pytest.raises(ValueError, match="rollout_fn"):
        _make_config(environment=_environment(rollout_fn=None))


def test_message_environment_rejects_an_explicit_rollout_fn():
    # The message branch drives run_message_rollout through environment.factory
    # and never reads rollout_fn; carrying one silently would be a wiring
    # mistake, so the config fails loud instead of ignoring it.
    with pytest.raises(ValidationError, match="factory"):
        _message_environment(rollout_fn=_ROLLOUT_FN_PATH)


def test_message_environment_union_discriminates_dict_payloads():
    from titaninfra.rl import MessageEnvironmentConfig

    message_config = _make_config(
        environment={
            "dataset": _DATASET_PATH,
            "factory": _MESSAGE_FACTORY_PATH,
            "max_context_tokens": 1536,
        }
    )
    assert isinstance(message_config.environment, MessageEnvironmentConfig)
    assert message_config.environment.max_turns == 2

    three_turn_config = _make_config(
        environment={
            "dataset": _DATASET_PATH,
            "factory": _MESSAGE_FACTORY_PATH,
            "max_context_tokens": 1536,
            "max_turns": 3,
        }
    )
    assert isinstance(three_turn_config.environment, MessageEnvironmentConfig)
    assert three_turn_config.environment.max_turns == 3

    legacy_config = _make_config(
        environment={
            "dataset": _DATASET_PATH,
            "rollout_fn": _ROLLOUT_FN_PATH,
            "max_turns": 1,
        }
    )
    assert type(legacy_config.environment) is FunctionEnvConfig


def test_rl_config_message_environment_preserves_identity_and_dumps():
    environment = _message_environment(dataset_kwargs={"seed": 7})

    config = _make_config(environment=environment)

    assert config.environment is environment
    assert type(config.environment) is not FunctionEnvConfig
    resolved = config.model_dump()
    assert resolved["environment"]["factory"] == _MESSAGE_FACTORY_PATH
    assert resolved["environment"]["max_turns"] == 2
    assert resolved["environment"]["max_context_tokens"] == 1536
    assert resolved["environment"]["dataset_kwargs"] == {"seed": 7}
    assert json.loads(json.dumps(resolved["environment"])) == resolved["environment"]


def test_single_message_turn_only_reserves_the_response_once():
    # The environment checks the prompt before generation. A one-turn
    # task has no previous completion to fit into that prompt.
    config = _make_config(environment=_message_environment(max_turns=1, max_context_tokens=1024))
    assert config.environment.max_context_tokens == config.rollout.max_prompt_tokens
    with pytest.raises(ValueError, match="max_context_tokens"):
        _make_config(environment=_message_environment(max_turns=1, max_context_tokens=1023))
    with pytest.raises(ValueError, match="train.seq_len"):
        _make_config(environment=_message_environment(max_turns=1, max_context_tokens=1793))
    with pytest.raises(ValueError, match="generator.max_model_len"):
        _make_config(
            environment=_message_environment(max_turns=1, max_context_tokens=1400),
            generator=_generator(max_model_len=1655),
        )


def test_message_context_budget_must_cover_rollout_prompt_plus_response():
    # Default recipe: max_prompt_tokens=1024 + max_response_tokens=256 = 1280.
    config = _make_config(environment=_message_environment(max_context_tokens=1280))
    assert config.environment.max_context_tokens == 1280
    with pytest.raises(ValueError, match="max_context_tokens"):
        _make_config(environment=_message_environment(max_context_tokens=1279))


def test_message_context_plus_response_must_fit_train_seq_len():
    # 1793 + 256 = 2049 > seq_len 2048; exactly at the bound is admissible.
    config = _make_config(environment=_message_environment(max_context_tokens=1792))
    assert config.environment.max_context_tokens == 1792
    with pytest.raises(ValueError, match="train.seq_len"):
        _make_config(environment=_message_environment(max_context_tokens=1793))


def test_message_context_plus_response_must_fit_server_context():
    # server context 1655: 1400 + 256 = 1656 exceeds it by one.
    with pytest.raises(ValueError, match="generator.max_model_len"):
        _make_config(
            environment=_message_environment(max_context_tokens=1400),
            generator=_generator(max_model_len=1655),
        )
    config = _make_config(
        environment=_message_environment(max_context_tokens=1400),
        generator=_generator(max_model_len=1656),
    )
    assert config.environment.max_context_tokens == 1400


def test_message_environment_accepts_r3_expert_replay_on_the_sync_schedule():
    # Task 5: the synchronous multi-turn message environment composes with R3
    # — every turn's capture stitches into one continuous routing array.
    config = _make_config(
        environment=_message_environment(),
        algorithm=_algorithm(expert_replay=ExpertReplayConfig(enabled=True)),
        generator=_generator(enable_prefix_caching=True),
    )
    assert config.algorithm.expert_replay.enabled is True
    # The same R3 recipe stays valid on the legacy function environment.
    config = _make_config(
        algorithm=_algorithm(expert_replay=ExpertReplayConfig(enabled=True)),
        generator=_generator(enable_prefix_caching=True),
    )
    assert config.algorithm.expert_replay.enabled is True


def test_rlgym_if_and_actor_environments_accept_r3_expert_replay():
    from titaninfra.rl.config import (
        ActorEnvironmentConfig,
        RLGymEnvironmentConfig,
    )
    from titaninfra.rl.gym import RLGymConfig

    algorithm = _algorithm(expert_replay=ExpertReplayConfig(enabled=True))
    generator = _generator(enable_prefix_caching=True)

    rlgym = _make_config(
        environment=RLGymEnvironmentConfig(
            max_context_tokens=1536, gym=RLGymConfig(size=2), timeout_seconds=30
        ),
        algorithm=algorithm,
        generator=generator,
    )
    assert type(rlgym.environment) is RLGymEnvironmentConfig
    assert rlgym.algorithm.expert_replay.enabled is True

    if_config = _make_config(
        environment=_if_environment(),
        algorithm=algorithm,
        generator=generator,
    )
    assert if_config.algorithm.expert_replay.enabled is True

    actor = _make_config(
        environment=ActorEnvironmentConfig(
            dataset=_DATASET_PATH,
            factory=_MESSAGE_FACTORY_PATH,
            max_context_tokens=1536,
            timeout_seconds=30,
            workers=1,
        ),
        algorithm=algorithm,
        generator=generator,
    )
    assert type(actor.environment) is ActorEnvironmentConfig
    assert actor.algorithm.expert_replay.enabled is True


def test_message_environment_r3_accepts_pipelined_schedule():
    from titaninfra.rl import PipelinedConfig

    config = _make_config(
        environment=_message_environment(),
        algorithm=_algorithm(expert_replay=ExpertReplayConfig(enabled=True)),
        generator=_generator(enable_prefix_caching=True),
        schedule=PipelinedConfig(),
    )
    assert config.algorithm.expert_replay.enabled


def test_pipelined_config_is_a_public_lazy_export():
    # The on-policy pipeline schedule marker is part of the public recipe
    # surface: importable from the package root with lazy loading, listed in
    # __all__ and dir(), and identical to the config-module class.
    import titaninfra.rl as rl_package
    from titaninfra.rl.config import PipelinedConfig

    assert "PipelinedConfig" in rl_package.__all__
    assert "PipelinedConfig" in dir(rl_package)
    assert rl_package.PipelinedConfig is PipelinedConfig


# ---------------------------------------------------------------------------
# PPOConfig (critic-free PPO algorithm union arm)
# ---------------------------------------------------------------------------


def _ppo_algorithm(**overrides):
    from titaninfra.rl import PPOConfig

    kwargs = dict(
        group_size=2,
        num_prompts_per_step=2,
        clip_epsilon=0.2,
        kl_coef=0.0,
        normalize_advantage=True,
        advantage_epsilon=1e-6,
        loss_reduction="token_mean",
    )
    kwargs.update(overrides)
    return PPOConfig(**kwargs)


def test_ppo_config_is_a_public_lazy_export():
    import titaninfra.rl as rl_package
    from titaninfra.rl.config import PPOConfig

    assert "PPOConfig" in rl_package.__all__
    assert "PPOConfig" in dir(rl_package)
    assert rl_package.PPOConfig is PPOConfig


def test_rl_config_accepts_ppo_and_preserves_identity():
    from titaninfra.rl import PPOConfig

    algorithm = _ppo_algorithm(expert_replay=ExpertReplayConfig(enabled=False))

    config = _make_config(algorithm=algorithm)

    assert config.algorithm is algorithm
    assert type(config.algorithm) is PPOConfig
    resolved = config.model_dump()
    assert resolved["algorithm"]["name"] == "ppo"
    assert resolved["algorithm"]["advantage_estimator"] == "batch_mean"
    assert json.loads(json.dumps(resolved["algorithm"])) == resolved["algorithm"]


def test_rl_config_admits_ppo_group_size_one():
    # PPO's batch baseline makes singleton groups trainable; the batch shape
    # contract (global_batch_size == group_size * num_prompts_per_step) is
    # unchanged.
    config = _make_config(
        algorithm=_ppo_algorithm(group_size=1),
        train=_train(global_batch_size=2),
    )
    assert config.algorithm.group_size == 1
    # The GRPO arm keeps its group_size >= 2 floor at the recipe level too.
    with pytest.raises(ValidationError):
        _make_config(algorithm=_algorithm(group_size=1))


def test_algorithm_union_round_trips_both_arms():
    from titaninfra.rl import PPOConfig

    ppo_config = _make_config(algorithm=_ppo_algorithm())
    restored = RLConfig.model_validate(ppo_config.model_dump())
    assert type(restored.algorithm) is PPOConfig
    assert restored.algorithm == ppo_config.algorithm

    grpo_config = _make_config()
    restored_grpo = RLConfig.model_validate(grpo_config.model_dump())
    assert type(restored_grpo.algorithm) is GRPOConfig
    assert restored_grpo.algorithm == grpo_config.algorithm


def test_algorithm_union_discriminates_dict_payloads_by_name():
    from titaninfra.rl import PPOConfig

    ppo_payload = _make_config(algorithm=_ppo_algorithm().model_dump())
    assert type(ppo_payload.algorithm) is PPOConfig

    grpo_payload = _make_config(algorithm=_algorithm().model_dump())
    assert type(grpo_payload.algorithm) is GRPOConfig

    with pytest.raises(ValidationError):
        _make_config(algorithm={**_ppo_algorithm().model_dump(), "name": "dpo"})


# ---------------------------------------------------------------------------
# IFEnvironmentConfig (typed instruction-following gym recipe)
# ---------------------------------------------------------------------------


def _if_environment(**overrides):
    from titaninfra.rl.config import IFEnvironmentConfig
    from titaninfra.rl.gym import IFGymConfig

    kwargs = dict(gym=IFGymConfig(size=2), max_context_tokens=1536, timeout_seconds=30)
    kwargs.update(overrides)
    return IFEnvironmentConfig(**kwargs)


def test_if_environment_config_derives_turns_and_serializes_one_dataset_kwargs_source():
    from titaninfra.rl.gym import IFGymConfig

    single = _if_environment()
    assert single.max_turns == 1
    assert single.dataset == "titaninfra.rl.gym:if_gym_dataset"
    assert single.factory == "titaninfra.rl.gym:make_if_environment"
    assert single.dataset_mode == "fixed_batch"
    assert single.dataset_kwargs == IFGymConfig(size=2).model_dump(mode="json")

    multi = _if_environment(gym=IFGymConfig(source="builtin_multi", size=2))
    assert multi.max_turns == 3
    assert multi.dataset_kwargs["source"] == "builtin_multi"

    external = _if_environment(gym=IFGymConfig(source="multi_if", size=2))
    assert external.max_turns == 3
    assert external.dataset_kwargs["split"] == "train"


def test_if_environment_config_rejects_conflicting_explicit_fields():
    with pytest.raises(ValidationError, match="max_turns"):
        _if_environment(max_turns=3)  # the single-turn source derives 1
    with pytest.raises(ValidationError, match="dataset_kwargs"):
        _if_environment(dataset_kwargs={"source": "ifeval", "split": "train", "size": 2, "seed": 0})
    # Matching explicit values are redundant but consistent, never an error.
    assert _if_environment(max_turns=1).max_turns == 1
    with pytest.raises(ValidationError):
        _if_environment(unknown=True)
    with pytest.raises(ValidationError):
        _if_environment(rollout_fn=_ROLLOUT_FN_PATH)  # message branch: factory only


def test_if_environment_config_round_trips_through_rlconfig_union():
    from titaninfra.rl.config import IFEnvironmentConfig

    config = _make_config(environment=_if_environment())
    assert type(config.environment) is IFEnvironmentConfig
    assert config.environment.gym.size == config.algorithm.num_prompts_per_step

    restored = RLConfig.model_validate(config.model_dump(mode="json"))
    assert type(restored.environment) is IFEnvironmentConfig
    assert restored.environment.gym == config.environment.gym
    assert restored.environment.dataset_kwargs == config.environment.dataset_kwargs
    assert restored == config


def test_if_environment_gym_size_must_equal_prompts_per_step():
    from titaninfra.rl.gym import IFGymConfig

    with pytest.raises(ValueError, match="gym.size"):
        _make_config(environment=_if_environment(gym=IFGymConfig(size=3)))
    config = _make_config(environment=_if_environment(gym=IFGymConfig(size=2)))
    assert config.environment.gym.size == 2


def test_if_environment_config_is_a_public_lazy_export():
    import titaninfra.rl as rl_package
    from titaninfra.rl.config import IFEnvironmentConfig

    assert "IFEnvironmentConfig" in rl_package.__all__
    assert "IFEnvironmentConfig" in dir(rl_package)
    assert rl_package.IFEnvironmentConfig is IFEnvironmentConfig


def test_actor_environment_accepts_if_paths():
    from titaninfra.rl import ActorEnvironmentConfig
    from titaninfra.rl.gym import IFGymConfig

    config = ActorEnvironmentConfig(
        dataset="titaninfra.rl.gym:if_gym_dataset",
        factory="titaninfra.rl.gym:make_if_environment",
        workers=2,
        max_context_tokens=1536,
        max_turns=3,
        dataset_kwargs=IFGymConfig(source="builtin_multi", size=2).model_dump(mode="json"),
    )
    assert config.workers == 2
    assert config.dataset == "titaninfra.rl.gym:if_gym_dataset"


# ---------------------------------------------------------------------------
# IF pinned paths cannot bypass the derived invariants through union fallback
# ---------------------------------------------------------------------------

_IF_DATASET = "titaninfra.rl.gym:if_gym_dataset"
_IF_FACTORY = "titaninfra.rl.gym:make_if_environment"


def _if_multi_payload(**overrides):
    from titaninfra.rl.gym import IFGymConfig

    payload = {
        "dataset": _IF_DATASET,
        "factory": _IF_FACTORY,
        "max_context_tokens": 1536,
        "max_turns": 3,
        "dataset_kwargs": IFGymConfig(source="builtin_multi", size=2).model_dump(mode="json"),
    }
    payload.update(overrides)
    return payload


def test_plain_message_payload_with_if_paths_must_satisfy_the_derived_invariants():
    from titaninfra.rl import MessageEnvironmentConfig

    # A hand-written dict without ``gym`` falls through to the plain message
    # arm; with canonical kwargs, matching max_turns and size == num_prompts
    # the invariants hold and the payload is accepted (not a bypass).
    config = _make_config(environment=_if_multi_payload())
    assert type(config.environment) is MessageEnvironmentConfig
    assert config.environment.max_turns == 3

    # Missing dataset_kwargs entirely: the root cannot construct the gym.
    with pytest.raises(ValueError, match="dataset_kwargs"):
        _make_config(environment=_if_multi_payload(dataset_kwargs={}))
    # Non-canonical kwargs (missing keys): not the unique derived serialization.
    with pytest.raises(ValueError, match="dataset_kwargs"):
        _make_config(environment=_if_multi_payload(dataset_kwargs={"source": "builtin_multi", "size": 2}))
    # Unknown source inside the kwargs: not an IFGymConfig at all.
    with pytest.raises(ValueError, match="dataset_kwargs"):
        _make_config(environment=_if_multi_payload(dataset_kwargs={"source": "gsm8k", "split": "train", "size": 2, "seed": 0}))
    # max_turns conflicting with the gym source.
    with pytest.raises(ValueError, match="max_turns"):
        _make_config(environment=_if_multi_payload(max_turns=2))
    # gym.size != algorithm.num_prompts_per_step (default recipe has 2).
    from titaninfra.rl.gym import IFGymConfig

    with pytest.raises(ValueError, match="gym.size"):
        _make_config(
            environment=_if_multi_payload(
                dataset_kwargs=IFGymConfig(source="builtin_multi", size=3).model_dump(mode="json")
            )
        )


def test_if_environment_payload_without_gym_derives_default_gym_and_fails_at_root():
    # An IF-arm dict without ``gym`` derives the default gym (size 4); with
    # num_prompts_per_step=2 the root rejects it loudly instead of silently
    # training on a default task set.
    with pytest.raises(ValueError, match="gym.size"):
        _make_config(
            environment={
                "dataset": _IF_DATASET,
                "factory": _IF_FACTORY,
                "max_context_tokens": 1536,
            }
        )


def test_actor_payload_with_if_paths_keeps_the_same_invariants():
    from titaninfra.rl import ActorEnvironmentConfig

    config = _make_config(environment=_if_multi_payload(workers=2))
    assert type(config.environment) is ActorEnvironmentConfig
    assert config.environment.max_turns == 3

    with pytest.raises(ValueError, match="max_turns"):
        _make_config(environment=_if_multi_payload(workers=2, max_turns=1))
    with pytest.raises(ValueError, match="dataset_kwargs"):
        _make_config(environment=_if_multi_payload(workers=2, dataset_kwargs={}))


def test_if_factory_path_alone_also_triggers_the_invariants():
    from titaninfra.rl.gym import IFGymConfig

    # dataset is a different trusted path but the factory is the IF factory:
    # the IF invariants still apply (the factory produces IF environments).
    payload = _if_multi_payload(dataset="titaninfra.rl.datasets.arithmetic:ArithmeticDataset.Config")
    config = _make_config(environment=payload)
    assert config.environment.factory == _IF_FACTORY
    with pytest.raises(ValueError, match="max_turns"):
        _make_config(environment={**payload, "max_turns": 1})
    assert IFGymConfig(source="builtin_multi", size=2).max_turns == 3


# ---------------------------------------------------------------------------
# RLGym pinned paths cannot bypass the derived invariants through union fallback
# ---------------------------------------------------------------------------

_RL_GYM_DATASET = "titaninfra.rl.gym:rl_gym_dataset"
_RL_GYM_FACTORY = "titaninfra.rl.gym:make_rl_gym_environment"


def _rl_gym_payload(**overrides):
    from titaninfra.rl.gym import RLGymConfig

    # The explicit non-default kwargs conflict with the default gym the typed
    # arm would derive, so this hand-written dict resolves to the plain
    # message arm — the union-fallback shape the root invariants must cover.
    # Fixed gym paths require explicit fixed_batch on these fallback arms.
    payload = {
        "dataset": _RL_GYM_DATASET,
        "factory": _RL_GYM_FACTORY,
        "dataset_mode": "fixed_batch",
        "max_context_tokens": 1536,
        "dataset_kwargs": RLGymConfig(size=2, seed=7).model_dump(mode="json"),
    }
    payload.update(overrides)
    return payload


def test_plain_message_payload_with_rlgym_paths_must_satisfy_the_derived_invariants():
    from titaninfra.rl import MessageEnvironmentConfig

    # Canonical kwargs with size == num_prompts_per_step satisfy the
    # invariants on the plain message arm (not a bypass): the RLGym default
    # two-turn budget is untouched.
    config = _make_config(environment=_rl_gym_payload())
    assert type(config.environment) is MessageEnvironmentConfig
    assert config.environment.max_turns == 2

    # Missing dataset_kwargs entirely: the root cannot accept a second,
    # non-canonical task configuration.
    with pytest.raises(ValueError, match="dataset_kwargs"):
        _make_config(environment=_rl_gym_payload(dataset_kwargs={}))
    # Non-canonical kwargs (missing keys): not the unique derived serialization.
    with pytest.raises(ValueError, match="dataset_kwargs"):
        _make_config(environment=_rl_gym_payload(dataset_kwargs={"size": 2}))
    # An unknown task key inside the kwargs: not an RLGymConfig at all.
    with pytest.raises(ValueError, match="dataset_kwargs"):
        _make_config(environment=_rl_gym_payload(dataset_kwargs={"size": 2, "gsm8k": {}}))
    # gym.size != algorithm.num_prompts_per_step (default recipe has 2).
    from titaninfra.rl.gym import RLGymConfig

    with pytest.raises(ValueError, match="gym.size"):
        _make_config(
            environment=_rl_gym_payload(
                dataset_kwargs=RLGymConfig(size=3, seed=7).model_dump(mode="json")
            )
        )


def test_rlgym_environment_payload_without_gym_derives_the_default_gym():
    from titaninfra.rl.config import RLGymEnvironmentConfig

    # An RLGym-arm dict without ``gym`` derives the default gym (size 2),
    # which matches the default recipe's num_prompts_per_step.
    config = _make_config(
        environment={
            "dataset": _RL_GYM_DATASET,
            "factory": _RL_GYM_FACTORY,
            "max_context_tokens": 1536,
        }
    )
    assert type(config.environment) is RLGymEnvironmentConfig
    assert config.environment.gym.size == 2
    assert config.environment.dataset_mode == "fixed_batch"

    # With num_prompts_per_step=4 the derived default (size 2) fails loudly
    # at the root instead of silently training on a default task set.
    with pytest.raises(ValueError, match="gym.size"):
        _make_config(
            algorithm=_algorithm(group_size=2, num_prompts_per_step=4),
            train=_train(global_batch_size=8),
            environment={
                "dataset": _RL_GYM_DATASET,
                "factory": _RL_GYM_FACTORY,
                "max_context_tokens": 1536,
            },
        )


def test_actor_payload_with_rlgym_paths_keeps_the_same_invariants():
    from titaninfra.rl import ActorEnvironmentConfig

    config = _make_config(environment=_rl_gym_payload(workers=2))
    assert type(config.environment) is ActorEnvironmentConfig
    assert config.environment.workers == 2
    assert config.environment.max_turns == 2

    with pytest.raises(ValueError, match="dataset_kwargs"):
        _make_config(environment=_rl_gym_payload(workers=2, dataset_kwargs={}))
    from titaninfra.rl.gym import RLGymConfig

    with pytest.raises(ValueError, match="gym.size"):
        _make_config(
            environment=_rl_gym_payload(
                workers=2,
                dataset_kwargs=RLGymConfig(size=3, seed=7).model_dump(mode="json"),
            )
        )


def test_rlgym_factory_path_alone_also_triggers_the_invariants():
    from titaninfra.rl.gym import RLGymConfig

    # dataset is a different trusted path but the factory is the RLGym
    # factory: the RLGym invariants still apply (the factory produces the
    # gym message environments).
    payload = _rl_gym_payload(dataset="titaninfra.rl.datasets.arithmetic:ArithmeticDataset.Config")
    config = _make_config(environment=payload)
    assert config.environment.factory == _RL_GYM_FACTORY
    with pytest.raises(ValueError, match="gym.size"):
        _make_config(
            environment={
                **payload,
                "dataset_kwargs": RLGymConfig(size=3, seed=7).model_dump(mode="json"),
            }
        )
    assert RLGymConfig(size=2).size == 2


def test_legacy_rlgym_paths_normalize_before_the_root_invariants_fire():
    from titaninfra.rl.gym import RLGymConfig

    # Legacy trusted paths normalize to the canonical gym home first; the
    # root invariants then fire exactly as for the canonical paths.
    config = _make_config(
        environment=_rl_gym_payload(
            dataset="titaninfra.rl.rl_gym:rl_gym_dataset",
            factory="titaninfra.rl.rl_gym:make_environment",
        )
    )
    assert config.environment.dataset == _RL_GYM_DATASET
    assert config.environment.factory == _RL_GYM_FACTORY
    with pytest.raises(ValueError, match="gym.size"):
        _make_config(
            environment=_rl_gym_payload(
                dataset="titaninfra.rl.rl_gym:rl_gym_dataset",
                factory="titaninfra.rl.rl_gym:make_environment",
                dataset_kwargs=RLGymConfig(size=3, seed=7).model_dump(mode="json"),
            )
        )


def test_rlgym_payload_with_conflicting_gym_and_dataset_kwargs_never_validates():
    # A hand-written dict carrying both ``gym`` and a conflicting
    # ``dataset_kwargs`` is rejected by the typed arm's derivation, and the
    # ``gym`` key is extra-forbidden on every other arm: no union fallback
    # can silently select a second task configuration.
    from titaninfra.rl.gym import RLGymConfig

    with pytest.raises(ValidationError, match="dataset_kwargs"):
        _make_config(
            environment=_rl_gym_payload(
                gym=RLGymConfig(size=2, seed=7).model_dump(mode="json"),
                dataset_kwargs=RLGymConfig(size=2, seed=8).model_dump(mode="json"),
            )
        )


# ---------------------------------------------------------------------------
# CriticConfig (typed actor-critic arm: GAE + shared value head, Task 1)
# ---------------------------------------------------------------------------


def _critic(**overrides):
    from titaninfra.rl import CriticConfig

    kwargs = dict(gae_gamma=0.99, gae_lambda=0.95, value_coef=0.5)
    kwargs.update(overrides)
    return CriticConfig(**kwargs)


def _gae_ppo_algorithm(**overrides):
    kwargs = dict(advantage_estimator="gae", critic=_critic())
    kwargs.update(overrides)
    return _ppo_algorithm(**kwargs)


def test_critic_config_is_a_public_lazy_export():
    import titaninfra.rl as rl_package
    from titaninfra.rl.config import CriticConfig

    assert "CriticConfig" in rl_package.__all__
    assert "CriticConfig" in dir(rl_package)
    assert rl_package.CriticConfig is CriticConfig


def test_critic_config_defaults_and_dump_round_trip():
    critic = _critic()

    assert critic.gae_gamma == 0.99
    assert critic.gae_lambda == 0.95
    assert critic.value_coef == 0.5
    assert critic.value_clip_eps is None
    assert critic.value_loss_reduction == "token_mean"
    assert critic.value_head_init == "zeros"
    assert critic.lr_multiplier is None
    dumped = critic.model_dump()
    assert dumped == {
        "gae_gamma": 0.99,
        "gae_lambda": 0.95,
        "value_coef": 0.5,
        "value_clip_eps": None,
        "value_loss_reduction": "token_mean",
        "value_head_init": "zeros",
        "lr_multiplier": None,
    }
    assert json.loads(json.dumps(dumped)) == dumped

    from titaninfra.rl import CriticConfig

    assert CriticConfig.model_validate(dumped) == critic
    configured = _critic(value_clip_eps=0.2, lr_multiplier=0.1)
    assert configured.value_clip_eps == 0.2
    assert configured.lr_multiplier == 0.1


def test_critic_config_gamma_lambda_are_finite_unit_interval_numbers():
    # Both endpoints stay admissible (gamma=0 bandit, lambda=0 TD(0),
    # lambda=1 Monte Carlo are real estimator choices).
    assert _critic(gae_gamma=0).gae_gamma == 0.0
    assert _critic(gae_gamma=1).gae_gamma == 1.0
    assert _critic(gae_lambda=0).gae_lambda == 0.0
    assert _critic(gae_lambda=1).gae_lambda == 1.0
    for field in ("gae_gamma", "gae_lambda"):
        for bad in (-0.1, 1.1, float("nan"), float("inf"), float("-inf"), True, False, "0.5", None):
            with pytest.raises(ValidationError):
                _critic(**{field: bad})


def test_critic_config_value_coef_is_a_finite_positive_number():
    for bad in (0, 0.0, -0.5, float("nan"), float("inf"), True, "0.5", None):
        with pytest.raises(ValidationError):
            _critic(value_coef=bad)


def test_critic_config_optional_knobs_are_none_or_finite_positive():
    for field in ("value_clip_eps", "lr_multiplier"):
        for bad in (0, 0.0, -0.1, float("nan"), float("inf"), True, "0.1"):
            with pytest.raises(ValidationError):
                _critic(**{field: bad})


def test_critic_config_pins_value_loss_reduction_and_head_init():
    for bad in ("sequence_mean", "batch_mean", "token_sum", "", None):
        with pytest.raises(ValidationError):
            _critic(value_loss_reduction=bad)
    for bad in ("xavier", "normal", "uniform", "", None):
        with pytest.raises(ValidationError):
            _critic(value_head_init=bad)


def test_critic_config_is_frozen_and_forbids_extras():
    from titaninfra.rl import CriticConfig

    with pytest.raises(ValidationError):
        _critic(unknown=True)
    # No pipeline/R3-style switches hide on the critic arm.
    with pytest.raises(ValidationError):
        _critic(expert_replay={"enabled": True})
    critic = _critic()
    with pytest.raises(ValidationError):
        critic.value_coef = 1.0
    assert CriticConfig(
        gae_gamma=0.99, gae_lambda=0.95, value_coef=0.5
    ) == critic


def test_ppo_gae_estimator_requires_an_explicit_critic():
    with pytest.raises(ValidationError, match="critic"):
        _ppo_algorithm(advantage_estimator="gae")
    algorithm = _gae_ppo_algorithm()
    assert algorithm.advantage_estimator == "gae"
    assert algorithm.critic is not None


def test_ppo_critic_requires_the_gae_estimator():
    # The reverse pairing is equally loud: a critic never rides the default
    # batch_mean arm silently.
    with pytest.raises(ValidationError, match="gae"):
        _ppo_algorithm(critic=_critic())
    with pytest.raises(ValidationError, match="gae"):
        _ppo_algorithm(advantage_estimator="batch_mean", critic=_critic())


def test_ppo_default_arm_stays_critic_free_batch_mean():
    algorithm = _ppo_algorithm()

    assert algorithm.advantage_estimator == "batch_mean"
    assert algorithm.critic is None
    # Legacy dumps carry the new key as None and round-trip unchanged.
    dumped = algorithm.model_dump()
    assert dumped["critic"] is None
    assert dumped["advantage_estimator"] == "batch_mean"
    from titaninfra.rl import PPOConfig

    assert PPOConfig.model_validate(dumped) == algorithm


def test_grpo_arm_carries_no_critic_fields():
    with pytest.raises(ValidationError):
        _algorithm(critic=_critic())
    with pytest.raises(ValidationError):
        _algorithm(advantage_estimator="gae")


def test_rl_config_admits_a_sync_critic_recipe_and_preserves_identity():
    from titaninfra.rl import PPOConfig

    algorithm = _gae_ppo_algorithm(expert_replay=ExpertReplayConfig(enabled=False))
    config = _make_config(algorithm=algorithm)

    assert config.algorithm is algorithm
    assert type(config.algorithm) is PPOConfig
    assert config.algorithm.critic is algorithm.critic
    resolved = config.model_dump()
    assert resolved["algorithm"]["advantage_estimator"] == "gae"
    assert resolved["algorithm"]["critic"]["gae_gamma"] == 0.99
    assert json.loads(json.dumps(resolved["algorithm"])) == resolved["algorithm"]

    restored = RLConfig.model_validate(config.model_dump(mode="json"))
    assert type(restored.algorithm) is PPOConfig
    assert restored.algorithm == algorithm

    # The bounded multi-turn message environment is the actor-critic target
    # and stays admissible at the root.
    message_config = _make_config(
        algorithm=_gae_ppo_algorithm(),
        environment=_message_environment(),
    )
    assert message_config.algorithm.critic is not None


def test_critic_rejects_the_pipelined_schedule():
    from titaninfra.rl import PipelinedConfig

    with pytest.raises(ValueError, match="critic.*pipelined|pipelined.*critic"):
        _make_config(
            algorithm=_gae_ppo_algorithm(),
            schedule=PipelinedConfig(),
        )
    # Age 1 with the off-policy declaration still fails on the critic gate,
    # not on the declaration check.
    with pytest.raises(ValueError, match="critic.*pipelined|pipelined.*critic"):
        _make_config(
            algorithm=_gae_ppo_algorithm(off_policy_correction="ppo_clip"),
            schedule=PipelinedConfig(max_policy_age=1, overlap="train"),
        )


def test_critic_accepts_r3_expert_replay_on_the_sync_schedule():
    from titaninfra.rl import ExpertReplayConfig

    # Task 5: the combined engine proves the value pre-pass consumes the
    # identical replay input/state as training, so the root gate opens.
    config = _make_config(
        algorithm=_gae_ppo_algorithm(expert_replay=ExpertReplayConfig(enabled=True)),
        generator=_generator(enable_prefix_caching=True),
    )
    assert config.algorithm.expert_replay.enabled is True
    assert config.algorithm.critic is not None
    # The critic-free PPO arm keeps its existing R3 admissibility... on the
    # function environment with prefix caching, exactly as before.
    config = _make_config(
        algorithm=_ppo_algorithm(expert_replay=ExpertReplayConfig(enabled=True)),
        generator=_generator(enable_prefix_caching=True),
    )
    assert config.algorithm.expert_replay.enabled is True


def test_critic_r3_keeps_the_pipelined_and_parallelism_rejections():
    from titaninfra.rl import ExpertReplayConfig, PipelinedConfig

    replay = ExpertReplayConfig(enabled=True)
    with pytest.raises(ValueError, match="actor-critic PPO.*pipelined"):
        _make_config(
            algorithm=_gae_ppo_algorithm(expert_replay=replay, off_policy_correction="ppo_clip"),
            generator=_generator(enable_prefix_caching=True),
            schedule=PipelinedConfig(max_policy_age=1, overlap="train"),
        )
    with pytest.raises(ValueError, match="pp=1"):
        _make_config(
            algorithm=_gae_ppo_algorithm(expert_replay=replay),
            generator=_generator(enable_prefix_caching=True),
            model=_model().model_copy(update={"pp": 2}),
        )
    with pytest.raises(ValueError, match="cp=1"):
        _make_config(
            algorithm=_gae_ppo_algorithm(expert_replay=replay),
            generator=_generator(enable_prefix_caching=True),
            model=_model().model_copy(update={"cp": 2}),
        )
    with pytest.raises(ValueError, match="tp=1|tensor parallel"):
        _make_config(
            algorithm=_gae_ppo_algorithm(expert_replay=replay),
            generator=_generator(enable_prefix_caching=True),
            model=_model().model_copy(update={"tp": 2}),
        )


def test_critic_rejects_pipeline_and_context_parallelism():
    with pytest.raises(ValueError, match="pp=1"):
        _make_config(
            algorithm=_gae_ppo_algorithm(),
            model=_model().model_copy(update={"pp": 2}),
        )
    with pytest.raises(ValueError, match="cp=1"):
        _make_config(
            algorithm=_gae_ppo_algorithm(),
            model=_model().model_copy(update={"cp": 2}),
        )
    # The critic-free default arm is untouched by the new gates.
    config = _make_config(algorithm=_ppo_algorithm())
    assert config.algorithm.critic is None


def test_critic_rejects_mtp_model_configs():
    # MTP layers are a resolved-model-spec property invisible to today's
    # ModelConfig; a config object carrying one anyway (subclass, future
    # field, forged attribute) must fail at the root, not mid-training.
    model = _model()
    object.__setattr__(model, "mtp_layers", [object()])
    with pytest.raises(ValueError, match="MTP"):
        _make_config(algorithm=_gae_ppo_algorithm(), model=model)


def test_critic_rejects_tensor_parallelism_with_the_critic_gate():
    # TP>1 would replicate the value head on every TP rank behind the
    # hidden-state gather and the gather backward would sum the redundant
    # value gradients into a TP-fold amplification. The critic-specific gate
    # must fire (not just the generic P2 tp gate), so the message names the
    # critic arm.
    with pytest.raises(ValueError, match=r"critic\) requires model\.tp=1"):
        _make_config(
            algorithm=_gae_ppo_algorithm(),
            model=_model().model_copy(update={"tp": 2}),
        )
    # The critic-free arms keep the generic gate and its message.
    with pytest.raises(ValueError, match="P2 requires model.tp=1"):
        _make_config(
            algorithm=_ppo_algorithm(),
            model=_model().model_copy(update={"tp": 2}),
        )


@pytest.mark.parametrize('workers', [None, 2])
@pytest.mark.parametrize('mode', [None, 'stream'])
def test_rlgym_fallback_paths_reject_implicit_or_explicit_stream(workers, mode):
    payload = _rl_gym_payload()
    if workers is not None:
        payload['workers'] = workers
    if mode is None:
        payload.pop('dataset_mode')
    else:
        payload['dataset_mode'] = mode
    with pytest.raises(ValueError, match='fixed_batch'):
        _make_config(environment=payload)
