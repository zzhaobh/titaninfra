"""Public recipe models and validation for RL training.

RLConfig binds rollout batches without changing the caller's training options.
Nested models must serialize, reject unknown fields and enforce sampling,
grouping and scheduling constraints before starting a runtime.
"""

import hashlib
import json
from typing import get_args

import pytest
from pydantic import ValidationError

from tests.rl.public_config_fixtures import (
    _DATASET_PATH,
    _MESSAGE_FACTORY_PATH,
    _ROLLOUT_FN_PATH,
    _algorithm,
    _critic,
    _environment,
    _gae_ppo_algorithm,
    _generator,
    _make_config,
    _message_environment,
    _model,
    _ppo_algorithm,
    _resources,
    _rollout,
    _train,
)
from titaninfra.config import (
    ActorEnvironmentConfig,
    AsyncConfig,
    ColocatedGPUConfig,
    CriticConfig,
    DisjointGPUConfig,
    EvaluationConfig,
    ExpertReplayConfig,
    FunctionEnvConfig,
    GRPOConfig,
    IFEnvironmentConfig,
    IFGymConfig,
    LoggingConfig,
    MessageEnvironmentConfig,
    ModelConfig,
    PipelinedConfig,
    PPOConfig,
    RendererConfig,
    RLConfig,
    RLDiagnosticsConfig,
    RLGeneratorConfig,
    RLGymConfig,
    RLGymEnvironmentConfig,
    RolloutTestConfig,
    ScheduleMode,
    StabilityConfig,
    SyncConfig,
    TrainConfig,
    VLLMConfig,
    VLLMWeightConfig,
)


@pytest.mark.parametrize("width", [16, 128])
def test_rl_rejects_explicit_grain_window_on_direct_rollout_input(width):
    data = _make_config().model_dump()
    assert "grain_planner_window" not in data["train"]
    assert "data_loading" not in data["train"]
    assert RLConfig.model_validate(data).train.receives_rollouts
    data["train"]["grain_planner_window"] = width
    with pytest.raises(ValidationError, match="grain_planner_window"):
        RLConfig.model_validate(data)


@pytest.mark.parametrize("field,value", [("use_torchtitan_npu", True), ("torchtitan_overrides", ["pkg.apply"])])
def test_rl_rejects_trainer_only_runtime_options(field, value):
    train = _train().model_dump(exclude_unset=True) | {field: value}
    message = rf"train\.{field}"
    with pytest.raises(ValidationError, match=message):
        _make_config(train=train)
    recipe = _make_config(train=_train(use_torchtitan_npu=False, torchtitan_overrides=[]))
    defaults = recipe.model_dump(mode="json")
    assert RLConfig.model_validate(defaults).model_dump(mode="json") == defaults
    with pytest.raises(ValidationError, match=message):
        recipe.model_copy(update={"train": {field: value}})
    assert recipe.model_dump(mode="json") == defaults
    defaults["train"][field] = value
    with pytest.raises(ValidationError, match=message):
        RLConfig.from_manifest(defaults)


def test_rl_rejects_ordinary_embedding_noise_before_worker_start():
    train = _train(neftune_noise_alpha=5)
    assert train.neftune_noise_alpha == 5
    with pytest.raises(ValidationError, match="train.neftune_noise_alpha=None"):
        _make_config(train=train)
    recipe = _make_config()
    with pytest.raises(ValidationError, match="NEFTune"):
        recipe.model_copy(update={"train": {"neftune_noise_alpha": 5}})
    assert recipe.train.neftune_noise_alpha is None


@pytest.mark.parametrize("workers", [0, 2])
def test_rl_rejects_removed_worker_request_in_recipes_and_edits(workers):
    config = _make_config()
    wire = config.model_dump(mode="json")
    wire["train"]["num_workers"] = workers
    with pytest.raises(ValidationError, match=r"Remove train\.num_workers"):
        RLConfig.model_validate(wire)
    with pytest.raises(ValidationError, match=r"Remove train\.num_workers"):
        config.model_copy(update={"train": {"num_workers": workers}})
    assert "num_workers" not in config.train.model_dump()


@pytest.mark.parametrize("backend", [None, "in_memory"])
def test_rl_uses_no_loader_workers_in_recipes_and_historical_exports(backend):
    config = _make_config()
    old = config.model_dump(mode="json")
    assert not {"data_loading", "data_backend", "num_workers"}.intersection(old["train"])
    old["train"].update(num_workers=1, persistent_workers=False, pin_memory=True)
    if backend is not None:
        old["train"]["data_backend"] = backend
    with pytest.raises(ValidationError, match="persistent_workers"):
        RLConfig.model_validate(old)
    restored = RLConfig.from_manifest(old)
    assert restored.train.model_dump() == config.train.model_dump()
    assert restored.train.receives_rollouts and not restored.train.uses_grain
    assert old["train"]["num_workers"] == 1


def test_diagnostics_ulp_controls_are_typed_and_default_compatible():
    defaults = RLDiagnosticsConfig()
    assert defaults.weight_ulp_sample_size == 1024
    assert defaults.logprob_ulp is False
    assert defaults.record_gae_evidence is False

    enabled = RLDiagnosticsConfig(weight_ulp_sample_size=128, logprob_ulp=True)
    assert enabled.weight_ulp_sample_size == 128
    assert enabled.logprob_ulp is True
    assert _make_config().train.logging.rl == defaults

    gae = RLDiagnosticsConfig(record_gae_evidence=True)
    assert gae.record_gae_evidence is True
    assert gae.record_rollouts is False

    for value in (0, -1, True, 1.5, "1024"):
        with pytest.raises(ValidationError):
            RLDiagnosticsConfig(weight_ulp_sample_size=value)
    with pytest.raises(ValidationError):
        RLDiagnosticsConfig(logprob_ulp=1)
    with pytest.raises(ValidationError):
        RLDiagnosticsConfig(record_gae_evidence=1)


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


@pytest.mark.parametrize("switch,count", [(False, 4), (True, 1), (True, 8)])
def test_rl_uses_only_algorithm_loss_chunks(switch, count):
    config = _make_config(algorithm=_algorithm(num_loss_chunks=8))
    assert RLConfig.model_validate_json(config.model_dump_json()).algorithm.num_loss_chunks == 8
    changes = {"chunked_loss": switch, "loss_num_chunks": count}
    message = r"train\.chunked_loss.*algorithm\.num_loss_chunks"
    with pytest.raises(ValidationError, match=message):
        _make_config(train=_train().model_dump(exclude_unset=True) | changes, algorithm=config.algorithm)
    with pytest.raises(ValidationError, match=message):
        config.model_copy(update={"train": changes})

    archived = config.model_dump(mode="json")
    archived["train"].update(changes)
    original = json.dumps(archived)
    with pytest.raises(ValidationError, match=message):
        RLConfig.model_validate_json(original)
    restored = RLConfig.from_manifest(archived)
    assert restored.train.chunked_loss is False and restored.train.loss_num_chunks == 1
    assert restored.algorithm.num_loss_chunks == 8
    assert json.dumps(archived) == original


def test_rl_config_reuses_the_model_and_binds_a_separate_rollout_train_config():
    model = _model()
    train = _train()

    config = _make_config(model=model, train=train)

    assert config.model is model
    assert config.train is not train
    assert type(config.model) is ModelConfig
    assert isinstance(config.train, TrainConfig)
    assert config.train.receives_rollouts and not config.train.uses_grain
    assert train.uses_grain and not train.receives_rollouts
    assert "num_workers" not in TrainConfig.model_fields
    assert train.model_fields_set == config.train.model_fields_set
    assert "data_loading" not in config.model_dump()["train"]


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
        config.train.logging.rl,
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
    ):
        assert key in resolved
    assert "diagnostics" not in resolved and "diagnostics" not in resolved["train"]
    assert "logging" in resolved["train"]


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


@pytest.mark.parametrize("replay", [{}, {"enabled": True, "top_k": 6}, {"top_k": 4}])
def test_kimi_policy_width_four_cannot_replay_six_routes(replay):
    model = _model().model_copy(update={"moe_top_k": 4})
    with pytest.raises(ValidationError, match=r"model\.moe_top_k=4.*model\.moe_top_k=6.*expert_replay\.top_k"):
        _make_config(model=model, algorithm=_algorithm(expert_replay=replay))


def test_kimi_replay_pin_survives_json_and_cannot_be_invalidated_by_an_edit():
    partial = ExpertReplayConfig(top_k=6, record_artifacts=True)
    assert json.loads(partial.model_dump_json()) == {"top_k": 6, "record_artifacts": True}
    recipe = _make_config(
        model=_model().model_copy(update={"moe_top_k": 6}),
        algorithm=GRPOConfig.model_validate_json(_algorithm(expert_replay=partial).model_dump_json()),
    )
    restored = RLConfig.model_validate_json(recipe.model_dump_json())
    spec = restored.algorithm.expert_replay
    assert (spec.num_hidden_layers, spec.num_route_layers, spec.top_k, spec.num_experts) == (27, 27, 6, 64)
    assert spec.enabled and spec.record_artifacts and restored.generator.enable_prefix_caching
    with pytest.raises(ValidationError, match="model.moe_top_k=4"):
        restored.model_copy(update={"model": {"moe_top_k": 4}})
    assert restored.model.moe_top_k == 6


def test_kimi_deepep_checks_the_resolved_switch_and_rejects_an_explicit_opt_out():
    model = _model().model_copy(update={"ep": 2, "ep_backend": "deepep"})
    recipe = _make_config(model=model)
    assert recipe.algorithm.expert_replay.enabled and recipe.generator.enable_prefix_caching
    with pytest.raises(ValidationError, match="DeepEP requires GRPO with ordered expert replay"):
        _make_config(model=model, algorithm=_algorithm(expert_replay={"enabled": False}))


@pytest.mark.parametrize("name,experts", [("kimi_k2_7/Kimi-VL-A3B", 64), ("qwen3/30B-A3B", 128)])
def test_disabled_replay_cannot_hide_invalid_policy_ep(name, experts):
    model = _model().model_copy(update={"name": name, "ep": 3})
    with pytest.raises(ValidationError, match=rf"model.ep=3.*{experts} experts"):
        _make_config(
            model=model,
            algorithm=_algorithm(expert_replay={"enabled": False, "num_experts": 63}),
            resources=_resources(trainer_gpus=3),
        )


@pytest.mark.parametrize("name", ["kimi_vl/A3B", "inkling2_loop/debugmodel", "qwen3_5/122B-A10B"])
def test_known_moe_dimensions_do_not_qualify_a_replay_worker(name):
    model = _model().model_copy(update={"name": name})
    with pytest.raises(ValueError, match="No verified R3 topology"):
        ExpertReplayConfig().resolve_policy(model)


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
    config = _make_config()
    assert config.renderer == RendererConfig(family="kimi_vl")
    assert config.model_dump()["renderer"] == {"family": "kimi_vl"}
    with pytest.raises(ValidationError):
        RendererConfig(family="unknown")
    with pytest.raises(ValidationError):
        RendererConfig(unknown=True)


def test_rollout_test_config_is_optional_and_validated():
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
# GPU placement device_ids (explicit GPU selection for the runtime)
# ---------------------------------------------------------------------------


def test_resources_device_ids_default_to_none_for_automatic_selection():
    resources = _resources()

    assert resources.device_ids is None


def test_resources_device_ids_accept_numeric_strings_in_order():
    resources = _resources(device_ids=("3", "1", "2"))

    assert resources.device_ids == ("3", "1", "2")


@pytest.mark.parametrize(
    "ids",
    [
        (),
        ("1", "1", "2"),
        ("1", "2", "a"),
        ("1", "2", 3),
        "123",
        ("1", "2", True),
        ("1", "2", "[3]"),
        ("1", "2"),
        ("1", "2", "3", "4"),
    ],
)
def test_resources_device_ids_reject_invalid_entries_and_counts(ids):
    with pytest.raises(ValidationError, match="device_ids"):
        _resources(device_ids=ids)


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
# GPU placement startup/shutdown budgets (bounded runtime provisioning)
# ---------------------------------------------------------------------------


def test_resources_startup_and_shutdown_timeouts_default_and_round_trip():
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
        _make_config(train=_train().model_dump(exclude_unset=True) | {"async_checkpoint": "async"})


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
# RLDiagnosticsConfig (optional probes and artifacts)
# ---------------------------------------------------------------------------


def test_diagnostics_config_defaults_and_contract():
    diagnostics = RLDiagnosticsConfig()

    assert diagnostics.record_rollouts is False
    assert RLDiagnosticsConfig(record_rollouts=True).record_rollouts is True
    assert diagnostics.model_dump() == {
        "block_metrics": False,
        "record_rollouts": False,
        "rollout_parquet": False,
        "rollout_parquet_prompt_mode": "full",
        "rollout_parquet_queue_size": 8,
        "weight_ulp_sample_size": 1024,
        "logprob_ulp": False,
        "record_gae_evidence": False,
        "parity": {
            "mode": "off",
            "max_ulp": 2**30,
            "max_mean_abs_diff": 0.05,
            "abs_tolerance": 0.1,
            "max_exceed_fraction": 0.1,
        },
    }
    # lax coercion would silently turn 1 into True; the switch is strict.
    with pytest.raises(ValidationError):
        RLDiagnosticsConfig(record_rollouts=1)
    with pytest.raises(ValidationError):
        RLDiagnosticsConfig(unknown=True)
    with pytest.raises(ValidationError):
        diagnostics.record_rollouts = True  # frozen


# ---------------------------------------------------------------------------
# EvaluationConfig (periodic fixed-sample evaluation under the frozen policy)
# ---------------------------------------------------------------------------

_EVAL_DATASET_PATH = _DATASET_PATH


def test_evaluation_config_defaults_and_serializable_dump():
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
    with pytest.raises(ValidationError):
        EvaluationConfig()  # dataset is required
    with pytest.raises(ValidationError):
        EvaluationConfig(dataset="")
    with pytest.raises(ValidationError):
        EvaluationConfig(dataset="no-colon-here")
    with pytest.raises(ValidationError):
        EvaluationConfig(dataset=":Config")
    with pytest.raises(ValidationError):
        EvaluationConfig(dataset="titaninfra.config:")
    with pytest.raises(ValidationError):
        EvaluationConfig(dataset="titaninfra.config:Bad Attr")
    evaluation = EvaluationConfig(dataset="titaninfra.config:ArithmeticDatasetConfig")
    assert evaluation.dataset == _EVAL_DATASET_PATH


def test_evaluation_config_numeric_fields_are_strict_and_bounded():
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
    # Legacy recipes construct without either new field and resolve to the
    # always-on contract: metrics and sample identity recorded, raw rollout
    # JSONL off.
    config = _make_config()

    assert config.evaluation is None
    assert config.train.logging.rl == RLDiagnosticsConfig()
    assert config.train.logging.rl.record_rollouts is False
    resolved = config.model_dump()
    assert resolved["evaluation"] is None
    assert "diagnostics" not in resolved and "diagnostics" not in resolved["train"]
    assert "rl" not in resolved["train"]["logging"]
    assert RLConfig.model_validate(resolved).train.logging.rl == RLDiagnosticsConfig()

    explicit = _make_config(train=_train(logging=LoggingConfig(rl=RLDiagnosticsConfig())))
    assert explicit.model_dump()["train"]["logging"]["rl"] == config.train.logging.rl.model_dump()
    assert RLConfig.model_validate_json(explicit.model_dump_json()).model_dump() == explicit.model_dump()


@pytest.mark.parametrize(
    "patch",
    [
        {"diagnostics": {"record_rollouts": True}},
        {"train": {"diagnostics": {"resources": {"enabled": True}}}},
        {"train": {"logging": {"diagnostics": {"record_rollouts": True}}}},
        {"train": {"logging": {"rl": {"resources": {"enabled": True}}}}},
    ],
)
def test_rl_rejects_legacy_and_misplaced_diagnostics_inputs(patch):
    config = _make_config()
    original = config.model_dump_json()
    with pytest.raises(ValidationError, match="diagnostics|record_rollouts|resources"):
        config.model_copy(update=patch)
    assert config.model_dump_json() == original


@pytest.mark.parametrize("name, value", [("enable_profiling", True), ("profile_freq", 100.0),
                                       ("profile_with_stack", 0), ("sv_entropy_interval", 99)])
def test_legacy_rl_rejects_active_or_mistyped_ordinary_controls(name, value):
    fields = _make_config().model_dump(mode="json")
    fields["diagnostics"] = {name: value}
    with pytest.raises(ValueError, match=name):
        RLConfig.from_manifest(fields)


def test_signed_rl_diagnostics_can_only_be_read_from_a_historical_manifest():
    fields = _make_config().model_dump(mode="json")
    fields["diagnostics"] = {
        "enable_profiling": False,
        "profile_freq": 100,
        "sv_entropy_interval": 100,
        "record_rollouts": True,
        "logprob_ulp": True,
        "weight_ulp_sample_size": 64,
        "block_metrics": True,
        "resources": {"enabled": True, "vllm_scrape": True},
    }
    # RunOutput hashes the original payload before adding its sha256 field.
    original = json.dumps(fields, sort_keys=True).encode()
    checksum = hashlib.sha256(original).hexdigest()
    with pytest.raises(ValidationError, match="diagnostics"):
        RLConfig.model_validate(fields)
    restored = RLConfig.from_manifest(fields)
    assert hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest() == checksum
    logging = restored.train.logging
    assert logging.rl == RLDiagnosticsConfig(
        record_rollouts=True, logprob_ulp=True, weight_ulp_sample_size=64, block_metrics=True,
    )
    assert logging.diagnostics.resources.enabled and logging.diagnostics.resources.vllm_scrape
    migrated = restored.model_dump(mode="json")
    assert "diagnostics" not in migrated and "resources" not in migrated["train"]["logging"]["rl"]
    assert RLConfig.model_validate(migrated).model_dump(mode="json") == migrated
    assert RLConfig.from_manifest(migrated).model_dump(mode="json") == migrated
    fields["train"]["logging"]["rl"] = {"record_rollouts": False}
    with pytest.raises(ValueError, match="duplicate archived RL diagnostics"):
        RLConfig.from_manifest(fields)


def test_rl_config_resolved_dump_contains_evaluation_concrete_values():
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
    # Default recipe has num_prompts_per_step=2: the default sample_count=16
    # already satisfies the freeze_step batch contract.
    config = _make_config(evaluation=EvaluationConfig(dataset=_EVAL_DATASET_PATH))
    assert config.evaluation.sample_count == 16
    with pytest.raises(ValidationError, match="divisible"):
        _make_config(evaluation=EvaluationConfig(dataset=_EVAL_DATASET_PATH, sample_count=3))
    # The preflight rollout test keeps its own independent divisibility
    # contract; both can be configured at once.
    config = _make_config(
        rollout_test=RolloutTestConfig(sample_count=8),
        evaluation=EvaluationConfig(dataset=_EVAL_DATASET_PATH, sample_count=16),
    )
    assert config.rollout_test.sample_count == 8
    assert config.evaluation.sample_count == 16


# ---------------------------------------------------------------------------
# GPU placement max_concurrent_rollout_groups (bounded group fan-out)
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


@pytest.mark.parametrize("schedule", [SyncConfig(), PipelinedConfig(max_policy_age=0, overlap="dcp_save")])
@pytest.mark.parametrize(
    ("resources", "phase", "budgets"),
    [
        (_resources(), ScheduleMode.STATIC_DISJOINT, [0.85]),
        (ColocatedGPUConfig(gpus=2), ScheduleMode.COLOCATED_SLEEP, [0.4, 0.4]),
        (
            ColocatedGPUConfig(
                gpus=4, trainer_gpus=2, shared_gpu_memory_utilization=0.35, dedicated_gpu_memory_utilization=0.8
            ),
            ScheduleMode.COLOCATED_SLEEP,
            [0.35, 0.35, 0.8, 0.8],
        ),
    ],
)
def test_placement_drives_physical_schedule_and_all_generator_replicas(schedule, resources, phase, budgets):
    config = _make_config(resources=resources, schedule=schedule)
    resolved = config.model_dump(mode="json")
    assert json.loads(json.dumps(resolved)) == resolved
    assert resolved["resources"]["placement"] == resources.placement
    resource_type = ColocatedGPUConfig if phase is ScheduleMode.COLOCATED_SLEEP else DisjointGPUConfig
    for recipe in (config, RLConfig.model_validate_json(config.model_dump_json())):
        assert type(recipe.generator) is RLGeneratorConfig
        assert type(recipe.resources) is resource_type
        assert recipe.schedule == schedule
        assert recipe.physical_schedule is phase
        assert recipe.resources.generator_gpus == len(budgets)
        for i, budget in enumerate(budgets):
            engine = recipe.generator_for_replica(i)
            assert type(engine) is VLLMConfig
            assert engine.base_url == recipe.generator.base_url
            assert engine.enable_sleep_mode is (phase is ScheduleMode.COLOCATED_SLEEP)
            assert engine.sleep_level == 1
            assert engine.gpu_memory_utilization == budget


@pytest.mark.parametrize("mode", ["static_disjoint", "colocated_sleep", "pipelined", "async"])
def test_sync_config_has_no_public_phase_selector(mode):
    assert "mode" not in SyncConfig().model_dump(mode="json")
    with pytest.raises(ValidationError, match="mode"):
        SyncConfig(mode=mode)


@pytest.mark.parametrize(
    "override",
    [
        {"gpu_memory_utilization": 0.4},
        {"enable_sleep_mode": True},
        {"sleep_level": 1},
        {"sleep_preserve_parameter_names": ["visual.*"]},
        {"sleep_mode_offload_cudagraph": False},
    ],
)
def test_rl_generator_rejects_placement_controls_on_construction_edit_and_reload(override):
    config = _make_config()
    field = next(iter(override))
    with pytest.raises(ValidationError, match=field):
        _generator(**override)
    with pytest.raises(ValidationError, match=field):
        config.model_copy(update={"generator": override})
    data = config.model_dump()
    assert field not in data["generator"]
    data["generator"].update(override)
    with pytest.raises(ValidationError, match=field):
        RLConfig.model_validate(data)


@pytest.mark.parametrize("schedule", [PipelinedConfig(max_policy_age=1, overlap="train"), AsyncConfig()])
@pytest.mark.parametrize("shared", [ColocatedGPUConfig(gpus=2), ColocatedGPUConfig(gpus=4, trainer_gpus=2)])
def test_training_overlap_requires_disjoint_cards_on_construction_edit_and_reload(schedule, shared):
    algorithm = _algorithm(off_policy_correction="ppo_clip") if isinstance(schedule, PipelinedConfig) else _algorithm()
    disjoint = _make_config(schedule=schedule, algorithm=algorithm)
    assert disjoint.physical_schedule is ScheduleMode.STATIC_DISJOINT
    restored = RLConfig.model_validate_json(disjoint.model_dump_json())
    assert restored.schedule == schedule
    assert restored.physical_schedule is ScheduleMode.STATIC_DISJOINT

    message = "disjoint|DisjointGPUConfig"
    with pytest.raises(ValidationError, match=message):
        _make_config(schedule=schedule, algorithm=algorithm, resources=shared)
    with pytest.raises(ValidationError, match=message):
        disjoint.model_copy(update={"resources": shared})
    with pytest.raises(ValidationError, match=message):
        _make_config(resources=shared).model_copy(update={"schedule": schedule})
    data = disjoint.model_dump(mode="json")
    data["resources"] = shared.model_dump(mode="json")
    with pytest.raises(ValidationError, match=message):
        RLConfig.model_validate_json(json.dumps(data))


@pytest.mark.parametrize("field", ["dedicated_gpu_memory_utilization", "shared_gpu_memory_utilization"])
@pytest.mark.parametrize("value", [True, False, 0, -0.1, 1, 1.1, float("nan"), float("inf")])
def test_gpu_memory_utilization_is_a_finite_fraction_below_one(field, value):
    with pytest.raises(ValidationError, match=field):
        ColocatedGPUConfig(gpus=4, trainer_gpus=2, **{field: value})
    if field == "dedicated_gpu_memory_utilization":
        with pytest.raises(ValidationError, match=field):
            _resources(**{field: value})


def test_native_sleep_level_excludes_scheduler_only_level_zero():
    assert ColocatedGPUConfig(sleep_level=1).sleep_level == 1
    assert ColocatedGPUConfig(sleep_level=2).sleep_level == 2
    for value in (0, 3, True, "2"):
        with pytest.raises(ValidationError, match="sleep_level"):
            ColocatedGPUConfig(sleep_level=value)


def test_colocated_partial_weight_publish_requires_level_one_restore():
    with pytest.raises(ValidationError, match="sleep_level"):
        _make_config(resources=ColocatedGPUConfig(gpus=4, trainer_gpus=2, sleep_level=2))


def test_vllm_scheduler_and_kernel_controls_are_explicit_and_serializable():
    defaults = _generator()
    assert defaults.max_num_seqs is None
    assert defaults.max_num_batched_tokens is None
    assert defaults.enforce_eager is True
    assert defaults.async_scheduling is False
    assert defaults.enable_prefix_caching is False
    assert ColocatedGPUConfig().sleep_mode_offload_cudagraph is False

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
        _resources(sleep_mode_offload_cudagraph=True)
    resources = ColocatedGPUConfig(gpus=2, sleep_mode_offload_cudagraph=True)
    with pytest.raises(ValidationError, match="sleep_mode_offload_cudagraph"):
        _make_config(resources=resources)

    config = _make_config(resources=resources, generator=_generator(enforce_eager=False))
    assert config.generator_for_replica().sleep_mode_offload_cudagraph is True
    assert config.model_dump(mode="json")["resources"]["sleep_mode_offload_cudagraph"] is True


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


def test_message_turn_ledger_rejects_routed_experts_before_startup(tmp_path):
    path = tmp_path / "turns.sqlite"
    env = _message_environment(turn_ledger=str(path))
    config = _make_config(environment=env, algorithm=_algorithm(expert_replay=ExpertReplayConfig(enabled=False)))
    assert config.environment.turn_ledger == str(path)
    with pytest.raises(ValidationError, match="turn_ledger.*expert_replay"):
        _make_config(
            environment=env, algorithm=_algorithm(expert_replay=ExpertReplayConfig(enabled=True)),
            generator=_generator(enable_prefix_caching=True),
        )
    assert not path.exists()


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
    config = _make_config(
        environment=_message_environment(),
        algorithm=_algorithm(expert_replay=ExpertReplayConfig(enabled=True)),
        generator=_generator(enable_prefix_caching=True),
        schedule=PipelinedConfig(),
    )
    assert config.algorithm.expert_replay.enabled


@pytest.mark.parametrize(
    ("owner", "field", "config_type"),
    [
        (RLConfig, "schedule", PipelinedConfig),
        (RLConfig, "algorithm", PPOConfig),
        (RLConfig, "environment", IFEnvironmentConfig),
        (PPOConfig, "critic", CriticConfig),
    ],
)
def test_public_config_is_a_member_of_the_declared_union(owner, field, config_type):
    assert config_type in get_args(owner.model_fields[field].annotation)


# ---------------------------------------------------------------------------
# PPOConfig (critic-free PPO algorithm union arm)
# ---------------------------------------------------------------------------


def test_rl_config_accepts_ppo_and_preserves_identity():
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
    ppo_config = _make_config(algorithm=_ppo_algorithm())
    restored = RLConfig.model_validate(ppo_config.model_dump())
    assert type(restored.algorithm) is PPOConfig
    assert restored.algorithm == ppo_config.algorithm

    grpo_config = _make_config()
    restored_grpo = RLConfig.model_validate(grpo_config.model_dump())
    assert type(restored_grpo.algorithm) is GRPOConfig
    assert restored_grpo.algorithm == grpo_config.algorithm


def test_algorithm_union_discriminates_dict_payloads_by_name():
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
    kwargs = dict(gym=IFGymConfig(size=2), max_context_tokens=1536, timeout_seconds=30)
    kwargs.update(overrides)
    return IFEnvironmentConfig(**kwargs)


def test_if_environment_config_derives_turns_and_serializes_one_dataset_kwargs_source():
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
    config = _make_config(environment=_if_environment())
    assert type(config.environment) is IFEnvironmentConfig
    assert config.environment.gym.size == config.algorithm.num_prompts_per_step

    restored = RLConfig.model_validate(config.model_dump(mode="json"))
    assert type(restored.environment) is IFEnvironmentConfig
    assert restored.environment.gym == config.environment.gym
    assert restored.environment.dataset_kwargs == config.environment.dataset_kwargs
    assert restored == config


def test_if_environment_gym_size_must_equal_prompts_per_step():
    with pytest.raises(ValueError, match="gym.size"):
        _make_config(environment=_if_environment(gym=IFGymConfig(size=3)))
    config = _make_config(environment=_if_environment(gym=IFGymConfig(size=2)))
    assert config.environment.gym.size == 2


def test_actor_environment_accepts_if_paths():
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
    config = _make_config(environment=_if_multi_payload(workers=2))
    assert type(config.environment) is ActorEnvironmentConfig
    assert config.environment.max_turns == 3

    with pytest.raises(ValueError, match="max_turns"):
        _make_config(environment=_if_multi_payload(workers=2, max_turns=1))
    with pytest.raises(ValueError, match="dataset_kwargs"):
        _make_config(environment=_if_multi_payload(workers=2, dataset_kwargs={}))


def test_if_factory_path_alone_also_triggers_the_invariants():
    # dataset is a different trusted path but the factory is the IF factory:
    # the IF invariants still apply (the factory produces IF environments).
    payload = _if_multi_payload(dataset=_DATASET_PATH)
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
    with pytest.raises(ValueError, match="gym.size"):
        _make_config(
            environment=_rl_gym_payload(
                dataset_kwargs=RLGymConfig(size=3, seed=7).model_dump(mode="json")
            )
        )


def test_rlgym_environment_payload_without_gym_derives_the_default_gym():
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
    config = _make_config(environment=_rl_gym_payload(workers=2))
    assert type(config.environment) is ActorEnvironmentConfig
    assert config.environment.workers == 2
    assert config.environment.max_turns == 2

    with pytest.raises(ValueError, match="dataset_kwargs"):
        _make_config(environment=_rl_gym_payload(workers=2, dataset_kwargs={}))
    with pytest.raises(ValueError, match="gym.size"):
        _make_config(
            environment=_rl_gym_payload(
                workers=2,
                dataset_kwargs=RLGymConfig(size=3, seed=7).model_dump(mode="json"),
            )
        )


def test_rlgym_factory_path_alone_also_triggers_the_invariants():
    # dataset is a different trusted path but the factory is the RLGym
    # factory: the RLGym invariants still apply (the factory produces the
    # gym message environments).
    payload = _rl_gym_payload(dataset=_DATASET_PATH)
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
    assert PPOConfig.model_validate(dumped) == algorithm


def test_grpo_arm_carries_no_critic_fields():
    with pytest.raises(ValidationError):
        _algorithm(critic=_critic())
    with pytest.raises(ValidationError):
        _algorithm(advantage_estimator="gae")


def test_rl_config_admits_a_sync_critic_recipe_and_preserves_identity():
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
