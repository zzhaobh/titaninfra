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
    kwargs = dict(steps=2, global_batch_size=4, seq_len=2048, ckpt_interval=1)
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

    enabled = DiagnosticsConfig(weight_ulp_sample_size=128, logprob_ulp=True)
    assert enabled.weight_ulp_sample_size == 128
    assert enabled.logprob_ulp is True
    assert _make_config().diagnostics == defaults

    for value in (0, -1, True, 1.5, "1024"):
        with pytest.raises(ValidationError):
            DiagnosticsConfig(weight_ulp_sample_size=value)
    with pytest.raises(ValidationError):
        DiagnosticsConfig(logprob_ulp=1)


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
    algorithm = _algorithm()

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


def test_expert_replay_defaults_disabled_and_preserves_existing_recipe():
    assert _algorithm().expert_replay == ExpertReplayConfig()
    assert _algorithm().expert_replay.enabled is False

    config = _make_config()
    assert config.algorithm.expert_replay == ExpertReplayConfig()
    # The resolved recipe stays dump-able with the new nested field.
    assert config.model_dump()["algorithm"]["expert_replay"] == ExpertReplayConfig().model_dump()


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
        _make_config(algorithm=_algorithm(expert_replay=enabled))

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


def test_expert_replay_disabled_keeps_legacy_prefix_caching_default():
    config = _make_config(algorithm=_algorithm(expert_replay=ExpertReplayConfig(enabled=False)))
    assert config.generator.enable_prefix_caching is False
    config = _make_config()
    assert config.algorithm.expert_replay.enabled is False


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


def test_uncontrolled_p2_sampling_rejected():
    with pytest.raises(ValidationError):
        _make_config(rollout=_rollout(temperature=0.7))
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
    with pytest.raises(ValidationError):
        _make_config(generator=_generator(temperature=0.7))
    with pytest.raises(ValidationError):
        _make_config(generator=_generator(top_p=0.9))
    with pytest.raises(ValidationError):
        _make_config(generator=_generator(top_k=5))
    with pytest.raises(ValidationError):
        _make_config(generator=_generator(max_tokens=128))


def test_initial_version_must_be_policy_zero_default():
    with pytest.raises(ValidationError):
        _make_config(generator=_generator(policy_version=1))
    with pytest.raises(ValidationError):
        _make_config(generator=_generator(expected_weight_version="1"))


def test_recipe_rejects_multiturn_environment():
    with pytest.raises(ValidationError):
        _make_config(environment=_environment(max_turns=2))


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


def test_recipe_requires_synchronous_checkpoint_on_every_update():
    with pytest.raises(ValueError, match="ckpt_interval=1"):
        _make_config(train=_train(ckpt_interval=500))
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
    dumped = evaluation.model_dump()
    assert dumped == {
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

    resolved = config.model_dump()
    assert resolved["evaluation"] == {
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
