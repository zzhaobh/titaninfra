"""Kimi-VL Geometry3K training, validation, and one-update development settings."""

import pytest

from examples.rl.kimi_geometry3k import build_config, make_kimi_geometry3k_config
from titaninfra.rl import MessageEnvironmentConfig, RLConfig, SyncConfig


def _recipe(**kwargs):
    return make_kimi_geometry3k_config(
        path="/inputs/snapshot",
        dump_folder="/outputs/run",
        ckpt_subdir="checkpoints",
        **kwargs,
    )


def test_training_stream_and_seeded_validation_are_disjoint():
    config = _recipe()
    assert config.environment.dataset == "titaninfra.rl.datasets.geometry3k:tasks"
    assert config.environment.dataset_mode == "stream"
    assert config.environment.dataset_kwargs == {"path": "/inputs/snapshot", "split": "train"}
    assert config.algorithm.num_prompts_per_step == 4
    assert config.algorithm.group_size == 4
    assert config.train.global_batch_size == 16
    assert config.train.steps == 2
    evaluation = config.evaluation
    assert evaluation.dataset == config.environment.dataset
    assert evaluation.dataset_kwargs == {"path": "/inputs/snapshot", "split": "validation"}
    assert evaluation.sample_count == 300
    assert evaluation.seed == 0
    assert evaluation.before_training
    assert evaluation.interval == 2


def test_development_smoke_reuses_one_training_question_without_evaluation():
    config = _recipe(smoke=True, device_ids=("2", "4", "5"), base_url="http://127.0.0.1:18888")
    assert config.environment.dataset_mode == "fixed_batch"
    assert config.environment.dataset_kwargs == {"path": "/inputs/snapshot", "split": "train", "max_samples": 1}
    assert config.algorithm.num_prompts_per_step == 1
    assert config.algorithm.group_size == config.train.global_batch_size == 2
    assert config.train.steps == 1
    assert config.evaluation is None
    assert config.resources.device_ids == ("2", "4", "5")
    assert config.generator.base_url == "http://127.0.0.1:18888"


@pytest.mark.parametrize("smoke", [False, True])
def test_message_recipe_round_trip_keeps_image_inputs_budget_and_topology(smoke):
    config = RLConfig.model_validate(_recipe(smoke=smoke).model_dump())
    assert config.model.name == "kimi_k2_7/Kimi-VL-A3B"
    assert config.model.cp == 1
    assert "vision_encoder" in config.train.freeze_params
    assert "projector" in config.train.freeze_params
    assert config.generator.image_inputs
    assert not config.algorithm.expert_replay.enabled
    assert isinstance(config.environment, MessageEnvironmentConfig)
    assert config.environment.factory == "titaninfra.rl.gym:make_image_qa_environment"
    assert config.environment.max_turns == 1
    assert config.environment.compaction is None
    assert config.rubric.fn == "titaninfra.rl.rubrics.geometry3k:geometry3k_reward"
    assert config.rollout_test is None
    assert isinstance(config.schedule, SyncConfig)
    assert (config.resources.trainer_gpus, config.resources.generator_gpus) == (2, 1)
    assert not config.resources.colocate_generators
    assert config.resources.max_concurrent_rollouts >= config.algorithm.group_size
    assert config.generator.request_timeout_seconds is config.environment.timeout_seconds is None
    prompt = config.rollout.max_prompt_tokens
    response = config.rollout.max_response_tokens
    assert prompt >= 1024
    assert response == config.generator.max_tokens
    assert prompt + response == config.environment.max_context_tokens
    assert config.environment.max_context_tokens + response == config.train.seq_len == config.generator.max_model_len


def test_default_factory_needs_no_data_access_and_selects_full_recipe():
    config = build_config()
    assert config.environment.dataset_kwargs["split"] == "train"
    assert config.environment.dataset_kwargs["path"] == config.evaluation.dataset_kwargs["path"]
    assert config.train.global_batch_size == 16
    assert config.evaluation.sample_count == 300


@pytest.mark.parametrize("kwargs", [{"path": " "}, {"smoke": "False"}, {"device_ids": ("1", "1", "2")}])
def test_invalid_invocations_fail_before_training(kwargs):
    args = {"path": "/snapshot", "dump_folder": "/run", "ckpt_subdir": "checkpoints"}
    with pytest.raises(ValueError):
        make_kimi_geometry3k_config(**(args | kwargs))


@pytest.mark.parametrize("window", (8192, 16384))
def test_single_turn_window_can_be_fully_used_without_overflow(window):
    config = RLConfig.model_validate(_recipe(context_tokens=window).model_dump())
    assert config.train.seq_len == config.generator.max_model_len == window
    assert config.environment.max_context_tokens == config.rollout.max_prompt_tokens == 1024
    assert config.rollout.max_response_tokens == config.generator.max_tokens == window - 1024
    assert config.environment.max_turns == 1
    assert config.train.steps == 2
    assert _recipe().rollout.max_response_tokens == 3584


@pytest.mark.parametrize("window", [True, 1024, -1, 16384.0])
def test_reject_invalid_single_turn_window(window):
    with pytest.raises(ValueError, match="context_tokens"):
        _recipe(context_tokens=window)
