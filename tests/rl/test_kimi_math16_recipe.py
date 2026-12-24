"""Kimi group-of-sixteen recipes with two single-GPU vLLM replicas."""

from examples.rl.kimi_math import SMOKE_SAMPLE_ID
from titaninfra.config import ArithmeticDatasetConfig, ModelConfig, RLConfig, TrainConfig


def _make_smoke():
    from examples.rl.kimi_math16 import make_kimi_math16_config

    return make_kimi_math16_config(
        dump_folder="/nonexistent/runs",
        ckpt_subdir="/nonexistent/ckpt",
        smoke_sample_id=SMOKE_SAMPLE_ID,
    )


def test_math16_smoke_uses_sixteen_siblings_and_all_four_gpus():
    config = _make_smoke()

    assert isinstance(config, RLConfig)
    assert type(config.model) is ModelConfig
    assert isinstance(config.train, TrainConfig)
    assert config.train.receives_rollouts and not config.train.uses_grain
    assert "data_loading" not in config.model_dump()["train"]
    assert config.algorithm.group_size == 16
    assert config.algorithm.num_prompts_per_step == 1
    assert config.train.global_batch_size == 16
    assert config.train.local_batch_size == 1
    assert config.train.steps == 2
    assert config.resources.trainer_gpus == 2
    assert config.resources.generator_gpus == 2
    assert config.resources.rollout_workers == 1
    assert config.resources.max_concurrent_rollouts == 16
    assert config.resources.device_ids == ("0", "1", "2", "3")
    assert config.resources.startup_timeout_seconds == 1800.0
    assert config.weights.nccl_base_port == 29500
    # The request timeout has to cover the environment deadline, otherwise the
    # socket aborts before the rollout reaches its own timeout. ``None``
    # disables the deadline and the token budget bounds the rollout.
    request_timeout = config.generator.request_timeout_seconds
    environment_timeout = config.environment.timeout_seconds
    assert (
        request_timeout is None
        or environment_timeout is None
        or request_timeout >= environment_timeout
    )
    assert config.environment.dataset_kwargs["sample_id"] == SMOKE_SAMPLE_ID


def test_math16_convergence_uses_unique_arithmetic_samples_and_bounded_checkpoints():
    from examples.rl.kimi_math16 import make_kimi_math16_convergence_config

    config = make_kimi_math16_convergence_config(
        dump_folder="/nonexistent/runs",
        ckpt_subdir="/nonexistent/ckpt",
    )

    assert config.train.steps == 32
    assert config.train.keep_latest_k == 2
    assert config.train.ckpt_interval == 1
    assert config.train.async_checkpoint == "disabled"
    assert config.environment.dataset == "titaninfra.config:ArithmeticDatasetConfig"
    assert config.environment.dataset_kwargs == {
        "seed": 0,
        "num_samples": 128,
        "max_value": 20,
        "num_steps": 2,
    }
    assert config.rollout.max_response_tokens == 256
    assert config.generator.max_tokens == 256
    assert config.generator.request_timeout_seconds == 120.0
    assert config.environment.timeout_seconds == 60.0
    assert config.schedule.max_consecutive_empty_steps == 32

    samples = list(ArithmeticDatasetConfig(**config.environment.dataset_kwargs).build())
    assert len(samples) == 128
    assert len({sample.sample_id for sample in samples}) == 128
    assert len({sample.messages[0]["content"] for sample in samples}) == 128
