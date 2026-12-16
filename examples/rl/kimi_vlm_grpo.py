"""Synchronous Kimi-VL GRPO on generated grid-counting questions."""

from examples.rl.kimi_math import make_kimi_math_config
from titaninfra.rl import FunctionRubricConfig, MessageEnvironmentConfig, RLConfig


def build_config() -> RLConfig:
    base = make_kimi_math_config(dump_folder='/outputs/rl', ckpt_subdir='/outputs/rl-checkpoints')
    return with_image_qa(base)


def with_image_qa(base: RLConfig) -> RLConfig:
    data = base.model_dump()
    data['environment'] = MessageEnvironmentConfig(
        dataset='titaninfra.rl.gym:image_qa_dataset', factory='titaninfra.rl.gym:make_image_qa_environment',
        max_turns=1, max_context_tokens=512, timeout_seconds=120,
    )
    data['rubric'] = FunctionRubricConfig(fn='titaninfra.rl.gym:image_qa_reward')
    data['generator'].update(image_inputs=True, max_tokens=32)
    data['rollout'].update(max_prompt_tokens=480, max_response_tokens=32)
    data.update(evaluation=None, rollout_test=None)
    return RLConfig(**data)
