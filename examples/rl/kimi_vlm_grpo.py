"""Synchronous Kimi-VL GRPO on generated grid-counting questions."""

from examples.rl.kimi_math import make_kimi_math_config
from titaninfra.rl import FunctionRubricConfig, MessageEnvironmentConfig, RLConfig
from titaninfra.rl.expert_replay import ExpertReplayConfig


def build_config() -> RLConfig:
    base = make_kimi_math_config(dump_folder='/outputs/rl', ckpt_subdir='/outputs/rl-checkpoints')
    return with_image_qa(base)


# The grid-counting question is short, but Kimi-VL-Thinking spends a
# thinking block before the answer: 32 tokens truncated every rollout, so the
# step stayed empty. The budget covers the thinking block, and the context and
# the environment deadline are sized with it.
MAX_PROMPT_TOKENS = 480
MAX_RESPONSE_TOKENS = 3840


def with_image_qa(base: RLConfig) -> RLConfig:
    data = base.model_dump()
    # Image-conditioned R3 has not yet been validated for this recipe.
    data['algorithm']['expert_replay'] = ExpertReplayConfig(enabled=False).model_dump()
    data['generator']['enable_prefix_caching'] = False
    data['environment'] = MessageEnvironmentConfig(
        dataset='titaninfra.rl.gym:image_qa_dataset', factory='titaninfra.rl.gym:make_image_qa_environment',
        max_turns=1, max_context_tokens=MAX_PROMPT_TOKENS + MAX_RESPONSE_TOKENS,
        timeout_seconds=None,
    )
    data['rubric'] = FunctionRubricConfig(fn='titaninfra.rl.gym:image_qa_reward')
    data['generator'].update(
        image_inputs=True, max_tokens=MAX_RESPONSE_TOKENS, request_timeout_seconds=None
    )
    data['rollout'].update(
        max_prompt_tokens=MAX_PROMPT_TOKENS, max_response_tokens=MAX_RESPONSE_TOKENS
    )
    data.update(evaluation=None, rollout_test=None)
    return RLConfig(**data)
