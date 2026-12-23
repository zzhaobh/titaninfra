import pytest
from pydantic import ValidationError

from tests.rl.test_public_config import _algorithm, _generator, _make_config, _rollout
from titaninfra.config.message_mask import MessageMaskConfig
from titaninfra.rl import ExpertReplayConfig


def _config(mask: MessageMaskConfig | None, *, replay: bool):
    return _make_config(
        rollout=_rollout(message_mask=mask),
        algorithm=_algorithm(expert_replay=ExpertReplayConfig(enabled=replay)),
        generator=_generator(enable_prefix_caching=True),
    )


@pytest.mark.parametrize("weight", [0.5, 1.0])
def test_expert_replay_rejects_action_only_mask(weight):
    mask = MessageMaskConfig(supervise_only=["action"], type_overrides={"action": weight})
    with pytest.raises(ValidationError, match=r"rollout\.message_mask\.supervise_only.*expert_replay"):
        _config(mask, replay=True)


def test_expert_replay_rejects_block_selection_even_with_all_types():
    # Stop and structural marker spans are excluded even when all block types are selected.
    mask = MessageMaskConfig(supervise_only=["text", "thinking", "tool_use", "action"])
    with pytest.raises(ValidationError, match=r"rollout\.message_mask\.supervise_only.*expert_replay"):
        _config(mask, replay=True)


def test_action_only_mask_is_allowed_without_expert_replay():
    mask = MessageMaskConfig(supervise_only=["action"], type_overrides={"action": 0.5})
    assert _config(mask, replay=False).rollout.message_mask == mask


@pytest.mark.parametrize(
    "mask",
    [
        None,
        MessageMaskConfig(),
        MessageMaskConfig(type_overrides={"action": 1.0, "thinking": 1.0, "image": 0.0}),
        MessageMaskConfig(type_overrides={"action": 0.5}),
        MessageMaskConfig(history_scope="last_assistant"),
    ],
)
def test_config_leaves_span_and_history_dependent_weights_to_runtime(mask):
    config = _config(mask, replay=True)

    assert config.algorithm.expert_replay.enabled
    assert config.rollout.message_mask == mask
