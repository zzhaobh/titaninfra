"""Verify a recorded action against the original prompt, policy and completion."""

import msgspec

from titaninfra.config.message_mask import MessageMaskConfig


def check_action_turn(rollout, data, config, tokenizer, *, check_turn):
    from titaninfra.message_center import MessageCenter

    messages = data[config.messages_key]
    if (
        len(rollout.turns) != 1
        or config.sft_mask_mode != "manual"
        or config.truncate_at_last_segment
        or config.max_turns is not None
        or config.history_policy is not None
        or "loss_config" in data
    ):
        raise ValueError("action replay requires one complete turn and matching manual supervision")
    (turn,) = rollout.turns
    if (
        not turn.message_mask_json
        or MessageMaskConfig.model_validate_json(turn.message_mask_json) != config.message_mask
    ):
        raise ValueError("action replay requires the original sampled supervision policy")
    intent = data.get("thinking_intent", {})
    effort = "none" if config.thinking_mode == "off" else intent.get("effort")
    center = MessageCenter(tokenizer, family=config.family, reasoning_effort=effort)
    check_turn(rollout, turn, center.renderer, config, allow_images=True)
    c = turn.completion
    result = center.verify_action(messages[:-1], c.token_ids, finish_reason=c.finish_reason)
    if tuple(result.prompt.multimodal or ()) != turn.images or result.prompt.token_ids != turn.prompt_token_ids:
        raise ValueError("action replay prompt or image mismatch")
    assistant = {"role": "assistant", "blocks": msgspec.to_builtins(result.parsed.message.blocks)}
    if c.message.get("content") != result.parsed.content or messages[-1] not in (dict(c.message), assistant):
        raise ValueError("action replay assistant mismatch")
    messages[-1] = assistant
    return center.renderer
