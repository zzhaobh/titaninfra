"""Assistant text shared by deterministic rewards and the LLM judge."""

from collections.abc import Mapping

from titaninfra.rl.types import Completion, Rollout


def _message_content(message: Mapping, source: object) -> str:
    content = message.get("content")
    if not isinstance(content, str):
        raise TypeError(
            f"cannot extract text: message content must be a string for {type(source).__name__}, got {content!r}"
        )
    return content


def rollout_text(rollout: object) -> str:
    """Read the last assistant reply verbatim. Each rubric decides when to score it."""
    if isinstance(rollout, str):
        return rollout
    if isinstance(rollout, Rollout):
        if not rollout.turns:
            raise TypeError("cannot extract text from a Rollout with no turns")
        return _message_content(rollout.turns[-1].completion.message, rollout)
    if isinstance(rollout, Completion):
        return _message_content(rollout.message, rollout)
    if isinstance(rollout, Mapping):
        message = rollout.get("message")
        if isinstance(message, Mapping):
            return _message_content(message, rollout)
        if "content" in rollout:
            return _message_content(rollout, rollout)
        raise TypeError(f"cannot extract text from mapping without message/content: {rollout!r}")
    final_text = getattr(rollout, "final_text", None)
    if isinstance(final_text, str):
        return final_text
    raise TypeError(f"cannot extract text from rollout of type {type(rollout).__name__}")
