"""Shared recipe validation for the native message history policy."""

from typing import Any

import msgspec

from titaninfra.data.schema import HistoryAction, HistoryPolicy

_HISTORY_BLOCK_TYPES = ("text", "action", "thinking", "image", "tool_use", "tool_result", "history_summary")


def history_policy_schema(*, stream: bool) -> dict:
    """Embed the two msgspec objects without leaking references into Pydantic's $defs."""
    _, definitions = msgspec.json.schema_components((HistoryPolicy,))
    policy = definitions[HistoryPolicy.__name__]
    action = definitions[HistoryAction.__name__]
    # Recipes reject unknown keys even though the dataset reader ignores them.
    policy["additionalProperties"] = action["additionalProperties"] = False
    action["properties"]["summary_template"]["pattern"] = r"\S"
    action["if"] = {"properties": {"action": {"enum": ["keep", "drop"]}}}
    action["then"] = {"properties": {"summary_template": {"type": "null"}}}
    policy["properties"]["per_type"].update(
        additionalProperties=action, propertyNames={"enum": list(_HISTORY_BLOCK_TYPES)}
    )
    # Full replays include null and empty defaults even if the user omitted them.
    policy["if"] = {"required": ["insert_summary"], "properties": {"insert_summary": {"const": True}}}
    policy["then"] = {"properties": {"keep_last_n": {"type": "null"}, "per_type": {"maxProperties": 0}}}
    if not stream:
        # Message rollouts may use the last real query as the default boundary.
        policy["properties"]["keep_last_n"]["minimum"] = 1
        return policy
    policy["else"] = {
        "required": ["keep_last_n", "per_type"],
        "properties": {"keep_last_n": {"type": "integer", "minimum": 1}, "per_type": {"minProperties": 1}},
    }
    return policy


def parse_history_policy(value: Any, *, stream: bool = False) -> HistoryPolicy | None:
    """Validate typed and serialized recipes identically, including nested actions."""
    if value is None:
        return None
    if not isinstance(value, (dict, HistoryPolicy)):
        raise ValueError("history_policy must be a HistoryPolicy or mapping")
    # Struct constructors trust Python inputs. Rebuild even typed policies to validate
    # their fields and detach the config from mutable action maps owned by the caller.
    try:
        raw = msgspec.to_builtins(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid history_policy: {exc}") from exc
    if unknown := raw.keys() - set(HistoryPolicy.__struct_fields__):
        raise ValueError(f"unknown history_policy fields {unknown}")
    actions = raw.get("per_type")
    if isinstance(actions, dict):
        for kind, action in actions.items():
            if isinstance(action, dict) and (extra := action.keys() - set(HistoryAction.__struct_fields__)):
                raise ValueError(f"unknown history_policy.per_type.{kind} fields {extra}")
    try:
        policy = msgspec.convert(raw, type=HistoryPolicy)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid history_policy: {exc}") from exc
    if policy.insert_summary:
        if policy.keep_last_n is not None or policy.per_type:
            raise ValueError("history_policy.insert_summary replaces all history. Omit keep_last_n and per_type.")
    elif stream and (not policy.per_type or policy.keep_last_n is None or policy.keep_last_n < 1):
        raise ValueError("history_policy requires keep_last_n >= 1 and a nonempty per_type mapping")
    elif policy.keep_last_n is not None and policy.keep_last_n < 1:
        raise ValueError("history_policy.keep_last_n must be positive")
    for kind, action in policy.per_type.items():
        if kind not in _HISTORY_BLOCK_TYPES:
            raise ValueError(f"unknown history_policy.per_type block type {kind!r}")
        if action.summary_template is not None and (
            action.action != "summarize" or not action.summary_template.strip()
        ):
            raise ValueError(
                f"history_policy.per_type.{kind}.summary_template must be nonblank and requires action='summarize'"
            )
    return policy
